"""The HTML report: numbers, texts, missing data, safety of the page."""

import base64
import hashlib
import math
import re
import shutil
import subprocess
import warnings
from html.parser import HTMLParser

import numpy as np
import pytest

from crashmetrics import loadpath, spotweld
from crashmetrics.d3plot import intrusion_map, part_table, read_d3plot
from crashmetrics.d3plot.synthetic import write_footwell_run
from crashmetrics.lsdyna import read_ascii, read_glstat, read_nodout
from crashmetrics.node_results import head_from_nodout, pulse_from_nodout
from crashmetrics.quality import QualityLimits, check_model
from crashmetrics.report import HEAD_LIMITS, main, run_report
from crashmetrics.report.charts import (
    HEIGHT,
    WIDTH,
    Limit,
    Line,
    Mark,
    Track,
    _path,
    nice_ticks,
    num,
    table,
    time_chart,
    track_chart,
    values_table,
)
from crashmetrics.report.compare import _changed_results
from crashmetrics.report.content import Page as Content
from crashmetrics.report.content import names_text, plural
from crashmetrics.report.head import judge
from crashmetrics.report.model import _apart
from crashmetrics.synthetic import (
    frontal_model,
    simulate,
    write_matsum,
    write_nodout,
    write_rwforc,
    write_secforc,
)

VOID = {"meta", "img", "input", "br", "hr", "link", "path"}


class Page(HTMLParser):
    """Reads a page and checks that its tags are closed in order."""

    def __init__(self, html):
        super().__init__()
        self.open, self.tags, self.texts = [], [], []
        self.feed(html)
        self.close()
        assert not self.open, self.open

    def handle_starttag(self, tag, attrs):
        self.texts.append(" ")
        self.tags.append((tag, dict(attrs)))
        if tag not in VOID:
            self.open.append(tag)

    def handle_startendtag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def handle_endtag(self, tag):
        assert self.open and self.open[-1] == tag, (tag, self.open[-5:])
        self.open.pop()

    def handle_data(self, data):
        if not self.open or self.open[-1] not in ("style", "script"):
            self.texts.append(data)

    @property
    def text(self):
        return " ".join("".join(self.texts).split())

    def all(self, tag, **attrs):
        return [a for t, a in self.tags
                if t == tag and all(a.get(k) == v for k, v in attrs.items())]

    @property
    def ids(self):
        return [a["id"] for _, a in self.tags if "id" in a]


@pytest.fixture(scope="module", autouse=True)
def no_warnings():
    """A report must not print warnings of NumPy."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        yield


@pytest.fixture(scope="module")
def runs(demo_folder):
    return demo_folder / "runs"


@pytest.fixture(scope="module")
def both(runs):
    """The report of loop 2 against loop 1."""
    return run_report(
        runs / "loop2", baseline=runs / "loop1", heads=1001, pulses=[2001],
        intrusion="Toe board", reference=["Rear floor"], pictures=3, every=4,
        target_mass=1510)


@pytest.fixture(scope="module")
def page(both):
    return Page(both.html)


# --- Numbers --------------------------------------------------------------------


def test_the_values_are_those_of_the_functions(both, runs):
    folder = runs / "loop2"
    nodes = read_nodout(folder / "nodout")
    head, pulse = head_from_nodout(nodes, 1001), pulse_from_nodout(nodes, 2001)
    crash = loadpath.load_run(folder)
    plot = read_d3plot(folder)
    states = [0, 4, 8, 12, 16, 20, 24]
    toe = intrusion_map(plot, "Toe board", reference_parts="Rear floor",
                        direction="-x", states=states)
    want = {
        "mass_kg": 1500.0,
        "energy_ratio_min": read_glstat(folder / "glstat").ratio().min(),
        "absorbed_energy_kj": loadpath.energy_ranking(crash).total,
        "wall_force_kn": read_ascii(folder / "rwforc").data["normal_force"].max(),
        "failed_welds": len(spotweld.weld_summary(
            spotweld.load_welds(folder)).failed),
        "speed_kmh": pulse.speed, "olc_g": pulse.olc,
        "dynamic_crush_mm": pulse.max_crush,
        "hic15": head.hic15, "head_a3ms_g": head.a3ms,
        "plastic_strain": max(r.plastic_strain for r in part_table(
            plot, states=states).rows if math.isfinite(r.plastic_strain)),
        "failed_elements": 14,
        "intrusion_mm": toe.peak.dynamic,
    }
    given = {v.key: v.value for v in both.values}
    assert list(given) == list(want)
    for key, value in want.items():
        assert given[key] == pytest.approx(value, rel=1e-9), key
        assert both.value(key) == given[key]
    with pytest.raises(KeyError, match="No value 'hic'; values: .'mass_kg'"):
        both.value("hic")


def test_the_baseline_values_are_those_of_its_own_report(both, runs):
    alone = run_report(runs / "loop1", heads=1001, pulses=2001, intrusion="Toe board",
                       reference="Rear floor", pictures=0, every=4)
    for v in both.values:
        assert v.baseline == pytest.approx(alone.value(v.key), rel=1e-9), v.key
    assert all(math.isnan(v.baseline) for v in alone.values)
    assert "against" not in Page(alone.html).ids


def test_the_quality_table_is_the_check_of_the_model(both, page, runs):
    sheet = check_model(runs / "loop2", target_mass=1510)
    for c in sheet.checks:
        assert c.name in page.text and c.value in page.text
    assert "None of" in page.text and both.findings[0].status == "WARN"


def test_findings_say_what_the_demo_hides(both, runs):
    texts = [f.text for f in both.findings]
    assert [f.status for f in both.findings] == sorted(
        (f.status for f in both.findings), key=["FAIL", "WARN", "INFO"].index)
    assert any("14 of 84 spot welds failed, the first after 14.5 ms (weld 120001, "
               "Front rail LH). Front rail LH unzips: 8 welds" in t for t in texts)
    assert any(t == "14 spot welds fail, 0 in loop1. New failures: 14 in Front rail LH."
               for t in texts)
    assert any("Front rail LH (-3.03 kJ)" in t for t in texts)
    assert any(re.match(r"Toe board intrudes up to 98\.3 mm along -x after", t)
               for t in texts)
    # The outcome comes before its causes.
    changed = [f.text for f in both.findings if f.section == "against"]
    assert changed[0] == "Largest intrusion, Toe board: 98.3 mm, not 137 mm."
    poor = run_report(runs / "loop3", d3plot=False)
    failed = [f.text for f in poor.findings if f.status == "FAIL"]
    assert any(t.startswith("Added mass, peak: 7.90 %") for t in failed)
    assert any("Negative energy per contact" in t for t in failed)
    count = check_model(runs / "loop3").counts()["FAIL"]
    assert len(failed) == count and f"Model check: {count} failures" in Page(
        poor.html).text


def test_events_are_in_order(both, page):
    times = [e.time for e in both.events]
    assert times == sorted(times) and len(times) > 10
    texts = " / ".join(e.text for e in both.events)
    for part in ("First spot weld fails: 120001, Front rail LH", "Highest wall force",
                 "largest crush, 436 mm", "HIC15 window", "largest intrusion"):
        assert part in texts
    assert len(page.all("button", type="button")) == len(times) + 1  # and Play


def test_summary_is_plain_text(both):
    lines = both.summary().splitlines()
    assert lines[0] == "Report of loop2"
    assert any(re.fullmatch(r"  HIC15 +412  \(baseline 412\)", x) for x in lines)
    assert any(re.fullmatch(r"  Failed spot welds +14 of 84  \(baseline 0\)", x)
               for x in lines)


# --- The page -------------------------------------------------------------------


def test_the_page_loads_and_sends_nothing(both, page):
    html = both.html
    assert not page.all("link") and not page.all("iframe") and not page.all("form")
    assert all(a["src"].startswith("data:image/png;base64,") for a in page.all("img")
               if "src" in a)
    assert not re.search(r"@import|url\((?!\"data:)", html)
    outside = {a["href"] for a in page.all("a") if not a["href"].startswith("#")}
    assert outside == {"https://github.com/vsk1729/crashmetrics"}
    script = re.search(r"<script>(.*?)</script>", html, re.S).group(1)
    assert not re.search(r"fetch\(|XMLHttp|WebSocket|sendBeacon|import\(", script)
    policy = page.all("meta", **{"http-equiv": "Content-Security-Policy"})[0]["content"]
    digest = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    assert policy == (
        "default-src 'none'; img-src data:; style-src 'unsafe-inline'; "
        f"script-src 'sha256-{digest}'; base-uri 'none'; form-action 'none'")
    assert "It loads nothing from the internet and sends nothing" in page.text


def test_wide_tables_do_not_scroll_on_paper(both):
    """What scrolls on the screen would be cut off in a PDF."""
    css = re.search(r"<style>(.*?)</style>", both.html, re.S).group(1)
    screen, paper = css.split("@media print {")
    assert ".scroll { overflow-x: auto; }" in screen
    assert ".scroll { overflow: visible; }" in paper


def test_links_and_sections(page):
    ids = page.ids
    assert len(ids) == len(set(ids))
    targets = {a["href"][1:] for a in page.all("a") if a["href"].startswith("#")}
    assert targets <= set(ids)
    order = [i for i in ids if i not in ("crash", "tip")]
    assert order == ["findings", "values", "events", "against", "quality", "energy",
                     "loadpaths", "welds", "pulse", "head", "strain", "intrusion",
                     "about"]


def test_every_chart_and_picture_says_what_it_shows(both, page):
    charts = [a for t, a in page.tags if a.get("class") == "plot"]
    assert len(charts) >= 15
    for a in charts:
        assert a["role"] == "img" and a["tabindex"] == "0"
        assert re.search(r"over 0 to 100 ms\. .*at the end\.", a["aria-label"])
    over = [a["aria-label"] for a in page.all("div", **{"class": "plot tracks"})]
    assert over == [
        "Deceleration over crush, g, over the crush in mm. loop2: at most 51.0 g at "
        "435 mm.",
        "Wall force along x over crush, kN, over the crush in mm. loop2: at most 776 "
        "kN at 425 mm."]
    assert all(a.get("alt") for a in page.all("img"))
    # Two maps: each says whose it is.
    maps = re.findall(r'<figure class="map"><figcaption><b>([^<]*)</b>', both.html)
    assert maps == ["loop2", "loop1"]
    assert len([a for a in page.all("img") if " at " in a["alt"]]) >= 6


def test_the_curves_in_the_page_are_the_data(both, runs):
    """The path of the wall force, turned back into numbers."""
    wall = read_ascii(runs / "loop2" / "rwforc")
    block = both.html[both.html.index("Force on the rigid wall</b>"):]
    low, high = (float(re.search(rf'data-{k}="([^"]+)"', block).group(1))
                 for k in ("low", "high"))
    d = re.search(r'class="line c1" data-name="loop2" d="([^"]+)"', block).group(1)
    n = np.array(re.findall(r"-?\d+", d), dtype=float).reshape(-1, 2).cumsum(axis=0)
    t, f = n[:, 0] / WIDTH * 100.0, high - n[:, 1] / HEIGHT * (high - low)
    assert len(t) > 300
    exact = np.interp(t, wall.time, wall.data["normal_force"][:, 0])
    assert abs(f - exact).max() < 0.5  # kN of 776: steep flanks between points
    assert f.max() == pytest.approx(wall.data["normal_force"].max(), abs=0.1)


def _track(html, title, name):
    """Time, x and y of a curve that is not over time, from the page."""
    block = html[html.index(f"{title}</b>"):]
    low, high, left, right = (
        float(re.search(rf'data-{k}="([^"]+)"', block).group(1))
        for k in ("low", "high", "left", "right"))
    when, d = re.search(rf'data-name="{name}" data-t="([^"]+)" d="([^"]+)"',
                        block).groups()
    n = np.array(re.findall(r"-?\d+", d), dtype=float).reshape(-1, 2).cumsum(axis=0)
    t = np.array(when.split(), dtype=float).cumsum() / WIDTH * 100.0
    assert len(t) == len(n)
    return (t, left + n[:, 0] / WIDTH * (right - left),
            high - n[:, 1] / HEIGHT * (high - low))


def test_the_curves_over_the_crush_are_the_data(both, page, runs):
    for name in ("loop2", "loop1"):
        nodes = read_nodout(runs / name / "nodout", ids=[2001])
        moved = nodes.channel("x_displacement", 2001)
        pulse = pulse_from_nodout(nodes, 2001)
        t, x, y = _track(both.html, "Deceleration over crush", name)
        assert len(t) > 300 and (np.diff(t) >= 0).all()
        assert abs(x - np.interp(t, nodes.time, moved)).max() < 0.1
        assert abs(y + np.interp(t, pulse.time, pulse.acceleration)).max() < 0.05
        assert x.max() == pytest.approx(pulse.max_crush, abs=0.1)
        # The area under the wall force is the kinetic energy of the start.
        wall = read_ascii(runs / name / "rwforc")
        t, x, y = _track(both.html, "Wall force along x over crush", name)
        assert abs(y - np.interp(t, wall.time, wall.data["x_force"][:, 0])).max() < 0.5
        k = int(np.argmax(x)) + 1
        area = float(np.sum(np.diff(x[:k]) * (y[1:k] + y[: k - 1]) / 2.0)) / 1000.0
        assert area == pytest.approx(0.5 * 1500 * (56 / 3.6) ** 2 / 1e3, rel=1e-3)
    assert ("until the largest crush is 181 kJ; the kinetic energy of the model at "
            "the start is 181 kJ.") in page.text
    assert "Energy under the wall force, kJ 181 181" in page.text
    assert ">-51.0 g<" in both.html  # the sign of its axis


def test_titles_from_files_cannot_change_the_page(tmp_path):
    bad = '<script>alert(1)</script>"\'><img src=x onerror=alert(2)>&amp;'
    t = np.linspace(0.0, 50.0, 26)
    energy = np.outer(t, [900.0, 400.0])
    folder = tmp_path / "run"
    folder.mkdir()
    write_matsum(folder / "matsum", t, [1, 2], {1: bad, 2: "B"}, energy)
    model = simulate(frontal_model())
    out = model.section_output(t)
    write_secforc(folder / "secforc", type(out)(
        "secforc", t, out.ids, out.data, names=dict.fromkeys(out.ids, bad), title=bad))
    time = np.arange(0.0, 60.0, 0.1)
    x, v, a = (np.zeros((len(time), 1, 3)) for _ in range(3))
    a[200:400, 0, 0], v[:, 0, 0] = -0.4, 15.0
    write_nodout(folder / "nodout", time, [5], x, v, a, names={5: bad})
    report = run_report(folder, name=bad, heads=5, pulses=5)
    page = Page(report.html)
    assert len(page.all("script")) == 1 and not page.all("img", src="x")
    assert not any(k.startswith("on") for _, a in page.tags for k in a)
    assert "<script>alert(1)" not in report.html
    assert bad[:60] in page.text  # shown as text


def test_the_script_is_valid():
    node = shutil.which("node")
    if node is None:
        pytest.skip("needs node")
    from importlib import resources

    script = resources.files("crashmetrics.report").joinpath("page.js").read_bytes()
    done = subprocess.run([node, "--check", "-"], input=script, capture_output=True)
    assert done.returncode == 0, done.stderr.decode()


# --- Runs with less data --------------------------------------------------------


def _only(runs, folder, *names):
    folder.mkdir()
    for name in names:
        shutil.copy(runs / "loop1" / name, folder / name)
    return folder


@pytest.mark.parametrize("files, sections, missing", [
    (("glstat",), ["quality", "energy"], {"Energy per part", "Section forces",
                                           "Spot welds", "Head injury"}),
    (("matsum",), ["quality", "loadpaths"], {"Energy balance", "Section forces"}),
    (("secforc",), ["loadpaths"], {"Model quality", "Energy per part"}),
    (("rwforc",), ["loadpaths"], {"Model quality", "Energy per part"}),
    (("swforc",), ["welds"], {"Model quality", "Vehicle pulse"}),
    (("d3plot", "d3plot01"), ["strain"], {"Model quality", "Intrusion map"}),
])
def test_one_output_alone(runs, tmp_path, files, sections, missing):
    report = run_report(_only(runs, tmp_path / "run", *files), pictures=2, every=24)
    page = Page(report.html)
    middle = [i for i in page.ids
              if i not in ("crash", "tip", "findings", "values", "events", "about")]
    assert middle == sections
    assert missing <= {m.title for m in report.missing}
    assert "Not in this report" in page.text


def test_nodes_are_listed_when_none_is_named(runs):
    report = run_report(runs / "loop1", d3plot=False)
    why = {m.title: m.why for m in report.missing}
    assert why["Head injury"] == (
        "name its node with --head; nodout holds 1001 Driver head CG, 2001 B-pillar "
        "base LH")
    assert "left out (--no-d3plot)" in why["Pictures, strain and intrusion"]


def test_folders_without_results(runs, tmp_path):
    with pytest.raises(FileNotFoundError, match="is not a folder"):
        run_report(tmp_path / "nothing")
    with pytest.raises(ValueError, match="no output with a time history"):
        run_report(tmp_path)
    with pytest.raises(ValueError, match="holds only a nodout. Name a node with --head "
                                         "or --pulse; it has 1001 Driver head CG"):
        run_report(_only(runs, tmp_path / "a", "nodout"))
    (tmp_path / "b").mkdir()
    (tmp_path / "b" / "d3plot").write_bytes(b"not a d3plot at all" * 100)
    with pytest.raises(ValueError, match="cannot|could not be read"):
        run_report(tmp_path / "b")
    write_footwell_run(tmp_path / "c", states=1)
    with pytest.raises(ValueError, match="only the start of a run"):
        run_report(tmp_path / "c")


def test_a_broken_file_is_named_and_the_rest_is_reported(runs, tmp_path):
    folder = _only(runs, tmp_path / "run", "glstat", "matsum")
    (folder / "secforc").write_text("nothing LS-DYNA would write\n")
    (folder / "d3plot").write_bytes(b"\0" * 4096)
    report = run_report(folder)
    assert {"energy", "loadpaths"} <= set(Page(report.html).ids)
    assert "secforc holds no output that could be read" in report.notes
    assert any("the d3plot could not be read" in m.why for m in report.missing)


def test_binout_gives_the_same_report(tmp_path):
    run = simulate(frontal_model("weak_welds_front_rail_lh"))
    run.write(tmp_path / "text")
    run.write(tmp_path / "binary", binout=True)
    a, b = run_report(tmp_path / "text"), run_report(tmp_path / "binary")
    assert [v.key for v in a.values] == [v.key for v in b.values]
    for x, y in zip(a.values, b.values, strict=True):
        assert x.value == pytest.approx(y.value, rel=1e-3), x.key
    assert "binout" in Page(b.html).text
    assert [f.status for f in a.findings] == [f.status for f in b.findings]


def test_a_baseline_with_less(runs, tmp_path):
    base = _only(runs, tmp_path / "old", "glstat", "matsum")
    report = run_report(runs / "loop2", baseline=base, heads=1001, pulses=2001,
                        intrusion="Toe board", reference="Rear floor", pictures=2,
                        every=24)
    known = {v.key for v in report.values if math.isfinite(v.baseline)}
    assert known == {"energy_ratio_min", "absorbed_energy_kj"}
    assert "head" in Page(report.html).ids
    # A baseline whose nodout lacks the node, and with the same name.
    other = tmp_path / "loop2"
    _only(runs, other, "matsum")
    t = np.arange(0.0, 10.0, 0.1)
    zero = np.zeros((len(t), 1, 3))
    write_nodout(other / "nodout", t, [77], zero, zero, zero)
    report = run_report(runs / "loop2", baseline=other, heads=1001, d3plot=False)
    assert "loop2 (baseline): node 1001 is not in its nodout" in " ".join(
        report.notes).replace("loop2: node", "loop2 (baseline): node")
    assert "Against loop2 (baseline)" in Page(report.html).text


def test_a_run_that_stopped_early(tmp_path):
    from dataclasses import replace

    model = frontal_model()
    model = replace(model, quality=replace(model.quality, error_at=30.0))
    run = simulate(model)
    run.write(tmp_path)
    time = np.arange(0.0, 30.0 + 1e-9, 0.1)
    x, v, a = (np.zeros((len(time), 1, 3)) for _ in range(3))
    x[:, 0, 0] = np.interp(time, run.time, run.displacement)
    v[:, 0, 0] = np.interp(time, run.time, run.velocity)
    a[:, 0, 0] = -np.interp(time, run.time, run.deceleration) * 9.80665e-3
    write_nodout(tmp_path / "nodout", time, [1], x, v, a)
    report = run_report(tmp_path, pulses=1)
    texts = " / ".join(f.text for f in report.findings)
    assert "Termination: error (limit normal)" in texts
    assert "has not stopped when the record ends" in texts
    assert any(e.text == "The run stops with an error termination" and e.time == 30.0
               for e in report.events)
    assert not any("moves back" in e.text for e in report.events)
    assert "All 84 spot welds hold." in Page(report.html).text


def test_the_ground_is_no_force_over_the_crush(tmp_path):
    """Two rigid walls, a barrier and the ground: only the force along the
    direction of travel stops the vehicle."""
    t = np.arange(0.0, 60.0 + 1e-9, 0.1)
    v0, g = 10.0, 0.25  # m/s, mm/ms^2: stops after 40 ms and 200 mm
    v = np.where(t < 40.0, v0 - g * t, 0.0)
    x = np.where(t < 40.0, v0 * t - g * t**2 / 2.0, 200.0)
    a = np.where(t < 40.0, -g, 0.0)
    push = np.where(t < 40.0, -1000.0 * g, 0.0)  # 1000 kg; the force on the vehicle
    lines = [" run", "  test date 01/01/2026", "",
             "    time       wall#   normal-force    x-force        y-force        "
             "z-force"]
    for ti, f in zip(t.tolist(), push.tolist(), strict=True):
        for wall, force in ((1, (abs(f), f, 0.0, 0.0)), (2, (9.81, 0.0, 0.0, 9.81))):
            lines.append(f"{ti:12.5E}{wall:8d}"
                         + "".join(f"{c:15.6E}" for c in force))
    (tmp_path / "rwforc").write_text("\n".join(lines) + "\n")
    zero = np.zeros((len(t), 1, 3))
    move, speed, slow = zero.copy(), zero.copy(), zero.copy()
    move[:, 0, 0], speed[:, 0, 0], slow[:, 0, 0] = x, v, a
    write_nodout(tmp_path / "nodout", t, [1], move, speed, slow)
    report = run_report(tmp_path, pulses=1)
    text = Page(report.html).text
    assert "Force on the 2 rigid walls together" in text
    assert report.value("wall_force_kn") == pytest.approx(259.81, rel=1e-4)
    _, across, force = _track(report.html, "Wall force along x over crush",
                              re.escape(report.name))
    assert force.max() == pytest.approx(250.0, abs=0.1) and force.min() > -0.1
    assert across.max() == pytest.approx(200.0, abs=0.1)
    # 1000 kg with 10 m/s: 50 kJ.
    assert "until the largest crush is 50.0 kJ." in text or "is 49.9 kJ." in text
    # Without a wall along the travel there is only the G-S curve.
    only = "\n".join(x for x in lines if x[12:20] != "       1")
    (tmp_path / "rwforc").write_text(only + "\n")
    text = Page(run_report(tmp_path, pulses=1).html).text
    assert "over crush: the G-S curve." in text and "Wall force along" not in text


def test_changed_results_are_named():
    page = Content(100.0)
    page.value("mass_kg", "Mass", 1400.0, "kg", 1500.0)  # no outcome
    page.value("olc_g", "OLC", 38.3, "g", 38.6)  # less than 5 %
    page.value("hic15", "HIC15", 612.0, "", 412.0)
    page.value("hic15_7", "HIC15 (Passenger)", 300.0, "", 400.0)
    page.value("intrusion_mm", "Largest intrusion, Dash", 80.0, "mm", 100.0)
    page.value("wall_force_kn", "Highest wall force", 500.0, "kN")
    assert _changed_results(page) == (
        "HIC15: 612, not 412. HIC15 (Passenger): 300, not 400. Largest intrusion, "
        "Dash: 80.0 mm, not 100 mm.")
    assert _changed_results(Content(100.0)) == ""


def test_the_run_stands_before_the_baseline_in_every_table(both):
    for heads in re.findall(r"<thead><tr>(.*?)</tr></thead>", both.html, re.S):
        names = re.findall(r">([^<]*loop[12][^<]*)<", heads)
        if any("loop1" in n for n in names) and any("loop2" in n for n in names):
            assert "loop2" in names[0], names


# --- Units ----------------------------------------------------------------------


def test_the_same_run_in_other_units(tmp_path):
    """mm, s, t: N, mJ and s in the files, the same kN, kJ and ms on the page."""
    run = simulate(frontal_model("weak_welds_front_rail_lh"))
    ms, si = tmp_path / "ms", tmp_path / "s"
    ms.mkdir()
    si.mkdir()
    t = np.arange(0.0, 100.0 + 1e-9, 0.5)
    e, s, w = run.part_energies(t), run.section_output(t), run.wall_force
    wall = np.interp(t, run.time, w)
    for folder, time, energy, force in ((ms, 1.0, 1.0, 1.0), (si, 1e-3, 1e3, 1e3)):
        write_matsum(folder / "matsum", t * time, e.part_ids, e.part_names,
                     e.internal * energy, e.kinetic * energy, e.hourglass * energy)
        data = {k: v * (force if "force" in k else 1.0) for k, v in s.data.items()}
        write_secforc(folder / "secforc", type(s)("secforc", t * time, s.ids, data,
                                                  names=s.names))
        write_rwforc(folder / "rwforc", t * time, wall * force, {1: "Wall"})
    a = run_report(ms)
    b = run_report(si, unit_system="mm-s-t")
    for x, y in zip(a.values, b.values, strict=True):
        assert x.value == pytest.approx(y.value, rel=1e-3), x.key
    assert [e.text for e in a.events] == [e.text for e in b.events]
    assert [e.time for e in a.events] == pytest.approx([e.time for e in b.events],
                                                       rel=1e-3)
    wrong = run_report(si)
    first = wrong.findings[0]
    assert first.status == "FAIL" and first.text.startswith("Check the unit system: ")
    assert "repeat with --units mm-s-t or m-s-kg" in first.text


def test_a_wrong_unit_system_is_quick_and_said(runs):
    # 100 ms taken for 100 s: nothing may try to filter or rate that.
    report = run_report(runs / "loop2", baseline=runs / "loop1", unit_system="mm-s-t",
                        d3plot=False)
    assert "Check the unit system" in report.findings[0].text
    with pytest.raises(ValueError, match="too long for a crash signal"):
        run_report(runs / "loop2", heads=1001, unit_system="mm-s-t", d3plot=False)


def test_times_of_short_runs_have_more_decimals(tmp_path):
    t = np.linspace(0.0, 0.8, 41)
    write_matsum(tmp_path / "matsum", t, [1], {1: "Bar"}, (t**2)[:, None] * 1e3)
    report = run_report(tmp_path)
    page = Page(report.html)
    assert page.all("html")[0]["data-decimals"] == "3"
    assert re.search(r"0\.5\d\d ms Bar has taken half", page.text)


# --- Options --------------------------------------------------------------------


@pytest.mark.parametrize("options, message", [
    ({"heads": 1002}, "Node 1002 is not in the nodout of loop1. It holds 1001 Driver"),
    ({"pulses": [2001, 3]}, "Node 3 is not in the nodout"),
    ({"intrusion": "Dash*"}, "loop1, intrusion: No part title matches 'Dash"),
    ({"reference": [999]}, "loop1, reference: .*999"),
    ({"exclude": ["Barier"]}, "exclude: loop1 has no part 'Barier'"),
    ({"unit_system": "SI"}, "Unknown unit_system 'SI'; known: mm-ms-kg"),
    ({"head_limits": "r94"}, "Unknown head_limits 'r94'; known: frontal, side"),
    ({"direction": "back"}, "Unknown direction 'back'; known: auto, resultant, x"),
    ({"view": "left"}, "Unknown view 'left'"),
    ({"every": 0}, "every must be 1 or more"),
    ({"top": 0}, "top must be 1 or more"),
    ({"strain": 0}, "strain must be more than 0"),
    ({"cfc": -60}, "cfc must not be negative"),
    ({"intrusion": 220, "d3plot": False}, "needs the d3plot"),
])
def test_wrong_options(runs, options, message):
    with pytest.raises(ValueError, match=message):
        run_report(runs / "loop1", pictures=0, every=options.pop("every", 24),
                   **options)


def test_what_the_options_change(runs):
    small = run_report(
        runs / "loop1", exclude=["*rail*", 200], reference="Rear floor", pictures=0,
        every=24, cfc=60, top=3, strain=0.3, intrusion=["Toe board"],
        direction="resultant", limits=QualityLimits(added_mass=0.1))
    page = Page(small.html)
    assert "Front rail LH 120" not in page.text and "Without *rail*, 200" in page.text
    assert "filtered with CFC 60" in page.text
    assert "Curves of the 3 highest of 10" in page.text
    # No pictures of the model: only the map of the toe board.
    assert [a["alt"][:24] for a in page.all("img")] == ["Map of the largest intru"]
    assert any(f.text.startswith("Added mass, start") and f.status == "FAIL"
               for f in small.findings)
    text = next(f.text for f in small.findings if f.text.startswith("Toe board"))
    assert "along" not in text
    # The filter takes the tips off the forces.
    raw = run_report(runs / "loop1", d3plot=False)
    assert small.value("wall_force_kn") < raw.value("wall_force_kn")


def test_intrusion_from_the_ground_is_a_warning(runs):
    report = run_report(runs / "loop1", intrusion="Toe board", pictures=0, every=12)
    text = [f.text for f in report.findings if f.status == "WARN"]
    assert any("measured from the ground" in t for t in text)


# --- Limits of the head ---------------------------------------------------------


@pytest.mark.parametrize("name, quantity, value, status", [
    ("frontal", "hic36", 999, "PASS"), ("frontal", "hic36", 1001, "FAIL"),
    ("frontal", "a3ms", 80, "PASS"), ("frontal", "a3ms", 80.5, "FAIL"),
    ("frontal", "hic15", 500, "PASS"), ("frontal", "hic15", 501, "WARN"),
    ("frontal", "hic15", 700, "WARN"), ("frontal", "hic15", 701, "FAIL"),
    ("side", "hic36", 1001, "FAIL"), ("side", "hic15", 650, "WARN"),
    ("pole", "hic36", 1000, "PASS"), ("pole", "hic36", 1200, "FAIL"),
    ("pedestrian", "hic15", 1000, "PASS"), ("pedestrian", "hic15", 1500, "WARN"),
    ("pedestrian", "hic15", 1701, "FAIL"),
])
def test_head_limits(name, quantity, value, status):
    first = next(x for x in HEAD_LIMITS[name] if x.quantity == quantity)
    assert judge(first, value)[0] == status


def _head_run(folder, peak):
    """20 ms of constant head acceleration, one value every 0.5 ms."""
    folder.mkdir()
    t = np.arange(0.0, 100.0, 0.5)
    a = np.zeros((len(t), 1, 3))
    a[(t >= 30) & (t < 50), 0, 0] = peak * 9.80665e-3
    zero = np.zeros_like(a)
    write_matsum(folder / "matsum", t, [1], {1: "Body"}, np.ones((len(t), 1)))
    write_nodout(folder / "nodout", t, [3], zero, zero, a, names={3: "Head"})
    return folder


def test_head_above_the_limits(tmp_path):
    folder = _head_run(tmp_path / "high", 95.0)
    report = run_report(folder, heads=3)
    worst = report.findings[0]
    assert worst.status == "FAIL" and "HIC36 (HPC)" in worst.text
    assert "above the limit of UN R94 (04 and 05 series)" in worst.text
    assert "above the limit of Bharat NCAP 2023, frontal" in worst.text
    assert any("one value every 0.500 ms" in f.text and f.status == "WARN"
               for f in report.findings)
    walker = run_report(folder, heads=3, head_limits="pedestrian")
    text = next(f for f in walker.findings if f.text.startswith("Head: HIC15 is"))
    assert text.status == "WARN" and "HIC1700 zone of AIS-100 Rev.1" in text.text
    none = run_report(folder, heads=3, head_limits="none")
    assert "limit" not in next(f.text for f in none.findings if "HIC15 is" in f.text)


def test_head_between_two_limits(tmp_path):
    report = run_report(_head_run(tmp_path / "middle", 70.0), heads=3)
    text = next(f for f in report.findings if f.text.startswith("Head: HIC15 is"))
    assert text.status == "WARN"
    assert "is between the two limits of Bharat NCAP 2023, frontal" in text.text
    assert "R94" not in text.text
    assert "500 (full points) to 700 (no points)" in Page(report.html).text


def test_a_short_record_claims_no_limit_it_cannot_check(tmp_path):
    t = np.arange(0.0, 30.0, 0.1)
    a = np.zeros((len(t), 1, 3))
    a[:, 0, 0] = 40.0 * 9.80665e-3 * np.sin(np.pi * t / 30.0)
    zero = np.zeros_like(a)
    write_matsum(tmp_path / "matsum", t, [1], {1: "Body"}, np.ones((len(t), 1)))
    write_nodout(tmp_path / "nodout", t, [3], zero, zero, a, names={3: "Head"})
    report = run_report(tmp_path, heads=3)
    text = next(f.text for f in report.findings if f.text.startswith("Head: HIC15 is"))
    assert text.endswith("g, below the limits of Bharat NCAP 2023, frontal.")
    assert "HIC36 (HPC) – UN R94 (04 and 05 series) record too short" in Page(
        report.html).text
    walker = run_report(tmp_path, heads=3, head_limits="pole").findings
    assert not any("limits of" in f.text for f in walker)


# --- Charts ---------------------------------------------------------------------


@pytest.mark.parametrize("low, high, want", [
    (0, 100, [0, 20, 40, 60, 80, 100]), (0, 7.3, [0, 2, 4, 6]),
    (-52, 3, [-40, -20, 0]), (0.93, 1.07, [0.95, 1.0, 1.05]), (5, 5, [5]),
])
def test_ticks_are_round(low, high, want):
    assert nice_ticks(low, high) == pytest.approx(want)


def test_long_curves_keep_their_peaks():
    t = np.linspace(0.0, 100.0, 50_001)
    y = np.sin(t) + 5.0 * (abs(t - 43.21) < 0.002) - 7.0 * (abs(t - 77.0) < 0.002)
    d = _path(Line("a", t, y), 100.0, -8.0, 8.0)
    n = np.array(re.findall(r"-?\d+", d), dtype=float).reshape(-1, 2).cumsum(axis=0)
    back = 8.0 - n[:, 1] / HEIGHT * 16.0
    assert len(back) < 1000
    assert back.max() == pytest.approx(y.max(), abs=1e-3)
    assert back.min() == pytest.approx(y.min(), abs=1e-3)


def test_gaps_and_steps():
    y = np.array([1.0, 2.0, np.nan, 4.0, 5.0])
    d = _path(Line("a", np.arange(5.0), y), 4.0, 0.0, 5.0)
    assert d.count("M") == 2
    count = np.repeat([0.0, 3.0, 3.0, 7.0], 100)
    d = _path(Line("n", np.arange(400.0), count, step=True), 399.0, 0.0, 7.0)
    assert len(re.findall(r"-?\d+", d)) == 2 * 4


def test_chart_with_limits_marks_and_a_window():
    t = np.linspace(0, 10, 50)
    html = time_chart("Force", "kN", [Line("run", t, t**2), Line("old", t, t, "base")],
                      10.0, limits=[Limit(50.0, "limit 50"), Limit(51.0, "limit 51")],
                      marks=[Mark(9.0, 81.0, "81 kN"), Mark(1.0, math.nan, "no")],
                      window=(7.0, 9.0, "window"))
    page = Page(html)
    assert "limit 50 and limit 51" in page.text and "81 kN" in page.text
    # The name of a lower limit goes below its line.
    band = time_chart("Ratio", "", [Line("run", t, 1.0 + 0 * t)], 10.0, zero=False,
                      limits=[Limit(0.95, "0.95"), Limit(1.05, "1.05")])
    assert re.findall(r'class="(lname[^"]*)" style="(\w+)', band) == [
        ("lname under", "top"), ("lname", "bottom")]
    assert "no" not in page.text.split() and "window" in page.text
    # The baseline is drawn first, behind the run.
    assert html.index('data-name="old"') < html.index('data-name="run"')
    flat = Page(time_chart("Zero", "", [Line("a", t, 0 * t)], 10.0, zero=False))
    assert flat.all("div", role="img")


def test_chart_over_something_else_than_time():
    t = np.linspace(0.0, 10.0, 50)
    html = track_chart("F", "kN", "crush", "mm", [
        Track("<run>", t, 0.05 * t, -t), Track("old", t, 0.05 * t, t, "base")], 10.0)
    page = Page(html)
    plot = page.all("div", role="img")[0]
    assert plot["aria-label"] == (
        "F, kN, over the crush in mm. <run>: at most -10.0 kN at 0.500 mm.")
    assert plot["data-across-digits"] == "3" and "0.5 mm" in page.text
    assert html.index('data-name="old"') < html.index('data-name="&lt;run&gt;"')
    # One point is no curve.
    alone = track_chart("F", "kN", "crush", "mm", [Track("a", t[:1], t[:1], t[:1])],
                        10.0)
    assert 'class="line' not in alone


def test_values_beside_the_curves():
    t = np.array([0.0, 50.0])
    text = Page(values_table([Line("a", t, np.array([0.0, 5.0]))], 100.0, "kN", 4)).text
    assert text.split()[-10:] == ["0", "0", "25.0", "2.50", "50.0", "5.00", "75.0",
                                  "–", "100", "–"]


def test_small_helpers():
    assert (num(math.nan), num(14.0, 0), num(2.345), num(0.5)) == (
        "–", "14", "2.35", "0.500")
    assert plural(1, "part") == "1 part" and plural(1200, "part") == "1\u202f200 parts"
    assert names_text(["a"]) == "a" and names_text(["a", "b", "c"]) == "a, b and c"
    assert "&lt;b&gt;" in table(["<b>"], [["<b>", 1]])
    pins = _apart(np.zeros((6, 2)), 23.0)
    far = np.linalg.norm(pins[:, None] - pins[None], axis=2)[np.triu_indices(6, 1)]
    assert far.min() > 22.5
    np.testing.assert_allclose(_apart(np.array([[0.0, 0], [99, 0]]), 23.0),
                               [[0.0, 0], [99, 0]], atol=0.02)


# --- The command ----------------------------------------------------------------


def test_command(runs, tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    code = main([
        str(runs / "loop2"), "--baseline", str(runs / "loop1"), "--head", "1001",
        "--pulse", "2001", "--intrusion", "Toe board", "--reference", "222",
        "--direction", "-x", "--view", "-y", "--pictures", "2", "--every", "24"])
    out = capsys.readouterr()
    assert code == 0 and "loop2: 2 pictures of the model ..." in out.err
    path = tmp_path / "loop2_report.html"
    assert "written: loop2_report.html" in out.out and "Report of loop2" in out.out
    Page(path.read_text(encoding="utf-8"))
    # Its own report is replaced, another file is not.
    assert main([str(runs / "loop2"), "--no-d3plot"]) == 0
    assert "strain" not in Page(path.read_text(encoding="utf-8")).ids
    assert "not in it: Head injury: name its node" in capsys.readouterr().out
    path.write_text("<html>my notes</html>")
    assert main([str(runs / "loop2"), "--no-d3plot"]) == 2
    said = capsys.readouterr().err
    assert "is not a report of crashmetrics" in said and "reading" not in said
    assert path.read_text() == "<html>my notes</html>"
    assert main([str(runs / "loop2"), "--no-d3plot", "-o", str(tmp_path)]) == 2
    assert "is a folder; name a file" in capsys.readouterr().err


def test_command_errors_and_browser(runs, tmp_path, monkeypatch, capsys):
    assert main([]) == 2
    assert "--demo FOLDER" in capsys.readouterr().err
    assert main([str(tmp_path / "none")]) == 2
    assert "is not a folder" in capsys.readouterr().err
    assert main([str(runs / "loop1"), "--head", "1"]) == 2
    assert "ERROR: Node 1 is not in the nodout" in capsys.readouterr().err
    opened = []
    monkeypatch.setattr("webbrowser.open", opened.append)
    out = tmp_path / "new folder" / "my report.html"
    assert main([str(runs / "loop1"), "--no-d3plot", "-o", str(out), "--open"]) == 0
    assert opened == [out.resolve().as_uri()]


def test_command_demo(tmp_path, monkeypatch, capsys):
    # The real demo is written once for all tests: here only what is done with it.
    import crashmetrics.report.command as command

    folder = tmp_path / "demo"

    def small(name):
        for loop, variant in (("loop1", "baseline"),
                              ("loop2", "weak_welds_front_rail_lh")):
            run = simulate(frontal_model(variant))
            run.write(folder / "runs" / loop)
            write_footwell_run(folder / "runs" / loop, states=3)
            t = np.arange(0.0, 100.0, 0.1)
            x, v, a = (np.zeros((len(t), 2, 3)) for _ in range(3))
            v[:, 1, 0] = 15.0
            write_nodout(folder / "runs" / loop / "nodout", t, [1001, 2001], x, v, a)
        return folder

    monkeypatch.setattr(command, "write_demo", small)
    assert main(["--demo", str(folder)]) == 0
    out = capsys.readouterr().out
    assert (folder / "loop2_report.html").is_file()
    assert "The same with your own runs:" in out and "--head 1001 --pulse 2001" in out


def test_module_runs_as_a_command(tmp_path):
    import sys

    done = subprocess.run([sys.executable, "-m", "crashmetrics.report", "--help"],
                          capture_output=True, text=True, encoding="utf-8")
    assert done.returncode == 0 and "crashmetrics-report" in done.stdout
