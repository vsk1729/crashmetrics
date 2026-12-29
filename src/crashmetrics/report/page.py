"""The report as one HTML page."""

from __future__ import annotations

import base64
import datetime as dt
import hashlib
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from importlib import resources
from pathlib import Path

import crashmetrics
from crashmetrics.d3plot.picture import VIEWS
from crashmetrics.loadpath import UNITS
from crashmetrics.quality import QualityLimits
from crashmetrics.report import compare, head, model, outputs
from crashmetrics.report.charts import data_uri, esc, nice_ticks, num, status, with_unit
from crashmetrics.report.collect import Film, Missing, Options, Part, RunResults
from crashmetrics.report.content import (
    Event,
    Finding,
    KeyValue,
    Page,
    ms,
    plural,
    time_decimals,
)
from crashmetrics.report.head import HEAD_LIMITS

HOME = "https://github.com/vsk1729/crashmetrics"
DIRECTIONS = ("auto", "resultant", "x", "-x", "y", "-y", "z", "-z")


@dataclass(frozen=True)
class Report:
    """A finished report."""

    name: str
    html: str
    """The whole page."""
    findings: tuple[Finding, ...]
    """What the report found, failures first."""
    events: tuple[Event, ...]
    """What happened, by time."""
    values: tuple[KeyValue, ...]
    """The main results."""
    missing: tuple[Missing, ...]
    """What the run has no data for, and what it needs."""
    notes: tuple[str, ...] = ()
    """Files that could not be read, and the like."""

    def save(self, path: str | Path) -> Path:
        """Write the page to a file, in a new folder if need be."""
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(self.html)
        return out

    def value(self, key: str) -> float:
        """A main result by its key, for example ``"hic15"``."""
        for v in self.values:
            if v.key == key:
                return v.value
        raise KeyError(f"No value {key!r}; values: {[v.key for v in self.values]}.")

    def summary(self) -> str:
        """Findings and main results as plain text."""
        lines = [f"Report of {self.name}"]
        lines += [f"  {f.status:<4} {f.text}" for f in self.findings]
        width = max((len(v.label) for v in self.values), default=0)
        for v in self.values:
            other = ""
            if math.isfinite(v.baseline):
                other = f"  (baseline {num(v.baseline, v.digits)})"
            text = f"{num(v.value, v.digits)} {v.unit}".strip()
            lines.append(f"  {v.label:<{width}}  {text}{other}")
        return "\n".join(lines)


def run_report(
    folder: str | Path,
    *,
    baseline: str | Path | None = None,
    name: str | None = None,
    unit_system: str = "mm-ms-kg",
    target_mass: float | None = None,
    limits: QualityLimits | None = None,
    heads: int | Sequence[int] = (),
    head_limits: str = "frontal",
    pulses: int | Sequence[int] = (),
    intrusion: Part | Sequence[Part] = (),
    reference: Part | Sequence[Part] = (),
    direction: str = "auto",
    exclude: Part | Sequence[Part] = (),
    view: str = "iso",
    pictures: int = 13,
    every: int = 1,
    cfc: float = 0.0,
    strain: float = 0.1,
    top: int = 12,
    d3plot: bool = True,
    say: Callable[[str], None] = lambda _: None,
) -> Report:
    """Read a run folder and return its report.

    Parameters
    ----------
    folder:
        Run folder with the files LS-DYNA wrote: d3hsp, glstat, matsum,
        secforc, rwforc, swforc, sleout, nodout as text or in binout, and
        d3plot. Any of them may be missing.
    baseline:
        Another run folder. Its curves and values are shown beside those of the
        run, and a section says what changed.
    name:
        Name of the run on the page; default the name of the folder.
    unit_system:
        Unit system of the model: ``"mm-ms-kg"``, ``"mm-s-t"``, ``"mm-s-kg"``
        or ``"m-s-kg"``. The page is in mm, ms, kg, kN, kJ and g.
    target_mass:
        Target mass of the vehicle for the model check, kg.
    limits:
        Limits of the model check (`crashmetrics.quality.QualityLimits`).
    heads:
        Nodes in nodout at the centre of gravity of a dummy head or headform.
    head_limits:
        Limits to compare the head with, a key of `HEAD_LIMITS`:
        ``"frontal"``, ``"side"``, ``"pole"``, ``"pedestrian"`` or ``"none"``.
    pulses:
        Nodes in nodout on the undeformed body, for the vehicle pulse.
    intrusion, reference:
        Part IDs and title patterns in the d3plot: the panel for the intrusion
        map, and undeformed parts to measure it against. Displacements in the
        part table use the same reference.
    direction:
        Direction of the intrusion: ``"-x"``, ``"y"`` ..., ``"resultant"``, or
        ``"auto"`` for the main direction of the largest movement.
    exclude:
        Parts to leave out of the pictures and of the energy and strain
        tables: a barrier, the ground.
    view:
        View of the moving pictures, one of `crashmetrics.d3plot.picture.VIEWS`.
    pictures:
        Number of pictures over the crash; 0: none.
    every:
        Use every N-th state of the d3plot for the tables (large models).
    cfc:
        Filter class for section and wall forces; 0: as the solver wrote them.
    strain:
        Plastic strain from which an element counts as strained.
    top:
        Rows per table and curves per group; the rest is folded away.
    d3plot:
        False: leave the d3plot out (fast).
    say:
        Called with a line of text before each step that can take a while.
    """
    options = Options(
        unit_system=unit_system,
        target_mass=target_mass,
        limits=limits,
        heads=_tuple(heads),
        head_limits=head_limits,
        pulses=_tuple(pulses),
        intrusion=_tuple(intrusion),
        reference=_tuple(reference),
        direction=direction,
        exclude=_tuple(exclude),
        view=view,
        pictures=pictures,
        every=every,
        cfc=cfc,
        strain=strain,
        top=top,
        d3plot=d3plot,
    )
    _check(options)
    run = RunResults(folder, options, name, say=say)
    base = None
    if baseline is not None:
        base = RunResults(baseline, options, strict=False, say=say)
        if base.name == run.name:
            base.name = f"{base.name} (baseline)"
    try:
        return _build(run, base, options)
    finally:
        run.files.close()
        if base is not None:
            base.files.close()


def _tuple(value):  # type: ignore[no-untyped-def]
    return (value,) if isinstance(value, (int, str)) else tuple(value)


def _check(o: Options) -> None:
    """Wrong options first: reading a large run takes a while."""

    def one_of(what: str, value: str, known: Sequence[str]) -> None:
        if value not in known:
            raise ValueError(f"Unknown {what} {value!r}; known: {', '.join(known)}.")

    one_of("unit_system", o.unit_system, list(UNITS))
    one_of("head_limits", o.head_limits, list(HEAD_LIMITS))
    one_of("direction", o.direction, DIRECTIONS)
    one_of("view", o.view, VIEWS)
    if o.every < 1:
        raise ValueError("every must be 1 or more.")
    if o.top < 1:
        raise ValueError("top must be 1 or more.")
    if not o.strain > 0:
        raise ValueError("strain must be more than 0.")
    if o.cfc < 0:
        raise ValueError("cfc must not be negative.")
    if not o.d3plot and (o.intrusion or o.reference):
        raise ValueError("The intrusion map needs the d3plot.")


# --- The page ------------------------------------------------------------------


def _build(run: RunResults, base: RunResults | None, options: Options) -> Report:
    end = run.end
    time_decimals(end)
    page = Page(end)
    warning = run.unit_warning
    if warning:
        page.find("FAIL", f"Check the unit system: {warning}", "about")
    outputs.quality(page, run, base)
    outputs.energy(page, run, base)
    outputs.load_paths(page, run, base)
    outputs.welds(page, run, base)
    outputs.pulse(page, run, base)
    head.head(page, run, base)
    model.strain(page, run, base)
    model.intrusion(page, run, base)
    if base is not None:
        # What changed comes first: it is why there is a baseline.
        before = len(page.findings)
        compare.against(page, run, base)
        page.sections.insert(0, page.sections.pop())
        new = page.findings[before:]
        page.findings = [*new, *page.findings[:before]]
    films = _films(run, base)
    if run.d3hsp is not None and run.d3hsp.termination != "normal":
        how = (
            "The run stops with an error termination"
            if run.d3hsp.termination == "error"
            else "The output ends here: the run is not finished"
        )
        page.event(_problem_time(run), how, "quality")
    mass, old = _mass(run), _mass(base)
    if mass is not None:
        page.values.insert(
            0, KeyValue("mass_kg", "Mass of the model", mass, "kg", 5, old or math.nan)
        )
    rank = {"FAIL": 0, "WARN": 1, "INFO": 2}
    findings = sorted(page.findings, key=lambda f: rank[f.status])
    events = sorted(page.events, key=lambda e: e.time)
    notes = [*run.files.notes, *run.notes]
    if run.plot is not None:
        notes += run.plot.notes
    if base is not None:
        notes += [f"{base.name}: {n}" for n in base.files.notes] + base.notes
    html = _html(run, base, options, page, films, findings, events, notes)
    return Report(
        run.name,
        html,
        tuple(findings),
        tuple(events),
        tuple(page.values),
        tuple(run.missing),
        tuple(notes),
    )


def _problem_time(run: RunResults) -> float:
    d = run.d3hsp
    if d is not None and d.problem_time is not None:
        return d.problem_time * run.ms
    return run.end


def _mass(run: RunResults | None) -> float | None:
    if run is None or run.quality is None:
        return None
    try:
        return run.quality.check("Total mass").number
    except KeyError:
        return None


def _films(run: RunResults, base: RunResults | None) -> list[tuple[str, Film]]:
    """Pictures of the run, and of the baseline from the same place."""
    if run.scene is None:
        return []
    states = run.film_states()
    runs = [(run, states)]
    if base is not None and base.scene is not None:
        assert base.plot is not None
        t = [float(run.plot.time[s]) * run.ms for s in states] if run.plot else []
        near = sorted({base.plot.nearest_state(v / base.ms) for v in t})
        runs.append((base, near))
    width = 1200 if len(runs) == 1 else 860
    travel = run.scene.travel()
    cameras = []
    for r, chosen in runs:
        assert r.scene is not None
        ends = sorted({chosen[0], chosen[len(chosen) // 2], chosen[-1]})
        cameras.append(r.scene.camera(r.options.view, ends, width, travel=travel))
    camera = _around(cameras)
    return [(r.name, r.film(camera, chosen)) for r, chosen in runs]


def _around(cameras: Sequence):  # type: ignore[no-untyped-def, type-arg]
    """One camera that sees what all of them see."""
    first = cameras[0]
    left = min(c.left_edge for c in cameras)
    right = max(c.left_edge + c.width / c.scale for c in cameras)
    top = max(c.top_edge for c in cameras)
    low = min(c.top_edge - c.height / c.scale for c in cameras)
    scale = first.width / (right - left)
    return replace(
        first,
        left_edge=left,
        top_edge=top,
        scale=scale,
        height=max(int(round((top - low) * scale)), 1),
    )


def _html(
    run: RunResults,
    base: RunResults | None,
    options: Options,
    page: Page,
    films: list[tuple[str, Film]],
    findings: list[Finding],
    events: list[Event],
    notes: list[str],
) -> str:
    version = crashmetrics.__version__
    style = _asset("page.css")
    script = _asset("page.js")
    key = base64.b64encode(hashlib.sha256(script.encode()).digest()).decode()
    policy = (
        "default-src 'none'; img-src data:; style-src 'unsafe-inline'; "
        f"script-src 'sha256-{key}'; base-uri 'none'; form-action 'none'"
    )
    title = f"{run.name}, crash report"
    if base is not None:
        title = f"{run.name} against {base.name}, crash report"
    parts = [
        ("findings", "Findings", ""),
        *([("events", "What happened when", "")] if events else []),
        *page.sections,
        ("about", "About this report", ""),
    ]
    links = "".join(f'<li><a href="#{k}">{esc(t)}</a></li>' for k, t, _ in parts)
    follow = ""
    if films:
        follow = (
            '<div class="follow" hidden><img alt="The model at the time of the cursor">'
            f'<p class="clock">{ms(page.end)} ms</p></div>'
        )
    body = "".join(
        f'<section id="{k}"><h2>{esc(t)}</h2>{h}</section>' for k, t, h in page.sections
    )
    return "".join(
        [
            f'<!DOCTYPE html>\n<html lang="en" data-end="{page.end:.8g}" '
            f'data-decimals="{time_decimals(page.end)}">\n<head>\n'
            '<meta charset="utf-8">\n'
            f'<meta http-equiv="Content-Security-Policy" content="{policy}">\n'
            '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
            f'<meta name="generator" content="crashmetrics {version}">\n'
            f"<title>{esc(title)}</title>\n<style>\n{style}</style>\n</head>\n<body>\n",
            f'<nav class="rail" aria-label="Contents"><b>{esc(run.name)}</b>'
            f"<ol>{links}</ol>{follow}</nav>\n<main>\n",
            _head(run, base),
            _crash(page.end, films, events),
            '<div class="two">',
            '<section id="findings"><h2>Findings</h2>'
            f"{_findings(findings, {k: t for k, t, _ in parts})}</section>",
            _values(run, base, page.values),
            "</div>\n",
            _events(events),
            body,
            _about(run, base, options, notes),
            '</main>\n<div id="tip" role="status" hidden></div>\n',
            f"<script>{script}</script>\n</body>\n</html>\n",
        ]
    )


def _asset(name: str) -> str:
    text = resources.files("crashmetrics.report").joinpath(name).read_text("utf-8")
    # The browser compares the script with its checksum: the same line ends
    # everywhere.
    return text.replace("\r\n", "\n")


def _head(run: RunResults, base: RunResults | None) -> str:
    d = run.d3hsp
    facts = []
    title = "" if run.plot is None else run.plot.title
    if not title and run.crash is not None and run.crash.sections is not None:
        title = run.crash.sections.title
    if title.strip():
        facts.append(title.strip())
    if d is not None and d.input_file:
        # Only the name: the path can tell about the computer it ran on.
        facts.append(f"input {d.input_file.replace(chr(92), '/').rsplit('/', 1)[-1]}")
    if d is not None and "crashmetrics" not in (d.version or ""):  # not made up
        facts.append(f"LS-DYNA {d.release or d.version or ''}".strip())
        if d.run_date:
            facts.append(f"run {d.run_date}")
    facts.append(f"{num(run.end, 4)} ms")
    verdict = ""
    if run.quality is not None:
        n = run.quality.counts()
        if n["FAIL"]:
            verdict = status("FAIL").replace("Fail", "")
            verdict += f"Model check: {plural(n['FAIL'], 'failure')}"
        elif n["WARN"]:
            verdict = status("WARN").replace("Warning", "")
            verdict += f"Model check: no failure, {plural(n['WARN'], 'warning')}"
        else:
            verdict = status("PASS").replace("Pass", "") + "Model check passed"
        verdict = f'<p class="verdict"><a href="#quality">{verdict}</a></p>'
    against = ""
    if base is not None:
        against = f'<p class="verdict soft">against {esc(base.name)}</p>'
    return (
        f'<header><div class="head"><h1>{esc(run.name)}</h1>{against}{verdict}</div>'
        f'<p class="about">{esc(", ".join(facts))}</p></header>\n'
    )


def _crash(end: float, films: list[tuple[str, Film]], events: list[Event]) -> str:
    """The moving pictures and the time ruler."""
    figures = []
    for name, film in films:
        n = len(film.pictures)
        # Four of them go on paper.
        printed = {0, n // 3, 2 * n // 3, n - 1}
        images = []
        for i, (t, png) in enumerate(zip(film.times, film.pictures, strict=True)):
            css = " ".join(
                c for c, on in (("on", i == n - 1), ("paper", i in printed)) if on
            )
            images.append(
                f'<img src="{data_uri(png)}" class="{css}" width="{film.camera.width}" '
                f'height="{film.camera.height}" alt="{esc(name)} at {ms(t)} ms">'
            )
        times = ",".join(f"{t:.6g}" for t in film.times)
        caption = f"<figcaption>{esc(name)}</figcaption>" if len(films) > 1 else ""
        figures.append(
            f'<figure class="film" data-times="{times}">{caption}{"".join(images)}'
            "</figure>"
        )
    ticks = "".join(
        f'<i style="left:{100 * e.time / end:.2f}%"></i>'
        for e in events
        if 0 <= e.time <= end
    )
    ticks += "".join(
        f'<span style="left:{100 * t / end:.2f}%">{t:g}</span>'
        for t in nice_ticks(0.0, end, 6)
    )
    ruler = (
        '<div class="ruler"><button type="button" class="play">Play</button>'
        f'<div class="track"><input type="range" min="0" max="{end:.8g}" step="any" '
        f'value="{end:.8g}" aria-label="Time in ms">{ticks}</div></div>'
    )
    if not films:
        return (
            '<div class="stage" id="crash">'
            f'<p class="now clock">{ms(end)} ms</p>{ruler}'
            '<p class="hint">Move the time to see its place in every chart.</p></div>\n'
        )
    return (
        f'<div class="stage" id="crash"><p class="now clock">{ms(end)} ms</p>'
        f'<div class="films">{"".join(figures)}</div>{ruler}{model.strain_key()}'
        "</div>\n"
    )


def _findings(findings: Sequence[Finding], titles: dict[str, str]) -> str:
    if not findings:
        return "<p>Nothing to report.</p>"
    rows = []
    for f in findings:
        # A plain fact shows where it comes from; only a problem gets a sign.
        label = (
            f'<span class="soft">{esc(titles.get(f.section, ""))}</span>'
            if f.status == "INFO"
            else status(f.status)
        )
        rows.append(f'<li>{label}<a href="#{f.section}">{esc(f.text)}</a></li>')
    return f'<ul class="findings">{"".join(rows)}</ul>'


def _values(
    run: RunResults, base: RunResults | None, values: Sequence[KeyValue]
) -> str:
    if not values:
        return ""
    rows = []
    for v in values:
        cells = f'<td class="n"><b>{with_unit(v.value, v.unit, v.digits)}</b></td>'
        if base is not None:
            new, old = num(v.value, v.digits), num(v.baseline, v.digits)
            text = "–"
            if math.isfinite(v.baseline):
                text = "same" if new == old else _change(v)
            cells += f'<td class="n">{old}</td><td class="n">{text}</td>'
        rows.append(f'<tr><th scope="row">{esc(v.label)}</th>{cells}</tr>')
    head = ""
    if base is not None:
        head = (
            f'<thead><tr><th></th><th scope="col" class="n">{esc(run.name)}</th>'
            f'<th scope="col" class="n">{esc(base.name)}</th>'
            '<th scope="col" class="n">Change</th></tr></thead>'
        )
    return (
        '<section id="values"><h2>Main results</h2><div class="scroll">'
        f"<table>{head}<tbody>{''.join(rows)}</tbody></table></div></section>"
    )


def _change(v: KeyValue) -> str:
    """The change with the decimals of the values."""
    shown = num(v.value, v.digits)
    decimals = len(shown.partition(".")[2])
    return f"{v.value - v.baseline:+.{decimals}f}"


def _events(events: Sequence[Event]) -> str:
    if not events:
        return ""
    rows = "".join(
        f'<li><button type="button" data-t="{e.time:.6g}">{ms(e.time)} ms</button>'
        f"<span>{esc(e.text)}</span></li>"
        for e in events
    )
    return (
        '<section id="events"><h2>What happened when</h2>'
        f'<ol class="events">{rows}</ol></section>'
    )


def _about(
    run: RunResults, base: RunResults | None, options: Options, notes: Sequence[str]
) -> str:
    rows = [
        ("Run", _folder(run)),
        *([("Baseline", _folder(base))] if base is not None else []),
        (
            "Unit system",
            f"{options.unit_system}; the report is in mm, ms, kg, kN, kJ, g",
        ),
    ]
    if run.heads or run.pulses:
        rows.append(
            ("Filters", "SAE J211: head CFC 1000 per axis, vehicle pulse CFC 60")
        )
    if run.heads and options.head_limits != "none":
        rules = list(dict.fromkeys(x.rule for x in HEAD_LIMITS[options.head_limits]))
        rows.append(("Head limits", ", ".join(rules)))
    rows.append(
        (
            "Limits of the model check",
            "common rules of thumb, or those you gave; "
            "replace them with the ones of your guideline",
        )
    )
    now = dt.datetime.now().astimezone()
    rows.append(
        ("Written", f"{now:%d %b %Y, %H:%M} by crashmetrics {crashmetrics.__version__}")
    )
    facts = "".join(f"<dt>{esc(a)}</dt><dd>{esc(b)}</dd>" for a, b in rows)
    out = [
        '<section id="about"><h2>About this report</h2>',
        "<p>This page was written on your own computer. It loads nothing from the "
        "internet and sends nothing: a rule in the page makes the browser block every "
        "connection. All curves and pictures are inside this one file, so whoever you "
        "send it to gets them too.</p>",
        f"<dl>{facts}</dl>",
    ]
    if run.missing:
        items = "".join(
            f"<li><b>{esc(m.title)}</b>: {esc(m.why)}.</li>" for m in run.missing
        )
        out.append(f'<h3>Not in this report</h3><ul class="missing">{items}</ul>')
    if notes:
        items = "".join(f"<li>{esc(n)}</li>" for n in notes)
        out.append(f'<h3>Notes on the files</h3><ul class="missing">{items}</ul>')
    out.append(
        "<footer>Made with <a href="
        f'"{HOME}">crashmetrics</a>, free and open source. Check important values '
        "yourself before you decide on them.</footer></section>\n"
    )
    return "".join(out)


def _folder(run: RunResults) -> str:
    files = ", ".join(dict.fromkeys(run.files.used.values()))
    return f"folder {run.files.folder.resolve().name}: {files}"
