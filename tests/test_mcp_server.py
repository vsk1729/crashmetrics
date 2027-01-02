"""The MCP server: tools, data label, shared folders, command, demo data."""

import asyncio
import json
import os
import re
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mcp.server.mcpserver")

from mcp import Client, StdioServerParameters
from mcp.client.stdio import stdio_client

from crashmetrics import d3plot, loadpath, spotweld
from crashmetrics import deck as dk
from crashmetrics._paths import inside
from crashmetrics.lsdyna import read_ascii, read_matsum, read_nodout
from crashmetrics.mcp_server import (
    LABEL,
    NOTICE,
    RESULT_LABEL,
    TOOLS,
    CrashTools,
    NotShared,
    SharedFolders,
    create_server,
    main,
)
from crashmetrics.mcp_server.server import INSTRUCTIONS, MAX_TEXT
from crashmetrics.pedestrian.hic import calculate_hic
from crashmetrics.signals import cfc_filter, resultant, to_g
from crashmetrics.synthetic import (
    write_matsum,
    write_nodout,
    write_secforc,
    write_swforc,
)

FRONTAL = {
    "hic15": 560, "head_a3ms_g": 62, "neck_shear_n": 900, "neck_tension_n": 2100,
    "neck_extension_nm": 24, "chest_compression_mm": 28, "viscous_criterion": 0.42,
    "femur_force_left_n": 4200, "femur_force_right_n": 3600,
    "knee_slider_left_mm": 4, "knee_slider_right_mm": 6.5,
    "tibia_index_left": 0.62, "tibia_index_right": 0.48,
    "tibia_force_left_n": 2600, "tibia_force_right_n": 2300,
}
SIDE = {
    "hic15": 300, "head_a3ms_g": 55, "rib_deflection_mm": 28, "rib_vc": 0.3,
    "abdominal_force_n": 1200, "pubic_force_n": 2400,
}
DECK = "demo/decks/tube.k"
RUN1, RUN2, RUN3 = (f"demo/runs/loop{i}" for i in (1, 2, 3))
TEST = "demo/tests/FRONTAL1"

# One call of every tool, on the demo data.
CALLS = {
    "what_is_sent": {},
    "list_files": {},
    "deck_summary": {"deck": DECK},
    "check_deck": {"deck": DECK},
    "find_loose_parts": {"deck": DECK},
    "check_unit_conversion": {"deck": DECK, "to_system": "mm-s-t"},
    "deck_load_case": {"deck": DECK},
    "deck_time_step": {"deck": DECK},
    "deck_cards": {"deck": DECK, "keyword": "PART", "id": 2},
    "check_material_cards": {"deck": DECK},
    "check_run": {"run": RUN3},
    "load_paths": {"run": RUN1},
    "spot_welds": {"run": RUN2, "axial_limit_kn": 6, "shear_limit_kn": 9},
    "compare_runs": {"baseline": RUN1, "variants": [RUN2, RUN3]},
    "list_channels": {"source": RUN1, "output": "nodout"},
    "channel_values": {"source": RUN1, "channel": "nodout x_acceleration 2001"},
    "compare_channels": {
        "reference": TEST, "reference_channel": "10BPILLE0000ACXP", "other": RUN1,
        "other_channel": "nodout x_acceleration 2001", "scale": 101.97, "cfc": 60,
        "start_ms": 0, "end_ms": 100,
    },
    "head_injury": {"source": RUN1, "head": "1001"},
    "crash_pulse": {"run": RUN1, "node": "2001"},
    "d3plot_parts": {"run": RUN1},
    "strain_hot_spots": {"run": RUN1},
    "intrusion": {
        "run": RUN1, "parts": ["Toe board"], "reference_parts": ["100"],
        "direction": "-x",
    },
    "section_force": {"run": RUN1, "parts": ["Front rail LH"], "at": -600,
                      "normal": "x"},
    "part_gap": {"run": RUN1, "parts": ["Engine"], "other_parts": ["Toe board"]},
    "compare_d3plots": {"baseline": RUN1, "variant": RUN2},
    "bharat_ncap_2023_score": {
        "driver": {**FRONTAL, "pedal_rearward_mm": 120}, "passenger": FRONTAL,
        "side": SIDE,
    },
    "bharat_ncap_2023_frontal_test": {"test": TEST, "driver_pedal_rearward_mm": 60},
    "check_un_r94_occupant": {"hpc": 700, "chest_compression_mm": 45},
    "check_un_r95_occupant": {"hpc": 700, "rib_deflection_mm": 35},
    "euroncap_2026_test_score": {"test": "pole", "occupants": {"driver": {
        "hic15": 520, "head_a3ms_g": 70, "head_hard_contact": True,
        "chest_compression_mm": 36, "abdomen_compression_mm": 40,
        "pubic_force_n": 1500}}},
    "euroncap_2026_star_rating": {
        "safe_driving": 71, "crash_avoidance": 74, "crash_protection": 83.4,
        "post_crash": 90, "red_critical_region": False, "year": 2026},
    "why_run_failed": {"run": "demo/runs/failed1"},
    "neck_injury": {"source": TEST},
    "chest_injury": {"source": TEST},
    "leg_injury": {"source": TEST, "leg": "right"},
    "whiplash_injury": {
        "source": RUN1, "t1_ax": "nodout x_acceleration 2001",
        "head_ax": "nodout x_acceleration 1001",
    },
    "check_un_r135_01_occupant": {"hic36": 700, "pubic_force_n": 3500},
    "check_un_r14_09_anchorages": {
        "run": RUN1,
        "forces": {"torso": "secforc x_force 11", "lower": "secforc x_force 12"},
    },
    "check_un_r17_08_seat": {
        "source": RUN1, "test": "deceleration",
        "acceleration": "nodout x_acceleration 2001",
    },
    "check_ais_100_rev1_headform": {"hic1000_zone": [640, 980]},
    "check_ais_100_flexpli": {
        "tibia_moment_nm": 300, "mcl_mm": 23, "acl_mm": 6, "pcl_mm": 5,
    },
}


@pytest.fixture(scope="module")
def demo(demo_folder):
    return demo_folder


@pytest.fixture(scope="module")
def tools(demo):
    return CrashTools(SharedFolders([demo]))


def ask(server, *calls):
    """(is_error, text) of each call, through the protocol."""
    async def talk():
        out = []
        async with Client(server) as client:
            for name, arguments in calls:
                r = await client.call_tool(name, arguments)
                assert r.structured_content is None
                assert len(r.content) == 1
                out.append((bool(r.is_error), r.content[0].text))
        return out

    return asyncio.run(talk())


@pytest.fixture(scope="module")
def answers(demo, tmp_path_factory):
    log = tmp_path_factory.mktemp("log") / "sent.txt"
    given = ask(create_server([demo], log=log), *CALLS.items())
    return dict(zip(CALLS, given, strict=True)), log.read_text(encoding="utf-8")


# --- The label ----------------------------------------------------------------


def test_every_tool_is_listed_and_labelled(demo):
    async def look():
        async with Client(create_server([demo])) as client:
            return (
                (await client.list_tools()).tools,
                (await client.list_prompts()).prompts,
                await client.read_resource("crashmetrics://data-label"),
            )

    listed, prompts, resource = asyncio.run(look())
    assert [t.name for t in listed] == [t.name for t in TOOLS]
    methods = {n for n in dir(CrashTools) if not n.startswith("_")}
    assert methods == {t.name for t in TOOLS} == set(CALLS)
    for tool, info in zip(listed, TOOLS, strict=True):
        assert tool.title == f"{info.title} [{LABEL}]"
        assert tool.description.endswith(f"[{LABEL}: sends {info.sends}.]")
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.open_world_hint is False
    assert len(prompts) == 4
    assert all(LABEL in p.title for p in prompts)
    assert resource.contents[0].text == NOTICE
    assert LABEL in NOTICE and LABEL in RESULT_LABEL and NOTICE in INSTRUCTIONS


def test_every_answer_is_labelled_and_hides_where_it_came_from(answers, demo):
    given, _ = answers
    for name, (failed, text) in given.items():
        assert not failed, (name, text)
        assert text.endswith(RESULT_LABEL), name
        for hidden in (str(demo), demo.as_posix(), str(demo.parent), str(Path.home())):
            assert hidden not in text, name


def test_errors_are_labelled_too(demo):
    (failed, text), = ask(create_server([demo]), ("check_run", {"run": "nothing"}))
    assert failed and "not in the shared folders (demo)" in text
    assert text.endswith(RESULT_LABEL)


def test_the_log_is_what_was_sent(answers):
    given, log = answers
    entries = re.split(r"^===== .* SENT BY (\w+) .*\n", log, flags=re.M)[1:]
    sent = dict(zip(entries[::2], entries[1::2], strict=True))
    assert sent == {name: f"{text}\n\n" for name, (_, text) in given.items()}


def test_prompts_ask_for_the_reminder(demo):
    async def look():
        async with Client(create_server([demo])) as client:
            a = await client.get_prompt("check_deck_before_run", {"deck": DECK})
            b = await client.get_prompt("review_run", {"run": RUN1})
            c = await client.get_prompt(
                "explain_change", {"baseline": RUN1, "variant": RUN2})
            d = await client.get_prompt("what_is_sent", {})
            return [p.messages[0].content.text for p in (a, b, c, d)]

    *asked, sent = asyncio.run(look())
    assert all("remind me in one line that the results go" in p for p in asked)
    assert DECK in asked[0] and RUN1 in asked[1] and RUN2 in asked[2]
    assert "what_is_sent" in sent
    names = {t.name for t in TOOLS}
    for text in asked:
        used = set(re.findall(r"\b[a-z0-9]+(?:_[a-z0-9]+)+\b", text))
        assert used and used <= names


def test_a_bug_does_not_send_its_details(demo, monkeypatch, caplog):
    def broken(self, contains=""):
        raise IndexError("secret detail")

    monkeypatch.setattr(CrashTools, "list_files", broken)
    (failed, text), = ask(create_server([demo]), ("list_files", {}))
    assert failed and "IndexError" in text and "secret" not in text
    assert text.endswith(RESULT_LABEL)
    assert "secret detail" in caplog.text


def test_long_answers_are_cut_and_say_so(demo, monkeypatch):
    line = "x" * 99
    monkeypatch.setattr(
        CrashTools, "list_files", lambda self, contains="": "\n".join([line] * 1000))
    (failed, text), = ask(create_server([demo]), ("list_files", {}))
    assert not failed and len(text) < MAX_TEXT + 300
    kept = text.count(line)
    assert f"cut here: {1000 - kept} more lines" in text
    assert text.endswith(RESULT_LABEL)


# --- Shared folders -------------------------------------------------------------


def link(target, name):
    try:
        os.symlink(target, name, target_is_directory=Path(target).is_dir())
    except OSError:
        pytest.skip("links need more rights on this computer")


@pytest.fixture
def area(tmp_path):
    """A shared folder beside a private one."""
    shared, private = tmp_path / "shared", tmp_path / "private"
    shared.mkdir()
    private.mkdir()
    (private / "secret.k").write_text(
        "*KEYWORD\n*TITLE\nSECRET\n*PART\nSECRET PART\n"
        "         7         1         1\n*END\n")
    return shared, private


def test_names_inside_the_shared_folder(demo):
    folders = SharedFolders([demo])
    want = demo / "decks" / "tube.k"
    for name in (DECK, "decks/tube.k", str(want), f' "{DECK}" ', "DEMO/decks/tube.k"):
        assert folders.file(name) == want
    assert folders.show(want) == DECK
    assert folders.run(f"{RUN1}/d3hsp") == demo / "runs" / "loop1"
    with pytest.raises(NotShared, match="is a folder"):
        folders.file("decks")


@pytest.mark.parametrize("name", [
    "../private/secret.k", "shared/../../private/secret.k", "", "   ", "a\0b",
    "~", "~/.ssh/id_rsa", "/etc/passwd", "C:\\Windows\\win.ini", "//server/share/x.k",
    "\\\\server\\share\\x.k",
])
def test_names_outside_are_refused(area, name):
    shared, _ = area
    with pytest.raises(NotShared, match="is not in the shared folders"):
        SharedFolders([shared]).find(name)


def test_full_path_outside_is_refused_as_if_it_did_not_exist(area):
    shared, private = area
    folders = SharedFolders([shared])
    texts = []
    for name in (private / "secret.k", private / "missing.k"):
        with pytest.raises(NotShared) as error:
            folders.find(str(name))
        texts.append(str(error.value).replace(name.name, ""))
    assert texts[0] == texts[1]


def test_a_path_elsewhere_is_never_looked_up(area, monkeypatch):
    """A network path must not even be asked for: on Windows that would send
    the user's credentials to its server."""
    shared, _ = area
    looked = []
    real = os.path.realpath
    monkeypatch.setattr(
        os.path, "realpath", lambda p, **k: looked.append(str(p)) or real(p, **k))
    monkeypatch.setattr(Path, "exists", lambda p: looked.append(str(p)))
    assert not inside("//server/share/x.k", [shared])
    with pytest.raises(NotShared):
        SharedFolders([shared]).find("//server/share/x.k")
    assert not any("server" in p for p in looked)


def test_links_out_of_the_shared_folder_are_refused(area):
    shared, private = area
    link(private / "secret.k", shared / "link.k")
    link(private, shared / "folder")
    folders = SharedFolders([shared])
    for name in ("link.k", "folder", "folder/secret.k"):
        with pytest.raises(NotShared):
            folders.find(name)
    # A run folder with an output that is a link to elsewhere.
    run = shared / "run"
    run.mkdir()
    (run / "glstat").write_text("")
    (private / "d3hsp").write_text("SECRET")
    link(private / "d3hsp", run / "d3hsp")
    with pytest.raises(NotShared, match="shared/run/d3hsp is a link"):
        CrashTools(folders).check_run("run")


def test_links_inside_the_shared_folder_work(area):
    shared, _ = area
    (shared / "a").mkdir()
    (shared / "a" / "x.k").write_text("*KEYWORD\n*END\n")
    link(shared / "a", shared / "b")
    assert SharedFolders([shared]).file("shared/b/x.k") == shared / "b" / "x.k"


@pytest.mark.parametrize("how", ["relative", "absolute", "path", "transform", "link"])
def test_include_files_outside_are_not_read(area, how):
    shared, private = area
    name, before = "../private/secret.k", ""
    if how == "absolute":
        name = str(private / "secret.k")
    elif how == "path":
        name, before = "secret.k", f"*INCLUDE_PATH\n{private}\n"
    elif how == "link":
        link(private / "secret.k", shared / "s.k")
        name = "s.k"
    card = "*INCLUDE_TRANSFORM" if how == "transform" else "*INCLUDE"
    more = "\n\n\n\n" if how == "transform" else ""
    text = f"*KEYWORD\n{before}{card}\n{name}\n{more}*END\n"
    (shared / "main.k").write_text(text)
    tools = CrashTools(SharedFolders([shared]))
    everything = "\n".join([
        tools.check_deck("main.k"), tools.deck_summary("main.k"),
        tools.deck_cards("main.k", "*"), tools.find_loose_parts("main.k"),
        tools.check_unit_conversion("main.k", "mm-s-t", "mm-ms-kg")])
    assert "SECRET" not in everything
    assert "Include files" in everything and "in the folders given" in everything
    # The same deck without a limit reads the file.
    assert len(dk.read_deck(shared / "main.k").files) == 2
    assert len(dk.read_deck(shared / "main.k", within=[shared, private]).files) == 2
    assert len(dk.read_deck(shared / "main.k", within=[shared]).files) == 1


def test_include_files_in_another_shared_folder_are_read(area):
    shared, private = area
    (shared / "main.k").write_text(
        f"*KEYWORD\n*INCLUDE\n{private / 'secret.k'}\n*END\n")
    tools = CrashTools(SharedFolders([shared, private]))
    card = tools.deck_cards("shared/main.k", "PART")
    assert "SECRET PART" in card
    assert str(private) not in SharedFolders([shared, private]).hide(card)


def test_what_may_not_be_shared(tmp_path):
    home = Path.home()
    for folder in (home, home.parent, Path(home.anchor)):
        with pytest.raises(ValueError, match="share only the folder|not a folder"):
            SharedFolders([folder])
    with pytest.raises(ValueError, match="is not a folder"):
        SharedFolders([tmp_path / "missing"])
    with pytest.raises(ValueError, match="No folder"):
        SharedFolders([])


def test_folders_of_the_same_name(tmp_path):
    a, b = tmp_path / "a" / "runs", tmp_path / "b" / "runs"
    for folder in (a, b):
        folder.mkdir(parents=True)
        (folder / f"{folder.parent.name}.k").write_text("*KEYWORD\n")
    folders = SharedFolders([a, b, a])
    assert folders.names == ["runs", "runs-2"]
    assert folders.file("runs-2/b.k") == b / "b.k"
    assert folders.show(b / "b.k") == "runs-2/b.k"
    # A longer name with the same start is another folder.
    assert folders.hide(f"{a}-old/x") == f"{a}-old/x".replace(str(Path.home()), "~")


# --- Results --------------------------------------------------------------------


def test_the_faults_of_the_demo_are_found(answers):
    given = {name: text for name, (_, text) in answers[0].items()}
    assert "Missing materials: 1 IDs" in given["check_deck"]
    assert "1 deformable parts in no contact" in given["check_deck"]
    assert "matsum: not written" in given["deck_load_case"]
    assert "FAILED" in given["check_run"] and "Added mass, peak" in given["check_run"]
    assert "14 failed" in given["spot_welds"]
    assert "failed welds 0 -> 14 (+14)" in given["compare_runs"]
    assert "Front rail LH (120): 32.65 -> 29.63 kJ" in given["compare_runs"]
    assert "Toe board (220) | 0.166 -> 0.119" in given["compare_d3plots"]
    assert "Mass plate" in given["deck_cards"] and "Tube" not in given["deck_cards"]
    assert "Steel 340" in given["check_material_cards"]


def test_what_is_sent_tells_about_the_log(tools, answers):
    assert "Shared folders: demo." in tools.what_is_sent()
    assert "No log is kept" in tools.what_is_sent()
    assert "A copy of every answer is kept" in answers[0]["what_is_sent"][1]


def test_list_files(tools):
    text = tools.list_files()
    assert "Runs: 4" in text and "ISO-MME tests: 1" in text
    want = f"{RUN1}: d3hsp, d3plot, glstat, matsum, nodout, rwforc, secforc, sleout"
    assert want in text
    assert "Keyword files: 2" in text and f"{DECK} (3 kB)" in text
    only = tools.list_files("LOOP2")
    assert "Runs: 1" in only and "Keyword files: 0" in only


def test_numbers_are_those_of_the_functions(tools, demo):
    deck = dk.read_deck(demo / "decks" / "tube.k")
    summary = dk.model_summary(deck)
    # 60 mm square, 200 mm long, 1.5 mm thick, 7.85 g/cm^3
    assert summary.total_mass == pytest.approx(240 * 200 * 1.5 * 7.85e-6, rel=1e-9)
    assert summary.summary() in tools.deck_summary(DECK)
    run = loadpath.load_run(demo / "runs" / "loop1", RUN1)
    assert loadpath.energy_ranking(run).table(15) in tools.load_paths(RUN1)
    a, b = (spotweld.load_welds(demo / "runs" / f"loop{i}", f"demo/runs/loop{i}")
            for i in (1, 2))
    compared = tools.compare_runs(RUN1, [RUN2])
    assert spotweld.compare_welds(a, b).summary() in compared
    plot = d3plot.read_d3plot(demo / "runs" / "loop1")
    assert d3plot.part_table(plot).table(15) in tools.d3plot_parts(RUN1)
    spots = d3plot.hot_spots(plot, threshold=0.2)
    assert d3plot.hot_spot_table(spots) == tools.strain_hot_spots(RUN1, 0.2)
    assert tools.strain_hot_spots(RUN1, 5.0) == "No plastic strain above 5."


def cell(text, name):
    return re.search(rf"\| {re.escape(name)} \| ([-\d.]+)", text).group(1)


def test_head_injury_of_a_node(tools, demo):
    out = read_nodout(demo / "runs" / "loop1" / "nodout")
    t = out.time / 1000.0
    axes = [cfc_filter(t, to_g(out.channel(f"{c}_acceleration", 1001), "mm/ms^2"), 1000)
            for c in "xyz"]
    want = calculate_hic(t, resultant(*axes), window_ms=15.0).value
    text = tools.head_injury(RUN1, "1001")
    assert float(cell(text, "HIC15")) == pytest.approx(want, rel=1e-3)
    assert "Driver head CG" in text and "Unit system: mm-ms-kg." in text
    with pytest.raises(ValueError, match="1001 Driver head CG, 2001 B-pillar"):
        tools.head_injury(RUN1)


def test_head_injury_of_a_test(tools):
    # Half sine of (62, 8, 45) g: 77.03 g; the 3 ms clip of its middle.
    text = tools.head_injury(TEST, "11HEAD0000H3ACXP")
    peak = np.sqrt(62**2 + 8**2 + 45**2)
    assert float(cell(text, "Peak")) == pytest.approx(peak, rel=1e-3)
    clip = peak * np.cos(np.pi * 1.5 / 30.0)
    assert float(cell(text, "3 ms clip")) == pytest.approx(clip, rel=2e-3)
    with pytest.raises(ValueError, match="2 channels match"):
        tools.head_injury(TEST)
    with pytest.raises(ValueError, match="not a channel code"):
        tools.head_injury(TEST, "1001")


def test_a_coarse_output_interval_is_noticed(tmp_path):
    t = np.arange(0.0, 60.0, 1.0)  # ms: ten times too coarse
    a = np.zeros((len(t), 1, 3))
    a[:, 0, 0] = 0.5 * np.sin(np.pi * t / 60.0)
    (tmp_path / "run").mkdir()
    write_nodout(tmp_path / "run" / "nodout", t, [5], a * 0, a * 0, a)
    tools = CrashTools(SharedFolders([tmp_path]))
    text = tools.head_injury("run")
    assert "CHECK THE OUTPUT INTERVAL: one value every 1 ms" in text
    assert "Head node 5," in text
    with pytest.raises(ValueError, match="Node 5 does not move at the start"):
        tools.crash_pulse("run")


def test_crash_pulse(tools, demo):
    text = tools.crash_pulse(RUN1, "2001")
    out = read_nodout(demo / "runs" / "loop1" / "nodout")
    v = out.channel("x_velocity", 2001)
    x = out.channel("x_displacement", 2001)
    assert float(cell(text, "Initial speed")) == pytest.approx(56.0, abs=0.1)
    assert float(cell(text, "Delta-V")) == pytest.approx((v[0] - v[-1]) * 3.6, rel=5e-3)
    assert float(cell(text, "Dynamic crush")) == pytest.approx(x.max(), rel=5e-3)
    with pytest.raises(ValueError, match="Give one of the nodes"):
        tools.crash_pulse(RUN1, "17")


def test_channel_values(tools):
    text = tools.channel_values(TEST, "11CHST0000H3DSXP", points=5)
    assert "max 31 at 65 ms" in text and "| 65 | 31 |" in text
    assert text.count("\n| ") == 8  # head, rule, 5 even points and the peak
    assert "Unit system" not in text
    text = tools.channel_values(RUN1, "secforc x_force 13", points=0)
    assert "secforc x_force 13 (Front rail LH)" in text and "|" not in text
    for channel, message in (
        ("x_force", "is not '<output> <channel> <ID>'"),
        ("secforc x_force", "has 10 entities"),
        ("secforc x_force left", "is not a number"),
        ("secforc force 13", "no channel 'force'"),
        ("rcforc x_force 1", "No rcforc in demo/runs/loop1; it has d3hsp, d3plot"),
    ):
        with pytest.raises((ValueError, KeyError), match=re.escape(message)):
            tools.channel_values(RUN1, channel)
    with pytest.raises(ValueError, match="6 channels match"):
        tools.channel_values(TEST, "??HEAD*")


def test_list_channels(tools):
    assert "has: nodout, rwforc, secforc, sleout, swforc." in tools.list_channels(RUN1)
    assert "| 11HEAD0000H3ACXP |" in tools.list_channels(TEST)
    assert "| 11HEAD0000H3ACXP |" in tools.list_channels(f"{TEST}/FRONTAL1.mme")


def test_compare_channels(answers):
    # The test pulse is the run's, 4 % higher and 1.5 ms later.
    text = answers[0]["compare_channels"][1]
    assert "shift -1.5 ms" in text and "excellent" in text
    assert re.search(r"peak -3\.[789]%", text)


def test_intrusion_hint_for_the_wrong_direction(tools):
    good = tools.intrusion(RUN1, ["Toe board"], ["Rear floor"], "-x")
    assert "CHECK THE DIRECTION" not in good
    bad = tools.intrusion(RUN1, [220], ["222"], "x")
    largest = re.search(r"largest dynamic ([\d.]+)", good).group(1)
    assert f"along -x the largest value is {float(largest):.4g}" in bad
    assert "Measured from the ground" in tools.intrusion(RUN1, [120])


def test_sections_and_gaps_equal_the_library(tools, demo):
    plot = d3plot.read_d3plot(demo / "runs" / "loop1")
    cut = d3plot.section_force(plot, "Front rail LH", -600, "x")
    text = tools.section_force(RUN1, ["Front rail LH"], -600, "x", top=100)
    assert cut.summary() in text and cut.table(100) in text
    gap = d3plot.part_gap(plot, 240, 220)
    text = tools.part_gap(RUN1, ["240"], [220])
    assert gap.summary() in text and gap.table(15) in text
    everything = tools.part_gap(RUN1, ["Engine"], every=5)
    assert "Engine to all other parts" in everything and "from 0" in everything
    thick = tools.part_gap(RUN1, ["Engine"], ["Toe board"], thickness={220: 21.2})
    before = float(re.search(r"gap ([\d.]+) at the start", text).group(1))
    after = float(re.search(r"gap ([\d.]+) at the start", thick).group(1))
    assert before - after == pytest.approx(10.0, abs=0.06)


def test_wrong_units_are_noticed(tools):
    with pytest.raises(ValueError, match="100 s long, too long for a crash signal"):
        tools.head_injury(RUN1, "1001", "mm-s-t")
    text = tools.channel_values(RUN1, "secforc x_force 13", unit_system="mm-s-t")
    assert "looks like milliseconds" in text
    from crashmetrics.mcp_server.tools import _unit_note

    assert "looks like seconds" in _unit_note(0.12, "mm-ms-kg")
    assert _unit_note(0.12, "mm-s-t") == "Unit system: mm-s-t."
    assert _unit_note(120.0, "mm-ms-kg") == "Unit system: mm-ms-kg."


def test_bharat_ncap_scores(tools, answers):
    from crashmetrics.mcp_server.arguments import FrontalValues, SideValues

    driver = FrontalValues(**FRONTAL, pedal_rearward_mm=120)
    passenger = FrontalValues(**FRONTAL)
    side = SideValues(**SIDE)
    assert "4 stars" in answers[0]["bharat_ncap_2023_score"][1]
    # Head 4 (650 - 560) / (650 - 500) x 4 ... chest: 4 x (42 - 28) / (42 - 22)
    frontal = tools.bharat_ncap_2023_score(driver=driver, passenger=passenger)
    assert "chest_compression 28: 2.800" in frontal and "/ 16 points" in frontal
    assert "Side test: 14.267 / 16 points" in tools.bharat_ncap_2023_score(side=side)
    with pytest.raises(ValueError, match="both driver and passenger"):
        tools.bharat_ncap_2023_score(driver=driver)
    with pytest.raises(ValueError, match="Give driver and passenger"):
        tools.bharat_ncap_2023_score()
    text = tools.bharat_ncap_2023_frontal_test(TEST, 60, driver_modifiers={"chest": 1})
    assert "chest | 1.200" in text and "No modifiers were given" not in text
    with pytest.raises(ValueError, match="is not an ISO-MME test"):
        tools.bharat_ncap_2023_frontal_test(RUN1, 60)


def test_limits(answers):
    given = {name: text for name, (_, text) in answers[0].items()}
    assert "UN R94 (occupant): FAIL" in given["check_un_r94_occupant"]
    assert "UN R95 (driver): PASS" in given["check_un_r95_occupant"]
    assert "| mcl | 23 | <= 22 | 105% |" in given["check_ais_100_flexpli"]


@pytest.mark.parametrize("path", ["D:\\Users\\who\\x1.k", "/home/who/x1.k"])
def test_the_path_of_the_solver_run_is_not_sent(tools, tmp_path, path):
    source = tools.folders.find(RUN1) / "d3hsp"
    text = source.read_text(encoding="utf-8")
    assert "synthetic.k" in text
    (tmp_path / "d3hsp").write_text(
        text.replace("synthetic.k", path), encoding="utf-8")
    sheet = CrashTools(SharedFolders([tmp_path])).check_run(tmp_path.name)
    assert "Input: x1.k" in sheet and "who" not in sheet


def test_outputs_without_channels(tools, tmp_path):
    with pytest.raises(ValueError, match="'glstat' has no channels.*use check_run"):
        tools.list_channels(RUN1, "glstat")
    t = np.array([0.0, 0.1])
    write_nodout(tmp_path / "nodout", t, [5], *np.ones((3, 2, 1, 3)))
    with pytest.raises(ValueError, match="2 samples are too few to filter"):
        CrashTools(SharedFolders([tmp_path])).head_injury(tmp_path.name)


@pytest.mark.skipif(sys.platform != "linux", reason="names are text elsewhere")
def test_a_file_name_that_is_no_text(tmp_path):
    folder = tmp_path / "decks"
    folder.mkdir()
    with open(os.fsencode(folder) + b"/t\xfcr.k", "wb") as fh:
        fh.write(b"*KEYWORD\n*END\n")
    server = create_server([folder], log=tmp_path / "sent.txt")
    (failed, text), = ask(server, ("list_files", {}))
    assert not failed and "decks/t?r.k" in text
    assert text in (tmp_path / "sent.txt").read_text(encoding="utf-8")


def test_runs_in_other_unit_systems(tools, tmp_path):
    """The runs of the demo in mm, s, tonne give the same kN, kJ, ms and g."""
    for name in ("loop1", "loop2"):
        source, run = tools.folders.find(f"demo/runs/{name}"), tmp_path / name
        run.mkdir()
        for kind, write in (("secforc", write_secforc), ("swforc", write_swforc)):
            out = read_ascii(source / kind)
            data = {
                c: v * (1000.0 if "force" in c or c in ("axial", "shear") else 1.0)
                for c, v in out.data.items()}
            write(run / kind, replace(out, time=out.time / 1000.0, data=data))
        m = read_matsum(source / "matsum")
        write_matsum(run / "matsum", m.time / 1000.0, m.part_ids, m.part_names,
                     m.internal * 1000.0, m.kinetic * 1000.0, m.hourglass * 1000.0)
        n = read_nodout(source / "nodout")
        x, v, a = (
            np.stack([n.data[f"{c}_{q}"] for c in "xyz"], axis=2)
            for q in ("displacement", "velocity", "acceleration"))
        write_nodout(run / "nodout", n.time / 1000.0, n.ids, x, v * 1e3, a * 1e6,
                     names=n.names)
    other = CrashTools(SharedFolders([tmp_path]))
    a, b = f"{tmp_path.name}/loop1", f"{tmp_path.name}/loop2"

    def same(theirs, ours):
        plain = [
            re.sub(r"\S+/loop", "loop", text).replace("mm-s-t", "mm-ms-kg")
            for text in (theirs, ours)]
        assert plain[0] == plain[1]
        assert "CHECK" not in theirs

    same(other.load_paths(a, "mm-s-t"), tools.load_paths(RUN1))
    same(other.spot_welds(b, "mm-s-t", 6, 9), tools.spot_welds(RUN2, "mm-ms-kg", 6, 9))
    same(other.head_injury(a, "1001", "mm-s-t"), tools.head_injury(RUN1, "1001"))
    same(other.crash_pulse(a, "2001", unit_system="mm-s-t"),
         tools.crash_pulse(RUN1, "2001"))
    theirs = other.compare_runs(a, [b], "mm-s-t").partition("## Energy")[2]
    same(theirs, tools.compare_runs(RUN1, [RUN2]).partition("## Energy")[2])


def test_wrong_units_of_compared_runs(tools):
    """100 ms read as 100 s: said, and not rated for hours."""
    text = tools.compare_runs(RUN1, [RUN2], "mm-s-t")
    assert "CHECK THE UNITS: the data end at 100" in text and "ISO" not in text
    assert "ISO 18571" in tools.compare_runs(RUN1, [RUN2])
    channel = "secforc x_force 13"
    with pytest.raises(ValueError, match=r"100 s long, too long for a crash signal"):
        tools.compare_channels(RUN1, channel, RUN2, channel, unit_system="mm-s-t")
    text = tools.compare_channels(
        RUN1, channel, RUN2, channel, start_ms=0, end_ms=2000, unit_system="mm-s-t")
    assert "ISO 18571" in text and "CHECK THE UNITS" in text


def test_missing_results_are_said_not_raised(tools, tmp_path):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        source = tools.folders.find(RUN1) / "swforc"
        (tmp_path / name / "swforc").write_bytes(source.read_bytes())
    alone = CrashTools(SharedFolders([tmp_path]))
    text = alone.compare_runs("a", ["b"])
    assert text.count("Not compared:") == 2 and "failed welds 0 -> 0" in text
    with pytest.raises(ValueError, match="Give both strengths"):
        alone.spot_welds("a", axial_limit_kn=5)
    (tmp_path / "empty").mkdir()
    assert "has no time history output" in alone.list_channels("empty")


def test_cards(tools):
    assert "Steel 340" in tools.deck_cards(DECK, "MAT_*")
    many = tools.deck_cards(DECK, "*", most=2)
    assert "... 21 more" in many
    assert "more" in tools.deck_cards(DECK, "NODE")
    none = tools.deck_cards(DECK, "HOURGLASS", id=4)
    assert none.startswith("No *HOURGLASS card with ID 4. Keywords in the deck:")


def test_decks_and_outputs_are_read_again_after_a_change(demo, tmp_path):
    folder = tmp_path / "copy"
    folder.mkdir()
    for name in ("tube.k", "tube_mesh.k"):
        (folder / name).write_bytes((demo / "decks" / name).read_bytes())
    (folder / "run").mkdir()
    source = (demo / "runs" / "loop1" / "nodout").read_text()
    (folder / "run" / "nodout").write_text(source)
    tools = CrashTools(SharedFolders([folder]))
    assert "Mass plate" in tools.deck_summary("tube.k")
    assert tools._deck("tube.k") is tools._deck("copy/tube.k")
    text = (folder / "tube.k").read_text()
    (folder / "tube.k").write_text(text.replace("Mass plate", "Thicker mass plate"))
    assert "Thicker mass plate" in tools.deck_summary("tube.k")
    assert "Driver head CG" in tools.list_channels("run", "nodout")
    changed = source.replace("Driver head CG", "Passenger head CG")
    (folder / "run" / "nodout").write_text(changed)
    assert "Passenger head CG" in tools.list_channels("run", "nodout")


# --- The command ----------------------------------------------------------------


def test_command_needs_a_folder(capsys, tmp_path):
    assert main([]) == 2
    err = capsys.readouterr().err
    assert NOTICE in err and "--share-with-ai FOLDER" in err
    assert main(["--share-with-ai", str(tmp_path / "none")]) == 2
    log = str(tmp_path / "none" / "log.txt")
    assert main(["--share-with-ai", str(tmp_path), "--log", log]) == 2
    assert "folder of the log" in capsys.readouterr().err


def test_command_help_has_the_label(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--help"])
    assert stop.value.code == 0
    assert NOTICE in capsys.readouterr().out


def test_demo_command(capsys, tmp_path):
    target = tmp_path / "try"
    assert main(["--demo", str(target)]) == 0
    out = capsys.readouterr().out
    assert "decks: tube.k, tube_mesh.k" in out and "(36 files)" in out
    assert "--print-config" in out
    assert main(["--demo", str(target)]) == 2
    assert "is not empty" in capsys.readouterr().err


def configuration(capsys, *arguments):
    assert main([*arguments, "--print-config"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(NOTICE)
    blocks = [json.loads(b) for b in re.findall(r"^\{.*?^\}", out, re.M | re.S)]
    return blocks, out


def test_print_config(capsys, demo, tmp_path):
    log = tmp_path / "sent log.txt"
    blocks, out = configuration(
        capsys, "--share-with-ai", str(demo), "--share-with-ai", str(tmp_path),
        "--log", str(log))
    entry = blocks[0]["mcpServers"]["crashmetrics"]
    assert entry["command"] == sys.executable
    assert entry["args"] == [
        "-m", "crashmetrics.mcp_server", "--share-with-ai", str(demo),
        "--share-with-ai", str(tmp_path), "--log", str(log)]
    assert blocks[1]["servers"]["crashmetrics"] == {"type": "stdio", **entry}
    assert "claude mcp add crashmetrics -- " in out


def test_the_printed_configuration_starts_a_working_server(capsys, demo, tmp_path):
    """The whole way: a separate process, talked to over its input and
    output, as an AI app does."""
    log = tmp_path / "sent.txt"
    blocks, _ = configuration(
        capsys, "--share-with-ai", str(demo), "--log", str(log))
    entry = blocks[0]["mcpServers"]["crashmetrics"]

    async def talk(errors):
        start = StdioServerParameters(
            command=entry["command"], args=entry["args"], cwd=str(tmp_path))
        async with Client(stdio_client(start, errlog=errors)) as client:
            tools = (await client.list_tools()).tools
            return len(tools), await client.call_tool("check_deck", {"deck": DECK})

    with open(tmp_path / "err.txt", "w", encoding="utf-8") as errors:
        count, result = asyncio.run(talk(errors))
    assert count == len(TOOLS)
    assert "Missing materials" in result.content[0].text
    assert result.content[0].text in log.read_text(encoding="utf-8")
    said = (tmp_path / "err.txt").read_text(encoding="utf-8")
    assert NOTICE in said and "Traceback" not in said


def test_without_the_mcp_package(demo):
    """The command says what to install; crashmetrics itself works."""
    code = (
        "import sys; sys.modules['mcp'] = None; sys.modules['pydantic'] = None\n"
        "import crashmetrics.mcp_server as m\n"
        "print(m.LABEL)\n"
        f"raise SystemExit(m.main(['--share-with-ai', {str(demo)!r}]))")
    run = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, encoding="utf-8",
        check=False)
    assert run.returncode == 2 and run.stdout.strip() == LABEL
    assert 'pip install "crashmetrics[mcp]"' in run.stderr


def test_unknown_name():
    import crashmetrics.mcp_server as m

    with pytest.raises(AttributeError, match="no attribute 'nothing'"):
        m.nothing


# --- The documentation ------------------------------------------------------------

ROOT = Path(__file__).resolve().parents[1]


def page(name):
    return (ROOT / name).read_text(encoding="utf-8")


@pytest.mark.parametrize("name", [
    "README.md", "CONTRIBUTING.md", "SECURITY.md", "CHANGELOG.md", "mkdocs.yml",
    "includes/mcp-data-label.md", "docs/index.md", "docs/protocol-notes.md",
    "docs/getting-started/installation.md", "docs/guides/index.md",
    "docs/reference/index.md", "docs/reference/mcp_server.md", "examples/README.md",
    "examples/39_mcp_server.py", "examples/expected/39_mcp_server.txt",
])
def test_every_page_about_the_server_has_the_label(name):
    assert LABEL.lower() in " ".join(page(name).lower().split())


def test_the_package_says_it_too():
    import crashmetrics.mcp_server as m

    assert LABEL in m.__doc__ and LABEL in main.__globals__["NOTICE"]


def test_the_guide_lists_every_tool_and_what_it_sends():
    guide = page("docs/guides/mcp-server.md")
    assert '--8<-- "includes/mcp-data-label.md"' in guide
    rows = re.findall(r"^\| `(\w+)` \| (.+) \| (.+) \|$", guide, re.M)
    assert rows == [(t.name, t.title, t.sends) for t in TOOLS]


def test_the_number_of_tools_in_the_documentation():
    for name in ("README.md", "docs/index.md", "docs/reference/index.md"):
        counts = re.findall(r"(\d+) (?:read-only )?tools", page(name))
        assert counts and set(counts) == {str(len(TOOLS))}, name


def test_commands_in_the_documentation_exist():
    with pytest.raises(SystemExit):
        main(["--share-with-ai"])
    text = page("README.md") + page("docs/guides/mcp-server.md")
    used = set(re.findall(r"crashmetrics-mcp[^\n`]*?(--[\w-]+)", text))
    used |= set(re.findall(r"(--(?:share-with-ai|log|print-config|demo)\b)", text))
    assert used == {"--share-with-ai", "--log", "--print-config", "--demo"}
