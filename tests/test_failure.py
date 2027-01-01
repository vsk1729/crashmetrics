"""Why a run failed: the logs, the results, and the part behind it.

The messages are written in the layouts of public logs and support pages
(docs/protocol-notes.md); runs that failed are made up.
"""

import os
import time

import numpy as np
import pytest

from crashmetrics.energy_check import GlobalEnergies
from crashmetrics.failure import diagnose_run, main
from crashmetrics.solverlog import read_solver_log
from crashmetrics.synthetic import write_glstat, write_matsum, write_messag

OLD = time.time() - 86_400
STEPS = [(1, 0.0, 1e-3), (5000, 5.0, 1e-3), (10_000, 10.0, 1e-3)]


def age(folder):
    """As if the run had ended yesterday."""
    for p in folder.iterdir():
        os.utime(p, (OLD, OLD))
    return folder


def log(folder, *messages, **options):
    folder.mkdir(parents=True, exist_ok=True)
    options = {"end_time": 100.0, "steps": STEPS, **options}
    write_messag(folder / options.pop("name", "messag"), messages=messages, **options)
    return age(folder)


def energies(folder, blow_up=0.0, *, step=None, added=None, drift=None, parts=True):
    """A crash pulse until 40 ms; part 2 gains ``blow_up`` J in the last steps."""
    folder.mkdir(parents=True, exist_ok=True)
    t = np.arange(0.0, 40.01, 0.5)
    ie = 50e3 * np.sin(np.pi * t / 80.0) ** 2
    ke = 100e3 - ie
    extra = np.zeros(len(t))
    extra[-2:] = (0.3 * blow_up, blow_up)
    ratio = (100e3 + extra) / 100e3 if drift is None else 1.0 + drift * t / t[-1]
    write_glstat(
        folder / "glstat",
        GlobalEnergies(
            t, ke, ie + extra, total=100e3 + extra, energy_ratio=ratio,
            time_step=np.full(len(t), 1e-3) if step is None else step(t),
            added_mass=None if added is None else added(t) * 10,
            added_mass_percent=None if added is None else added(t)),
        controlling=("solid", 2007, 2))
    if parts:
        shares = np.stack([0.7 * ie, 0.3 * ie + extra], axis=1)
        write_matsum(folder / "matsum", t, [1, 2], {1: "Rail", 2: "Foam block"}, shares)
    return age(folder)


# --- What LS-DYNA says --------------------------------------------------------

KNOWN = [
    (40509, "SOL+509", ["negative volume in solid element # 2561081 cycle 76750"],
     "negative_volume"),
    (40510, "SOL+510", ["complex sound speed in solid element # 454577 cycle 3490"],
     "sound_speed"),
    (40500, "SOL+500", ["Node #275500 has out-of-range velocities"], "out_of_range"),
    (60004, "IMP+4", ["*  -  FATAL ERROR  -  *",
                      "*  Nonlinear solver failed to find equilibrium.  *"],
     "no_equilibrium"),
    (20975, "STR+975", ["in control volume initialization-possibly",
                        "looking for flat polygon to cover airbag",
                        "hole control volume number= 1"], "airbag_volume"),
    (10246, "KEY+246", ["line contains improperly formatted data",
                        "reading *ALE_STRUCTURED_MESH cards",
                        "At line# 131 of file"], "card_format"),
    (10183, "KEY+183", ["Part 3 not defined"], "not_defined"),
    (10157, "KEY+157", ["MAT 2 is not found"], "not_defined"),
    (70021, "OTH+21", ["Memory is set 28889386 words short"], "memory"),
    (70022, "OTH+22", ["Please contact Livermore Software Technology"], "license"),
]


@pytest.mark.parametrize(("number", "code", "text", "cause"), KNOWN)
def test_known_messages(tmp_path, number, code, text, cause):
    d = diagnose_run(log(tmp_path / "run", ("Error", number, code, text)))
    assert d.state == "error" and d.failed
    assert d.cause.name == cause and d.cause.basis == "stated by LS-DYNA"
    assert f"Error {number} ({code}): " in d.cause.message
    assert "*  " not in d.cause.message
    assert d.cause.checks and "ERROR TERMINATION at time 10 of 100, 10%" in d.summary()


def test_a_message_that_is_not_known_keeps_its_words(tmp_path):
    d = diagnose_run(log(tmp_path / "run", (
        "Error", 20450, "STR+450",
        ["Material model 72 (CONCRETE_DAMAGE)", "Only eos 8 is valid"]),
        ("Error", 20018, "STR+18", ["input phase completed with 1 fatal errors"]),
        steps=()))
    assert len(d.causes) == 1  # 20018 only counts
    assert d.cause.title == "Error while setting up the model"
    assert "Only eos 8 is valid" in d.cause.message
    assert "ERROR TERMINATION before the first time step" in d.summary()


@pytest.mark.parametrize(("line", "cause", "state"), [
    ("termination due to mass increase", "mass_increase", "error"),
    ("termination due to out-of-range forces", "out_of_range", "error"),
    ("termination due to sense switch: stop", "stopped_by_hand", "stopped early"),
    ("kill file detected - terminating", "stopped_by_hand", "stopped early"),
])
def test_lines_without_a_number(tmp_path, line, cause, state):
    folder = log(tmp_path / "run")
    path = folder / "messag"
    text = path.read_text().replace(
        " E r r o r",
        f" *** {line} ***\n    number of nodes   2\n   101   102\n\n E r r o r")
    path.write_text(text)
    d = diagnose_run(folder)
    assert (d.cause.name, d.state) == (cause, state)
    if cause == "out_of_range":
        assert d.log.stops[0].nodes == (101, 102)


def test_a_normal_ending_that_is_none(tmp_path):
    """Public runs end with 'N o r m a l' after a kill file and at ENDCYC."""
    folder = log(tmp_path / "run", ending="normal")
    path = folder / "messag"
    whole = path.read_text()
    path.write_text(whole.replace("time reached", "cycle reached"))
    d = diagnose_run(folder)
    assert d.state == "stopped early" and d.cause.name == "cycle_limit"
    path.write_text(whole)  # 10 of 100 ms
    d = diagnose_run(folder)
    assert d.state == "stopped early" and d.cause.basis == "not known"
    done = diagnose_run(log(tmp_path / "done", ending="normal", end_time=10.0))
    assert done.state == "finished" and not done.failed and not done.causes
    small = diagnose_run(log(tmp_path / "small", (
        "Warning", 40041, "SOL+41", ["reached minimum step"]), ending="normal"))
    assert small.state == "stopped early" and small.cause.name == "time_step_limit"


def test_all_processors_count_and_the_first_cycle_leads(tmp_path):
    folder = tmp_path / "run"
    velocity = ("Error", 40500, "SOL+500",
                ["Node #7 has out-of-range velocities cycle 90"])
    volume = ("Error", 40509, "SOL+509",
              ["negative volume in solid element # 5 cycle 80"])
    log(folder, name="mes0000", ending="")
    log(folder, velocity, name="mes0001", steps=())
    log(folder, volume, volume, name="mes0002", steps=())
    d = diagnose_run(folder)
    assert [c.name for c in d.causes] == ["negative_volume", "out_of_range"]
    assert d.causes[0].count == 1 and d.log.counts["error", 40509] == 2
    assert d.state == "error" and d.time == 10.0
    assert d.files == ("mes0000", "mes0001", "mes0002")


def test_at_the_start_the_mesh_is_to_blame(tmp_path):
    d = diagnose_run(log(tmp_path / "run", (
        "Error", 40509, "SOL+509",
        ["negative volume in solid element # 49221 cycle 1"])))
    assert "at the very start" in d.cause.why


# --- What the system says -------------------------------------------------------


@pytest.mark.parametrize(("line", "cause"), [
    ('run.sh: line 24: 30177 Killed                  "$LSDYNA" i=main.k', "killed"),
    ("slurmstepd: error: *** JOB 71 CANCELLED AT 2026-11-02 DUE TO TIME LIMIT ***",
     "time_limit"),
    ("slurmstepd: error: Detected 1 oom-kill event(s) in StepId=71.batch.", "memory"),
    ("=>> PBS: job killed: walltime 3600 exceeded limit 3600", "time_limit"),
    ("forrtl: No space left on device", "disk"),
    ("forrtl: severe (174): SIGSEGV, segmentation fault occurred", "crash"),
])
def test_killed_from_outside(tmp_path, line, cause):
    folder = log(tmp_path / "run", ending="")
    (folder / "slurm-71.out").write_text(line + "\n")
    d = diagnose_run(age(folder))
    assert d.state == "no ending" and len(d.causes) == 1
    assert d.cause.name == cause and d.cause.basis == "stated by the system"
    assert d.cause.message == line


def test_nothing_says_why(tmp_path):
    folder = log(tmp_path / "run", ending="")
    d = diagnose_run(folder)
    assert d.cause.name == "no_ending" and d.cause.basis == "not known"
    os.utime(folder / "messag")
    assert diagnose_run(folder).cause.name == "running"
    d = diagnose_run(log(tmp_path / "silent"))
    assert d.state == "error" and d.cause.name == "no_reason"


def test_other_programs_and_licence_chatter_do_not_count(tmp_path):
    """Both are in public logs of runs that went well."""
    chatter = ("[license/error] *** ANSYS LICENSE MANAGER ERROR\n"
               "lspp412_mesa: line 8: 19966 Segmentation fault $DN/lsprepost\n")
    folder = log(tmp_path / "run", ending="")
    (folder / "job.log").write_text(chatter)
    assert diagnose_run(age(folder)).cause.name == "no_ending"
    alone = tmp_path / "alone"
    alone.mkdir()
    (alone / "job.log").write_text(
        " *** License problem ***\n Network license:\n"
        " *** Error License client cannot find any servers to talk to.\n")
    d = diagnose_run(age(alone))
    assert d.cause.name == "license" and len(d.causes) == 1


def test_the_last_run_of_a_log_counts(tmp_path):
    folder = log(tmp_path / "run", (
        "Error", 40509, "SOL+509", ["negative volume in solid element # 1 cycle 5"]))
    first = (folder / "messag").read_text()
    log(folder, ending="normal", end_time=10.0)
    (folder / "messag").write_text(first + (folder / "messag").read_text())
    d = diagnose_run(folder)
    assert d.state == "finished" and "2 runs" in d.notes[0]


def test_job_output_of_another_run_is_not_mixed_in(tmp_path):
    folder = log(tmp_path / "run", ending="")
    log(folder, name="run.log", ending="normal", end_time=10.0,
        steps=[(1, 0.0, 1e-3), (900_000, 900.0, 1e-3)])
    d = read_solver_log(folder)
    assert d.last_time == 10.0 and d.settings["end_time"] == 100.0


# --- What the results show --------------------------------------------------------


def test_part_with_the_energy_jump(tmp_path):
    folder = log(energies(tmp_path / "run", 90e3), ending="")
    d = diagnose_run(folder)
    assert [c.name for c in d.causes] == ["no_ending", "unstable"]
    assert d.causes[1].basis == "concluded from the results"
    assert d.suspects[0].label == "part 2 (Foam block)"
    assert any("internal energy of part 2 (Foam block) jumps by 63%" in e
               for e in d.evidence), d.evidence


def test_a_sound_run_shows_nothing(tmp_path):
    d = diagnose_run(log(energies(tmp_path / "run"), ending=""))
    assert not d.suspects and [c.name for c in d.causes] == ["no_ending"]
    assert "look normal up to the last output at time 40" in d.evidence[0]


def test_a_slow_drift_is_not_a_failure(tmp_path):
    d = diagnose_run(log(energies(tmp_path / "run", drift=0.8), ending=""))
    assert [c.name for c in d.causes] == ["no_ending"]
    assert "drifted for long" in d.evidence[0]


def test_time_step_and_its_element(tmp_path):
    def falling(t):
        return np.where(t > 39, 1e-4, 1e-3)

    d = diagnose_run(log(energies(tmp_path / "run", step=falling), ending=""))
    assert d.causes[1].name == "time_step" and d.suspects[0].part_id == 2
    assert "Solid 2007 of part 2 (Foam block) controls it" in " ".join(d.evidence)
    below = diagnose_run(log(energies(tmp_path / "below"), ending="",
                             steps=[*STEPS, (10_100, 40.0, -2.31e-7)]))
    assert below.causes[1].name == "unstable"
    assert "-2.31e-07: not possible" in " ".join(below.evidence)


def test_added_mass(tmp_path):
    def growing(t):
        return 1.0 + 9.0 * (t / 40.0) ** 4

    d = diagnose_run(log(energies(tmp_path / "run", added=growing), ending=""))
    assert d.causes[1].name == "mass_increase"
    assert "added 10 % to the model mass (1 % at the start)" in " ".join(d.evidence)


def test_results_without_a_log(tmp_path):
    d = diagnose_run(energies(tmp_path / "run", 90e3))
    assert d.state == "no log" and d.time == 40.0 and d.cause.name == "unstable"
    d = diagnose_run(energies(tmp_path / "calm"))
    assert d.cause.name == "no_log" and d.cause.basis == "not known"
    empty = tmp_path / "empty"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match="No LS-DYNA log"):
        diagnose_run(empty)
    with pytest.raises(FileNotFoundError, match="not a folder"):
        diagnose_run(tmp_path / "nowhere")


# --- Which part --------------------------------------------------------------------

DECK = """*KEYWORD
*PART
Foam block
         9         1         1
*ELEMENT_SOLID
      51       9       1       2       3       4       5       6       7       8
*NODE
       1             0.0             0.0             0.0
*END
"""


def test_part_from_the_deck(tmp_path):
    messages = (
        ("Error", 40509, "SOL+509", ["negative volume in solid element # 51 cycle 80"]),
        ("Error", 40500, "SOL+500", ["Node #6 has out-of-range velocities"]))
    folder = log(tmp_path / "run", *messages)
    d = diagnose_run(folder)
    assert not d.suspects and "solid 51 is not known" in " ".join(d.evidence)
    other = tmp_path / "decks" / "car.k"
    other.parent.mkdir()
    other.write_text(DECK)
    (folder / "synthetic.k").write_text(DECK)  # the input file the log names
    for given in (other, None):
        d = diagnose_run(folder, given)
        (suspect,) = d.suspects
        assert suspect.label == "part 9 (Foam block)"
        assert suspect.reasons == ("1 element named in the messages",
                                   "has 1 node named in the messages")
    assert "synthetic.k" in d.files


def test_deleted_elements_are_counted(tmp_path):
    folder = log(tmp_path / "run", ending="")
    (folder / "synthetic.k").write_text(DECK)
    with (folder / "messag").open("a") as fh:
        fh.write(" solid element       51 failed at time  1.7441E-01\n")
    d = diagnose_run(age(folder))
    assert d.evidence == ("1 element failed and was deleted before the end "
                          "(1 in part 9 (Foam block)).",)


def test_the_failed_demo_run(demo_folder, capsys):
    d = diagnose_run(demo_folder / "runs" / "failed1")
    assert d.state == "error" and (d.time, d.end_time) == (42.0, 100.0)
    assert d.cause.name == "out_of_range" and d.cause.count == 3
    assert [s.part_id for s in d.suspects] == [120]
    assert len(d.suspects[0].reasons) == 4 and "d3plot" in d.files
    healthy = demo_folder / "runs" / "loop1"
    assert not diagnose_run(healthy).failed
    assert main([str(healthy)]) == 0
    assert "finished normally at time 100 of 100" in capsys.readouterr().out
    assert main([str(healthy), str(demo_folder / "runs" / "failed1")]) == 1
    assert "Look first at:\n  part 120 (Front rail LH)" in capsys.readouterr().out
    assert main([str(demo_folder / "nowhere")]) == 2
    assert "ERROR" in capsys.readouterr().err


def test_tool_keeps_folders_to_itself(tmp_path):
    pytest.importorskip("mcp.server.mcpserver")
    from crashmetrics.mcp_server import CrashTools, SharedFolders

    area = tmp_path / "area"
    for k, path in enumerate((r"F:\Caleb\secret\car.k", "/home/caleb/secret/car.k")):
        log(area / f"run{k}", ("Error", 10246, "KEY+246", [
            "line contains improperly formatted data", "At line# 131 of file", path]))
    tools = CrashTools(SharedFolders([area]))
    for k in range(2):
        text = tools.why_run_failed(f"area/run{k}")
        assert "file car.k" in text and "aleb" not in text and "secret" not in text
    (area / "car.k").write_text(DECK)
    log(area / "run", ("Error", 40509, "SOL+509",
                       ["negative volume in solid element # 51"]))
    assert "part 9 (Foam block)" in tools.why_run_failed("area/run", "area/car.k")
    outside = tmp_path / "other.k"
    outside.write_text(DECK)
    with pytest.raises(ValueError):
        tools.why_run_failed("area/run", str(outside))
