"""Made-up crash data to try crashmetrics with: nothing confidential.

`write_demo` writes four runs, a keyword deck and a dummy test with known
faults (`FAULTS`). The commands ``crashmetrics-report --demo`` and
``crashmetrics-mcp --demo`` use it.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from crashmetrics.bncap_channels import HYBRID3_ISOMME
from crashmetrics.d3plot.car import write_car_run
from crashmetrics.d3plot.reader import read_d3plot
from crashmetrics.isomme import write_isomme
from crashmetrics.synthetic import (
    FrontalRun,
    frontal_model,
    simulate,
    write_glstat,
    write_matsum,
    write_messag,
    write_nodout,
    write_rwforc,
)

__all__ = ["FAULTS", "write_demo"]

FAULTS = {
    "decks/tube.k": "part 2 uses material 3, which is not defined, and is in no "
    "contact; matsum is not written",
    "runs/loop2": "the flange welds of the left front rail are too weak and unzip; "
    "the thicker toe board reduces the intrusion",
    "runs/loop3": "a poor model: too much added mass and hourglass energy, negative "
    "contact energy",
    "runs/failed1": "stops at 42 ms: the left front rail becomes unstable",
}
"""What is wrong where, for the one who looks for it."""

FloatArray = NDArray[np.float64]

HEAD, B_PILLAR = 1001, 2001
_TITLE = "Synthetic frontal crash (made-up data)"


def write_demo(folder: str | Path) -> Path:
    """Write the demo data into a new or empty folder; returns the folder.

    ``runs/failed1``: the same crash, stopped by an error. ``runs/loop1`` to
    ``loop3``: a synthetic frontal crash (d3hsp, glstat,
    matsum, secforc, swforc, sleout, rwforc, nodout) with the d3plot of a
    made-up car. ``decks/tube.k``: a crush tube. ``tests/FRONTAL1``: Hybrid III
    driver and passenger and a B-pillar pulse as ISO-MME.
    """
    root = Path(folder).expanduser().resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise ValueError(f"{folder} is not empty; name a new folder.")
    for name, variant, toe_board in (
        ("loop1", "baseline", 1.2),
        ("loop2", "weak_welds_front_rail_lh", 1.5),
        ("loop3", "poor_model_quality", 1.2),
    ):
        run = simulate(frontal_model(variant))
        folder_of_run = root / "runs" / name
        run.write(folder_of_run)
        write_car_run(folder_of_run, run, toe_board_thickness=toe_board)
        _write_nodes(folder_of_run / "nodout", run)
        t = np.arange(0.0, run.time[-1] + 1e-9, 0.1)
        write_rwforc(
            folder_of_run / "rwforc",
            t,
            np.interp(t, run.time, run.wall_force),
            {1: "Barrier"},
            title=_TITLE,
        )
        if name == "loop1":
            _write_test(root / "tests", run)
    _write_failed_run(root / "runs" / "failed1")
    _write_deck(root / "decks")
    return root


def _write_failed_run(folder: Path) -> None:
    """The crash of loop1 until 42 ms, when the left front rail (part 120) has
    become unstable: its energies grow without reason, the time step falls, and
    LS-DYNA finds nodes of the rail with out-of-range velocities."""
    end, part = 42.0, 120
    model = frontal_model("baseline")
    run = simulate(replace(model, quality=replace(model.quality, error_at=end)))
    run.write(folder)
    log = folder / "d3hsp"  # its message would be of another error
    text = log.read_text(encoding="utf-8")
    start, stop = text.index(" *** Error"), text.index(" E r r o r")
    log.write_text(text[:start] + text[stop:], encoding="utf-8")
    write_car_run(folder, run, end_time=end, states=15)
    plot = read_d3plot(folder)
    rail = plot.elements("shell", part)
    nodes = plot.node_ids[np.unique(rail.nodes)[200:203]]

    t = np.arange(0.0, end + 1e-9, 0.5)
    g, p = run.global_energies(t), run.part_energies(t)
    wrong = np.where(t > end - 1.2, np.exp(2.2 * (t - end + 1.2)) - 1.0, 0.0)
    column = list(p.part_ids).index(part)
    internal, kinetic = p.internal.copy(), np.array(p.kinetic)
    internal[:, column] += 12e3 * wrong
    kinetic[:, column] += 5e3 * wrong
    step = np.full(len(t), model.quality.timestep)
    step[-3:] *= (0.8, 0.5, 0.2)
    total = g.total_energy() + 17e3 * wrong
    blown = replace(
        g, internal=g.internal + 12e3 * wrong, kinetic=g.kinetic + 5e3 * wrong,
        total=total, energy_ratio=total / total[0], time_step=step,
    )
    write_glstat(folder / "glstat", blown, title=_TITLE,
                 controlling=("shell", int(rail.ids[150]), part))
    write_matsum(folder / "matsum", t, p.part_ids, p.part_names, internal, kinetic,
                 p.hourglass, title=_TITLE)
    write_messag(
        folder / "messag",
        end_time=float(run.time[-1]),
        steps=[(int(1000 * x) + 1, float(x), float(dt))
               for x, dt in zip(t[::4], step[::4], strict=True)]
        + [(42150, end, float(step[-1]))],
        messages=[
            ("Warning", 20282, "STR+282",
             ["warpage angle of element ID= 2200017 is computed as 2.1E+01 degrees."]),
            *(("Error", 40500, "SOL+500",
               [f"Node #{n} has out-of-range velocities"]) for n in nodes.tolist()),
        ],
    )


def _pulse(t: FloatArray, peak: float, start: float, width: float) -> FloatArray:
    """Half a sine from ``start`` over ``width`` (ms)."""
    phase = (t - start) / width
    return np.where((phase > 0) & (phase < 1), peak * np.sin(np.pi * phase), 0.0)


def _write_nodes(path: Path, run: FrontalRun) -> None:
    """Driver head and B-pillar base (mm, ms), one state every 0.1 ms."""
    t = np.arange(0.0, run.time[-1] + 1e-9, 0.1)
    shape = (len(t), 2, 3)
    x, v, a = np.zeros(shape), np.zeros(shape), np.zeros(shape)
    g = 9.80665e-3  # mm/ms^2
    a[:, 0, 0] = -g * _pulse(t, 58.0, 55.0, 32.0)
    a[:, 0, 2] = g * _pulse(t, 31.0, 58.0, 30.0)
    v[:, 0, 0] = run.velocity[0] + _integral(t, a[:, 0, 0])
    v[:, 0, 2] = _integral(t, a[:, 0, 2])
    x[:, 0] = np.column_stack([_integral(t, v[:, 0, k]) for k in range(3)])
    a[:, 1, 0] = -g * np.interp(t, run.time, run.deceleration)
    v[:, 1, 0] = np.interp(t, run.time, run.velocity)
    x[:, 1, 0] = np.interp(t, run.time, run.displacement)
    names = {HEAD: "Driver head CG", B_PILLAR: "B-pillar base LH"}
    write_nodout(path, t, list(names), x, v, a, names=names, title=_TITLE)


def _integral(t: FloatArray, y: FloatArray) -> FloatArray:
    steps = 0.5 * (y[1:] + y[:-1]) * np.diff(t)
    return np.concatenate([[0.0], np.cumsum(steps)])


def _write_test(folder: Path, run: FrontalRun) -> None:
    """A dummy test at 10 kHz: the pulse of the run, a little later and
    stronger, and two Hybrid III."""
    t = np.arange(0.0, 150.0, 0.1)
    channels: dict[str, tuple[FloatArray, FloatArray]] = {}
    units: dict[str, str] = {}
    pulse = np.interp(t - 1.5, run.time, run.deceleration, right=0.0)
    channels["10BPILLE0000ACXP"] = (t / 1000.0, -1.04 * pulse)
    units["10BPILLE0000ACXP"] = "g"
    for position, k in (("1", 1.0), ("3", 0.72)):
        peaks = {
            "head_ax": (-62.0, 60.0, 30.0, "g"),
            "head_ay": (8.0, 60.0, 30.0, "g"),
            "head_az": (45.0, 60.0, 30.0, "g"),
            "neck_fx": (-800.0, 55.0, 35.0, "N"),
            "neck_fz": (2100.0, 55.0, 40.0, "N"),
            "neck_my": (-25.0, 60.0, 30.0, "Nm"),
            "chest_deflection": (31.0, 40.0, 50.0, "mm"),
        }
        for leg, m in (("left", 1.0), ("right", 0.9)):
            peaks[f"femur_fz_{leg}"] = (-3200.0 * m, 35.0, 25.0, "N")
            peaks[f"knee_{leg}"] = (-3.0 * m, 35.0, 25.0, "mm")
            peaks[f"tibia_{leg}_upper_mx"] = (40.0 * m, 35.0, 25.0, "Nm")
            peaks[f"tibia_{leg}_upper_my"] = (70.0 * m, 35.0, 25.0, "Nm")
            peaks[f"tibia_{leg}_upper_fz"] = (-2600.0 * m, 35.0, 25.0, "N")
        for name, (peak, start, width, unit) in peaks.items():
            code = f"1{position}{HYBRID3_ISOMME[name].replace('?', '0')}P"
            channels[code] = (t / 1000.0, _pulse(t, k * peak, start, width))
            units[code] = unit
    header = {"Test type": "Frontal offset, 64 km/h (made-up data)"}
    write_isomme(folder, "FRONTAL1", channels, units, header=header)


# --- The deck -------------------------------------------------------------------

_DECK = """\
*KEYWORD
*TITLE
Crush tube against a rigid wall (made-up data, mm ms kg kN)
*CONTROL_TERMINATION
$#  endtim    endcyc     dtmin    endeng    endmas
      20.0
*CONTROL_TIMESTEP
$#  dtinit    tssfac
       0.0       0.9
*CONTROL_ENERGY
$#    hgen      rwen    slnten     rylen
         2         2         2         1
*DATABASE_GLSTAT
       0.1
*DATABASE_RWFORC
       0.1
*DATABASE_BINARY_D3PLOT
       1.0
*PART
Tube
$#     pid     secid       mid
         1         1         1
*PART
Mass plate
$#     pid     secid       mid
         2         2         3
*SECTION_SHELL_TITLE
Tube 1.5 mm
$#   secid    elform      shrf       nip
         1        16     0.833         5
$#      t1        t2        t3        t4
       1.5       1.5       1.5       1.5
*SECTION_SHELL_TITLE
Plate 20 mm
$#   secid    elform      shrf       nip
         2        16     0.833         5
$#      t1        t2        t3        t4
      20.0      20.0      20.0      20.0
*MAT_PIECEWISE_LINEAR_PLASTICITY_TITLE
Steel 340 (made up)
$#     mid        ro         e        pr      sigy      etan      fail      tdel
         1   7.85E-6     210.0       0.3      0.34       0.0       0.0       0.0
$#       c         p      lcss      lcsr        vp
       0.0       0.0       100         0       0.0
$#    eps1      eps2      eps3      eps4      eps5      eps6      eps7      eps8
       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0
$#     es1       es2       es3       es4       es5       es6       es7       es8
       0.0       0.0       0.0       0.0       0.0       0.0       0.0       0.0
*DEFINE_CURVE_TITLE
Steel 340 hardening
$#    lcid      sidr       sfa       sfo      offa      offo    dattyp
       100         0       1.0       1.0       0.0       0.0         0
$#                a1                  o1
                 0.0                0.34
                0.05                0.42
                 0.1                0.46
                 0.2                0.51
                 0.5                0.58
                 1.0                0.63
*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID
$#     cid                                                                 title
         1Tube self contact
$#   surfa     surfb  surfatyp  surfbtyp
         1         0         3         0
$#      fs        fd
       0.2       0.2

*RIGIDWALL_PLANAR_ID
$#      id                                                                 title
         1Barrier
$#    nsid    nsidex     boxid
         0         0         0
$#      xt        yt        zt        xh        yh        zh      fric
       0.0       0.0      -1.0       0.0       0.0       0.0       0.2
*INITIAL_VELOCITY_GENERATION
$#      id      styp     omega        vx        vy        vz
         0         0       0.0       0.0       0.0     -10.0
$#      xc        yc        zc        nx        ny        nz     phase

*INCLUDE
tube_mesh.k
*END
"""


def _write_deck(folder: Path) -> None:
    """A square tube of 60 mm and 200 mm length with a plate on top."""
    folder.mkdir(parents=True, exist_ok=True)
    side, step, rows = 60, 10, 20
    n = side // step
    ring = (
        [(i * step, 0) for i in range(n)]
        + [(side, i * step) for i in range(n)]
        + [(side - i * step, side) for i in range(n)]
        + [(0, side - i * step) for i in range(n)]
    )
    m = len(ring)
    nodes = [(x, y, k * step) for k in range(rows + 1) for x, y in ring]
    shells = [
        (1, k * m + i, k * m + (i + 1) % m, (k + 1) * m + (i + 1) % m, (k + 1) * m + i)
        for k in range(rows)
        for i in range(m)
    ]
    inner = {(x, y): rows * m + i for i, (x, y) in enumerate(ring)}
    for x in range(step, side, step):
        for y in range(step, side, step):
            inner[x, y] = len(nodes)
            nodes.append((x, y, rows * step))
    for x in range(0, side, step):
        for y in range(0, side, step):
            a, b = inner[x, y], inner[x + step, y]
            c, d = inner[x + step, y + step], inner[x, y + step]
            shells.append((2, a, b, c, d))
    lines = ["*KEYWORD", "*NODE"]
    for i, (x, y, z) in enumerate(nodes, start=1):
        lines.append(f"{i:8d}{x:16.1f}{y:16.1f}{z:16.1f}")
    lines.append("*ELEMENT_SHELL")
    for i, (part, *corner) in enumerate(shells, start=1):
        lines.append(f"{i:8d}{part:8d}" + "".join(f"{c + 1:8d}" for c in corner))
    lines.append("*END")
    for name, text in (("tube.k", _DECK), ("tube_mesh.k", "\n".join(lines) + "\n")):
        (folder / name).write_text(text, encoding="utf-8", newline="\n")
