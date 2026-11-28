"""Homologation strength checks: UN R14, R17, R21 and R12, from CAE or test.

These are the static and low-speed tests a crash CAE team runs for
every vehicle programme: seat belt anchorage pulls, seat and head
restraint strength, head impact on interior parts and on the steering
wheel. Each function checks one test against one series of the
Regulation, and its name says which: ``check_r14_09`` is UN R14, 09
series of amendments. When a Regulation gets a new series, a new
function is added next to the old one, so results stay reproducible.

- UN R14, 09 series: `r14_09_test_loads`, `check_r14_09`: safety-belt
  anchorage pull test (6.3, 6.4, 7.1).
- UN R17, 08 series: `check_r17_08_seat_back` (530 N m about the R
  point, 6.2, 5.15), `check_r17_08_deceleration` (20 g for 30 ms, 6.3,
  5.2.5, 5.2.6), `check_r17_08_head_restraint` (6.4.3, 5.12, 5.13),
  `check_r17_08_energy_dissipation` (rear of seat, 5.2.3.1),
  `check_r17_08_luggage` (5.16.1).
- UN R21, 01 series: `check_r21_01_energy_dissipation` (headform,
  Annex 4), `check_r21_01_projection` (projections under 37.8 daN,
  5.1.5, 5.3.2.2, 5.5.1.2.3).
- UN R12, 04 series: `check_r12_04_frontal` (steering column
  displacement, 5.1), `check_r12_04_body_block` (5.2),
  `check_r12_04_headform` (5.3).

India: AIS-096 follows UN R12; for R14, R17 and R21 check the AIS
standard and revision in force for any differences.

Sources (the series named above; see the protocol notes): UN R14 as
published in the EU Official Journal (L 324, 13.12.2019, 09 series);
UN R12 (04 series), R17 (08 series) and R21 (01 series) in the
consolidated English texts of Japan's Ministry of Land, Infrastructure,
Transport and Tourism. Later series of R17 (09 to 11) exist and are not
covered yet.

Every check returns the `crashmetrics.homologation.ComplianceResult`
used for UN R94, R95 and R135: per requirement the value, limit,
utilisation, pass/fail and paragraph. A requirement whose input is not
given is listed as not assessed.

Units: time s, forces N, moments N m, lengths and displacements mm,
accelerations g. Time histories are ``(time, signal)`` arrays as a CAE
run or a test gives them (rcforc, secforc, nodout, test channels).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray

from crashmetrics.acceleration import exceedance_duration
from crashmetrics.homologation import ComplianceResult, Requirement
from crashmetrics.signals import cfc_filter

__all__ = [
    "R12_04",
    "R14_09",
    "R17_08",
    "R21_01",
    "check_r12_04_body_block",
    "check_r12_04_frontal",
    "check_r12_04_headform",
    "check_r14_09",
    "check_r17_08_deceleration",
    "check_r17_08_energy_dissipation",
    "check_r17_08_head_restraint",
    "check_r17_08_luggage",
    "check_r17_08_seat_back",
    "check_r21_01_energy_dissipation",
    "check_r21_01_projection",
    "r14_09_test_loads",
]

G = 9.80665
FloatArray = NDArray[np.float64]


# --- Limits, by Regulation and series -------------------------------------------


@dataclass(frozen=True)
class R14Loads:
    """Test loads of one vehicle category group (UN R14, 6.4), N."""

    torso: float
    """Upper torso block, and lower anchorages with a torso strap
    (6.4.1.2, 6.4.1.3, 6.4.2)."""
    lap: float
    """Lap block on the two lower anchorages of a lap belt (6.4.3)."""
    seat_mass_factor: float
    """Additional force = factor x seat mass x g for anchorages in the
    seat structure (6.4.4.2)."""


R14_09: dict[str, object] = {
    "loads": {
        "M1/N1": R14Loads(13_500.0, 22_250.0, 20.0),
        "M2/N2": R14Loads(6_750.0, 11_100.0, 10.0),
        "M3/N3": R14Loads(4_500.0, 7_400.0, 6.6),
    },
    "tolerance": 200.0,  # +- 20 daN (6.4)
    "hold": 0.2,  # s, "not less than 0,2 second" (6.3.3)
    "application_time": 60.0,  # s, full load within 60 s (6.3.2)
    "upper_plane_angle": 10.0,  # deg, forward inclination (7.1.1, other vehicles)
}
"""UN R14 09 series: anchorage test loads and criteria. Rearward-facing
and side-facing seats use the M3/N3 loads (6.4.6 to 6.4.8)."""

R17_08: dict[str, float] = {
    "seat_back_moment": 530.0,  # N m about the R point (6.2.1)
    "deceleration": 20.0,  # g (6.3.1, 6.3.2)
    "deceleration_duration": 30.0,  # ms
    "head_restraint_moment": 373.0,  # N m (6.4.3.3)
    "head_restraint_displacement": 102.0,  # mm, "less than" (5.12)
    "head_restraint_force": 890.0,  # N (6.4.3.6)
    "energy_dissipation": 80.0,  # g, continuously (5.2.3.1)
    "energy_dissipation_time": 3.0,  # ms
    "luggage_head_restraint": 150.0,  # mm forward of the R point (5.16.1)
    "luggage_seat_back": 100.0,  # mm forward of the R point (5.16.1)
}
"""UN R17 08 series limits."""

R21_01: dict[str, float] = {
    "deceleration": 80.0,  # g, continuously (Annex 4, 2.1)
    "deceleration_time": 3.0,  # ms
    "speed": 24.1,  # km/h (Annex 4, 1.4.2)
    "speed_over_airbag": 19.3,  # km/h, over an uninflated airbag
    "retraction_force": 378.0,  # N = 37.8 daN
    "projection_component": 9.5,  # mm (5.1.5)
    "projection_control": 25.0,  # mm (5.3.2.2)
    "projection_window_winder": 35.0,  # mm (5.3.2.2)
    "projection_roof_device": 25.0,  # mm (5.5.1.2.3)
}
"""UN R21 01 series limits."""

R12_04: dict[str, float] = {
    "rearward": 127.0,  # mm = 12.7 cm (5.1)
    "upward": 127.0,  # mm (5.1)
    "barrier_speed_min": 48.3,  # km/h (5.1, Annex 3 2.5)
    "barrier_speed_max": 53.1,
    "body_block_force": 11_110.0,  # N = 1,111 daN (5.2)
    "body_block_speed": 24.1,  # km/h (5.2)
    "headform": 80.0,  # g, cumulative (5.3)
    "headform_time": 3.0,  # ms
    "headform_peak": 120.0,  # g, CFC 600 (5.3)
    "headform_speed": 24.1,  # km/h (5.3)
}
"""UN R12 04 series limits."""

_PROJECTION_KINDS = {
    "component": ("projection_component", "5.1.5"),
    "control": ("projection_control", "5.3.2.2"),
    "window_winder": ("projection_window_winder", "5.3.2.2"),
    "roof_device": ("projection_roof_device", "5.5.1.2.3"),
}


# --- Building blocks --------------------------------------------------------------


def _series(
    time: ArrayLike, signal: ArrayLike, name: str
) -> tuple[FloatArray, FloatArray]:
    t = np.asarray(time, dtype=float)
    y = np.asarray(signal, dtype=float)
    if t.ndim != 1 or y.shape[0] != t.shape[0] or len(t) < 2:
        raise ValueError(f"{name}: time and signal need the same length (2 or more).")
    if np.any(np.diff(t) <= 0):
        raise ValueError(f"{name}: time must increase.")
    if not np.all(np.isfinite(y)):
        raise ValueError(f"{name}: the signal has NaN or infinite values.")
    return t, y


def _at_most(
    name: str,
    clause: str,
    value: float | None,
    limit: float,
    unit: str,
    note: str = "",
    strict: bool = False,
) -> Requirement:
    if value is None:
        return Requirement(name, clause, None, limit, None, None, unit, note)
    v = float(value)
    ok = v < limit if strict else v <= limit
    return Requirement(
        name,
        clause,
        v,
        limit,
        v / limit if limit else None,
        ok,
        unit,
        note,
        "<" if strict else "<=",
    )


def _at_least(
    name: str, clause: str, value: float | None, limit: float, unit: str, note: str = ""
) -> Requirement:
    if value is None:
        return Requirement(name, clause, None, limit, None, None, unit, note, ">=")
    v = float(value)
    util = limit / v if v > 0 else math.inf
    return Requirement(name, clause, v, limit, util, v >= limit, unit, note, ">=")


def _state(
    name: str, clause: str, value: bool | None, required: bool, note: str = ""
) -> Requirement:
    if value is None:
        return Requirement(name, clause, None, required, None, None, "", note)
    return Requirement(
        name, clause, bool(value), required, None, bool(value) == required, "", note
    )


def _held(t: FloatArray, f: FloatArray, level: float) -> float:
    """Longest continuous time (s) with f >= level."""
    return exceedance_duration(t, f, level, mode="continuous") / 1000.0


def _forward(points: ArrayLike, axis: str) -> FloatArray:
    """Forward coordinate of points, from ``axis`` = '+x', '-x', '+y' ...
    ``points`` is (n, 3) or (n,) of that coordinate already."""
    if axis not in ("+x", "-x", "+y", "-y", "+z", "-z"):
        raise ValueError("forward must be '+x', '-x', '+y', '-y', '+z' or '-z'.")
    p = np.asarray(points, dtype=float)
    if p.ndim == 2:
        p = p[:, "xyz".index(axis[1])]
    elif p.ndim != 1:
        raise ValueError("Give points as (n, 3) coordinates or one coordinate (n,).")
    return -p if axis[0] == "-" else p


# --- UN R14, 09 series ------------------------------------------------------------


def r14_09_test_loads(
    category: str,
    belt: Literal["three_point", "lap"] = "three_point",
    seat_mass: float | None = None,
) -> dict[str, float]:
    """Target forces of the UN R14 (09 series) anchorage test, N.

    Parameters
    ----------
    category:
        Vehicle category: ``"M1"``, ``"N1"``, ``"M2"``, ``"N2"``,
        ``"M3"`` or ``"N3"``.
    belt:
        ``"three_point"`` (upper torso block and lower anchorages, 6.4.1,
        6.4.2) or ``"lap"`` (lap block, 6.4.3).
    seat_mass:
        Mass of the complete seat (kg) when anchorages are in the seat
        structure: adds ``"seat"`` = factor x mass x g (6.4.4.2; the
        manufacturer sets how it is distributed).

    Returns
    -------
    dict
        ``{"torso": ..., "lower": ...}`` (three-point) or ``{"lap": ...}``,
        plus ``"seat"`` when ``seat_mass`` is given.
    """
    groups = {
        "M1": "M1/N1",
        "N1": "M1/N1",
        "M2": "M2/N2",
        "N2": "M2/N2",
        "M3": "M3/N3",
        "N3": "M3/N3",
    }
    key = groups.get(category.upper())
    if key is None:
        raise ValueError(
            f"Unknown category {category!r}; use M1, N1, M2, N2, M3 or N3."
        )
    loads: R14Loads = R14_09["loads"][key]  # type: ignore[index]
    if belt == "three_point":
        out = {"torso": loads.torso, "lower": loads.torso}
    elif belt == "lap":
        out = {"lap": loads.lap}
    else:
        raise ValueError("belt must be 'three_point' or 'lap'.")
    if seat_mass is not None:
        if seat_mass < 0:
            raise ValueError("seat_mass must not be negative.")
        out["seat"] = loads.seat_mass_factor * seat_mass * G
    return out


def check_r14_09(
    time: ArrayLike,
    forces: Mapping[str, ArrayLike],
    targets: Mapping[str, float],
    *,
    upper_anchorage: ArrayLike | None = None,
    r_point: Sequence[float] | None = None,
    plane: Literal["r_and_c", "inclined"] = "inclined",
    forward: str | None = None,
    hold: float | None = None,
) -> ComplianceResult:
    """UN R14 (09 series) anchorage test from a CAE run or a test.

    Parameters
    ----------
    time:
        Time, s.
    forces:
        Force on each block (``"torso"``, ``"lower"``, ``"lap"``,
        ``"seat"`` ...), N, from the actuator, the block contact
        (rcforc) or a section (secforc).
    targets:
        Target force per block, N (`r14_09_test_loads`).
    upper_anchorage:
        Path of the effective upper anchorage: (n, 3) coordinates over
        ``time``, mm, model coordinates.
    r_point:
        R point (x, y, z), mm.
    plane:
        ``"r_and_c"``: the transverse plane through the R point and
        point C (M1 up to 2.5 t with the upper anchorage on the seat,
        7.1.1; point C is vertically above the R point, so the plane is
        vertical); ``"inclined"``: the transverse plane through the R
        point, inclined 10 deg forward (other vehicles).
    forward:
        Which model axis points to the front of the vehicle: ``"-x"``,
        ``"+x"`` ... (required with ``upper_anchorage``). The vertical
        axis is z.
    hold:
        Required holding time, s; 0.2 by default (6.3.3). A different
        value (time-scaled runs) is recorded in the notes.

    Returns
    -------
    ComplianceResult
        Per block the time the force stays within its tolerance band or
        above (>= target - 20 daN), against 0.2 s, and the upper
        anchorage position against the plane (> 0 mm = forward of it).

    Notes
    -----
    Permanent deformation and partial rupture are not a failure when
    the force is sustained for the required time (7.1). If the upper
    anchorage passes the plane, the manufacturer may show the Technical
    Service there is no danger to the occupant (7.1.1); this function
    only reports the position. The lower anchorage spacing and upper
    anchorage location during the test (5.4.2.5, 5.4.3.6) are not
    checked here.
    """
    tol = float(R14_09["tolerance"])  # type: ignore[arg-type]
    need = float(R14_09["hold"] if hold is None else hold)  # type: ignore[arg-type]
    t = np.asarray(time, dtype=float)
    reqs: dict[str, Requirement] = {}
    notes: list[str] = []
    if hold is not None and hold != R14_09["hold"]:
        notes.append(f"Holding time set to {hold:g} s instead of 0.2 s (6.3.3).")
    for name, target in targets.items():
        key = f"{name}_hold"
        if name not in forces:
            reqs[key] = _at_least(
                key,
                "6.3.3",
                None,
                need,
                "s",
                f"{name}: no force given (target {target:.0f} N)",
            )
            continue
        tt, f = _series(t, forces[name], name)
        held = _held(tt, np.abs(f), target - tol)
        peak = float(np.max(np.abs(f)))
        note = f"target {target:.0f} N, peak {peak:.0f} N"
        if peak > target + tol:
            note += " (above the +20 daN tolerance)"
        reqs[key] = _at_least(key, "6.3.3, 7.1", held, need, "s", note)
    if upper_anchorage is not None:
        if r_point is None or forward is None:
            raise ValueError("Give r_point and forward with upper_anchorage.")
        p = np.asarray(upper_anchorage, dtype=float)
        if p.ndim != 2 or p.shape[1] != 3:
            raise ValueError("upper_anchorage must be (n, 3) coordinates.")
        fwd = _forward(p, forward)
        r_fwd = float(_forward(np.asarray([r_point], dtype=float), forward)[0])
        z = p[:, 2] - float(r_point[2])
        if plane == "inclined":
            angle = math.radians(float(R14_09["upper_plane_angle"]))  # type: ignore[arg-type]
            limit = r_fwd + z * math.tan(angle)
            label = "plane through the R point, 10 deg forward"
        elif plane == "r_and_c":
            limit = np.full(len(p), r_fwd)
            label = "plane through the R point and point C"
        else:
            raise ValueError("plane must be 'r_and_c' or 'inclined'.")
        ahead = float(np.max(fwd - limit))
        reqs["upper_anchorage_position"] = Requirement(
            "upper_anchorage_position",
            "7.1.1",
            ahead,
            0.0,
            None,
            ahead <= 0.0,
            "mm",
            f"furthest forward of the {label} (negative: behind it)",
            "<=",
        )
    return ComplianceResult("UN R14 09 series (anchorages)", reqs, tuple(notes))


# --- UN R17, 08 series ------------------------------------------------------------


def check_r17_08_seat_back(
    time: ArrayLike, moment: ArrayLike, *, broke: bool | None = None
) -> ComplianceResult:
    """UN R17 (08 series) seat-back strength: a moment of 530 N m about
    the R point, rearward (6.2.1), without breakage of the seat or
    seat-back (5.15). ``moment`` in N m; ``broke`` from the run (failed
    elements, separated parts) or the test."""
    t, m = _series(time, moment, "moment")
    peak = float(np.max(np.abs(m)))
    reqs = {
        "moment_reached": _at_least(
            "moment_reached", "6.2.1", peak, R17_08["seat_back_moment"], "N m"
        ),
        "no_breakage": _state(
            "no_breakage", "5.15", None if broke is None else not broke, True
        ),
    }
    return ComplianceResult("UN R17 08 series (seat-back strength)", reqs)


def check_r17_08_deceleration(
    time: ArrayLike,
    acceleration: ArrayLike,
    *,
    failure: bool | None = None,
    locks_released: bool | None = None,
) -> ComplianceResult:
    """UN R17 (08 series) seat and anchorage strength: a deceleration of
    not less than 20 g for 30 ms (6.3.1 frontal, 6.3.2 rear), then no
    failure of the seat frame, anchorage, adjustment or locking
    systems (5.2.5; permanent deformation allowed when the loads were
    sustained) and no release of locking systems (5.2.6).

    ``acceleration`` in g, its sign ignored. The pulse check tells
    whether the run or test applied the required load at all."""
    t, a = _series(time, acceleration, "acceleration")
    held = exceedance_duration(t, np.abs(a), R17_08["deceleration"], mode="continuous")
    reqs = {
        "pulse_20g_30ms": _at_least(
            "pulse_20g_30ms",
            "6.3.1",
            held,
            R17_08["deceleration_duration"],
            "ms",
            f"time at or above {R17_08['deceleration']:g} g",
        ),
        "no_failure": _state(
            "no_failure", "5.2.5", None if failure is None else not failure, True
        ),
        "locks_held": _state(
            "locks_held",
            "5.2.6",
            None if locks_released is None else not locks_released,
            True,
        ),
    }
    return ComplianceResult("UN R17 08 series (seat deceleration)", reqs)


def check_r17_08_head_restraint(
    time: ArrayLike,
    moment: ArrayLike,
    displacement: ArrayLike,
    *,
    force: ArrayLike | None = None,
    head_restraint_broke: bool | None = None,
    seat_broke_first: bool = False,
) -> ComplianceResult:
    """UN R17 (08 series) head restraint static strength.

    Parameters
    ----------
    time:
        Time, s.
    moment:
        Moment about the R point from the force on the 165 mm sphere,
        N m (6.4.3.3).
    displacement:
        Backward displacement X of the sphere as defined in 6.4.3, mm.
    force:
        Force on the head restraint, N; the load is raised to 890 N
        unless the seat or seat-back breaks first (6.4.3.6).
    head_restraint_broke:
        Breakage of the head restraint under that load (5.13).
    seat_broke_first:
        The seat or seat-back broke before 890 N (the force requirement
        then does not apply).

    Returns
    -------
    ComplianceResult
        Displacement at 373 N m (less than 102 mm, 5.12), the force
        reached and no breakage.
    """
    t, m = _series(time, moment, "moment")
    _, x = _series(t, displacement, "displacement")
    m = np.abs(m)
    target = R17_08["head_restraint_moment"]
    reqs: dict[str, Requirement] = {}
    if np.max(m) < target:
        reqs["displacement_at_373Nm"] = Requirement(
            "displacement_at_373Nm",
            "5.12",
            None,
            R17_08["head_restraint_displacement"],
            None,
            None,
            "mm",
            f"the moment never reached {target:g} N m (peak {np.max(m):.0f})",
            "<",
        )
    else:
        k = int(np.argmax(m >= target))
        if k == 0:
            xs = float(x[0])
        else:
            f = (target - m[k - 1]) / (m[k] - m[k - 1])
            xs = float(x[k - 1] + f * (x[k] - x[k - 1]))
        reqs["displacement_at_373Nm"] = _at_most(
            "displacement_at_373Nm",
            "5.12",
            abs(xs),
            R17_08["head_restraint_displacement"],
            "mm",
            strict=True,
        )
    if force is None:
        reqs["force_890N"] = _at_least(
            "force_890N", "6.4.3.6", None, R17_08["head_restraint_force"], "N"
        )
    elif seat_broke_first:
        reqs["force_890N"] = Requirement(
            "force_890N",
            "6.4.3.6",
            None,
            R17_08["head_restraint_force"],
            None,
            True,
            "N",
            "seat or seat-back broke first",
            ">=",
        )
    else:
        _, fr = _series(t, force, "force")
        reqs["force_890N"] = _at_least(
            "force_890N",
            "6.4.3.6",
            float(np.max(np.abs(fr))),
            R17_08["head_restraint_force"],
            "N",
        )
    reqs["no_breakage"] = _state(
        "no_breakage",
        "5.13",
        None if head_restraint_broke is None else not head_restraint_broke,
        True,
    )
    return ComplianceResult("UN R17 08 series (head restraint)", reqs)


def _headform(
    t: FloatArray,
    a: FloatArray,
    level: float,
    limit_ms: float,
    mode: Literal["cumulative", "continuous"],
    clause: str,
) -> Requirement:
    dur = exceedance_duration(t, np.abs(a), level, mode=mode)
    return _at_most(
        f"time_above_{level:g}g",
        clause,
        dur,
        limit_ms,
        "ms",
        f"{mode} time above {level:g} g; peak {np.max(np.abs(a)):.1f} g",
    )


def check_r17_08_energy_dissipation(
    time: ArrayLike, acceleration: ArrayLike, *, cfc: float | None = None
) -> ComplianceResult:
    """UN R17 (08 series) energy dissipation of the rear of a seat: the
    headform deceleration "does not exceed 80 g continuously for more
    than 3 ms" (5.2.3.1). ``acceleration`` in g (resultant); ``cfc``
    filters it first (None: as given)."""
    t, a = _series(time, acceleration, "acceleration")
    if cfc is not None:
        a = cfc_filter(t, a, cfc)
    reqs = {
        "time_above_80g": _headform(
            t,
            a,
            R17_08["energy_dissipation"],
            R17_08["energy_dissipation_time"],
            "continuous",
            "5.2.3.1",
        )
    }
    return ComplianceResult("UN R17 08 series (energy dissipation)", reqs)


def check_r17_08_luggage(
    r_point: Sequence[float],
    forward: str,
    *,
    head_restraint: ArrayLike | None = None,
    seat_back: ArrayLike | None = None,
    locks_held: bool | None = None,
) -> ComplianceResult:
    """UN R17 (08 series) luggage displacement test (5.16.1): hard parts
    of the head restraint must not move forward of a point 150 mm in
    front of the R point, hard parts of the seat-back not forward of
    100 mm in front of it (rebound excluded: the furthest forward
    position counts), and seat-backs, head restraints and their locks
    must stay in place.

    ``head_restraint`` and ``seat_back``: paths of their foremost hard
    points, (n, 3) or (n_points, n, 3) coordinates in mm; ``forward``:
    the model axis pointing to the front (``"-x"``, ``"+x"`` ...)."""
    r = float(_forward(np.asarray([r_point], dtype=float), forward)[0])
    reqs: dict[str, Requirement] = {}
    for key, paths, limit in (
        ("head_restraint_forward", head_restraint, R17_08["luggage_head_restraint"]),
        ("seat_back_forward", seat_back, R17_08["luggage_seat_back"]),
    ):
        if paths is None:
            reqs[key] = _at_most(key, "5.16.1", None, limit, "mm")
            continue
        p = np.asarray(paths, dtype=float)
        if p.ndim == 2:
            p = p[None]
        if p.ndim != 3 or p.shape[2] != 3:
            raise ValueError(f"{key}: give (n, 3) or (n_points, n, 3) coordinates.")
        ahead = max(float(np.max(_forward(q, forward))) for q in p) - r
        reqs[key] = _at_most(
            key,
            "5.16.1",
            ahead,
            limit,
            "mm",
            "furthest forward position relative to the R point",
        )
    reqs["locks_held"] = _state("locks_held", "5.16.1", locks_held, True)
    return ComplianceResult("UN R17 08 series (luggage displacement)", reqs)


# --- UN R21, 01 series ------------------------------------------------------------


def check_r21_01_energy_dissipation(
    time: ArrayLike,
    acceleration: ArrayLike,
    *,
    speed_kmh: float | None = None,
    over_airbag: bool = False,
    cfc: float | None = None,
) -> ComplianceResult:
    """UN R21 (01 series) energy-dissipation test (Annex 4): the 6.8 kg,
    165 mm headform's deceleration "shall not exceed 80 g continuously
    for more than 3 milliseconds" (2.1), at 24.1 km/h (19.3 km/h over an
    uninflated airbag, 1.4.2).

    ``acceleration`` in g (resultant); ``speed_kmh`` the impact speed of
    the run, checked against the required one; ``cfc`` filters first."""
    t, a = _series(time, acceleration, "acceleration")
    if cfc is not None:
        a = cfc_filter(t, a, cfc)
    reqs = {
        "time_above_80g": _headform(
            t,
            a,
            R21_01["deceleration"],
            R21_01["deceleration_time"],
            "continuous",
            "Annex 4, 2.1",
        )
    }
    need = R21_01["speed_over_airbag"] if over_airbag else R21_01["speed"]
    if speed_kmh is None:
        reqs["impact_speed"] = _at_least(
            "impact_speed", "Annex 4, 1.4.2", None, need, "km/h"
        )
    else:
        reqs["impact_speed"] = _at_least(
            "impact_speed",
            "Annex 4, 1.4.2",
            float(speed_kmh),
            need,
            "km/h",
            "the run's speed (test condition)",
        )
    return ComplianceResult("UN R21 01 series (energy dissipation)", reqs)


def check_r21_01_projection(
    projections: Mapping[str, float | None],
    kind: Literal["component", "control", "window_winder", "roof_device"] = "component",
    *,
    detached: Mapping[str, bool] | None = None,
) -> ComplianceResult:
    """UN R21 (01 series) projecting parts under a force of 37.8 daN
    (378 N): the projection must reduce to at most 9.5 mm for components
    (5.1.5), 25 mm for control levers and knobs (5.3.2.2; 35 mm for
    window winders) or 25 mm for opening-roof devices (5.5.1.2.3), or
    the part must detach.

    ``projections``: part name -> projection under the force, mm;
    ``detached``: part name -> True when the part detached (then it
    passes whatever its projection)."""
    if kind not in _PROJECTION_KINDS:
        raise ValueError(f"kind must be one of {sorted(_PROJECTION_KINDS)}.")
    key, clause = _PROJECTION_KINDS[kind]
    limit = R21_01[key]
    reqs: dict[str, Requirement] = {}
    for name, value in projections.items():
        if detached and detached.get(name):
            reqs[name] = Requirement(
                name, clause, value, limit, None, True, "mm", "detached under 37.8 daN"
            )
        else:
            reqs[name] = _at_most(
                name, clause, value, limit, "mm", "projection under 37.8 daN"
            )
    return ComplianceResult(f"UN R21 01 series (projections, {kind})", reqs)


# --- UN R12, 04 series ------------------------------------------------------------


def check_r12_04_frontal(
    rearward: float | ArrayLike | None = None,
    upward: float | ArrayLike | None = None,
    *,
    speed_kmh: float | None = None,
) -> ComplianceResult:
    """UN R12 (04 series) barrier test: the top of the steering column
    and its shaft must not move more than 127 mm backwards or 127 mm
    upwards (5.1), measured against a point of the vehicle not affected
    by the impact (Annex 3, 3.1); impact speed 48.3 to 53.1 km/h.

    ``rearward``, ``upward``: the largest movement, mm, or their time
    histories (the largest value counts). Compliance with UN R94 5.2.2
    is deemed to meet 5.1 (5.1.2)."""

    def peak(v: float | ArrayLike | None) -> float | None:
        if v is None:
            return None
        return float(np.max(np.asarray(v, dtype=float)))

    reqs = {
        "rearward": _at_most(
            "rearward", "5.1", peak(rearward), R12_04["rearward"], "mm"
        ),
        "upward": _at_most("upward", "5.1", peak(upward), R12_04["upward"], "mm"),
    }
    if speed_kmh is not None:
        ok = R12_04["barrier_speed_min"] <= speed_kmh <= R12_04["barrier_speed_max"]
        reqs["impact_speed"] = Requirement(
            "impact_speed",
            "Annex 3, 2.5",
            float(speed_kmh),
            R12_04["barrier_speed_min"],
            None,
            ok,
            "km/h",
            "48.3 to 53.1 km/h (test condition)",
            ">=",
        )
    return ComplianceResult("UN R12 04 series (frontal impact)", reqs)


def check_r12_04_body_block(
    time: ArrayLike, force: ArrayLike, *, speed_kmh: float | None = None
) -> ComplianceResult:
    """UN R12 (04 series) body block test: the force on the body block
    from the steering control "shall not exceed 1,111 daN" (5.2), at
    24.1 km/h. ``force`` in N (the block contact force, rcforc). With an
    airbag, compliance with R94 5.2.1.4 and 5.2.1.5 is deemed to meet
    5.2 (5.2.1)."""
    t, f = _series(time, force, "force")
    peak = float(np.max(np.abs(f)))
    k = int(np.argmax(np.abs(f)))
    reqs = {
        "body_block_force": _at_most(
            "body_block_force",
            "5.2",
            peak,
            R12_04["body_block_force"],
            "N",
            f"peak at {t[k] * 1000:.1f} ms",
        )
    }
    if speed_kmh is not None:
        reqs["impact_speed"] = _at_least(
            "impact_speed",
            "5.2",
            float(speed_kmh),
            R12_04["body_block_speed"],
            "km/h",
            "the run's speed (test condition)",
        )
    return ComplianceResult("UN R12 04 series (body block)", reqs)


def check_r12_04_headform(
    time: ArrayLike, acceleration: ArrayLike, *, cfc: float | None = 600.0
) -> ComplianceResult:
    """UN R12 (04 series) headform test on the steering control (5.3):
    the deceleration "shall not exceed 80 g cumulative for more than 3
    milliseconds" and "shall always be lower than 120 g with C.F.C. 600
    Hz". ``acceleration`` in g (resultant); filtered with CFC 600 by
    default (``cfc=None``: as given)."""
    t, a = _series(time, acceleration, "acceleration")
    if cfc is not None:
        a = cfc_filter(t, a, cfc)
    peak = float(np.max(np.abs(a)))
    reqs = {
        "time_above_80g": _headform(
            t, a, R12_04["headform"], R12_04["headform_time"], "cumulative", "5.3"
        ),
        "peak": _at_most(
            "peak",
            "5.3",
            peak,
            R12_04["headform_peak"],
            "g",
            "CFC 600"
            if cfc == 600
            else ("as given" if cfc is None else f"CFC {cfc:g}"),
            strict=True,
        ),
    }
    return ComplianceResult("UN R12 04 series (headform)", reqs)
