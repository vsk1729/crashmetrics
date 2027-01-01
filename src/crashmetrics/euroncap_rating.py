"""Euro NCAP 2026 rating: crash protection score, four stages, stars.

Follows the Euro NCAP Overall Assessment Protocol v10.1 (July 2026).

- `euroncap_2026_crash_protection`: the 100 points of Crash Protection
  from the test scores of crashmetrics (or from points), with the critical
  body regions that are red.
- `euroncap_2026_rating`: the stars from the four stages, for a rating of
  2026, 2027 or 2028: what limits them, and what one more star needs.

Rules
-----
- Each stage has 100 points. Its score is rounded down to a whole number
  (Section 2.4).
- A car gets the star level whose threshold every stage reaches (2.1):
  80, 70, 60, 50 and 40 % for 5 to 1 stars. Safe Driving and Crash Avoidance
  have lower thresholds in 2026 and 2027 (2.1.1, `THRESHOLDS`).
- Up to 5 points above the threshold may help an adjacent stage (2.1.2).
  Safe Driving and Crash Protection cannot help each other.
- A red critical body region in a physical test limits the car to 4 stars
  (2.2.3).

Crash Avoidance, Safe Driving and Post-Crash are not calculated here: give
their points. Where the protocol leaves a rule open, the result says so; the
readings are listed in the protocol notes.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

from crashmetrics.frontal_scoring import DummyScore, TestScore
from crashmetrics.pedestrian.vru import VRUScore
from crashmetrics.side_scoring import FarSideScore, SideScore
from crashmetrics.virtual_testing import SledVirtualScore
from crashmetrics.whiplash import WhiplashScore

__all__ = [
    "COMPENSATION_MAX",
    "CRASH_PROTECTION_POINTS",
    "PROTOCOL",
    "STAGES",
    "THRESHOLDS",
    "CrashProtectionScore",
    "EuroNcapRating",
    "euroncap_2026_crash_protection",
    "euroncap_2026_rating",
]

PROTOCOL = "Euro NCAP Overall Assessment Protocol v10.1 (July 2026)"

CRASH_PROTECTION_POINTS: dict[str, float] = {
    "mpdb": 20.0,
    "fwdb": 10.0,
    "sled_virtual": 10.0,
    "ae_mdb": 15.0,
    "pole": 10.0,
    "far_side": 10.0,
    "rear": 5.0,
    "vru": 20.0,
}
"""Points per test in Crash Protection (Section 1.5), 100 in all."""

STAGES = ("safe_driving", "crash_avoidance", "crash_protection", "post_crash")

_FULL = {5: 80, 4: 70, 3: 60, 2: 50, 1: 40}


def _lower(by: int) -> dict[int, int]:
    return {stars: limit - by for stars, limit in _FULL.items()}


THRESHOLDS: dict[int, dict[str, dict[int, int]]] = {
    2026: {
        "safe_driving": _lower(20),
        "crash_avoidance": _lower(10),
        "crash_protection": _FULL,
        "post_crash": _FULL,
    },
    2027: {
        "safe_driving": _lower(10),
        "crash_avoidance": _FULL,
        "crash_protection": _FULL,
        "post_crash": _FULL,
    },
    2028: dict.fromkeys(STAGES, _FULL),
}
"""Rating year -> stage -> stars -> lowest score, %. The protocol gives no
values for 2028; they are the standard ones, as the lower ones are for 2026 and
2027 only."""

COMPENSATION_MAX = 5
"""Most points one stage may give, and most points one may receive."""

_NAMES = {
    "safe_driving": "Safe Driving",
    "crash_avoidance": "Crash Avoidance",
    "crash_protection": "Crash Protection",
    "post_crash": "Post-Crash",
}
_TESTS = {
    "mpdb": "MPDB",
    "fwdb": "Full width",
    "sled_virtual": "Sled and virtual",
    "ae_mdb": "AE-MDB",
    "pole": "Pole",
    "far_side": "Far side",
    "rear": "Rear impact",
    "vru": "VRU impact",
}


# --- Crash Protection -----------------------------------------------------------


@dataclass(frozen=True)
class CrashProtectionScore:
    """Crash Protection, 100 points."""

    points: float
    """Sum of the tests minus the child occupant shortage."""
    parts: dict[str, float]
    """Points per test (keys of `CRASH_PROTECTION_POINTS`)."""
    red_regions: tuple[str, ...]
    """Critical body regions that are red: at most 4 stars."""
    unclear_red_regions: tuple[str, ...]
    """Red regions for which the protocol does not say clearly whether they
    are critical: check them."""
    not_checked: tuple[str, ...]
    """Tests given as points only: their body regions are not known here."""
    child_shortage: float = 0.0

    @property
    def percent(self) -> int:
        """The stage score, rounded down."""
        return _floored(self.points)

    def summary(self) -> str:
        """A table of the tests, and the red regions."""
        lines = [f"Euro NCAP Crash Protection: {self.points:.3f} / 100 points"]
        for key, points in self.parts.items():
            most = CRASH_PROTECTION_POINTS[key]
            lines.append(f"  {_TESTS[key]:<17} {points:7.3f} / {most:g}")
        if self.child_shortage:
            lines.append(f"  Child occupants   {-self.child_shortage:7.3f}")
        if self.red_regions:
            lines.append("  RED critical regions (at most 4 stars):")
            lines += [f"    {r}" for r in self.red_regions]
        if self.unclear_red_regions:
            lines.append("  Red, and the protocol is unclear whether they limit too:")
            lines += [f"    {r}" for r in self.unclear_red_regions]
        if self.not_checked:
            names = ", ".join(_TESTS[k] for k in self.not_checked)
            lines.append(f"  Red regions not checked (points only): {names}")
        return "\n".join(lines)


def _floored(points: float) -> int:
    return math.floor(round(points, 3) + 1e-9)


_CRITICAL = {
    "driver": ("head_neck", "chest_abdomen", "head", "chest", "abdomen", "pelvis"),
    "front_passenger": ("head_neck", "chest_abdomen"),
}
_UNCLEAR_REAR = ("chest_abdomen", "chest")


def _red(
    test: str, occupants: dict[str, DummyScore], side: bool = False
) -> Iterator[tuple[str, bool]]:
    """Red regions after modifiers, and whether they are surely critical."""
    for position, dummy in occupants.items():
        for region in dummy.regions.values():
            if region.points > 0:
                continue
            label = f"{test}, {position.replace('_', ' ')}: "
            label += region.name.replace("_", " and ", 1)
            if position in _CRITICAL:
                if region.name in _CRITICAL[position]:
                    yield label, True
            elif region.name in ("head_neck", "head", "neck"):
                yield label, not side
            elif region.name in _UNCLEAR_REAR and not side:
                yield label, False


def _points(value: float, name: str) -> float:
    most = CRASH_PROTECTION_POINTS[name]
    points = float(value)
    if not math.isfinite(points) or not 0 <= points <= most + 1e-9:
        raise ValueError(f"{name} must be 0 to {most:g} points, got {value!r}.")
    return round(points, 3)


def euroncap_2026_crash_protection(
    *,
    mpdb: TestScore | float,
    fwdb: TestScore | float,
    sled_virtual: Sequence[SledVirtualScore] | float,
    side: SideScore | None = None,
    ae_mdb: TestScore | float | None = None,
    pole: TestScore | float | None = None,
    far_side: FarSideScore | float | None = None,
    rear: WhiplashScore | float,
    vru: VRUScore | float,
    child_shortage: float = 0.0,
    red_regions: Sequence[str] = (),
) -> CrashProtectionScore:
    """Add up the 100 points of Crash Protection (Section 1.5).

    Every test takes the result of its scoring function, or points.

    Parameters
    ----------
    mpdb, fwdb:
        `crashmetrics.frontal_scoring.score_mpdb`, `score_fwdb`.
    sled_virtual:
        The driver's and the front passenger's result of
        `crashmetrics.virtual_testing.score_sled_virtual`, or 0 to 10 points.
    side:
        `crashmetrics.side_scoring.score_side`; or give ``ae_mdb``, ``pole``
        and ``far_side``.
    rear:
        `crashmetrics.whiplash.score_whiplash`.
    vru:
        `crashmetrics.pedestrian.vru_score` for ``"euroncap_2026"``.
    child_shortage:
        Points missing from the child occupant prerequisites of CP 008-1;
        they are deducted (2.2.3.1).
    red_regions:
        Further red critical regions you know of, in your words, for tests
        given as points or for one VRU group whose grid points are all red.
    """
    if side is not None:
        if any(x is not None for x in (ae_mdb, pole, far_side)):
            raise ValueError("Give side, or ae_mdb, pole and far_side, not both.")
        ae_mdb, pole, far_side = side.ae_mdb, side.pole, side.far_side
    if ae_mdb is None or pole is None or far_side is None:
        raise ValueError("Give side, or all of ae_mdb, pole and far_side.")
    if not math.isfinite(child_shortage) or child_shortage < 0:
        raise ValueError("child_shortage must be finite and >= 0.")

    parts: dict[str, float] = {}
    found: list[tuple[str, bool]] = [(r, True) for r in red_regions]
    not_checked: list[str] = []
    for name, test in (
        ("mpdb", mpdb),
        ("fwdb", fwdb),
        ("ae_mdb", ae_mdb),
        ("pole", pole),
    ):
        if isinstance(test, TestScore):
            if abs(test.max_points - CRASH_PROTECTION_POINTS[name]) > 1e-6:
                raise ValueError(
                    f"{name} was given a test of {test.max_points:g} points instead "
                    f"of {CRASH_PROTECTION_POINTS[name]:g}."
                )
            parts[name] = _points(test.points, name)
            found += _red(_TESTS[name], test.occupants, name in ("ae_mdb", "pole"))
        else:
            parts[name] = _points(test, name)
            not_checked.append(name)
    if isinstance(sled_virtual, (int, float)):
        parts["sled_virtual"] = _points(sled_virtual, "sled_virtual")
        not_checked.append("sled_virtual")
    else:
        if sorted(s.position for s in sled_virtual) != ["driver", "front_passenger"]:
            raise ValueError("sled_virtual needs the driver and the front passenger.")
        parts["sled_virtual"] = _points(
            sum(s.points for s in sled_virtual), "sled_virtual"
        )
        for s in sled_virtual:  # virtual tests do not count for this rule
            for case, dummy in s.sled.items():
                found += _red(f"Sled load case {case}", {s.position: dummy})
    parts["far_side"] = _points(
        far_side.points if isinstance(far_side, FarSideScore) else far_side, "far_side"
    )
    if isinstance(rear, WhiplashScore):
        parts["rear"] = _points(rear.points, "rear")
        if rear.front.dynamic <= 0:
            found.append(("Rear impact, front seat: neck", True))
    else:
        parts["rear"] = _points(rear, "rear")
        not_checked.append("rear")
    if isinstance(vru, VRUScore):
        if vru.protocol != "euroncap_2026":
            raise ValueError(f"The VRU score is for {vru.protocol!r}, not 2026.")
        parts["vru"] = _points(vru.total, "vru")
        for region in ("head", "pelvis", "femur", "knee_tibia"):
            if getattr(vru, region) <= 0:
                found.append((f"VRU impact: {region.replace('_', ' and ')}", True))
    else:
        parts["vru"] = _points(vru, "vru")
        not_checked.append("vru")
    parts = {k: parts[k] for k in CRASH_PROTECTION_POINTS}
    return CrashProtectionScore(
        points=max(0.0, round(sum(parts.values()) - child_shortage, 3)),
        parts=parts,
        red_regions=tuple(dict.fromkeys(r for r, sure in found if sure)),
        unclear_red_regions=tuple(dict.fromkeys(r for r, sure in found if not sure)),
        not_checked=tuple(not_checked),
        child_shortage=float(child_shortage),
    )


# --- Stars ------------------------------------------------------------------------


@dataclass(frozen=True)
class EuroNcapRating:
    """The star rating and why."""

    stars: int
    year: int
    scores: dict[str, int]
    """Stage scores, %, rounded down."""
    compensation: dict[str, int]
    """Points a stage received from an adjacent one for this star level."""
    limited_by: tuple[str, ...]
    """What keeps the car from one star more."""
    notes: tuple[str, ...]
    protocol: str = PROTOCOL

    def summary(self) -> str:
        """Stars, the stages against the next star level, and the notes."""
        lines = [
            f"Euro NCAP {self.year}: {self.stars} star{'s' * (self.stars != 1)}",
            f"  Protocol: {self.protocol}",
        ]
        level = min(self.stars + 1, 5)
        for stage, score in self.scores.items():
            need = THRESHOLDS[self.year][stage][level]
            got = self.compensation.get(stage)
            extra = f" (+{got} from an adjacent stage)" if got else ""
            lines.append(
                f"  {_NAMES[stage]:<17} {score:3d} %{extra}; for {level} stars {need} %"
            )
        if self.limited_by:
            lines.append(f"  For {self.stars + 1} star{'s' * (self.stars > 0)}:")
            lines += [f"    {x}" for x in self.limited_by]
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)


def _compensate(
    scores: dict[str, int], limits: dict[str, int]
) -> tuple[dict[str, int], dict[str, int]]:
    """(points received, points still missing) for one star level."""
    spare = {s: min(COMPENSATION_MAX, max(0, scores[s] - limits[s])) for s in STAGES}
    missing = {s: max(0, limits[s] - scores[s]) for s in STAGES}
    received: dict[str, int] = {}

    def give(giver: str, taker: str) -> None:
        room = COMPENSATION_MAX - received.get(taker, 0)
        points = min(spare[giver], missing[taker], room)
        if points > 0:
            spare[giver] -= points
            missing[taker] -= points
            received[taker] = received.get(taker, 0) + points

    give("safe_driving", "crash_avoidance")
    give("crash_protection", "crash_avoidance")
    # The stage that needs less first: it can then be closed.
    pair = sorted(("safe_driving", "crash_protection"), key=lambda s: missing[s])
    for taker in pair:
        give("crash_avoidance", taker)
    return received, {s: m for s, m in missing.items() if m}


def euroncap_2026_rating(
    *,
    safe_driving: float,
    crash_avoidance: float,
    crash_protection: CrashProtectionScore | float,
    post_crash: float,
    year: int = 2026,
    red_critical_region: bool = False,
) -> EuroNcapRating:
    """Stars from the four stages (Section 2).

    Parameters
    ----------
    safe_driving, crash_avoidance, post_crash:
        Points of the stage, 0 to 100.
    crash_protection:
        `euroncap_2026_crash_protection`, or points.
    year:
        Year of the rating, 2026 to 2028: the thresholds of Safe Driving and
        Crash Avoidance rise.
    red_critical_region:
        True if a critical body region is red in a physical test; found by
        itself from a `CrashProtectionScore`.
    """
    if year not in THRESHOLDS:
        raise ValueError(f"year must be one of {sorted(THRESHOLDS)}, got {year!r}.")
    notes: list[str] = []
    red: tuple[str, ...] = ("critical body region",) if red_critical_region else ()
    if isinstance(crash_protection, CrashProtectionScore):
        cp = crash_protection
        red = tuple(dict.fromkeys([*red, *cp.red_regions]))
        if cp.unclear_red_regions:
            notes.append(
                "check whether these red regions limit the car to 4 stars: "
                + "; ".join(cp.unclear_red_regions)
            )
        if cp.not_checked:
            notes.append(
                "red body regions not checked in "
                + ", ".join(_TESTS[k] for k in cp.not_checked)
            )
        if cp.parts["vru"] < 10:
            notes.append(
                "VRU impact is below 10 points: Crash Avoidance must not hold points "
                "for pedestrians and cyclists in frontal collisions (2.2.2)"
            )
        protection = cp.points
    else:
        protection = float(crash_protection)
        if not red_critical_region:
            notes.append(
                "Crash Protection was given as points: a red critical body region "
                "would limit the car to 4 stars"
            )
    given = {
        "safe_driving": float(safe_driving),
        "crash_avoidance": float(crash_avoidance),
        "crash_protection": protection,
        "post_crash": float(post_crash),
    }
    for stage, points in given.items():
        if not math.isfinite(points) or not 0 <= points <= 100:
            raise ValueError(f"{stage} must be 0 to 100 points, got {points!r}.")
    scores = {stage: _floored(points) for stage, points in given.items()}

    stars, used = 0, {}
    missing: dict[str, int] = {}
    for level in range(1, 6):
        limits = {s: THRESHOLDS[year][s][level] for s in STAGES}
        received, missing = _compensate(scores, limits)
        if missing:
            break
        if level == 5 and red:
            break
        stars, used = level, received
    limited = [
        f"{_NAMES[s]} needs {m} point{'s' * (m != 1)} more"
        + (", after what an adjacent stage can give" if s != "post_crash" else "")
        for s, m in missing.items()
    ]
    if stars == 4 and red:
        limited += [f"no red critical body region: {r}" for r in red]
    if used:
        notes.append("stars reached with points of an adjacent stage (2.1.2)")
    if stars == 0:
        notes.append("below the thresholds of 1 star; the protocol names no 0 stars")
    return EuroNcapRating(stars, year, scores, used, tuple(limited), tuple(notes))
