"""Crash results of one node of LS-DYNA's nodout: the head of a dummy, or
the pulse of the vehicle.

- `head_from_nodout`: HIC15, HIC36, 3 ms clip and peak of the resultant
  acceleration of a head or headform node.
- `pulse_from_nodout`: OLC, delta-V, rebound, dynamic crush and
  deceleration of a node on the undeformed body.

Both take the nodout as `crashmetrics.lsdyna.read_nodout` reads it, the
node and the unit system of the model, and return the values with the
curves behind them. Filtering follows SAE J211: each axis of the head with
CFC 1000, the pulse with CFC 60.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from crashmetrics._runs import (
    ACCELERATION_UNIT,
    LENGTH_TO_MM,
    SPEED_TO_M_S,
    filtered,
)
from crashmetrics.acceleration import clip_3ms, peak
from crashmetrics.loadpath import UNITS
from crashmetrics.lsdyna_ascii import AsciiOutput
from crashmetrics.pedestrian.hic import calculate_hic
from crashmetrics.pulse import olc, pulse_summary
from crashmetrics.signals import resultant, to_g

__all__ = ["HeadResult", "PulseResult", "head_from_nodout", "pulse_from_nodout"]

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class HeadResult:
    """Injury values of a head, and its resultant acceleration."""

    node: int
    name: str
    """Title of the node in nodout (may be empty)."""
    hic15: float
    hic15_window: tuple[float, float]
    """ms."""
    hic36: float
    """NaN if the record is shorter than 36 ms."""
    hic36_window: tuple[float, float]
    a3ms: float
    """Cumulative 3 ms clip, g."""
    peak: float
    """g."""
    peak_time: float
    """ms."""
    interval: float
    """Output interval of the nodout, ms."""
    time: FloatArray
    """ms."""
    acceleration: FloatArray
    """Resultant, each axis filtered with CFC 1000, g."""

    @property
    def coarse(self) -> bool:
        """The output interval is above the 0.1 ms SAE J211 needs for CFC
        1000: HIC can be wrong."""
        return self.interval > 0.105


@dataclass(frozen=True)
class PulseResult:
    """The crash pulse of a vehicle at one node."""

    node: int
    name: str
    axis: str
    """Direction of travel at the start: ``"x"``, ``"-x"``, ``"y"`` ..."""
    cfc: float
    speed: float
    """Initial speed, km/h."""
    olc: float
    """Occupant load criterion, g (NaN if the record is too short for it)."""
    delta_v: float
    """km/h."""
    rebound: float
    """Rebound speed, km/h."""
    max_crush: float
    """Largest displacement along the axis, mm."""
    max_crush_time: float
    """ms."""
    peak: float
    """Highest deceleration, g."""
    mean: float
    """Mean deceleration until the vehicle stops, g (NaN if it does not)."""
    time: FloatArray
    """ms, for ``acceleration``."""
    acceleration: FloatArray
    """Along the direction of travel, filtered; negative: deceleration, g."""
    velocity_time: FloatArray
    """ms, for ``velocity`` and ``crush``."""
    velocity: FloatArray
    """Of the node along the direction of travel, as the solver wrote it, km/h."""
    crush: FloatArray
    """Displacement of the node along the direction of travel, mm."""


def _check(nodout: AsciiOutput, node: int, unit_system: str) -> None:
    if unit_system not in UNITS:
        raise ValueError(f"Unknown unit_system {unit_system!r}; known: {list(UNITS)}.")
    if node not in nodout.ids:
        known = [f"{i} {nodout.name(i)}".strip() for i in nodout.ids[:40]]
        more = " ..." if len(nodout.ids) > 40 else ""
        raise ValueError(
            f"Node {node} is not in nodout. Give one of its nodes: "
            f"{', '.join(known)}{more}"
        )


def head_from_nodout(
    nodout: AsciiOutput, node: int, *, unit_system: str = "mm-ms-kg"
) -> HeadResult:
    """Injury values of a dummy head or a headform from its node.

    Parameters
    ----------
    nodout:
        From `crashmetrics.lsdyna.read_nodout` or a binout.
    node:
        Node at the centre of gravity of the head.
    unit_system:
        Unit system of the model.
    """
    _check(nodout, node, unit_system)
    t = np.asarray(nodout.time, dtype=float) * UNITS[unit_system][2] / 1000.0
    axes = []
    for axis in "xyz":
        raw = nodout.channel(f"{axis}_acceleration", node)
        axes.append(filtered(t, to_g(raw, ACCELERATION_UNIT[unit_system]), 1000.0))
    even = axes[0][0]
    a = resultant(*(v for _, v in axes))
    hic15 = calculate_hic(even, a, window_ms=15.0)
    long = even[-1] - even[0] >= 0.036
    hic36 = calculate_hic(even, a, window_ms=36.0) if long else None
    top = peak(even, a)
    return HeadResult(
        node=node,
        name=nodout.name(node),
        hic15=hic15.value,
        hic15_window=(hic15.start_time_ms, hic15.end_time_ms),
        hic36=math.nan if hic36 is None else hic36.value,
        hic36_window=(math.nan, math.nan)
        if hic36 is None
        else (hic36.start_time_ms, hic36.end_time_ms),
        a3ms=clip_3ms(even, a),
        peak=top.value,
        peak_time=top.time * 1000.0,
        interval=float(np.median(np.diff(t))) * 1000.0,
        time=even * 1000.0,
        acceleration=a,
    )


def pulse_from_nodout(
    nodout: AsciiOutput,
    node: int,
    *,
    unit_system: str = "mm-ms-kg",
    cfc: float = 60.0,
) -> PulseResult:
    """Crash pulse from a node on the undeformed body (B-pillar base,
    tunnel). The direction is that of the node's initial velocity.

    Parameters
    ----------
    nodout, unit_system:
        As in `head_from_nodout`.
    node:
        A node of the moving vehicle.
    cfc:
        Filter class of the acceleration; 0: not filtered.
    """
    _check(nodout, node, unit_system)
    to_m_s = SPEED_TO_M_S[unit_system]
    start = [float(nodout.channel(f"{a}_velocity", node)[0]) * to_m_s for a in "xyz"]
    k = int(np.argmax(np.abs(start)))
    axis, v0 = "xyz"[k], abs(start[k])
    if not v0 > 0.5:
        raise ValueError(
            f"Node {node} does not move at the start ({v0:.3g} m/s): the pulse needs a "
            "node of the moving vehicle."
        )
    sign = math.copysign(1.0, start[k])
    t = np.asarray(nodout.time, dtype=float) * UNITS[unit_system][2] / 1000.0
    raw = nodout.channel(f"{axis}_acceleration", node)
    g = sign * to_g(raw, ACCELERATION_UNIT[unit_system])
    even, a = filtered(t, g, cfc)
    s = pulse_summary(even, a * 9.80665, v0=v0)
    try:
        load = olc(even, a * 9.80665, v0=v0).value
    except ValueError:  # the occupant does not reach the restraint in the record
        load = math.nan
    moved = sign * np.asarray(nodout.channel(f"{axis}_displacement", node))
    crush = moved * LENGTH_TO_MM[unit_system]
    far = int(np.argmax(crush))
    speed = sign * np.asarray(nodout.channel(f"{axis}_velocity", node), dtype=float)
    return PulseResult(
        node=node,
        name=nodout.name(node),
        axis=axis if sign > 0 else f"-{axis}",
        cfc=float(cfc),
        speed=v0 * 3.6,
        olc=load,
        delta_v=s.delta_v * 3.6,
        rebound=s.rebound_velocity * 3.6,
        max_crush=float(crush[far]),
        max_crush_time=float(t[far]) * 1000.0,
        peak=s.peak_deceleration / 9.80665,
        mean=math.nan
        if s.mean_deceleration is None
        else s.mean_deceleration / 9.80665,
        time=even * 1000.0,
        acceleration=a,
        velocity_time=t * 1000.0,
        velocity=speed * to_m_s * 3.6,
        crush=crush,
    )
