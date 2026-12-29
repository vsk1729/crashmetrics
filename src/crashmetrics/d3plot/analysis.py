"""What a crash engineer reads from d3plot: intrusion maps, strain hot spots,
a table per part, two runs compared, features for machine learning."""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from html import escape
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from crashmetrics.d3plot._geometry import connected, shell_area
from crashmetrics.d3plot._layout import KINDS
from crashmetrics.d3plot.reader import D3plot, Parts, Point, States, as_d3plot
from crashmetrics.d3plot.results import ElementPeaks, label
from crashmetrics.intrusion import Direction, _rigid_fit, _unit
from crashmetrics.loadpath import _num

__all__ = [
    "HotSpot",
    "IntrusionMap",
    "IntrusionPoint",
    "PartChange",
    "PartResult",
    "PartTable",
    "compare_parts",
    "comparison_table",
    "hot_spot_table",
    "hot_spots",
    "intrusion_history",
    "intrusion_map",
    "part_table",
    "run_features",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
Value = float | int | str | bool | None

_MOST_REFERENCE_NODES = 2000


# --- Nodes that belong to something ------------------------------------------


class _Attached:
    """Which nodes still belong to an element of some parts.

    A node whose elements have all failed flies on freely; its motion says
    nothing about the structure.
    """

    def __init__(self, d3: D3plot, parts: Parts, last: int) -> None:
        self.d3 = d3
        self.always = np.zeros(d3.n_nodes, dtype=bool)
        """Nodes of elements that are there to the end."""
        self.failing: list[tuple[str, IntArray, IntArray]] = []
        for kind in d3.kinds:
            rows = d3._rows(kind, parts)
            nodes = d3._connectivity[kind][0][rows]
            if d3.has_failure and len(rows):
                alive = d3._alive(kind, last, rows)
                if not alive.all():
                    self.failing.append((kind, rows[~alive], nodes[~alive]))
                nodes = nodes[alive]
            self.always[nodes.ravel()] = True

    def at(self, state: int) -> BoolArray:
        """One value per node of the model."""
        if not self.failing:
            return self.always
        on = self.always.copy()
        for kind, rows, nodes in self.failing:
            on[nodes[self.d3._alive(kind, state, rows)].ravel()] = True
        return on


# --- The vehicle's frame -----------------------------------------------------


@dataclass(frozen=True)
class _Frame:
    """Motion of the reference nodes: rotation and centre per state."""

    states: list[int]
    rotation: FloatArray
    start: FloatArray
    centre: FloatArray
    error: float
    text: str

    def local(self, x: FloatArray, i: int) -> FloatArray:
        """Global coordinates in state ``states[i]`` -> as if the reference
        had not moved."""
        return cast(FloatArray, (x - self.centre[i]) @ self.rotation[i] + self.start)


def _frame(
    d3: D3plot,
    reference_parts: Parts,
    reference_nodes: Sequence[int] | None,
    states: list[int],
) -> _Frame | None:
    if reference_parts is None and reference_nodes is None:
        return None
    if reference_parts is not None and reference_nodes is not None:
        raise ValueError("Give reference_parts or reference_nodes, not both.")
    if reference_nodes is not None:
        rows = d3.node_rows(reference_nodes)
        text = f"{len(rows)} nodes"
    else:
        rows = np.flatnonzero(_Attached(d3, reference_parts, states[-1]).always)
        names = [d3.parts[p].label for p in d3.select_parts(reference_parts)]
        text = ", ".join(names[:3]) + (" ..." if len(names) > 3 else "")
        if len(rows) > _MOST_REFERENCE_NODES:
            keep = np.linspace(0, len(rows) - 1, _MOST_REFERENCE_NODES)
            rows = rows[np.unique(keep.astype(np.int64))]
    if len(rows) < 3:
        raise ValueError("A reference needs at least three nodes.")
    x0 = d3.nodes[rows]
    spread = np.linalg.svd(x0 - x0.mean(axis=0), compute_uv=False)
    if spread[1] <= 1e-9 * max(float(spread[0]), 1e-300):
        raise ValueError("The reference nodes lie on one line.")
    track = [x0, *(d3._nodal_values("coordinates", s, rows) for s in states)]
    rotation, start, centre, rms = _rigid_fit(np.stack(track, axis=1))
    return _Frame(
        states, rotation[1:], start, centre[1:], float(np.max(rms, initial=0.0)), text
    )


# --- Intrusion map -----------------------------------------------------------


@dataclass(frozen=True)
class IntrusionPoint:
    """Intrusion at a measuring point (its nearest node)."""

    name: str
    node_id: int
    distance: float
    """From the point asked for to the node."""
    dynamic: float
    time: float
    static: float


@dataclass(frozen=True)
class IntrusionMap:
    """Intrusion of every node of some parts, relative to the vehicle."""

    run: str
    parts: tuple[str, ...]
    direction: tuple[float, float, float] | None
    """Unit vector in the initial axes; None: resultant."""
    node_ids: IntArray
    coordinates: FloatArray
    """Initial coordinates, shape (n, 3)."""
    dynamic: FloatArray
    """Largest intrusion over the output times, per node, while the node
    belonged to an element."""
    time: FloatArray
    """Output time of the largest intrusion."""
    static: FloatArray
    """Intrusion in the last state; NaN for nodes whose elements have all
    failed (they fly on freely)."""
    shells: IntArray
    """Shells of the parts, as rows of the nodes above, shape (m, 4)."""
    areas: FloatArray
    """Initial areas of the shells."""
    reference: str
    reference_error: float
    """Largest RMS distance of the reference nodes from a rigid motion. Large
    values mean that the reference deforms: choose other parts."""

    @property
    def peak(self) -> IntrusionPoint:
        """The node with the largest intrusion."""
        return self._point("peak", int(np.nanargmax(self.dynamic)), 0.0)

    def _point(self, name: str, i: int, distance: float) -> IntrusionPoint:
        return IntrusionPoint(
            name,
            int(self.node_ids[i]),
            distance,
            float(self.dynamic[i]),
            float(self.time[i]),
            float(self.static[i]),
        )

    def at(
        self, points: Mapping[str, Sequence[float]] | Mapping[str, int]
    ) -> list[IntrusionPoint]:
        """Intrusion at named measuring points: initial coordinates (the
        nearest node is taken) or node IDs."""
        out = []
        for name, where in points.items():
            if isinstance(where, (int, np.integer)):
                hits = np.flatnonzero(self.node_ids == where)
                if not len(hits):
                    raise KeyError(f"{name}: node {where} is not in the map.")
                out.append(self._point(name, int(hits[0]), 0.0))
                continue
            xyz = np.asarray(where, dtype=float)
            if xyz.shape != (3,):
                raise ValueError(f"{name}: give three coordinates or a node ID.")
            d = np.linalg.norm(self.coordinates - xyz, axis=1)
            i = int(np.argmin(d))
            out.append(self._point(name, i, float(d[i])))
        return out

    def _view(self) -> tuple[int, int, float, FloatArray]:
        """The map as the occupants see it, against the intrusion: horizontal
        axis (to the right) and vertical axis, the sign of the horizontal
        one, and the direction towards the occupants."""
        d = np.array(self.direction if self.direction else (-1.0, 0.0, 0.0))
        main = int(np.argmax(np.abs(d)))
        up = 0 if main == 2 else 2
        towards = np.zeros(3)
        towards[main] = -np.sign(d[main])
        right = np.cross(towards, np.eye(3)[up])
        across = int(np.argmax(np.abs(right)))
        return across, up, float(np.sign(right[across])), -towards

    def zones(
        self, rows: int = 4, columns: int = 5, static: bool = False
    ) -> tuple[list[str], list[str], FloatArray]:
        """The largest intrusion per zone: names of the columns, names of the
        rows from the top, and the values (NaN where no node lies).

        The parts are seen from the occupants (against the direction of
        intrusion) and divided into equal rows and columns; the names give the
        initial coordinates of the zones.
        """
        values = self.static if static else self.dynamic
        h, v, sign, _ = self._view()
        a, b = self.coordinates[:, h] * sign, self.coordinates[:, v]
        edges_a = np.linspace(np.min(a), np.max(a), columns + 1)
        edges_b = np.linspace(np.min(b), np.max(b), rows + 1)
        i = np.clip(np.searchsorted(edges_a, a, side="right") - 1, 0, columns - 1)
        j = np.clip(np.searchsorted(edges_b, b, side="right") - 1, 0, rows - 1)
        best = np.full((rows, columns), -np.inf)
        known = np.isfinite(values)
        np.maximum.at(best, (j[known], i[known]), values[known])
        axis = "xyz"
        across = [
            f"{axis[h]} {edges_a[k] * sign:.0f} to {edges_a[k + 1] * sign:.0f}"
            for k in range(columns)
        ]
        up = [f"{edges_b[r]:.0f} to {edges_b[r + 1]:.0f}" for r in range(rows)]
        best[np.isneginf(best)] = np.nan
        return across, [f"{axis[v]} {t}" for t in up[::-1]], best[::-1]

    def grid(self, rows: int = 4, columns: int = 5, static: bool = False) -> str:
        """Markdown table of `zones`."""
        across, up, values = self.zones(rows, columns, static)
        axis = up[0][0]
        lines = [f"| {axis} | " + " | ".join(across) + " |"]
        lines.append("| --- |" + " --- |" * columns)
        for name, row in zip(up, values.tolist(), strict=True):
            cells = ["" if not math.isfinite(c) else f"{c:.0f}" for c in row]
            lines.append(f"| {name[2:]} | " + " | ".join(cells) + " |")
        return "\n".join(lines)

    def _per_shell(self, static: bool) -> FloatArray:
        values = self.static if static else self.dynamic
        q = values[self.shells]
        triangle = self.shells[:, 2] == self.shells[:, 3]
        return cast(FloatArray, np.where(triangle, q[:, :3].mean(1), q.mean(1)))

    def area_above(self, limit: float, static: bool = False) -> float:
        """Initial area of the shells whose mean intrusion is at least
        ``limit``."""
        with np.errstate(invalid="ignore"):
            return float(self.areas[self._per_shell(static) >= limit].sum())

    def summary(self) -> str:
        """Short text: parts, reference, largest dynamic and static value."""
        p = self.peak
        k = int(np.nanargmax(self.static))
        along = "resultant" if self.direction is None else _axis_name(self.direction)
        x = self.coordinates[int(np.nanargmax(self.dynamic))]
        return "\n".join(
            [
                f"Intrusion map, {self.run}: {', '.join(self.parts)}",
                f"  {len(self.node_ids)} nodes, {along}, relative to "
                f"{self.reference} (rigid within {_num(self.reference_error)})",
                f"  largest dynamic {_num(p.dynamic)} at time {p.time:.4g}, node "
                f"{p.node_id} at ({_place(x)})",
                f"  largest static {_num(float(self.static[k]))}, node "
                f"{int(self.node_ids[k])}",
            ]
        )

    def to_csv(self, path: str | Path) -> Path:
        """One row per node: ID, initial x, y, z, dynamic, its time, static."""
        p = Path(path)
        with p.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["node_id", "x", "y", "z", "dynamic", "time", "static"])
            for i in range(len(self.node_ids)):
                numbers = (
                    *self.coordinates[i],
                    self.dynamic[i],
                    self.time[i],
                    self.static[i],
                )
                writer.writerow(
                    [
                        int(self.node_ids[i]),
                        *(f"{v:.7g}" if math.isfinite(v) else "" for v in numbers),
                    ]
                )
        return p

    def to_svg(
        self,
        path: str | Path,
        *,
        bands: Sequence[float] | None = None,
        static: bool = False,
        width: int = 900,
        title: str | None = None,
        unit: str = "mm",
    ) -> Path:
        """Draw the map as an SVG picture (opens in any browser, goes into
        reports): the shells seen from the occupants, coloured by intrusion.

        ``bands``: limits between the colours, e.g. ``(50, 100, 150)``;
        default five to seven round steps. Every shell shows its mean value
        when the mouse is over it; shells without one (failed) are left out.
        """
        if not len(self.shells):
            raise ValueError("The parts have no shells to draw.")
        value = self._per_shell(static)
        nodal = self.static if static else self.dynamic
        top = float(np.nanmax(nodal))
        limits = _nice_bands(top) if bands is None else sorted(float(b) for b in bands)
        if len(limits) + 1 > len(_BLUES):
            raise ValueError(f"At most {len(_BLUES) - 1} band limits.")
        colours = _ramp(len(limits) + 1)
        h, v, sign, towards = self._view()
        a, b = self.coordinates[:, h] * sign, self.coordinates[:, v]
        left, right, head, foot = 64, 170, 64, 46
        scale = (width - left - right) / max(float(np.ptp(a)), 1e-9)
        height = head + foot + scale * float(np.ptp(b))
        if height > 1.4 * width:
            scale *= (1.4 * width - head - foot) / (height - head - foot)
            height = 1.4 * width
        px = left + (a - np.min(a)) * scale
        py = height - foot - (b - np.min(b)) * scale
        kind = "static" if static else "dynamic"
        heading = title or f"{', '.join(self.parts)}: {kind} intrusion"
        ink, soft = "#191919", "#666666"
        out = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} '
            f'{height:.0f}" width="{width}" height="{height:.0f}" '
            'font-family="Helvetica, Arial, sans-serif">',
            f'<rect width="{width}" height="{height:.0f}" fill="#ffffff"/>',
            f'<text x="{left}" y="26" font-size="17" font-weight="600" fill="{ink}">'
            f"{escape(heading)}</text>",
            f'<text x="{left}" y="46" font-size="12" fill="{soft}">'
            f"{escape(self.run)}, relative to {escape(self.reference)}, "
            f"{'resultant' if self.direction is None else _axis_name(self.direction)}"
            f", {escape(unit)}</text>",
        ]
        # Where parts overlap, the one nearer to the occupants is in front.
        near = self.coordinates[self.shells].mean(axis=1) @ towards
        for i in np.argsort(near, kind="stable").tolist():
            row, val = self.shells[i], float(value[i])
            if not math.isfinite(val):
                continue
            colour = colours[int(np.searchsorted(limits, val, side="right"))]
            corners = " ".join(f"{px[k]:.1f},{py[k]:.1f}" for k in dict.fromkeys(row))
            out.append(
                f'<polygon points="{corners}" fill="{colour}" stroke="{colour}" '
                f'stroke-width="0.6"><title>{val:.0f} {escape(unit)}</title></polygon>'
            )
        # The scale, largest band on top.
        names = _band_names(limits)
        x0 = width - right + 26
        out.append(
            f'<text x="{x0}" y="{head + 8}" font-size="12" fill="{soft}">'
            f"{escape(unit)}</text>"
        )
        for i, (colour, name) in enumerate(
            zip(reversed(colours), reversed(names), strict=True)
        ):
            y = head + 18 + 24 * i
            out.append(
                f'<rect x="{x0}" y="{y}" width="18" height="22" fill="{colour}"/>'
                f'<text x="{x0 + 26}" y="{y + 15}" font-size="12" fill="{ink}">'
                f"{escape(name)}</text>"
            )
        # Axes: the corners of the parts in initial coordinates.
        axis = "xyz"
        base = height - foot
        for share in (0.0, 0.5, 1.0):
            at = left + share * float(np.ptp(a)) * scale
            place = float(np.min(a) + share * np.ptp(a)) * sign + 0.0
            out.append(
                f'<text x="{at:.1f}" y="{base + 18:.1f}" font-size="11" fill="{soft}" '
                f'text-anchor="middle">{axis[h]} {place:.0f}</text>'
            )
            up = base - share * float(np.ptp(b)) * scale
            place = float(np.min(b) + share * np.ptp(b))
            out.append(
                f'<text x="{left - 8}" y="{up + 4:.1f}" font-size="11" fill="{soft}" '
                f'text-anchor="end">{axis[v]} {place:.0f}</text>'
            )
        # The largest value.
        node = int(np.nanargmax(nodal))
        cx, cy = float(px[node]), float(py[node])
        flip = cx > left + 0.75 * (width - left - right)
        label = f"{top:.0f} {unit}, node {int(self.node_ids[node])}"
        text = (
            f'<text x="{cx + (-11 if flip else 11):.1f}" y="{cy - 9:.1f}" '
            f'font-size="13" font-weight="600" '
            f'text-anchor="{"end" if flip else "start"}"'
        )
        out += [
            f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="5" fill="#ffffff" '
            f'stroke="{ink}" stroke-width="2"/>',
            f'{text} stroke="#ffffff" stroke-width="4" stroke-linejoin="round" '
            f'fill="#ffffff">{escape(label)}</text>',
            f'{text} fill="{ink}">{escape(label)}</text>',
        ]
        out.append("</svg>")
        p = Path(path)
        p.write_text("\n".join(out), encoding="utf-8")
        return p


_BLUES = (
    "#cce3fd", "#b6d5f8", "#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced",
    "#257de0", "#2370cd", "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e",
)  # fmt: skip
"""One hue from light to dark: more intrusion, darker."""


def _ramp(count: int) -> list[str]:
    at = np.linspace(0, len(_BLUES) - 1, max(count, 2))
    return [_BLUES[int(round(i))] for i in at][:count]


def _nice_bands(top: float) -> list[float]:
    """Round limits that give five to seven bands up to ``top``."""
    if not top > 0:
        return [1.0]
    raw = top / 5.5
    power = 10.0 ** math.floor(math.log10(raw))
    step = min((1.0, 2.0, 2.5, 5.0, 10.0), key=lambda m: abs(m * power - raw)) * power
    return [step * i for i in range(1, int(math.ceil(top / step - 1e-9)))] or [step]


def _band_names(limits: Sequence[float]) -> list[str]:
    text = [f"{v:g}" for v in limits]
    middle = [f"{a} to {b}" for a, b in zip(text, text[1:], strict=False)]
    return [f"below {text[0]}", *middle, f"{text[-1]} and more"]


def _axis_name(direction: Sequence[float]) -> str:
    d = np.asarray(direction, dtype=float)
    main = int(np.argmax(np.abs(d)))
    if abs(d[main]) > 1.0 - 1e-9:
        return f"along {'-' if d[main] < 0 else ''}{'xyz'[main]}"
    return "along ({:.3g}, {:.3g}, {:.3g})".format(*d)


def intrusion_map(
    run: D3plot | str | Path,
    parts: Parts,
    *,
    reference_parts: Parts = None,
    reference_nodes: Sequence[int] | None = None,
    direction: Direction | None = None,
    states: States = None,
) -> IntrusionMap:
    """Return the intrusion of every node of some parts.

    Parameters
    ----------
    run:
        A `D3plot` or the path of one.
    parts:
        Part IDs and title patterns (``"Toe board*"``).
    reference_parts, reference_nodes:
        What the intrusion is measured against: parts that stay undeformed
        (``"Rear floor*"``, rear seat cross member, sills behind the
        B-pillar), or at least three node IDs. Their best-fit rigid motion
        (translation and rotation) is removed, as in
        `crashmetrics.intrusion.intrusion`. Without a reference the motion
        of the whole vehicle is included.
    direction:
        ``"-x"``, ``"z"`` ... or a vector in the initial axes, for example
        rearward: ``"-x"`` if x points forward, ``"x"`` if it points
        rearward. Default: the resultant.
    states:
        Output states to look at, default all. The dynamic value is the
        largest at these times: the peak between two of them is not in the
        file.
    """
    d3 = as_d3plot(run)
    wanted = d3._state_list(states)
    rows = d3.part_nodes(parts)
    x0 = d3.nodes[rows]
    frame = _frame(d3, reference_parts, reference_nodes, wanted)
    attached = _Attached(d3, parts, wanted[-1])
    unit = None if direction is None else _unit(direction)
    best = np.full(len(rows), -np.inf)
    when = np.zeros(len(rows), dtype=np.int64)
    now = np.zeros(len(rows))
    for i, s in enumerate(wanted):
        x = d3._nodal_values("coordinates", s, rows)
        moved = (x if frame is None else frame.local(x, i)) - x0
        now = np.linalg.norm(moved, axis=1) if unit is None else moved @ unit
        now = np.where(attached.at(s)[rows], now, np.nan)
        with np.errstate(invalid="ignore"):
            higher = now > best
        best[higher] = now[higher]
        when[higher] = s
    best[np.isneginf(best)] = np.nan
    shells = d3.elements("shell", parts).nodes
    chosen = [d3.parts[p].label for p in d3.select_parts(parts)]
    return IntrusionMap(
        _run_name(d3),
        tuple(chosen),
        None if unit is None else (float(unit[0]), float(unit[1]), float(unit[2])),
        d3.node_ids[rows],
        x0,
        best,
        d3.time[when],
        now,
        np.searchsorted(rows, shells).astype(np.int64),
        shell_area(d3.nodes[shells]),
        "the global system" if frame is None else frame.text,
        0.0 if frame is None else frame.error,
    )


def intrusion_history(
    run: D3plot | str | Path,
    nodes: int | Sequence[int],
    *,
    reference_parts: Parts = None,
    reference_nodes: Sequence[int] | None = None,
    direction: Direction | None = None,
    states: States = None,
) -> tuple[FloatArray, FloatArray]:
    """Return the intrusion of chosen nodes over the output times, for
    example of the node with the largest intrusion of a map.

    ``reference_parts``, ``reference_nodes``, ``direction`` and ``states`` as
    for `intrusion_map`.

    Returns
    -------
    The output times, and the intrusion with one column per node.
    """
    ids = [int(nodes)] if isinstance(nodes, (int, np.integer)) else list(nodes)
    d3 = as_d3plot(run)
    wanted = d3._state_list(states)
    moved = _moved(d3, ids, reference_parts, reference_nodes, wanted)
    if direction is None:
        value = np.linalg.norm(moved, axis=2)
    else:
        value = moved @ _unit(direction)
    return d3.time[wanted], value


def _moved(
    d3: D3plot,
    ids: Sequence[int],
    reference_parts: Parts,
    reference_nodes: Sequence[int] | None,
    states: list[int],
) -> FloatArray:
    """Movement of nodes relative to the reference, shape (states, nodes, 3)."""
    rows = d3.node_rows(ids)
    x0 = d3.nodes[rows]
    frame = _frame(d3, reference_parts, reference_nodes, states)
    out = np.empty((len(states), len(rows), 3))
    for i, s in enumerate(states):
        x = d3._nodal_values("coordinates", s, rows)
        out[i] = (x if frame is None else frame.local(x, i)) - x0
    return out


def main_direction(
    run: D3plot | str | Path,
    parts: Parts,
    *,
    reference_parts: Parts = None,
    states: States = None,
) -> str:
    """The axis (``"-x"``, ``"y"`` ...) along which the node with the largest
    resultant intrusion moves most."""
    d3 = as_d3plot(run)
    wanted = d3._state_list(states)
    peak = intrusion_map(d3, parts, reference_parts=reference_parts, states=wanted).peak
    at = [int(np.argmin(np.abs(d3.time - peak.time)))]
    v = _moved(d3, [peak.node_id], reference_parts, None, at)[0, 0]
    k = int(np.argmax(np.abs(v)))
    return ("-" if v[k] < 0 else "") + "xyz"[k]


def _run_name(d3: D3plot) -> str:
    return d3.path.resolve().parent.name or d3.path.name


# --- Hot spots ---------------------------------------------------------------


@dataclass(frozen=True)
class HotSpot:
    """Neighbouring elements above a threshold, as one place."""

    value: float
    """Highest value."""
    kind: str
    element_id: int
    """The element with the highest value."""
    part_id: int
    name: str
    """Title of that element's part."""
    time: float
    """Output time of the highest value."""
    start: float
    """First output time at which that element reaches the threshold."""
    elements: int
    """Elements of the place at or above the threshold."""
    failed: int
    """How many of them are deleted by the end."""
    position: tuple[float, float, float]
    """Initial centre of the element."""
    part_ids: tuple[int, ...]
    """All parts the place reaches into."""


def hot_spots(
    run: D3plot | str | Path,
    quantity: str = "plastic_strain",
    threshold: float | None = None,
    parts: Parts = None,
    *,
    kinds: str | Sequence[str] | None = None,
    point: Point = "max",
    top: int | None = 10,
    peaks: ElementPeaks | None = None,
) -> list[HotSpot]:
    """Find the places where a quantity is high, highest first.

    The highest elements of a run are usually neighbours. This groups the
    elements at or above ``threshold`` that share nodes (across parts of one
    element type) and gives one entry per group.

    Parameters
    ----------
    run:
        A `D3plot` or the path of one.
    quantity, parts, kinds, point:
        As for `D3plot.peaks`.
    threshold:
        Default: half of the highest value.
    top:
        Number of places (None: all).
    peaks:
        The result of `D3plot.peaks` for this quantity, to save reading the
        states again.
    """
    d3 = as_d3plot(run)
    p = d3.peaks(quantity, parts, kinds, point) if peaks is None else peaks
    if p.quantity != quantity:
        raise ValueError(f"peaks holds {p.quantity}, not {quantity}.")
    finite = np.isfinite(p.value)
    if not finite.any():
        return []
    limit = 0.5 * float(np.max(p.value[finite])) if threshold is None else threshold
    high = finite & (p.value >= limit) & (p.value > 0)
    out = []
    for code in np.unique(p.codes[high]):
        kind = KINDS[int(code)]
        here = np.flatnonzero(high & (p.codes == code))
        rows = d3.element_rows(kind, p.element_ids[here])
        group = connected(d3._connectivity[kind][0][rows])
        gone = (
            ~d3._alive(kind, d3.n_states - 1, rows)
            if d3.has_failure
            else np.zeros(len(rows), dtype=bool)
        )
        order = np.lexsort((-p.value[here], group))
        first = order[np.unique(group[order], return_index=True)[1]]
        sizes = np.bincount(group)
        failed = np.bincount(group, gone).astype(np.int64)
        centres = d3._centres(kind, rows[first])
        reach: dict[int, set[int]] = {}
        for g, pid in zip(group.tolist(), p.part_ids[here].tolist(), strict=True):
            reach.setdefault(g, set()).add(pid)
        for g, (k, c) in enumerate(zip(first.tolist(), centres, strict=True)):
            i = int(here[k])
            pid = int(p.part_ids[i])
            out.append(
                HotSpot(
                    float(p.value[i]),
                    kind,
                    int(p.element_ids[i]),
                    pid,
                    p.names.get(pid, ""),
                    float(p.time[i]),
                    math.nan,
                    int(sizes[g]),
                    int(failed[g]),
                    (float(c[0]), float(c[1]), float(c[2])),
                    tuple(sorted(reach[g])),
                )
            )
    out.sort(key=lambda h: -h.value)
    return [_with_start(d3, h, quantity, limit, point) for h in out[:top]]


def _with_start(
    d3: D3plot, spot: HotSpot, quantity: str, limit: float, point: Point
) -> HotSpot:
    history = d3.element_history(spot.element_id, quantity, spot.kind, point)
    with np.errstate(invalid="ignore"):
        reached = np.flatnonzero(history >= limit)
    start = float(d3.time[reached[0]]) if len(reached) else spot.time
    return replace(spot, start=start)


def _place(position: Sequence[float]) -> str:
    """Coordinates as whole numbers, or with one decimal in small models."""
    digits = 0 if max(abs(float(c)) for c in position) >= 100 else 1
    text = (f"{float(c):.{digits}f}" for c in position)
    return ", ".join("0" if t in ("-0", "-0.0") else t for t in text)


def hot_spot_table(spots: Sequence[HotSpot], quantity: str = "plastic_strain") -> str:
    """Markdown table of hot spots."""
    lines = [
        f"| # | Part | {label(quantity)} | Element | Position | Time | From | "
        "Elements | Failed |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, s in enumerate(spots, 1):
        lines.append(
            f"| {i} | {s.name or 'part'} ({s.part_id}) | {_num(s.value)} | {s.kind} "
            f"{s.element_id} | {_place(s.position)} | "
            f"{s.time:.4g} | {s.start:.4g} | {s.elements} | {s.failed} |"
        )
    return "\n".join(lines)


# --- Table per part ----------------------------------------------------------


@dataclass(frozen=True)
class PartResult:
    """The main results of one part; NaN where the file has no data."""

    part_id: int
    name: str
    elements: int
    plastic_strain: float
    """Highest over the run."""
    plastic_strain_element: int
    plastic_strain_time: float
    plastic_strain_p95: float
    """95 % of the part's elements stay below it."""
    strained: float
    """% of the elements that reach the strain threshold."""
    failed: int
    """Elements deleted by the end."""
    first_failure: float
    """Output time at which the first ones are gone."""
    thinning: float
    """Highest thinning of a shell, % of its first thickness."""
    internal_energy: float
    """In the last state, in the energy unit of the model."""
    displacement: float
    """Largest displacement of a node, relative to the reference if one was
    given, else in the global system."""


@dataclass(frozen=True)
class PartTable:
    """`PartResult` of every part."""

    run: str
    rows: tuple[PartResult, ...]
    threshold: float
    """Plastic strain counted as strained."""
    reference: str

    def __len__(self) -> int:
        return len(self.rows)

    def row(self, part: int | str) -> PartResult:
        """One part, by ID or title."""
        for r in self.rows:
            if part in (r.part_id, r.name):
                return r
        raise KeyError(f"No part {part!r}; parts: {[r.part_id for r in self.rows]}.")

    def table(self, top: int | None = 15) -> str:
        """Markdown table, highest plastic strain first."""

        def key(r: PartResult) -> float:
            return -r.plastic_strain if math.isfinite(r.plastic_strain) else math.inf

        lines = [
            "| Part | Plastic strain | Element | At | 95 % below | "
            f">= {self.threshold:g} | Failed | Thinning | Internal energy | "
            "Displacement |",
            "| --- |" + " --- |" * 9,
        ]
        for r in sorted(self.rows, key=key)[:top]:
            has = math.isfinite(r.plastic_strain)
            lines.append(
                f"| {r.name or 'part'} ({r.part_id}) | {_num(r.plastic_strain)} | "
                f"{r.plastic_strain_element if has else '-'} | "
                f"{f'{r.plastic_strain_time:.4g}' if has else '-'} | "
                f"{_num(r.plastic_strain_p95)} | "
                f"{f'{r.strained:.1f} %' if has else '-'} | "
                f"{r.failed if r.failed >= 0 else '-'} | "
                f"{f'{r.thinning:.1f} %' if math.isfinite(r.thinning) else '-'} | "
                f"{_num(r.internal_energy)} | {_num(r.displacement)} |"
            )
        return "\n".join(lines)

    def to_csv(self, path: str | Path) -> Path:
        """One row per part."""
        p = Path(path)
        names = list(PartResult.__dataclass_fields__)
        with p.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(names)
            for r in self.rows:
                values = [getattr(r, n) for n in names]
                writer.writerow(
                    [
                        ("" if math.isnan(v) else f"{v:.7g}")
                        if isinstance(v, float)
                        else v
                        for v in values
                    ]
                )
        return p


def part_table(
    run: D3plot | str | Path,
    parts: Parts = None,
    *,
    threshold: float = 0.1,
    reference_parts: Parts = None,
    reference_nodes: Sequence[int] | None = None,
    states: States = None,
    peaks: ElementPeaks | None = None,
) -> PartTable:
    """Return plastic strain, failure, thinning, energy and displacement of
    every part.

    ``threshold`` is the plastic strain from which an element counts as
    strained; ``reference_parts`` or ``reference_nodes`` take the motion of
    the vehicle out of the displacements, as for `intrusion_map`. ``peaks``:
    the result of ``d3.peaks("plastic_strain", parts, states=states)``, if it
    is known already.
    """
    d3 = as_d3plot(run)
    wanted = d3._state_list(states)
    chosen = d3.select_parts(parts)
    nan = math.nan
    strain: dict[int, tuple[float, int, float, float, float]] = {}
    if any("plastic_strain" in d3.quantities(k) for k in d3.kinds):
        if peaks is None:
            peaks = d3.peaks("plastic_strain", chosen, states=wanted)
        known = np.isfinite(peaks.value)
        order = np.argsort(peaks.part_ids[known], kind="stable")
        sorted_ids, sorted_values = (
            peaks.part_ids[known][order],
            peaks.value[known][order],
        )
        for worst in peaks.by_part():
            a, b = np.searchsorted(sorted_ids, (worst.part_id, worst.part_id + 1))
            v = sorted_values[a:b]
            strain[worst.part_id] = (
                worst.value,
                worst.element_id,
                worst.time,
                float(np.percentile(v, 95.0)),
                100.0 * float(np.mean(v >= threshold)),
            )
    failed: dict[int, tuple[int, float]] = {}
    if d3.has_failure:
        failed = {
            r.part_id: (r.failed, r.first) for r in d3.failed_elements(chosen).by_part()
        }
    thinning: dict[int, float] = {}
    if "thinning" in d3.quantities("shell") and len(d3._rows("shell", chosen)):
        worst_thinning = d3.peaks("thinning", chosen, "shell", states=wanted)
        thinning = {r.part_id: r.value for r in worst_thinning.by_part()}
    energy: dict[int, float] = {}
    try:
        e = d3.part_energies()
    except ValueError:
        pass
    else:
        energy = {
            int(i): float(v)
            for i, v in zip(e.part_ids, e.internal[wanted[-1]], strict=True)
        }
    moved, text = _part_displacements(
        d3, chosen, _frame(d3, reference_parts, reference_nodes, wanted), wanted
    )
    rows = []
    for pid in chosen:
        part = d3.parts[pid]
        s = strain.get(pid, (nan, 0, nan, nan, nan))
        f = failed.get(pid, (0 if d3.has_failure else -1, nan))
        rows.append(
            PartResult(
                pid,
                part.name,
                part.count,
                *s,
                *f,
                thinning.get(pid, nan),
                energy.get(pid, nan),
                moved.get(pid, nan),
            )
        )
    return PartTable(_run_name(d3), tuple(rows), threshold, text)


def _part_displacements(
    d3: D3plot, parts: list[int], frame: _Frame | None, states: list[int]
) -> tuple[dict[int, float], str]:
    """Largest nodal displacement per part over the states."""
    if "coordinates" not in d3._layout.nodal:
        return {}, ""
    rows = d3.part_nodes(parts)
    x0 = d3.nodes[rows]
    attached = _Attached(d3, parts, states[-1])
    best = np.zeros(d3.n_nodes)
    for i, s in enumerate(states):
        x = d3._nodal_values("coordinates", s, rows)
        x = x if frame is None else frame.local(x, i)
        moved = np.linalg.norm(x - x0, axis=1)
        best[rows] = np.maximum(best[rows], np.where(attached.at(s)[rows], moved, 0.0))
    most = np.zeros(d3._layout.n_parts + 1)
    for nodes, part in d3._connectivity.values():
        if len(part):
            np.maximum.at(most, part, best[nodes].max(axis=1))
    out = {pid: float(most[d3.parts[pid].index]) for pid in parts}
    return out, "the global system" if frame is None else frame.text


# --- Two runs ----------------------------------------------------------------


@dataclass(frozen=True)
class PartChange:
    """One part in two runs."""

    part_id: int
    name: str
    baseline: PartResult | None
    variant: PartResult | None

    def change(self, quantity: str = "plastic_strain") -> float:
        """Variant less baseline of a `PartResult` field (NaN if the part is
        missing in one run)."""
        if self.baseline is None or self.variant is None:
            return math.nan
        return float(getattr(self.variant, quantity)) - float(
            getattr(self.baseline, quantity)
        )


def compare_parts(
    baseline: PartTable, variant: PartTable, sort: str = "plastic_strain"
) -> list[PartChange]:
    """Compare two runs part by part (by part ID; the meshes may differ),
    largest change of ``sort`` first, parts of only one run last.

    ``sort``: a field of `PartResult`, for example ``"plastic_strain"``,
    ``"failed"``, ``"internal_energy"`` or ``"displacement"``.
    """
    if sort not in PartResult.__dataclass_fields__:
        raise ValueError(f"No field {sort!r} in PartResult.")
    a = {r.part_id: r for r in baseline.rows}
    b = {r.part_id: r for r in variant.rows}
    out = []
    for pid in dict.fromkeys([*a, *b]):
        known = b.get(pid) or a[pid]
        out.append(PartChange(pid, known.name, a.get(pid), b.get(pid)))

    def key(c: PartChange) -> tuple[bool, float]:
        d = c.change(sort)
        return not math.isfinite(d), -abs(d) if math.isfinite(d) else 0.0

    return sorted(out, key=key)


def comparison_table(changes: Sequence[PartChange], top: int | None = 10) -> str:
    """Markdown table of `compare_parts`: ``baseline -> variant``, or one
    number where both print the same. Parts in which nothing changed are only
    counted."""

    def value(r: PartResult | None, field: str, unit: str) -> str:
        v = math.nan if r is None else getattr(r, field)
        if not math.isfinite(v) or (field == "failed" and v < 0):
            return "-"
        return (str(v) if isinstance(v, int) else _num(float(v), 3)) + unit

    columns = {
        "Plastic strain": ("plastic_strain", ""),
        "Failed": ("failed", ""),
        "Thinning": ("thinning", " %"),
        "Internal energy": ("internal_energy", ""),
        "Displacement": ("displacement", ""),
    }
    rows = []
    for c in changes:
        pairs = [
            (value(c.baseline, *column), value(c.variant, *column))
            for column in columns.values()
        ]
        if any(before != after for before, after in pairs):
            cells = " | ".join(
                before if before == after else f"{before} -> {after}"
                for before, after in pairs
            )
            rows.append(f"| {c.name or 'part'} ({c.part_id}) | {cells} |")
    shown = rows if top is None else rows[:top]
    lines = [f"| Part | {' | '.join(columns)} |", "| --- |" + " --- |" * len(columns)]
    lines += shown
    notes = []
    if len(rows) > len(shown):
        notes.append(f"{len(rows)} parts changed")
    if len(changes) > len(rows):
        notes.append(f"{len(changes) - len(rows)} without a change")
    return "\n".join([*lines, *(["", f"({', '.join(notes)})"] if notes else [])])


# --- Machine learning --------------------------------------------------------


def run_features(
    run: D3plot | str | Path | PartTable,
    parts: Parts = None,
    *,
    threshold: float = 0.1,
    reference_parts: Parts = None,
    prefix: str = "",
) -> dict[str, Value]:
    """Numbers per part as one flat row, for `feature_table`.

    Keys are ``<part ID>.<name of the value>`` (``120.plastic_strain``,
    ``120.failed`` ...), so the same part has the same column in every run.
    ``run`` may be a `PartTable` that was already computed.
    """
    table = (
        run
        if isinstance(run, PartTable)
        else part_table(
            run, parts, threshold=threshold, reference_parts=reference_parts
        )
    )
    names = (
        "plastic_strain",
        "plastic_strain_time",
        "plastic_strain_p95",
        "strained",
        "failed",
        "thinning",
        "internal_energy",
        "displacement",
    )
    return {
        f"{prefix}{r.part_id}.{n}": getattr(r, n) for r in table.rows for n in names
    }
