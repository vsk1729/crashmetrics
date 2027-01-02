"""Closest distance between parts over time, from a d3plot.

How near does the engine come to the firewall, or the sill to the battery,
and when? The distance is between the surfaces: the real faces of shells and
solids, not their nodes, less half the thickness of the shells on both sides.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from crashmetrics.d3plot._distance import boxes, closest_pair
from crashmetrics.d3plot._geometry import corners_only, element_centres, skin
from crashmetrics.d3plot.reader import D3plot, Parts, States, as_d3plot

__all__ = ["PartGap", "part_gap"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

_TOUCH = 0.1
"""Parts touch below this share of the sum of their half thicknesses: a
contact lets them come a little too near or keeps them a little apart."""


@dataclass
class _Faces:
    """Triangles of a surface, in the order that `closest_pair` needs."""

    nodes: IntArray
    """Rows of the nodes, (n, 3)."""
    kind: NDArray[np.int8]
    """Place in ``_Surface.kinds``."""
    row: IntArray
    """Row of the element in its type."""


class _Surface:
    """The surface of some parts in every state."""

    def __init__(
        self, d3: D3plot, parts: list[int], thickness: bool | Mapping[int, float]
    ) -> None:
        self.d3, self.parts = d3, parts
        self.rows = {k: d3._rows(k, parts) for k in d3.kinds}
        self.rows = {k: r for k, r in self.rows.items() if len(r)}
        self.kinds = list(self.rows)
        self.nodes = d3.part_nodes(parts)
        self.use_thickness = thickness is not False
        self._given: FloatArray | None = None
        if isinstance(thickness, Mapping) and "shell" in self.rows:
            self._given = np.full(d3._layout.n_parts + 1, np.nan)
            for pid, t in thickness.items():
                if pid in d3.parts:
                    self._given[d3.parts[pid].index] = t
        self._known: tuple[tuple[int, ...], _Faces] | None = None
        self.without: set[int] = set()
        """Parts of shells whose thickness is not known."""

    def _alive(self, state: int) -> dict[str, IntArray]:
        if not self.d3.has_failure:
            return self.rows
        return {k: r[self.d3._alive(k, state, r)] for k, r in self.rows.items()}

    def faces(self, state: int) -> _Faces:
        alive = self._alive(state)
        count = tuple(len(r) for r in alive.values())
        if self._known is not None and self._known[0] == count:
            return self._known[1]
        nodes, kind, row = [], [], []
        for k, name in enumerate(self.kinds):
            rows = alive[name]
            if not len(rows):
                continue
            conn = self.d3._connectivity[name][0][rows]
            if name == "beam":
                tri, own = conn[:, [0, 1, 1]], rows
            else:
                if name != "shell":
                    if name == "solid" and self.d3._layout.control["nel8"] < 0:
                        conn = corners_only(self.d3.nodes, conn)
                    conn, rows = skin(conn, rows)
                tri = np.concatenate([conn[:, [0, 1, 2]], conn[:, [0, 2, 3]]])
                own = np.concatenate([rows, rows])
                # A triangle repeats a corner: one of its halves is nothing.
                a, b, c = tri.T
                real = (a != b) & (b != c) & (a != c)
                tri, own = tri[real], own[real]
            nodes.append(tri)
            row.append(own)
            kind.append(np.full(len(tri), k, dtype=np.int8))
        if nodes:
            found = _Faces(
                np.concatenate(nodes), np.concatenate(kind), np.concatenate(row)
            )
            order = boxes(element_centres(self.d3.nodes, found.nodes))
            found = _Faces(found.nodes[order], found.kind[order], found.row[order])
        else:
            none = np.zeros(0, dtype=np.int64)
            found = _Faces(none.reshape(0, 3), none.astype(np.int8), none)
        self._known = (count, found)
        return found

    def half_thickness(self, state: int, faces: _Faces) -> FloatArray:
        half = np.zeros(len(faces.row))
        if not self.use_thickness or "shell" not in self.kinds:
            return half
        here = faces.kind == self.kinds.index("shell")
        rows, back = np.unique(faces.row[here], return_inverse=True)
        part = self.d3._connectivity["shell"][1][rows]
        at = self.d3._layout.elements["shell"].thickness
        t = np.full(len(rows), np.nan)
        if at is not None:
            t = self.d3._element_data("shell", state, rows, (at,))[:, 0]
        if self._given is not None:
            given = self._given[part]
            t = np.where(np.isfinite(given), given, t)
        unknown = ~(t > 0)
        if unknown.any():
            ids = self.d3._numbering["part"][np.unique(part[unknown]) - 1]
            self.without.update(ids.tolist())
            t = np.where(unknown, 0.0, t)
        half[here] = 0.5 * t[back.reshape(-1)]
        return half

    def element(self, faces: _Faces, k: int) -> tuple[str, int, int]:
        """(type, element ID, part ID) of a triangle."""
        name = self.kinds[int(faces.kind[k])]
        row = int(faces.row[k])
        part = self.d3._connectivity[name][1][row]
        return (
            name,
            int(self.d3._numbering[name][row]),
            int(self.d3._numbering["part"][part - 1]),
        )


@dataclass(frozen=True)
class PartGap:
    """Closest distance of two groups of parts at the output times of a
    d3plot, in model units."""

    name_a: str
    name_b: str
    parts_a: tuple[int, ...]
    parts_b: tuple[int, ...]
    time: FloatArray
    gap: FloatArray
    """Between the surfaces, 0 where they touch; NaN when one side has failed
    completely."""
    touching: BoolArray
    element_a: tuple[int, ...]
    """ID of the nearest element at each time; 0 where the gap is NaN."""
    element_b: tuple[int, ...]
    part_a: tuple[int, ...]
    """Part of that element."""
    part_b: tuple[int, ...]
    kind_a: tuple[str, ...]
    """``"shell"``, ``"solid"``, ``"tshell"`` or ``"beam"``."""
    kind_b: tuple[str, ...]
    point_a: FloatArray
    """Where on these elements, (states, 3); on the middle surface of
    shells."""
    point_b: FloatArray
    part_names: Mapping[int, str]
    """Part ID -> title, of both sides."""
    notes: tuple[str, ...] = ()

    @property
    def initial(self) -> float:
        """Gap at the first of the times."""
        return float(self.gap[0])

    @property
    def minimum(self) -> tuple[float, float]:
        """(smallest gap, its time)."""
        k = self._closest
        return float(self.gap[k]), float(self.time[k])

    @property
    def _closest(self) -> int:
        return int(np.nanargmin(self.gap))

    @property
    def first_contact(self) -> float | None:
        """First output time at which they touch; None if they never do."""
        k = np.flatnonzero(self.touching)
        return float(self.time[k[0]]) if len(k) else None

    def time_below(self, limit: float) -> float | None:
        """First time at which the gap is ``limit``, between two output times
        on a straight line; None if it stays above."""
        below = np.flatnonzero(self.gap <= limit)
        if not len(below):
            return None
        k = int(below[0])
        if k == 0 or not np.isfinite(self.gap[k - 1]):
            return float(self.time[k])
        a, b = self.gap[k - 1], self.gap[k]
        share = (a - limit) / (a - b)
        return float(self.time[k - 1] + share * (self.time[k] - self.time[k - 1]))

    def _part(self, pid: int) -> str:
        return f"part {pid} {self.part_names.get(pid, '')}".rstrip()

    def _sequence(self, most: int = 6) -> str:
        """Which part of the other side is the nearest from when on."""
        found: list[str] = []
        last = 0
        for pid, time in zip(self.part_b, self.time.tolist(), strict=True):
            if pid != last and pid:
                name = f"{pid} {self.part_names.get(pid, '')}".rstrip()
                found.append(f"{name} from {time:.4g}")
                last = pid
        more = len(found) - most
        return ", ".join(found[:most]) + (f" ... {more} more" if more > 0 else "")

    def summary(self) -> str:
        k = self._closest
        value, time = self.minimum
        first = self.first_contact
        x = ", ".join(f"{v:.5g}" for v in self.point_a[k])
        lines = [
            f"{self.name_a} to {self.name_b}: gap {self.initial:.4g} at the start, "
            + (
                "they touch from the start"
                if self.touching[0]
                else f"smallest {value:.4g} at {time:.4g}"
            )
        ]
        if first is not None and not self.touching[0]:
            lines.append(f"  first seen touching at {first:.4g}")
        elif first is None:
            lines.append("  they do not touch at any output time")
        lines.append(
            f"  nearest then: {self.kind_a[k]} {self.element_a[k]} "
            f"({self._part(self.part_a[k])}) and {self.kind_b[k]} {self.element_b[k]} "
            f"({self._part(self.part_b[k])}), at ({x})"
        )
        if len(self.parts_b) > 1:
            lines.append(f"  nearest part over time: {self._sequence()}")
        if len(self.time) > 1:
            step = float(np.median(np.diff(self.time)))
            lines.append(
                f"  {len(self.time)} output times, one every {step:.3g}: what happens "
                "between them is not seen"
            )
        lines += [f"  Note: {n}" for n in self.notes]
        return "\n".join(lines)

    def table(self, rows: int = 12) -> str:
        """Markdown table of some output times, with that of the smallest gap
        and the first contact."""
        k = np.unique(np.linspace(0, len(self.time) - 1, rows).astype(int))
        k = np.union1d(k, [self._closest, *np.flatnonzero(self.touching)[:1]])
        lines = [
            f"| Time | Gap | Closing | {self.name_a} | {self.name_b} |",
            "| --- | --- | --- | --- | --- |",
        ]
        for i in k.astype(int).tolist():
            if not np.isfinite(self.gap[i]):
                lines.append(f"| {self.time[i]:.4g} | - | - | - | - |")
                continue
            shown = "touch" if self.touching[i] else f"{self.gap[i]:.4g}"
            closing = self.initial - self.gap[i]
            closing = 0.0 if abs(closing) < 1e-6 * max(self.initial, 1e-30) else closing
            lines.append(
                f"| {self.time[i]:.4g} | {shown} | {closing:.4g} "
                f"| {self.kind_a[i]} {self.element_a[i]} (part {self.part_a[i]}) "
                f"| {self.kind_b[i]} {self.element_b[i]} (part {self.part_b[i]}) |"
            )
        return "\n".join(lines)

    def to_csv(self, path: str | Path) -> Path:
        """One row per output time."""
        target = Path(path)
        with target.open("w", newline="", encoding="utf-8") as file:
            w = csv.writer(file)
            w.writerow(
                [
                    *("time", "gap", "touching", "element_a", "part_a"),
                    *("element_b", "part_b", "x_a", "y_a", "z_a", "x_b", "y_b", "z_b"),
                ]
            )
            for i, t in enumerate(self.time.tolist()):
                points = [*self.point_a[i], *self.point_b[i]]
                w.writerow(
                    [
                        f"{t:.9g}",
                        f"{self.gap[i]:.9g}",
                        int(self.touching[i]),
                        self.element_a[i],
                        self.part_a[i],
                        self.element_b[i],
                        self.part_b[i],
                        *(f"{v:.9g}" for v in points),
                    ]
                )
        return target


def _names(d3: D3plot, ids: list[int], most: int = 3) -> str:
    names = [d3.part_names.get(p, "") or f"part {p}" for p in ids[:most]]
    return ", ".join(names) + (" ..." if len(ids) > most else "")


def _listed(d3: D3plot, ids: list[int], most: int = 6) -> str:
    shown = [f"{p} {d3.part_names.get(p, '')}".strip() for p in ids[:most]]
    more = len(ids) - most
    return ", ".join(shown) + (f" and {more} more" if more > 0 else "")


def _joined(d3: D3plot, a: list[int], b: list[int]) -> list[int]:
    """Parts of ``b`` that have nodes of ``a``."""
    mine = np.zeros(d3.n_nodes, dtype=bool)
    mine[d3.part_nodes(a)] = True
    group = d3._part_mask(b)
    found: set[int] = set()
    for nodes, part in d3._connectivity.values():
        if len(part):
            hit = mine[nodes].any(axis=1) & group[part]
            found.update(np.unique(part[hit]).tolist())
    ids = d3._numbering["part"]
    return sorted(int(ids[i - 1]) for i in found)


def part_gap(
    run: D3plot | str | Path,
    a: Parts,
    b: Parts = None,
    *,
    thickness: bool | Mapping[int, float] = True,
    touch: float | None = None,
    states: States = None,
) -> PartGap:
    """Closest distance between two groups of parts over time.

    Parameters
    ----------
    run:
        An open d3plot, its path, or the run folder.
    a, b:
        Part IDs and title patterns. Without ``b``, all other parts, except
        those that are joined to ``a`` (common nodes) or touch it at the first
        time: which part comes near first?
    thickness:
        Take half the thickness of the shells off on both sides (default), as
        the file gives it at each time. False: between the middle surfaces. A
        dictionary of part ID and thickness: for parts whose thickness is not
        in the file (rigid ones, for example).
    touch:
        The parts touch when the gap is not larger than this, in model units.
        Default: a tenth of the two half thicknesses; for solids, which have
        none, when they meet.
    states:
        Output states to read; default all.

    Notes
    -----
    Deleted elements are left out, so the gap can grow when parts tear.
    Beams count as lines without thickness. Rigid walls are not in the file.
    """
    d3 = as_d3plot(run)
    wanted = d3._state_list(states)
    if not wanted:
        raise ValueError("Give at least one state.")
    if touch is not None and not touch >= 0:
        raise ValueError("touch must be 0 or more.")
    if a is None:
        raise ValueError("Give the parts of the first side.")
    ids_a = d3.select_parts(a)
    notes: list[str] = []
    everything = b is None
    if b is None:
        ids_b = [p for p in d3.parts if p not in set(ids_a)]
    else:
        ids_b = d3.select_parts(b)
        both = sorted(set(ids_a) & set(ids_b))
        if both:
            raise ValueError(f"On both sides: part {_listed(d3, both)}.")
    joined = _joined(d3, ids_a, ids_b)
    if joined and not everything:
        raise ValueError(
            f"Part {_listed(d3, joined)} has common nodes with the other side, so "
            "there is no gap. Leave it out."
        )
    ids_b = [p for p in ids_b if p not in set(joined)]
    side_a = _Surface(d3, ids_a, thickness)
    if not side_a.kinds:
        raise ValueError(f"No elements in part {_listed(d3, ids_a)}.")
    near: list[int] = []
    while True:
        side_b = _Surface(d3, ids_b, thickness)
        if not side_b.kinds:
            raise ValueError(
                "No other part is free of the first side at the first time."
                if everything
                else f"No elements in part {_listed(d3, ids_b)}."
            )
        first = _measure(d3, side_a, side_b, wanted[0], None, touch)
        if not everything or first is None or not first.touching:
            break
        near.append(first.b[2])
        ids_b = [p for p in ids_b if p != first.b[2]]
    if joined or near:
        out = sorted({*joined, *near})
        notes.append(
            f"Left out, because they are joined to {_names(d3, ids_a)} or touch it at "
            f"the first time: {_listed(d3, out)}."
        )
    found = [first]
    for state in wanted[1:]:
        last = found[-1]
        start = None if last is None else last.rows
        found.append(_measure(d3, side_a, side_b, state, start, touch))
    if all(m is None for m in found):
        raise ValueError("One side has failed completely at all these times.")
    without = sorted(side_a.without | side_b.without)
    if without:
        notes.append(
            f"No shell thickness in the file for part {_listed(d3, without)}: its "
            "middle surface is used, so the true gap is smaller by half its "
            "thickness. Give it with thickness={part: value}."
        )
    nothing = ("", 0, 0)
    ea = [nothing if m is None else m.a for m in found]
    eb = [nothing if m is None else m.b for m in found]
    hole = np.full(3, np.nan)
    return PartGap(
        _names(d3, ids_a),
        "all other parts" if everything else _names(d3, ids_b),
        tuple(ids_a),
        tuple(ids_b),
        d3.time[wanted],
        np.array([math.nan if m is None else m.gap for m in found]),
        np.array([m is not None and m.touching for m in found]),
        tuple(e[1] for e in ea),
        tuple(e[1] for e in eb),
        tuple(e[2] for e in ea),
        tuple(e[2] for e in eb),
        tuple(e[0] for e in ea),
        tuple(e[0] for e in eb),
        np.stack([hole if m is None else m.point_a for m in found]),
        np.stack([hole if m is None else m.point_b for m in found]),
        {p: d3.part_names.get(p, "") for p in (*ids_a, *ids_b)},
        tuple(notes),
    )


@dataclass(frozen=True)
class _Measured:
    gap: float
    touching: bool
    a: tuple[str, int, int]
    b: tuple[str, int, int]
    point_a: FloatArray
    point_b: FloatArray
    rows: tuple[int, int]


def _measure(
    d3: D3plot,
    a: _Surface,
    b: _Surface,
    state: int,
    start: tuple[int, int] | None,
    touch: float | None,
) -> _Measured | None:
    """The closest pair in one state; None if one side is gone."""
    fa, fb = a.faces(state), b.faces(state)
    if not len(fa.nodes) or not len(fb.nodes):
        return None
    x = np.zeros((d3.n_nodes, 3))
    for side in (a, b):
        x[side.nodes] = d3._nodal_values("coordinates", state, side.nodes)
    ha, hb = a.half_thickness(state, fa), b.half_thickness(state, fb)
    pair = closest_pair(x[fa.nodes], x[fb.nodes], ha, hb, start)
    limit = _TOUCH * float(ha[pair.a] + hb[pair.b]) if touch is None else touch
    return _Measured(
        max(pair.gap, 0.0),
        pair.gap <= limit,
        a.element(fa, pair.a),
        b.element(fb, pair.b),
        pair.point_a,
        pair.point_b,
        (pair.a, pair.b),
    )
