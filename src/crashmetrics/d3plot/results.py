"""Results of `D3plot`: parts, elements, peaks, failed elements, checks."""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from crashmetrics.d3plot._layout import KINDS
from crashmetrics.loadpath import _num

__all__ = [
    "D3Check",
    "D3Elements",
    "D3Part",
    "ElementPeaks",
    "FailedElements",
    "PartFailure",
    "PartPeak",
]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def label(quantity: str) -> str:
    """``"plastic_strain"`` -> ``"Plastic strain"``, for tables."""
    return quantity.replace("_", " ").capitalize()


@dataclass(frozen=True)
class D3Part:
    """One part of the model."""

    part_id: int
    name: str
    index: int
    """The solver's internal part number: 1, 2 ... in file order."""
    elements: dict[str, int]
    """Element type -> number of elements (types the part has)."""

    @property
    def count(self) -> int:
        """Number of elements."""
        return sum(self.elements.values())

    @property
    def label(self) -> str:
        return f"{self.name} ({self.part_id})" if self.name else f"part {self.part_id}"


@dataclass(frozen=True)
class D3Elements:
    """Elements of one type."""

    kind: str
    """``"solid"``, ``"tshell"``, ``"beam"`` or ``"shell"``."""
    ids: IntArray
    """Element IDs, shape (n,)."""
    part_ids: IntArray
    """Part ID of each element."""
    nodes: IntArray
    """Nodes of each element as rows of `D3plot.nodes` (not node IDs), shape
    (n, 8) for solids and thick shells, (n, 4) for shells, (n, 2) for beams.
    Triangles repeat their last node."""

    def __len__(self) -> int:
        return len(self.ids)


@dataclass(frozen=True)
class PartPeak:
    """The element with the highest value in one part."""

    part_id: int
    name: str
    kind: str
    element_id: int
    value: float
    time: float
    """Output time of the highest value."""
    elements: int
    """Elements of the part that were looked at."""


@dataclass(frozen=True)
class ElementPeaks:
    """Highest value of every element over the output states."""

    quantity: str
    codes: NDArray[np.int8]
    """Element type of each row, as an index into `KINDS`."""
    element_ids: IntArray
    part_ids: IntArray
    value: FloatArray
    """Highest value; NaN for elements without one."""
    time: FloatArray
    """Output time of the highest value."""
    state: IntArray
    names: dict[int, str] = field(default_factory=dict)
    """Part ID -> title."""

    def __len__(self) -> int:
        return len(self.element_ids)

    def kind(self, row: int) -> str:
        """Element type of a row."""
        return KINDS[int(self.codes[row])]

    def order(self) -> IntArray:
        """Rows from the highest value down (rows without a value left out)."""
        rows = np.flatnonzero(np.isfinite(self.value))
        return cast(IntArray, rows[np.argsort(-self.value[rows], kind="stable")])

    def by_part(self) -> list[PartPeak]:
        """The worst element of every part, highest value first."""
        rows = self.order()
        parts, first, count = np.unique(
            self.part_ids[rows], return_index=True, return_counts=True
        )
        out = []
        for i in np.argsort(first):
            row = int(rows[first[i]])
            pid = int(parts[i])
            out.append(
                PartPeak(
                    pid,
                    self.names.get(pid, ""),
                    self.kind(row),
                    int(self.element_ids[row]),
                    float(self.value[row]),
                    float(self.time[row]),
                    int(count[i]),
                )
            )
        return out

    def top(self, count: int = 10) -> list[PartPeak]:
        """The ``count`` highest elements (often neighbours: see
        `hot_spots` for one entry per place)."""
        pids, number = np.unique(self.part_ids, return_counts=True)
        sizes = dict(zip(pids.tolist(), number.tolist(), strict=True))
        out = []
        for i in self.order()[:count]:
            row = int(i)
            pid = int(self.part_ids[row])
            out.append(
                PartPeak(
                    pid,
                    self.names.get(pid, ""),
                    self.kind(row),
                    int(self.element_ids[row]),
                    float(self.value[row]),
                    float(self.time[row]),
                    int(sizes[pid]),
                )
            )
        return out

    def table(self, top: int | None = 10) -> str:
        """Markdown table of the worst element per part."""
        lines = [
            f"| Part | {label(self.quantity)} | Element | Time |",
            "| --- | --- | --- | --- |",
        ]
        rows = self.by_part()
        for r in rows[:top] if top else rows:
            name = r.name or "part"
            lines.append(
                f"| {name} ({r.part_id}) | {_num(r.value)} | {r.kind} "
                f"{r.element_id} | {r.time:.4g} |"
            )
        return "\n".join(lines)

    def to_csv(self, path: str | Path) -> Path:
        """One row per element: type, IDs, highest value, time."""
        p = Path(path)
        with p.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["kind", "element_id", "part_id", self.quantity, "time"])
            for i in range(len(self)):
                if math.isfinite(self.value[i]):
                    writer.writerow(
                        [
                            self.kind(i),
                            int(self.element_ids[i]),
                            int(self.part_ids[i]),
                            f"{self.value[i]:.7g}",
                            f"{self.time[i]:.7g}",
                        ]
                    )
        return p


@dataclass(frozen=True)
class PartFailure:
    """Failed elements of one part."""

    part_id: int
    name: str
    failed: int
    elements: int
    """Elements of the part."""
    first: float
    """Output time at which the first ones are gone."""
    last: float

    @property
    def share(self) -> float:
        """% of the part's elements."""
        return 100.0 * self.failed / self.elements if self.elements else 0.0


@dataclass(frozen=True)
class FailedElements:
    """Elements deleted by the end of the run.

    The files only show an element's state at the output times: it failed
    after ``time_before`` and at or before ``time``.
    """

    codes: NDArray[np.int8]
    """Element type of each row, as an index into `KINDS`."""
    element_ids: IntArray
    part_ids: IntArray
    time: FloatArray
    """First output time without the element."""
    time_before: FloatArray
    """Last output time with it (NaN if it was gone from the start)."""
    part_elements: dict[int, int] = field(default_factory=dict)
    """Part ID -> number of elements, for every part looked at."""
    names: dict[int, str] = field(default_factory=dict)

    def __len__(self) -> int:
        return len(self.element_ids)

    def kind(self, row: int) -> str:
        """Element type of a row."""
        return KINDS[int(self.codes[row])]

    def by_part(self) -> list[PartFailure]:
        """Failed elements per part, most first."""
        out = []
        for pid in np.unique(self.part_ids):
            here = self.part_ids == pid
            out.append(
                PartFailure(
                    int(pid),
                    self.names.get(int(pid), ""),
                    int(here.sum()),
                    self.part_elements.get(int(pid), 0),
                    float(self.time[here].min()),
                    float(self.time[here].max()),
                )
            )
        return sorted(out, key=lambda r: (-r.failed, r.part_id))

    def count_at(self, times: ArrayLike) -> IntArray:
        """Number of failed elements at each time."""
        t = np.sort(self.time)
        return np.searchsorted(t, np.asarray(times, dtype=float), side="right").astype(
            np.int64
        )

    def table(self) -> str:
        """Markdown table per part."""
        lines = [
            "| Part | Failed | Of | Share | First at | Last at |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        for r in self.by_part():
            lines.append(
                f"| {r.name or 'part'} ({r.part_id}) | {r.failed} | {r.elements} | "
                f"{r.share:.1f} % | {r.first:.4g} | {r.last:.4g} |"
            )
        if len(self) == 0:
            lines.append("| (none) | 0 | | | | |")
        return "\n".join(lines)

    def to_csv(self, path: str | Path) -> Path:
        """One row per failed element."""
        p = Path(path)
        with p.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["kind", "element_id", "part_id", "time_before", "time"])
            for i in range(len(self)):
                before = self.time_before[i]
                writer.writerow(
                    [
                        self.kind(i),
                        int(self.element_ids[i]),
                        int(self.part_ids[i]),
                        f"{before:.7g}" if math.isfinite(before) else "",
                        f"{self.time[i]:.7g}",
                    ]
                )
        return p


@dataclass(frozen=True)
class D3Check:
    """One check of `D3plot.verify`."""

    name: str
    passed: bool
    detail: str
