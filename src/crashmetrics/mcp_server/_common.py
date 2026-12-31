"""Shared by the tools: a signal, tables and the note about units."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from crashmetrics._runs import unit_warning

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class _Signal:
    name: str
    time: FloatArray
    """s"""
    values: FloatArray
    unit: str
    note: str = ""
    cfc: float | None = None
    """Filter class it was saved with (tests only)."""


def _table(head: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines)


def _unit_note(end_time: float, unit_system: str) -> str:
    """The unit system used, or a warning when the end time does not fit it."""
    warning = unit_warning(end_time, unit_system)
    return f"CHECK THE UNITS: {warning}" if warning else f"Unit system: {unit_system}."
