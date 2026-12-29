"""What the sections of the report write: findings, events, main results."""

from __future__ import annotations

import math
from collections.abc import Sequence
from contextvars import ContextVar
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

from crashmetrics.report.charts import (
    Cell,
    esc,
)

FloatArray = NDArray[np.float64]


# --- What the sections add to the page -------------------------------------------


@dataclass(frozen=True)
class Finding:
    """One line of what the report found."""

    status: str
    """``FAIL``, ``WARN`` or ``INFO``."""
    text: str
    section: str
    """Key of the section that shows it."""


@dataclass(frozen=True)
class Event:
    """Something that happened at a time of the crash."""

    time: float
    """ms."""
    text: str
    section: str


@dataclass(frozen=True)
class KeyValue:
    """A main result of the run, and of the baseline."""

    key: str
    label: str
    value: float
    unit: str = ""
    digits: int = 3
    """Significant digits to show; 0: a whole number."""
    baseline: float = math.nan


@dataclass
class Page:
    """Collects what the sections write."""

    end: float
    findings: list[Finding] = field(default_factory=list)
    events: list[Event] = field(default_factory=list)
    values: list[KeyValue] = field(default_factory=list)
    sections: list[tuple[str, str, str]] = field(default_factory=list)
    """Key, title, HTML."""

    def find(self, kind: str, text: str, section: str) -> None:
        self.findings.append(Finding(kind, text, section))

    def event(self, time: float, text: str, section: str) -> None:
        if math.isfinite(time):
            self.events.append(Event(time, text, section))

    def value(
        self,
        key: str,
        label: str,
        value: float | None,
        unit: str = "",
        baseline: float | None = None,
        digits: int = 3,
    ) -> None:
        if value is None or not math.isfinite(value):
            return
        base = math.nan if baseline is None else float(baseline)
        self.values.append(KeyValue(key, label, float(value), unit, digits, base))

    def section(self, key: str, title: str, *html: str) -> None:
        self.sections.append((key, title, "".join(html)))


def lead(text: str) -> str:
    return f'<p class="lead">{esc(text)}</p>'


def part_cell(name: str, part_id: int) -> Cell:
    title = name or "Part"
    return Cell(f"{esc(title)} <small>{part_id}</small>")


_DECIMALS: ContextVar[int] = ContextVar("decimals of times", default=1)


def time_decimals(end: float) -> int:
    """Decimals for times of a run: 0.1 ms for a crash of 100 ms, more for
    shorter runs."""
    decimals = max(1, 2 - math.floor(math.log10(end))) if end > 0 else 1
    _DECIMALS.set(decimals)
    return decimals


def ms(value: float) -> str:
    """A time to read, in ms."""
    return "–" if not math.isfinite(value) else f"{value:.{_DECIMALS.get()}f}"


def plural(n: int, one: str, many: str = "") -> str:
    return f"{n:,} {one if n == 1 else many or one + 's'}".replace(",", "\u202f")


def names_text(names: Sequence[str]) -> str:
    """``a``, ``a and b``, ``a, b and c``."""
    items = list(names)
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} and {items[-1]}"


def two_runs(run: str, base: str) -> str:
    return (
        f'<p class="keys"><span class="key"><i class="k c1"></i>{esc(run)}</span>'
        f'<span class="key"><i class="k base"></i>{esc(base)}</span></p>'
    )
