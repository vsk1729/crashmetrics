"""Charts and tables of the report as HTML text.

A chart is drawn here, not in the browser: it also shows in a mail program
that blocks scripts, and on paper. The curve is a stretched SVG; its axis texts
are HTML, so they keep their size on every screen. The script of the page only
adds the time cursor and the values under the pointer.
"""

from __future__ import annotations

import base64
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from html import escape

import numpy as np
from numpy.typing import NDArray

from crashmetrics.loadpath import _num

FloatArray = NDArray[np.float64]

WIDTH, HEIGHT = 20_000, 10_000
"""Size of a plot in its own units: finer than any screen."""
_POINTS = 700
_STATUS = {
    "PASS": ("pass", "✓", "Pass"),
    "FAIL": ("fail", "✕", "Fail"),
    "WARN": ("warn", "!", "Warning"),
    "INFO": ("info", "i", "Info"),
    "SKIP": ("skip", "–", "Skipped"),
}


def esc(text: object) -> str:
    """Text for HTML. Every title that comes from a file goes through here."""
    return escape(str(text), quote=True)


def num(value: float, sig: int = 3) -> str:
    """A number to read: ``sig`` significant digits, or a whole number for
    ``sig`` 0; a dash if there is none."""
    if not math.isfinite(value):
        return "–"
    return f"{value:.0f}" if sig == 0 else _num(float(value), sig)


def with_unit(value: float, unit: str, sig: int = 3) -> str:
    text = num(value, sig)
    return text if text == "–" or not unit else f"{text}&nbsp;{esc(unit)}"


def status(kind: str) -> str:
    """Pass, fail or warning: a sign, a word and a colour."""
    css, sign, word = _STATUS[kind]
    return f'<span class="st {css}"><i aria-hidden="true">{sign}</i>{word}</span>'


# --- Curves over time ----------------------------------------------------------


@dataclass(frozen=True)
class Line:
    """One curve."""

    name: str
    time: FloatArray
    """ms."""
    value: FloatArray
    colour: str = "c1"
    """``c1`` to ``c8``, ``ink`` or ``base`` (the baseline run)."""
    step: bool = False
    """The value stays until the next point (a count)."""


@dataclass(frozen=True)
class Track:
    """A curve over something else than time, a force over the crush: it knows
    the time of its points, so that the clock of the page moves along it."""

    name: str
    time: FloatArray
    """ms."""
    across: FloatArray
    value: FloatArray
    colour: str = "c1"


@dataclass(frozen=True)
class Limit:
    """A dashed line across the plot."""

    value: float
    name: str


@dataclass(frozen=True)
class Mark:
    """A point of a curve with its value beside it."""

    time: float
    value: float
    text: str
    colour: str = "c1"


def nice_ticks(low: float, high: float, count: int = 5) -> list[float]:
    """Round numbers from ``low`` to ``high``."""
    span = high - low
    if not (math.isfinite(span) and span > 0):
        return [low]
    raw = span / max(count, 1)
    power = 10.0 ** math.floor(math.log10(raw))
    step = next(m * power for m in (1.0, 2.0, 2.5, 5.0, 10.0) if m * power >= raw)
    first = math.ceil(low / step - 1e-9)
    last = math.floor(high / step + 1e-9)
    return [round(i * step, 12) + 0.0 for i in range(first, last + 1)]


def _thin(t: FloatArray, y: FloatArray) -> tuple[FloatArray, FloatArray]:
    """At most about 700 points; the highest and lowest of every piece stay."""
    n = len(t)
    if n <= _POINTS:
        return t, y
    edges = np.linspace(0, n, _POINTS // 2 + 1).astype(int)
    keep = [0, n - 1]
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        piece = y[a:b]
        if np.isfinite(piece).any():
            keep += [a + int(np.nanargmin(piece)), a + int(np.nanargmax(piece))]
    at = np.unique(keep)
    return t[at], y[at]


def _path(line: Line, end: float, low: float, high: float) -> str:
    """The curve in plot units, relative steps after each start."""
    t = np.asarray(line.time, dtype=float)
    y = np.asarray(line.value, dtype=float)
    if line.step and len(t) > 1:
        change = np.flatnonzero(np.diff(y) != 0) + 1
        keep = np.unique(np.concatenate([[0], change, [len(t) - 1]]))
        t, y = t[keep], y[keep]
    else:
        t, y = _thin(t, y)
    known = np.isfinite(t) & np.isfinite(y)
    px = np.round(np.where(known, t, 0.0) / end * WIDTH).astype(np.int64)
    share = (high - np.where(known, y, low)) / (high - low)
    py = np.round(np.clip(share, -0.5, 1.5) * HEIGHT).astype(np.int64)
    out = []
    before: tuple[int, int] | None = None
    points = zip(px.tolist(), py.tolist(), known.tolist(), strict=True)
    for x, v, ok in points:
        if not ok:
            before = None
        elif before is None:
            out.append(f"M{x} {v}l")
            before = (x, v)
        elif (x, v) != before:
            out.append(f"{x - before[0]} {v - before[1]} ")
            before = (x, v)
    return "".join(out).replace(" M", "M").strip()


def _y_range(
    lines: Sequence[Line], limits: Sequence[Limit], zero: bool
) -> tuple[float, float]:
    known = [v[np.isfinite(v)] for v in (np.asarray(x.value, float) for x in lines)]
    values = np.concatenate([*known, np.array([m.value for m in limits], dtype=float)])
    if not len(values):
        return 0.0, 1.0
    low, high = float(values.min()), float(values.max())
    if zero:
        low, high = min(low, 0.0), max(high, 0.0)
    if high - low <= 1e-12 * max(abs(high), abs(low), 1e-300):
        room = 0.1 * abs(high) or 1.0
        low, high = (low if zero and low == 0 else low - room), high + room
    room = 0.06 * (high - low)
    return (low if zero and low == 0 else low - room), high + room


def _decimals(span: float) -> int:
    """Decimals for values of a curve: about a thousandth of the range."""
    if not span > 0:
        return 0
    return int(np.clip(2 - math.floor(math.log10(span)), 0, 6))


def _level(value: float, low: float, high: float) -> float:
    """Height of a value in the plot, in % from the bottom."""
    return 100.0 * (value - low) / (high - low)


def _ground(low: float, high: float, ticks: Sequence[float]) -> list[str]:
    """The grid lines and the zero line."""

    def y(value: float) -> str:
        return f"{HEIGHT * (1 - _level(value, low, high) / 100):.0f}"

    grid = "".join(f"M0 {y(v)}h{WIDTH}" for v in ticks if v != 0)
    out = [f'<path class="grid" d="{grid}"/>'] if grid else []
    if low <= 0 <= high:
        out.append(f'<path class="zero" d="M0 {y(0.0)}h{WIDTH}"/>')
    return out


def _levels(low: float, high: float, ticks: Sequence[float]) -> list[str]:
    """The numbers of the grid lines."""
    digits = 0 if len(ticks) < 2 else max(0, _decimals(ticks[1] - ticks[0]) - 2)
    for v in ticks:
        while abs(round(v, digits) - v) > 1e-9 * max(abs(v), 1.0) and digits < 6:
            digits += 1
    return [
        f'<span class="y" style="bottom:{_level(v, low, high):.2f}%">'
        f"{v:,.{digits}f}</span>".replace(",", "&#8239;")
        for v in ticks
    ]


def _dot(a: float, b: float, value: float, text: str, colour: str) -> str:
    """A point at ``a`` and ``b`` % of the plot with its text: above it, or
    beside a negative one, where the axis is close."""
    side = "right" if a > 60 else "left"
    place = f"{side}:{100 - a if side == 'right' else a:.2f}%"
    return (
        f'<i class="dot {colour}" style="left:{a:.2f}%;bottom:{b:.2f}%"></i>'
        f'<span class="mark {"low" if value < 0 else "high"}" '
        f'style="{place};bottom:{b:.2f}%">{esc(text)}</span>'
    )


def _caption(
    title: str, unit: str, lines: Sequence[Line | Track], keys: bool = True
) -> str:
    key = ""
    if len(lines) > 1 and keys:
        key = "".join(
            f'<span class="key"><i class="k {x.colour}"></i>{esc(x.name)}</span>'
            for x in lines
        )
        key = f'<span class="keys">{key}</span>'
    return (
        f"<figcaption><b>{esc(title)}</b> "
        f'<span class="unit">{esc(unit)}</span>{key}</figcaption>'
    )


def time_chart(
    title: str,
    unit: str,
    lines: Sequence[Line],
    end: float,
    *,
    limits: Sequence[Limit] = (),
    marks: Sequence[Mark] = (),
    window: tuple[float, float, str] | None = None,
    zero: bool = True,
    size: str = "",
    y_range: tuple[float, float] | None = None,
    keys: bool = True,
) -> str:
    """Curves over time, 0 to ``end`` ms.

    ``limits``: dashed lines. ``marks``: points with a text. ``window``: a
    shaded time span with its name. ``size``: ``""``, ``"tall"`` or
    ``"small"``. ``keys`` False: a group of charts has one key above it.
    Charts of one page share the time axis, so that one cursor serves them all.
    """
    low, high = y_range or _y_range(lines, limits, zero)
    ticks = nice_ticks(low, high, 3 if size == "small" else 5)

    def up(value: float) -> float:
        return _level(value, low, high)

    def along(t: float) -> float:
        return 100.0 * min(max(t / end, 0.0), 1.0)

    svg = _ground(low, high, ticks)
    for limit in limits:
        if low <= limit.value <= high:
            y = HEIGHT * (1 - up(limit.value) / 100)
            svg.append(f'<path class="limit" d="M0 {y:.0f}h{WIDTH}"/>')
    # The baseline lies behind the run.
    order = sorted(lines, key=lambda x: x.colour != "base")
    for line in order:
        kind = " step" if line.step else ""
        svg.append(
            f'<path class="line {line.colour}{kind}" data-name="{esc(line.name)}" '
            f'd="{_path(line, end, low, high)}"/>'
        )
    texts = []
    if window is not None:
        a, b = along(window[0]), along(window[1])
        side = "right" if a > 62 else "left"
        texts.append(
            f'<span class="window" style="left:{a:.2f}%;width:{b - a:.2f}%"></span>'
            f'<span class="wname {side}" style="{side}:'
            f'{100 - a if side == "right" else b:.2f}%">{esc(window[2])}</span>'
        )
    texts += _levels(low, high, ticks)
    times = nice_ticks(0.0, end, 3 if size == "small" else 6)
    for t in times:
        last = " ms" if t == times[-1] else ""
        texts.append(f'<span class="x" style="left:{along(t):.2f}%">{t:g}{last}</span>')
    # Names of limits that would lie on each other become one.
    named: list[tuple[float, str]] = []
    for limit in sorted(limits, key=lambda x: x.value):
        if low <= limit.value <= high:
            at = up(limit.value)
            if named and at - named[-1][0] < (14 if size == "small" else 7):
                named[-1] = (at, f"{named[-1][1]} and {limit.name}")
            else:
                named.append((at, limit.name))
    # A lower limit has its name below the line: the curve is above it.
    texts += [
        f'<span class="lname under" style="top:{100 - at:.2f}%">{esc(name)}</span>'
        if at < 50
        else f'<span class="lname" style="bottom:{at:.2f}%">{esc(name)}</span>'
        for at, name in named
    ]
    texts += [
        _dot(along(m.time), up(m.value), m.value, m.text, m.colour)
        for m in marks
        if math.isfinite(m.time) and math.isfinite(m.value)
    ]
    label = f"{title}, {unit}, over 0 to {end:g} ms. " + " ".join(
        _in_words(line) for line in lines
    )
    return (
        f'<figure class="chart {size}">{_caption(title, unit, lines, keys)}'
        f'<div class="plot" tabindex="0" role="img" aria-label="{esc(label)}" '
        f'data-low="{low:.8g}" data-high="{high:.8g}" data-unit="{esc(unit)}" '
        f'data-digits="{_decimals(high - low)}" data-title="{esc(title)}">'
        f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" preserveAspectRatio="none" '
        f'aria-hidden="true">{"".join(svg)}</svg>{"".join(texts)}'
        '<i class="cursor"></i></div></figure>'
    )


def track_chart(
    title: str,
    unit: str,
    across: str,
    across_unit: str,
    tracks: Sequence[Track],
    end: float,
) -> str:
    """Curves over something else than time, for example the wall force over
    the crush. The highest absolute value of the first curve is marked."""
    drawn = []
    for track in tracks:
        t, y = _thin(np.asarray(track.time, float), np.asarray(track.value, float))
        x = np.interp(t, np.asarray(track.time, float), np.asarray(track.across, float))
        known = np.isfinite(t) & np.isfinite(x) & np.isfinite(y)
        drawn.append((t[known], x[known], y[known]))
    low, high = _y_range([Line("", t, y) for t, _, y in drawn], limits=(), zero=True)
    left, right = _y_range([Line("", t, x) for t, x, _ in drawn], limits=(), zero=True)
    svg = _ground(low, high, nice_ticks(low, high, 5))
    # The baseline lies behind the run.
    order = sorted(range(len(tracks)), key=lambda i: tracks[i].colour != "base")
    for i in order:
        t, x, y = drawn[i]
        px = np.round((x - left) / (right - left) * WIDTH).astype(np.int64)
        py = np.round((high - y) / (high - low) * HEIGHT).astype(np.int64)
        # The time of every point, in the units of the time axis of the others.
        pt = np.round(t / end * WIDTH).astype(np.int64)
        if len(pt) < 2:
            continue
        steps = np.column_stack([np.diff(px), np.diff(py)]).ravel().tolist()
        when = np.diff(pt, prepend=0).tolist()
        svg.append(
            f'<path class="line {tracks[i].colour}" data-name="{esc(tracks[i].name)}" '
            f'data-t="{" ".join(map(str, when))}" '
            f'd="M{px[0]} {py[0]}l{" ".join(map(str, steps))}"/>'
        )
    texts = _levels(low, high, nice_ticks(low, high, 5))
    places = nice_ticks(left, right, 6)
    for v in places:
        last = f" {across_unit}" if v == places[-1] else ""
        texts.append(
            f'<span class="x" style="left:{_level(v, left, right):.2f}%">{v:g}'
            f"{esc(last)}</span>"
        )
    label = f"{title}, {unit}, over the {across} in {across_unit}."
    if drawn and len(drawn[0][2]):
        _, x, y = drawn[0]
        k = int(np.argmax(np.abs(y)))
        text = f"{num(float(y[k]))} {unit} at {num(float(x[k]))} {across_unit}"
        texts.append(
            _dot(
                _level(float(x[k]), left, right),
                _level(float(y[k]), low, high),
                float(y[k]),
                text,
                tracks[0].colour,
            )
        )
        label += f" {tracks[0].name}: at most {text}."
    return (
        f'<figure class="chart">{_caption(title, unit, tracks)}'
        f'<div class="plot tracks" tabindex="0" role="img" '
        f'aria-label="{esc(label)}" data-low="{low:.8g}" data-high="{high:.8g}" '
        f'data-left="{left:.8g}" data-right="{right:.8g}" '
        f'data-across="{esc(across)}" data-across-unit="{esc(across_unit)}" '
        f'data-across-digits="{_decimals(right - left)}" '
        f'data-unit="{esc(unit)}" data-digits="{_decimals(high - low)}" '
        f'data-title="{esc(title)}">'
        f'<svg viewBox="0 0 {WIDTH} {HEIGHT}" preserveAspectRatio="none" '
        f'aria-hidden="true">{"".join(svg)}</svg>{"".join(texts)}</div></figure>'
    )


def _in_words(line: Line) -> str:
    """A curve for those who cannot see it."""
    y = np.asarray(line.value, dtype=float)
    if not np.isfinite(y).any():
        return f"{line.name}: no values."
    k = int(np.nanargmax(np.abs(y)))
    known = y[np.isfinite(y)]
    return (
        f"{line.name}: {num(float(known[0]))} at the start, {num(float(y[k]))} at "
        f"{num(float(line.time[k]))} ms, {num(float(known[-1]))} at the end."
    )


def values_table(lines: Sequence[Line], end: float, unit: str, steps: int = 20) -> str:
    """The curves as a table: a value every ``end / steps`` ms."""
    at = np.linspace(0.0, end, steps + 1)
    columns = []
    for line in lines:
        t = np.asarray(line.time, dtype=float)
        y = np.asarray(line.value, dtype=float)
        if line.step:
            y = y[np.clip(np.searchsorted(t, at + 1e-9, side="right") - 1, 0, None)]
        else:
            y = np.interp(at, t, y)
        # Nothing is known outside the record.
        room = 0.6 * end / steps
        columns.append(np.where((at < t[0] - room) | (at > t[-1] + room), np.nan, y))
    head = ["ms", *(f"{x.name}, {unit}" if unit else x.name for x in lines)]
    rows = [
        [num(float(t)), *(num(float(c[i])) for c in columns)] for i, t in enumerate(at)
    ]
    return details("Values as a table", table(head, rows, text=0))


# --- Tables --------------------------------------------------------------------


@dataclass(frozen=True)
class Cell:
    """A table cell that is ready-made HTML, with the value to sort by."""

    html: str
    sort: float | None = None


@dataclass(frozen=True)
class Wide:
    """The head of a wide column for bars; ``axis``: a time axis under it that
    ends at this time."""

    text: str
    axis: float | None = None

    @property
    def html(self) -> str:
        axis = ""
        if self.axis is not None:
            axis = f'<span class="axis">{strip_axis(self.axis)}</span>'
        return f'<th scope="col" class="wide">{esc(self.text)}{axis}</th>'


def table(
    head: Sequence[str | Wide],
    rows: Iterable[Sequence[object]],
    *,
    text: int = 1,
    css: str = "",
    foot: str = "",
) -> str:
    """A table: the first ``text`` columns are text, the others numbers. Cells
    are escaped, except `Cell`."""

    def cell(j: int, value: object, tag: str = "td") -> str:
        side = "" if j < text else ' class="n"'
        if isinstance(value, Cell):
            sort = ""
            if value.sort is not None:
                known = value.sort if math.isfinite(value.sort) else -1e300
                sort = f' data-v="{known:.8g}"'
            return f"<{tag}{side}{sort}>{value.html}</{tag}>"
        return f"<{tag}{side}>{esc(value)}</{tag}>"

    body = "".join(
        "<tr>"
        + "".join(
            cell(j, v, "th" if j == 0 and text else "td") for j, v in enumerate(row)
        )
        + "</tr>"
        for row in rows
    )
    body = body.replace("<th>", '<th scope="row">')
    heads = ""
    for j, h in enumerate(head):
        side = "" if j < text else ' class="n"'
        heads += (
            h.html if isinstance(h, Wide) else f'<th scope="col"{side}>{esc(h)}</th>'
        )
    note = f'<p class="hint">{foot}</p>' if foot else ""
    return (
        f'<div class="scroll"><table class="{css}"><thead><tr>{heads}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>{note}"
    )


def details(summary: str, html: str) -> str:
    return f"<details><summary>{esc(summary)}</summary>{html}</details>"


def bar(share: float, colour: str = "c1", start: float = 0.0) -> str:
    """A bar from ``start`` over ``share``, both % of the cell."""
    return (
        f'<i class="bar {colour}" style="left:{start:.2f}%;'
        f'width:{max(share, 0.0):.2f}%"></i>'
    )


def bars(value: float, top: float, sig: int = 3, baseline: float | None = None) -> Cell:
    """A value with its bar; ``baseline`` adds the bar of the other run."""
    share = 100.0 * max(value, 0.0) / top if top > 0 and math.isfinite(value) else 0.0
    html = bar(share)
    if baseline is not None:
        other = max(baseline, 0.0) if math.isfinite(baseline) else 0.0
        html += bar(100.0 * other / top if top > 0 else 0.0, "base")
    two = " two" if baseline is not None else ""
    return Cell(
        f'<span class="barcell{two}"><b>{num(value, sig)}</b>'
        f'<span class="bars">{html}</span></span>',
        value,
    )


def change_bar(change: float, top: float) -> Cell:
    """A change with a bar to the left (less) or to the right (more)."""
    share = 50.0 * min(abs(change) / top, 1.0) if top > 0 else 0.0
    start = 50.0 if change >= 0 else 50.0 - share
    text = "–" if not math.isfinite(change) else _num(change, 3, True)
    return Cell(
        f'<span class="barcell change"><b>{text}</b><span class="bars">'
        f'<i class="mid"></i>{bar(share, "c1", start)}</span></span>',
        change,
    )


def time_strip(
    end: float,
    span: tuple[float, float] | None = None,
    points: Sequence[float] = (),
    other: Sequence[float] = (),
    tip: str = "",
) -> Cell:
    """A piece of the time axis in a table row: a span, points, and the points
    of the baseline below them."""

    def at(t: float) -> float:
        return 100.0 * min(max(t / end, 0.0), 1.0)

    html = '<i class="cursor"></i>'
    if span is not None and all(math.isfinite(v) for v in span):
        html += bar(max(at(span[1]) - at(span[0]), 0.6), "c1", at(span[0]))
    html += "".join(f'<i class="pt base" style="left:{at(t):.2f}%"></i>' for t in other)
    html += "".join(f'<i class="pt c1" style="left:{at(t):.2f}%"></i>' for t in points)
    said = f' data-tip="{esc(tip)}" tabindex="0"' if tip else ""
    sort = span[0] if span is not None else min(points, default=math.inf)
    return Cell(f'<span class="strip"{said}>{html}</span>', sort)


def strip_axis(end: float) -> str:
    """The time axis for the head of a column of strips."""
    ticks = nice_ticks(0.0, end, 2)
    return "".join(
        f'<i style="left:{100 * t / end:.2f}%">{t:g}{" ms" if t == ticks[-1] else ""}'
        "</i>"
        for t in ticks
    )


# --- Pictures ------------------------------------------------------------------


def data_uri(png: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")


def swatches(names: Sequence[str], colours: Sequence[str], title: str) -> str:
    """The key of a coloured picture."""
    items = "".join(
        f'<span class="key"><i class="sw" style="background:{esc(c)}"></i>'
        f"{esc(n)}</span>"
        for n, c in zip(names, colours, strict=True)
    )
    return f'<p class="swatches"><span>{esc(title)}</span>{items}</p>'
