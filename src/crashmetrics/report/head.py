"""The head injury section and its limits."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray

from crashmetrics.bncap import FRONTAL_LIMITS, SIDE_LIMITS
from crashmetrics.homologation import R94_LIMITS, R95_LIMITS, R135_LIMITS
from crashmetrics.node_results import HeadResult
from crashmetrics.pedestrian.ais100 import HIC_LIMIT, HIC_RELAXED_LIMIT
from crashmetrics.report.charts import (
    Cell,
    Line,
    Mark,
    details,
    esc,
    num,
    status,
    table,
    time_chart,
)
from crashmetrics.report.collect import (
    RunResults,
    finite,
)
from crashmetrics.report.content import (
    Page,
    lead,
    ms,
    names_text,
)

FloatArray = NDArray[np.float64]


# --- Head injury -------------------------------------------------------------------


@dataclass(frozen=True)
class HeadLimit:
    """A limit of a rule for a head value: at most ``upper``. Some rules have a
    ``lower`` limit too: a value between the two is a warning."""

    rule: str
    quantity: str
    """``"hic15"``, ``"hic36"`` or ``"a3ms"``."""
    upper: float
    lower: float | None = None
    words: str = ""
    """The two limits in words."""
    between: str = "between the two limits of"
    """What a value between them is, before the name of the rule."""


def _ncap(rule: str, quantity: str, limits: tuple[float, float]) -> HeadLimit:
    """Higher and lower performance limit: full points up to the first, none
    from the second."""
    full, none = limits
    words = f"{full:g} (full points) to {none:g} (no points)"
    return HeadLimit(rule, quantity, none, full, words)


HEAD_LIMITS: dict[str, tuple[HeadLimit, ...]] = {
    "frontal": (
        HeadLimit("UN R94 (04 and 05 series)", "hic36", R94_LIMITS["hpc"]),
        HeadLimit("UN R94 (04 and 05 series)", "a3ms", R94_LIMITS["head_a3ms"]),
        _ncap("Bharat NCAP 2023, frontal", "hic15", FRONTAL_LIMITS["hic15"]),
        _ncap("Bharat NCAP 2023, frontal", "a3ms", FRONTAL_LIMITS["head_a3ms"]),
    ),
    "side": (
        HeadLimit("UN R95", "hic36", R95_LIMITS["hpc"]),
        _ncap("Bharat NCAP 2023, side", "hic15", SIDE_LIMITS["hic15"]),
        _ncap("Bharat NCAP 2023, side", "a3ms", SIDE_LIMITS["head_a3ms"]),
    ),
    "pole": (HeadLimit("UN R135 (01 series)", "hic36", R135_LIMITS["hic36"]),),
    "pedestrian": (
        HeadLimit(
            "AIS-100 Rev.1",
            "hic15",
            HIC_RELAXED_LIMIT,
            HIC_LIMIT,
            f"at most {HIC_LIMIT:g}, or {HIC_RELAXED_LIMIT:g} in the HIC1700 zone",
            "allowed only in the HIC1700 zone of",
        ),
    ),
    "none": (),
}
"""Sets of limits for the head values, all from the modules of the rules."""

_QUANTITY = {
    "hic15": ("HIC15", ""),
    "hic36": ("HIC36 (HPC)", ""),
    "a3ms": ("3 ms acceleration", "g"),
}


def judge(limit: HeadLimit, value: float) -> tuple[str, str]:
    """Pass, warning or failure, and the limit in words."""
    words = limit.words or f"at most {limit.upper:g}"
    if value > limit.upper:
        return "FAIL", words
    warn = limit.lower is not None and value > limit.lower
    return "WARN" if warn else "PASS", words


def head(page: Page, run: RunResults, base: RunResults | None) -> None:
    if not run.heads:
        return
    html = []
    for i, h in enumerate(run.heads):
        b = None
        if base is not None:
            b = next((x for x in base.heads if x.node == h.node), None)
        html += _one_head(page, run, base, h, b, i)
    page.section("head", "Head injury", *html)


def _one_head(
    page: Page,
    run: RunResults,
    base: RunResults | None,
    h: HeadResult,
    b: HeadResult | None,
    i: int,
) -> list[str]:
    key = "head"
    name = h.name or f"Node {h.node}"
    label = f", {name}" if len(run.heads) > 1 else ""
    extra = f"_{h.node}" if i else ""
    page.value(
        f"hic15{extra}", f"HIC15{label}", h.hic15, "", None if b is None else b.hic15
    )
    page.value(
        f"head_a3ms_g{extra}",
        f"Head 3 ms acceleration{label}",
        h.a3ms,
        "g",
        None if b is None else b.a3ms,
    )
    page.event(
        h.hic15_window[0],
        f"{name}: HIC15 window starts (until {ms(h.hic15_window[1])} ms)",
        key,
    )
    page.event(h.peak_time, f"{name}: highest acceleration, {num(h.peak)} g", key)
    limits = HEAD_LIMITS[run.options.head_limits]
    rows: list[list[object]] = []
    worst = "PASS"
    broken: list[str] = []
    unknown: set[str] = set()
    rank = {"PASS": 0, "WARN": 1, "FAIL": 2}
    for limit in limits:
        value = float(getattr(h, limit.quantity))
        text, unit = _QUANTITY[limit.quantity]
        if not finite(value):
            rows.append([text, "–", limit.rule, "", "record too short"])
            unknown.add(limit.rule)
            continue
        kind, words = judge(limit, value)
        if rank[kind] > rank[worst]:
            worst = kind
        if kind != "PASS":
            how = "above the limit of" if kind == "FAIL" else limit.between
            broken.append(f"{text} {num(value)} is {how} {limit.rule}")
        rows.append(
            [text, with_unit_text(value, unit), limit.rule, words, Cell(status(kind))]
        )
    said = f"{name}: HIC15 is {num(h.hic15)} and the 3 ms acceleration {num(h.a3ms)} g"
    if broken:
        said += f". {names_text(broken)}."
        page.find(worst, said, key)
    else:
        # Only rules whose values are all known.
        rules = [r for r in dict.fromkeys(x.rule for x in limits) if r not in unknown]
        said += f", below the limits of {names_text(rules)}." if rules else "."
        page.find("INFO", said, key)
    warn = ""
    if h.coarse:
        warn = (
            f"nodout has one value every {num(h.interval)} ms. SAE J211 needs 0.1 ms "
            "or less for the head, so HIC can be wrong."
        )
        page.find("WARN", f"{name}: {warn}", key)
        warn = f"<p>{status('WARN')} {esc(warn)}</p>"
    lines = [Line(run.name, h.time, h.acceleration, "c1")]
    if b is not None and base is not None:
        lines.append(Line(base.name, b.time, b.acceleration, "base"))
    k = int(np.argmax(h.acceleration))
    chart = time_chart(
        "Resultant acceleration, CFC 1000",
        "g",
        lines,
        page.end,
        marks=[Mark(h.peak_time, float(h.acceleration[k]), f"{num(h.peak)} g")],
        window=(*h.hic15_window, "HIC15 window"),
    )
    out = []
    if len(run.heads) > 1:
        out.append(f"<h3>{esc(name)} <small>{h.node}</small></h3>")
    out += [lead(said), warn, chart]
    if rows:
        out.append(table(["Value", "", "Rule", "Limit", "Result"], rows, text=5))
    both = [
        ["HIC15", num(h.hic15, 4)],
        ["HIC36", num(h.hic36, 4)],
        ["3 ms acceleration, g", num(h.a3ms, 4)],
        ["Highest, g", num(h.peak, 4)],
        ["at, ms", ms(h.peak_time)],
    ]
    if base is not None:
        old = ["–"] * 5
        if b is not None:
            old = [
                num(b.hic15, 4),
                num(b.hic36, 4),
                num(b.a3ms, 4),
                num(b.peak, 4),
                ms(b.peak_time),
            ]
        both = [[*row, o] for row, o in zip(both, old, strict=True)]
    heads = ["", run.name, *([base.name] if base is not None else [])]
    out.append(details("Head values as a table", table(heads, both)))
    return out


def with_unit_text(value: float, unit: str) -> str:
    return f"{num(value)} {unit}".strip()
