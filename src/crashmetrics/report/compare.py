"""The section that compares the run with a baseline."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from crashmetrics import loadpath, spotweld
from crashmetrics._runs import LONGEST
from crashmetrics.d3plot.analysis import compare_parts
from crashmetrics.report.charts import (
    Cell,
    Wide,
    change_bar,
    esc,
    num,
    table,
)
from crashmetrics.report.collect import (
    RunResults,
    finite,
)
from crashmetrics.report.content import (
    Page,
    lead,
    names_text,
    part_cell,
)

FloatArray = NDArray[np.float64]

OUTCOMES = (
    "hic15",
    "head_a3ms_g",
    "intrusion_mm",
    "wall_force_kn",
    "olc_g",
    "dynamic_crush_mm",
)
"""Main results that say what the crash did to the occupant and the vehicle."""
_CHANGED = 5.0
"""Change from which a result is named, %."""


# --- Against the baseline ------------------------------------------------------------


def against(page: Page, run: RunResults, base: RunResults) -> None:
    key = "against"
    html: list[str] = []
    said: list[str] = []
    outcome = _changed_results(page)
    if outcome:
        said.append(outcome)
    if run.crash is not None and base.crash is not None:
        html += _changed_energy(run, base, said)
    if run.welds is not None and base.welds is not None:
        c = spotweld.compare_welds(base.welds, run.welds, groups=run.weld_groups)
        a, b = c.failed
        if a != b or c.new_failures or c.recovered:
            text = f"{b} spot welds fail, {a} in {base.name}."
            if c.new_failures:
                text += f" New failures: {len(c.new_failures)}"
                where = list(dict.fromkeys(w.group for w in c.new_failures if w.group))
                if where and where != ["All welds"]:
                    text += f" in {names_text(where[:3])}"
                text += "."
            if c.recovered:
                text += f" No longer failing: {len(c.recovered)}."
            said.append(text)
    if run.plot is not None and base.plot is not None:
        html += _changed_parts(run, base, said)
    if not said:
        said.append("Nothing that both runs hold differs noticeably.")
    else:
        for text in said:
            page.find("INFO", text, key)
    points = "".join(f"<li>{esc(t)}</li>" for t in said)
    listed = f"<ul>{points}</ul>" if len(said) > 1 else lead(said[0])
    page.section(key, f"Against {base.name}", listed, *html)


def _changed_results(page: Page) -> str:
    """The outcome first: which main results are clearly others."""
    texts = []
    for key in OUTCOMES:
        for v in page.values:
            # A second head or node has its number behind the key.
            if v.key != key and not v.key.startswith(f"{key}_"):
                continue
            new, old = num(v.value, v.digits), num(v.baseline, v.digits)
            if not finite(v.baseline) or new == old:
                continue
            if abs(v.value - v.baseline) < _CHANGED / 100.0 * abs(v.baseline):
                continue
            unit = f" {v.unit}" if v.unit else ""
            texts.append(f"{v.label}: {new}{unit}, not {old}{unit}")
    return f"{'. '.join(texts)}." if texts else ""


def _changed_energy(run: RunResults, base: RunResults, said: list[str]) -> list[str]:
    assert run.crash is not None and base.crash is not None
    out = []
    sections = run.sections
    many = sections is None or len(sections.ids) > 30
    long = run.end / 1000.0 > LONGEST or base.end / 1000.0 > LONGEST
    known = [p for p in run.options.exclude if _has(run, p) or _has(base, p)]
    c = loadpath.compare_runs(
        base.crash,
        run.crash,
        exclude=known or None,
        cfc=run.options.cfc or None,
        rate=not many and not long,
    )
    changed = [p for p in c.parts if abs(p.change) > 5e-3 * max(c.total, default=0.0)]
    if changed:
        few = c.culprits[:4]
        parts = [f"{p.name} ({loadpath._num(p.change, 3, True)} kJ)" for p in few]
        share = sum(p.share_of_change for p in few)
        new, old = num(c.total[1]), num(c.total[0])
        whole = f"{new} kJ in both runs" if new == old else f"{new} kJ, not {old} kJ"
        said.append(
            f"The parts absorb {whole}. {names_text(parts)} "
            f"{'makes' if len(few) == 1 else 'make'} up {share:.0f} % of all changes."
        )
        top = max(abs(p.change) for p in changed)
        rows = [
            [
                part_cell(p.name, p.part_id),
                num(p.variant),
                num(p.baseline),
                change_bar(p.change, top),
                Cell(
                    "–" if not finite(p.change_pct) else f"{p.change_pct:+.0f}&nbsp;%",
                    p.change_pct,
                ),
            ]
            for p in changed[: run.options.top]
        ]
        heads: list[str | Wide] = [
            "Part",
            f"{run.name}, kJ",
            f"{base.name}, kJ",
            Wide("Change, kJ"),
            "of its energy",
        ]
        html = table(heads, rows, css="sort")
        out.append(f"<h3>Energy per part</h3>{html}")
    moved = [
        s
        for s in c.sections
        if s.rating is None or s.rating < 0.94 or abs(s.impulse_change_pct) > 5.0
    ]
    if moved:
        moved.sort(key=lambda s: s.rating if s.rating is not None else 1.0)
        rows = []
        for s in moved[: run.options.top]:
            rating = (
                Cell("–") if s.rating is None else Cell(f"{s.rating:.2f}", s.rating)
            )
            rows.append(
                [
                    part_cell(s.name, s.section_id),
                    num(s.peak[1]),
                    num(s.peak[0]),
                    Cell(f"{s.impulse_change_pct:+.0f}&nbsp;%", s.impulse_change_pct),
                    rating,
                ]
            )
        first = moved[0]
        text = f"The force curve of {first.name} changed most"
        if first.rating is not None:
            text += f" (ISO 18571 rating {first.rating:.2f})"
        new, old = num(first.peak[1]), num(first.peak[0])
        if new != old:
            text += f": at most {new} kN, not {old} kN"
        said.append(f"{text}.")
        out.append(
            "<h3>Section forces</h3>"
            + table(
                [
                    "Section",
                    f"{run.name}, highest kN",
                    f"{base.name}, highest kN",
                    "Impulse",
                    "ISO 18571 rating",
                ],
                rows,
                css="sort",
                foot="Rating of the curve against the one of the baseline: 1 is the "
                "same curve, above 0.94 excellent (ISO/TS 18571).",
            )
        )
    return out


def _has(run: RunResults, part: int | str) -> bool:
    try:
        return run.crash is not None and bool(loadpath.select_parts(run.crash, part))
    except (KeyError, ValueError):
        return False


def _changed_parts(run: RunResults, base: RunResults, said: list[str]) -> list[str]:
    changes = compare_parts(base.table, run.table)
    rows = []
    more: list[str] = []
    for c in changes:
        a, b = c.baseline, c.variant
        if a is None or b is None:
            continue
        d = b.plastic_strain - a.plastic_strain
        lost = b.failed - a.failed
        moved = (b.displacement - a.displacement) * run.mm
        if (not finite(d) or abs(d) < 0.01) and lost == 0:
            continue
        if finite(d) and abs(d) >= 0.05:
            more.append(
                f"{c.name} ({num(a.plastic_strain)} to {num(b.plastic_strain)})"
            )
        rows.append(
            [
                part_cell(c.name, c.part_id),
                num(b.plastic_strain),
                num(a.plastic_strain),
                Cell("–" if not finite(d) else loadpath._num(d, 3, True), d),
                Cell(f"{max(b.failed, 0)}", b.failed),
                Cell(f"{max(a.failed, 0)}", a.failed),
                Cell(loadpath._num(moved, 3, True) if finite(moved) else "–", moved),
            ]
        )
    if not rows:
        return []
    if more:
        said.append(f"Highest plastic strain changed in {names_text(more[:3])}.")
    return [
        "<h3>Strain and failure per part</h3>"
        + table(
            [
                "Part",
                f"{run.name}, plastic strain",
                f"{base.name}, plastic strain",
                "Change",
                f"Failed, {run.name}",
                f"Failed, {base.name}",
                "Displacement, change in mm",
            ],
            rows[: run.options.top],
            css="sort",
        )
    ]
