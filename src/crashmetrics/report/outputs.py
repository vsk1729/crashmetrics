"""Sections from the text and binout files: model check, energies, load paths,
spot welds, vehicle pulse."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

from crashmetrics import loadpath, spotweld
from crashmetrics.energy import absorbed_energy
from crashmetrics.node_results import PulseResult
from crashmetrics.report.charts import (
    Cell,
    Limit,
    Line,
    Mark,
    Track,
    Wide,
    bars,
    details,
    esc,
    num,
    status,
    table,
    time_chart,
    time_strip,
    track_chart,
    values_table,
)
from crashmetrics.report.collect import (
    Missing,
    RunResults,
    finite,
)
from crashmetrics.report.content import (
    Page,
    lead,
    ms,
    names_text,
    part_cell,
    plural,
    two_runs,
)

FloatArray = NDArray[np.float64]


# --- Model quality -----------------------------------------------------------------


def quality(page: Page, run: RunResults, base: RunResults | None) -> None:
    sheet = run.quality
    if sheet is None:
        return
    key = "quality"
    counts = sheet.counts()
    judged = counts["PASS"] + counts["FAIL"] + counts["WARN"]
    for c in sheet.checks:
        if c.status in ("FAIL", "WARN"):
            limit = f" (limit {c.limit})" if c.limit != "-" else ""
            note = f". {c.note[0].upper()}{c.note[1:]}" if c.note else ""
            page.find(c.status, f"{c.name}: {c.value}{limit}{note}", key)
    rows: list[str] = []
    group = ""
    for c in sheet.checks:
        if c.status == "SKIP":
            continue
        if c.group != group:
            group = c.group
            rows.append(f'<tr class="group"><th colspan="5">{esc(group)}</th></tr>')
        other = ""
        if base is not None:
            other = "<td></td>"
            if base.quality is not None:
                try:
                    b = base.quality.check(c.name)
                    other = f"<td>{esc(b.value)}</td>"
                except KeyError:
                    pass
        rows.append(
            f'<tr><th scope="row">{esc(c.name)}</th><td>{esc(c.value)}</td>{other}'
            f"<td>{esc(c.limit if c.limit != '-' else '')}</td>"
            f"<td>{status(c.status)}</td><td>{esc(c.note)}</td></tr>"
        )
    heads = ["Check", run.name, "Limit", "Result", "Note"]
    if base is not None:
        heads.insert(2, base.name)
        rows = [r.replace('colspan="5"', 'colspan="6"') for r in rows]
    head = "".join(f'<th scope="col">{esc(h)}</th>' for h in heads)
    skipped = [c for c in sheet.checks if c.status == "SKIP"]
    note = ""
    if skipped:
        why = "; ".join(f"{c.name} ({c.note or 'no data'})" for c in skipped)
        note = f'<p class="hint">Not checked: {esc(why)}.</p>'
    failed = counts["FAIL"]
    if failed:
        said = f"{failed} of {judged} checks failed"
    else:
        said = f"None of {judged} checks failed"
    if counts["WARN"]:
        said += f", {plural(counts['WARN'], 'warning')}"
    page.section(
        key,
        "Model quality",
        lead(
            f"{said}. "
            + (
                "Look at what failed before you use the other sections."
                if failed or counts["WARN"]
                else "The energies, the mass and the time step look sound."
            )
        ),
        f'<div class="scroll"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(rows)}</tbody></table></div>",
        note,
    )


# --- Energy over time --------------------------------------------------------------


def energy(page: Page, run: RunResults, base: RunResults | None) -> None:
    g = run.glstat
    if g is None:
        run.missing.append(Missing("Energy balance", "needs glstat (*DATABASE_GLSTAT)"))
        return
    key = "energy"
    t, k = g.time * run.ms, run.energy
    total = g.total_energy()
    lines = [
        Line("Kinetic", t, g.kinetic * k, "c1"),
        Line("Internal", t, g.internal * k, "c2"),
    ]
    if g.sliding is not None:
        lines.append(Line("Contact", t, g.sliding * k, "c3"))
    if g.hourglass is not None:
        lines.append(Line("Hourglass", t, g.hourglass * k, "c4"))
    if g.external_work is not None and np.any(np.abs(g.external_work) > 0):
        lines.append(Line("External work", t, g.external_work * k, "c5"))
    lines.append(Line("Total", t, total * k, "ink"))
    small = []
    ratio = g.ratio()
    band = (
        run.options.limits.energy.energy_ratio if run.options.limits else (0.95, 1.05)
    )
    limits = [] if band is None else [Limit(v, f"{v:g}") for v in band]
    low, high = float(np.nanmin(ratio)), float(np.nanmax(ratio))
    room = [low, high, *(v.value for v in limits)]
    pad = 0.15 * max(max(room) - min(room), 1e-3)
    ratio_lines = [Line(run.name, t, ratio, "c1")]
    b = base.glstat if base is not None else None
    if b is not None and base is not None:
        ratio_lines.append(Line(base.name, b.time * base.ms, b.ratio(), "base"))
    small.append(
        time_chart(
            "Energy ratio",
            "",
            ratio_lines,
            page.end,
            limits=limits,
            zero=False,
            size="small",
            y_range=(min(room) - pad, max(room) + pad),
            keys=False,
        )
    )

    def share(run_: RunResults) -> tuple[FloatArray, FloatArray] | None:
        s = run_.glstat
        if s is None or s.hourglass is None:
            return None
        peak = float(np.nanmax(np.abs(s.internal)))
        return (s.time * run_.ms, 100.0 * s.hourglass / peak) if peak > 0 else None

    def added(run_: RunResults) -> tuple[FloatArray, FloatArray] | None:
        s = run_.glstat
        if s is None or s.added_mass_percent is None:
            return None
        return s.time * run_.ms, s.added_mass_percent

    def step(run_: RunResults) -> tuple[FloatArray, FloatArray] | None:
        s = run_.glstat
        if s is None or s.time_step is None:
            return None
        return s.time * run_.ms, s.time_step * run_.ms * 1000.0

    for title, unit, get in (
        ("Hourglass energy", "% of internal", share),
        ("Added mass", "%", added),
        ("Time step", "µs", step),
    ):
        mine = get(run)
        if mine is None:
            continue
        both = [Line(run.name, *mine, "c1")]
        theirs = get(base) if base is not None else None
        if base is not None and theirs is not None:
            both.append(Line(base.name, *theirs, "base"))
        small.append(time_chart(title, unit, both, page.end, size="small", keys=False))
    hour = share(run)
    said = [
        f"The energy ratio stays between {low:.3f} and {high:.3f}."
        if high - low > 5e-4
        else f"The energy ratio is {high:.3f} all the time."
    ]
    if hour is not None:
        said.append(
            f"Hourglass energy reaches {num(float(np.nanmax(hour[1])), 2)} % of the "
            "peak internal energy."
        )
    page.section(
        key,
        "Energy balance",
        lead(" ".join(said)),
        time_chart(
            "Energies" if base is None else f"Energies of {run.name}",
            "kJ",
            lines,
            page.end,
            size="tall",
        ),
        values_table(lines, page.end, "kJ"),
        "<h3>Signs of a healthy model</h3>",
        two_runs(run.name, base.name) if b is not None and base is not None else "",
        f'<div class="multiples">{"".join(small)}</div>',
    )
    page.value(
        "energy_ratio_min",
        "Lowest energy ratio",
        low,
        "",
        None if b is None else float(np.nanmin(b.ratio())),
        4,
    )


# --- Load paths --------------------------------------------------------------------


def load_paths(page: Page, run: RunResults, base: RunResults | None) -> None:
    ranking, sections, wall = run.ranking, run.sections, run.wall
    if ranking is None and sections is None and wall is None:
        return
    key = "loadpaths"
    said, html = [], []
    if ranking is not None and ranking.rows and ranking.total > 0:
        html.append(_energy_rows(page, run, base))
        first: list[str] = []
        share = 0.0
        for r in ranking.rows[:4]:
            first.append(r.name)
            share = r.cumulative
            if share >= 50.0:
                break
        verb = "takes" if len(first) == 1 else "take"
        said.append(
            f"{names_text(first)} {verb} {share:.0f} % of the "
            f"{num(ranking.total)} kJ that the parts absorb."
        )
        other = base.ranking.total if base is not None and base.ranking else None
        page.value(
            "absorbed_energy_kj",
            "Energy absorbed by the parts",
            ranking.total,
            "kJ",
            other,
        )
        for r in ranking.rows[:6]:
            if r.share >= 4.0:
                page.event(
                    r.half,
                    f"{r.name} has taken half of its energy "
                    f"({num(r.energy)} kJ in the end)",
                    key,
                )
        page.find("INFO", said[-1], key)
    if wall is not None:
        t, f = wall
        k = int(np.nanargmax(f))
        lines = [Line(run.name, t, f, "c1")]
        other = None
        if base is not None and base.wall is not None:
            lines.append(Line(base.name, *base.wall, "base"))
            other = float(np.nanmax(base.wall[1]))
        html.append(
            time_chart(
                "Force on the rigid wall"
                if run.walls == 1
                else f"Force on the {run.walls} rigid walls together",
                "kN",
                lines,
                page.end,
                marks=[Mark(float(t[k]), float(f[k]), f"{num(float(f[k]))} kN")],
            )
        )
        page.value("wall_force_kn", "Highest wall force", float(f[k]), "kN", other)
        page.event(float(t[k]), f"Highest wall force: {num(float(f[k]))} kN", key)
    if sections is not None and sections.ids:
        html.append(_section_forces(page, run, base))
        top = max(loadpath.force_metrics(sections), key=lambda m: m.peak)
        said.append(
            f"The highest section force is {num(top.peak)} kN in {top.name}, after "
            f"{ms(top.peak_time)} ms."
        )
    filtering = (
        f"filtered with CFC {run.options.cfc:g}"
        if run.options.cfc
        else "as the solver wrote them, not filtered"
    )
    if wall is not None or sections is not None:
        main = ""
        if sections is not None:
            main = (
                " A section shows its main component (x, y or z), with the main load "
                "positive."
            )
        html.append(f'<p class="hint">Forces are {filtering}.{main}</p>')
    page.section(key, "Load paths", lead(" ".join(said)) if said else "", *html)


def _energy_rows(page: Page, run: RunResults, base: RunResults | None) -> str:
    ranking = run.ranking
    assert ranking is not None
    theirs = {}
    if base is not None and base.ranking is not None:
        theirs = {r.part_id: r.energy for r in base.ranking.rows}
    highest = max([ranking.rows[0].energy, *theirs.values()], default=0.0)
    shown: list[list[object]] = []
    rest: list[list[object]] = []
    for i, r in enumerate(ranking.rows):
        if r.energy <= 0:
            continue
        other = theirs.get(r.part_id, math.nan) if base is not None else None
        when = time_strip(
            page.end,
            (r.onset, r.end),
            tip=f"{r.name}\n10 % of its energy at {ms(r.onset)} ms\n"
            f"half at {ms(r.half)} ms\n90 % at {ms(r.end)} ms",
        )
        row: list[object] = [
            part_cell(r.name, r.part_id),
            bars(r.energy, highest, baseline=other),
            Cell(f"{r.share:.1f}&nbsp;%", r.share),
            when,
            Cell(f"{r.hourglass:.1f}&nbsp;%", r.hourglass),
        ]
        (shown if i < run.options.top else rest).append(row)
    heads: list[str | Wide] = [
        "Part",
        Wide("Energy, kJ"),
        "Share",
        Wide("When: 10 to 90 % of it", page.end),
        "Hourglass",
    ]
    key = ""
    if base is not None:
        key = two_runs(run.name, base.name)
    out = f"<h3>Energy per part</h3>{key}{table(heads, shown, css='sort')}"
    if rest:
        out += details(plural(len(rest), "more part"), table(heads, rest, css="sort"))
    if run.options.exclude:
        left = ", ".join(str(p) for p in run.options.exclude)
        out += f'<p class="hint">Without {esc(left)}.</p>'
    return out


def _section_forces(page: Page, run: RunResults, base: RunResults | None) -> str:
    forces = run.sections
    assert forces is not None
    metrics = loadpath.force_metrics(forces)
    order = sorted(range(len(metrics)), key=lambda j: -metrics[j].peak)
    theirs = base.sections if base is not None else None
    other = {}
    if theirs is not None:
        other = {m.section_id: m for m in loadpath.force_metrics(theirs)}
    shown = order[: run.options.top]
    top = metrics[shown[0]].peak
    low = min(float(np.nanmin(forces.force[:, shown])), 0.0)
    if theirs is not None:
        same = [
            j for j, i in enumerate(theirs.ids) if i in {forces.ids[k] for k in shown}
        ]
        if same:
            top = max(top, float(np.nanmax(theirs.force[:, same])))
            low = min(low, float(np.nanmin(theirs.force[:, same])))
    span = (low - (0.05 * (top - low) if low < 0 else 0.0), top + 0.12 * (top - low))
    charts, rows = [], []
    # In the order of the file, which often follows the structure.
    for j in sorted(shown):
        m = metrics[j]
        lines = [Line(run.name, forces.time, forces.force[:, j], "c1")]
        if theirs is not None and m.section_id in theirs.ids and base is not None:
            k = theirs.ids.index(m.section_id)
            lines.append(Line(base.name, theirs.time, theirs.force[:, k], "base"))
        charts.append(
            time_chart(
                m.name,
                "kN",
                lines,
                page.end,
                size="small",
                y_range=span,
                marks=[Mark(m.peak_time, m.peak, num(m.peak))],
                keys=False,
            )
        )
    for j in order:
        m = metrics[j]
        row: list[object] = [part_cell(m.name, m.section_id), num(m.peak)]
        if base is not None:
            b = other.get(m.section_id)
            row.append(num(b.peak) if b is not None else "–")
        row += [ms(m.peak_time), num(m.mean), num(m.impulse), ms(m.onset)]
        rows.append(row)
    heads = [
        "Section",
        "Highest, kN",
        "at, ms",
        "Mean, kN",
        "Impulse, kN ms",
        "Loaded from, ms",
    ]
    if base is not None:
        heads.insert(2, f"{base.name}, kN")
    for j in order[:3]:
        m = metrics[j]
        page.event(
            m.peak_time, f"Highest force in {m.name}: {num(m.peak)} kN", "loadpaths"
        )
    more = ""
    if len(order) > len(shown):
        more = (
            f'<p class="hint">Curves of the {len(shown)} highest of {len(order)}.</p>'
        )
    key = two_runs(run.name, base.name) if theirs is not None and base else ""
    return (
        f"<h3>Section forces</h3>{key}"
        f'<div class="multiples">{"".join(charts)}</div>{more}'
        + details(
            "Highest, mean and impulse as a table", table(heads, rows, css="sort")
        )
    )


# --- Spot welds --------------------------------------------------------------------


def welds(page: Page, run: RunResults, base: RunResults | None) -> None:
    history = run.weld_history
    if run.welds is None or history is None:
        return
    key = "welds"
    n, failed = len(run.welds.ids), len(history.sequence)
    theirs = base.weld_history if base is not None else None
    page.value(
        "failed_welds",
        "Failed spot welds",
        failed,
        f"of {n}",
        None if theirs is None else len(theirs.sequence),
        0,
    )
    if not failed:
        text = f"All {n} spot welds hold."
        if theirs is not None and theirs.sequence and base is not None:
            text += f" In {base.name} {len(theirs.sequence)} failed."
        page.section(key, "Spot welds", lead(text))
        return
    t0, w0, g0 = history.sequence[0]
    where = f", {g0}" if g0 and g0 != "All welds" else ""
    said = [
        f"{failed} of {n} spot welds failed, the first after {ms(t0)} ms "
        f"(weld {w0}{where})."
    ]
    page.event(t0, f"First spot weld fails: {w0}{where}", key)
    long = [b for b in history.bursts if len(b.welds) >= 4]
    for b in sorted(long, key=lambda b: -len(b.welds))[:3]:
        name = b.group or "A line of welds"
        said.append(
            f"{name} unzips: {len(b.welds)} welds between {ms(b.start)} and "
            f"{ms(b.end)} ms."
        )
        page.event(b.end, f"{name}: {len(b.welds)} welds in a row have failed", key)
    page.find("WARN", " ".join(said), key)
    summary = spotweld.weld_summary(run.welds, groups=run.weld_groups)
    rows = []
    other: dict[str, list[float]] = {}
    if theirs is not None:
        for t, _, g in theirs.sequence:
            other.setdefault(g, []).append(t)
    groups = sorted(summary.groups(), key=lambda x: (-x.failed, x.name))
    for one in groups:
        mine = [
            w.failure_time
            for w in summary.failed
            if (w.group or "(no group)") == one.name
        ]
        old = other.get(one.name, [])
        if not mine and not old:
            continue
        tip = f"{one.name}\n{one.failed} of {one.welds} welds failed"
        row: list[object] = [one.name, f"{one.failed} of {one.welds}"]
        if base is not None:
            row.append(str(len(old)))
            tip += f"\n{len(old)} in {base.name}"
        row += [
            ms(one.first_failure),
            time_strip(page.end, None, mine, old, tip),
        ]
        rows.append(row)
    heads: list[str | Wide] = ["Welds", "Failed", "First, ms"]
    if base is not None:
        heads.insert(2, base.name)
    html = table([*heads, Wide("When each weld fails", page.end)], rows)
    whole = [g.name for g in groups if not g.failed]
    note = (
        f'<p class="hint">All welds hold in {esc(names_text(whole))}.</p>'
        if (whole and len(whole) <= 8)
        else ""
    )
    single = table(
        ["Weld", "Group", "Failed at, ms", "Axial then, kN", "Shear then, kN"],
        [
            [
                str(w.weld_id),
                w.group,
                ms(w.failure_time),
                num(w.axial_at_failure),
                num(w.shear_at_failure),
            ]
            for w in summary.failed
        ],
        text=2,
        css="sort",
    )
    two = two_runs(run.name, base.name) if theirs is not None and base else ""
    page.section(
        key,
        "Spot welds",
        lead(" ".join(said)),
        two,
        html,
        note,
        details(f"All {failed} failed welds", single),
    )


# --- Vehicle pulse -----------------------------------------------------------------


def pulse(page: Page, run: RunResults, base: RunResults | None) -> None:
    if not run.pulses:
        return
    key = "pulse"
    html = []
    for i, p in enumerate(run.pulses):
        name = p.name or f"Node {p.node}"
        b = None
        if base is not None:
            b = next((x for x in base.pulses if x.node == p.node), None)
        extra = f"_{p.node}" if i else ""
        label = f" ({name})" if len(run.pulses) > 1 else ""

        def old(field_: str, b: object = b) -> float | None:
            return None if b is None else float(getattr(b, field_))

        page.value(
            f"speed_kmh{extra}", f"Impact speed{label}", p.speed, "km/h", old("speed")
        )
        page.value(f"olc_g{extra}", f"OLC{label}", p.olc, "g", old("olc"))
        page.value(
            f"dynamic_crush_mm{extra}",
            f"Dynamic crush{label}",
            p.max_crush,
            "mm",
            old("max_crush"),
        )
        # At the end of the record the vehicle may still be moving.
        last = float(p.velocity_time[-1])
        stopped = p.max_crush_time < last - 1e-3 * page.end
        if stopped:
            page.event(
                p.max_crush_time,
                f"{name}: largest crush, {num(p.max_crush)} mm; "
                "the vehicle moves back from here",
                key,
            )
        a, v = (
            [Line(run.name, p.time, p.acceleration, "c1")],
            [Line(run.name, p.velocity_time, p.velocity, "c1")],
        )
        if b is not None and base is not None:
            a.append(Line(base.name, b.time, b.acceleration, "base"))
            v.append(Line(base.name, b.velocity_time, b.velocity, "base"))
        k = int(np.argmin(p.acceleration))
        lowest = float(p.acceleration[k])
        peak = Mark(float(p.time[k]), lowest, f"{num(lowest)} g")
        olc = (
            f"The occupant load criterion (OLC) is {num(p.olc)} g."
            if finite(p.olc)
            else "The record is too short for the occupant load criterion (OLC)."
        )
        end = (
            f"stops after {ms(p.max_crush_time)} ms and {num(p.max_crush)} mm"
            if stopped
            else f"has not stopped when the record ends, after {num(p.max_crush)} mm"
        )
        said = (
            f"{name} moves with {num(p.speed)} km/h along {p.axis} at the start and "
            f"{end}. {olc}"
        )
        if i == 0:
            page.find("INFO", said, key)
        filtering = f"CFC {p.cfc:g}" if p.cfc else "not filtered"
        rows = []
        for text, unit, field_ in (
            ("Impact speed", "km/h", "speed"),
            ("OLC", "g", "olc"),
            ("Delta-V", "km/h", "delta_v"),
            ("Rebound speed", "km/h", "rebound"),
            ("Dynamic crush", "mm", "max_crush"),
            ("at", "ms", "max_crush_time"),
            ("Peak deceleration", "g", "peak"),
            ("Mean deceleration until it stops", "g", "mean"),
        ):
            row = [f"{text}, {unit}", num(float(getattr(p, field_)), 4)]
            if base is not None:
                row.append("–" if b is None else num(float(getattr(b, field_)), 4))
            rows.append(row)
        work = _crush_energy(run, p) if i == 0 else None
        if work is not None:
            row = ["Energy under the wall force, kJ", num(work)]
            if base is not None:
                other = None if b is None else _crush_energy(base, b)
                row.append("–" if other is None else num(other))
            rows.append(row)
        heads = ["", run.name, *([base.name] if base is not None else [])]
        if len(run.pulses) > 1:
            html.append(f"<h3>{esc(name)} <small>{p.node}</small></h3>")
        html += [
            lead(said),
            '<div class="pair">',
            time_chart(f"Acceleration, {filtering}", "g", a, page.end, marks=[peak]),
            time_chart("Speed", "km/h", v, page.end),
            _over_crush(page, run, p, base, b, work is not None),
            "</div>",
            _crush_hint(run, work),
            details("Pulse values as a table", table(heads, rows)),
        ]
    page.section(key, "Vehicle pulse", *html)


def _over_crush(
    page: Page,
    run: RunResults,
    p: PulseResult,
    base: RunResults | None,
    b: PulseResult | None,
    wall: bool,
) -> str:
    """The deceleration over the crush (G-S curve) and, with ``wall``, the force
    on the wall over the crush."""
    pairs = [(run, p, "c1")]
    if base is not None and b is not None:
        pairs.append((base, b, "base"))
    slowing, pushing = [], []
    for r, one, colour in pairs:
        across = np.interp(one.time, one.velocity_time, one.crush)
        slowing.append(Track(r.name, one.time, across, -one.acceleration, colour))
        force = r.wall_along(one.axis) if wall else None
        if force is not None:
            t, f = force
            across = np.interp(t, one.velocity_time, one.crush)
            pushing.append(Track(r.name, t, across, f, colour))
    out = track_chart("Deceleration over crush", "g", "crush", "mm", slowing, page.end)
    if pushing:
        title = f"Wall force along {p.axis[-1]} over crush"
        out += track_chart(title, "kN", "crush", "mm", pushing, page.end)
    return out


def _crush_hint(run: RunResults, work: float | None) -> str:
    """The names of the curves, and the energy that both should agree on."""
    if work is None:
        return '<p class="hint">Deceleration over crush: the G-S curve.</p>'
    text = (
        "Over the crush: the G-S and the F-S curve. The area under the wall force "
        f"until the largest crush is {num(work)} kJ"
    )
    if run.glstat is not None:
        start = float(run.glstat.kinetic[0]) * run.energy
        text += f"; the kinetic energy of the model at the start is {num(start)} kJ"
    return f'<p class="hint">{text}.</p>'


def _crush_energy(run: RunResults, p: PulseResult) -> float | None:
    """Area under the wall force over the crush until the largest crush, kJ."""
    force = run.wall_along(p.axis)
    if force is None:
        return None
    t, f = force
    until = t <= p.max_crush_time
    if np.count_nonzero(until) < 2:
        return None
    crush = np.interp(t[until], p.velocity_time, p.crush)
    return float(absorbed_energy(crush, f[until])[-1]) / 1000.0
