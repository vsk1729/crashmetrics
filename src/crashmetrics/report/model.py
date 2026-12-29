"""Sections from the d3plot: strain, failure and intrusion."""

from __future__ import annotations

import base64
import math

import numpy as np
from numpy.typing import NDArray

from crashmetrics.d3plot.analysis import _BLUES, _band_names, _nice_bands
from crashmetrics.d3plot.picture import (
    STRAIN_BANDS,
    STRAIN_COLOURS,
    encode_png,
    nearest_faces,
    values_at_pixels,
)
from crashmetrics.report.charts import (
    Cell,
    Line,
    Wide,
    bars,
    data_uri,
    details,
    esc,
    nice_ticks,
    num,
    status,
    swatches,
    table,
    time_chart,
)
from crashmetrics.report.collect import (
    SIDE_VIEWS,
    Intrusion,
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


# --- Strain and failure ------------------------------------------------------------


def strain(page: Page, run: RunResults, base: RunResults | None) -> None:
    plot = run.plot
    if plot is None:
        return
    key = "strain"
    result, places = run.table, run.places
    known = [r for r in result.rows if finite(r.plastic_strain)]
    failed = sum(max(r.failed, 0) for r in result.rows)
    checks = [c for c in plot.verify() if not c.passed]
    for c in checks:
        page.find("WARN", f"The d3plot may be read wrongly: {c.name}, {c.detail}", key)
    said = []
    if known:
        worst = max(known, key=lambda r: r.plastic_strain)
        other = None
        if base is not None and base.plot is not None:
            rows = [
                r.plastic_strain for r in base.table.rows if finite(r.plastic_strain)
            ]
            other = max(rows, default=math.nan)
        page.value(
            "plastic_strain", "Highest plastic strain", worst.plastic_strain, "", other
        )
        said.append(
            f"The highest plastic strain is {num(worst.plastic_strain)} in "
            f"{worst.name or 'part'} ({worst.part_id})."
        )
    if plot.has_failure:
        gone = [r for r in result.rows if r.failed > 0]
        old = None
        if base is not None and base.plot is not None and base.plot.has_failure:
            old = sum(max(r.failed, 0) for r in base.table.rows)
        page.value("failed_elements", "Failed elements", failed, "", old, 0)
        if gone:
            first = min(gone, key=lambda r: r.first_failure)
            said.append(
                f"{plural(failed, 'element')} in {plural(len(gone), 'part')} failed, "
                f"the first in {first.name or first.part_id}."
            )
            for r in sorted(gone, key=lambda r: r.first_failure)[:3]:
                page.event(
                    r.first_failure * run.ms,
                    f"{r.name or r.part_id}: first elements have failed "
                    f"({r.failed} in the end)",
                    key,
                )
        else:
            said.append("No element failed.")
    if said:
        page.find("INFO", " ".join(said), key)
    html = [lead(" ".join(said))] if said else []
    if run.has_xray:
        html.append(_place_pictures(run))
    if places:
        html.append(_place_table(run))
    html.append(_part_rows(run, base))
    page.section(key, "Strain and failure", *html)


def strain_key() -> str:
    limits = [f"{100 * v:g}" for v in STRAIN_BANDS]
    names = [f"{a} to {b} %" for a, b in zip(limits, limits[1:], strict=False)]
    names.append(f"over {limits[-1]} %")
    return swatches(
        [f"below {limits[0]} %", *names],
        ["#bcc2c8", *STRAIN_COLOURS],
        "Plastic strain:",
    )


def _place_pictures(run: RunResults) -> str:
    figures = []
    for view in SIDE_VIEWS:
        png, camera = run.xray(view, 1000)
        at = camera.place(np.array([p.end for p in run.places]))[:, :2]
        # Pins at about the size they have on the screen, moved off each other.
        shown = 540.0 / camera.width
        pins_at = _apart(at * shown, 23.0) / shown
        lines, pins = [], []
        for i, (a, b) in enumerate(zip(at.tolist(), pins_at.tolist(), strict=True), 1):
            lines.append(
                f'<path d="M{a[0]:.0f} {a[1]:.0f}L{b[0]:.0f} {b[1]:.0f}"/>'
                f'<path class="at" d="M{a[0]:.0f} {a[1]:.0f}h.01"/>'
            )
            pins.append(
                f'<span class="pin" style="left:{100 * b[0] / camera.width:.2f}%;'
                f'top:{100 * b[1] / camera.height:.2f}%" '
                f'data-tip="{esc(_place_tip(run, i))}" tabindex="0">{i}</span>'
            )
        figures.append(
            f'<figure class="place"><div><img src="{data_uri(png)}" '
            f'width="{camera.width}" height="{camera.height}" '
            f'alt="The most strained parts at the end of the run, from the {view}">'
            f'<svg viewBox="0 0 {camera.width} {camera.height}" aria-hidden="true">'
            f"{''.join(lines)}</svg>{''.join(pins)}</div>"
            f"<figcaption>From the {view}, {ms(run.plot_end)} ms, the rest of the "
            "model pale</figcaption></figure>"
        )
    return f'<div class="places">{"".join(figures)}</div>{strain_key()}'


def _apart(points: FloatArray, distance: float) -> FloatArray:
    """Points moved as little as needed to be ``distance`` from each other."""
    out = points.copy()
    # Two in the same place need a direction to part.
    turn = 2.4 * np.arange(len(out))
    out += 0.01 * np.column_stack([np.cos(turn), np.sin(turn)])
    for _ in range(200):
        gap = out[:, None, :] - out[None, :, :]
        far = np.linalg.norm(gap, axis=2)
        np.fill_diagonal(far, 1e9)
        if far.min() >= distance - 0.1:
            break
        push = np.where(far < distance, (distance - far) / far, 0.0)
        out += 0.3 * (gap * push[:, :, None]).sum(axis=1)
    return out


def _place_tip(run: RunResults, i: int) -> str:
    s = run.places[i - 1].spot
    return (
        f"{i}: {s.name or 'part'} ({s.part_id})\nplastic strain {num(s.value)} at "
        f"{ms(s.time * run.ms)} ms\n{s.kind} {s.element_id}, {s.elements} elements"
    )


def _place_table(run: RunResults) -> str:
    rows = []
    for i, p in enumerate(run.places, start=1):
        s = p.spot
        x = ", ".join(f"{v * run.mm:.0f}" for v in s.position)
        rows.append(
            [
                Cell(f'<span class="no">{i}</span>', i),
                part_cell(s.name, s.part_id),
                Cell(num(s.value), s.value),
                Cell(ms(s.time * run.ms), s.time),
                Cell(ms(s.start * run.ms), s.start),
                Cell(f"{s.kind} {s.element_id}"),
                x.replace("-0,", "0,"),
                Cell(str(s.elements), s.elements),
                Cell(str(s.failed), s.failed),
            ]
        )
    heads = [
        "Place",
        "Part",
        "Plastic strain",
        "at, ms",
        f"Over {run.options.strain:g} from, ms",
        "Element",
        "x, y, z at the start, mm",
        "Elements",
        "Failed",
    ]
    return "<h3>Places with the most strain</h3>" + table(
        heads,
        rows,
        text=2,
        css="sort",
        foot=f"A place is a group of neighbouring elements over "
        f"{run.options.strain:g} plastic strain.",
    )


def _part_rows(run: RunResults, base: RunResults | None) -> str:
    result = run.table
    theirs = {}
    if base is not None and base.plot is not None:
        theirs = {r.part_id: r for r in base.table.rows}

    rows = sorted(
        result.rows,
        key=lambda r: -r.plastic_strain if finite(r.plastic_strain) else math.inf,
    )
    top = max(
        [
            r.plastic_strain
            for r in (*rows, *theirs.values())
            if finite(r.plastic_strain)
        ],
        default=0.0,
    )
    shown: list[list[object]] = []
    rest: list[list[object]] = []
    for i, r in enumerate(rows):
        has = finite(r.plastic_strain)
        b = theirs.get(r.part_id)
        old = None if base is None else (b.plastic_strain if b else math.nan)
        row: list[object] = [
            part_cell(r.name, r.part_id),
            bars(r.plastic_strain, top, baseline=old),
            Cell(
                ms(r.plastic_strain_time * run.ms) if has else "–",
                r.plastic_strain_time,
            ),
            Cell(f"{r.strained:.1f}&nbsp;%" if has else "–", r.strained),
            Cell("–" if r.failed < 0 else f"{r.failed}", r.failed),
            Cell(
                "–" if not finite(r.thinning) else f"{r.thinning:.1f}&nbsp;%",
                r.thinning,
            ),
            Cell(num(r.displacement * run.mm), r.displacement),
        ]
        (shown if i < run.options.top and has else rest).append(row)
    heads: list[str | Wide] = [
        "Part",
        Wide("Highest plastic strain"),
        "at, ms",
        f"Elements over {result.threshold:g}",
        "Failed elements",
        "Thinning",
        "Displacement, mm",
    ]
    key = two_runs(run.name, base.name) if theirs and base is not None else ""
    out = f"<h3>Every part</h3>{key}{table(heads, shown, css='sort') if shown else ''}"
    if rest:
        out += details(plural(len(rest), "more part"), table(heads, rest, css="sort"))
    against = f"relative to {result.reference}"
    if not run.reference:
        against = (
            "from the ground, so it contains the travel of the vehicle (name "
            "undeformed parts with --reference)"
        )
    text = (
        f"Displacement is measured {against}. Some materials (foam, for example) "
        "write another variable in the place of the plastic strain: leave such parts "
        "out with --exclude."
    )
    return f'{out}<p class="hint">{esc(text)}</p>'


# --- Intrusion ---------------------------------------------------------------------


def intrusion(page: Page, run: RunResults, base: RunResults | None) -> None:
    if run.plot is None:
        return
    found = run.intrusion
    if found is None:
        run.missing.append(
            Missing(
                "Intrusion map",
                "name the panel with --intrusion and undeformed parts with --reference",
            )
        )
        return
    key = "intrusion"
    m, peak = found.map, found.map.peak
    other = base.intrusion if base is not None else None
    panel = names_text([p.rsplit(" (", 1)[0] for p in m.parts[:3]])
    left = np.nan
    if np.isfinite(m.static).any():
        left = float(np.nanmax(m.static)) * run.mm
    along = "" if found.direction == "resultant" else f" along {found.direction}"
    value = peak.dynamic * run.mm
    page.value(
        "intrusion_mm",
        f"Largest intrusion, {panel}",
        value,
        "mm",
        None if other is None or base is None else other.map.peak.dynamic * base.mm,
    )
    said = (
        f"{panel} intrudes up to {num(value)} mm{along} after {ms(peak.time * run.ms)} "
        f"ms, at node {peak.node_id}."
    )
    if finite(left):
        said += f" {num(left)} mm remain at the end."
    page.find("INFO", said, key)
    page.event(peak.time * run.ms, f"{panel}: largest intrusion, {num(value)} mm", key)
    warn = ""
    if not run.reference:
        text = (
            "The intrusion is measured from the ground and contains the travel of the "
            "vehicle. Name undeformed parts with --reference."
        )
        page.find("WARN", text, key)
        warn = f"<p>{status('WARN')} {esc(text)}</p>"
    lines = [Line(run.name, found.time, found.history, "c1")]
    if other is not None and base is not None:
        lines.append(Line(base.name, other.time, other.history, "base"))
    how = f"against {m.reference}" if run.reference else "from the ground"
    chosen = ""
    if found.chosen:
        chosen = (
            f" The direction {found.direction} is the main one of the largest "
            "movement; --direction chooses another."
        )
    across, up, zones = m.zones(5, 6)
    grid = table(
        ["", *(f"{a} mm" for a in across)],
        [
            [n, *("" if not math.isfinite(v) else f"{v * run.mm:.0f}" for v in row)]
            for n, row in zip(up, zones.tolist(), strict=True)
        ],
    )
    limits = _shared_bands(run, found, base, other)
    if other is None or base is None:
        picture, colours = _map(run, found, limits)
    else:
        mine, colours = _map(run, found, limits, run.name)
        theirs, _ = _map(base, other, limits, base.name)
        picture = f'<div class="pair">{mine}{theirs}</div>'
    page.section(
        key,
        "Intrusion",
        lead(said),
        warn,
        picture,
        colours,
        details("Largest value per zone, mm, as a table", grid),
        time_chart(
            f"At the node with the largest value ({peak.node_id})"
            if other is None
            else "At the node with the largest value of each run",
            "mm",
            lines,
            page.end,
        ),
        f'<p class="hint">Measured {esc(how)}, seen as from inside the vehicle.'
        f"{esc(chosen)} The values are those at "
        "the output times of the d3plot: a peak between two of them is not in the "
        "file.</p>",
    )


def _shared_bands(
    run: RunResults, found: Intrusion, base: RunResults | None, other: Intrusion | None
) -> list[float]:
    """Round limits between the colours, in mm: the same for both runs."""
    top = found.map.peak.dynamic * run.mm
    if other is not None and base is not None:
        top = max(top, other.map.peak.dynamic * base.mm)
    return _nice_bands(top)


def _map(
    run: RunResults, found: Intrusion, limits: list[float], name: str = ""
) -> tuple[str, str]:
    """The panel from the inside, coloured by its largest intrusion, and the
    key of the colours."""
    m = found.map
    if not len(m.shells):
        return "", ""
    h, v, sign, towards = m._view()
    a, b = m.coordinates[:, h] * sign * run.mm, m.coordinates[:, v] * run.mm
    wide, high = max(float(np.ptp(a)), 1e-9), max(float(np.ptp(b)), 1e-9)
    width = 1200
    scale = width / wide
    height = int(np.clip(round(high * scale), 80, 1.1 * width))
    if high * scale > height:
        scale = height / high
        width = max(int(round(wide * scale)), 80)
    points = np.column_stack(
        [
            (a - a.min()) * scale,
            height - (b - b.min()) * scale,
            m.coordinates @ towards,
        ]
    )
    front, _ = nearest_faces(points, m.shells, width, height)
    value = values_at_pixels(front, points, m.shells, m.dynamic * run.mm)
    count = len(limits) + 1
    ramp = [
        _BLUES[int(round(i))] for i in np.linspace(0, len(_BLUES) - 1, max(count, 2))
    ]
    ramp = ramp[:count]
    shades = np.array([[int(c[k : k + 2], 16) for k in (1, 3, 5)] for c in ramp])
    known = np.isfinite(value)
    pixels = np.zeros((height, width, 4), dtype=np.uint8)
    pixels[known, :3] = shades[np.searchsorted(limits, value[known], side="right")]
    pixels[known, 3] = 255
    png = encode_png(pixels)
    # Values for the pointer, in tenths of a millimetre.
    step = max(width // 200, 1)
    coarse = value[step // 2 :: step, step // 2 :: step]
    tenth = np.full(coarse.shape, -32768, dtype="<i2")
    on = np.isfinite(coarse)
    tenth[on] = np.clip(np.round(coarse[on] * 10.0), -32000, 32000).astype("<i2")
    packed = base64.b64encode(tenth.tobytes()).decode("ascii")
    k = int(np.nanargmax(m.dynamic))
    px, py = 100 * points[k, 0] / width, 100 * points[k, 1] / height
    side = "right" if px > 55 else "left"
    place = f"{side}:{100 - px if side == 'right' else px:.2f}%"
    texts = [
        f'<i class="dot" style="left:{px:.2f}%;bottom:{100 - py:.2f}%"></i>'
        f'<span class="mark" style="{place};bottom:{min(100 - py, 88):.2f}%">'
        f"{num(m.peak.dynamic * run.mm)} mm, node {m.peak.node_id}</span>"
    ]
    axis = "xyz"
    for i, t in enumerate(nice_ticks(float(a.min()), float(a.max()), 6)):
        at = 100 * (t - float(a.min())) * scale / width
        letter = "" if i else f"{axis[h]} "
        texts.append(
            f'<span class="x" style="left:{at:.2f}%">{letter}{t * sign + 0.0:g}</span>'
        )
    for i, t in enumerate(nice_ticks(float(b.min()), float(b.max()), 4)):
        at = 100 * (t - float(b.min())) * scale / height
        letter = "" if i else f"{axis[v]} "
        texts.append(f'<span class="y" style="bottom:{at:.2f}%">{letter}{t:g}</span>')
    along = (
        "resultant" if found.direction == "resultant" else f"along {found.direction}"
    )
    alt = f"Map of the largest intrusion of {', '.join(m.parts)}, {along}"
    return (
        f'<figure class="map"><figcaption><b>{esc(name or "Largest over the run")}</b> '
        f'<span class="unit">mm, {esc(along)}</span></figcaption>'
        f'<div class="probe" data-w="{tenth.shape[1]}" data-h="{tenth.shape[0]}" '
        f'data-values="{packed}"><img src="{data_uri(png)}" width="{width}" '
        f'height="{height}" alt="{esc(alt)}">{"".join(texts)}</div>'
        "</figure>"
    ), swatches(_band_names(limits), ramp, "mm:")
