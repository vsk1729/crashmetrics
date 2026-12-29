"""Make the README overview figure, the GitHub social preview image, the
picture of what the MCP server sends and the pictures of the HTML report.

Every number in the pictures comes from crashmetrics, run on the
synthetic data of the examples (01, 22, 27 and 29). Needs matplotlib,
which is not a crashmetrics dependency:

    python -m pip install matplotlib
    python tools/make_readme_images.py

Writes docs/assets/overview.png, docs/assets/social-preview.png and
docs/assets/mcp-data-label.png (only this one with the argument "mcp").

With the argument "report" it writes docs/assets/report.png, report-clock.png
and report-crush.png instead: the sample report of the website in Google Chrome
(python -m pip install playwright).
"""

from __future__ import annotations

import contextlib
import io
import os
import runpy
import sys
import tempfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets"

# Reference palette (first three categorical slots, light mode), text and
# surface tokens.
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#8a8984"
SURFACE, GRID = "#fcfcfb", "#e4e3df"
RED = "#c62828"


def run_example(name: str) -> dict:
    """Run an example quietly in a temporary folder; return its globals."""
    here = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                return runpy.run_path(str(ROOT / "examples" / name))
        finally:
            os.chdir(here)


def style(ax, title: str, subtitle: str) -> None:
    ax.set_facecolor(SURFACE)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK2, labelsize=9, length=0, pad=4)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_title(title, loc="left", fontsize=12.5, fontweight="bold", color=INK,
                 pad=22)
    ax.text(0, 1.02, subtitle, transform=ax.transAxes, fontsize=9.5, color=INK2,
            va="bottom")


def label(ax, x, y, text, color=INK2, **kw):
    ax.annotate(text, (x, y), fontsize=9, color=color, **kw)


def hic_panel(ax, ex) -> None:
    t_ms = ex["t"] * 1000.0
    a = ex["a_res"]
    hic = ex["hic"]
    style(ax, "Injury criteria", "Headform resultant (CFC 1000) and its HIC15 window")
    t0, t1 = hic.start_time * 1000.0, hic.end_time * 1000.0
    ax.axvspan(t0, t1, color=BLUE, alpha=0.10, linewidth=0)
    ax.plot(t_ms, a, color=BLUE, linewidth=2)
    ax.set_xlim(0, 20)
    ax.set_ylim(0, float(np.max(a)) * 1.25)
    label(ax, 11.0, float(np.max(a)) * 0.92, f"HIC15 = {hic.value:.0f}\n"
          f"window {t0:.1f}–{t1:.1f} ms (shaded)", color=INK, va="center")
    ax.set_xlabel("Time (ms)", color=INK2, fontsize=9)
    ax.set_ylabel("Acceleration (g)", color=INK2, fontsize=9)


def ncap_panel(ax, ex) -> None:
    card = ex["card"]
    losses = sorted(card.losses, key=lambda x: x.lost)[-6:]
    def cause(c: str) -> str:
        return c.replace("hic15", "HIC15").replace("_", " ")

    names = [f"{x.occupant} {x.region.replace('_', ' ')}: {cause(x.cause)}"
             for x in losses]
    style(ax, "NCAP scoring",
          f"Bharat NCAP: {card.total:.1f} / 32 points, {card.stars} stars. "
          "Where the points are lost:")
    y = np.arange(len(losses))
    ax.barh(y, [x.lost for x in losses], height=0.62, color=BLUE)
    ax.set_yticks(y, names)
    ax.tick_params(axis="y", labelsize=9, colors=INK)
    ax.grid(False, axis="y")
    for yi, x in zip(y, losses):
        label(ax, x.lost + 0.05, yi, f"{x.lost:.2f}", color=INK, va="center")
    ax.set_xlim(0, max(x.lost for x in losses) * 1.2)
    ax.set_xlabel("Points lost", color=INK2, fontsize=9)


def material_panel(ax, ex) -> None:
    test, full, curve = ex["test"], ex["full"], ex["curve"]
    style(ax, "Material cards",
          "Tensile test to the *MAT_024 curve, extrapolated beyond necking")
    ax.plot(test.strain, test.stress, color=BLUE, linewidth=2,
            label="Tensile test (engineering stress vs strain)")
    measured = full.plastic_strain <= curve.necking_strain + 1e-9
    ax.plot(full.plastic_strain[measured], full.stress[measured], color=ORANGE,
            linewidth=2, label="Card curve (true stress vs plastic strain)")
    ax.plot(full.plastic_strain[~measured], full.stress[~measured], color=ORANGE,
            linewidth=2, linestyle=(0, (4, 2)), label="Swift-Voce extrapolation")
    s_neck = float(np.interp(curve.necking_strain, full.plastic_strain, full.stress))
    ax.plot([curve.necking_strain], [s_neck], "o", color=ORANGE, markersize=8,
            markeredgecolor=SURFACE, markeredgewidth=2)
    label(ax, curve.necking_strain, s_neck + 45, "necking", color=INK2,
          ha="center")
    ax.set_xlim(0, 0.6)
    ax.set_ylim(0, 1100)
    ax.legend(loc="lower right", frameon=False, fontsize=9, labelcolor=INK)
    ax.set_xlabel("Strain", color=INK2, fontsize=9)
    ax.set_ylabel("Stress (MPa)", color=INK2, fontsize=9)


def worst(fit) -> str:
    """Largest error of the predicted fracture strain over the tests."""
    return f"{np.max(np.abs(fit.errors)) * 100:.0f} %"


def gissmo_panel(ax, ex, *, compact: bool = False) -> None:
    tests, hc, jc = ex["tests"], ex["hc"], ex["jc"]
    if compact:
        style(ax, "GISSMO failure curve", "Fracture tests, two fitted models")
    else:
        style(ax, "Failure (GISSMO)",
              "Failure strain vs stress triaxiality, fitted to five fracture tests")
    x = np.linspace(-0.05, 2 / 3, 300)
    ax.plot([t.eta for t in tests], [t.fracture_strain for t in tests], "o",
            color=BLUE, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2,
            zorder=3, label="Fracture tests (path-average triaxiality)")
    ax.plot(x, hc(x), color=ORANGE, linewidth=2,
            label=f"Hosford-Coulomb: worst test {worst(hc)}")
    ax.plot(x, jc(x), color=AQUA, linewidth=2, linestyle=(0, (4, 2)),
            label=f"Johnson-Cook: worst test {worst(jc)}")
    ax.set_xlim(-0.05, 0.72)
    ax.set_ylim(0.25, 0.68)
    label(ax, 0.565, 0.345, "plane strain", color=INK2, ha="center")
    ax.legend(loc="lower left", frameon=False, fontsize=9 if not compact else 10,
              labelcolor=INK)
    ax.set_xlabel("Stress triaxiality", color=INK2, fontsize=9)
    ax.set_ylabel("Plastic strain to failure", color=INK2, fontsize=9)


def overview(hic, bncap, mat, gissmo) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.8), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    hic_panel(axes[0, 0], hic)
    ncap_panel(axes[0, 1], bncap)
    material_panel(axes[1, 0], mat)
    gissmo_panel(axes[1, 1], gissmo)
    fig.text(0.012, 0.012, "Synthetic data from the crashmetrics examples 01, 22, 27 "
             "and 29.", fontsize=8.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.03, 1, 1), h_pad=2.6, w_pad=2.0)
    fig.savefig(OUT / "overview.png", facecolor=SURFACE)
    plt.close(fig)


def social(gissmo) -> None:
    fig = plt.figure(figsize=(12.8, 6.4), dpi=100)
    fig.patch.set_facecolor(SURFACE)
    fig.text(0.05, 0.74, "crashmetrics", fontsize=50, fontweight="bold", color=INK)
    fig.text(0.05, 0.57, "Python for crash CAE engineers", fontsize=22, color=INK)
    fig.text(0.05, 0.36, "Euro NCAP and Bharat NCAP scores\n"
             "Dummy criteria: HIC, Nij, BrIC, VC ...\n"
             "LS-DYNA outputs, *MAT_024 and GISSMO cards",
             fontsize=15.5, color=INK2, linespacing=1.6)
    fig.text(0.05, 0.12, "pip install crashmetrics", fontsize=17, color=BLUE,
             family="monospace", fontweight="bold")
    fig.text(0.05, 0.05, "github.com/vsk1729/crashmetrics  ·  MIT licence",
             fontsize=12, color=MUTED)
    ax = fig.add_axes((0.57, 0.17, 0.39, 0.62))
    gissmo_panel(ax, gissmo, compact=True)
    fig.savefig(OUT / "social-preview.png", facecolor=SURFACE)
    plt.close(fig)


def mcp_data_label() -> None:
    """Which data stay on the computer and which go to the AI company."""
    fig = plt.figure(figsize=(12.8, 5.0), dpi=150)
    fig.patch.set_facecolor(SURFACE)
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, 128)
    ax.set_ylim(0, 50)
    ax.axis("off")

    def box(x, y, w, h, title, lines, edge, face="white", weight=1.6):
        ax.add_patch(matplotlib.patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0,rounding_size=1.2",
            linewidth=weight, edgecolor=edge, facecolor=face))
        ax.text(x + w / 2, y + h - 3.4, title, ha="center", va="center",
                fontsize=12.5, fontweight="bold", color=INK)
        ax.text(x + w / 2, (y + h - 6) / 2 + y / 2, "\n".join(lines), ha="center",
                va="center", fontsize=10.5, color=INK2, linespacing=1.5)

    def arrow(x0, x1, y, color):
        ax.annotate("", (x1, y), (x0, y), arrowprops={
            "arrowstyle": "-|>", "color": color, "linewidth": 2.2,
            "shrinkA": 0, "shrinkB": 0, "mutation_scale": 16})

    ax.add_patch(matplotlib.patches.FancyBboxPatch(
        (2, 4), 84, 42, boxstyle="round,pad=0,rounding_size=1.6", linewidth=1.4,
        edgecolor=MUTED, facecolor="#f3f2ee"))
    ax.text(4.5, 42.4, "YOUR COMPUTER", fontsize=13, fontweight="bold", color=INK2,
            va="center")
    box(5, 14, 20, 20, "Shared folder", ["decks, runs, tests", "",
                                         "the files stay here"], AQUA)
    box(33, 14, 22, 20, "crashmetrics", ["reads and calculates", "",
                                         "changes nothing"], BLUE)
    box(64, 14, 19, 20, "AI app", ["Claude Desktop,", "VS Code, Cursor ...", "",
                                   "you ask here"], INK2)
    box(103, 14, 22, 20, "AI server", ["of the AI company", "",
                                      "reads the answers", "and explains them"],
        RED, face="#fdf0ef", weight=2.4)
    arrow(25.6, 32.4, 24, MUTED)
    arrow(55.6, 63.4, 24, MUTED)
    arrow(83.8, 102.4, 26.5, RED)
    arrow(102.4, 83.8, 20.5, MUTED)
    ax.plot([89.5, 89.5], [4, 46], color=RED, linewidth=2, linestyle=(0, (4, 3)))
    ax.text(108.0, 42.2, "DATA GOES TO AI SERVER", ha="center", va="center",
            fontsize=13.5, fontweight="bold", color="white",
            bbox={"boxstyle": "round,pad=0.55", "facecolor": RED, "edgecolor": RED})
    ax.text(96.6, 31.4, "names, IDs,\nnumbers, curves", ha="center", va="center",
            fontsize=9.5, color=RED, linespacing=1.4)
    ax.text(96.6, 17.6, "explanation", ha="center", va="center", fontsize=9.5,
            color=INK2)
    ax.text(4.5, 7.6, "crashmetrics itself has no account, no telemetry and no server.",
            fontsize=10.5, color=INK2, va="center")
    fig.savefig(OUT / "mcp-data-label.png", facecolor=SURFACE)
    plt.close(fig)


def html_report() -> None:
    """The top of the sample report, a curve with the time cursor, and the
    curves over the crush."""
    from playwright.sync_api import sync_playwright

    sys.path.insert(0, str(ROOT / "tools"))
    from docs_hooks import sample_report

    with tempfile.TemporaryDirectory() as tmp, sync_playwright() as p:
        page_file = Path(tmp) / "report.html"
        page_file.write_text(sample_report(), encoding="utf-8")
        browser = p.chromium.launch(channel="chrome", args=["--no-sandbox"])
        page = browser.new_page(viewport={"width": 1400, "height": 1130})
        page.goto(page_file.as_uri())
        page.screenshot(path=OUT / "report.png")
        page.set_viewport_size({"width": 1400, "height": 860})
        plot = page.locator("#loadpaths .plot").first
        plot.evaluate("e => scrollTo(0, e.getBoundingClientRect().top + scrollY - 70)")
        page.wait_for_timeout(1200)  # the page scrolls smoothly
        box = plot.bounding_box()
        page.mouse.move(box["x"] + 0.412 * box["width"], box["y"] + 60)
        page.wait_for_timeout(300)
        page.screenshot(path=OUT / "report-clock.png")
        page.set_viewport_size({"width": 1400, "height": 700})
        plot = page.locator("#pulse .tracks").first
        plot.evaluate("e => scrollTo(0, e.getBoundingClientRect().top + scrollY - 370)")
        page.wait_for_timeout(1200)
        # A time from the keyboard: the dots show, and no tooltip hides a curve.
        plot.focus()
        for _ in range(17):
            page.keyboard.press("ArrowLeft")
        plot.evaluate("e => e.blur()")
        page.wait_for_timeout(300)
        page.screenshot(path=OUT / "report-crush.png")
        browser.close()
    from PIL import Image

    for name in ("report.png", "report-clock.png", "report-crush.png"):
        Image.open(OUT / name).convert("RGB").save(OUT / name, optimize=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["report"]:
        html_report()
        return
    mcp_data_label()
    if sys.argv[1:] == ["mcp"]:
        return
    hic = run_example("01_signals_hic.py")
    bncap = run_example("22_bncap_channels_scorecard.py")
    mat = run_example("27_mat024_card.py")
    gissmo = run_example("29_gissmo_failure.py")
    overview(hic, bncap, mat, gissmo)
    social(gissmo)
    print(f"Wrote {OUT / 'overview.png'} and {OUT / 'social-preview.png'}")


if __name__ == "__main__":
    main()
