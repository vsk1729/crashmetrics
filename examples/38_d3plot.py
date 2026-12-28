"""Example 38: d3plot files: failed elements, intrusion maps, strain hot spots.

1. A real run (LS-DYNA R14, a projectile through a plate, MIT licence, see
   tests/data/lsdyna/README.md): what is in the files, the reading checked,
   failed elements per part, plastic strain against the failure strain.
2. A toy footwell in a frontal crash with known answers: the intrusion map
   of the toe board relative to the rear floor, and why the reference
   matters.
3. Where the structure strains and fails: hot spots instead of lists of
   neighbouring elements.
4. A thicker toe board against the baseline, part by part.
5. Four toe board thicknesses as a table for machine learning.
"""

import gzip
from pathlib import Path

import numpy as np

from crashmetrics.d3plot import (
    compare_parts,
    comparison_table,
    hot_spot_table,
    hot_spots,
    intrusion_map,
    part_table,
    read_d3plot,
    run_features,
)
from crashmetrics.d3plot.synthetic import FootwellModel, write_footwell_run
from crashmetrics.features import feature_table

# --- 1. A real run --------------------------------------------------------------
packed = Path(__file__).resolve().parents[1] / "tests" / "data" / "lsdyna"
run = Path("runs/projectile")
run.mkdir(parents=True, exist_ok=True)
for p in (packed / "ansys_example_data" / "d3plot_projectile").glob("*.gz"):
    (run / p.stem).write_bytes(gzip.decompress(p.read_bytes()))

d3 = read_d3plot(run)                       # the folder, or run / "d3plot"
# The repository has the first and the last of its 16 states.
print(d3.summary())
for check in d3.verify():
    print(f"  {'ok' if check.passed else 'CHECK'}: {check.name}")
print(d3.failed_elements().table())
print(f"highest plastic strain still in the model: {np.nanmax(d3.plastic_strain()):.3f}"
      " (the material fails at 0.8)")
print()

# --- 2. Intrusion map -----------------------------------------------------------
base = read_d3plot(write_footwell_run("runs/footwell"))
toe = intrusion_map(base, "Toe board", reference_parts="Rear floor", direction="-x")
print(toe.summary())
print(toe.grid(rows=4, columns=5))
for point in toe.at({"footrest": (404, 350, 183), "tunnel": (352, 0, 93)}):
    print(f"{point.name}: {point.dynamic:.0f} mm at {point.time:.0f} ms, "
          f"{point.static:.0f} mm at the end")
print(f"area above 50 mm: {toe.area_above(50) / 100:.0f} cm2 of "
      f"{toe.areas.sum() / 100:.0f} cm2")
print("written:", toe.to_svg("runs/toe_board.svg").as_posix())
ground = intrusion_map(base, "Toe board", direction="-x").at({"footrest": 120120})[0]
print(f"without a reference the footrest node reads {ground.static:.0f} mm: "
      "that is the vehicle's motion")
print()

# --- 3. Hot spots ---------------------------------------------------------------
print(hot_spot_table(hot_spots(base, threshold=0.1, kinds="shell")))
print(base.failed_elements().table())
print()

# --- 4. Two runs ----------------------------------------------------------------
thick = read_d3plot(write_footwell_run("runs/thick", "thicker_toe_board"))
a, b = (part_table(d, reference_parts="Rear floor") for d in (base, thick))
print(comparison_table(compare_parts(a, b)))
print()

# --- 5. Many runs as a table ----------------------------------------------------
paths, design = {}, {}
for t in (1.0, 1.2, 1.4, 1.6):
    name = f"toe_{t}"
    paths[name] = write_footwell_run(f"runs/{name}", FootwellModel(name, t))
    design[name] = {"thickness": t}


def features(path):
    d = read_d3plot(path)
    m = intrusion_map(d, "Toe board", reference_parts="Rear floor", direction="-x")
    return {"intrusion": m.peak.dynamic, **run_features(d, parts=["Toe board", 150])}


rows = feature_table(paths, features, params=design)
columns = ("thickness", "intrusion", "120.plastic_strain", "120.thinning", "150.failed")
print("run      " + "  ".join(columns))
for row in rows:
    cells = (f"{row[c]:.3g}".ljust(len(c)) for c in columns)
    print(f"{row['run']}  {'  '.join(cells)}".rstrip())
