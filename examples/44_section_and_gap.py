"""Example 44: section forces and gaps from a d3plot, after the run.

1. Cut a front rail of the made-up car where nobody planned a section, and
   compare the force with the secforc of the same run.
2. Cut all load paths at one place and see who carries the load.
3. The engine and the toe board: how near do they come, and when do they touch?
4. Which part comes near the engine first?
5. A real LS-DYNA R14 run (Ansys example data, MIT licence, see
   tests/data/lsdyna/README.md): the force inside a projectile that hits a
   plate, and its gap to the plate before and after.
"""

import gzip
import tempfile
from pathlib import Path

import numpy as np

from crashmetrics.d3plot import part_gap, read_d3plot, section_force, section_output
from crashmetrics.d3plot.car import write_car_run
from crashmetrics.loadpath import CrashRun, load_split, section_forces
from crashmetrics.synthetic import frontal_model, simulate

work = Path(tempfile.mkdtemp())

print("1. Cut a rail after the run")
run = simulate(frontal_model("baseline"))
car = read_d3plot(write_car_run(work / "car", run, states=51))
rail = section_force(car, "Front rail LH", at=-600, normal="x")
print(rail.summary())
print(rail.table(8))
told = run.section_output(car.time)
column = list(told.names.values()).index("Front rail LH")
apart = np.abs(rail.force[:, 0] - told.data["x_force"][:, column]).max()
print(f"Largest difference from the run's own secforc: {apart:.4f} kN")
fine = np.abs(run.section_output().data["x_force"][:, column]).max()
print(f"Peak in the secforc at all its times: {fine:.1f} kN, "
      f"in the d3plot: {abs(rail.peak[0]):.1f} kN")

print("\n2. Who carries the load at x = -350?")
paths = {"Upper rails": "Upper rail *", "Front rails": "Front rail *",
         "Subframe": "Subframe extension *"}
cuts = [section_force(car, parts, at=-350, normal="x", name=name)
        for name, parts in paths.items()]
crash = CrashRun("from the d3plot", sections=section_output(cuts))
split = load_split(section_forces(crash), {"upper": 1, "middle": 2, "lower": 3})
print(split.summary())

print("\n3. Engine and toe board")
gap = part_gap(car, "Engine", "Toe board")         # gap.summary() names the place too
smallest, when = gap.minimum
print(f"Gap {gap.initial:.1f} mm at the start, {smallest:.1f} mm at {when:g} ms")
print(f"First contact seen at {gap.first_contact:g} ms, "
      f"nearer than 20 mm from {gap.time_below(20):.1f} ms on")
for k in range(0, len(gap.time), 5):
    print(f"  {gap.time[k]:3.0f} ms {gap.gap[k]:6.1f} mm")

print("\n4. Which part comes near the engine first?")
every = part_gap(car, "Engine")
last = None
for time, distance, part in zip(every.time, every.gap, every.part_b, strict=True):
    if part != last:
        print(f"  from {time:g} ms: {part} {every.part_names[part]}, {distance:.1f} mm")
        last = part

print("\n5. A real run: projectile through a plate")
packed = Path(__file__).resolve().parents[1] / "tests" / "data" / "lsdyna"
packed = packed / "ansys_example_data" / "d3plot_projectile"
real = work / "projectile"
real.mkdir()
for p in packed.rglob("*.gz"):
    (real / p.stem).write_bytes(gzip.decompress(p.read_bytes()))
impact = read_d3plot(real)
flight = impact.velocity(0, parts="Projectile").mean(axis=0)
# The repository has three of its 16 states: cm, microseconds, 1e7 N.
print(section_force(impact, "Projectile", normal=flight).table())
gap = part_gap(impact, "Projectile", "Plate")
for time, distance, touch in zip(gap.time, gap.gap, gap.touching, strict=True):
    print(f"{time:.0f} microseconds: {'contact' if touch else f'{distance:.4f} cm'}")
