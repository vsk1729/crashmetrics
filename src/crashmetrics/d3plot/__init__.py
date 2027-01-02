"""LS-DYNA d3plot files: what the whole model did, at every output time.

nodout, matsum and binout hold histories of chosen nodes, parts and
sections. d3plot holds every node and element, at 20 to 100 output times:
where the structure intruded, strained and tore.

```python
from crashmetrics.d3plot import (
    hot_spots, intrusion_map, part_gap, read_d3plot, section_force)

d3 = read_d3plot("run/d3plot")            # finds d3plot01, d3plot02 ...
print(d3.summary())                        # size, parts, what is stored
d3.displacement(state=-1)                  # all nodes, last state
d3.max_plastic_strain(by="part")           # worst element of every part
d3.failed_elements().by_part()             # deleted elements and when
hot_spots(d3, threshold=0.2)               # places with high strain
intrusion_map(d3, "Toe board*", reference_parts="Rear floor*", direction="-x")
section_force(d3, "Front rail LH", at=-600, normal="x")      # cut it after the run
part_gap(d3, "Engine", "Toe board*")       # closest distance over time
```

1. **Read** (`read_d3plot`): geometry, parts with titles, times;
   displacements, velocities and accelerations of any node or part; stress,
   plastic strain, strain, thickness and history variables of solids,
   shells, thick shells and beams; deleted elements; energies per part.
   Nothing but the geometry is kept in memory.
2. **Failure and peaks** (`D3plot.failed_elements`, `D3plot.peaks`,
   `D3plot.max_plastic_strain`): which elements, in which part, when.
3. **Maps** (`intrusion_map`): intrusion of every node of the toe board,
   dash or door relative to the vehicle, as a table, CSV or SVG picture;
   `intrusion_history` for chosen nodes over time.
4. **Hot spots** (`hot_spots`): one entry per place instead of a list of
   neighbouring elements.
5. **Section forces** (`section_force`): force and moment through any plane,
   also where no cross-section was defined before the run;
   `section_output` gives them to `crashmetrics.loadpath`.
6. **Gaps** (`part_gap`): the closest distance between parts over time,
   surface to surface, with the place and the first contact.
7. **Runs side by side** (`part_table`, `compare_parts`) and **machine
   learning** (`run_features` for one row per run, `write_npz` for the
   fields on the mesh). `write_vtu` for ParaView.
8. **Pictures** (`write_picture`): the deformed model as a PNG file, plastic
   strain in colour, from any side; no graphics card and no post-processor.
9. **Checks** (`D3plot.verify`): the reading checked against quantities the
   file holds twice, on your own file.

The reader was written from the public format description of LS-DYNA's
publisher ("LS-DYNA Database Binary Output Files", April 2020 and January
2023) and checked on public files; no code of other d3plot readers was used
or read. It refuses files it does not know instead of guessing. Not read: compressed
(FEMZIP) and HDF5 files, the values of SPH and airbag particles and of the
fluid, thermal and other solvers (they are skipped, the rest is read).
"""

from crashmetrics.d3plot._layout import UnsupportedD3plot
from crashmetrics.d3plot.analysis import (
    HotSpot,
    IntrusionMap,
    IntrusionPoint,
    PartChange,
    PartResult,
    PartTable,
    compare_parts,
    comparison_table,
    hot_spot_table,
    hot_spots,
    intrusion_history,
    intrusion_map,
    part_table,
    run_features,
)
from crashmetrics.d3plot.command import main
from crashmetrics.d3plot.export import write_npz, write_vtu
from crashmetrics.d3plot.gaps import PartGap, part_gap
from crashmetrics.d3plot.picture import write_picture
from crashmetrics.d3plot.reader import (
    BEAM_FORCES,
    D3plot,
    find_d3plot,
    read_d3plot,
)
from crashmetrics.d3plot.results import (
    D3Check,
    D3Elements,
    D3Part,
    ElementPeaks,
    FailedElements,
    PartFailure,
    PartPeak,
)
from crashmetrics.d3plot.sections import (
    SectionCut,
    section_force,
    section_output,
)
from crashmetrics.d3plot.writer import D3State, write_d3plot

__all__ = [
    "BEAM_FORCES",
    "D3Check",
    "D3Elements",
    "D3Part",
    "D3State",
    "D3plot",
    "ElementPeaks",
    "FailedElements",
    "HotSpot",
    "IntrusionMap",
    "IntrusionPoint",
    "PartChange",
    "PartFailure",
    "PartGap",
    "PartPeak",
    "PartResult",
    "PartTable",
    "SectionCut",
    "UnsupportedD3plot",
    "compare_parts",
    "comparison_table",
    "find_d3plot",
    "hot_spot_table",
    "hot_spots",
    "intrusion_history",
    "intrusion_map",
    "main",
    "part_gap",
    "part_table",
    "read_d3plot",
    "run_features",
    "section_force",
    "section_output",
    "write_d3plot",
    "write_npz",
    "write_picture",
    "write_vtu",
]
