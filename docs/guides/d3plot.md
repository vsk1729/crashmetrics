# LS-DYNA d3plot: intrusion, strain and failure

Module: `crashmetrics.d3plot` (NumPy only). Command: `crashmetrics-d3plot`.

nodout, matsum and binout hold histories of the nodes, parts and
sections you chose before the run. d3plot holds **every node and
element**, at 20 to 100 output times. It answers the questions you did
not plan for:

| Question | Use |
| --- | --- |
| How far did the toe board, dash or door come in, and where? | `intrusion_map` |
| Where does the structure strain most? | `hot_spots`, `D3plot.max_plastic_strain` |
| Which elements failed, in which part, and when? | `D3plot.failed_elements` |
| What force goes through a place where no section was planned? | [`section_force`](section-force.md) |
| How near do the engine and the toe board come, and when? | [`part_gap`](part-gap.md) |
| What did every part do? What changed between two designs? | `part_table`, `compare_parts` |
| What can a machine learning model learn from? | `run_features` (one row per run), `write_npz` (fields on the mesh) |
| How do I look at it without LS-PrePost? | `write_picture` (PNG), `write_vtu` for ParaView, `IntrusionMap.to_svg` for a report |
| Can I have all of it in one page? | [`crashmetrics-report`](html-report.md) |

For HIC, pulses and planned section forces stay with
[nodout](lsdyna-ascii.md) and [binout](binout.md): d3plot has far too few
output times for them.

## Step 1: open a run

```python
from crashmetrics.d3plot import read_d3plot

d3 = read_d3plot("runs/loop12/d3plot")     # or the run folder
print(d3.summary())                         # size, parts, what is stored, notes
```

Give the root file (`d3plot`). Its numbered files (`d3plot01`,
`d3plot02` ...) are found beside it. Opening is quick: only the header
and the times are read, and every later call reads just what it needs.

`d3.notes` (also at the end of the summary) says what is unusual: files
missing from the run, a state cut off when the run stopped, a restart
that replaces earlier states.

!!! tip "Check the reading on your own file"
    What a d3plot holds, and where, depends on the output options of the
    run. `d3.verify()` checks the reading against quantities the file
    holds twice:

    ```python
    for c in d3.verify():
        print(c.passed, c.name, c.detail)
    ```

    The strongest one multiplies the energy density of every shell by its
    area and thickness, sums it per part and compares it with the part's
    energy that the solver wrote. That only fits when element data,
    thicknesses, nodes and part numbers are all read from the right
    places. Run it once per output setting you use;
    `crashmetrics-d3plot` prints it too.

States count from 0, and `-1` is the last one (LS-PrePost counts from 1:
its state 5 is state 4 here). `d3.time` has the times,
`d3.nearest_state(60)` the state closest to 60. Values are in the units
of the model.

## Step 2: parts, nodes and motion

Parts are chosen by ID or by title pattern everywhere:

```python
d3.parts[120].name, d3.parts[120].elements       # 'Toe board', {'shell': 240}
d3.select_parts("*rail*")                         # part IDs

d3.displacement(state=-1)                         # (nodes, 3), order of d3.node_ids
d3.displacement(state=-1, parts="Toe board")      # order of d3.part_nodes("Toe board")
d3.coordinates(state=5, nodes=[120120, 120121])   # by node ID, order as given
d3.node_history(120120)                           # (states, 3) for one node
d3.node_output([120120, 120121])                  # like read_nodout, with few times
```

`node_history` gives what [`intrusion`](intrusion.md) and
`node_distance` take, for any node, also those that are not in nodout.

## Step 3: intrusion map

```python
from crashmetrics.d3plot import intrusion_map

m = intrusion_map(d3, "Toe board*", reference_parts="Rear floor*", direction="-x")
print(m.summary())                        # largest dynamic and static, where
print(m.grid(rows=4, columns=5))          # largest value per zone
m.at({"footrest": (404, 350, 183)})       # named measuring points
m.area_above(100)                         # area with 100 mm or more
m.to_csv("toe_board.csv")
m.to_svg("toe_board.svg", bands=(50, 100, 150))
```

![Intrusion map of the toy toe board: 140 mm at the driver's footrest, a second smaller area at the tunnel](../assets/toe_board.svg)

- **The reference decides the answer.** The motion of the reference
  parts (translation and rotation, best rigid fit) is taken out, as in
  [`intrusion`](intrusion.md). Choose parts that stay undeformed: rear
  floor, rear seat cross member, sills behind the B-pillar.
  `m.reference_error` says how rigidly they moved. In the example below,
  the footrest node reads 140 mm with a reference and -444 mm without.
- **Direction** in the initial axes: with x forward, rearward is `"-x"`;
  if your model's x points rearward, use `"x"`. Without a direction the
  map shows the resultant.
- **Dynamic** is the largest value at the output times. A peak between
  two of them is not in the file; more output times bring it closer.
  **Static** is the last state.
- **Failed elements:** nodes whose elements have all failed fly off
  freely. They are left out from then on, so they do not fake an
  intrusion.

How the largest intrusion grew, for a chart:

```python
from crashmetrics.d3plot import intrusion_history

time, moved = intrusion_history(d3, m.peak.node_id, reference_parts="Rear floor*",
                                direction="-x")
```

## Step 4: failed elements

```python
f = d3.failed_elements()                  # or failed_elements("Front rail*")
print(f.table())                          # per part: number, share, first and last time
f.to_csv("failed.csv")                    # every element
```

An element failed between two output times: after `time_before` and at or
before `time`. The table of deleted elements is written by default; if a
file has none, `failed_elements` says so instead of reporting zero.

## Step 5: plastic strain and hot spots

```python
from crashmetrics.d3plot import hot_spot_table, hot_spots

d3.max_plastic_strain(by="part")          # worst element of every part, any time
peaks = d3.peaks("plastic_strain")        # highest value of every element
spots = hot_spots(d3, threshold=0.2)      # one entry per place
print(hot_spot_table(spots))
```

A list of the ten highest elements is usually ten neighbours.
`hot_spots` groups the elements above the threshold that touch each
other and gives one row per place: the worst element, its position, when
the strain got there, how many elements it covers and how many failed.
Elements that failed count with the highest value they had before.

In a vehicle, foams and the barrier have the highest strains. Look at
the shells only (`kinds="shell"`), or leave parts out:

```python
soft = d3.select_parts(["*foam*", "*barrier*"])
hot_spots(d3, threshold=0.2, parts=[p for p in d3.parts if p not in soft])
```

`d3.values(quantity, kind, state, parts, point)` gives any quantity in
one state, one value per element, in the order of `d3.elements(kind,
parts)`. `d3.quantities("shell")` lists what your file has:

| Quantity | Meaning |
| --- | --- |
| `plastic_strain` | Effective plastic strain. Some materials write another variable in its place (composites, some foams): check the material's page. Parts where it is 1 in every element at the start (composites: 1 is intact) are left out of peaks, hot spots and part tables, with a note |
| `von_mises`, `pressure`, `triaxiality`, `max_principal_stress`, `min_principal_stress`, `max_shear_stress` | From the stress tensor at each point |
| `max_principal_strain`, `min_principal_strain` | From the strain tensors, if the run wrote them |
| `thickness`, `thinning` | Shell thickness; thinning in % of the first state |
| `energy_density`, `energy` | Internal energy of a shell per volume, and in total; per volume also for beams and thick shells if written |
| `history_1`, `history_2` ... | The material's history variables (for example GISSMO damage) |
| `axial_force`, `shear_s`, `shear_t`, `moment_s`, `moment_t`, `torsion`, `shear_force`, `bending_moment` | Beams |

`d3.stress()` and `d3.strain()` give the tensors, `d3.element_history()`
one element over time, `d3.element_data()` the raw words.

!!! note "Which layer of a shell?"
    The solver writes only some of the integration points it computes.
    With the default (`MAXINT 3`) these are the mid surface and the
    innermost and outermost points; outer is the side of the shell
    normal. `point="max"` (the default here) takes the highest,
    `"mid"`, `"inner"`, `"outer"` or a number one of them, `"mean"` the
    average, `"all"` every one. With another `MAXINT` the points are the
    first ones in the solver's own order, so they are numbered: in two
    public runs with `MAXINT 5`, 1 is the middle and 2 to 5 go from bottom
    to top. Four points in the plane come one after the other, each with
    all its layers. The
    integration points lie inside the sheet: the strain at the surface
    of a bent sheet is higher.

## Step 6: every part, two runs, many runs

```python
from crashmetrics.d3plot import compare_parts, comparison_table, part_table, run_features

a = part_table("runs/base", reference_parts="Rear floor*")
b = part_table("runs/loop12", reference_parts="Rear floor*")
print(a.table())                                    # strain, failure, thinning, energy ...
print(comparison_table(compare_parts(a, b)))        # largest change first
compare_parts(a, b, sort="displacement")            # or "failed", "internal_energy" ...
```

Parts are matched by ID, so the two meshes may differ.

For machine learning there are two levels:

```python
from crashmetrics.features import feature_table

rows = feature_table(runs, run_features, params=design)   # one row per run
```

`run_features` gives eight numbers per part (`120.plastic_strain`,
`120.failed`, `120.displacement` ...). They sit next to the
[signal features](ml-features.md) and the design parameters.

```python
from crashmetrics.d3plot import write_npz

write_npz(d3, "loop12.npz", ("plastic_strain", "thickness"), parts=["Toe board*"])
```

`write_npz` writes the fields themselves for models that learn on the
mesh: initial coordinates, displacements at every state, connectivity,
part IDs, element values and which elements are alive.

## Pictures of the deformed model

```python
from crashmetrics.d3plot import write_picture

write_picture(d3, "loop12.png")                                  # last state
write_picture(d3, "side.png", view="side", state=d3.nearest_state(40))
write_picture(d3, "rails.png", parts=["*rail*", "Crash box*"], view="top")
```

No post-processor and no graphics card is needed, so this also runs on a
server, in a loop over every run. Surfaces are grey, plastic strain from
5 % is coloured in bands (`bands=`), and the outlines of the parts are
drawn as lines; the background is transparent.

- `view`: `"iso"`, `"side"` and `"top"` show the vehicle driving to the
  right, `"front"` towards you (the direction comes from the velocities in
  the first state); `"y"`, `"-y"` ... look from that side of the model.
- `hide=["*barrier*"]` leaves parts out, `quantity=` colours another
  element value, `quantity=None` none.
- Beams are not drawn, and deleted elements are gone.

One picture of a model with 2.4 million shells takes about 4 s.

## ParaView

```python
from crashmetrics.d3plot import write_vtu

write_vtu(d3, "last.vtu", quantities=("plastic_strain", "thinning"))
write_vtu(d3, "run.vtu", states=None)        # all states: open run.pvd
```

ParaView is free. The files have the deformed mesh, displacements, part
and element IDs and the quantities; deleted elements are left out.

## Command line

```bash
crashmetrics-d3plot runs/loop12 --info                    # contents and checks
crashmetrics-d3plot runs/loop12 --reference "Rear floor*" --csv tables
crashmetrics-d3plot runs/loop12 --reference "Rear floor*" \
    --map "Toe board*" --direction -x --svg toe_board.svg # intrusion map
crashmetrics-d3plot runs/loop12 --baseline runs/base      # what changed
crashmetrics-d3plot runs/loop12 --picture loop12.png --view side
crashmetrics-d3plot runs/loop12 --info --section "Front rail LH" --at -600 --normal x
crashmetrics-d3plot runs/loop12 --info --gap Engine "Toe board*"   # closest distance
```

It prints the summary, the checks of the reading, the table per part and
the hot spots, and with `--map` and `--baseline` the intrusion map and
the comparison. `--section` adds the [force through a plane](section-force.md)
and `--gap` the [closest distance between parts](part-gap.md); with `--info`
the tables per part are left out. `--parts` and `--exclude` choose the parts of the tables
(`--exclude "*foam*" "*barrier*"`), `--threshold` sets the plastic
strain that counts as high, and `--every 5` reads only every fifth state
of a very large run. `--csv` writes `parts.csv`, `plastic_strain.csv`,
`failed_elements.csv`, `intrusion.csv`, `section.csv` and `gap.csv`, `--picture` a picture of the
last state (`--view` turns it), `--vtu` the last state for ParaView. The exit code is 0, or 1 if a check of the reading failed, or
2 if the file could not be read or an option was wrong.

## What the run must write

| You want | Keyword | Setting |
| --- | --- | --- |
| Output times | `*DATABASE_BINARY_D3PLOT` | DT for 20 to 100 states over the crash |
| Principal strains, comparison with strain gauges | `*DATABASE_EXTENT_BINARY` | STRFLG 1 |
| History variables (GISSMO damage) | `*DATABASE_EXTENT_BINARY` | NEIPS (shells), NEIPH (solids) |
| Smaller files | `*DATABASE_EXTENT_BINARY` | DCOMP 2 leaves out the rigid shells, 3 the velocities and accelerations, 4 both; 5 and 6 are not read |

`output_requirements(deck, ["d3plot"])` checks a
[keyword deck](keyword-decks.md#4-load-case-and-outputs) for this before
the run.

## Complete example

```python
--8<-- "examples/38_d3plot.py"
```

Output:

```text
--8<-- "examples/expected/38_d3plot.txt"
```

The toy footwell (`crashmetrics.d3plot.synthetic`) is prescribed, not
solved: every displacement, strain and failure follows a formula, so the
tests can compare each analysis with the right answer.

## What it does not read

It refuses what it does not know, with a message, instead of guessing:

- compressed files (FEMZIP): unpack them first; HDF5 d3plots;
- d3plots without the nodes of rigid bodies (DCOMP 5 and 6), or with
  all nodes of higher-order elements (QUADR, CUBIC);
- other databases (d3eigv, d3thdt, intfor ...); d3part and d3drlf have
  the same layout and are read.

It skips, and reads the rest of the file: values of SPH and airbag
particles, rigid roads, thermal solid data, and the data of other
solvers (ICFD, EM).

## Large models

States are read in pieces, so memory stays small. For a generated run
with one million shells and eight states (1.3 GB in 25 files), the peaks
of all elements took less than 1 s and the part table 2 s, with 0.5 GB
of memory at most, on a two-core machine with the files on its own disk.
Over a network, the transfer of the files decides. `states=` and
`parts=` limit the work.

## The file layout

The reader was written from the format description that LS-DYNA's
publisher makes public (*LS-DYNA Database Binary Output Files*, [April
2020](https://ftp.lstc.com/anonymous/outgoing/lsprepost/d3plot_database_manual/ls-dyna_database_Apr2020.pdf)
and [January
2023](https://ftp.lstc.com/anonymous/outgoing/lsprepost/d3plot_database_manual/ls-dyna_database_Jan2023.pdf))
and checked on public files. No code of other d3plot readers was used or
read. The files showed some things the description does not say, or says
differently:

| Topic | Found in real files |
| --- | --- |
| Part titles | Files from R12 on number them by the position of the part in the model, files up to R10 by part ID. Matching a new file by ID can give parts the wrong names |
| End of the data | A shorter run written over a longer one leaves old states behind the end marker. They are not part of the run |
| Deletion table | Only 0 means deleted. In composites the other values are not the part's number |
| Total energy | The global total is kinetic plus internal energy only, not glstat's total |
| Beam integration points | Axial stress first (R10), not third; resultant beams (ELFORM 2, 13) hold their end moments there instead, by the solver's release notes. The reader tests every file and gives no plastic strain for beams if the values do not fit |
| 2D elements | Their energy is per unit of depth, not per volume times thickness |
| Residual forces | Behind the accelerations |
| Layers of a shell (MAXINT 5) | The middle one first, then from bottom to top (R9.2, R9.3.1); with four points in the plane, all layers of one point come before the next point |
| Moment resultants of shells | Minus the integral of stress times height |
| Axes of the shell resultants | The first axis follows side 1-2, or, with INN 2 or 4, both axes have the same angle to the lines through the middles of opposite sides |

Large models are split: when a state is longer than one file, it goes on
in the next. The [protocol notes](../protocol-notes.md#ls-dyna-d3plot)
list every choice.

`write_d3plot` writes this layout. It is used for the toy run and the
tests; whether LS-PrePost opens its files has not been checked.

## Tested with

- **A ball on a beam grid (LS-DYNA R10, MIT licence, in the
  repository).** Six displacements (three nodes, two states) equal the
  values LS-PrePost gives, published by the
  [LS-PrePost-MCP](https://github.com/lwz20210407/LS-PrePost-MCP)
  project, to all printed digits. The last state is in the test suite.
- **A projectile through a plate (LS-DYNA R14, double precision, MIT
  licence, in the repository).** 614 elements fail. No element that is
  left has passed the material's failure strain of 0.8, no von Mises
  stress is above the yield stress (the plate reaches it exactly), and
  the elements with the highest triaxiality are those that LS-PrePost-MCP
  recorded with another reader.
- **A bolted joint (LS-DYNA R12, 102 states; checked locally).** The
  histories agree with the binout of the same run: displacements within
  0.0022 of 3.9 mm, part energies within 0.06 of 29.6 J, the bolt's axial
  force within 0.01 of 28.8 kN. The differences come from interpolating
  between the output times. The largest displacement (4.02621 at node 101316) and the
  smallest thickness (0.877755 at shell 200018) equal LS-PrePost's
  published values. The shells' energies add up to the parts' to seven
  digits.
- **A crushed hat section (LS-DYNA R9.3.1; checked locally).** The strain
  tensors follow the strains computed from the nodes' motion, and inner
  and outer are on the right sides.
- **Thirteen more public runs** (LS-DYNA R7.1 to R14 and a development
  version of 2024, single and double precision, up to 10 000 nodes;
  checked locally): every check of `verify()` passes.
- **VTU files** read back with VTK 9.7 and meshio: same cells,
  coordinates, areas and values.
- **Files built word by word** from the format description for every
  output option, among them those no public file has: rigid shells left
  out, airbag particles, 8-byte IDs, states split over files.

Not checked on a real file, because none was found: full-vehicle models,
versions after R14 (except the development version above), rigid shells
left out (DCOMP 2 and 4), thick shells, airbag particles, states split
over files, displacements in place of coordinates. The built files cover
these options as the description gives them. Run `d3.verify()` on yours.
