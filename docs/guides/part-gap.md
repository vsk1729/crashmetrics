# Gap between parts: how near do they come?

Module: `crashmetrics.d3plot` (NumPy only). Command:
`crashmetrics-d3plot --gap`. It works offline and sends nothing.

How near does the engine come to the toe board? When does the sill reach the
battery? `part_gap` gives the closest distance between parts at every output
time, with the place and the first contact.

```bash
crashmetrics-d3plot runs/loop12 --info --gap Engine "Toe board*"
```

```python
from crashmetrics.d3plot import part_gap, read_d3plot

d3 = read_d3plot("runs/loop12")
gap = part_gap(d3, "Battery case", ["Sill inner LH", "Sill reinforcement LH"])
print(gap.summary())
print(gap.table())
gap.minimum               # (smallest gap, its time)
gap.first_contact         # time, or None
gap.time_below(10)        # when the gap falls to 10 mm
gap.to_csv("gap.csv")
```

## An answer

The engine and the toe board of the made-up car (mm, ms):

```text
Engine to Toe board: gap 111.2 at the start, smallest 0 at 44
  first seen touching at 44
  nearest then: solid 2400064 (part 240 Engine) and shell 2200299 (part 220 Toe board), at (-584.63, -310, 733.27)
  51 output times, one every 2: what happens between them is not seen
```

## Which part comes near first?

Leave the second side out. Then all other parts count, except those that are
joined to the first side or touch it at the start; these are named in a note.

```python
print(part_gap(d3, "Engine").summary())
```

```text
  nearest part over time: 152 Subframe from 0, 220 Toe board from 16
```

Do this for the battery case, the fuel tank or a high-voltage cable, and the
parts that need a closer look come out by themselves.

## What is measured

- **Surface to surface**, not node to node: faces, edges and corners. Two
  sheets whose edges cross are near although their nodes are far apart.
- **Half the shell thickness** is taken off on both sides, as the file gives it
  at each time. `thickness=False` measures between the middle surfaces.
- Solids count with their outside. Beams count as lines without thickness.
- Deleted elements are gone, so the gap can grow when a part tears.
- **The place**: if several places are equally near, as along two parallel edges,
  one of them is named. While parts touch, it is one of the places of contact.

**Touching** means: the gap is at most a tenth of both half thicknesses. A
contact lets sheets come a little too near, or keeps them a little apart.
`touch=0.5` sets another limit, in model units.

## What it cannot see

- **Contact between two output times.** With 51 states over 100 ms, 2 ms pass
  between them. At 10 m/s that is 20 mm.
- **Rigid shells have no thickness in the file.** A note says so; give it with
  `thickness={240: 3.0}`.
- **How deep two parts go into each other.** The gap is then 0.
- **Rigid walls**: they are not in the file.
- Parts with common nodes have no gap. They give an error that names them.

## Large models

Only pairs that can be the nearest are measured. Two sheets of one million
shells each, side by side, take about 9 s per output time; two parts of 10 000
shells each about 0.1 s. `--every 5` or `states=` reads fewer times.

## Example

[`examples/44_section_and_gap.py`](https://github.com/vsk1729/crashmetrics/blob/main/examples/44_section_and_gap.py)
(parts 3 to 5); its whole output is in
[Section force from a d3plot](section-force.md#example).

## Tested with

- **Every pair of triangles** of 460 random pairs of surfaces (60 of them in the
  test suite): the same smallest distance to ten digits.
- **Blocks, sheets, wedges and beams** at known distances.
- **The projectile and the plate (LS-DYNA R14, in the repository).** The gap is
  0.0033 cm before the impact, and they are apart again after it.
- **Six more public runs, checked locally:** a ball and a plate, a ball and a
  beam grid, a bolted joint, a hat section and its supports, two small models.
- **Not compared with another post-processor.**
