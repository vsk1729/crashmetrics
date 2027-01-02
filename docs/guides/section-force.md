# Section force from a d3plot: cut after the run

Module: `crashmetrics.d3plot` (NumPy only). Command:
`crashmetrics-d3plot --section`. It works offline and sends nothing.

A section force needs `*DATABASE_CROSS_SECTION` in the deck **before** the
run. If nobody thought of that place, the run has to be repeated.
`section_force` cuts the model after the run instead: any parts, any plane.

```bash
crashmetrics-d3plot runs/loop12 --info --section "Front rail LH" --at -600 --normal x
```

```python
from crashmetrics.d3plot import read_d3plot, section_force

d3 = read_d3plot("runs/loop12")
cut = section_force(d3, "Front rail LH", at=-600, normal="x")
print(cut.summary())
print(cut.table())
cut.normal_force          # tension positive, compression negative
cut.force, cut.moment     # global axes, one row per output time
cut.to_csv("rail.csv")
```

## An answer

The left front rail of the made-up car (kN, ms, mm):

```text
Front rail LH: cut at (-600, 450, 480), normal (1, 0, 0), 16 shells, area 684
  largest normal force 259.6 (compression) at 42; largest total force 260.1
  51 output times, one every 2: a peak between them is not seen
  from the force resultants of the shells
```

!!! warning "The d3plot knows only its output times"
    The secforc of the same run has a peak of 274.3 kN between two of these
    times: 51 states miss 5 % of it. Use a d3plot cut to **compare** places
    and designs, and a planned section for the number in the report.

## Where to cut

| Argument | Meaning |
| --- | --- |
| `parts` | **Every part that carries the load there**: inner, outer, reinforcement. IDs or title patterns |
| `at` | A position along the normal (`-600` with `normal="x"` is the plane x = -600), or a point (x, y, z). In the undeformed model. Default: the middle of the parts |
| `normal` | `"x"`, `"-y"` ... or a vector. Default: the longest direction of the parts |
| `thickness` | `{part: value}` for files without shell thickness (ENGFLG 2) |
| `layers` | Points through the thickness (NIP), only for files without force resultants |

The cut is made in the undeformed model and then moves with the material: the
same elements are followed while they fold. Deleted elements carry nothing and
are counted.

**Sign:** the force is what the side in front of the plane does to the side
behind it. Tension is positive along the normal and compression negative, for
both directions of the normal.

## Who carries the load?

Cut every load path at the same place and give the sections to the
[load path tools](load-paths.md):

```python
from crashmetrics.d3plot import section_output
from crashmetrics.loadpath import CrashRun, load_split, section_forces

cuts = [section_force(d3, p, at=-350, normal="x")
        for p in ("Upper rail *", "Front rail *", "Subframe extension *")]
run = CrashRun("loop12", sections=section_output(cuts))    # unit_system="mm-s-t"?
print(load_split(section_forces(run), {"upper": 1, "middle": 2, "lower": 3}).summary())
```

```text
Load split, from the d3plot:
  upper       16.3 %  impulse 4156 kN ms, peak 107.7 kN
  middle      60.0 %  impulse 15290 kN ms, peak 519.2 kN
  lower       23.7 %  impulse 6050 kN ms, peak 175.6 kN
```

## How it is calculated

As the solver does for a cross-section: the nodal forces of the cut elements
are added up on one side of the plane.

| Element | From |
| --- | --- |
| Solids, thick shells | Mean stress × gradient of the shape functions × volume; with eight points per solid (NINTSLD 8) from all of them |
| Shells | The force and moment resultants in the file |
| Shells without resultants (RLTFLG 2) | The stresses, added up through the thickness: force and bending moment |
| Beams | Axial and shear forces |

The moment is about the middle of the section.

Two things are not in the description of the file, so the code finds them in
the file itself:

- **The axes of the resultants.** They depend on INN in `*CONTROL_ACCURACY`.
  The membrane forces and bending moments of shells from the whole model are
  compared with their stresses in both kinds of axes, and the kind that fits is
  used for every cut. If the cut shells do not fit their stresses, the stresses
  are used, and the result says `CHECK`.
- **The order of the layers.** With MAXINT 5, public runs hold the middle layer
  first and then the others from bottom to top. Bent elements show which order
  is right.

## What it cannot see

- **Peaks between the output times** (see above).
- **Hourglass and viscous forces.** They are not in the file.
- **Rigid parts, nodal rigid bodies and contacts.** A load that crosses the
  plane through one of them is missing. A cut through a rigid part says so.
- **The bending moment of beams**, and how far a beam has turned about its own
  axis, so the direction of its shear force is approximate after large
  rotations.
- **Bending inside one solid**, if the file has only its mean stress. With two
  solids over the height the moment was about a quarter too small, and 14 %
  too large with eight points in a run whose element type is not known. The
  force is right in both cases.
- **Composites, stresses in material axes** (CMPFLG) **and 2D elements** (whose
  thickness word is not a depth): the result says `CHECK` when stresses and
  resultants disagree.

## Example

```python
--8<-- "examples/44_section_and_gap.py"
```

Output:

```text
--8<-- "examples/expected/44_section_and_gap.txt"
```

## Tested with

No public run has a d3plot and a secforc with a section through the same
place. These checks replace it:

- **Newton's law, projectile (LS-DYNA R14, in the repository).** Nothing but
  the section pushes the rear of the projectile, so its force must be mass ×
  acceleration. Over the whole impact the difference is 0.2 %; the moment
  agrees within 1 %.
- **A cantilever of shells (LS-DYNA R9.2, in the repository).** The shear force
  is the same in four sections within 0.14 %, the axial force is zero within
  0.05 % of it, and the moment is shear × lever within 0.03 %. The same beam of
  solids: 1.7 % for the shear.
- **A plate hit by a ball (LS-DYNA R10, checked locally).** Every free node of
  the shells is in balance: 0.2 to 0.6 % of the forces is left.
- **A grid of beams (LS-DYNA R10, last state in the repository).** 0.7 % is left
  at the free nodes early in the run and 2.5 % at the end, when the beams have
  turned by 30 degrees.
- **A bolted joint (LS-DYNA R12, checked locally).** The force in the pulled
  plate (7.8 kN) equals the pull force in the run's binout within 0.1 % on
  average, and the force in the held plate the reaction of its support.
- **A tensile test (checked locally).** The same force in five sections within
  0.01 %.
- **The made-up car.** Its d3plot carries the forces of its secforc; thirty
  cuts give them back within 0.002 kN.
- **Bars, sheets and solids** of every shape with known stresses, turned in
  space.
- **Twenty public runs, checked locally:** every part cut in up to four
  directions, without a crash. What cannot be cut gives a message that says why.

**Not checked:** a full vehicle, and thick shells in a real run. If you have a
run with a planned section, cut at the same place and compare.
