# Convert a whole deck to other units

Module: `crashmetrics.deck` (NumPy only). Command:
`crashmetrics-deck --convert`. It works offline and sends nothing.

A supplier's model is in mm-ms-kg and yours in mm-s-t. `convert_units`
changes every value with a unit in every file of the deck: nodes,
thicknesses, materials, curves and tables, contacts, walls, velocities,
loads, masses, controls, output intervals and parameters.

```bash
crashmetrics-deck supplier/main.k --convert mm-s-t                  # report only
crashmetrics-deck supplier/main.k --convert mm-s-t --out new_model  # and write it
```

```python
from crashmetrics import deck as dk

result = dk.convert_units("supplier/main.k", "mm-s-t")
print(result.summary())
if result.complete:
    result.write("new_model")
```

Units are written length-time-mass: `mm-ms-kg`, `mm-s-t`, `mm-ms-g`,
`m-s-kg`, `cm-us-g`, `in-s-slinch` and every other combination of mm, cm, m,
in, ft; us, ms, s; mg, g, kg, t, slinch, slug. The unit system of the deck is
read from `*CONTROL_UNITS` or seen from its materials; give it with
`--units` (`from_system=`) to be sure.

The original deck is never changed, and the new one cannot be written into
its folder.

## Nothing is guessed

!!! warning "A deck that is converted only in part runs, and its results are wrong"
    So everything that is not known is listed, and the deck is then **not
    written**.

| Listed as not converted | What to do |
| --- | --- |
| A keyword whose cards are not in the table, such as a user-defined material | Give its units, see below, or convert it by hand |
| A field whose unit is not known, if it is not 0 | The same |
| Values that are not in their columns | Correct the line: LS-DYNA reads it wrongly too |
| A parameter used for two quantities, such as a time and a thickness | Give each its own parameter |
| An include file that is missing | Add it |
| Mass, centre of gravity, time step, end time or speed that differ after the conversion | Do not use the deck |

`--incomplete` (`write(folder, incomplete=True)`) writes the deck all the
same, for finishing by hand. The open points are then comments at the top of
the main file.

Units of your own keywords, one text per card with one token per field:

```python
dk.convert_units("main.k", "mm-s-t", extra={
    "MAT_USER_DEFINED_FOAM": [". d p @.:p"],  # ID, density, stress, a curve
})
```

`.` no unit, `l` length, `t` time, `m` mass, `d` density, `p` stress, `f`
force, `e` energy or moment, `v` velocity, `a` acceleration, `r` strain rate,
`k` force per length, `@x:y` the ID of a curve with abscissa x and ordinate
y. `?` is a field to be reported.

## What it takes care of

- **Curves are converted by what uses them.** The same `*DEFINE_CURVE` can
  hold a stress or a velocity. A curve used for two quantities is copied,
  one copy for each, and a note says so.
- **Flags that change the meaning of a field:** velocity or displacement of a
  prescribed motion, translation or rotation, torsional springs, cohesive
  density per area, negative values that are curve IDs.
- **Strain rates as logarithms.** LS-DYNA recognises them by a negative first
  value. From 1/ms to 1/s, ln(0.001) becomes ln(1) = 0, and the whole table
  would be read as plain rates. A copy of the slowest curve at a lower rate is
  put in front, which keeps the sign and changes nothing else.
- **Parameters** are converted where they are defined; expressions are
  rewritten so that they give the same quantity.
- **Include files**, also those outside the folder of the deck: they are
  written to `external/`, so the new deck never reads an old file.
- **`*INCLUDE_TRANSFORM`** keeps its factors FCTMAS, FCTTIM and FCTLEN: the
  file it reads is converted by the same ratio.

Temperatures, angles and absolute solver tolerances are kept; the last are
listed as notes.

## Keywords with units

Nodes, elements with thickness, mass, inertia and belts; `*PART` and its
options; `*SECTION_` shell, solid, thick shell, beam, discrete, belt, SPH;
`*CONTACT_` automatic, tied, spot weld, tiebreak, eroding, forming, force
transducer; joints, spot welds and rigid bodies of `*CONSTRAINED_`; rigid
walls; `*BOUNDARY_SPC` and prescribed motion; `*LOAD_` body, node, segment,
shell; `*INITIAL_` velocity, stress; `*DAMPING_`; the common `*CONTROL_` and
`*DATABASE_` cards; `*DEFINE_` curves, tables, boxes, systems, vectors,
transformations; simple and Wang-Nefske airbags.

Materials: 1 to 4, 6, 8, 9, 15, 18, 20, 22, 24, 26, 27, 34, 36, 37, 54, 57,
58, 63, 66, 67, 71, 76, 77, 81, 83, 89, 98, 100, 100_DA, 123, 124, 138, 140,
181, 184, 186, 187, 240, belts, springs and dampers; `*MAT_ADD_EROSION`,
`*MAT_ADD_DAMAGE_GISSMO`; `*EOS_` Grüneisen, JWL and linear polynomial.

Not known: ALE, ICFD, EM and IGA cards, particle airbags, sensors, blast
loads, user-defined materials.

## Example

[`examples/43_loose_parts_and_units.py`](https://github.com/vsk1729/crashmetrics/blob/main/examples/43_loose_parts_and_units.py)

```python
--8<-- "examples/43_loose_parts_and_units.py"
```

Output:

```text
--8<-- "examples/expected/43_loose_parts_and_units.txt"
```

## Tested with

- **Hand calculation:** materials, curves, tables, contacts, walls, loads,
  masses, inertia, stresses and parameters.
- **There and back:** the real decks in the repository converted to four other
  systems and back, with every value of their material, section, control,
  contact and velocity cards compared.
- **Checked locally, not included:** 838 public decks. 607 were converted
  completely with the same mass, time step and speed; 231 were reported as not
  complete, mostly for fluid, electromagnetic and welding cards. In the full
  Toyota Yaris model (1.2 million elements, five files) one field was left: a
  spot weld value of `*DEFINE_CONNECTION_PROPERTIES`.
- **Not tested by a run:** no deck was solved in both unit systems. Run a short
  check of a converted model and compare its energies before you rely on it.

A very large model takes a while: about half a minute for the Yaris.
`check=False` leaves out the comparison of mass and time step.
