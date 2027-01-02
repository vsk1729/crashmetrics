# Loose parts: what is joined to nothing?

Module: `crashmetrics.deck` (NumPy only). Command: `crashmetrics-deck --loose`.
It works offline and sends nothing.

A bracket without a weld, a door without its hinge joint, a part whose
spot welds are in the contact but do not reach the sheet: the run starts
normally, and the part flies off. `loose_parts` finds it before the run.

```bash
crashmetrics-deck model/main.k --loose
```

```python
from crashmetrics import deck as dk

found = dk.loose_parts(dk.read_deck("model/main.k"))
print(found.summary())
for group in found.free:          # joined to nothing
    print(group.names(), group.centre, group.node)
```

The command ends with exit code 1 if something is loose, so it can stop a
batch script. `check_deck` has the same check as *Connections / Loose parts*.

## An answer

A made-up rail with a cover and a bracket. The bracket is 5 mm too high, so
two of its welds end in the air:

```text
rail.k: 1 group beside the main one: 1 joined to nothing
  Main: the main group: 1 rail, 2 cover, 9 spot welds
     116 elements, mass 0.1758, around (100, 20, 1) [mm-ms-kg], node 1000
  1. FREE: joined to nothing: 3 bracket
     16 elements, mass 0.02512, around (160, 20, 7) [mm-ms-kg], node 3000
  *CONTACT_SPOTWELD_ID 1 (rail.k:29): 6 of 8 nodes are near enough to be tied
```

## What counts as a joint

| Joint | Read from |
| --- | --- |
| Shared nodes | `*ELEMENT_...` (the third node of a beam only gives its direction, so it joins nothing) |
| Rigid parts | `*MAT_RIGID`, `*CONSTRAINED_EXTRA_NODES`, `*CONSTRAINED_RIGID_BODIES` |
| Nodal rigid bodies | `*CONSTRAINED_NODAL_RIGID_BODY` |
| Constraints | `*CONSTRAINED_NODE_SET`, `_SPOTWELD`, `_GENERALIZED_WELD`, `_RIVET`, `_TIED_NODES_FAILURE`, `_SHELL_TO_SOLID`, `_INTERPOLATION`, `_INTERPOLATION_SPOTWELD`, `_LINEAR`, `_ADAPTIVITY` |
| Joints, springs, belts | `*CONSTRAINED_JOINT_...`, `*ELEMENT_DISCRETE`, `*ELEMENT_SEATBELT` with slip rings and retractors |
| Tied contacts | `*CONTACT_TIED_...`, `_SPOTWELD`, `_..._TIEBREAK`, **only where the nodes are near enough** |

**Sliding contact is not a joint.** Other `*CONSTRAINED_` keywords are
listed in the notes: they may join parts, and then the result is too strict.

**Near enough** is what LS-DYNA uses for tied contacts: a node is tied to a
segment within the larger of 0.6 × (sum of both thicknesses) and 0.05 ×
(the shorter diagonal of the segment). Contact thicknesses on the card
replace those of the parts; negative ones set the distance alone.

## Pieces, not only parts

The search follows connected elements. If part 12 consists of two plates and
only one is welded, the other is listed as *12 reinforcement (40 of its 80
elements)*.

## Groups that are meant to be apart

| Status | Meaning |
| --- | --- |
| `main` | The group with the most parts |
| `free` | Joined to nothing and held by nothing: look at it |
| `weld` | Weld elements that touch no sheet, listed together |
| `rigid` | One rigid body on its own: a wall, an impactor, or a forgotten bracket |
| `held` | Fixed or moved by `*BOUNDARY_SPC`, `*BOUNDARY_PRESCRIBED_MOTION` or its rigid material |

A deformable barrier, a dummy or a ball that only touches the car is a group
of its own and is listed as `free`. The tool cannot know that this is meant.

## Example

[`examples/43_loose_parts_and_units.py`](https://github.com/vsk1729/crashmetrics/blob/main/examples/43_loose_parts_and_units.py)
(parts 1 and 2); its whole output is in
[Convert a deck to other units](unit-conversion.md#example).

## Tested with

- **Small models** whose answer is clear by eye: every kind of joint, welds
  that reach and do not reach, and gaps just below and just above the tying
  distance, calculated by hand.
- **A complete car, checked locally, not included:** the public Toyota Yaris
  model (1.2 million elements, 908 parts of the car). All parts hang
  together, and only the ground is apart. Without its joints, the wheels,
  control arms and shock absorbers are listed as loose; without its nodal
  rigid bodies, the doors; without its contacts, the seats and the hood.
- **Not compared with a solver:** LS-DYNA lists the nodes it did not tie in
  `d3hsp`. That list was not available for these models.
