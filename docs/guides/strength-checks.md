# Homologation strength checks (UN R14, R17, R21, R12)

Module: `crashmetrics.strength`.

These are the tests a crash CAE team runs for every vehicle programme
besides the full-vehicle crashes: belt anchorage pulls, seat and head
restraint strength, head impacts on interior trim and on the steering
wheel. Each function checks one test against one **series of the
Regulation**, and the series is in its name. A new series gets new
functions next to the old ones, so a result can always be traced to
the text it was checked against.

| Test | Regulation and series | India | Functions |
| --- | --- | --- | --- |
| Seat belt anchorages, pull test | UN R14, 09 series | Check the AIS in force | `r14_09_test_loads`, `check_r14_09` |
| Seat-back strength, 530 N m | UN R17, 08 series | Check the AIS in force | `check_r17_08_seat_back` |
| Seat and anchorages, 20 g for 30 ms | UN R17, 08 series | | `check_r17_08_deceleration` |
| Head restraint, static | UN R17, 08 series | | `check_r17_08_head_restraint` |
| Rear of seat, headform | UN R17, 08 series | | `check_r17_08_energy_dissipation` |
| Luggage displacement | UN R17, 08 series | | `check_r17_08_luggage` |
| Interior fittings, headform | UN R21, 01 series | Check the AIS in force | `check_r21_01_energy_dissipation` |
| Projections under 37.8 daN | UN R21, 01 series | | `check_r21_01_projection` |
| Steering column movement, barrier | UN R12, 04 series | AIS-096 | `check_r12_04_frontal` |
| Body block on the steering control | UN R12, 04 series | AIS-096 | `check_r12_04_body_block` |
| Headform on the steering control | UN R12, 04 series | AIS-096 | `check_r12_04_headform` |

!!! warning "Check the series that applies to your approval"
    The numbers are those of the series named, from the texts listed in
    the [protocol notes](../protocol-notes.md#homologation-strength-checks-un-r14-r17-r21-r12).
    Later series exist for R17 (09, 10 and 11) and are not covered yet.
    The checks are an engineering aid: the approval authority's test
    report is what counts.

Every check returns the same `ComplianceResult` as the
[R94, R95 and R135 checks](homologation.md): per requirement the value,
the limit (at most or at least), the utilisation, pass or fail and the
paragraph. A requirement whose input you do not give is reported as not
assessed. `combine` puts several results on one sheet.

## Where the inputs come from

| Input | From a CAE run | From a test |
| --- | --- | --- |
| Force on a block, body block force | Contact force between block and belt or steering wheel (rcforc), or a section (secforc) | Load cell |
| Path of an anchorage, a head restraint or seat-back point | Node coordinates (nodout `x_coordinate` ...) | Film or string potentiometers |
| Headform acceleration | Headform node acceleration (nodout), resultant | Accelerometers |
| Moment about the R point | Force times lever arm about the R point | Load cell and geometry |
| Breakage, failed welds, released locks | Failed elements, separated parts, contact release | Inspection |

[Binout files](binout.md) and [ASCII files](lsdyna-ascii.md) give these
as arrays (`bo.output("rcforc")`, `.output("nodout")`).

## UN R14: seat belt anchorages

```python
from crashmetrics import strength as st

loads = st.r14_09_test_loads("M1", "three_point", seat_mass=24.0)
# {'torso': 13500, 'lower': 13500, 'seat': 4707}  N  (6.4.1, 6.4.4.2)
res = st.check_r14_09(t, {"torso": f_torso, "lower": f_lower, "seat": f_seat}, loads,
                      upper_anchorage=xyz_upper, r_point=(2050, -360, 310),
                      forward="-x", plane="r_and_c")
print(res.summary())
```

- **Loads (6.4):** M1 and N1 13 500 N on the upper torso block and the
  lower anchorages of a three-point belt, 22 250 N on a lap block;
  M2 and N2 6 750 / 11 100 N; M3 and N3 4 500 / 7 400 N; with
  anchorages in the seat, an extra 20 (M1, N1), 10 (M2, N2) or 6.6
  (M3, N3) times the seat mass. Tolerance ± 20 daN.
- **Holding (6.3.3, 7.1):** each block load must be held for at least
  0.2 s. The check measures the longest continuous time at or above
  the target minus 20 daN. Permanent deformation and partial rupture
  are not a failure if the load is held.
- **Upper anchorage (7.1.1):** it must not move forward of the
  transverse plane through the R point and point C (M1 up to 2.5 t
  with the anchorage on the seat) or of the plane through the R point
  inclined 10° forward (other vehicles). The result is how far forward
  of the plane it went (negative: it stayed behind). If it does pass
  the plane, the manufacturer may show the Technical Service that the
  occupant is not endangered.
- **Time-scaled runs:** a quasi-static run that holds the load for less
  than 0.2 s of model time can pass `hold=` with its own value; the
  sheet then says so in its notes.

## UN R17: seats and head restraints

- **Seat-back (6.2.1, 5.15):** a rearward moment of 530 N m about the R
  point, without breakage.
- **Deceleration (6.3, 5.2.5, 5.2.6):** at least 20 g for 30 ms, then no
  failure of the frame, anchorages, adjusters or locks (deformation
  allowed when the loads were held) and no released lock. The pulse
  check shows whether the run applied the load at all.
- **Head restraint (6.4.3, 5.12, 5.13):** backward displacement under
  373 N m less than 102 mm (interpolated at the moment the 373 N m is
  reached), then a load of 890 N without breakage (unless the seat or
  seat-back breaks first).
- **Rear of seat (5.2.3.1):** the headform deceleration must not exceed
  80 g continuously for more than 3 ms.
- **Luggage (5.16.1):** hard parts of the head restraint must stay
  behind a point 150 mm in front of the R point, hard parts of the
  seat-back behind 100 mm, and everything must stay locked.

## UN R21: interior fittings

- **Headform (Annex 4):** 6.8 kg, 165 mm headform at 24.1 km/h (19.3
  km/h over an uninflated airbag); deceleration not above 80 g
  continuously for more than 3 ms.
- **Projections under 37.8 daN (378 N):** components must retract to
  9.5 mm or less (5.1.5), control levers and knobs to 25 mm (35 mm for
  window winders, 5.3.2.2), opening-roof devices to 25 mm (5.5.1.2.3),
  or detach.

## UN R12: steering mechanism

- **Barrier test (5.1):** the top of the column and its shaft must not
  move more than 127 mm backwards or upwards, at 48.3 to 53.1 km/h.
  Compliance with R94 5.2.2 is deemed to meet it.
- **Body block (5.2):** the force on the body block from the steering
  control must not exceed 1 111 daN (11 110 N), at 24.1 km/h.
- **Headform (5.3):** not above 80 g **cumulative** for more than 3 ms,
  and always below 120 g with CFC 600 (the check filters with CFC 600
  by default).

!!! note "Cumulative or continuous"
    R12 counts the total time above 80 g; R17 and R21 the longest single
    interval. A pulse with two short spikes can pass R21 and fail R12;
    the example shows it.

## Example

```python
--8<-- "examples/37_strength_checks.py"
```

Output:

```text
--8<-- "examples/expected/37_strength_checks.txt"
```

## Tested with

- **Hand calculations** for every check: loads from the tables, holding
  times of ramps and plateaus, the anchorage position against both
  planes, interpolation at 373 N m, half-sine headform pulses whose
  time above 80 g is exact, and a pulse that passes R21 (continuous)
  but fails R12 (cumulative).
- No real CAE or test data for these tests is in the repository yet;
  please share an openly licensed run or test if you have one.
