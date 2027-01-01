# Euro NCAP stars (2026)

Module: `crashmetrics.euroncap_rating`. Source: Euro NCAP Overall
Assessment Protocol v10.1 (July 2026).

From 2026 a car is rated in four stages of 100 points each. **The weakest
stage decides**: a car gets the star level that every stage reaches.

| Stage | What is in it | From crashmetrics? |
| --- | --- | --- |
| Safe Driving | Occupant monitoring, driver engagement, assistance | No: give the points |
| Crash Avoidance | AEB and lane tests | No: give the points |
| Crash Protection | The crash tests | Yes |
| Post-Crash | Rescue information, eCall, extrication | No: give the points |

## Step 1: Crash Protection

| Test | Points | Function |
| --- | --- | --- |
| MPDB, full width | 20 + 10 | [`score_mpdb`, `score_fwdb`](euroncap-frontal.md) |
| Sled and virtual | 10 | [`score_sled_virtual`](euroncap-virtual-testing.md), driver and front passenger |
| AE-MDB, pole, far side | 15 + 10 + 10 | [`score_side`](euroncap-side.md) |
| Rear impact | 5 | [`score_whiplash`](whiplash.md) |
| VRU impact | 20 | [`vru_score`](pedestrian-legforms.md) |

```python
from crashmetrics.euroncap_rating import euroncap_2026_crash_protection

protection = euroncap_2026_crash_protection(
    mpdb=mpdb, fwdb=fwdb, sled_virtual=[driver, passenger],
    side=side, rear=whiplash, vru=vru)
print(protection.summary())
```

Every test takes the result of its function, or just points. With points
only, red body regions cannot be seen; the result says so.

## Step 2: stars

```python
from crashmetrics.euroncap_rating import euroncap_2026_rating

rating = euroncap_2026_rating(
    safe_driving=68, crash_avoidance=76.5,
    crash_protection=protection, post_crash=85, year=2026)
print(rating.stars, rating.limited_by)
```

Lowest score for each star level:

| Stars | Crash Protection, Post-Crash | Safe Driving 2026 / 2027 | Crash Avoidance 2026 / 2027 |
| --- | --- | --- | --- |
| 5 | 80 % | 60 / 70 % | 70 / 80 % |
| 4 | 70 % | 50 / 60 % | 60 / 70 % |
| 3 | 60 % | 40 / 50 % | 50 / 60 % |
| 2 | 50 % | 30 / 40 % | 40 / 50 % |
| 1 | 40 % | 20 / 30 % | 30 / 40 % |

From 2028 the first column is used for all four stages. So the same car can
lose stars from one year to the next: give the right `year`.

- **Rounding.** A stage score is rounded down: 79.9 is 79.
- **Help from the next stage.** Up to 5 points above the threshold can help
  an adjacent stage. Safe Driving and Crash Protection cannot help each
  other. `rating.compensation` shows what was used.
- **Red body region.** A critical body region that is red in a physical
  test, after modifiers, limits the car to 4 stars. Critical are head, neck,
  chest and abdomen of driver and front passenger in frontal tests, head and
  neck in the rear, every driver region in side tests, the neck in rear
  impact, and a VRU region with only red points.

!!! warning "A prediction, not a rating"
    Only Euro NCAP gives stars. Some rules are not fully clear in the
    protocol, for example whether a red chest in the rear seat limits the
    car. Such cases are in `unclear_red_regions`, and in the
    [protocol notes](../protocol-notes.md#euro-ncap-2026-stars).

## Example

Script:
[`examples/42_euroncap_stars.py`](https://github.com/vsk1729/crashmetrics/blob/main/examples/42_euroncap_stars.py)

```python
--8<-- "examples/42_euroncap_stars.py"
```

Output:

```text
--8<-- "examples/expected/42_euroncap_stars.txt"
```
