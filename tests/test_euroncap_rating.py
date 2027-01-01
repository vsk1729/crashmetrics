"""Euro NCAP 2026 crash protection total and stars (Overall Assessment v10.1)."""

from dataclasses import replace

import pytest

from crashmetrics.euroncap_rating import (
    CRASH_PROTECTION_POINTS,
    STAGES,
    THRESHOLDS,
    euroncap_2026_crash_protection,
    euroncap_2026_rating,
)
from crashmetrics.frontal_scoring import (
    FWDB_OCCUPANTS,
    MPDB_OCCUPANTS,
    Occupant,
    RegionScore,
    score_fwdb,
    score_mpdb,
)
from crashmetrics.pedestrian import vru_score
from crashmetrics.side_scoring import SideOccupant, score_ae_mdb, score_pole

ADULT = {"hic15": 300, "head_a3ms": 50, "neck_shear": 500, "neck_tension": 900,
         "neck_extension": 15, "chest_compression": 15, "viscous_criterion": 0.1,
         "femur_force": 1000, "knee_displacement": 2, "tibia_index": 0.2,
         "tibia_force": 1000}
THOR = {**{k: v for k, v in ADULT.items() if k != "viscous_criterion"},
        "abdomen_compression": 40, "acetabulum_force": 1500}
CHILD = {"hic15": 300, "head_a3ms": 45, "neck_tension": 900, "chest_compression": 20}
WORLDSID = {"hic15": 300, "head_a3ms": 50, "chest_compression": 20,
            "abdomen_compression": 30, "pubic_force": 1000}
Q_SIDE = {"hic15": 300, "head_a3ms": 50, "neck_tension": 900, "chest_a3ms": 40}


def frontal(layout, **changed):
    good = {"thor_50": THOR, "hybrid3_05": ADULT, "q6": CHILD,
            "q10": {**CHILD, "chest_a3ms": 30}}
    return {p: Occupant({**good[d], **changed.get(p, {})}, True)
            for p, (d, _) in layout.items()}


def protection(**changed):
    side = SideOccupant(WORLDSID, True)
    child = SideOccupant(Q_SIDE, True)
    given = {
        "mpdb": score_mpdb(frontal(MPDB_OCCUPANTS)),
        "fwdb": score_fwdb(frontal(FWDB_OCCUPANTS)),
        "sled_virtual": 9.0, "ae_mdb": score_ae_mdb(side, child, child),
        "pole": score_pole(side), "far_side": 8.0, "rear": 4.0, "vru": 15.0, **changed}
    return euroncap_2026_crash_protection(**given)


def stars(sd, ca, cp, pc, year=2026, **more):
    return euroncap_2026_rating(
        safe_driving=sd, crash_avoidance=ca, crash_protection=cp, post_crash=pc,
        year=year, **more)


def test_points_add_up_to_one_hundred():
    assert sum(CRASH_PROTECTION_POINTS.values()) == 100
    full = protection(sled_virtual=10, far_side=10, rear=5, vru=20)
    assert full.points == pytest.approx(100) and full.percent == 100
    assert not full.red_regions and not full.unclear_red_regions
    p = protection()
    assert p.points == pytest.approx(20 + 10 + 9 + 15 + 10 + 8 + 4 + 15)
    assert p.not_checked == ("sled_virtual", "rear", "vru")
    assert protection(child_shortage=2.5).points == pytest.approx(p.points - 2.5)


@pytest.mark.parametrize(("test", "position", "values", "critical"), [
    ("mpdb", "driver", {"chest_compression": 61}, True),
    ("mpdb", "front_passenger", {"neck_tension": 2700}, True),
    ("mpdb", "driver", {"femur_force": 9200}, None),
    ("mpdb", "rear_q6", {"hic15": 800}, True),
    ("fwdb", "rear_passenger", {"chest_compression": 40}, False),
    ("fwdb", "rear_passenger", {"femur_force": 9000}, None),
])
def test_red_regions_of_the_frontal_tests(test, position, values, critical):
    layout, score = {"mpdb": (MPDB_OCCUPANTS, score_mpdb),
                     "fwdb": (FWDB_OCCUPANTS, score_fwdb)}[test]
    p = protection(**{test: score(frontal(layout, **{position: values}))})
    assert (len(p.red_regions), len(p.unclear_red_regions)) == {
        True: (1, 0), False: (0, 1), None: (0, 0)}[critical]
    if critical:
        assert position.replace("_", " ") in p.red_regions[0]


def test_red_regions_of_the_side_tests_and_vru():
    weak = SideOccupant({**WORLDSID, "pubic_force": 2900}, True)
    child = SideOccupant({**Q_SIDE, "neck_tension": 2500}, True)
    good = SideOccupant(Q_SIDE, True)
    p = protection(pole=score_pole(weak),
                   ae_mdb=score_ae_mdb(SideOccupant(WORLDSID, True), child, good))
    assert p.red_regions == ("Pole, driver: pelvis",)
    assert p.unclear_red_regions == ("AE-MDB, rear q10: neck",)
    p = protection(vru=vru_score(8.0, 0.0, 2.0, 4.0))
    assert p.red_regions == ("VRU impact: pelvis",) and "pelvis" in p.summary()
    # a modifier can make a region red: brown 20 % minus 20 %
    brown = SideOccupant({**WORLDSID, "chest_compression": 49}, True,
                         incorrect_airbag_deployment=True)
    assert "chest" in protection(pole=score_pole(brown)).red_regions[0]


def test_colour_of_a_region_after_modifiers():
    region = RegionScore("chest", 2.5, 2.5, "green", "x", 0.0, ())
    for share, colour in ((1, "green"), (0.8, "yellow"), (2 / 3, "yellow"),
                          (0.6, "orange"), (1 / 3, "orange"), (0.2, "brown"),
                          (0.0, "red")):
        assert replace(region, points=2.5 * share).colour == colour


def test_wrong_input():
    with pytest.raises(ValueError, match="10 points instead of 20"):
        protection(mpdb=score_fwdb(frontal(FWDB_OCCUPANTS)))
    with pytest.raises(ValueError, match="rear must be 0 to 5"):
        protection(rear=6)
    with pytest.raises(ValueError, match="Give side"):
        protection(pole=None)
    with pytest.raises(ValueError, match="year must be"):
        stars(80, 80, 80, 80, 2029)
    with pytest.raises(ValueError, match="post_crash must be"):
        stars(80, 80, 80, 101)


@pytest.mark.parametrize(("year", "limits"), [
    (2026, (60, 70, 80, 80)), (2027, (70, 80, 80, 80)), (2028, (80, 80, 80, 80))])
def test_every_threshold(year, limits):
    for level in range(5, 0, -1):
        exact = [x - 10 * (5 - level) for x in limits]
        assert [THRESHOLDS[year][s][level] for s in STAGES] == exact
        assert stars(*exact, year).stars == level
        # one point less in Post-Crash cannot be compensated
        assert stars(*exact[:3], exact[3] - 1, year).stars == level - 1


def test_scores_are_rounded_down():
    assert stars(60, 70, 79.879, 80).scores["crash_protection"] == 79
    assert stars(60, 70, 79.999, 80).stars == 4
    assert stars(60, 70, 79.9999, 80).stars == 5  # 80.000 with three decimals


@pytest.mark.parametrize(("scores", "level", "used"), [
    ((58, 75, 80, 80), 5, {"safe_driving": 2}),
    ((58, 75, 77, 80), 5, {"safe_driving": 2, "crash_protection": 3}),
    ((57, 75, 77, 80), 4, {}),                      # 6 points wanted, 5 to give
    ((54, 90, 80, 80), 4, {}),                      # 6 points is too much
    ((65, 65, 80, 80), 5, {"crash_avoidance": 5}),
    ((65, 64, 85, 80), 4, {}),                      # receives 5 at most
    ((90, 70, 78, 80), 4, {}),                      # not from Safe Driving
    ((60, 70, 90, 78), 4, {}),                      # Post-Crash gets none
])
def test_compensation(scores, level, used):
    r = stars(*scores)
    assert r.stars == level
    if level == 5:
        assert r.compensation == used


def test_red_region_limits_to_four_stars():
    assert stars(90, 90, 90, 90).stars == 5
    r = stars(90, 90, 90, 90, red_critical_region=True)
    assert r.stars == 4 and "red critical body region" in r.limited_by[0]
    assert stars(50, 60, 70, 70, red_critical_region=True).stars == 4
    assert stars(40, 50, 60, 60, red_critical_region=True).stars == 3
    chest = score_mpdb(frontal(MPDB_OCCUPANTS, driver={"chest_compression": 61}))
    r = stars(90, 90, protection(mpdb=chest), 90)
    assert r.stars == 4 and "MPDB, driver: chest and abdomen" in r.limited_by[0]


def test_what_is_open_is_said():
    notes = " ".join(stars(90, 90, 90, 90).notes)
    assert "given as points" in notes
    low = stars(90, 90, protection(vru=9.0), 90)
    assert "VRU impact is below 10" in " ".join(low.notes)
    zero = stars(10, 90, 90, 90)
    assert zero.stars == 0 and "names no 0 stars" in " ".join(zero.notes)
    text = stars(71, 74, 78, 90).summary()
    assert "Euro NCAP 2026: 5 stars" in text and "+2 from an adjacent stage" in text
    text = stars(71, 71, 76, 90).summary()
    assert "For 5 stars:\n    Crash Protection needs 3 points more" in text
