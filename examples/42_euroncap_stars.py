"""Example 42: Euro NCAP 2026 stars from the four stages.

Made-up results of a car. The driver's chest and pelvis in the pole test are
scored from the injury values; the other tests are given as points.
"""

from crashmetrics.euroncap_rating import (
    euroncap_2026_crash_protection,
    euroncap_2026_rating,
)
from crashmetrics.side_scoring import SideOccupant, score_pole


def rate(title, pubic_force, year=2026):
    driver = SideOccupant(
        {"hic15": 410.0, "head_a3ms": 62.0, "chest_compression": 33.0,
         "abdomen_compression": 44.0, "pubic_force": pubic_force},
        hard_contact=True)
    protection = euroncap_2026_crash_protection(
        mpdb=17.2, fwdb=8.6, sled_virtual=8.1,              # frontal, 40
        ae_mdb=13.9, pole=score_pole(driver), far_side=8.0,  # side, 35
        rear=4.1, vru=15.4)                                 # rear 5, VRU 20
    rating = euroncap_2026_rating(
        safe_driving=68.0, crash_avoidance=76.5, crash_protection=protection,
        post_crash=85.0, year=year)
    print(f"--- {title}")
    print(protection.summary())
    print(rating.summary())
    print()
    return rating


a = rate("Design A", pubic_force=1600.0)
b = rate("Design B: the pelvis load is too high", pubic_force=2850.0)
c = rate("Design A, rated in 2027", pubic_force=1600.0, year=2027)
print(f"A {a.stars} stars, B {b.stars} stars, A in 2027 {c.stars} stars")
