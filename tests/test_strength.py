"""Tests for crashmetrics.strength (UN R14, R17, R21, R12 strength checks).

Every expected value is worked by hand from the Regulation's numbers
and a signal whose answer is exact (ramps, plateaus, half sines).
"""

import math

import numpy as np
import pytest

from crashmetrics import strength as st
from crashmetrics.homologation import combine

G = 9.80665


def ramp_hold(target, ramp=0.05, hold=0.25, end=0.4, n=4001):
    """Force that ramps to ``target`` in ``ramp`` s, holds it for
    ``hold`` s and drops to zero."""
    t = np.linspace(0.0, end, n)
    f = np.interp(t, [0.0, ramp, ramp + hold, ramp + hold + 0.01, end],
                  [0.0, target, target, 0.0, 0.0])
    return t, f


def half_sine(peak, duration, end=0.05, n=50001, start=0.005):
    t = np.linspace(0.0, end, n)
    a = np.where((t >= start) & (t <= start + duration),
                 peak * np.sin(np.pi * (t - start) / duration), 0.0)
    return t, a


def above(peak, duration, level):
    """Time (ms) a half sine spends at or above ``level``."""
    return duration * (1 - 2 / math.pi * math.asin(level / peak)) * 1000


# --- R14 ---------------------------------------------------------------------------


def test_r14_09_loads():
    assert st.r14_09_test_loads("M1") == {"torso": 13_500.0, "lower": 13_500.0}
    assert st.r14_09_test_loads("n1", "lap") == {"lap": 22_250.0}
    loads = st.r14_09_test_loads("M1", seat_mass=20.0)
    assert loads["seat"] == pytest.approx(20 * 20.0 * G)            # 6.4.4.2
    assert st.r14_09_test_loads("M2")["torso"] == 6_750.0
    assert st.r14_09_test_loads("M3", "lap", seat_mass=10)["seat"] == pytest.approx(
        6.6 * 10 * G)
    with pytest.raises(ValueError, match="Unknown category"):
        st.r14_09_test_loads("L3")


def test_r14_09_hold_and_failure():
    targets = st.r14_09_test_loads("M1")
    t, torso = ramp_hold(13_500.0)
    _, lower = ramp_hold(13_400.0, hold=0.15)           # within -20 daN, too short
    res = st.check_r14_09(t, {"torso": torso, "lower": lower}, targets)
    assert res.requirements["torso_hold"].value == pytest.approx(0.25, abs=1e-3)
    assert res.requirements["torso_hold"].passed
    assert res.requirements["lower_hold"].value == pytest.approx(0.15, abs=1e-3)
    assert res.failures == ["lower_hold"]
    _, weak = ramp_hold(13_250.0)                       # below the tolerance band
    res = st.check_r14_09(t, {"torso": weak, "lower": torso}, targets)
    assert res.requirements["torso_hold"].value == 0.0
    assert not res.passed
    res = st.check_r14_09(t, {"torso": torso}, targets)
    assert res.not_assessed == ["lower_hold"]
    _, over = ramp_hold(14_000.0)
    note = st.check_r14_09(t, {"torso": over}, {"torso": 13_500}).requirements[
        "torso_hold"].note
    assert "above the +20 daN tolerance" in note
    res = st.check_r14_09(t, {"torso": torso}, {"torso": 13_500}, hold=0.3)
    assert not res.passed and "0.3 s" in res.notes[0]


def test_r14_09_upper_anchorage_plane():
    t = np.linspace(0, 0.3, 301)
    r_point = (2000.0, -350.0, 300.0)
    # Upper anchorage 600 mm above the R point, x rearward: moves 70 mm forward.
    x = np.linspace(1950.0, 1880.0, 301)
    path = np.column_stack([x, np.full(301, -300.0), np.full(301, 900.0)])
    f = np.full(301, 13_500.0)
    res = st.check_r14_09(t, {"torso": f}, {"torso": 13_500.0}, upper_anchorage=path,
                          r_point=r_point, forward="-x")
    limit = 2000.0 - 600.0 * math.tan(math.radians(10))         # 1894.2 mm
    req = res.requirements["upper_anchorage_position"]
    assert req.value == pytest.approx(limit - 1880.0)           # 14.2 mm forward
    assert not req.passed
    res = st.check_r14_09(t, {"torso": f}, {"torso": 13_500.0}, upper_anchorage=path,
                          r_point=r_point, forward="-x", plane="r_and_c")
    assert res.requirements["upper_anchorage_position"].value == pytest.approx(120.0)
    behind = path.copy()
    behind[:, 0] = 1960.0
    res = st.check_r14_09(t, {"torso": f}, {"torso": 13_500.0}, upper_anchorage=behind,
                          r_point=r_point, forward="-x")
    assert res.passed
    with pytest.raises(ValueError, match="r_point and forward"):
        st.check_r14_09(t, {}, {}, upper_anchorage=path)


# --- R17 ---------------------------------------------------------------------------


def test_r17_08_seat_back_and_deceleration():
    t = np.linspace(0, 1, 101)
    res = st.check_r17_08_seat_back(t, np.linspace(0, 560, 101), broke=False)
    assert res.passed and res.complete
    res = st.check_r17_08_seat_back(t, np.linspace(0, 500, 101), broke=False)
    assert res.failures == ["moment_reached"]
    assert st.check_r17_08_seat_back(t, np.linspace(0, 600, 101), broke=True).failures \
        == ["no_breakage"]
    tt = np.linspace(0, 0.1, 10001)
    pulse = np.interp(tt, [0, 0.01, 0.045, 0.055, 0.1], [0, 21, 21, 0, 0])
    res = st.check_r17_08_deceleration(tt, -pulse, failure=False, locks_released=False)
    # 21 g plateau 35 ms; at or above 20 g from 9.52 ms to 45.48 ms
    assert res.requirements["pulse_20g_30ms"].value == pytest.approx(
        35 + 10 / 21 * 2, abs=0.01)
    assert res.passed
    short = np.interp(tt, [0, 0.01, 0.03, 0.04, 0.1], [0, 25, 25, 0, 0])
    assert not st.check_r17_08_deceleration(tt, short).passed
    assert not st.check_r17_08_deceleration(tt, pulse, locks_released=True).passed


def test_r17_08_head_restraint():
    t = np.linspace(0, 1, 1001)
    moment = 500.0 * t                       # 373 N m at t = 0.746
    disp = 120.0 * t                         # 89.52 mm there
    force = 1000.0 * t
    res = st.check_r17_08_head_restraint(t, moment, disp, force=force,
                                         head_restraint_broke=False)
    assert res.requirements["displacement_at_373Nm"].value == pytest.approx(89.52)
    assert res.requirements["displacement_at_373Nm"].relation == "<"
    assert res.passed and res.complete
    res = st.check_r17_08_head_restraint(t, moment, 150.0 * t, force=force)
    assert res.failures == ["displacement_at_373Nm"]          # 111.9 mm
    res = st.check_r17_08_head_restraint(t, moment, disp, force=800.0 * t,
                                         seat_broke_first=True)
    assert res.requirements["force_890N"].passed
    res = st.check_r17_08_head_restraint(t, 300.0 * t, disp)
    assert res.requirements["displacement_at_373Nm"].passed is None


def test_r17_08_energy_dissipation_and_luggage():
    t, a = half_sine(90.0, 0.008)
    res = st.check_r17_08_energy_dissipation(t, a)
    assert res.requirements["time_above_80g"].value == pytest.approx(
        above(90, 0.008, 80), abs=0.01)            # 2.77 ms: passes
    assert res.passed
    t, a = half_sine(90.0, 0.012)                    # 4.15 ms
    assert not st.check_r17_08_energy_dissipation(t, a).passed
    r = (1500.0, 0.0, 400.0)
    n = 50
    hr = np.column_stack([np.linspace(1550, 1360, n), np.zeros(n), np.full(n, 1100.0)])
    sb = np.column_stack([np.linspace(1520, 1410, n), np.zeros(n), np.full(n, 900.0)])
    res = st.check_r17_08_luggage(r, "-x", head_restraint=hr, seat_back=sb,
                                  locks_held=True)
    assert res.requirements["head_restraint_forward"].value == pytest.approx(140.0)
    assert res.requirements["seat_back_forward"].value == pytest.approx(90.0)
    assert res.passed
    two = np.stack([sb, sb - np.array([20.0, 0, 0])])   # second point 110 mm ahead
    res = st.check_r17_08_luggage(r, "-x", seat_back=two)
    assert res.requirements["seat_back_forward"].value == pytest.approx(110.0)
    assert not res.passed


# --- R21 ---------------------------------------------------------------------------


def test_r21_01():
    t, a = half_sine(85.0, 0.01)
    res = st.check_r21_01_energy_dissipation(t, a, speed_kmh=24.1)
    expected = above(85, 0.01, 80)                    # 2.21 ms
    assert res.requirements["time_above_80g"].value == pytest.approx(expected, abs=0.01)
    assert res.passed
    res = st.check_r21_01_energy_dissipation(t, a, speed_kmh=19.3)
    assert res.failures == ["impact_speed"]
    assert st.check_r21_01_energy_dissipation(t, a, speed_kmh=19.3,
                                              over_airbag=True).passed
    res = st.check_r21_01_projection({"knob": 8.0, "switch": 10.2, "hook": 14.0},
                                     detached={"hook": True})
    assert res.failures == ["switch"]
    assert res.requirements["hook"].passed
    res = st.check_r21_01_projection({"lever": 30.0}, "window_winder")
    assert res.passed and res.requirements["lever"].limit == 35.0
    with pytest.raises(ValueError, match="kind"):
        st.check_r21_01_projection({}, "shelf")


# --- R12 ---------------------------------------------------------------------------


def test_r12_04():
    res = st.check_r12_04_frontal(rearward=[0, 40, 96.5, 90], upward=31.0,
                                  speed_kmh=48.5)
    assert res.passed and res.requirements["rearward"].value == 96.5
    assert st.check_r12_04_frontal(rearward=128.0).failures == ["rearward"]
    fast = st.check_r12_04_frontal(rearward=10, speed_kmh=55)
    assert fast.failures == ["impact_speed"]
    t = np.linspace(0, 0.1, 1001)
    f = np.interp(t, [0, 0.03, 0.05, 0.1], [0, 10_800, 0, 0])
    res = st.check_r12_04_body_block(t, f, speed_kmh=24.1)
    assert res.passed and res.requirements["body_block_force"].value == pytest.approx(
        10_800)
    assert not st.check_r12_04_body_block(t, f * 1.05).passed


def test_r12_04_headform_cumulative():
    # Two 85 g bursts: each 1.70 ms above 80 g, together 3.40 ms > 3 ms.
    t = np.linspace(0, 0.06, 60001)
    burst = 0.008
    a = (np.where((t >= 0.005) & (t <= 0.005 + burst),
                  85 * np.sin(np.pi * (t - 0.005) / burst), 0.0)
         + np.where((t >= 0.03) & (t <= 0.03 + burst),
                    85 * np.sin(np.pi * (t - 0.03) / burst), 0.0))
    one = above(85, burst, 80)
    res = st.check_r12_04_headform(t, a, cfc=None)
    assert res.requirements["time_above_80g"].value == pytest.approx(2 * one, abs=0.01)
    assert res.failures == ["time_above_80g"]
    # R21 counts a continuous interval: the same pulse passes there.
    assert st.check_r21_01_energy_dissipation(t, a).requirements[
        "time_above_80g"].passed
    t2, a2 = half_sine(125.0, 0.002)
    assert "peak" in st.check_r12_04_headform(t2, a2, cfc=None).failures
    filt = st.check_r12_04_headform(t2, a2)
    assert "CFC 600" in filt.requirements["peak"].note


def test_summary_and_combine():
    t, f = ramp_hold(13_500.0)
    a = st.check_r14_09(t, {"torso": f}, {"torso": 13_500.0})
    b = st.check_r12_04_frontal(rearward=50, upward=20)
    text = a.summary()
    assert "UN R14 09 series" in text and ">= 0.2" in text
    both = combine("Programme X", a, b)
    assert both.passed and len(both.requirements) == 3
    assert both.requirements["anchorages: torso_hold"].relation == ">="
    assert both.requirements["frontal impact: rearward"].relation == "<="
