"""Head injury values and vehicle pulse from one node of nodout."""

import math

import numpy as np
import pytest

from crashmetrics.features import head_features, pulse_features
from crashmetrics.lsdyna import read_nodout
from crashmetrics.lsdyna_ascii import AsciiOutput
from crashmetrics.node_results import head_from_nodout, pulse_from_nodout
from crashmetrics.signals import cfc_filter, resultant

G = 9.80665


def output(t, a, v=None, x=None, ids=(7,), names=None):
    """A nodout in mm, ms with (time, 3) arrays for one node."""
    n = len(t)
    zero = np.zeros((n, 3))
    data = {}
    for name, values in (("acceleration", a), ("velocity", zero if v is None else v),
                         ("displacement", zero if x is None else x)):
        for k, axis in enumerate("xyz"):
            data[f"{axis}_{name}"] = np.repeat(values[:, k:k + 1], len(ids), axis=1)
    return AsciiOutput("nodout", t, tuple(ids), data, names=names or {})


def crash(sign=1.0, axis=0, end=120.0, step=0.1):
    """Half a sine of 30 g over 80 ms from 50 km/h, exact in closed form."""
    t = np.arange(0.0, end + 1e-9, step)
    peak, width = 30.0 * G * 1e-3, 80.0  # mm/ms^2, ms
    v0 = 50.0 / 3.6
    s = np.minimum(t, width)
    a = np.where(t < width, -peak * np.sin(np.pi * t / width), 0.0)
    v = v0 - peak * width / np.pi * (1 - np.cos(np.pi * s / width))
    x = v0 * s - peak * width / np.pi * (s - width / np.pi * np.sin(np.pi * s / width))
    x = x + v[-1] * (t - s)
    arrays = [np.zeros((len(t), 3)) for _ in range(3)]
    for out, values in zip(arrays, (a, v, x), strict=True):
        out[:, axis] = sign * values
    return t, *arrays


# --- Head ------------------------------------------------------------------------


def test_head_equals_the_functions_step_by_step(demo_folder):
    nodes = read_nodout(demo_folder / "runs" / "loop1" / "nodout")
    h = head_from_nodout(nodes, 1001)
    t = nodes.time / 1000.0
    axes = [cfc_filter(t, nodes.channel(f"{a}_acceleration", 1001) * 1000 / G, 1000)
            for a in "xyz"]
    f = head_features(t, resultant(*axes), shape=False)
    assert h.name == "Driver head CG" and h.node == 1001
    assert h.hic15 == pytest.approx(f["head_hic15"], rel=1e-9)
    assert h.hic15_window[0] == pytest.approx(f["head_hic15_t1_ms"])
    assert h.hic15_window[1] == pytest.approx(f["head_hic15_t2_ms"])
    assert h.hic36 == pytest.approx(f["head_hic36"], rel=1e-9)
    assert h.a3ms == pytest.approx(f["head_a3ms"], rel=1e-9)
    assert h.peak == pytest.approx(f["head_peak_g"])
    assert h.peak_time == pytest.approx(f["head_t_peak_ms"])
    assert h.interval == pytest.approx(0.1) and not h.coarse
    assert len(h.time) == len(h.acceleration) and h.time[-1] == pytest.approx(100.0)


def test_a_square_wave_has_the_hic_of_the_formula():
    t = np.arange(0.0, 100.0 + 1e-9, 0.1)
    a = np.zeros((len(t), 3))
    a[(t >= 30) & (t <= 50), 0] = 60.0 * G * 1e-3 * 0.6
    a[(t >= 30) & (t <= 50), 2] = 60.0 * G * 1e-3 * 0.8
    h = head_from_nodout(output(t, a), 7)
    assert h.hic15 == pytest.approx(0.015 * 60**2.5, rel=0.01)
    assert h.hic36 == pytest.approx(0.020 * 60**2.5, rel=0.02)
    assert h.a3ms == pytest.approx(60.0, rel=0.01)


@pytest.mark.parametrize("system, length, time", [
    ("mm-s-t", 1.0, 1e-3), ("mm-s-kg", 1.0, 1e-3), ("m-s-kg", 1e-3, 1e-3)])
def test_other_unit_systems(system, length, time):
    t, a, v, x = crash()
    a[:, 2] = 0.4 * a[:, 0]
    want_head = head_from_nodout(output(t, a, v, x), 7)
    want = pulse_from_nodout(output(t, a, v, x), 7)
    other = output(t * time, a * length / time**2, v * length / time, x * length)
    head = head_from_nodout(other, 7, unit_system=system)
    pulse = pulse_from_nodout(other, 7, unit_system=system)
    for field in ("hic15", "hic36", "a3ms", "peak", "peak_time", "interval"):
        given, wanted = getattr(head, field), getattr(want_head, field)
        assert given == pytest.approx(wanted, rel=1e-6)
    for field in ("speed", "olc", "delta_v", "rebound", "max_crush", "max_crush_time",
                  "peak", "mean"):
        assert getattr(pulse, field) == pytest.approx(getattr(want, field), rel=1e-6)
    np.testing.assert_allclose(pulse.velocity, want.velocity, rtol=1e-9)


def test_short_and_coarse_records():
    t = np.arange(0.0, 30.0 + 1e-9, 0.5)
    a = np.zeros((len(t), 3))
    a[:, 0] = 40.0 * G * 1e-3 * np.sin(np.pi * t / 30.0)
    h = head_from_nodout(output(t, a), 7)
    assert math.isnan(h.hic36) and math.isnan(h.hic36_window[0])
    assert h.coarse and h.interval == pytest.approx(0.5)
    with pytest.raises(ValueError, match="too few to filter"):
        head_from_nodout(output(t[:2], a[:2]), 7)


# --- Pulse -----------------------------------------------------------------------


def test_pulse_of_a_half_sine():
    t, a, v, x = crash()
    p = pulse_from_nodout(output(t, a, v, x, names={7: "Tunnel"}), 7)
    assert (p.name, p.axis, p.cfc) == ("Tunnel", "x", 60.0)
    assert p.speed == pytest.approx(50.0)
    lost = 2 * 30 * G * 0.08 / np.pi * 3.6
    assert p.delta_v == pytest.approx(lost, rel=2e-3)
    assert p.rebound == pytest.approx(lost - 50.0, abs=0.1)
    assert p.max_crush == pytest.approx(x[:, 0].max())
    np.testing.assert_allclose(p.crush, x[:, 0], atol=1e-3)
    assert len(p.crush) == len(p.velocity) == len(p.velocity_time)
    assert p.max_crush_time == pytest.approx(t[np.argmax(x[:, 0])])
    assert p.peak == pytest.approx(30.0, rel=0.01)
    np.testing.assert_allclose(p.velocity, v[:, 0] * 3.6)
    f = pulse_features(p.time / 1000, p.acceleration * G, 50 / 3.6, shape=False)
    assert p.olc == pytest.approx(f["pulse_olc_g"])


@pytest.mark.parametrize("axis, sign, text", [(0, -1.0, "-x"), (1, 1.0, "y"),
                                              (1, -1.0, "-y")])
def test_the_direction_is_that_of_the_initial_velocity(axis, sign, text):
    t, a, v, x = crash()
    want = pulse_from_nodout(output(t, a, v, x), 7)
    t, a, v, x = crash(sign, axis)
    p = pulse_from_nodout(output(t, a, v, x), 7)
    assert p.axis == text
    assert p.olc == pytest.approx(want.olc) and p.max_crush == pytest.approx(
        want.max_crush)
    assert p.acceleration.min() < -25 and p.velocity[0] == pytest.approx(50.0)


def test_other_filters_and_short_records():
    t, a, v, x = crash()
    raw = pulse_from_nodout(output(t, a, v, x), 7, cfc=0)
    np.testing.assert_allclose(raw.acceleration, a[:, 0] * 1000 / G)
    assert raw.cfc == 0
    # The vehicle still moves at the end: no mean deceleration until it stops.
    n = 300
    p = pulse_from_nodout(output(t[:n], a[:n], v[:n], x[:n]), 7)
    assert math.isnan(p.mean) and p.max_crush_time == pytest.approx(t[n - 1])
    n = 100
    p = pulse_from_nodout(output(t[:n], a[:n], v[:n], x[:n]), 7)
    assert math.isnan(p.olc)


# --- Wrong input --------------------------------------------------------------------


def test_clear_errors():
    t, a, v, x = crash()
    nodes = output(t, a, v, x, ids=(7, 9), names={7: "Tunnel"})
    with pytest.raises(ValueError, match="Node 8 is not in nodout. Give one of its "
                                         "nodes: 7 Tunnel, 9"):
        head_from_nodout(nodes, 8)
    with pytest.raises(ValueError, match="Unknown unit_system 'mm-ms-t'"):
        pulse_from_nodout(nodes, 7, unit_system="mm-ms-t")
    with pytest.raises(ValueError, match="does not move at the start"):
        pulse_from_nodout(output(t, a), 7)
    # Milliseconds read as seconds: filtering 120 s would take very long.
    with pytest.raises(ValueError, match="too long for a crash signal"):
        head_from_nodout(nodes, 7, unit_system="mm-s-t")
