"""The dummy, seat and belt tools of the MCP server, and seat belts in binout."""

import re
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("mcp.server.mcpserver")

from crashmetrics.binout import read_binout, write_binout
from crashmetrics.bncap_channels import (
    channels_from_isomme,
    frontal_occupant_from_channels,
)
from crashmetrics.isomme import read_isomme
from crashmetrics.lsdyna_ascii import AsciiOutput
from crashmetrics.mcp_server import CrashTools, SharedFolders
from crashmetrics.synthetic import write_nodout, write_secforc

DATA = Path(__file__).parent / "data"
TEST = "demo/tests/FRONTAL1"


@pytest.fixture(scope="module")
def tools(demo_folder):
    return CrashTools(SharedFolders([demo_folder]))


def value(text, row):
    """The number of a table row."""
    found = re.search(rf"^\| {re.escape(row)}[^|]*\| ([-\d.e+]+)", text, re.M)
    assert found, f"{row} is not in\n{text}"
    return float(found.group(1))


def sections(path, t, forces, names, moments=None):
    """secforc from (time, section, 3) forces and moments."""
    data = {"total_force": np.linalg.norm(forces, axis=2)}
    for k, axis in enumerate("xyz"):
        data[f"{axis}_force"] = forces[:, :, k]
        if moments is not None:
            data[f"{axis}_moment"] = moments[:, :, k]
    write_secforc(path, AsciiOutput("secforc", t, tuple(names), data, names=names))


def half_sine(t, peak, start=20.0, width=40.0):
    phase = (t - start) / width
    return np.where((phase > 0) & (phase < 1), peak * np.sin(np.pi * phase), 0.0)


@pytest.mark.parametrize("position", ["1", "3"])
def test_dummy_values_equal_those_of_the_rating(tools, demo_folder, position):
    """The same channels through the Bharat NCAP inputs."""
    channels = channels_from_isomme(
        read_isomme(demo_folder / "tests" / "FRONTAL1"), position=position)
    o = frontal_occupant_from_channels(channels, filtered=True, pedal_rearward=0)
    at = {"source": TEST, "position": position}
    neck, chest = tools.neck_injury(**at), tools.chest_injury(**at)
    legs = [tools.leg_injury(**at, leg=leg) for leg in ("left", "right")]
    assert value(neck, "Extension moment") == pytest.approx(o.neck_extension, rel=2e-3)
    assert value(neck, "Tension") == pytest.approx(max(o.neck_tension[1]), rel=2e-3)
    assert value(chest, "Deflection") == pytest.approx(o.chest_compression, rel=2e-3)
    assert value(chest, "VC") == pytest.approx(o.viscous_criterion, rel=5e-3)
    for text, femur, knee, index, force in zip(
        legs, o.femur, o.knee_displacement, o.tibia_index, o.tibia_force, strict=True
    ):
        assert value(text, "Femur compression") == pytest.approx(
            -min(femur[1]), rel=2e-3)
        assert value(text, "Knee slider") == pytest.approx(knee, rel=2e-3)
        assert value(text, "Tibia index") == pytest.approx(index, rel=3e-3)
        assert value(text, "Tibia compression") == pytest.approx(force, rel=2e-3)
    assert "CHECK" not in "".join([neck, chest, *legs])


def test_neck_of_a_real_pendulum_run(tmp_path):
    """MIT data (tests/data/lsdyna/helmet): the study gives a neck moment of
    58.271 N m, its unfiltered resultant."""
    tools = CrashTools(SharedFolders([DATA / "lsdyna" / "helmet"]))
    text = tools.neck_injury(
        "helmet/pendulum", "secforc x_force 1", "secforc z_force 1",
        "secforc y_moment 1", at_condyle=True)
    assert value(text, "Flexion moment") == pytest.approx(58.271, rel=0.01)
    assert value(text, "Compression") == pytest.approx(3782, rel=0.01)
    assert "Upper_Neck_Force_INJURY" in text


SYSTEMS = {  # force in N, moment in N m and time in ms, in model units
    "mm-ms-kg": (1e-3, 1.0, 1.0), "mm-s-t": (1.0, 1e3, 1e-3),
    "mm-s-kg": (1e3, 1e6, 1e-3), "m-s-kg": (1.0, 1.0, 1e-3)}


@pytest.mark.parametrize("system", SYSTEMS)
def test_units_and_signs_of_a_section(tmp_path, system):
    force, moment, ms = SYSTEMS[system]
    t = np.arange(0, 100.05, 0.1)
    fx, fz = half_sine(t, 1000.0), half_sine(t, 3000.0)
    my = half_sine(t, -40.0)
    f = np.stack([fx, 0 * t, fz], axis=1)[:, None] * force
    m = np.stack([0 * t, my, 0 * t], axis=1)[:, None] * moment
    (tmp_path / "area" / "run").mkdir(parents=True)
    path = tmp_path / "area" / "run" / "secforc"
    sections(path, t * ms, f, {1: "Neck"}, m)
    tools = CrashTools(SharedFolders([tmp_path / "area"]))
    names = ["secforc x_force 1", "secforc z_force 1", "secforc y_moment 1"]
    text = tools.neck_injury("area/run", *names, unit_system=system)
    assert value(text, "Tension") == pytest.approx(3000, rel=0.01)
    assert value(text, "Shear Fx, positive") == pytest.approx(1000, rel=0.01)
    at_condyle = 40 + 0.01778 * 1000
    assert value(text, "Extension moment") == pytest.approx(at_condyle, rel=0.01)
    assert value(text, "Nij (NTE)") == pytest.approx(
        3000 / 6806 + at_condyle / 135, rel=0.01)
    assert "UN R94 (occupant): neck_extension" in text and "FAIL" in text
    turned = tools.neck_injury(
        "area/run", names[0], f"-{names[1]}", f"- {names[2]}", unit_system=system)
    assert value(turned, "Compression") == pytest.approx(3000, rel=0.01)
    assert value(turned, "Flexion moment") == pytest.approx(40 - 17.78, rel=0.02)
    assert "-(secforc z_force 1 (Neck))" in turned
    femur = tools.leg_injury("area/run", femur_fz=names[1], unit_system=system)
    assert "CHECK THE SIGN of the femur force" in femur
    femur = tools.leg_injury("area/run", femur_fz=f"-{names[1]}", unit_system=system)
    assert value(femur, "Femur compression") == pytest.approx(3000, rel=0.01)
    assert "CHECK" not in femur
    pull = tools.check_un_r17_08_seat(
        "area/run", "seat_back", moment=names[2], broke=False, unit_system=system)
    assert re.search(r"moment_reached\s+40\b", pull) and "FAIL" in pull


def test_filter_ringing_gets_no_time(tools):
    text = tools.neck_injury(TEST, position="3")  # pure tension
    assert re.search(r"^\| Tension \| 1512 N \| 75 \|$", text, re.M)
    assert re.search(r"^\| Compression \| 0\.\d+ N \| - \|$", text, re.M)


def test_neck_after_the_end_does_not_count(tools):
    whole, early = (
        value(tools.neck_injury(TEST, end_ms=end), "Tension") for end in (None, 60))
    assert early < 0.6 * whole


def _two_nodes(folder, x_acceleration_g, step=0.1):
    """T1 (1) and head (2), mm-ms-kg."""
    t = np.arange(0, 100.0, step)
    a = np.zeros((len(t), 2, 3))
    for k, g in enumerate(x_acceleration_g):
        a[:, k, 0] = half_sine(t, g * 9.80665e-3)
    folder.mkdir(parents=True)
    zero = np.zeros_like(a)
    write_nodout(folder / "nodout", t, [1, 2], zero, zero, a)
    return t


def test_nic(tmp_path):
    from crashmetrics.signals import cfc_filter
    from crashmetrics.whiplash import nic

    t = _two_nodes(tmp_path / "area" / "run", (10.0, 2.0))
    tools = CrashTools(SharedFolders([tmp_path / "area"]))
    names = ("nodout x_acceleration 1", "nodout x_acceleration 2")
    text = tools.whiplash_injury("area/run", *names)
    t1, head = (
        cfc_filter(t / 1000, half_sine(t, g * 9.80665), 60) for g in (10.0, 2.0))
    assert value(text, "NIC") == pytest.approx(nic(t / 1000, t1, head), rel=2e-3)
    assert "no end_ms" in text
    shorter = tools.whiplash_injury("area/run", *names, end_ms=30)
    assert value(shorter, "NIC") < value(text, "NIC")
    with pytest.raises(ValueError, match="both t1_ax and head_ax"):
        tools.whiplash_injury("area/run", names[0])
    with pytest.raises(ValueError, match="Give t1_ax"):
        tools.whiplash_injury("area/run")


def test_nkm_and_neck_forces(tools, tmp_path):
    neck = {"neck_fx": "11NECKUP00H3FOXP", "neck_my": "11NECKUP00H3MOYP"}
    text = tools.whiplash_injury(TEST, **neck, neck_fz="11NECKUP00H3FOZP")
    assert value(text, "Tension") == pytest.approx(2100, rel=2e-3)
    assert "Nkm (" in text


def test_chest_with_acceleration_and_scale(tools, tmp_path):
    _two_nodes(tmp_path / "area" / "run", (50.0, 50.0))
    own = CrashTools(SharedFolders([tmp_path / "area"]))
    text = own.chest_injury(
        "area/run", "nodout x_acceleration 1", "nodout x_acceleration 1",
        mm_per_unit=40 / (50 * 9.80665e-3))
    assert value(text, "Deflection") == pytest.approx(40, rel=0.01)
    assert value(text, "Peak acceleration") == pytest.approx(50, rel=0.01)
    clip = value(text, "3 ms clip")
    assert 48 < clip < 50
    assert value(text, "CTI") == pytest.approx(clip / 90 + 40 / 103, rel=0.01)
    wrong = tools.chest_injury(TEST, "-11CHST0000H3DSXP")
    assert "CHECK THE SIGN of the deflection" in wrong
    es2 = tools.chest_injury(TEST, dummy="es2")
    assert "UN R95" in es2 and "UN R94" not in es2
    with pytest.raises(ValueError, match="x acceleration"):
        own.chest_injury("area/run", "nodout x_displacement 1", "nodout x_velocity 1")
    with pytest.raises(ValueError, match="x acceleration"):
        tools.chest_injury(TEST, acceleration="11HEAD0000H3ACZP")


def test_missing_channels_are_asked_for(tools):
    run = "demo/runs/loop1"
    with pytest.raises(ValueError, match="upper neck section"):
        tools.neck_injury(run)
    with pytest.raises(ValueError, match="No leg channel"):
        tools.leg_injury(run)
    with pytest.raises(ValueError, match="tibia index needs"):
        tools.leg_injury(run, tibia_fz="secforc z_force 11")
    with pytest.raises(ValueError, match="0 channels match"):
        tools.neck_injury(TEST, position="6")


def test_a_coarse_interval_is_noticed(tmp_path):
    _two_nodes(tmp_path / "area" / "run", (10.0, 2.0), step=2.5)
    tools = CrashTools(SharedFolders([tmp_path / "area"]))
    text = tools.whiplash_injury(
        "area/run", "nodout x_acceleration 1", "nodout x_acceleration 2")
    assert "CHECK THE OUTPUT INTERVAL" in text


# --- Regulations --------------------------------------------------------------


def _pull(folder, torso, lower, hold):
    t = np.arange(0, 400.5, 1.0)
    shape = np.interp(t, [0, 50, 50 + hold, 60 + hold], [0, 1, 1, 0])
    f = np.zeros((len(t), 2, 3))
    f[:, 0, 0], f[:, 1, 0] = -torso * shape / 1000, lower * shape / 1000
    folder.mkdir(parents=True)
    sections(folder / "secforc", t, f, {1: "Torso block", 2: "Lap block"})
    x = np.zeros((len(t), 1, 3))
    x[:, 0] = (300.0, 0.0, 600.0)
    x[:, 0, 0] -= 100 * shape
    d = x - x[0]
    write_nodout(folder / "nodout", t, [7], d, 0 * d, 0 * d, coordinates=x)


def test_un_r14_anchorages(tmp_path):
    area = tmp_path / "area"
    _pull(area / "good", 13_600, 13_600, 250)
    _pull(area / "short", 13_600, 13_600, 100)
    tools = CrashTools(SharedFolders([area]))
    forces = {"torso": "secforc x_force 1", "lower": "secforc x_force 2"}
    good = tools.check_un_r14_09_anchorages("area/good", forces)
    assert "UN R14 09 series (anchorages): PASS" in good and "13500 N" in good
    assert "(anchorages): FAIL" in tools.check_un_r14_09_anchorages(
        "area/short", forces)
    placed = {"upper_anchorage_node": 7, "forward": "-x"}
    behind = tools.check_un_r14_09_anchorages(
        "area/good", forces, r_point=[0, 0, 0], **placed)
    assert "(anchorages): PASS" in behind
    before = tools.check_un_r14_09_anchorages(
        "area/good", forces, r_point=[500, 0, 0], **placed)
    assert "(anchorages): FAIL" in before
    for bad, message in (
        ({"torso": forces["torso"]}, "both torso and lower"),
        ({**forces, "lap": forces["lower"]}, "or lap"),
        ({**forces, "seat": forces["lower"]}, "seat_mass_kg"),
    ):
        with pytest.raises(ValueError, match=message):
            tools.check_un_r14_09_anchorages("area/good", bad)
    with pytest.raises(ValueError, match="r_point"):
        tools.check_un_r14_09_anchorages("area/good", forces, upper_anchorage_node=7)
    with pytest.raises(ValueError, match="Node 8"):
        tools.check_un_r14_09_anchorages(
            "area/good", forces, upper_anchorage_node=8, r_point=[0, 0, 0],
            forward="-x")


def test_un_r17_seat(tools, tmp_path):
    run, pulse = "demo/runs/loop1", "nodout x_acceleration 2001"
    held = tools.check_un_r17_08_seat(run, "deceleration", acceleration=pulse)
    assert "(2 not assessed)" in held
    whole = tools.check_un_r17_08_seat(
        run, "deceleration", acceleration=pulse, broke=False)
    assert "PASS\n" in whole
    head = tools.check_un_r17_08_seat(
        run, "energy_dissipation", acceleration="nodout x_acceleration 1001")
    assert "time_above_80g" in head and head.count("Channel:") == 3
    t = np.arange(0, 100.5, 0.5)
    m = np.zeros((len(t), 1, 3))
    m[:, 0, 1] = 400 * t / 100
    f = np.zeros_like(m)
    f[:, 0, 0] = 0.9 * t / 100
    (tmp_path / "area" / "run").mkdir(parents=True)
    sections(tmp_path / "area" / "run" / "secforc", t, f, {1: "R"}, m)
    x = np.zeros((len(t), 1, 3))
    x[:, 0, 0] = t
    write_nodout(tmp_path / "area" / "run" / "nodout", t, [5], x, 0 * x, 0 * x)
    own = CrashTools(SharedFolders([tmp_path / "area"]))
    given = {"moment": "secforc y_moment 1", "displacement": "nodout x_displacement 5"}
    rest = own.check_un_r17_08_seat(
        "area/run", "head_restraint", **given, force="secforc x_force 1", broke=False)
    assert "(head restraint): PASS" in rest and re.search(r"373Nm\s+93\.25", rest)
    with pytest.raises(ValueError, match="needs displacement"):
        own.check_un_r17_08_seat("area/run", "head_restraint", moment=given["moment"])


def test_values_against_limits(tools):
    pole = tools.check_un_r135_01_occupant(hic36=900, pubic_force_n=3400)
    assert "UN R135" in pole and "FAIL" in pole and "4 not assessed" in pole
    head = tools.check_ais_100_rev1_headform([640, 980], [1650])
    assert "PASS" in head and "980" in head and "1650" in head
    assert "FAIL" in tools.check_ais_100_rev1_headform([1001])
    areas = tools.check_ais_100_rev1_headform(
        child_area=10, adult_area=5, hic1000_child_area=4, hic1000_adult_area=5)
    assert "Size of the HIC1000 zone: FAIL" in areas
    with pytest.raises(ValueError, match="all four areas"):
        tools.check_ais_100_rev1_headform(child_area=10)
    with pytest.raises(ValueError, match="Give the HIC"):
        tools.check_ais_100_rev1_headform()


# --- Seat belts in binout -----------------------------------------------------


def test_seat_belts_in_a_binout(tmp_path):
    """As in a public Hybrid III run (LS-DYNA 971): belts, slip rings and
    retractors with ID lists of their own."""
    folders = {"/sbtout/metadata": {
        "title": "belts", "belt_ids": np.array([90, 91, 92]),
        "slipring_ids": np.array([1, 2]), "retractor_ids": np.array([1])}}
    for k in range(3):
        folders[f"/sbtout/d{k + 1:06d}"] = {
            "time": np.array([float(k)]),
            "belt_force": np.array([1.0, 2.0, 3.0]) * k,
            "belt_length": np.array([10.0, 20.0, 30.0]),
            "ring_slip": np.array([4.0, 5.0]) * k,
            "retractor_pull_out": np.array([6.0 * k]),
            "retractor_force": np.array([7.0 * k])}
    folders["/jntforc/joints/metadata"] = {"title": "", "ids": np.array([3])}
    folders["/jntforc/joints/d000001"] = {
        "time": np.array([0.0]), "x_force": np.array([1.0])}
    (tmp_path / "area" / "run").mkdir(parents=True)
    write_binout(tmp_path / "area" / "run" / "binout", folders)
    s = read_binout(tmp_path / "area" / "run").output("sbtout")
    assert set(s.ids) == {1, 2, 90, 91, 92} and not s.totals
    assert s.channel("belt_force", 92).tolist() == [0, 3, 6]
    assert s.channel("ring_slip", 2).tolist() == [0, 5, 10]
    assert s.channel("retractor_pull_out", 1).tolist() == [0, 6, 12]
    assert s.channel("retractor_force", 1).tolist() == [0, 7, 14]
    assert np.isnan(s.channel("belt_force", 1)).all()
    tools = CrashTools(SharedFolders([tmp_path / "area"]))
    assert "has: jntforc, sbtout." in tools.list_channels("area/run")
    assert "max 6 " in tools.channel_values("area/run", "sbtout belt_force 92")
