"""d3plot reader and analyses: a toy run with prescribed answers, the traps of
file families, and real LS-DYNA runs."""

from __future__ import annotations

import base64
import csv
import gzip
import re
import shutil
import xml.etree.ElementTree as ET
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from crashmetrics.d3plot import (
    D3Elements,
    D3State,
    UnsupportedD3plot,
    compare_parts,
    comparison_table,
    find_d3plot,
    hot_spot_table,
    hot_spots,
    intrusion_map,
    main,
    part_table,
    read_d3plot,
    run_features,
    write_d3plot,
    write_npz,
    write_vtu,
)
from crashmetrics.d3plot._geometry import connected, element_centres
from crashmetrics.d3plot.synthetic import (
    VARIANTS,
    FootwellModel,
    footwell_model,
    write_footwell_run,
)

REAL = Path(__file__).parent / "data" / "lsdyna" / "ansys_example_data"


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    out = tmp_path_factory.mktemp("d3plot")
    write_footwell_run(out / "base")
    write_footwell_run(out / "thick", "thicker_toe_board")
    return out


@pytest.fixture(scope="module")
def run(folder):
    return read_d3plot(folder / "base" / "d3plot")


@pytest.fixture(scope="module")
def model():
    return footwell_model()


def unpack(name: str, target: Path) -> Path:
    """The gzipped files of a real run, unpacked."""
    target.mkdir(parents=True, exist_ok=True)
    for p in sorted((REAL / name).glob("*.gz")):
        (target / p.stem).write_bytes(gzip.decompress(p.read_bytes()))
    return target / "d3plot"


# --- Reading the toy run ------------------------------------------------------------


def test_summary_and_parts(run):
    text = run.summary()
    assert "crashmetrics toy footwell, baseline (not LS-DYNA output)" in text
    assert "21 states, time 0 to 100" in text
    assert "1420 nodes, 64 solids, 25 beams, 1152 shells" in text
    assert "part 120: Toe board, 240 shells" in text
    assert "strain tensor, thickness; deleted elements" in text
    assert run.parts[150].elements == {"beam": 25}
    assert run.parts[130].label == "Front rail LH (130)"
    assert run.select_parts("front rail*") == [130, 131]
    assert run.kinds == ("solid", "beam", "shell")
    assert "... 7 parts in total" in run.summary(parts=3)
    assert run.nearest_state(52) == 10
    with pytest.raises(KeyError, match="No part title matches"):
        run.select_parts("Bonnet*")


def test_motion(run, model):
    x0, ids, elements = model._mesh
    np.testing.assert_allclose(run.nodes, x0, atol=1e-4)
    np.testing.assert_array_equal(run.node_ids, ids)
    np.testing.assert_array_equal(run.elements("solid").nodes, elements["solid"].nodes)
    for state in (0, 7, 20):
        want = model.coordinates(5.0 * state)
        still = run.part_nodes([100, 110, 120, 140])
        np.testing.assert_allclose(run.coordinates(state)[still], want[still],
                                   atol=2e-4)
        np.testing.assert_allclose(run.displacement(state, parts=120),
                                   (want - x0)[run.part_nodes(120)], atol=3e-4)
    nodes = [120120, 100001, 110003]
    history = run.node_history(nodes)
    assert history.shape == (21, 3, 3)
    rows = run.node_rows(nodes)
    np.testing.assert_allclose(history[9], model.coordinates(45.0)[rows], atol=2e-4)
    np.testing.assert_array_equal(run.node_history(120120), history[:, 0])
    speed = run.velocity(6, nodes=100001)[0]
    h = 1e-3
    want = (model.coordinates(30 + h) - model.coordinates(30 - h)) / (2 * h)
    np.testing.assert_allclose(speed, want[run.node_rows(100001)[0]], atol=1e-5)
    # The order of the nodes asked for is kept, also far apart.
    np.testing.assert_array_equal(run.coordinates(3, nodes=nodes[::-1]),
                                  run.coordinates(3, nodes=nodes)[::-1])
    # A node asked for twice, two rows below the next one.
    twice = run.node_ids[[40, 40, 42]]
    np.testing.assert_array_equal(run.coordinates(3, nodes=twice),
                                  run.coordinates(3)[[40, 40, 42]])
    with pytest.raises(ValueError, match="nodes or parts"):
        run.coordinates(nodes=1, parts=120)
    with pytest.raises(KeyError, match="No node 5, 6 in this"):
        run.coordinates(nodes=[5, 6])
    with pytest.raises(IndexError, match="21 states"):
        run.coordinates(21)
    with pytest.raises(ValueError, match="no acceleration"):
        run.acceleration()
    with pytest.raises(ValueError, match="quantity must be"):
        run.node_history(nodes, "force")


def test_element_values(run, model):
    want = model.strain(45.0)
    np.testing.assert_allclose(run.plastic_strain("shell", 9), want, atol=1e-7)
    for point, share in (("mid", 0.6), ("inner", 0.85), ("outer", 1.0), (2, 0.85),
                         ("mean", 2.45 / 3), ("min", 0.6)):
        np.testing.assert_allclose(run.plastic_strain("shell", 9, point=point),
                                   share * want, atol=1e-7)
    rail = run.plastic_strain("shell", 9, parts="Front rail LH")
    np.testing.assert_array_equal(
        rail, run.plastic_strain("shell", 9)[run.elements("shell").part_ids == 130])
    np.testing.assert_allclose(run.values("thinning", state=9), 50 * want, atol=1e-4)
    sigma = np.where(want > 0, 0.35 + 0.45 * np.sqrt(want), 0)
    np.testing.assert_allclose(run.von_mises("shell", 9), sigma, atol=1e-6)
    np.testing.assert_allclose(run.values("pressure", "shell", 9, point="outer"),
                               -sigma / 3, atol=1e-6)
    np.testing.assert_allclose(run.values("max_shear_stress", "shell", 9), sigma / 2,
                               atol=1e-6)
    high = want > 0.01
    np.testing.assert_allclose(
        run.values("triaxiality", "shell", 9, point="inner")[high], -1 / 3, atol=1e-5)
    np.testing.assert_allclose(run.values("max_principal_strain", "shell", 9), want,
                               atol=1e-6)
    np.testing.assert_allclose(
        run.values("min_principal_strain", "shell", 9, point="inner"), -0.85 * want,
        atol=1e-6)
    np.testing.assert_allclose(run.strain("shell", 9, point="outer")[:, 1], want,
                               atol=1e-6)
    assert run.stress("shell", 9, point="all").shape == (1152, 3, 6)
    np.testing.assert_allclose(run.values("axial_force", state=9), model.weld_force(45),
                               atol=1e-6)
    np.testing.assert_allclose(run.values("shear_force", state=9),
                               0.3 * model.weld_force(45), atol=1e-6)
    history = run.element_history([120091, 130169], "plastic_strain", "shell")
    assert history.shape == (21, 2)
    assert np.isnan(history[-1, 1]) and np.isfinite(history[10, 1])
    np.testing.assert_array_equal(run.element_history(120091, kind="shell"),
                                  history[:, 0])


def test_wrong_requests_say_what_exists(run):
    with pytest.raises(ValueError, match="exists for solid and shell elements"):
        run.plastic_strain()
    with pytest.raises(ValueError, match="stored: axial_force"):
        run.values("plastic_strain", "beam")
    with pytest.raises(ValueError, match="No 'damage' in this file"):
        run.values("damage")
    with pytest.raises(ValueError, match="Unknown element type"):
        run.values("plastic_strain", "brick")
    with pytest.raises(ValueError, match="Unknown element type"):
        run.elements("brick")
    with pytest.raises(ValueError, match="point must be 1 to 3"):
        run.plastic_strain("shell", point=4)
    with pytest.raises(ValueError, match="point must be 'max'"):
        run.plastic_strain("shell", point="top")
    with pytest.raises(ValueError, match="inner and the outer surface"):
        run.strain("shell", point="mid")
    with pytest.raises(ValueError, match="no maximum"):
        run.stress("shell", point="max")
    with pytest.raises(ValueError, match="one point"):
        run.peaks(point="all")
    with pytest.raises(ValueError, match="the least compressive one"):
        run.peaks("min_principal_stress", kinds="shell")
    with pytest.raises(ValueError, match="one point"):
        run.element_history(1, "von_mises", "shell", "all")
    with pytest.raises(ValueError, match="'part' or 'element'"):
        run.max_plastic_strain(by="node")
    with pytest.raises(KeyError, match="No shell element 7 in"):
        run.element_history(7, kind="shell")


def test_failed_elements(run, model):
    """Shells fail at the strain limit, welds at the force limit."""
    f = run.failed_elements()
    times = np.arange(21) * 5.0
    shells = run.elements("shell")
    over = np.array([model.strain(t) >= model.failure_strain for t in times])
    first = np.where(over.any(axis=0), times[over.argmax(axis=0)], np.inf)
    want = {int(i): t for i, t in zip(shells.ids, first) if np.isfinite(t)}
    got = {int(f.element_ids[i]): f.time[i] for i in range(len(f))
           if f.kind(i) == "shell"}
    assert got == want and len(got) == 16
    np.testing.assert_allclose(f.time - f.time_before, 5.0)
    rows = f.by_part()
    assert [(r.name, r.failed, r.elements) for r in rows] == [
        ("Front rail LH", 16, 192), ("Floor welds", 5, 25)]
    assert rows[1].share == pytest.approx(20.0)
    assert (rows[0].first, rows[0].last) == (50.0, 55.0)
    assert f.count_at([0, 50, 55, 100]).tolist() == [0, 8, 21, 21]
    assert "| Floor welds (150) | 5 | 25 | 20.0 % | 55 | 55 |" in f.table()
    none = run.failed_elements("Toe board")
    assert len(none) == 0 and "(none)" in none.table()
    assert np.isnan(run.plastic_strain("shell")).sum() == 16
    assert run.alive("shell", parts=130).sum() == 176


def test_peaks_keep_the_value_before_failure(run, model):
    peaks = run.peaks("plastic_strain", kinds="shell")
    times = np.arange(21) * 5.0
    eps = np.array([model.strain(t) for t in times])
    eps[eps >= model.failure_strain] = 0.0          # deleted from then on
    np.testing.assert_allclose(peaks.value, eps.max(axis=0), atol=1e-7)
    worst = peaks.by_part()
    assert [r.value for r in worst] == sorted((r.value for r in worst), reverse=True)
    assert worst[0].part_id == 130 and worst[0].value < model.failure_strain
    assert worst[0].time < 55
    assert run.max_plastic_strain()[1].part_id == 130     # after the foam
    assert len(run.max_plastic_strain(by="element")) == 1216
    top = peaks.top(3)
    assert top[0] == worst[0]
    assert len(peaks.top(5000)) == len(peaks)
    last = run.peaks("plastic_strain", kinds="shell", states=-1)
    assert np.isnan(last.value).sum() == 16
    assert "| Toe board (120) | 0.163 | shell 120091 | 60 |" in peaks.table()
    assert peaks.table(top=None).count("\n") == 6
    with pytest.raises(ValueError, match="at least one state"):
        run.peaks(states=[])


def test_energies_feed_the_load_path_tools(run):
    from crashmetrics.loadpath import CrashRun, energy_ranking

    parts = run.part_energies()
    total = run.global_energies()
    np.testing.assert_allclose(parts.internal.sum(axis=1), total.internal, rtol=1e-6)
    assert parts.part_names[120] == "Toe board"
    ranking = energy_ranking(CrashRun("toy", parts))
    assert ranking.rows[0].name == "Front rail LH"
    # The shells' energy density gives the same: summed over the part.
    energy = run.values("energy", state=-1, parts=120).sum()
    assert energy == pytest.approx(parts.internal[-1, 2], rel=1e-5)


def test_verify(run):
    checks = run.verify()
    assert [c.name for c in checks] == [
        "first state against the geometry",
        "internal energy: parts against model",
        "shell energy: elements against part",
        "table of deleted elements",
    ]
    assert all(c.passed for c in checks)
    assert "21 of 1241 elements deleted" in checks[-1].detail


def test_verify_finds_a_wrong_reading(tmp_path):
    """Files whose data contradict each other, as after reading a wrong place."""
    x = np.array([[0.0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]])
    shell = D3Elements("shell", np.array([7]), np.array([3]), np.array([[0, 1, 2, 3]]))
    zero = {"energy_density": [0.0], "thickness": [2.0]}
    full = {"energy_density": [0.5], "thickness": [2.0]}      # 0.5 x 2 x 100 = 100

    def failing(name, first=x, energy=None, total=1.0):
        folder = tmp_path / name
        folder.mkdir()
        states = [D3State(0.0, first, shell=zero),
                  D3State(1.0, x, shell=full, internal_energy=energy or {})]
        write_d3plot(folder / "d3plot", x, [shell], states)
        d3 = read_d3plot(folder)
        file, at = d3._db.places[1]
        words = np.fromfile(d3.files[file], "<f4")
        words[at + 2] *= total                    # time, kinetic, internal energy
        words.tofile(d3.files[file])
        return [c.name for c in read_d3plot(folder).verify() if not c.passed]

    assert failing("right") == []
    wrong = failing("shell", energy={3: 120.0})
    assert wrong == ["shell energy: elements against part"]
    assert failing("model", total=1.5) == ["internal energy: parts against model"]
    assert failing("nodes", first=x[:, ::-1]) == ["first state against the geometry"]


def test_double_precision(tmp_path, run):
    d3 = read_d3plot(write_footwell_run(tmp_path, precision="double", states=6))
    assert d3.precision == "double"
    parts = [100, 110, 120]
    np.testing.assert_allclose(d3.coordinates(3, parts=parts),
                               run.coordinates(12, parts=parts), atol=2e-4)
    model = footwell_model()
    assert intrusion_map(
        d3, 120, reference_parts=100, direction="-x"
    ).peak.dynamic == pytest.approx(model.intrusion(model.footrest_node, 60), abs=1e-9)


# --- Intrusion map --------------------------------------------------------------


def test_intrusion_map_finds_the_prescribed_intrusion(run, model):
    """Every node of the toe board, under 540 mm of travel, pitch and yaw."""
    m = intrusion_map(run, "Toe board", reference_parts="Rear floor", direction="-x")
    want = np.array([model.intrusion(int(i), 60.0) for i in m.node_ids])
    np.testing.assert_allclose(m.dynamic, want, atol=2e-3)
    np.testing.assert_allclose(m.static, 0.85 * want, atol=2e-3)
    assert set(m.time[want > 1].tolist()) == {60.0}
    assert m.peak.node_id == model.footrest_node
    assert m.reference == "Rear floor (100)" and m.reference_error < 1e-3
    points = m.at({"footrest": model.footrest_node, "tunnel": (352.0, 0.0, 93.0)})
    assert [p.node_id for p in points] == [model.footrest_node, model.tunnel_node]
    assert points[1].dynamic == pytest.approx(model.intrusion(model.tunnel_node, 60),
                                              abs=2e-3)
    text = m.summary()
    assert "largest dynamic 140.0 at time 60, node 120120" in text
    assert "along -x, relative to Rear floor (100)" in text
    with pytest.raises(KeyError, match="node 1 is not in the map"):
        m.at({"x": 1})
    with pytest.raises(ValueError, match="three coordinates"):
        m.at({"x": (1.0, 2.0)})


def test_intrusion_without_reference_is_vehicle_motion(run):
    m = intrusion_map(run, 120, direction="-x")
    assert m.reference == "the global system"
    assert m.static.min() < -400


def test_intrusion_map_agrees_with_intrusion(run):
    """The same node through `intrusion` with the history of the node."""
    from crashmetrics.intrusion import intrusion

    reference = [100001, 100013, 100105, 100117, 100060]
    track = np.moveaxis(run.node_history(reference), 1, 0)
    one = intrusion(run.node_history(120120), track, run.time, "-x")
    m = intrusion_map(run, 120, reference_nodes=reference, direction="-x")
    assert m.reference == "5 nodes"
    point = m.at({"n": 120120})[0]
    assert point.dynamic == pytest.approx(one.along_dynamic, abs=1e-9)
    assert point.static == pytest.approx(one.along_static, abs=1e-9)
    nodout = run.node_output([120120])
    np.testing.assert_array_equal(
        np.column_stack([nodout.channel(f"{c}_coordinate", 120120) for c in "xyz"]),
        run.node_history(120120))
    assert "x_velocity" in nodout.data and "x_acceleration" not in nodout.data


def test_resultant_other_directions_and_states(run, model):
    both = intrusion_map(run, 120, reference_parts=100)
    x = model.intrusion(model.footrest_node, 60)
    assert both.peak.dynamic == pytest.approx(np.hypot(x, 0.25 * x), abs=2e-3)
    assert "resultant" in both.summary()
    up = intrusion_map(run, 120, reference_parts=100, direction=(0, 0, 2.0))
    assert up.peak.dynamic == pytest.approx(0.25 * x, abs=2e-3)
    assert "along z" in up.summary()
    early = intrusion_map(run, 120, reference_parts=100, direction="-x",
                          states=range(9))
    assert early.peak.dynamic == pytest.approx(
        model.intrusion(model.footrest_node, 40), abs=2e-3)
    skew = intrusion_map(run, 120, reference_parts=100, direction=(-1, 0, 1))
    assert "along (-0.707, 0, 0.707)" in skew.summary()


def test_reference_errors(run):
    with pytest.raises(ValueError, match="not both"):
        intrusion_map(run, 120, reference_parts=100, reference_nodes=[1, 2, 3])
    with pytest.raises(ValueError, match="at least three"):
        intrusion_map(run, 120, reference_nodes=[100001, 100002])
    with pytest.raises(ValueError, match="one line"):
        intrusion_map(run, 120, reference_nodes=[100001, 100002, 100003])


def test_grid_is_seen_from_the_occupants(run):
    m = intrusion_map(run, 120, reference_parts=100, direction="-x")
    lines = m.grid(rows=4, columns=5).split("\n")
    assert lines[0].startswith("| z | y 600 to 360 | y 360 to 120 |")
    assert lines[2].startswith("| 340 to 453 |")
    cells = [[c.strip() for c in line.split("|")[2:-1]] for line in lines[2:]]
    assert cells[2][1] == "140" and cells[3][2] == "72"
    assert max(int(c) for row in cells for c in row) == 140
    static = m.grid(rows=1, columns=1, static=True)
    assert "| 119 |" in static
    # x to the right if the view is along z, seen from below for "up".
    up = intrusion_map(run, 110, reference_parts=100, direction="z").grid(2, 2)
    assert up.startswith("| x | y")


def test_area_above(run):
    m = intrusion_map(run, 120, reference_parts=100, direction="-x")
    assert m.area_above(0.0) == pytest.approx(1200 * np.hypot(260, 450), rel=1e-6)
    assert m.area_above(1000.0) == 0
    large, small = m.area_above(50.0), m.area_above(50.0, static=True)
    assert 0 < small < large
    mean = m.dynamic[m.shells].mean(axis=1)
    assert large == pytest.approx(m.areas[mean >= 50].sum())


def test_map_files(run, tmp_path):
    m = intrusion_map(run, 120, reference_parts=100, direction="-x")
    rows = list(csv.DictReader(m.to_csv(tmp_path / "map.csv").open()))
    assert len(rows) == 275
    assert max(float(r["dynamic"]) for r in rows) == pytest.approx(140.012, abs=2e-3)
    svg = m.to_svg(tmp_path / "map.svg", unit="mm").read_text(encoding="utf-8")
    root = ET.fromstring(svg)
    space = "{http://www.w3.org/2000/svg}"
    polygons = root.findall(f"{space}polygon")
    assert len(polygons) == 240
    assert "140 mm, node 120120" in svg and "125 and more" in svg
    values = [int(p.find(f"{space}title").text.split()[0]) for p in polygons]
    fills = {}
    for v, p in zip(values, polygons):
        fills.setdefault(p.get("fill"), []).append(v)
    # Bands do not overlap: a colour always means the same range.
    ranges = sorted((min(v), max(v)) for v in fills.values())
    assert all(a[1] <= b[0] for a, b in zip(ranges, ranges[1:]))
    svg = m.to_svg(tmp_path / "b.svg", bands=(100, 50), static=True, title="A & B")
    text = svg.read_text(encoding="utf-8")
    assert "A &amp; B" in text and "50 to 100" in text and "below 50" in text
    with pytest.raises(ValueError, match="At most"):
        m.to_svg(tmp_path / "c.svg", bands=range(1, 20))
    with pytest.raises(ValueError, match="no shells"):
        intrusion_map(run, 140).to_svg(tmp_path / "d.svg")


def test_the_nearer_panel_is_drawn_in_front(tmp_path):
    """Two panels behind each other: the one nearer to the occupants covers
    the other one, whichever comes first in the file."""
    square = np.array([[0.0, 0, 0], [0, 100, 0], [0, 100, 100], [0, 0, 100]])
    nodes = np.concatenate([square, square + [50.0, 0, 0]])
    shells = D3Elements("shell", np.array([1, 2]), np.array([1, 2]),
                        np.arange(8).reshape(2, 4))
    states = [D3State(0.0, nodes), D3State(1.0, nodes - np.repeat(
        [[10.0, 0, 0], [30.0, 0, 0]], 4, axis=0))]
    d3 = read_d3plot(write_d3plot(tmp_path / "d3plot", nodes, [shells], states)[0])
    for direction, front in (("-x", "10 mm"), ("x", "-30 mm")):
        m = intrusion_map(d3, [1, 2], direction=direction)
        picture = m.to_svg(tmp_path / "m.svg", bands=(5, 20), static=True)
        svg = picture.read_text(encoding="utf-8")
        titles = [t.text for t in
                  ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}title")]
        assert len(titles) == 2 and titles[-1] == front


def test_nodes_without_elements_do_not_count(run, model):
    """The nodes between two failed rows of the rail fly off: 477 mm."""
    m = intrusion_map(run, 130, reference_parts=100)
    free = np.isnan(m.static)
    assert free.sum() == 8
    assert m.peak.dynamic == pytest.approx(model.rail_crush, abs=2e-3)
    raw = np.linalg.norm(run.displacement(-1, parts=130), axis=1)
    assert np.all(np.isfinite(raw)) and np.isfinite(m.dynamic[free]).all()
    table = part_table(run, reference_parts=100)
    assert table.row(130).displacement == pytest.approx(model.rail_crush, abs=2e-3)


def _plate_run(folder):
    """A plate that moves 100 mm and turns 30 degrees as the reference; its
    corner element fails and the corner node flies off. A quadrilateral, a
    triangle and a tetrahedron beside it are pushed 20 mm along their z."""
    x, y = np.meshgrid(np.arange(4) * 10.0, np.arange(4) * 10.0, indexing="ij")
    plate = np.column_stack([x.ravel(), y.ravel(), np.zeros(16)])
    i = (np.arange(3)[:, None] * 4 + np.arange(3)).ravel()
    more = np.array([[50.0, 0, 0], [60, 0, 0], [60, 10, 0], [50, 10, 0], [55, 20, 0],
                     [55, 5, 8]])
    nodes = np.concatenate([plate, more])
    shells = D3Elements(
        "shell", np.arange(1, 12), np.array([1] * 9 + [2, 2]),
        np.concatenate([np.column_stack([i, i + 4, i + 5, i + 1]),
                        [[16, 17, 18, 19], [19, 18, 20, 20]]]))
    solid = D3Elements("solid", np.array([20]), np.array([3]),
                       np.array([[16, 17, 18, 21, 21, 21, 21, 21]]))
    states = []
    for k in range(3):
        moved = nodes.copy()
        moved[16:19, 2] += 10.0 * k                       # three corners of the first
        angle = np.radians(15.0 * k)
        turn = np.array([[1, 0, 0], [0, np.cos(angle), -np.sin(angle)],
                         [0, np.sin(angle), np.cos(angle)]])
        moved = moved @ turn.T + [50.0 * k, 0, 0]
        alive = np.ones(11, dtype=bool)
        if k:
            alive[0] = False                              # nodes 0, 4, 5, 1
            moved[0] += [0, 0, 400.0 * k]                 # only node 0 is free
        states.append(D3State(5.0 * k, moved, shell={"alive": alive}))
    return write_d3plot(folder / "d3plot", nodes, [solid, shells], states,
                        precision="double")[0]


def test_reference_nodes_that_fly_off_are_left_out(tmp_path):
    d3 = read_d3plot(_plate_run(tmp_path))
    m = intrusion_map(d3, 2, reference_parts=1, direction="z")
    np.testing.assert_allclose(m.dynamic, [20, 20, 20, 0, 0], atol=1e-9)
    assert m.reference_error < 1e-9
    # Means over the shells: a triangle has three corners, not four.
    np.testing.assert_allclose(m._per_shell(False), [15.0, 20.0 / 3], atol=1e-9)
    assert m.area_above(7.0) == pytest.approx(100.0)
    assert m.area_above(6.0) == pytest.approx(150.0)


def test_vtu_triangles_and_tetrahedra(tmp_path):
    d3 = read_d3plot(_plate_run(tmp_path))
    v = _vtu(write_vtu(d3, tmp_path / "x", quantities=())[0])
    assert v["types"].tolist() == [10] + [9] * 9 + [5]
    assert v["offsets"].tolist() == [4, *range(8, 41, 4), 43]
    assert v["connectivity"][:4].tolist() == [16, 17, 18, 21]
    assert v["connectivity"][-3:].tolist() == [19, 18, 20]


# --- Hot spots --------------------------------------------------------------------


def test_hot_spots_are_places(run, model):
    spots = hot_spots(run, threshold=0.1, kinds="shell")
    assert [(s.part_id, s.elements, s.failed) for s in spots] == [
        (130, 96, 16), (131, 88, 0), (120, 4, 0), (130, 16, 0), (131, 16, 0),
        (120, 4, 0)]
    toe = [s for s in spots if s.part_id == 120]
    x0 = run.nodes
    for spot, node in zip(toe, (model.footrest_node, model.tunnel_node)):
        d = np.array(spot.position) - x0[run.node_rows(node)[0]]
        assert np.linalg.norm(d) < 45                  # within the 50 mm mesh
    # The start: the first output time at which the worst element reaches it.
    history = run.element_history(toe[0].element_id, kind="shell")
    assert toe[0].start == run.time[np.argmax(history >= 0.1)]
    table = hot_spot_table(spots)
    assert "| 3 | Toe board (120) | 0.163 | shell 120091 | 391, 325, 160 |" in table
    assert len(hot_spots(run, threshold=0.1, kinds="shell", top=2)) == 2
    assert hot_spots(run, threshold=5.0) == []
    default = hot_spots(run, parts=120)                # half of the highest value
    assert len(default) == 2 and default[1].value > 0.5 * default[0].value


def test_hot_spots_reuse_peaks(run):
    peaks = run.peaks("thinning")
    a = hot_spots(run, "thinning", 5.0, peaks=peaks)
    assert a == hot_spots(run, "thinning", 5.0)
    with pytest.raises(ValueError, match="holds thinning"):
        hot_spots(run, peaks=peaks)


def test_connected_groups():
    chain = np.column_stack([np.arange(50), np.arange(1, 51)])
    order = np.random.default_rng(3).permutation(50)
    assert set(connected(chain[order]).tolist()) == {0}
    apart = np.array([[0, 1], [5, 6], [1, 2], [6, 7], [9, 9]])
    assert connected(apart).tolist() == [0, 1, 0, 1, 2]
    assert len(connected(np.zeros((0, 4), dtype=int))) == 0


def test_element_centres_count_repeated_nodes_once():
    x = np.array([[0.0, 0, 0], [3, 0, 0], [0, 3, 0], [3, 3, 0]])
    nodes = np.array([[0, 1, 2, 2], [0, 1, 3, 2]])
    np.testing.assert_allclose(element_centres(x, nodes), [[1, 1, 0], [1.5, 1.5, 0]])


# --- Parts, runs, features ------------------------------------------------------


def test_failure_flags_of_composites_are_no_plastic_strain(tmp_path):
    """A bird strike run on a composite plate has 1, 0 and -1 per ply in the
    place of the plastic strain (checked locally)."""
    x = np.array([[0.0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0], [20, 0, 0],
                  [20, 10, 0]])
    corners = np.array([[0, 1, 2, 3], [1, 4, 5, 2], [0, 1, 2, 3], [1, 4, 5, 2]])
    shells = D3Elements("shell", np.arange(1, 5), np.array([1, 1, 2, 2]), corners)
    flags = [[1, 1, 0], [1, 0, -1]]
    failing = [[1, 0.5, 0], [0, 0, -1]]
    states = [
        D3State(0.0, x, shell={"plastic_strain": [*flags, [1, 0, 0], [0, 1.3, 0]]}),
        D3State(1.0, x, shell={"plastic_strain": [*failing, [1.2, 0, 0], [0, 1.4, 0]]}),
    ]
    d3 = read_d3plot(write_d3plot(tmp_path / "d3plot", x, [shells], states)[0])
    peaks = d3.peaks()
    np.testing.assert_allclose(peaks.value, [np.nan, np.nan, 1.2, 1.4], rtol=1e-6)
    assert [p.part_id for p in d3.max_plastic_strain()] == [2]
    assert sum("as composite materials write it" in n for n in d3.notes) == 1
    assert d3.notes[-1].startswith("Part 1: ")
    np.testing.assert_allclose(d3.plastic_strain(state=1), [1, 0, 1.2, 1.4], rtol=1e-6)
    (spot,) = hot_spots(d3, threshold=0.1)
    assert spot.part_ids == (2,)
    table = part_table(d3)
    assert np.isnan(table.row(1).plastic_strain)
    assert table.row(2).plastic_strain == pytest.approx(1.4)
    # Nothing but composites.
    only = part_table(d3, [1])
    assert np.isnan(only.row(1).plastic_strain) and "| part (1) | - |" in only.table()
    assert hot_spots(d3, parts=[1]) == []


def test_part_table(run, model, tmp_path):
    table = part_table(run, reference_parts="Rear floor", threshold=0.1)
    assert len(table) == 7
    toe = table.row("Toe board")
    x = model.intrusion(model.footrest_node, 60)
    assert toe.displacement == pytest.approx(np.hypot(x, 0.25 * x), abs=2e-3)
    peak = model.strain(60.0)[run.elements("shell").part_ids == 120]
    assert toe.plastic_strain == pytest.approx(peak.max(), abs=1e-6)
    assert toe.plastic_strain_p95 == pytest.approx(np.percentile(peak, 95), abs=1e-6)
    assert toe.strained == pytest.approx(100 * np.mean(peak >= 0.1))
    assert toe.thinning == pytest.approx(50 * peak.max(), abs=1e-3)
    assert toe.failed == 0 and np.isnan(toe.first_failure)
    welds = table.row(150)
    assert welds.failed == 5 and welds.first_failure == 55
    assert np.isnan(welds.plastic_strain)
    text = table.table()
    assert text.count("\n") == 8
    assert "| Floor welds (150) | - | - | - | - | - | 5 | - |" in text
    rows = list(csv.DictReader(table.to_csv(tmp_path / "parts.csv").open()))
    assert rows[2]["name"] == "Toe board" and rows[6]["plastic_strain"] == ""
    with pytest.raises(KeyError, match="No part 'Roof'"):
        table.row("Roof")
    moved = part_table(run, parts=[100])
    assert moved.reference == "the global system" and moved.rows[0].displacement > 500


def test_compare_two_runs(folder, model):
    a = part_table(folder / "base", reference_parts=100)
    b = part_table(folder / "thick", reference_parts=100)
    changes = compare_parts(a, b)
    assert [c.name for c in changes[:2]] == ["Front floor", "Toe board"]
    assert changes[0].change() == pytest.approx(0.0792, abs=1e-3)
    moved = compare_parts(a, b, sort="displacement")
    assert moved[0].name == "Toe board"
    share = b.row(120).displacement / a.row(120).displacement
    assert share == pytest.approx(0.8**1.5, rel=1e-3)
    text = comparison_table(changes)
    assert "| Toe board (120) | 0.163 -> 0.116 | 0 |" in text
    assert "| Floor welds (150) | - | 5 -> 0 | - | 0 |" in text
    assert "Front rail" not in text and text.endswith("\n\n(4 without a change)")
    assert comparison_table(changes, top=1).endswith(
        "\n\n(3 parts changed, 4 without a change)")
    assert "(" not in comparison_table(changes[:2]).splitlines()[-1].split("|")[-1]
    only = compare_parts(a, replace(b, rows=b.rows[:-1]))
    assert only[-1].variant is None and np.isnan(only[-1].change())
    assert "5 -> -" in comparison_table(only)
    with pytest.raises(ValueError, match="No field"):
        compare_parts(a, b, sort="stress")


def test_features_line_up_between_runs(folder):
    from crashmetrics.features import feature_table, to_matrix

    rows = feature_table(
        {"base": folder / "base", "thick": folder / "thick"},
        lambda p: run_features(p, reference_parts=100),
        params={"base": {"t": 1.2}, "thick": {"t": 1.5}},
    )
    assert rows[0]["120.plastic_strain"] > rows[1]["120.plastic_strain"]
    assert rows[0]["150.failed"] == 5 and rows[1]["150.failed"] == 0
    names, matrix = to_matrix(rows)
    assert matrix.shape == (2, 1 + 7 * 8) and names[0] == "t"
    table = part_table(folder / "base")
    assert run_features(table, prefix="d3.")["d3.120.failed"] == 0


def test_npz(run, tmp_path):
    p = write_npz(run, tmp_path / "fields", ("plastic_strain", "thickness"), [120, 150],
                  states=(0, 12, 20))
    assert p.name == "fields.npz"
    z = np.load(p)
    np.testing.assert_allclose(z["time"], [0, 60, 100])
    assert z["displacement"].shape == (3, 275 + 25, 3)
    np.testing.assert_allclose(z["coordinates"], run.nodes[run.node_rows(z["node_id"])])
    np.testing.assert_allclose(z["displacement"][1],
                               run.displacement(12, nodes=z["node_id"]), atol=1e-3)
    np.testing.assert_array_equal(z["node_id"][z["shell_nodes"]],
                                  run.node_ids[run.elements("shell", 120).nodes])
    np.testing.assert_allclose(z["shell_plastic_strain"][1],
                               run.plastic_strain("shell", 12, 120), atol=1e-7)
    assert z["beam_alive"].sum(axis=1).tolist() == [25, 20, 20]
    assert z["part_name"].tolist() == ["Toe board", "Floor welds"]
    assert "beam_plastic_strain" not in z
    with pytest.raises(ValueError, match="Not in this file: damage"):
        write_npz(run, tmp_path / "x", ("damage",))


def _vtu(path):
    """Arrays of a VTU file by name, decoded here."""
    out = {}
    root = ET.parse(path).getroot()
    for a in root.iter("DataArray"):
        raw = base64.b64decode(a.text)
        assert int.from_bytes(raw[:4], "little") == len(raw) - 4
        kind = {"Float32": "<f4", "Int64": "<i8", "UInt8": "u1"}[a.get("type")]
        v = np.frombuffer(raw[4:], kind)
        parts = int(a.get("NumberOfComponents", 1))
        out[a.get("Name")] = v.reshape(-1, parts) if parts > 1 else v
    piece = next(root.iter("Piece"))
    assert int(piece.get("NumberOfPoints")) == len(out["Points"])
    assert int(piece.get("NumberOfCells")) == len(out["types"])
    return out


def test_vtu(run, tmp_path):
    files = write_vtu(run, tmp_path / "last", quantities=("plastic_strain", "energy"))
    assert [p.name for p in files] == ["last.vtu"]
    v = _vtu(files[0])
    assert np.unique(v["types"], return_counts=True)[1].tolist() == [20, 1136, 64]
    assert v["offsets"][-1] == len(v["connectivity"]) == 20 * 2 + 1136 * 4 + 64 * 8
    np.testing.assert_allclose(v["Points"], run.coordinates(), atol=1e-4)
    first = v["connectivity"][: 8 * 64].reshape(-1, 8)          # solids come first
    np.testing.assert_array_equal(first, run.elements("solid").nodes)
    alive = run.alive("shell")
    np.testing.assert_allclose(v["plastic_strain"][84:],
                               run.plastic_strain("shell")[alive])
    assert np.isnan(v["plastic_strain"][64:84]).all()           # beams have none
    series = write_vtu(run, tmp_path / "run.vtu", states=(0, 10), parts="Toe board")
    assert [p.name for p in series] == ["run_0000.vtu", "run_0001.vtu", "run.pvd"]
    index = ET.parse(series[-1]).getroot()
    assert [d.get("timestep") for d in index.iter("DataSet")] == ["0", "50"]
    assert set(_vtu(series[1])["part_id"].tolist()) == {120}
    with pytest.raises(ValueError, match="Not in this file"):
        write_vtu(run, tmp_path / "x", quantities=("damage",))


# --- Command line ---------------------------------------------------------------


def test_command_line(folder, tmp_path, capsys):
    path = str(folder / "base")
    assert main([path, "--reference", "Rear floor", "--csv", str(tmp_path / "csv"),
                 "--vtu", str(tmp_path / "last.vtu"), "--top", "3"]) == 0
    text = capsys.readouterr().out
    assert "ok: shell energy: elements against part" in text
    assert "| Front rail LH (130) | 0.437 | 130169 | 50 |" in text
    assert "... 7 parts in total" in text and "| 1 | Bumper foam (140) |" in text
    assert sorted(p.name for p in (tmp_path / "csv").iterdir()) == [
        "failed_elements.csv", "parts.csv", "plastic_strain.csv"]
    failed = list(csv.DictReader((tmp_path / "csv" / "failed_elements.csv").open()))
    assert len(failed) == 21 and failed[0]["time_before"] == "45"
    strain = list(csv.DictReader((tmp_path / "csv" / "plastic_strain.csv").open()))
    assert len(strain) == 1216
    assert (tmp_path / "last.vtu").exists()
    assert main([path, "--info"]) == 0
    assert "Plastic strain" not in capsys.readouterr().out
    assert main([path, "--parts", "120", "Front*", "--threshold", "0.3"]) == 0
    text = capsys.readouterr().out
    assert "| Toe board (120) |" in text and "Bumper" not in text.split("\n\n")[1]


def test_command_line_map_and_baseline(folder, tmp_path, capsys):
    path, base = str(folder / "thick"), str(folder / "base")
    out = tmp_path / "out"
    assert main([path, "--map", "Toe*", "--direction", "-x", "--reference", "100",
                 "--baseline", base, "--svg", str(tmp_path / "toe.svg"),
                 "--csv", str(out)]) == 0
    text = capsys.readouterr().out
    assert "largest dynamic 100.2 at time 60, node 120120" in text
    assert "relative to Rear floor (100)" in text
    assert f"Change from {base}:" in text
    assert "| Toe board (120) | 0.163 -> 0.116 | 0 |" in text
    assert "node 120120" in (tmp_path / "toe.svg").read_text(encoding="utf-8")
    assert (out / "intrusion.csv").exists()
    assert text.count("written: ") == 5


def test_command_line_leaves_parts_and_states_out(folder, capsys):
    base = str(folder / "base")
    assert main([base, "--exclude", "*foam*", "131"]) == 0
    text = capsys.readouterr().out.split("\n\n", 1)[1]
    assert "Bumper foam" not in text and "(131)" not in text
    assert "| Front rail LH (130) | 0.437 | 130169 | 50 |" in text
    # States 0, 8, 16 and the last of 21: the peaks between them are missed.
    assert main([base, "--exclude", "*foam*", "--every", "8"]) == 0
    text = capsys.readouterr().out.split("\n\n", 1)[1]
    d3 = read_d3plot(base)
    peak = d3.peaks(parts=[130], states=[0, 8, 16, 20]).by_part()[0]
    assert peak.value < 0.43
    assert f"| Front rail LH (130) | {peak.value:.3f} | {peak.element_id} |" in text


def test_command_line_errors(folder, tmp_path, capsys):
    base = str(folder / "base")
    assert main([base, "--exclude", "*"]) == 2
    assert main([base, "--every", "0"]) == 2
    errors = capsys.readouterr().out.splitlines()
    assert "leave no part" in errors[0] and "--every" in errors[1]
    assert main([str(tmp_path / "nothing")]) == 2
    assert main([str(tmp_path)]) == 2
    assert main([base, "--parts", "Roof"]) == 2
    assert main([base, "--map", "120", "--direction", "backwards"]) == 2
    assert main([base, "--svg", "toe.svg"]) == 2
    assert main([base, "--baseline", str(tmp_path)]) == 2
    errors = capsys.readouterr().out.splitlines()
    assert len(errors) == 6 and all(e.startswith("ERROR: ") for e in errors)
    assert errors[2] == f"ERROR: {base}: No part title matches 'Roof'."
    assert "not 'backwards'" in errors[3] and "--map" in errors[4]
    assert errors[5].startswith(f"ERROR: {tmp_path}: No d3plot file")
    for p in (folder / "base").glob("d3plot"):
        shutil.copy(p, tmp_path / "d3plot")
    assert main([str(tmp_path)]) == 0                 # geometry only
    assert "no states" in capsys.readouterr().out


# --- Families of files ------------------------------------------------------------


def _small(folder, times, name="d3plot", value=0.0, **options):
    """One shell of 10 x 10; its strain is ``value`` + time / 100."""
    x = np.array([[0.0, 0, 0], [10, 0, 0], [10, 10, 0], [0, 10, 0]])
    shell = D3Elements("shell", np.array([7]), np.array([3]), np.array([[0, 1, 2, 3]]))
    states = [D3State(t, x + [t, 0, 0], shell={"plastic_strain": [value + t / 100],
                                               "thickness": [1.0]}) for t in times]
    return write_d3plot(folder / name, x, [shell], states, **options)


def _joined(folder, groups):
    """A run whose numbered files hold the given groups of times."""
    folder.mkdir(exist_ok=True)
    for number, (times, value) in groups.items():
        part = folder / "part"
        part.mkdir()
        files = _small(part, times, value=value)
        shutil.copy(files[0], folder / "d3plot")
        shutil.move(files[1], folder / f"d3plot{number:02d}")
        shutil.rmtree(part)
    return folder / "d3plot"


def _state_bytes(path, states=2):
    """Bytes per state, from the end marker."""
    marker = np.flatnonzero(np.fromfile(path, "<f4") == -999999.0)[0]
    assert marker % states == 0
    return int(marker) // states * 4


def test_files_are_read_in_the_order_of_their_numbers(tmp_path):
    root = _joined(tmp_path / "a", {98: ([1.0, 2.0], 0), 99: ([3.0], 0),
                                    100: ([4.0], 0), 101: ([5.0], 0)})
    d3 = read_d3plot(root)
    assert d3.time.tolist() == [1, 2, 3, 4, 5]
    np.testing.assert_allclose(d3.displacement(4)[:, 0], 5)
    assert "d3plot01, d3plot02" in d3.notes[0] and "92 more" in d3.notes[0]


def test_restart_replaces_later_states(tmp_path):
    root = _joined(tmp_path / "a", {1: ([0.0, 10, 20], 0.0), 2: ([30.0, 40], 0.0),
                                    3: ([25.0, 35, 45], 0.5)})
    d3 = read_d3plot(root)
    assert d3.time.tolist() == [0, 10, 20, 25, 35, 45]
    np.testing.assert_allclose(d3.element_history(7), [0, 0.1, 0.2, 0.75, 0.85, 0.95],
                               atol=1e-6)
    assert "d3plot03 goes back from time 40 to 25" in d3.notes[0]
    assert "delete it" in d3.notes[0]


def test_equal_times_at_a_file_border_are_one_state(tmp_path):
    d3 = read_d3plot(_joined(tmp_path / "a", {1: ([0.0, 10], 0), 2: ([10.0, 20], 0)}))
    assert d3.time.tolist() == [0, 10, 20]
    assert d3.notes == []


def test_states_behind_the_marker_are_old(tmp_path):
    """A shorter run written over a longer one leaves its last states."""
    new = _small(tmp_path, [0.0, 5.0], value=0.0)[1]
    old = _small(tmp_path, [0.0, 6.0, 12.0, 18.0], name="old", value=0.9)[1]
    raw = bytearray(old.read_bytes())
    head = new.read_bytes()
    length = _state_bytes(new)
    raw[: 2 * length + 4] = head[: 2 * length + 4]     # two states and the marker
    new.write_bytes(bytes(raw))
    d3 = read_d3plot(tmp_path / "d3plot")
    assert d3.time.tolist() == [0, 5]
    np.testing.assert_allclose(d3.element_history(7), [0, 0.05], atol=1e-6)


def test_run_stopped_while_writing(tmp_path):
    files = _small(tmp_path, [0.0, 5.0, 10.0])
    raw = files[1].read_bytes()
    length = _state_bytes(files[1], states=3)
    files[1].write_bytes(raw[: 2 * length + 100])
    d3 = read_d3plot(files[0])
    assert d3.time.tolist() == [0, 5]
    assert "Incomplete states" in d3.notes[0] and "d3plot01" in d3.summary()
    # Space made for the state, but nothing written behind its time.
    empty = np.zeros(length // 4, "<f4")
    empty[0] = 10.0
    files[1].write_bytes(raw[: 2 * length] + empty.tobytes())
    d3 = read_d3plot(files[0])
    assert d3.time.tolist() == [0, 5]
    assert "The last state is empty" in d3.notes[0]
    # Stopped in the first state: nothing to read, no crash.
    files[1].write_bytes(raw[:100])
    d3 = read_d3plot(files[0])
    assert d3.n_states == 0 and "no states" in d3.summary()
    with pytest.raises(IndexError, match="no states"):
        d3.displacement()
    with pytest.raises(IndexError, match="no states"):
        part_table(d3)


def test_empty_files_are_skipped(tmp_path):
    root = _joined(tmp_path / "a", {1: ([0.0], 0), 3: ([5.0], 0)})
    (root.parent / "d3plot02").write_bytes(b"")
    marker = np.zeros(512, "<f4")
    marker[0] = -999999.0
    marker.tofile(root.parent / "d3plot04")
    assert read_d3plot(root).time.tolist() == [0, 5]
    marker.tofile(root.parent / "d3plot01")
    assert read_d3plot(root).time.tolist() == [5]


def _large(folder, precision="single"):
    """A mesh whose geometry and states are longer than one file."""
    n = 230
    x = np.stack(np.meshgrid(np.arange(n), np.arange(n), [0], indexing="ij"),
                 -1).reshape(-1, 3) * 5.0
    i = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).ravel()
    shells = D3Elements("shell", i + 1, np.where(i % n < 100, 1, 2),
                        np.column_stack([i, i + n, i + n + 1, i + 1]))
    rng = np.random.default_rng(5)
    strain = rng.random((3, len(i)))
    states = [D3State(float(k), x + [0, 0, k], velocity=x * 0 + k,
                      shell={"plastic_strain": strain[k], "thickness": np.ones(len(i)),
                             "alive": strain[k] < 1.0 - 0.1 * k}) for k in range(3)]
    files = write_d3plot(folder / "d3plot", x, [shells], states, file_factor=1,
                         precision=precision)
    return files, x, strain


@pytest.mark.parametrize("precision", ["single", "double"])
def test_geometry_and_states_split_over_files(tmp_path, precision):
    """Large models: data longer than a file goes on in the next one."""
    files, x, strain = _large(tmp_path, precision)
    word = {"single": 4, "double": 8}[precision]
    full = 512 * 512 * word
    sizes = [p.stat().st_size for p in files]
    assert sizes[0] == full and sizes.count(full) > 8 and max(sizes) == full
    d3 = read_d3plot(files[0])
    assert d3.time.tolist() == [0, 1, 2] and d3.notes == []
    np.testing.assert_allclose(d3.nodes, x)
    for k in range(3):
        gone = strain[k] >= 1.0 - 0.1 * k
        want = np.where(gone, np.nan, strain[k])
        np.testing.assert_allclose(d3.plastic_strain(state=k), want, atol=1e-7)
        np.testing.assert_allclose(d3.displacement(k)[:, 2], k)
    # A few rows, spread over the files.
    ids = d3.elements("shell").ids[[0, 30000, 52000]]
    np.testing.assert_allclose(d3.element_history(ids)[0], strain[0][[0, 30000, 52000]],
                               atol=1e-7)
    np.testing.assert_allclose(d3.node_history([1, 52900])[:, :, 2],
                               [[0, 0], [1, 1], [2, 2]])
    assert all(c.passed for c in d3.verify())


def test_split_state_cut_off(tmp_path):
    files, _, strain = _large(tmp_path)
    files[-2].unlink()
    files[-1].unlink()
    d3 = read_d3plot(files[0])
    assert d3.time.tolist() == [0, 1]
    np.testing.assert_allclose(np.nanmax(d3.plastic_strain(state=0)), strain[0].max())
    assert "Incomplete states" in d3.notes[0]


def test_finding_the_files(tmp_path):
    with pytest.raises(FileNotFoundError, match="No d3plot file"):
        read_d3plot(tmp_path)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        read_d3plot(tmp_path / "d3plot")
    for name in ("d3plot.fz", "d3plot01.fz", "nodout.gz"):
        (tmp_path / name).write_bytes(b"packed")
    with pytest.raises(FileNotFoundError, match=r"Unpack d3plot\.fz first"):
        read_d3plot(tmp_path)
    _small(tmp_path, [0.0, 1.0], name="run1.d3plot")
    (tmp_path / "d3plot.txt").write_text("no")
    assert [p.name for p in find_d3plot(tmp_path)] == ["run1.d3plot"]
    assert read_d3plot(tmp_path).n_states == 2
    _small(tmp_path, [0.0], name="d3plotaa")
    with pytest.raises(ValueError, match="several d3plot root files"):
        read_d3plot(tmp_path)
    assert read_d3plot(tmp_path / "d3plotaa").n_states == 1
    with pytest.raises(ValueError, match="holds states of run1.d3plot"):
        read_d3plot(tmp_path / "run1.d3plot01")


# --- Writer -----------------------------------------------------------------------


def test_writer_guards(tmp_path):
    x = np.zeros((4, 3)) + np.arange(4)[:, None]
    shell = D3Elements("shell", np.array([1]), np.array([1]), np.array([[0, 1, 2, 3]]))
    beam = D3Elements("beam", np.array([1]), np.array([1]), np.array([[0, 1]]))
    state = D3State(0.0, x)
    with pytest.raises(ValueError, match="shape \\(n, 3\\)"):
        write_d3plot(tmp_path / "a", x[:, :2], [shell], [])
    with pytest.raises(ValueError, match="at least one set"):
        write_d3plot(tmp_path / "a", x, [], [])
    with pytest.raises(ValueError, match="node IDs"):
        write_d3plot(tmp_path / "a", x, [shell], [], node_ids=[1, 2])
    with pytest.raises(ValueError, match="one type only"):
        write_d3plot(tmp_path / "a", x, [shell, beam], [])
    with pytest.raises(ValueError, match="Two sets"):
        write_d3plot(tmp_path / "a", x, [shell, shell], [])
    with pytest.raises(ValueError, match="cannot be written"):
        write_d3plot(tmp_path / "a", x, [replace(shell, kind="tshell")], [])
    with pytest.raises(ValueError, match="coordinates must have"):
        write_d3plot(tmp_path / "a", x, [shell], [state, D3State(1.0, x[:2])],
                     overwrite=True)
    with pytest.raises(ValueError, match="stress must have the shape"):
        write_d3plot(tmp_path / "a", x, [shell],
                     [D3State(0.0, x, shell={"stress": np.zeros((2, 3, 6))})],
                     overwrite=True)
    with pytest.raises(ValueError, match="alive must have"):
        write_d3plot(tmp_path / "a", x, [shell],
                     [D3State(0.0, x, shell={"alive": [True, True]})], overwrite=True)


def test_writer_replaces_only_on_request(tmp_path):
    first = _small(tmp_path, range(3))
    (tmp_path / "d3plot02").write_bytes(first[1].read_bytes())
    with pytest.raises(FileExistsError, match="its 2 numbered files"):
        _small(tmp_path, [0.0])
    _small(tmp_path, [0.0], overwrite=True)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["d3plot", "d3plot01"]
    assert read_d3plot(tmp_path).n_states == 1


def test_written_history_and_strains_come_back(tmp_path):
    rng = np.random.default_rng(1)
    x = rng.random((12, 3)) * 100
    shells = D3Elements("shell", np.array([4, 9]), np.array([2, 2]),
                        np.array([[0, 1, 2, 3], [4, 5, 6, 6]]))
    solids = D3Elements("solid", np.array([1]), np.array([5]),
                        np.array([[0, 1, 2, 3, 8, 9, 10, 11]]))
    v = {"stress": rng.random((2, 5, 6)), "plastic_strain": rng.random((2, 5)),
         "history": rng.random((2, 5, 2)), "strain": rng.random((2, 2, 6)),
         "thickness": rng.random(2), "resultants": rng.random((2, 8)),
         "energy_density": rng.random(2)}
    w = {"stress": rng.random((1, 6)), "strain": rng.random((1, 1, 6)),
         "history": rng.random((1, 1, 3))}
    state = D3State(0.0, x, acceleration=x + 1, shell=v, solid=w,
                    internal_energy={5: 12.5}, hourglass_energy={2: 0.5})
    path = write_d3plot(tmp_path / "d3plot", x, [solids, shells], [state],
                        precision="double", part_names={2: "Skin"})[0]
    d3 = read_d3plot(path)
    np.testing.assert_allclose(d3.stress("shell", point="all"), v["stress"])
    np.testing.assert_allclose(d3.values("history_2", "shell", point=4),
                               v["history"][:, 3, 1])
    np.testing.assert_allclose(d3.strain("shell", point="all"), v["strain"])
    np.testing.assert_allclose(d3.values("energy_density"), v["energy_density"])
    np.testing.assert_allclose(d3.element_data("shell")[:, 45:53], v["resultants"])
    np.testing.assert_allclose(d3.stress("solid"), w["stress"])
    np.testing.assert_allclose(d3.strain("solid"), w["strain"][:, 0])
    np.testing.assert_allclose(d3.values("history_3", "solid"), w["history"][:, 0, 2])
    np.testing.assert_allclose(d3.acceleration(), x + 1)
    e = d3.part_energies()
    assert e.internal[0, 1] == 12.5 and e.hourglass[0, 0] == 0.5
    assert d3.part_names == {2: "Skin"}
    with pytest.raises(ValueError, match="'max', 'min', 'mean', 'all', a number"):
        d3.plastic_strain("shell", point="top")
    with pytest.raises(ValueError, match="numbered 1 to 5"):
        d3.plastic_strain("shell", point="mid")


def test_toy_model_variants():
    assert set(VARIANTS) == {"baseline", "thicker_toe_board"}
    with pytest.raises(ValueError, match="Unknown variant"):
        footwell_model("softer")
    m = FootwellModel()
    assert m.intrusion(m.footrest_node, 0.0) == 0
    with pytest.raises(ValueError, match="not on the toe board"):
        m.intrusion(100001, 60.0)


# --- Real runs ----------------------------------------------------------------------


def test_ball_on_beam_grid(tmp_path):
    """LS-DYNA R10 single precision (Ansys example data, MIT). LS-PrePost's
    values for state 12 are published by the LS-PrePost-MCP project; the
    counts and times by Ansys' own reader (PyDPF documentation)."""
    d3 = read_d3plot(unpack("d3plot_beam", tmp_path))
    assert d3.release == "R10.0" and d3.precision == "single"
    assert d3.n_nodes == 1940
    assert {p.part_id: p.elements for p in d3.parts.values()} == {
        1: {"beam": 544}, 2: {"solid": 1512}}
    assert d3.parts[2].name == "ball"
    assert "Files missing from the run: d3plot01." in d3.notes     # not in the repo
    assert d3.time == pytest.approx([10.001174], abs=1e-6)
    z = [d3.displacement(nodes=n)[0, 2] for n in (145, 213, 264)]
    np.testing.assert_allclose(z, [-81.9900, -36.8142, -8.6064], atol=6e-5)
    assert all(c.passed for c in d3.verify())
    # Mean axial stress over the points x area (1 mm2) is the axial force.
    layout = d3._layout.elements["beam"]
    words = d3.element_data("beam")
    stress = words[:, list(layout.starts)].mean(axis=1)
    force = d3.values("axial_force")
    loaded = np.abs(force) > 0.05 * np.abs(force).max()
    assert np.corrcoef(stress[loaded], force[loaded])[0, 1] > 0.999
    # The strain along the beams follows from their nodes.
    e = d3.elements("beam")
    x0, x = d3.nodes[e.nodes], d3.coordinates()[e.nodes]
    length = [np.linalg.norm(p[:, 1] - p[:, 0], axis=1) for p in (x0, x)]
    strain = words[:, [s + 4 for s in layout.starts]].mean(axis=1)
    true = np.log(length[1] / length[0])
    assert np.corrcoef(strain, true)[0, 1] > 0.999
    assert d3.values("plastic_strain", "beam").max() < strain.max() * 1.1


def test_projectile_through_plate(tmp_path):
    """LS-DYNA R14 double precision (Ansys example data, MIT): both parts are
    elastic, perfectly plastic and fail at a plastic strain of 0.8."""
    d3 = read_d3plot(unpack("d3plot_projectile", tmp_path))
    assert d3.title == "Projectile Penetrating Plate"
    assert d3.release == "R14" and d3.precision == "double"
    assert d3.n_nodes == 7668
    assert d3.time == pytest.approx([0.0, 70.0279], abs=1e-4)
    failed = {r.name: (r.failed, r.elements) for r in d3.failed_elements().by_part()}
    assert failed == {"Projectile": (373, 1864), "Plate": (241, 3800)}
    # No element that is still there has passed the failure strain ...
    assert 0.75 < np.nanmax(d3.plastic_strain()) < 0.8
    # ... and the von Mises stress stops at the yield stresses (Mbar).
    for part, limit in (("Projectile", 0.0179), ("Plate", 0.0100)):
        stress = d3.von_mises(parts=part)
        yielding = d3.plastic_strain(parts=part) > 0.01
        assert np.nanmax(stress) <= limit * (1 + 1e-6)
        assert np.nanmax(stress[yielding]) == pytest.approx(limit, rel=0.25)
    assert np.nanmax(d3.von_mises(parts="Plate")) == pytest.approx(0.01, rel=1e-6)
    # Found by an independent reader (LS-PrePost-MCP's records).
    triaxiality = d3.values("triaxiality")
    ids = d3.elements("solid").ids
    assert ids[np.nanargmax(triaxiality)] == 1681
    plate = d3.values("triaxiality", parts="Plate")
    assert np.nanmax(plate) == pytest.approx(1.6415, abs=5e-5)
    assert d3.elements("solid", "Plate").ids[np.nanargmax(plate)] == 2840
    assert all(c.passed for c in d3.verify())


def test_a_compressed_real_file_is_refused(tmp_path):
    root = unpack("d3plot_beam", tmp_path)
    root.write_bytes(root.read_bytes()[:20000])
    with pytest.raises(UnsupportedD3plot, match=re.escape("(FEMZIP or similar)")):
        read_d3plot(root)
