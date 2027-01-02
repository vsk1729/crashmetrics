"""Closest distance between parts: known shapes, all pairs as a check, and a real
run."""

from __future__ import annotations

import csv
from pathlib import Path

import numpy as np
import pytest
from test_d3plot_layout import Built, Spec
from test_d3plot_sections import block, sheet, unpack

from crashmetrics.d3plot import (
    D3Elements,
    D3State,
    main,
    part_gap,
    read_d3plot,
    write_d3plot,
)
from crashmetrics.d3plot._distance import (
    boxes,
    closest_pair,
    point_triangle,
    triangle_triangle,
)
from crashmetrics.d3plot.car import write_car_run
from crashmetrics.d3plot.gaps import _Surface
from crashmetrics.synthetic import frontal_model, simulate

# --- Triangles -------------------------------------------------------------------


def _sampled(a, b, n=40):
    """Distance of two triangles from many points on both."""
    u, v = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 1, n))
    ok = u + v <= 1 + 1e-12
    w = np.stack([1 - u[ok] - v[ok], u[ok], v[ok]], axis=1)
    p, q = w @ a, w @ b
    return np.sqrt(((p[:, None] - q[None]) ** 2).sum(axis=2)).min()


def test_triangles_against_points_on_them():
    rng = np.random.default_rng(7)
    a, b = rng.random((60, 3, 3)), rng.random((60, 3, 3))
    b[:30, :, 2] += 0.8                            # apart; the others often cross
    d, pa, pb = triangle_triangle(a, b)
    for k in range(60):
        near = _sampled(a[k], b[k])
        assert d[k] <= near + 1e-12 and near - d[k] < 0.05
    np.testing.assert_allclose(np.linalg.norm(pa - pb, axis=1)[d > 0], d[d > 0])
    for p, t in ((pa, a), (pb, b)):                # the points are on the triangles
        np.testing.assert_allclose(point_triangle(p, t), p, atol=1e-9)
    assert (d == 0).any() and (d > 0).sum() > 30


def test_known_distances():
    flat = np.array([[[0.0, 0, 0], [4, 0, 0], [0, 4, 0]]])
    def to(*points):
        return triangle_triangle(flat, np.array([points], dtype=float))[0][0]

    assert to((1, 1, 3), (2, 1, 5), (1, 2, 5)) == pytest.approx(3)       # corner, face
    assert to((3, 3, 1), (5, 5, 1), (5, 5, 2)) == pytest.approx(np.sqrt(3))    # edge
    assert to((1, -2, 2), (1, 9, 2), (1, 9, 9)) == pytest.approx(2)      # edge over it
    assert to((1, 1, -1), (1, 1, 1), (9, 9, 9)) == 0                     # through it
    assert to((6, 0, 0), (6, 0, 0), (9, 0, 0)) == pytest.approx(2)       # a line
    assert to((2, 2, 0), (5, 5, 0), (5, 2, 0)) == 0                      # touches


def test_the_closest_pair_is_that_of_all_pairs():
    rng = np.random.default_rng(3)
    for k in range(60):
        n, m = rng.integers(1, 300, 2)

        def soup(count, off, kind=k % 3):
            if kind == 0:                            # loose triangles
                c = rng.random((count, 1, 3)) * 5
            elif kind == 1:                          # two sheets side by side
                c = np.column_stack([rng.random((count, 2)) * 20, np.zeros(count)])
                c = c[:, None]
            else:                                    # two balls
                c = rng.normal(size=(count, 1, 3))
                c *= 5 / np.linalg.norm(c, axis=2, keepdims=True)
            size = (1, 1, 0.02) if kind == 1 else (1, 1, 1)
            t = c + rng.normal(0, 0.2, (count, 3, 3)) * size + [0, 0, off]
            return t[boxes(t.mean(axis=1))]

        a, b = soup(n, 0), soup(m, rng.choice([0.5, 2, 8, 30]))
        ha, hb = rng.random(n) * 0.02, rng.random(m) * 0.02
        i, j = np.repeat(np.arange(n), m), np.tile(np.arange(m), n)
        gaps = triangle_triangle(a[i], b[j])[0] - ha[i] - hb[j]
        start = (int(rng.integers(n)), int(rng.integers(m))) if k % 2 else None
        pair = closest_pair(a, b, ha, hb, start)
        if gaps.min() > 0:
            assert pair.gap == pytest.approx(gaps.min(), abs=1e-10)
            assert np.linalg.norm(pair.point_a - pair.point_b) == pytest.approx(
                pair.distance, abs=1e-9)
        else:
            assert pair.gap <= 1e-12


# --- Parts -----------------------------------------------------------------------


def _run(folder: Path, parts, states, names=None, **more):
    """``parts``: (ID, kind, nodes, connectivity); ``states``: one list of
    displacements per time, one of each part."""
    first, x, elements = 0, [], {}
    for pid, kind, nodes, conn in parts:
        x.append(np.asarray(nodes, dtype=float))
        elements.setdefault(kind, []).append((pid, np.asarray(conn) + first))
        first += len(nodes)
    made, count = [], {}
    for kind, blocks in elements.items():
        conn = np.concatenate([c for _, c in blocks])
        pid = np.concatenate([np.full(len(c), p) for p, c in blocks])
        made.append(D3Elements(kind, pid * 100 + np.arange(len(conn)), pid, conn))
        count[kind] = len(conn)

    def state(k, moves):
        now = np.concatenate([a + np.asarray(m, dtype=float)
                              for a, m in zip(x, moves, strict=True)])
        values = {kind: {} for kind in count}
        if "shell" in count:
            values["shell"]["thickness"] = np.full(count["shell"],
                                                   more.get("thickness", 2.0))
        for kind, alive in more.get("alive", {}).items():
            values[kind]["alive"] = alive[k]
        return D3State(float(k), now, **values)

    write_d3plot(folder / "d3plot", np.concatenate(x), made,
                 [state(k, m) for k, m in enumerate(states)],
                 part_names=names or {1: "Engine", 2: "Firewall", 3: "Battery"},
                 overwrite=True)
    return read_d3plot(folder / "d3plot")


def test_a_block_and_a_sheet(tmp_path):
    """Half the sheet's thickness is taken off, the block has none."""
    brick, hexa = block(2, 2, 2, (20.0, 20.0, 20.0))
    plate, quads = sheet(6, 6, (60.0, 60.0))
    parts = [(1, "solid", brick + [22, 22, 15], hexa), (2, "shell", plate, quads)]
    down = [0, -5, -10, -14.05, -14.3, -3]
    d3 = _run(tmp_path, parts, [[(0, 0, z), (0, 0, 0)] for z in down])
    gap = part_gap(d3, "Engine", "Firewall")
    np.testing.assert_allclose(gap.gap, [14, 9, 4, 0, 0, 11], atol=1e-5)
    assert gap.touching.tolist() == [False] * 3 + [True, True, False]
    assert gap.initial == pytest.approx(14)
    assert gap.minimum == (0.0, 3.0) and gap.first_contact == 3.0
    assert gap.time_below(9) == pytest.approx(1.0)
    assert gap.time_below(6.5) == pytest.approx(1.5)
    assert gap.time_below(20) == 0.0
    assert gap.part_a == (1,) * 6 and gap.part_b == (2,) * 6
    assert set(gap.kind_a) == {"solid"} and set(gap.kind_b) == {"shell"}
    np.testing.assert_allclose((gap.point_a - gap.point_b)[:3, 2], [15, 10, 5],
                               atol=1e-5)
    bare = part_gap(d3, 1, 2, thickness=False)
    np.testing.assert_allclose(bare.gap[:3], [15, 10, 5], atol=1e-5)
    # A little above the sheet counts as contact; ``touch`` sets the limit.
    near = _run(tmp_path, parts, [[(0, 0, z), (0, 0, 0)] for z in (-13.95, -13.8)])
    assert part_gap(near, 1, 2).touching.tolist() == [True, False]
    assert part_gap(near, 1, 2, touch=0.0).touching.tolist() == [False, False]
    assert part_gap(near, 1, 2, touch=0.3).touching.tolist() == [True, True]
    text = gap.summary()
    assert "Engine to Firewall: gap 14 at the start, smallest 0 at 3" in text
    assert "first seen touching at 3" in text
    assert "6 output times, one every 1: what happens between them is not seen" in text
    table = gap.table()
    assert table.splitlines()[0] == "| Time | Gap | Closing | Engine | Firewall |"
    assert "| 3 | touch | 14 |" in table and "| 1 | 9 | 5 |" in table


def test_edges_beams_and_wedges(tmp_path):
    """Where corners are far away, the edges are near."""
    cross, quad = sheet(1, 1, (40.0, 40.0))
    upright = np.array([[20.0, -30, 9], [20, 70, 9], [20, 70, 50], [20, -30, 50]])
    parts = [(1, "shell", upright, [[0, 1, 2, 3]]), (2, "shell", cross, quad),
             (3, "beam", [[-30.0, 20, -6], [70, 20, -6]], [[0, 1]])]
    d3 = _run(tmp_path, parts, [[(0, 0, 0)] * 3, [(0, 0, 1), (0, 0, 0), (0, 0, -2)]])
    np.testing.assert_allclose(part_gap(d3, 1, 2).gap, [7, 8], atol=1e-5)
    beam = part_gap(d3, "Battery", "Firewall")
    np.testing.assert_allclose(beam.gap, [5, 7], atol=1e-5)     # a line, half a sheet
    assert beam.kind_a == ("beam", "beam") and "do not touch" in beam.summary()
    both = part_gap(d3, 1, [2, 3])
    assert both.name_b == "Firewall, Battery" and both.part_b == (2, 2)
    wedge = [[0, 0, 20], [10, 0, 20], [10, 0, 30], [0, 0, 30], [5, 10, 20],
             [5, 10, 30]]
    d3 = _run(tmp_path, [(1, "solid", wedge, [[0, 1, 2, 3, 4, 4, 5, 5]]),
                         (2, "shell", cross + [0, 12, 0], quad)], [[(0, 0, 0)] * 2])
    # From its edge down to the sheet, which begins at y = 12.
    assert part_gap(d3, 1, 2).gap[0] == pytest.approx(np.hypot(20, 2) - 1)


def test_without_the_other_side_the_nearest_part_is_found(tmp_path):
    brick, hexa = block(1, 1, 1, (10.0, 10.0, 10.0))
    parts = [(1, "solid", brick, hexa), (2, "solid", brick + [10, 0, 0], hexa),
             (3, "solid", brick + [0, 0, 18], hexa),
             (4, "solid", brick + [0, 17, 0], hexa)]
    names = {1: "Case", 2: "Bracket", 3: "Floor", 4: "Sill"}
    still = [(0, 0, 0)] * 2
    d3 = _run(tmp_path, parts, [
        [(0, 0, 0)] * 4, [(0, 4, 2)] * 2 + still, [(0, 1, 7)] * 2 + still], names)
    gap = part_gap(d3, "Case")
    np.testing.assert_allclose(gap.gap, [7, 3, 1], atol=1e-5)
    assert gap.part_b == (4, 4, 3) and gap.parts_b == (3, 4)
    assert gap.name_b == "all other parts"
    text = gap.summary()
    assert "(part 1 Case) and solid 302 (part 3 Floor)" in text
    assert "nearest part over time: 4 Sill from 0, 3 Floor from 2" in text
    assert "touch it at the first time: 2 Bracket" in gap.notes[0]
    with pytest.raises(ValueError, match="No other part is free of the first side"):
        part_gap(d3, [1, 3, 4])
    with pytest.raises(ValueError, match="On both sides: part 1 Case"):
        part_gap(d3, [1, 2], [1, 3])


def test_parts_with_common_nodes(tmp_path):
    x, conn = block(3, 1, 1, (30.0, 10.0, 10.0))
    far = x + [0, 0, 25]
    e = D3Elements("solid", np.arange(1, 7), np.array([1, 2, 2, 3, 3, 3]),
                   np.concatenate([conn, conn + len(x)]))
    both = np.concatenate([x, far])
    write_d3plot(tmp_path / "d3plot", both, [e], [D3State(0.0, both)],
                 part_names={1: "Front", 2: "Rear", 3: "Top"})
    d3 = read_d3plot(tmp_path / "d3plot")
    with pytest.raises(ValueError, match="Part 2 Rear has common nodes"):
        part_gap(d3, 1, 2)
    gap = part_gap(d3, 1)
    assert gap.gap[0] == pytest.approx(15) and gap.part_b == (3,)
    assert "2 Rear" in gap.notes[0]


def test_deleted_elements_are_gone(tmp_path):
    a, qa = sheet(2, 1, (20.0, 10.0))
    parts = [(1, "shell", a + [0, 0, 10], qa), (2, "shell", a * [0.5, 1, 1], qa)]
    on = np.array([True] * 4)
    d3 = _run(tmp_path, parts, [[(0, 0, 0)] * 2] * 3, alive={"shell": [
        on, np.array([False, True, True, True]), np.array([False, False, True, True])]})
    gap = part_gap(d3, 1, 2)
    # The left half is over the other sheet; the right half only touches its end.
    assert gap.gap[0] == pytest.approx(8) and gap.gap[1] == pytest.approx(8)
    assert gap.element_a[1] == 101
    assert np.isnan(gap.gap[2]) and gap.element_a[2] == 0 and not gap.touching[2]
    assert gap.minimum[0] == pytest.approx(8)
    assert gap.table().splitlines()[-1] == "| 2 | - | - | - | - |"
    with pytest.raises(ValueError, match="failed completely at all these times"):
        part_gap(d3, 1, 2, states=[2])


def test_shells_without_thickness_in_the_file(tmp_path):
    a, qa = sheet(2, 1, (20.0, 10.0))
    parts = [(1, "shell", a + [0, 0, 10], qa), (2, "shell", a, qa)]
    d3 = _run(tmp_path, parts, [[(0, 0, 0)] * 2], thickness=0.0)
    gap = part_gap(d3, 1, 2)
    assert gap.gap[0] == pytest.approx(10)
    assert "No shell thickness in the file for part 1 Engine, 2 F" in gap.notes[0]
    gap = part_gap(d3, 1, 2, thickness={1: 3.0})
    assert gap.gap[0] == pytest.approx(8.5) and "part 2 Firewall" in gap.notes[0]
    gap = part_gap(d3, 1, 2, thickness={1: 3.0, 2: 1.0, 99: 5.0})
    assert gap.gap[0] == pytest.approx(8) and not gap.notes
    # Nothing is written for rigid shells.
    (tmp_path / "rigid").mkdir()
    d3 = read_d3plot(Built(tmp_path / "rigid", Spec(rigid=True, dead={})).root)
    side = _Surface(d3, [30], True)
    assert side.half_thickness(0, side.faces(0)).tolist() == [0.0] * 4
    assert side.without == {30}


def test_wrong_questions(tmp_path):
    brick, hexa = block(1, 1, 1, (10.0, 10.0, 10.0))
    d3 = _run(tmp_path, [(1, "solid", brick, hexa), (2, "solid", brick + 30, hexa)],
              [[(0, 0, 0)] * 2])
    with pytest.raises(ValueError, match="Give the parts of the first side"):
        part_gap(d3, None)
    with pytest.raises(ValueError, match="touch must be 0 or more"):
        part_gap(d3, 1, 2, touch=-1)
    with pytest.raises(KeyError, match="Sill"):
        part_gap(d3, 1, "Sill*")
    with pytest.raises(ValueError, match="at least one state"):
        part_gap(d3, 1, 2, states=[])


# --- The car, the command, a real run -------------------------------------------------


@pytest.fixture(scope="module")
def car(tmp_path_factory):
    run = simulate(frontal_model("baseline"))
    path = write_car_run(tmp_path_factory.mktemp("car"), run, states=21)
    return read_d3plot(path)


def test_engine_and_toe_board(car, tmp_path):
    gap = part_gap(car, "Engine", "Toe board")
    assert gap.initial == pytest.approx(111.2, abs=0.1)
    assert gap.first_contact == pytest.approx(45.0)
    # Nodes against nodes: never nearer than the surfaces.
    k = 6
    x = car.coordinates(k)
    a, b = (x[car.part_nodes(p)] for p in ("Engine", "Toe board"))
    nodes = np.sqrt(((a[:, None] - b[None]) ** 2).sum(axis=2)).min()
    assert gap.gap[k] + 0.6 <= nodes + 1e-3
    with gap.to_csv(tmp_path / "gap.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 21 and rows[9]["touching"] == "1"
    assert float(rows[0]["gap"]) == pytest.approx(gap.initial)
    assert int(rows[0]["part_b"]) == 220


def test_command(car, tmp_path, capsys):
    root = str(car.path)
    assert main([root, "--info", "--gap", "Engine", "Toe board", "--csv",
                 str(tmp_path), "--top", "5"]) == 0
    text = capsys.readouterr().out
    assert "Engine to Toe board: gap 111.2 at the start" in text
    assert (tmp_path / "gap.csv").exists()
    assert main([root, "--info", "--gap", "Engine", "--every", "5"]) == 0
    assert "Engine to all other parts" in capsys.readouterr().out
    assert main([root, "--gap", "Nothing"]) == 2


def test_projectile_and_plate(tmp_path):
    """LS-DYNA R14 (Ansys example data, MIT): solids, before and after the impact."""
    d3 = unpack("ansys_example_data/d3plot_projectile", tmp_path)
    gap = part_gap(d3, "Projectile", "Plate")
    x0, x1 = (d3.nodes[d3.part_nodes(p)] for p in ("Projectile", "Plate"))
    nodes = np.sqrt(((x0[:, None] - x1[None]) ** 2).sum(axis=2)).min()
    assert 0 < gap.gap[0] <= nodes
    assert gap.gap[0] == pytest.approx(0.003281, abs=1e-6)
    assert gap.gap[1] == pytest.approx(0.0263, abs=1e-4)      # it has passed through
    assert not gap.touching.any()
