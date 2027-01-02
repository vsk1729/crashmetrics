"""Section forces from a d3plot: bars, sheets and beams with known answers, the
made-up car against its own secforc, and real runs against Newton's law."""

from __future__ import annotations

import csv
import gzip
from pathlib import Path

import numpy as np
import pytest
from test_d3plot_layout import Built, Spec

from crashmetrics.d3plot import (
    D3Elements,
    D3State,
    main,
    read_d3plot,
    section_force,
    section_output,
    write_d3plot,
)
from crashmetrics.d3plot._geometry import shell_axes, shell_gradients
from crashmetrics.d3plot.car import write_car_run
from crashmetrics.d3plot.sections import (
    _beam_forces,
    _find_layers,
    _Group,
    _three_layers,
    _volume,
)
from crashmetrics.loadpath import CrashRun, force_metrics, section_forces
from crashmetrics.synthetic import frontal_model, simulate

REAL = Path(__file__).parent / "data" / "lsdyna"


def unpack(folder: str, target: Path, *more: str):
    """A real run of the repository, unpacked and opened."""
    for name in (folder, *more):
        for p in sorted((REAL / name).glob("*.gz")):
            (target / p.stem).write_bytes(gzip.decompress(p.read_bytes()))
    return read_d3plot(target / "d3plot")


def block(nx: int, ny: int, nz: int, size) -> tuple[np.ndarray, np.ndarray]:
    """Nodes and hexahedra of a box from 0 to ``size``."""
    axes = [np.linspace(0, s, n + 1) for s, n in zip(size, (nx, ny, nz), strict=True)]
    x = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 3)
    i, j, k = (v.ravel() for v in np.meshgrid(
        *(np.arange(n) for n in (nx, ny, nz)), indexing="ij"))
    n = (ny + 1) * (nz + 1)
    low = i * n + j * (nz + 1) + k
    ring = np.stack([low, low + n, low + n + nz + 1, low + nz + 1], axis=1)
    return x, np.concatenate([ring, ring + 1], axis=1)


def sheet(nx: int, ny: int, size) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.linspace(0, size[0], nx + 1), np.linspace(0, size[1], ny + 1)
    x = np.stack(np.meshgrid(a, b, indexing="ij"), axis=-1).reshape(-1, 2)
    i, j = (v.ravel() for v in np.meshgrid(
        np.arange(nx), np.arange(ny), indexing="ij"))
    low = i * (ny + 1) + j
    quads = np.stack([low, low + ny + 1, low + ny + 2, low + 1], axis=1)
    return np.column_stack([x, np.zeros(len(x))]), quads


def written(folder: Path, x, kind: str, conn, states, parts=None, names=None):
    pid = np.ones(len(conn), dtype=int) if parts is None else np.asarray(parts)
    e = D3Elements(kind, np.arange(1, len(conn) + 1), pid, np.asarray(conn))
    write_d3plot(folder / "d3plot", x, [e], states, part_names=names or {1: "Bar"},
                 overwrite=True)
    return read_d3plot(folder / "d3plot")


def turned(x, angle: float, axis=(0.3, -0.5, 0.8)):
    """Points or the matrix itself, turned in space."""
    a = np.asarray(axis) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    r = np.eye(3) + np.sin(angle) * k + (1 - np.cos(angle)) * k @ k
    return np.asarray(x) @ r.T, r


def six(s) -> np.ndarray:
    s = np.asarray(s)
    return s[..., [0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]]


STRESS = np.array([[0.30, 0.04, -0.02], [0.04, -0.10, 0.05], [-0.02, 0.05, 0.08]])


# --- Solids ------------------------------------------------------------------------


@pytest.mark.parametrize("normal", ["x", "-x", (1.0, 0.25, -0.15)])
def test_a_bar_with_one_stress(tmp_path, normal):
    """Any cut through the same stress gives stress x area vector, also in a bar
    that has turned and grown; with free sides the cut may be oblique."""
    x, conn = block(6, 3, 2, (60.0, 20.0, 10.0))
    moved, r = turned(x * [1.1, 1.2, 0.9] + [5.0, 0, 0], 0.7)
    stress = STRESS if isinstance(normal, str) else np.diag([0.3, 0, 0])
    true = r @ stress @ r.T
    d3 = written(tmp_path, x, "solid", conn, [
        D3State(0.0, x),
        D3State(1.0, moved, solid={"stress": np.tile(six(true), (36, 1, 1))}),
    ])
    cut = section_force(d3, 1, (28.0, 10.0, 5.0), normal)
    # The area vector of the cut surface moves with the material.
    area = 20 * 10 * 1.2 * 0.9 * (-1 if normal == "-x" else 1)
    np.testing.assert_allclose(cut.force[0], 0, atol=1e-12)
    np.testing.assert_allclose(cut.force[1], true @ r[:, 0] * area, rtol=1e-5)
    assert cut.time.tolist() == [0.0, 1.0]
    assert set(cut.elements) == {"solid"} and cut.failed.tolist() == [0, 0]
    if isinstance(normal, str):
        assert cut.elements == {"solid": 6}
        assert cut.area == pytest.approx([200.0, 216.0], rel=1e-5)
        # With shear on its sides too, the element in the cut is pushed at its
        # middle, x = 25.
        lever = r[:, 0] * (25 - 28) * 1.1
        np.testing.assert_allclose(
            cut.moment[1], np.cross(lever, cut.force[1]), atol=1e-3)
        middle = turned([[5 + 28 * 1.1, 12.0, 4.5]], 0.7)[0][0]
        np.testing.assert_allclose(cut.centroid[1], middle, atol=1e-4)


def test_signs_and_numbers_of_a_cut(tmp_path):
    x, conn = block(4, 2, 2, (40.0, 10.0, 10.0))
    pull = np.zeros((16, 1, 6))
    pull[..., 0], pull[..., 3] = 0.2, 0.03
    d3 = written(tmp_path, x, "solid", conn, [
        D3State(0.0, x), D3State(1.0, x, solid={"stress": pull}),
        D3State(2.0, x, solid={"stress": -0.5 * pull})])
    a, b = section_force(d3, "Bar", 15, "x"), section_force(d3, "Bar", 15, "-x")
    for cut in (a, b):                     # tension is positive either way
        np.testing.assert_allclose(cut.normal_force, [0, 20, -10], rtol=1e-6)
        np.testing.assert_allclose(cut.shear_force, [0, 3, 1.5], rtol=1e-6, atol=1e-9)
        assert cut.point[0] == pytest.approx(15) and cut.name == "Bar"
    np.testing.assert_allclose(a.force, -b.force)
    np.testing.assert_allclose(a.total_force, np.hypot(a.normal_force, a.shear_force))
    assert a.peak == (pytest.approx(20), 1.0)
    text = a.summary()
    assert "largest normal force 20 (tension) at 1" in text
    assert "4 solids, area 100" in text
    assert "3 output times, one every 1: a peak between them is not seen" in text
    assert a.table().splitlines()[3] == "| 1 | 20 | 3 | 20 | 3 | 0 | 0 | 0 |"
    # By default: the middle of the longest direction.
    default = section_force(d3, 1)
    assert default.normal == (1, 0, 0) and default.point[0] == pytest.approx(20)
    only = section_force(d3, 1, 15, "x", name="Front", states=[-1])
    assert only.name == "Front" and only.time.tolist() == [2.0]


def test_bending_of_a_bar(tmp_path):
    """Stress that grows with the height: no force, moment = integral of stress x
    lever. The mean stress of an element leaves out what is inside it."""
    x, conn = block(3, 1, 8, (30.0, 6.0, 20.0))
    z = x[conn].mean(axis=1)[:, 2] - 10
    s = np.zeros((24, 1, 6))
    s[:, 0, 0] = 0.01 * z
    d3 = written(tmp_path, x, "solid", conn, [D3State(0.0, x, solid={"stress": s})])
    cut = section_force(d3, 1, 14, "x")
    np.testing.assert_allclose(cut.force, 0, atol=1e-6)
    exact = 0.01 * 6 * 20**3 / 12
    assert cut.moment[0, 1] == pytest.approx(exact * (1 - 1 / 8**2), rel=1e-5)
    # With the stresses at eight points nothing is left out: one layer is enough.
    x, conn = block(3, 1, 1, (30.0, 6.0, 20.0))
    s = np.zeros((3, 8, 6))
    s[:, :, 0] = 0.01 * 10 * np.sign(x[conn][:, :, 2] - 10) / np.sqrt(3)
    d3 = written(tmp_path, x, "solid", conn, [D3State(0.0, x, solid={"stress": s})])
    cut = section_force(d3, 1, 14, "x")
    assert cut.moment[0, 1] == pytest.approx(exact, rel=1e-5)
    np.testing.assert_allclose(cut.force, 0, atol=1e-6)


def _tetrahedra(conn):
    """Six to a hexahedron, all around the same diagonal."""
    ring = [1, 2, 3, 7, 4, 5, 1]
    t = [conn[:, [0, a, b, 6]] for a, b in zip(ring, ring[1:], strict=False)]
    t = np.concatenate(t)
    return np.column_stack([t, *[t[:, 3]] * 4])


def _wedges(conn):
    """Two to a hexahedron, each with its triangles below and above."""
    out = [conn[:, [a, b, b + 4, a + 4, c, c, c + 4, c + 4]]
           for a, b, c in ((0, 1, 2), (0, 2, 3))]
    return np.concatenate(out)


@pytest.mark.parametrize("split", [_tetrahedra, _wedges])
def test_tetrahedra_and_wedges(tmp_path, split):
    x, conn = block(4, 2, 2, (40.0, 12.0, 10.0))
    conn = split(conn)
    assert np.abs(_volume(x[conn])).sum() == pytest.approx(40 * 12 * 10)
    d3 = written(tmp_path, x, "solid", conn, [
        D3State(0.0, x, solid={"stress": np.tile(six(STRESS), (len(conn), 1, 1))})])
    cut = section_force(d3, 1, 17, "x")
    np.testing.assert_allclose(cut.force[0], STRESS[:, 0] * 120, rtol=1e-5)
    assert cut.area[0] == pytest.approx(120)
    np.testing.assert_allclose(cut.centroid[0], [17, 6, 5], rtol=1e-5)


def test_deleted_elements_carry_nothing(tmp_path):
    x, conn = block(3, 2, 1, (30.0, 10.0, 5.0))
    s = np.zeros((6, 1, 6))
    s[..., 0] = 0.1
    on = np.ones(6, dtype=bool)
    off = on.copy()
    off[2] = False                                    # one of the two in the middle
    gone = off.copy()
    gone[3] = False
    d3 = written(tmp_path, x, "solid", conn, [
        D3State(0.0, x, solid={"stress": s, "alive": on}),
        D3State(1.0, x, solid={"stress": s, "alive": off}),
        D3State(2.0, x, solid={"stress": s, "alive": gone})])
    cut = section_force(d3, 1, 15, "x")
    np.testing.assert_allclose(cut.normal_force, [5.0, 2.5, 0], atol=1e-6)
    np.testing.assert_allclose(cut.area, [50, 25, 0])
    assert cut.failed.tolist() == [0, 1, 2]
    assert "2 of the 2 cut elements fail" in cut.summary()
    assert cut.centroid[1, 1] == pytest.approx(7.5)


# --- Shells ------------------------------------------------------------------------


def _resultants(corners, n, m, q, invariant=False):
    """What the solver writes for global tensors: N (force per length), M
    (bending, minus the integral of stress x height) and Q."""
    _, e3, _ = shell_gradients(corners)
    a = shell_axes(corners, e3, invariant)
    local = [np.einsum("nai,ij,nbj->nab", a, v, a) for v in (n, m)]
    out = np.zeros((len(corners), 8))
    for first, v in ((0, local[1]), (5, local[0])):
        out[:, first], out[:, first + 1] = v[:, 0, 0], v[:, 1, 1]
        out[:, first + 2] = v[:, 0, 1]
    out[:, 3], out[:, 4] = a[:, 0] @ q, a[:, 1] @ q
    return out


def _without_resultants(folder, x, conn, values):
    folder.mkdir()
    left = {k: v for k, v in values.items() if k != "resultants"}
    return written(folder, x, "shell", conn, [D3State(0.0, x, shell=left)])


def _three(n, m, t):
    """Stresses of the middle, inner and outer of three points that give N and
    (the solver's) M: global tensors, (layers, 6)."""
    z = np.sqrt(0.6) * np.array([0, -1, 1])
    return np.stack([six(n / t - 6 * m / t**2 * h) for h in z])


@pytest.mark.parametrize("invariant", [False, True])
def test_shells_with_resultants(tmp_path, invariant):
    """A skewed mesh in space: the axes of the resultants are found from the
    stresses in the same file."""
    x, conn = sheet(6, 3, (60.0, 30.0))
    inside = (x[:, 0] > 1) & (x[:, 0] < 59)
    x[inside, 0] += 2.5 * np.sin(x[inside, 1]) + 0.1 * x[inside, 1]
    x[inside & (x[:, 1] > 1) & (x[:, 1] < 29), 1] += 2.0
    conn[::2] = np.roll(conn[::2], 1, axis=1)          # other first sides too
    x, r = turned(x, 0.9)
    t = 1.6
    flat = np.diag([0.20, 0, 0])                       # the long edges are free
    bend = np.diag([0.7, 0, 0])
    q = r @ np.array([0.02, 0, 0])
    n, m = r @ flat @ r.T * t, r @ bend @ r.T
    values = {"stress": np.tile(_three(n, m, t), (18, 1, 1)),
              "thickness": np.full(18, t),
              "resultants": _resultants(x[conn], n, m, q, invariant)}
    d3 = written(tmp_path, x, "shell", conn, [D3State(0.0, x, shell=values)])
    along = r[:, 0]
    cut = section_force(d3, 1, r @ [28.0, 15, 0], along)
    assert cut.source == "the force resultants of the shells" and not cut.notes
    force = n @ along * 30 + 0.02 * 30 * r[:, 2]
    np.testing.assert_allclose(cut.force[0], force, rtol=1e-4, atol=1e-5)
    assert cut.area[0] == pytest.approx(t * 30, rel=0.02)
    # Bending moment per length x length, about the axis in the sheet; the sign
    # of the solver's resultants is that of a moment on the bottom side.
    about = cut.moment[0] @ r
    assert about[1] == pytest.approx(-0.7 * 30, abs=0.02 * 30 * 6)
    # The stresses alone give the same, but for the transverse shear.
    only = section_force(_without_resultants(tmp_path / "s", x, conn, values), 1,
                         r @ [28.0, 15, 0], along)
    assert "3 shell layers" in only.source
    np.testing.assert_allclose(only.force[0], n @ along * 30, rtol=1e-4, atol=1e-5)
    assert (only.moment[0] @ r)[1] == pytest.approx(-0.7 * 30, rel=1e-3)
    # Turned first sides and a wrong kind of axes would give another force.
    wrong = _resultants(x[conn], n, m, q, not invariant)
    assert np.abs(wrong - values["resultants"]).max() > 0.01


def test_bending_moment_of_a_strip_balances_its_shear(tmp_path):
    """A cantilever: shear V at the tip, moment V x (L - x) in every section."""
    x, conn = sheet(10, 2, (100.0, 20.0))
    shear = 0.3                                             # force in z
    lever = 100 - x[conn].mean(axis=1)[:, 0]
    r = np.zeros((20, 8))
    r[:, 0] = shear / 20 * lever                # Mx: minus the integral of stress z
    r[:, 3] = shear / 20
    s = np.zeros((20, 3, 6))
    s[:, 1:, 0] = 6 * r[:, :1] * np.sqrt(0.6) * [1, -1]
    d3 = written(tmp_path, x, "shell", conn, [D3State(0.0, x, shell={
        "stress": s, "thickness": np.ones(20), "resultants": r})])
    for at in (15.0, 45.0, 85.0):
        cut = section_force(d3, 1, at, "x")       # there is no membrane force at all
        assert cut.source == "the force resultants of the shells"
        assert cut.force[0, 2] == pytest.approx(shear)
        # Force in +z at the tip: it turns the part in front about -y.
        assert cut.moment[0, 1] == pytest.approx(-shear * (100 - at), rel=1e-5)


def test_layers_when_there_are_no_resultants(tmp_path):
    x, conn = sheet(4, 2, (40.0, 20.0))

    def force(stress, t=2.0, **more):
        s = np.zeros((8, len(stress), 6))
        s[..., 0] = stress
        d3 = written(tmp_path, x, "shell", conn, [D3State(0.0, x, shell={
            "stress": s, "thickness": np.full(8, t)})])
        return section_force(d3, 1, 15, "x", **more)

    # Middle, inner, outer: a parabola over the height has the exact integral.
    def profile(z):
        return 0.10 + 0.05 * z + 0.06 * z**2

    exact = (0.10 + 0.06 / 3) * 2.0 * 20
    for points in (3, 4, 5, 7):
        z = np.polynomial.legendre.leggauss(points)[0]
        middle = profile(z[[(points - 1) // 2, points // 2]]).mean()
        cut = force([middle, profile(z[0]), profile(z[-1])], layers=points)
        assert cut.normal_force[0] == pytest.approx(exact, rel=1e-6)
        assert f"3 shell layers (weights of {points} Gauss points)" in cut.source
    assert force([0.1, 0.2, 0.3], layers=2).normal_force[0] == pytest.approx(10)
    assert force([0.1]).normal_force[0] == pytest.approx(4)
    with pytest.raises(ValueError, match="layers must be 2 to 10"):
        force([0.1, 0.2, 0.3], layers=11)
    # Five layers, in the order of public runs (middle first) or from the bottom:
    # the bent shape tells which. Room for more layers stays zero.
    z = np.polynomial.legendre.leggauss(5)[0]
    bent = 0.10 + 0.25 * z
    for order in ([2, 0, 1, 3, 4], [0, 1, 2, 3, 4]):
        cut = force([*bent[order], 0.0, 0.0])
        assert cut.normal_force[0] == pytest.approx(0.10 * 2 * 20, rel=1e-6)
        assert not cut.notes
    # Plies of different materials: said, not hidden.
    assert "plies of a composite" in force([0.9, -0.8, 0.7, -0.9, 0.8]).notes[0]


def test_weights_and_arms_of_layers():
    found = _three_layers(3)
    z, w = np.polynomial.legendre.leggauss(3)
    np.testing.assert_allclose(found.weight, [4 / 9, 5 / 18, 5 / 18])
    np.testing.assert_allclose(found.arm[1:], (w * z / 4)[[0, 2]])
    z, w = np.polynomial.legendre.leggauss(4)
    np.testing.assert_allclose(_three_layers(4).weight, [w[1], w[0] / 2, w[0] / 2])
    for n in range(2, 11):
        z = np.polynomial.legendre.leggauss(n)[0]
        found = _three_layers(n)
        assert found.weight.sum() == pytest.approx(1)
        # Stress = height from -1 to 1: moment = thickness squared / 6.
        assert found.arm @ [0, z[0], z[-1]] == pytest.approx(1 / 6)
    nothing, clear = _find_layers(np.zeros((5, 4, 6)))
    assert nothing.weight.tolist() == [1, 0, 0, 0] and clear
    flat, clear = _find_layers(np.ones((5, 4, 6)))     # no bending: any order will do
    assert flat.weight.sum() == pytest.approx(1) and clear
    assert flat.arm.sum() == pytest.approx(0)


def test_resultants_that_do_not_fit_are_not_used(tmp_path):
    x, conn = sheet(4, 2, (40.0, 20.0))
    rng = np.random.default_rng(1)
    s = np.zeros((8, 1, 6))
    s[..., 0] = 0.1
    values = {"stress": s, "thickness": np.ones(8),
              "resultants": rng.normal(size=(8, 8))}
    d3 = written(tmp_path, x, "shell", conn, [D3State(0.0, x, shell=values)])
    cut = section_force(d3, 1, 15, "x")
    assert cut.normal_force[0] == pytest.approx(2.0)
    assert cut.notes[0].startswith("CHECK: the shell force resultants in this file do")


def test_files_without_thickness_or_stress(tmp_path):
    spec = Spec(resultants=False, thickness=False, dead={})
    d3 = read_d3plot(Built(tmp_path, spec).root)
    with pytest.raises(ValueError, match="no shell thickness .*thickness={part: v"):
        section_force(d3, 30, 20, "x")
    cut = section_force(d3, 30, 20, "x", thickness={30: 2.0})
    assert cut.area[0] == pytest.approx(2.0 * np.ptp(d3.nodes[d3.part_nodes(30), 1]))
    spec = Spec(resultants=False, stress_flags=(999, 999), dead={})
    (tmp_path / "b").mkdir()
    d3 = read_d3plot(Built(tmp_path / "b", spec).root)
    with pytest.raises(ValueError, match="neither stresses nor force resultants"):
        section_force(d3, 30, 20, "x")
    (tmp_path / "c").mkdir()
    d3 = read_d3plot(Built(tmp_path / "c", Spec(stress_flags=(999, 999))).root)
    cut = section_force(d3, 30, 20, "x")
    assert "axes of the shell force resultants cannot be checked" in cut.notes[0]


# --- Thick shells, beams, rigid parts -------------------------------------------------


class _Uniform(Built):
    """Every layer of the thick shells has the same stress."""

    def value(self, kind, state):
        out = super().value(kind, state)
        if kind == "tshell":
            per = self.per_point + self.spec.neips
            for k in range(self.spec.points):
                out[:, k * per : k * per + 6] = six(STRESS)
        return out


@pytest.mark.parametrize("points", [1, 3, 4])
def test_thick_shells(tmp_path, points):
    d3 = read_d3plot(_Uniform(tmp_path, Spec(thick=True, points=points)).root)
    corners = d3.nodes[d3.part_nodes(50)]
    middle = corners.mean(axis=0)
    cut = section_force(d3, 50, middle, "y", states=[0])
    wide = np.ptp(corners, axis=0)
    np.testing.assert_allclose(
        cut.force[0], STRESS[:, 1] * wide[0] * wide[2], rtol=1e-5)
    assert set(cut.elements) == {"tshell"}


def test_beams(tmp_path):
    x = np.array([[0.0, 0, 0], [10, 0, 0], [20, 5, 0], [0, 8, 0], [10, 8, 0]])
    f = np.zeros((3, 6))
    f[:, 0] = [3.0, 2.0, -1.0]                               # axial
    f[:, 1] = 0.5                                            # shear, no third node
    on = np.array([True, True, False])
    d3 = written(tmp_path, x, "beam", [[0, 1], [1, 2], [3, 4]], [
        D3State(0.0, x, beam={"forces": f, "alive": [True] * 3}),
        D3State(1.0, x, beam={"forces": f, "alive": on})])
    cut = section_force(d3, 1, 5, "x")
    np.testing.assert_allclose(cut.normal_force, [3 - 1, 3])
    assert cut.elements == {"beam": 2} and cut.area.tolist() == [0, 0]
    assert cut.failed.tolist() == [0, 1]
    assert "no third node" in cut.notes[0]
    slope = np.array([10, 5, 0]) / np.hypot(10, 5)
    other = section_force(d3, 1, 15, "x")
    np.testing.assert_allclose(other.force[0], 2 * slope, rtol=1e-6)


def test_a_rigid_part_is_named(tmp_path):
    x, conn = block(4, 2, 1, (40.0, 10.0, 5.0))
    s = np.zeros((8, 1, 6))
    s[1::2, 0, 0] = 0.1                                     # the second row in y
    parts = np.where(np.arange(8) % 4 < 2, 1, 2)
    parts = np.array([1, 2] * 4)
    d3 = written(tmp_path, x, "solid", conn, [
        D3State(0.0, x), D3State(1.0, x, solid={"stress": s})],
        parts=parts, names={1: "Block", 2: "Bar"})
    cut = section_force(d3, None, 15, "x")
    assert cut.normal_force[1] == pytest.approx(2.5)
    assert "Part 1 Block carries no force at any time. If it is rigid" in cut.notes[0]
    assert not section_force(d3, 2, 15, "x").notes
    idle = section_force(d3, 1, 15, "x")
    assert "no force at any of the times" in idle.summary()


def test_what_cannot_be_cut(tmp_path):
    x, conn = block(4, 1, 1, (40.0, 10.0, 5.0))
    d3 = written(tmp_path, x, "solid", conn, [D3State(0.0, x)])
    with pytest.raises(ValueError, match="does not cut these parts: .* they end 10 "
                                         "behind it"):
        section_force(d3, 1, 50, "x")
    with pytest.raises(ValueError, match="they begin 12 in front of it"):
        section_force(d3, 1, -12, "x")
    for bad in ((1, 2), (1, 2, np.nan)):
        with pytest.raises(ValueError, match="a position along the normal or a point"):
            section_force(d3, 1, bad, "x")
    with pytest.raises(KeyError, match="Rail"):
        section_force(d3, "Rail*")
    with pytest.raises(ValueError, match="they end at it"):
        section_force(d3, 1, 40, "x")
    # A plane through nodes cuts the elements in front of it, and only these.
    cut = section_force(d3, 1, 20, "x")
    assert cut.elements == {"solid": 1}


# --- Output --------------------------------------------------------------------------


@pytest.fixture(scope="module")
def car(tmp_path_factory):
    """The made-up car: its shells carry what its secforc says."""
    run = simulate(frontal_model("baseline"))
    path = write_car_run(tmp_path_factory.mktemp("car"), run, states=26)
    return read_d3plot(path), run


def test_cuts_of_the_car_are_its_secforc(car):
    d3, run = car
    told = run.section_output(d3.time)
    for k, sid in enumerate(told.ids):
        name = told.names[sid]
        front = d3.nodes[d3.part_nodes(name)][:, 0]
        normal = "-x" if told.data["x_force"][:, k].sum() > 0 else "x"
        want = np.stack([told.data[f"{a}_force"][:, k] for a in "xyz"], axis=1)
        for share in (0.15, 0.5, 0.85):
            at = front.min() + share * np.ptp(front) + 0.4
            cut = section_force(d3, name, at, normal)
            np.testing.assert_allclose(cut.force, want, atol=0.002)
            assert cut.elements == {"shell": 16} and not cut.notes
            assert np.all(cut.normal_force <= 1e-3)                  # compression


def test_cuts_go_to_the_load_path_tools(car):
    d3, run = car
    cuts = [section_force(d3, f"Front rail {side}", -600, "x") for side in ("LH", "RH")]
    out = section_output(cuts)
    assert out.kind == "secforc" and out.ids == (1, 2)
    assert out.names == {1: "Front rail LH", 2: "Front rail RH"}
    np.testing.assert_allclose(out.data["x_force"][:, 0], cuts[0].force[:, 0])
    np.testing.assert_allclose(out.data["total_force"][:, 1], cuts[1].total_force)
    np.testing.assert_allclose(out.data["area"][0], [cuts[0].area[0], cuts[1].area[0]])
    energies = run.part_energies(d3.time)
    told = run.section_output(d3.time)
    forces = force_metrics(section_forces(CrashRun("from d3plot", energies, out)))
    own = force_metrics(section_forces(CrashRun("secforc", energies, told), [13, 14]))
    assert [m.peak for m in forces] == pytest.approx([m.peak for m in own], rel=1e-4)
    one = section_output(cuts[0])
    assert one.ids == (1,)
    with pytest.raises(ValueError, match="at least one section"):
        section_output([])
    with pytest.raises(ValueError, match="same output times"):
        section_output([cuts[0], section_force(d3, "Front rail RH", -600, "x",
                                               states=[0, 1])])


def test_csv(car, tmp_path):
    d3, _ = car
    cut = section_force(d3, "Crash box LH", -200, "x")
    with cut.to_csv(tmp_path / "cut.csv").open(encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == d3.n_states
    assert [float(r["normal_force"]) for r in rows] == pytest.approx(
        cut.normal_force.tolist(), rel=1e-6)
    assert float(rows[-1]["x_centroid"]) == pytest.approx(cut.centroid[-1, 0], rel=1e-6)


def test_command(car, tmp_path, capsys):
    d3, _ = car
    root = str(d3.path)
    told = section_force(d3, "Front rail LH", -700, "x").peak[0]
    assert main([root, "--info", "--section", "Front rail LH", "--at", "-400", "-700",
                 "--normal", "-x", "--csv", str(tmp_path), "--top", "4"]) == 0
    text = capsys.readouterr().out
    assert text.count("Front rail LH: cut at") == 2
    assert f"largest normal force {abs(told):.4g} (compression)" in text
    assert "Highest" not in text and "| Part |" not in text         # --info
    assert sorted(p.name for p in tmp_path.iterdir()) == ["section_1.csv",
                                                          "section_2.csv"]
    assert main([root, "--at", "-400"]) == 2
    assert "--at and --normal belong to --section" in capsys.readouterr().out
    assert main([root, "--section", "Front rail LH", "--normal", "up"]) == 2
    assert main([root, "--section", "No such part"]) == 2


# --- Real runs -----------------------------------------------------------------------


def _masses(d3, kind: str, part: int) -> np.ndarray:
    """Mass of each node from the part's mass in the file."""
    e = d3.elements(kind, part)
    x = d3.nodes[e.nodes]
    size = (np.linalg.norm(x[:, 1] - x[:, 0], axis=1) if kind == "beam"
            else _volume(x))
    energies = d3.part_energies()
    total = energies.extra["mass"][0, list(energies.part_ids).index(part)]
    out = np.zeros(d3.n_nodes)
    k = e.nodes.shape[1]
    np.add.at(out, e.nodes.ravel(), np.repeat(total * size / size.sum() / k, k))
    return out


def test_projectile_force_is_mass_times_acceleration(tmp_path):
    """LS-DYNA R14 (Ansys example data, MIT), 35 microseconds into the impact.
    Nothing but the section holds the rear of the projectile, so its force is
    the mass times the acceleration of the rear, and its moment the same with
    levers. The model is one half: across its plane of symmetry (y) the
    support also pushes."""
    d3 = unpack("ansys_example_data/d3plot_projectile", tmp_path,
                "ansys_example_data/d3plot_projectile/middle")
    state = d3.nearest_state(35.0)
    assert d3.time[state] == pytest.approx(34.99, abs=0.01)
    flight = d3.velocity(0, parts="Projectile").mean(axis=0)
    flight /= np.linalg.norm(flight)
    mass = _masses(d3, "solid", 1)
    used = d3.part_nodes("Projectile")
    along = d3.nodes[used] @ flight
    for share, force_error, moment_error in ((0.25, 5e-4, 0.01), (0.5, 1e-3, 0.012)):
        at = along.min() + share * np.ptp(along)
        cut = section_force(d3, "Projectile", at, flight, states=[state])
        rear = used[along < at]
        push = mass[rear, None] * d3._nodal_values("acceleration", state, rear)
        x = d3._nodal_values("coordinates", state, rear) - cut.centroid[0]
        want, turn = push.sum(axis=0), np.cross(x, push).sum(axis=0)
        error = np.linalg.norm((cut.force[0] - want)[[0, 2]]) / np.linalg.norm(want)
        assert error < force_error
        assert cut.moment[0, 1] == pytest.approx(turn[1], rel=moment_error)
        assert cut.normal_force[0] < 0 and not cut.notes


def test_cantilever_of_shells(tmp_path):
    """LS-DYNA R9.2 (test data of lasso-python, BSD-3): strips held at x = 0 and
    pushed down at x = 50. Five layers and force resultants are in the file:
    they agree only with the layers in the right order."""
    d3 = unpack("lasso_python/d3plot_solid_int", tmp_path)
    for part in (3000, 4000):
        cuts = [section_force(d3, part, at, "x") for at in (6, 18, 31, 44)]
        shear = np.stack([c.force[:, 2] for c in cuts], axis=1)
        assert np.all(np.ptp(shear, axis=1) < 2e-3 * np.abs(shear).mean(axis=1))
        for cut in cuts:
            assert "force resultants" in cut.source and not cut.notes
            assert np.abs(cut.force[:, :2]).max() < 1e-3 * np.abs(shear).max()
        # At the first time the end is free to turn: moment = shear x lever.
        x = d3.coordinates(0)[d3.part_nodes(part)]
        tip = x[np.isclose(d3.nodes[d3.part_nodes(part), 0], 50)].mean(axis=0)
        for cut in cuts:
            lever = tip[0] - cut.centroid[0, 0]
            assert -cut.moment[0, 1] == pytest.approx(cut.force[0, 2] * lever, rel=1e-3)


def test_cantilever_of_solids(tmp_path):
    """The same beam of fully integrated solids: the same shear in every section."""
    d3 = unpack("lasso_python/d3plot_solid_int", tmp_path)
    for part in (1000, 2000):
        shear = np.stack([section_force(d3, part, at, "x").force[:, 2]
                          for at in (6, 18, 31, 44)], axis=1)
        assert np.all(np.ptp(shear, axis=1) < 0.02 * np.abs(shear).mean(axis=1))


def test_free_nodes_of_a_beam_grid_are_in_balance(tmp_path):
    """LS-DYNA R10 (Ansys example data, MIT): the forces of the beams at a node
    are its mass times acceleration, except under the ball and at the supported
    edge. The beams have turned by up to 30 degrees here, and how far one has
    turned about its own axis is not in the file: 2.5 % are left, without the
    shear forces 5.6 % and with their signs changed 11 %."""
    d3 = unpack("ansys_example_data/d3plot_beam", tmp_path)
    mass = _masses(d3, "beam", 1)
    rows = d3._rows("beam", 1)
    nodes = d3._connectivity["beam"][0][rows]
    whole = _Group("beam", rows, nodes, nodes > 0, nodes[:, None], np.zeros((1, 1)),
                   np.ones(len(rows)))
    every = np.arange(d3.n_nodes)
    x = d3._nodal_values("coordinates", 0, every)
    push = mass[:, None] * d3._nodal_values("acceleration", 0, every)
    force = _beam_forces(d3, whole, 0, x[nodes])
    along = x[nodes[:, 1]] - x[nodes[:, 0]]
    along /= np.linalg.norm(along, axis=1)[:, None]
    axial = (force * along).sum(axis=1)[:, None] * along
    np.testing.assert_allclose(
        (force * along).sum(axis=1), d3.values("axial_force", "beam"), rtol=1e-5)
    place = np.abs(d3.nodes[:, :2]).max(axis=1)
    used = np.isin(every, nodes)
    size = np.sqrt((force**2).sum(axis=1).mean())

    def left(force, where):
        rest = push.copy()
        np.add.at(rest, nodes[:, 1], force)
        np.add.at(rest, nodes[:, 0], -force)
        return np.sqrt((rest[used & where] ** 2).sum(axis=1).mean()) / size

    free = (place > 70) & (place < 149)
    assert left(force, free) < 0.027
    assert left(axial, free) > 0.05
    assert left(2 * axial - force, free) > 0.10
    assert left(force, place > 149) > 0.5
