"""Pictures of d3plot: which face is in front, values, camera, PNG files."""

import struct
import zlib

import numpy as np
import pytest

from crashmetrics.d3plot import D3Elements, D3State, read_d3plot, write_d3plot
from crashmetrics.d3plot import main as d3plot_main
from crashmetrics.d3plot._geometry import skin
from crashmetrics.d3plot.car import CarModel, write_car_run
from crashmetrics.d3plot.picture import (
    STRAIN_COLOURS,
    VIEWS,
    Scene,
    encode_png,
    ghost,
    nearest_faces,
    values_at_pixels,
    write_picture,
)
from crashmetrics.synthetic import frontal_model, simulate


def decode(data):
    """Pixels (h, w, 4) of a PNG file with a palette, by the PNG standard."""
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    at, parts = 8, {}
    while at < len(data):
        size, name = struct.unpack(">I4s", data[at:at + 8])
        body = data[at + 8:at + 8 + size]
        check = struct.unpack(">I", data[at + 8 + size:at + 12 + size])[0]
        assert check == zlib.crc32(name + body)
        parts[name] = parts.get(name, b"") + body
        at += 12 + size
    w, h, depth, kind, *rest = struct.unpack(">IIBBBBB", parts[b"IHDR"])
    assert (depth, kind, rest) == (8, 3, [0, 0, 0])
    raw = np.frombuffer(zlib.decompress(parts[b"IDAT"]), np.uint8).reshape(h, w + 1)
    assert not raw[:, 0].any()  # no filter
    colours = np.frombuffer(parts[b"PLTE"], np.uint8).reshape(-1, 3)
    cover = np.frombuffer(parts[b"tRNS"], np.uint8)
    assert len(colours) == len(cover) <= 256
    return np.concatenate([colours, cover[:, None]], axis=1)[raw[:, 1:]]


def grid(n, m, angle=0.0, size=60.0, at=(50.0, 50.0), seed=None):
    """A turned panel of n x m quadrilaterals as points and faces."""
    x, y = np.meshgrid(np.linspace(-0.5, 0.5, n + 1), np.linspace(-0.5, 0.5, m + 1),
                       indexing="ij")
    p = np.column_stack([x.ravel(), y.ravel()]) * size
    if seed is not None:
        inner = np.all(np.abs(p) < 0.49 * size, axis=1)
        p[inner] += np.random.default_rng(seed).uniform(-0.25, 0.25, (inner.sum(), 2)
                                                        ) * size / max(n, m)
    c, s = np.cos(angle), np.sin(angle)
    p = p @ np.array([[c, s], [-s, c]]) + at
    i, j = (a.ravel() for a in np.meshgrid(np.arange(n), np.arange(m), indexing="ij"))
    k = i * (m + 1) + j
    faces = np.column_stack([k, k + m + 1, k + m + 2, k + 1])
    return np.column_stack([p, np.zeros(len(p))]), faces


# --- Which face is in front ------------------------------------------------------


@pytest.mark.parametrize("angle", [0.0, 0.3, 0.7854, 1.2])
@pytest.mark.parametrize("cells", [1, 3, 11, 90])
def test_a_panel_has_no_holes(cells, angle):
    p, faces = grid(cells, cells, angle, seed=cells)
    front, _ = nearest_faces(p, faces, 100, 100)
    y, x = np.mgrid[0:100, 0:100] + 0.5 - 50.0
    c, s = np.cos(angle), np.sin(angle)
    inside = np.maximum(abs(c * x + s * y), abs(-s * x + c * y))
    # All of the panel, nothing beside it (half a pixel is open).
    assert (front[inside < 29.5] >= 0).all()
    assert (front[inside > 31.0] == -1).all()


def test_the_nearest_face_wins_whatever_the_order():
    near, faces = grid(2, 2, size=30.0)
    far, _ = grid(2, 2, size=60.0)
    near[:, 2], far[:, 2] = 5.0, -5.0
    for first, second in ((near, far), (far, near)):
        points = np.vstack([first, second])
        both = np.vstack([faces, faces + len(first)])
        front, depth = nearest_faces(points, both, 100, 100)
        mine = front < 4 if first is near else front >= 4
        assert np.array_equal(mine & (front >= 0), depth == 5.0)
        assert (depth == 5.0).sum() == 900 and (depth == -5.0).sum() == 2700
        assert np.isneginf(depth[front < 0]).all()


def test_two_panels_that_cross():
    a, faces = grid(1, 1, size=80.0)
    b = a.copy()
    a[:, 2], b[:, 2] = 0.0, a[:, 0] - 50.0  # b is nearer on the right
    front, depth = nearest_faces(np.vstack([a, b]), np.vstack([faces, faces + 4]),
                                 100, 100)
    assert (front[50, 10:50] == 0).all() and (front[50, 50:90] == 1).all()
    assert depth[50, 80] == pytest.approx(30.5)


def test_what_lies_outside_the_picture_is_cut():
    p, faces = grid(5, 5, 0.4, size=500.0)
    front, _ = nearest_faces(p, faces, 100, 60)
    assert front.shape == (60, 100) and (front >= 0).all()
    front, _ = nearest_faces(p + [10_000.0, 0, 0], faces, 100, 60)
    assert (front == -1).all()


def test_faces_are_drawn_in_pieces(monkeypatch):
    from crashmetrics.d3plot import picture

    p, faces = grid(30, 30, 0.5, seed=1)
    p[:, 2] = np.sin(p[:, 0]) * 10
    whole = nearest_faces(p, faces, 100, 100)
    monkeypatch.setattr(picture, "_FACES_AT_ONCE", 77)
    monkeypatch.setattr(picture, "_CHUNK", 50)
    pieces = nearest_faces(p, faces, 100, 100)
    assert np.array_equal(whole[0], pieces[0])
    np.testing.assert_allclose(whole[1], pieces[1])


def test_a_panel_seen_from_its_edge_is_a_line():
    # Vertical in the picture and exactly from the edge.
    p = np.array([[50, 10, 0], [50, 90, 0], [50, 90, 40], [50, 10, 40]], dtype=float)
    front, _ = nearest_faces(p, np.array([[0, 1, 2, 3]]), 100, 100)
    assert (front[11:89].max(axis=1) == 0).all()
    assert (front >= 0).sum() <= 2 * 82


def test_triangles_repeat_their_last_node():
    p = np.array([[10, 10, 0], [90, 10, 0], [10, 90, 0]], dtype=float)
    front, _ = nearest_faces(p, np.array([[0, 1, 2, 2]]), 100, 100)
    assert abs((front == 0).sum() - 3200) < 60


def test_values_between_the_nodes_are_exact_for_a_plane():
    p, faces = grid(7, 5, 0.3, seed=3)
    faces = np.vstack([faces, [[0, 1, 6, 6]]])
    front, _ = nearest_faces(p, faces, 100, 100)
    value = 3.0 + 0.7 * p[:, 0] - 0.2 * p[:, 1]
    at = values_at_pixels(front, p, faces, value)
    y, x = np.mgrid[0:100, 0:100] + 0.5
    seen = front >= 0
    assert np.isnan(at[~seen]).all()
    np.testing.assert_allclose(at[seen], (3.0 + 0.7 * x - 0.2 * y)[seen], atol=0.05)
    value[faces[0, 0]] = np.nan
    at = values_at_pixels(front, p, faces, value)
    assert np.isnan(at[seen]).any() and np.isfinite(at[seen]).mean() > 0.9


# --- The outer faces of solids -----------------------------------------------------


def test_only_the_outside_of_solids_is_drawn():
    n = np.arange(3 * 4 * 5).reshape(3, 4, 5)
    bricks = np.array([
        [n[i, j, k], n[i + 1, j, k], n[i + 1, j + 1, k], n[i, j + 1, k],
         n[i, j, k + 1], n[i + 1, j, k + 1], n[i + 1, j + 1, k + 1], n[i, j + 1, k + 1]]
        for i in range(2) for j in range(3) for k in range(4)])
    faces, owner = skin(bricks, np.arange(24))
    assert len(faces) == 2 * (2 * 3 + 3 * 4 + 2 * 4)
    # No face has a node from the inside of the block.
    assert not np.isin(n[1:-1, 1:-1, 1:-1], faces).any()
    assert set(owner.tolist()) == set(range(24))


def test_wedges_and_tetrahedra():
    # A cube of two wedges: 4 triangles and 4 of 5 quadrilaterals outside.
    wedges = np.array([[0, 1, 5, 4, 3, 3, 7, 7], [1, 2, 6, 5, 3, 3, 7, 7]])
    faces, _ = skin(wedges, np.arange(2))
    sizes = [len(set(f)) for f in faces.tolist()]
    assert sorted(sizes) == [3, 3, 3, 3, 4, 4, 4, 4]
    # Six tetrahedra around the diagonal of a cube: 12 triangles outside.
    ring = [1, 2, 3, 7, 4, 5, 1]
    tetra = np.array([[0, a, b, 6, 6, 6, 6, 6]
                      for a, b in zip(ring[:-1], ring[1:], strict=True)])
    faces, _ = skin(tetra, np.arange(6))
    assert len(faces) == 12 and all(len(set(f)) == 3 for f in faces.tolist())


# --- The file ------------------------------------------------------------------------


def test_png_with_few_colours_is_exact():
    rng = np.random.default_rng(0)
    palette = rng.integers(0, 256, (200, 4), dtype=np.uint8)
    pixels = palette[rng.integers(0, 200, (37, 53))]
    assert np.array_equal(decode(encode_png(pixels)), pixels)


def test_png_with_many_colours_takes_the_nearest():
    x = np.linspace(0, 255, 120)
    pixels = np.empty((80, 120, 4), dtype=np.uint8)
    pixels[..., 0], pixels[..., 1] = x, np.linspace(0, 255, 80)[:, None]
    pixels[..., 2], pixels[..., 3] = 90, 255
    back = decode(encode_png(pixels)).astype(int)
    assert abs(back - pixels.astype(int)).max() < 256  # all pixels have a colour
    pixels[..., 0] = pixels[..., 0] // 4  # 64 x 80 colours, close to each other
    back = decode(encode_png(pixels)).astype(int)
    assert abs(back - pixels.astype(int)).mean() < 40


def test_pale_picture_with_another_on_top():
    under = np.full((2, 2, 4), (100, 150, 200, 255), dtype=np.uint8)
    over = np.zeros((2, 2, 4), dtype=np.uint8)
    over[0, 0] = (10, 20, 30, 255)
    out = ghost(under, over)
    assert out[0, 0].tolist() == [10, 20, 30, 255]
    assert out[1, 1, :3].tolist() == [100, 150, 200] and 60 < out[1, 1, 3] < 90


# --- Pictures of a run --------------------------------------------------------------


@pytest.fixture(scope="module")
def car(demo_folder):
    return read_d3plot(demo_folder / "runs" / "loop1")


def coloured(pixels):
    """Pixels in a colour of the plastic strain (red well above blue)."""
    p = pixels.astype(int)
    return (p[..., 0] - p[..., 2] > 60) & (p[..., 3] == 255)


@pytest.mark.parametrize("view", VIEWS)
def test_every_view_holds_the_whole_model(car, view):
    scene = Scene(car)
    states = [0, car.n_states - 1]
    camera = scene.camera(view, states, 300)
    assert camera.width == 300 and 1 <= camera.height <= 0.62 * 300 + 1
    for state in states:
        at = camera.place(car.coordinates(state, parts=scene.parts))
        assert at[:, 0].min() >= 0 and at[:, 0].max() <= camera.width
        assert at[:, 1].min() >= -0.5 and at[:, 1].max() <= camera.height + 0.5
    axes = np.stack([camera.right, camera.up, camera.towards])
    np.testing.assert_allclose(axes @ axes.T, np.eye(3), atol=1e-12)


def test_views_follow_the_direction_of_travel(car):
    scene = Scene(car)
    assert scene.travel().tolist() == [1.0, 0.0, 0.0]
    side, top = scene.camera("side"), scene.camera("top")
    assert side.right == (1.0, 0.0, 0.0) and side.up == (0.0, 0.0, 1.0)
    assert top.right == (1.0, 0.0, 0.0) and top.towards.tolist() == [0.0, 0.0, 1.0]
    assert scene.camera("front").towards.tolist() == [1.0, 0.0, 0.0]
    back = np.array([-1.0, 0.0, 0.0])
    assert scene.camera("side", travel=back).right == (-1.0, 0.0, 0.0)
    assert scene.camera("-y").towards.tolist() == [0.0, -1.0, 0.0]
    with pytest.raises(ValueError, match="Unknown view 'left'; known: iso, side"):
        scene.camera("left")


def test_strain_is_coloured_where_it_is(car):
    scene = Scene(car)
    camera = scene.camera("side", (0, -1), 400)
    start, end = scene.draw(camera, 0), scene.draw(camera, -1)
    assert not coloured(start).any()
    row, col = np.nonzero(coloured(end))
    # Only the front end folds: the right quarter of the car.
    assert len(col) > 100 and col.min() > 0.7 * camera.width
    assert not coloured(scene.draw(camera, -1, quantity=None)).any()
    strong = scene.draw(camera, -1, bands=(0.001,))
    assert coloured(strong).sum() > coloured(end).sum()
    with pytest.raises(ValueError, match="At most 4 bands"):
        scene.draw(camera, -1, bands=(0.1, 0.2, 0.3, 0.4, 0.5))


def test_pictures_of_several_states_are_those_of_draw(car):
    scene = Scene(car)
    camera = scene.camera("iso", (0, -1), 240)
    states = [0, 5, 11, 17, 24, 24, 3]
    many = scene.pictures(camera, states)
    assert many == [encode_png(scene.draw(camera, s)) for s in states]
    assert len(set(many)) == 6


def test_parts_to_draw_and_to_leave_out(car):
    rails = Scene(car, ["Front rail*"])
    assert rails.parts == [120, 121]
    rest = Scene(car, hide=["Front rail*", 200])
    assert set(rest.parts) == set(car.parts) - {120, 121, 200}
    camera = Scene(car).camera("side", (-1,), 300)
    assert 0 < (rails.draw(camera)[..., 3] > 0).sum() < 2500
    with pytest.raises(ValueError, match="no shells or solids"):
        Scene(car, ["Flange welds"])
    with pytest.raises(ValueError, match="no shells or solids"):
        Scene(car, ["Front rail*"], hide=[120, 121])


def test_write_picture_and_the_command(car, tmp_path, capsys):
    path = write_picture(car, tmp_path / "crash.png", view="side", width=320)
    pixels = decode(path.read_bytes())
    assert pixels.shape[1] == 320 and coloured(pixels).any()
    assert (pixels[..., 3] == 0).any()  # the ground is transparent
    out = tmp_path / "rails.png"
    code = d3plot_main([str(car.path), "--parts", "Front rail*", "--every", "12",
                        "--picture", str(out), "--view", "-y"])
    assert code == 0 and f"written: {out}" in capsys.readouterr().out
    assert decode(out.read_bytes()).shape[1] == 1600


def _panel_run(folder, strain, alive=None, times=(0.0, 1.0)):
    """A flat panel of 4 x 4 shells with given plastic strain per state."""
    x, y = np.meshgrid(np.arange(5.0) * 10, np.arange(5.0) * 10, indexing="ij")
    xyz = np.column_stack([x.ravel(), y.ravel(), np.zeros(25)])
    i, j = (a.ravel() for a in np.meshgrid(np.arange(4), np.arange(4), indexing="ij"))
    k = i * 5 + j
    shells = D3Elements("shell", np.arange(1, 17), np.repeat([1, 2], 8),
                        np.column_stack([k, k + 5, k + 6, k + 1]))
    on = [np.ones(16, bool)] * len(times) if alive is None else alive
    states = [
        D3State(t, xyz, shell={"plastic_strain": np.asarray(s, float)[:, None],
                               "alive": a})
        for t, s, a in zip(times, strain, on, strict=True)]
    folder.mkdir(exist_ok=True)
    write_d3plot(folder / "d3plot", xyz, [shells], states, part_names={1: "A", 2: "B"})
    return read_d3plot(folder)


def test_flag_of_composites_is_no_strain(tmp_path):
    # Part 1 holds 1 everywhere from the start: "intact", not 100 % strain.
    first = np.repeat([1.0, 0.0], 8)
    last = np.repeat([1.0, 0.3], 8)
    run = _panel_run(tmp_path / "run", [first, last])
    scene = Scene(run)
    camera = scene.camera("z", (-1,), 200)
    image = coloured(scene.draw(camera, -1))
    # The middle of every shell, on the picture.
    x, y = np.meshgrid(np.arange(4) * 10.0 + 5, np.arange(4) * 10.0 + 5, indexing="ij")
    at = camera.place(np.column_stack([x.ravel(), y.ravel(), np.zeros(16)]))
    col, row = np.floor(at[:, :2]).astype(int).T
    assert image[row, col].tolist() == [False] * 8 + [True] * 8


def test_failed_elements_leave_a_hole(tmp_path):
    zero = np.zeros(16)
    gone = np.ones(16, bool)
    gone[5] = False
    run = _panel_run(tmp_path / "run", [zero, zero], [np.ones(16, bool), gone])
    scene = Scene(run)
    camera = scene.camera("z", (0,), 200)
    whole, torn = scene.draw(camera, 0)[..., 3], scene.draw(camera, 1)[..., 3]
    lost = (whole > 0) & (torn == 0)
    # One of 16 shells, less the outline around the hole.
    assert 0.8 < lost.sum() / ((whole > 0).sum() / 16) < 1.0
    # All of part 1 is gone at the end.
    half = np.repeat([False, True], 8)
    run = _panel_run(tmp_path / "all", [zero, zero], [np.ones(16, bool), half])
    scene = Scene(run, [1])
    camera = scene.camera("z", (0, 1), 100)
    assert scene.draw(camera, 0).any() and not scene.draw(camera, 1).any()


# --- The made-up car -----------------------------------------------------------------


def test_the_car_belongs_to_the_simulated_run(tmp_path):
    from crashmetrics.d3plot import intrusion_history, intrusion_map, part_table

    run = simulate(frontal_model("weak_welds_front_rail_lh"))
    write_car_run(tmp_path, run, toe_board_thickness=1.5, states=9)
    plot = read_d3plot(tmp_path)
    assert all(c.passed for c in plot.verify())
    car = CarModel(run, toe_board_thickness=1.5)
    toe = intrusion_map(plot, "Toe board", reference_parts="Rear floor", direction="-x")
    assert toe.peak.node_id == car.footrest_node
    want = max(car.intrusion(car.footrest_node, t) for t in plot.time)
    assert toe.peak.dynamic == pytest.approx(want, abs=1e-3)
    nodes = [car.footrest_node, car.tunnel_node]
    t, moved = intrusion_history(plot, nodes, reference_parts="Rear floor",
                                 direction="-x")
    want = [[car.intrusion(n, v) for n in nodes] for v in t]
    np.testing.assert_allclose(moved, want, atol=1e-3)
    _, total = intrusion_history(plot, nodes[0], reference_parts="Rear floor")
    assert (total[:, 0] >= moved[:, 0] - 1e-9).all()
    # Energies of the parts as in matsum, failed welds as in swforc.
    energies = run.part_energies(plot.time[-1:])
    given = dict(zip(energies.part_ids.tolist(), energies.internal[0], strict=True))
    for row in part_table(plot).rows:
        if row.part_id in given and given[row.part_id] > 1:
            assert row.internal_energy == pytest.approx(given[row.part_id], rel=1e-4)
    gone = plot.failed_elements()
    fails = np.isfinite(run.weld_failure_time)
    assert sorted(gone.element_ids) == sorted(np.array(run.weld_ids)[fails])
    # The front stays at the wall while the car moves on.
    beam = plot.coordinates(-1, parts=["Bumper beam"])[:, 0]
    assert beam.max() < 25 and run.displacement.max() > 400
    with pytest.raises(ValueError, match="not on the toe board"):
        car.intrusion(1000001, 50.0)


def test_strain_colours_are_the_ones_of_the_key():
    assert len(STRAIN_COLOURS) == 4 and all(len(c) == 7 for c in STRAIN_COLOURS)


def test_every_weld_of_the_car_lies_on_its_part(tmp_path):
    """Weld 120001 belongs to part 120, first from the front."""
    run = simulate(frontal_model("weak_welds_front_rail_lh"))
    write_car_run(tmp_path, run, states=3)
    d3 = read_d3plot(tmp_path)
    beams, shells, x = d3.elements("beam"), d3.elements("shell"), d3.nodes
    assert beams.ids.tolist() == list(run.weld_ids)
    lines = [w for p in run.model.paths for w in p.welds]
    assert len(lines) == 8 and sum(w.count for w in lines) == len(beams)
    for line in lines:
        rows = [list(run.weld_ids).index(i) for i in line.ids]
        at = x[beams.nodes[rows, 0]]
        part = x[np.unique(shells.nodes[shells.part_ids == line.part_id])]
        low, high = part.min(axis=0), part.max(axis=0)
        assert (at[:, :2] > low[:2]).all() and (at[:, :2] < high[:2]).all()
        assert (np.diff(at[:, 0]) < 0).all()  # numbered front to rear
    gone = ~d3.alive("beam", -1)
    assert gone.sum() == 14
    assert (x[beams.nodes[gone, 0], 0] > -900.0).all()  # all on the front rail
