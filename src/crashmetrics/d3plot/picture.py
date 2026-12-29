"""Pictures of the deformed model as PNG files, with NumPy alone.

The outer surface of shells, thick shells and solids is drawn on a grid of
pixels: the element nearest to the viewer wins each pixel. Surfaces are grey
and shaded by their angle to the viewer, plastic strain is coloured in bands,
and the outlines of the parts are drawn as lines. A picture has the same size
whatever the number of elements, and it needs neither a graphics card nor a
post-processor.

`write_picture` writes one picture; `Scene` draws many states of a run with
the same camera (`crashmetrics.report` does).
"""

from __future__ import annotations

import math
import os
import struct
import zlib
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from crashmetrics.d3plot.reader import D3plot, Parts, as_d3plot

__all__ = ["STRAIN_BANDS", "VIEWS", "Camera", "Scene", "write_picture"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
ByteArray = NDArray[np.uint8]

VIEWS = ("iso", "side", "top", "front", "x", "-x", "y", "-y", "z", "-z")
"""``iso``, ``side``, ``top`` and ``front`` follow the direction of travel:
the vehicle drives to the right, or towards the viewer for ``front``. ``x``,
``-x`` ... are seen from that side of the model."""

STRAIN_BANDS = (0.05, 0.1, 0.2, 0.4)
"""Limits between the colours of the plastic strain."""

STRAIN_COLOURS = ("#f3a06b", "#ea7431", "#c64c0c", "#8f2f00")
"""One hue from light to dark, for the bands above the first limit."""

_BODY = (196, 202, 208)
_INK = (38, 43, 48)

# The faces of a brick, thick shell or wedge by its local nodes.
_FACES = (
    (0, 1, 2, 3),
    (4, 5, 6, 7),
    (0, 1, 5, 4),
    (1, 2, 6, 5),
    (2, 3, 7, 6),
    (3, 0, 4, 7),
)
_TETRA = ((0, 1, 2, 2), (0, 1, 3, 3), (1, 2, 3, 3), (0, 2, 3, 3))
_CHUNK = 4_000_000
_FACES_AT_ONCE = 400_000
# Boxes of pixels to test for a triangle: the next larger size is taken.
_BOXES = np.array(
    [1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 20, 24, 32, 48, 64, 96, 128, 192, 256, 512,
     1024, 2048, 4096, 8192, 16384]
)  # fmt: skip


# --- The camera ----------------------------------------------------------------


@dataclass(frozen=True)
class Camera:
    """A parallel view: where a point of the model lies on the picture."""

    right: tuple[float, float, float]
    up: tuple[float, float, float]
    left_edge: float
    """Position of the left edge along ``right``."""
    top_edge: float
    """Position of the top edge along ``up``."""
    scale: float
    """Pixels per length unit."""
    width: int
    height: int

    @property
    def towards(self) -> FloatArray:
        """Unit vector from the model to the viewer."""
        return cast(FloatArray, np.cross(self.right, self.up))

    def place(self, points: FloatArray) -> FloatArray:
        """Pixel positions (from the left, from the top) and the depth towards
        the viewer in pixels, shape (n, 3)."""
        axes = np.stack([self.right, -np.asarray(self.up), self.towards], axis=1)
        out = np.asarray(points, dtype=float) @ axes * self.scale
        out[:, 0] -= self.left_edge * self.scale
        out[:, 1] += self.top_edge * self.scale
        return cast(FloatArray, out)


def _axes(view: str, travel: FloatArray) -> tuple[FloatArray, FloatArray]:
    """The right and up vectors of a view."""
    if view not in VIEWS:
        raise ValueError(f"Unknown view {view!r}; known: {', '.join(VIEWS)}.")
    z = np.array([0.0, 0.0, 1.0])
    across = np.cross(z, travel)
    if view == "side":
        return travel, z
    if view == "top":
        return travel, across
    if view == "front":
        towards = travel
    elif view == "iso":
        towards = 1.0 * travel - 1.25 * across + 0.75 * z
    else:
        towards = np.zeros(3)
        towards["xyz".index(view[-1])] = -1.0 if view.startswith("-") else 1.0
    towards = towards / np.linalg.norm(towards)
    if abs(towards[2]) > 0.999:
        right = np.array([1.0, 0.0, 0.0])
    else:
        right = np.cross(z, towards)
        right /= np.linalg.norm(right)
    return right, np.cross(towards, right)


# --- The model -----------------------------------------------------------------


class Scene:
    """The visible surface of a run, to draw in any state.

    Parameters
    ----------
    run:
        A `D3plot` or the path of one.
    parts, hide:
        Part IDs and title patterns to draw (default all) and to leave out
        (a barrier or ground in front of the vehicle).
    """

    def __init__(
        self, run: D3plot | str | Path, parts: Parts = None, hide: Parts = None
    ) -> None:
        self.d3 = as_d3plot(run)
        chosen = self.d3.select_parts(parts)
        if hide is not None:
            gone = set(self.d3.select_parts(hide))
            chosen = [p for p in chosen if p not in gone]
        self.parts = chosen
        self._shells = {
            k: self.d3.elements(k, chosen) if chosen else None
            for k in self.d3.kinds
            if k != "beam"
        }
        if not any(e is not None and len(e) for e in self._shells.values()):
            raise ValueError("The parts have no shells or solids to draw.")
        self._rows = {k: self.d3._rows(k, chosen) for k in self._shells}
        self._skin: dict[str, tuple[int, IntArray, IntArray]] = {}

    def travel(self) -> FloatArray:
        """Unit vector of the axis along which the model moves at the start (x
        if it does not say)."""
        out = np.array([1.0, 0.0, 0.0])
        try:
            v = self.d3.velocity(0).mean(axis=0)
        except (ValueError, IndexError):
            return out
        k = int(np.argmax(np.abs(v[:2])))
        if abs(v[k]) > 0:
            out = np.zeros(3)
            out[k] = math.copysign(1.0, v[k])
        return out

    def _faces(self, kind: str, state: int) -> tuple[IntArray, IntArray]:
        """Faces to draw as node rows, shape (n, 4), and their elements."""
        elements = self._shells[kind]
        if elements is None or not len(elements):
            return np.zeros((0, 4), dtype=np.int64), np.zeros(0, dtype=np.int64)
        rows = np.arange(len(elements), dtype=np.int64)
        if self.d3.has_failure:
            rows = rows[self.d3.alive(kind, state, self.parts)]
        if kind == "shell":
            return elements.nodes[rows], rows
        known = self._skin.get(kind)
        if known is None or known[0] != len(rows):
            known = (len(rows), *_skin(elements.nodes[rows], rows))
            self._skin[kind] = known
        return known[1], known[2]

    def camera(
        self,
        view: str = "iso",
        states: Sequence[int] = (-1,),
        width: int = 1200,
        tallest: float = 0.62,
        travel: FloatArray | None = None,
    ) -> Camera:
        """A camera that shows the model in all the states.

        ``tallest``: largest height of the picture as a share of its width.
        """
        right, up = _axes(view, self.travel() if travel is None else travel)
        low, high = np.full(2, np.inf), np.full(2, -np.inf)
        for state in states:
            x = self.d3.coordinates(state)
            for kind in self._shells:
                nodes = np.unique(self._faces(kind, state)[0])
                if len(nodes):
                    flat = x[nodes] @ np.stack([right, up], axis=1)
                    low = np.minimum(low, flat.min(axis=0))
                    high = np.maximum(high, flat.max(axis=0))
        size = np.maximum(high - low, 1e-9)
        margin = 0.03 * float(size.max())
        size = size + 2.0 * margin
        height = min(size[1] / size[0], tallest) * width
        scale = float(min(width / size[0], height / size[1]))
        middle = (low + high) / 2.0
        return Camera(
            (float(right[0]), float(right[1]), float(right[2])),
            (float(up[0]), float(up[1]), float(up[2])),
            float(middle[0]) - width / scale / 2.0,
            float(middle[1]) + height / scale / 2.0,
            scale,
            width,
            max(int(round(height)), 1),
        )

    def draw(
        self,
        camera: Camera,
        state: int = -1,
        *,
        quantity: str | None = "plastic_strain",
        bands: Sequence[float] = STRAIN_BANDS,
    ) -> ByteArray:
        """The picture of a state: red, green, blue and coverage, shape
        (height, width, 4). ``quantity`` None: no colours."""
        return _draw(camera, *self._drawable(state, quantity), bands)

    def pictures(
        self,
        camera: Camera,
        states: Sequence[int],
        *,
        quantity: str | None = "plastic_strain",
        bands: Sequence[float] = STRAIN_BANDS,
    ) -> list[bytes]:
        """PNG files of several states, drawn at the same time on the cores of
        the computer."""
        workers = min(os.cpu_count() or 1, 4, max(len(states), 1))

        def work(read: tuple[FloatArray, IntArray, FloatArray, IntArray]) -> bytes:
            return encode_png(_draw(camera, *read, bands))

        out: list[bytes] = []
        with ThreadPoolExecutor(workers) as pool:
            waiting: deque[Future[bytes]] = deque()
            for state in states:
                # The file is read here, state by state, and few states are
                # kept in memory.
                waiting.append(pool.submit(work, self._drawable(state, quantity)))
                if len(waiting) > workers:
                    out.append(waiting.popleft().result())
            out += [w.result() for w in waiting]
        return out

    def _drawable(
        self, state: int, quantity: str | None
    ) -> tuple[FloatArray, IntArray, FloatArray, IntArray]:
        """Nodes, faces, and the value and the part of each face."""
        x = self.d3.coordinates(state)
        faces, values, part = [], [], []
        for kind, elements in self._shells.items():
            face, owner = self._faces(kind, state)
            if elements is None or not len(face):
                continue
            faces.append(face)
            part.append(elements.part_ids[owner])
            value = np.full(len(elements), np.nan)
            if quantity is not None and quantity in self.d3.quantities(kind):
                value = self.d3.values(quantity, kind, state, self.parts)
                if quantity == "plastic_strain":
                    # Composite materials keep a flag in its place (1: intact).
                    part_row = self.d3._connectivity[kind][1]
                    flagged = self.d3._flagged[part_row[self._rows[kind]]]
                    value = np.where(flagged, np.nan, value)
            values.append(value[owner])
        if not faces:  # everything has failed
            nothing = np.zeros(0, dtype=np.int64)
            return x, np.zeros((0, 4), dtype=np.int64), np.zeros(0), nothing
        return x, np.concatenate(faces), np.concatenate(values), np.concatenate(part)


def _skin(nodes: IntArray, rows: IntArray) -> tuple[IntArray, IntArray]:
    """The faces of solids that no two of them share."""
    tetra = np.all(nodes[:, 3:4] == nodes[:, 4:], axis=1)
    faces = [nodes[~tetra][:, list(f)] for f in _FACES]
    owner = [rows[~tetra]] * len(_FACES)
    faces += [nodes[tetra][:, list(f)] for f in _TETRA]
    owner += [rows[tetra]] * len(_TETRA)
    face, own = np.concatenate(faces), np.concatenate(owner)
    # The same face has other first nodes in the neighbour, and a triangle may
    # repeat another corner: compare the sorted different nodes.
    key = np.sort(face, axis=1)
    key[:, 1:][key[:, 1:] == key[:, :-1]] = -1
    key.sort(axis=1)
    whole = (key >= 0).sum(axis=1) >= 3
    face, own, key = face[whole], own[whole], key[whole]
    if not len(key):
        return face, own
    order = np.lexsort(key.T)
    ordered = key[order]
    new = np.ones(len(key) + 1, dtype=bool)
    new[1:-1] = np.any(ordered[1:] != ordered[:-1], axis=1)
    single = order[new[1:] & new[:-1]]
    single.sort()
    return face[single], own[single]


# --- Drawing -------------------------------------------------------------------


def nearest_faces(
    points: FloatArray, faces: IntArray, width: int, height: int
) -> tuple[IntArray, FloatArray]:
    """Which face is in front at every pixel (-1: none), and its depth.

    ``points``: position from the left, from the top (pixels) and towards the
    viewer. Every pixel whose centre lies in one of the two triangles of a face
    takes part, so neighbouring faces leave no gap.
    """
    front = np.full(width * height, -1, dtype=np.int64)
    depth = np.full(width * height, -np.inf)
    # In pieces: the corners of a whole vehicle take a lot of memory.
    for first in range(0, len(faces), _FACES_AT_ONCE):
        corners = points[faces[first : first + _FACES_AT_ONCE]]
        for a, b, c in ((0, 1, 2), (0, 2, 3)):
            _triangles(corners[:, (a, b, c)], first, front, depth, width, height)
        _slivers(corners, first, front, depth, width, height)
    return front.reshape(height, width), depth.reshape(height, width)


def values_at_pixels(
    front: IntArray, points: FloatArray, faces: IntArray, values: FloatArray
) -> FloatArray:
    """Values of the nodes, interpolated within the face at every pixel of
    `nearest_faces` (NaN: no face, or a node without a value)."""
    out = np.full(front.shape, np.nan)
    row, col = np.nonzero(front >= 0)
    face = faces[front[row, col]]
    corners = points[face][:, :, :2]
    at = np.column_stack([col + 0.5, row + 0.5])
    best = np.full(len(row), -np.inf)
    found = np.full(len(row), np.nan)
    for a, b, c in ((0, 1, 2), (0, 2, 3)):
        p, e1, e2 = (
            corners[:, a],
            corners[:, b] - corners[:, a],
            corners[:, c] - corners[:, a],
        )
        det = e1[:, 0] * e2[:, 1] - e2[:, 0] * e1[:, 1]
        safe = np.where(np.abs(det) > 1e-12, det, 1.0)
        d = at - p
        u = (d[:, 0] * e2[:, 1] - d[:, 1] * e2[:, 0]) / safe
        v = (d[:, 1] * e1[:, 0] - d[:, 0] * e1[:, 1]) / safe
        inside = np.minimum(np.minimum(u, v), 1.0 - u - v)
        inside = np.where(np.abs(det) > 1e-12, inside, -np.inf)
        u, v = np.clip(u, 0.0, 1.0), np.clip(v, 0.0, 1.0)
        value = (
            (1.0 - u - v) * values[face[:, a]]
            + u * values[face[:, b]]
            + v * values[face[:, c]]
        )
        # The triangle that holds the point, or the one nearer to it.
        use = inside > best
        found[use], best[use] = value[use], inside[use]
    out[row, col] = found
    return out


def _triangles(
    p: FloatArray,
    number: int,
    front: IntArray,
    depth: FloatArray,
    width: int,
    height: int,
) -> None:
    """Draw triangles, shape (n, 3, 3), into the two buffers. ``number``: the
    face of the first one."""
    first = np.ceil(p[:, :, :2].min(axis=1) - 0.5)
    last = np.floor(p[:, :, :2].max(axis=1) - 0.5)
    limit = np.array([width - 1, height - 1], dtype=float)
    first, last = np.maximum(first, 0.0), np.minimum(last, limit)
    e1, e2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
    det = e1[:, 0] * e2[:, 1] - e2[:, 0] * e1[:, 1]
    use = np.flatnonzero(np.all(last >= first, axis=1) & (np.abs(det) > 1e-12))
    if not len(use):
        return
    lo = first[use].astype(np.int64)
    size = last[use].astype(np.int64) - lo + 1
    p, e1, e2, det = p[use], e1[use], e2[use], det[use]
    # Position in the triangle: u = ux x + uy y from the first corner, v alike.
    ux, uy = (e2[:, 1] / det).astype(np.float32), (-e2[:, 0] / det).astype(np.float32)
    vx, vy = (-e1[:, 1] / det).astype(np.float32), (e1[:, 0] / det).astype(np.float32)
    x0 = (lo[:, 0] + 0.5 - p[:, 0, 0]).astype(np.float32)
    y0 = (lo[:, 1] + 0.5 - p[:, 0, 1]).astype(np.float32)
    # Triangles with boxes of about the same size are drawn together.
    box = np.searchsorted(_BOXES, size)
    group = box[:, 0] * 64 + box[:, 1]
    order = np.argsort(group, kind="stable")
    ends = np.append(np.flatnonzero(np.diff(group[order])) + 1, len(order))
    begin = 0
    for end in ends.tolist():
        members = order[begin:end]
        begin = end
        nx, ny = _BOXES[box[members[0]]].tolist()
        ox = np.tile(np.arange(nx), ny)
        oy = np.repeat(np.arange(ny), nx)
        fx, fy = ox.astype(np.float32), oy.astype(np.float32)
        step = max(1, _CHUNK // (nx * ny))
        for at in range(0, len(members), step):
            m = members[at : at + step]
            dx, dy = x0[m, None] + fx, y0[m, None] + fy
            u = dx * ux[m, None] + dy * uy[m, None]
            v = dx * vx[m, None] + dy * vy[m, None]
            tiny = np.float32(-2e-5)
            inside = (u >= tiny) & (v >= tiny) & (u + v <= 1 - tiny)
            row, spot = np.divmod(np.flatnonzero(inside), nx * ny)
            if not len(row):
                continue
            k = m[row]
            column, line = lo[k, 0] + ox[spot], lo[k, 1] + oy[spot]
            on = (column < width) & (line < height)
            if not on.all():
                row, spot, k = row[on], spot[on], k[on]
                column, line = column[on], line[on]
            z = p[k, 0, 2] + u[row, spot] * e1[k, 2] + v[row, spot] * e2[k, 2]
            _keep_nearest(line * width + column, number + use[k], z, front, depth)


def _slivers(
    corners: FloatArray,
    number: int,
    front: IntArray,
    depth: FloatArray,
    width: int,
    height: int,
) -> None:
    """Draw faces seen from their edge, which hold no centre of a pixel, as
    lines: a floor in the side view, for example."""
    flat = corners[:, :, :2]
    a, b = flat[:, 2] - flat[:, 0], flat[:, 3] - flat[:, 1]
    area = 0.5 * np.abs(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0])
    long = np.maximum(np.linalg.norm(a, axis=1), np.linalg.norm(b, axis=1))
    thin = np.flatnonzero((long > 1.0) & (area < 0.7 * long))
    if not len(thin):
        return
    ends = corners[thin]
    starts, stops = ends[:, [0, 1, 2, 3]], ends[:, [1, 2, 3, 0]]
    p, q = starts.reshape(-1, 3), stops.reshape(-1, 3)
    owner = np.repeat(number + thin, 4)
    count = np.ceil(2.0 * np.linalg.norm((q - p)[:, :2], axis=1)).astype(np.int64) + 1
    count = np.minimum(count, 2 * (width + height))
    line = np.repeat(np.arange(len(p)), count)
    step = np.arange(len(line)) - np.repeat(np.cumsum(count) - count, count)
    share = (step / np.maximum(count[line] - 1, 1))[:, None]
    at = p[line] + share * (q - p)[line]
    column, row = np.floor(at[:, 0]), np.floor(at[:, 1])
    inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
    pixel = (row[inside] * width + column[inside]).astype(np.int64)
    _keep_nearest(pixel, owner[line][inside], at[inside, 2], front, depth)


def _keep_nearest(
    pixel: IntArray, face: IntArray, z: FloatArray, front: IntArray, depth: FloatArray
) -> None:
    nearer = z > depth[pixel]
    pixel, face, z = pixel[nearer], face[nearer], z[nearer]
    # The last one written stays: the nearest.
    order = np.argsort(z, kind="stable")
    pixel, face, z = pixel[order], face[order], z[order]
    depth[pixel] = z
    front[pixel] = face


def _draw(
    camera: Camera,
    x: FloatArray,
    faces: IntArray,
    values: FloatArray,
    part: IntArray,
    bands: Sequence[float],
) -> ByteArray:
    """Shade, colour, draw lines, and average 2 x 2 pixels into one."""
    fine = 2 if len(faces) < 1_500_000 else 1
    w, h = camera.width * fine, camera.height * fine
    points = camera.place(x) * fine
    front, depth = nearest_faces(points, faces, w, h)
    seen = front >= 0
    # Only the faces that show: most of a vehicle is hidden.
    shows = np.zeros(len(faces), dtype=bool)
    shows[front[seen]] = True
    front[seen] = (np.cumsum(shows) - 1)[front[seen]]
    faces, values, part = faces[shows], values[shows], part[shows]

    corners = points[faces]
    normal = np.cross(corners[:, 2] - corners[:, 0], corners[:, 3] - corners[:, 1])
    length = np.linalg.norm(normal, axis=1)
    normal /= np.maximum(length, 1e-12)[:, None]
    # Both sides of a shell are lit; turn the normals to the viewer.
    normal *= np.where(normal[:, 2] < 0, -1.0, 1.0)[:, None]
    light = np.array([-0.35, -0.55, 0.76])
    lit = np.clip(normal @ (light / np.linalg.norm(light)), 0.0, 1.0)

    colour = np.tile(np.asarray(_BODY, dtype=float), (len(faces), 1))
    shade = 0.58 + 0.46 * lit
    with np.errstate(invalid="ignore"):
        band = np.searchsorted(np.asarray(bands), values, side="right")
    band[~np.isfinite(values)] = 0
    for i, text in enumerate(_ramp(len(bands)), start=1):
        colour[band == i] = [int(text[k : k + 2], 16) for k in (1, 3, 5)]
    # Less shading on the colours, so that a band keeps its look.
    shade = np.where(band > 0, 0.86 + 0.16 * lit, shade)
    # Few steps of shade: hardly visible, and the file is much smaller.
    shade = np.round(shade * 40.0) / 40.0
    colour = np.clip(np.round(colour * shade[:, None]), 0.0, 255.0)

    picture = np.zeros((h, w, 4), dtype=np.float32)
    picture[seen, :3] = colour[front[seen]]
    picture[seen, 3] = 1.0
    strength = _lines(front, depth, normal, part, length, fine)
    row, col = np.nonzero(strength)
    share = strength[row, col, None]
    picture[row, col, :3] += (np.asarray(_INK) - picture[row, col, :3]) * share
    picture[row, col, 3] = 1.0
    return _shrink(picture, fine)


def _lines(
    front: IntArray,
    depth: FloatArray,
    normal: FloatArray,
    part: IntArray,
    area: FloatArray,
    fine: int,
) -> FloatArray:
    """How much ink each pixel gets: outlines of the parts, edges and folds,
    and the mesh if its elements are large on the picture."""
    strength = np.zeros(front.shape)
    typical = math.sqrt(0.5 * float(np.median(area))) if len(area) else 0.0
    mesh = 0.16 if typical > 9.0 * fine else 0.0
    for axis in (0, 1):
        here = [slice(None), slice(None)]
        there = [slice(None), slice(None)]
        here[axis], there[axis] = slice(None, -1), slice(1, None)
        a, b = tuple(here), tuple(there)
        fa, fb = front[a], front[b]
        differ = fa != fb
        i, j = np.nonzero(differ)
        p, q = fa[i, j], fb[i, j]
        both = (p >= 0) & (q >= 0)
        ink = np.where(both, mesh, 0.85)
        pb, qb = p[both], q[both]
        za, zb = depth[a][i, j], depth[b][i, j]
        gap = np.abs(za[both] - zb[both])
        fold = np.einsum("ij,ij->i", normal[pb], normal[qb])
        value = np.full(len(pb), mesh)
        value = np.where(fold < 0.82, 0.38, value)
        value = np.where(gap > 12.0 * fine, 0.6, value)
        value = np.where(part[pb] != part[qb], 0.7, value)
        ink[both] = value
        # The line belongs to the nearer of the two surfaces.
        near = za >= zb
        first = (i, j)
        second = (i + (axis == 0), j + (axis == 1))
        for where, mine in ((first, near), (second, ~near)):
            use = mine | (ink > 0.5) & (fine > 1)
            np.maximum.at(strength, (where[0][use], where[1][use]), ink[use])
    return strength


def ghost(pixels: ByteArray, over: ByteArray, share: float = 0.28) -> ByteArray:
    """A picture made pale, with another one on top."""
    a = over[..., 3:].astype(float) / 255.0
    b = pixels[..., 3:].astype(float) / 255.0 * share
    alpha = a + b * (1.0 - a)
    mixed = over[..., :3] * a + pixels[..., :3] * b * (1.0 - a)
    out = np.empty_like(pixels)
    out[..., :3] = np.round(mixed / np.maximum(alpha, 1e-9))
    # Few steps of coverage: the palette of the file is small.
    out[..., 3:] = np.round(np.round(alpha * 20.0) / 20.0 * 255.0)
    return out


def _shrink(picture: NDArray[np.float32], fine: int) -> ByteArray:
    h, w = picture.shape[0] // fine, picture.shape[1] // fine
    if fine > 1:
        # Empty pixels are black and have no weight.
        four = picture[::2, ::2] + picture[1::2, ::2]
        four += picture[::2, 1::2]
        four += picture[1::2, 1::2]
        four[..., :3] /= np.maximum(four[..., 3:], 1.0)
        four[..., 3] *= 0.25
        picture = four
    out = np.empty((h, w, 4), dtype=np.uint8)
    out[..., :3] = np.clip(np.round(picture[..., :3]), 0, 255)
    out[..., 3] = np.round(picture[..., 3] * 4.0) * 255 / 4
    out[out[..., 3] == 0] = 0
    return out


def _ramp(count: int) -> list[str]:
    if count > len(STRAIN_COLOURS):
        raise ValueError(f"At most {len(STRAIN_COLOURS)} bands.")
    return list(STRAIN_COLOURS[len(STRAIN_COLOURS) - count :])


# --- The file ------------------------------------------------------------------


def encode_png(pixels: ByteArray) -> bytes:
    """A PNG file with up to 256 colours from red, green, blue and coverage,
    shape (h, w, 4)."""
    h, w = pixels.shape[:2]
    index, palette = _few_colours(pixels.reshape(-1, 4))
    lines = np.zeros((h, w + 1), dtype=np.uint8)
    lines[:, 1:] = index.reshape(h, w)

    def chunk(name: bytes, data: bytes) -> bytes:
        check = zlib.crc32(name + data)
        return struct.pack(">I", len(data)) + name + data + struct.pack(">I", check)

    return b"".join(
        [
            b"\x89PNG\r\n\x1a\n",
            chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 3, 0, 0, 0)),
            chunk(b"PLTE", palette[:, :3].tobytes()),
            chunk(b"tRNS", palette[:, 3].tobytes()),
            chunk(b"IDAT", zlib.compress(lines.tobytes(), 9)),
            chunk(b"IEND", b""),
        ]
    )


def _few_colours(pixels: ByteArray) -> tuple[ByteArray, ByteArray]:
    """The 256 most frequent colours, and which of them each pixel gets: its
    own, or the nearest."""
    packed = np.ascontiguousarray(pixels).view("<u4").ravel()
    colours, inverse, count = np.unique(packed, return_inverse=True, return_counts=True)
    order = np.argsort(-count, kind="stable")
    kept = order[:256]
    place = np.empty(len(colours), dtype=np.int64)
    place[kept] = np.arange(len(kept))
    palette = colours[kept].view(np.uint8).reshape(-1, 4)
    rest = order[256:]
    if len(rest):
        mine = colours[rest].view(np.uint8).reshape(-1, 4).astype(float)
        far = ((mine[:, None, :] - palette[None].astype(float)) ** 2).sum(axis=2)
        place[rest] = np.argmin(far, axis=1)
    return place[inverse.reshape(-1)].astype(np.uint8), palette


def write_picture(
    run: D3plot | str | Path,
    path: str | Path,
    *,
    state: int = -1,
    view: str = "iso",
    parts: Parts = None,
    hide: Parts = None,
    quantity: str | None = "plastic_strain",
    bands: Sequence[float] = STRAIN_BANDS,
    width: int = 1600,
) -> Path:
    """Write a picture of the deformed model as a PNG file.

    Parameters
    ----------
    run:
        A `D3plot` or the path of one.
    path:
        The file to write.
    state:
        Output state, -1 for the last.
    view:
        One of `VIEWS`: ``"iso"``, ``"side"``, ``"top"``, ``"front"``, or the
        side to look from (``"y"``, ``"-y"`` ...).
    parts, hide:
        Part IDs and title patterns to draw and to leave out.
    quantity, bands:
        Element value to colour and the limits between its colours; below the
        first limit the model is grey. None: no colours.
    width:
        Pixels. The background is transparent.
    """
    scene = Scene(run, parts, hide)
    camera = scene.camera(view, (state,), width)
    pixels = scene.draw(camera, state, quantity=quantity, bands=bands)
    out = Path(path)
    out.write_bytes(encode_png(pixels))
    return out
