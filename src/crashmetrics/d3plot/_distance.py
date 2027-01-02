"""Exact distance between two sets of triangles, and where it is.

The smallest distance between two triangles is from a corner of one to the
other, or between two edges; it is 0 if an edge of one goes through the
other. `closest_pair` finds the smallest of all pairs without trying them
all: triangles that lie together are put into boxes, and only boxes that can
hold something closer than the best pair so far are opened.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import cast

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_BOX = 32
"""Triangles per box."""
_CHUNK = 60_000
"""Pairs of triangles measured at once."""
_GROUP, _TOP = 4, 64
"""Boxes in a larger box; no more levels than until there are so few."""
_ROWS = 1_000_000
"""Pairs of boxes compared at once."""
_PATCHES = 4_000
"""Pairs of boxes compared along their normals at once."""
_EDGES = ((0, 1), (1, 2), (2, 0))


def _dot(a: FloatArray, b: FloatArray) -> FloatArray:
    return cast(FloatArray, np.einsum("ij,ij->i", a, b))


def _on_segment(p: FloatArray, a: FloatArray, b: FloatArray) -> FloatArray:
    """Closest points of the segments a-b to the points p."""
    d = b - a
    dd = _dot(d, d)
    u = np.clip(_dot(p - a, d) / np.where(dd > 0, dd, 1.0), 0.0, 1.0)
    return cast(FloatArray, a + u[:, None] * d)


def point_triangle(p: FloatArray, t: FloatArray) -> FloatArray:
    """Closest points of triangles (n, 3, 3) to points (n, 3). A triangle
    with two corners in the same place is a segment."""
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    normal = np.cross(b - a, c - a)
    nn = _dot(normal, normal)
    flat = nn > 0
    safe = np.where(flat, nn, 1.0)
    w = p - a
    v2 = _dot(np.cross(b - a, w), normal) / safe
    v1 = _dot(np.cross(w, c - a), normal) / safe
    inside = flat & (v1 >= 0) & (v2 >= 0) & (v1 + v2 <= 1)
    best = p - (_dot(w, normal) / safe)[:, None] * normal
    far = np.where(inside, 0.0, np.inf)
    for s, e in ((a, b), (b, c), (c, a)):
        q = _on_segment(p, s, e)
        d = _dot(p - q, p - q)
        nearer = ~inside & (d < far)
        best[nearer], far[nearer] = q[nearer], d[nearer]
    return cast(FloatArray, best)


def segment_segment(
    a0: FloatArray, a1: FloatArray, b0: FloatArray, b1: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Closest points of two sets of segments."""
    u, v, w = a1 - a0, b1 - b0, a0 - b0
    a, b, c = _dot(u, u), _dot(u, v), _dot(v, v)
    d, e = _dot(u, w), _dot(v, w)
    den = a * c - b * b
    crossing = den > 1e-12 * a * c
    s = np.where(crossing, (b * e - c * d) / np.where(crossing, den, 1.0), 0.0)
    s = np.clip(s, 0.0, 1.0)
    t = np.clip((b * s + e) / np.where(c > 0, c, 1.0), 0.0, 1.0)
    # With t fixed, the best s again.
    s = np.clip((b * t - d) / np.where(a > 0, a, 1.0), 0.0, 1.0)
    return a0 + s[:, None] * u, b0 + t[:, None] * v


def _pierced(
    s0: FloatArray, s1: FloatArray, t: FloatArray
) -> tuple[NDArray[np.bool_], FloatArray]:
    """Does the segment go through the triangle, and where?"""
    a, e1, e2 = t[:, 0], t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
    d = s1 - s0
    h = np.cross(d, e2)
    det = _dot(e1, h)
    size = np.sqrt(_dot(e1, e1) * _dot(h, h))
    ok = np.abs(det) > 1e-12 * size
    inv = 1.0 / np.where(ok, det, 1.0)
    w = s0 - a
    u = inv * _dot(w, h)
    q = np.cross(w, e1)
    v = inv * _dot(d, q)
    at = inv * _dot(e2, q)
    hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (at >= 0) & (at <= 1)
    return hit, s0 + at[:, None] * d


def triangle_triangle(
    a: FloatArray, b: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Distance of triangle pairs (n, 3, 3), and the closest point on each."""
    n = len(a)
    best = np.full(n, np.inf)
    pa, pb = np.zeros((n, 3)), np.zeros((n, 3))

    def keep(x: FloatArray, y: FloatArray) -> None:
        d = _dot(x - y, x - y)
        m = d < best
        best[m], pa[m], pb[m] = d[m], x[m], y[m]

    for i in range(3):
        keep(a[:, i], point_triangle(a[:, i], b))
        keep(point_triangle(b[:, i], a), b[:, i])
    for i, j in _EDGES:
        for k, m in _EDGES:
            keep(*segment_segment(a[:, i], a[:, j], b[:, k], b[:, m]))
    # Only triangles whose boxes overlap can go through each other.
    over = np.all(
        (a.min(axis=1) <= b.max(axis=1)) & (b.min(axis=1) <= a.max(axis=1)), axis=1
    ) & (best > 0)
    rows = np.flatnonzero(over)
    if len(rows):
        x, y = a[rows], b[rows]
        for i, j in _EDGES:
            for first, second in ((x, y), (y, x)):
                hit, at = _pierced(first[:, i], first[:, j], second)
                best[rows[hit]] = 0.0
                pa[rows[hit]] = pb[rows[hit]] = at[hit]
    return np.sqrt(best), pa, pb


# --- The closest of many -------------------------------------------------------


def boxes(centres: FloatArray) -> IntArray:
    """An order of triangles in which neighbours in the list are neighbours
    in space: the list is halved along its longest side again and again."""
    order = np.arange(len(centres), dtype=np.int64)
    todo = [(0, len(order))]
    while todo:
        lo, hi = todo.pop()
        if hi - lo <= _BOX:
            continue
        x = centres[order[lo:hi]]
        axis = int(np.argmax(np.ptp(x, axis=0)))
        half = ((hi - lo) // _BOX + 1) // 2 * _BOX
        order[lo:hi] = order[lo:hi][np.argpartition(x[:, axis], half - 1)]
        todo += [(lo, lo + half), (lo + half, hi)]
    return order


@dataclass(frozen=True)
class Pair:
    """The closest pair: gap between the surfaces, rows of the triangles,
    points on the triangles."""

    gap: float
    distance: float
    """Between the triangles, without thickness."""
    a: int
    b: int
    point_a: FloatArray
    point_b: FloatArray


def _extent(
    t: FloatArray, half: FloatArray
) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Lower and upper corner and largest half thickness per box."""
    at = np.arange(0, len(t), _BOX)
    lo = np.minimum.reduceat(t.min(axis=1), at, axis=0)
    hi = np.maximum.reduceat(t.max(axis=1), at, axis=0)
    return lo, hi, np.maximum.reduceat(half, at)


def closest_pair(
    a: FloatArray,
    b: FloatArray,
    half_a: FloatArray,
    half_b: FloatArray,
    first: tuple[int, int] | None = None,
) -> Pair:
    """The pair of triangles with the smallest gap: their distance less both
    half thicknesses. The triangles must be in the order of `boxes`; ``first``
    is a pair to start with, such as the closest one a moment ago. Stops at
    the first pair found to touch (gap 0 or less)."""
    box_a, box_b = _extent(a, half_a), _extent(b, half_b)
    best: Pair | None = None

    def measure(i: IntArray, j: IntArray) -> None:
        nonlocal best
        for k in range(0, len(i), _CHUNK):
            ii, jj = i[k : k + _CHUNK], j[k : k + _CHUNK]
            if best is not None:
                # Cheap lower bounds first.
                for bound in (_apart_triangles, _apart_normals):
                    near = bound(a[ii], b[jj]) - half_a[ii] - half_b[jj] < best.gap
                    ii, jj = ii[near], jj[near]
                if not len(ii):
                    continue
            thick = half_a[ii] + half_b[jj]
            d, pa, pb = triangle_triangle(a[ii], b[jj])
            m = int(np.argmin(d - thick))
            gap = float(d[m] - thick[m])
            if best is None or gap < best.gap:
                best = Pair(gap, float(d[m]), int(ii[m]), int(jj[m]), pa[m], pb[m])
            if best.gap <= 0:
                return

    if first is not None and first[0] < len(a) and first[1] < len(b):
        measure(np.array([first[0]]), np.array([first[1]]))
    rows, cols, low = _candidates(box_a, box_b, np.inf if best is None else best.gap)
    measure(*_open(rows[:1], cols[:1], len(a), len(b)))
    assert best is not None
    if best.gap > 0:
        near = low < best.gap
        rows, cols, low = rows[near], cols[near], low[near]
        if len(rows) > 16:
            # Large surfaces side by side: along their normals the boxes show
            # much better how far they are apart.
            low = np.maximum(low, _apart_patches(a, b, rows, cols, box_a[2], box_b[2]))
            order = np.argsort(low, kind="stable")
            rows, cols, low = rows[order], cols[order], low[order]
    step, k = 4, 0
    while k < len(rows) and best.gap > 0 and low[k] < best.gap:
        take = slice(k, k + step)
        measure(*_open(rows[take], cols[take], len(a), len(b)))
        k += step
        step = min(2 * step, 256)
    return best


def _apart_triangles(x: FloatArray, y: FloatArray) -> FloatArray:
    return _apart(x.min(axis=1), x.max(axis=1), y.min(axis=1), y.max(axis=1))


def _apart_normals(x: FloatArray, y: FloatArray) -> FloatArray:
    """Lower bound of the distance of triangles: how far they are apart along
    the normal of one of them."""
    out = np.zeros(len(x))
    for t in (x, y):
        out = np.maximum(
            out, _apart_along(x, y, np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]))
        )
    return out


def _apart_along(x: FloatArray, y: FloatArray, n: FloatArray) -> FloatArray:
    """How far two sets of points, (n, k, 3), are apart along directions."""
    size = np.sqrt(_dot(n, n))
    n = n / np.where(size > 0, size, 1.0)[:, None]
    p, q = np.einsum("nkj,nj->nk", x, n), np.einsum("nkj,nj->nk", y, n)
    # Rounding must not hide a pair.
    slack = 1e-12 * (np.abs(p).max(axis=1) + np.abs(q).max(axis=1))
    return cast(
        FloatArray,
        np.maximum(q.min(axis=1) - p.max(axis=1), p.min(axis=1) - q.max(axis=1))
        - slack,
    )


def _apart_patches(
    a: FloatArray,
    b: FloatArray,
    rows: IntArray,
    cols: IntArray,
    most_a: FloatArray,
    most_b: FloatArray,
) -> FloatArray:
    """Lower bound of the gap of pairs of boxes, along the mean normal of the
    triangles in one of them."""
    normals = []
    for t in (a, b):
        n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
        normals.append(np.add.reduceat(n, np.arange(0, len(t), _BOX), axis=0))
    out = np.empty(len(rows))
    each = np.arange(_BOX)
    for k in range(0, len(rows), _PATCHES):
        part = slice(k, k + _PATCHES)
        i, j = rows[part], cols[part]
        # The last box may be shorter: its last triangle is taken again.
        x = a[np.minimum(i[:, None] * _BOX + each, len(a) - 1)]
        y = b[np.minimum(j[:, None] * _BOX + each, len(b) - 1)]
        x, y = x.reshape(len(i), -1, 3), y.reshape(len(j), -1, 3)
        low = np.maximum(
            _apart_along(x, y, normals[0][i]), _apart_along(x, y, normals[1][j])
        )
        out[part] = low - most_a[i] - most_b[j]
    return out


def _apart(
    lo_a: FloatArray, hi_a: FloatArray, lo_b: FloatArray, hi_b: FloatArray
) -> FloatArray:
    """Distance of boxes that are parallel to the axes."""
    d = np.maximum(np.maximum(lo_a - hi_b, lo_b - hi_a), 0.0)
    return cast(FloatArray, np.sqrt(np.einsum("...i,...i->...", d, d)))


_Extent = tuple[FloatArray, FloatArray, FloatArray]


def _levels(finest: _Extent) -> list[_Extent]:
    """The boxes, then boxes of four of them, of four of those ... Neighbours
    in the list are neighbours in space, so these are compact too."""
    out = [finest]
    while len(out[-1][0]) > _TOP:
        lo, hi, most = out[-1]
        at = np.arange(0, len(lo), _GROUP)
        out.append(
            (
                np.minimum.reduceat(lo, at, axis=0),
                np.maximum.reduceat(hi, at, axis=0),
                np.maximum.reduceat(most, at),
            )
        )
    return out


def _candidates(
    a: _Extent, b: _Extent, limit: float
) -> tuple[IntArray, IntArray, FloatArray]:
    """Pairs of boxes that can hold a smaller gap than ``limit``, the most
    promising first: large boxes are compared, and only pairs that are near
    enough are divided."""
    of_a, of_b = _levels(a), _levels(b)
    i = np.repeat(np.arange(len(of_a[-1][0])), len(of_b[-1][0]))
    j = np.tile(np.arange(len(of_b[-1][0])), len(of_a[-1][0]))
    while True:
        (lo_a, hi_a, most_a), (lo_b, hi_b, most_b) = of_a[-1], of_b[-1]
        low = np.empty(len(i))
        for k in range(0, len(i), _ROWS):
            part = slice(k, k + _ROWS)
            ii, jj = i[part], j[part]
            low[part] = _apart(lo_a[ii], hi_a[ii], lo_b[jj], hi_b[jj])
            low[part] -= most_a[ii] + most_b[jj]
            # Nothing is farther apart than the far corners of its boxes.
            span = np.maximum(hi_a[ii], hi_b[jj]) - np.minimum(lo_a[ii], lo_b[jj])
            limit = min(limit, float(np.sqrt((span**2).sum(axis=1).min())))
        keep = low <= limit
        i, j, low = i[keep], j[keep], low[keep]
        if len(of_a) == len(of_b) == 1:
            order = np.argsort(low, kind="stable")
            return i[order], j[order], low[order]
        if len(of_a) > 1:
            of_a.pop()
            i, j = _divided(i, j, len(of_a[-1][0]))
        if len(of_b) > 1:
            of_b.pop()
            j, i = _divided(j, i, len(of_b[-1][0]))


def _divided(i: IntArray, other: IntArray, count: int) -> tuple[IntArray, IntArray]:
    """Each box ``i`` as the boxes in it, ``count`` in all."""
    inside = (i[:, None] * _GROUP + np.arange(_GROUP)).ravel()
    ok = inside < count
    return inside[ok], np.repeat(other, _GROUP)[ok]


def _open(
    rows: IntArray, cols: IntArray, n_a: int, n_b: int
) -> tuple[IntArray, IntArray]:
    """All pairs of triangles of pairs of boxes."""
    each = np.arange(_BOX)
    i = np.repeat(rows[:, None] * _BOX + each, _BOX, axis=1).ravel()
    j = np.tile(cols[:, None] * _BOX + each, (1, _BOX)).ravel()
    ok = (i < n_a) & (j < n_b)
    return i[ok], j[ok]
