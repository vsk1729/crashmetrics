"""Geometry and tensor helpers for element results."""

from __future__ import annotations

import math
from typing import cast

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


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


def shell_area(corners: FloatArray) -> FloatArray:
    """Areas of shells from their corners, shape (n, 4, 3): half the cross
    product of the diagonals (exact for triangles, whose last corner is
    repeated, and for flat quadrilaterals)."""
    a = corners[:, 2] - corners[:, 0]
    b = corners[:, 3] - corners[:, 1]
    return cast(FloatArray, 0.5 * np.linalg.norm(np.cross(a, b), axis=1))


def shell_gradients(x: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray]:
    """Area times the gradient of each node's shape function in the plane of
    the shell, (n, 4, 3); unit normal; area."""
    d1, d2 = x[:, 2] - x[:, 0], x[:, 3] - x[:, 1]
    c = np.cross(d1, d2)
    size = np.linalg.norm(c, axis=1)
    e3 = c / np.where(size > 0, size, 1.0)[:, None]
    g1 = 0.5 * np.cross(e3, d2)
    g2 = -0.5 * np.cross(e3, d1)
    return np.stack([g1, g2, -g1, -g2], axis=1), e3, 0.5 * size


def direction(v: FloatArray) -> FloatArray:
    """Unit vectors; nothing stays nothing."""
    size = np.linalg.norm(v, axis=1)
    return cast(FloatArray, v / np.where(size > 0, size, 1.0)[:, None])


def shell_axes(x: FloatArray, e3: FloatArray, invariant: bool) -> FloatArray:
    """Axes of the force resultants, (n, 3, 3), a row per axis. The first axis
    follows side 1-2; with invariant node numbering both axes have the same
    angle to the lines through the middles of opposite sides."""
    if invariant:
        g1 = direction(x[:, 1] + x[:, 2] - x[:, 0] - x[:, 3])
        g2 = direction(x[:, 2] + x[:, 3] - x[:, 0] - x[:, 1])
        between = g1 + g2
        between = direction(between - (between * e3).sum(axis=1)[:, None] * e3)
        e1 = (between - np.cross(e3, between)) / math.sqrt(2)
    else:
        a = x[:, 1] - x[:, 0]
        e1 = direction(a - (a * e3).sum(axis=1)[:, None] * e3)
    return np.stack([e1, np.cross(e3, e1), e3], axis=1)


def element_centres(points: FloatArray, nodes: IntArray) -> FloatArray:
    """Mean of each element's different nodes, shape (n, 3)."""
    n, k = nodes.shape
    total = np.zeros((n, 3))
    count = np.zeros(n)
    for j in range(k):
        new = np.all(nodes[:, :j] != nodes[:, j : j + 1], axis=1)
        total[new] += points[nodes[new, j]]
        count += new
    return cast(FloatArray, total / np.maximum(count, 1.0)[:, None])


def connected(nodes: IntArray) -> IntArray:
    """Group elements that share nodes: a group number per element, 0, 1 ...
    in the order of each group's first element. ``nodes`` has one row per
    element."""
    n, k = nodes.shape
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    used, inverse = np.unique(nodes, return_inverse=True)
    at = inverse.reshape(n, k)
    label = np.arange(n, dtype=np.int64)
    while True:
        # Every node takes the lowest label around it, every element the
        # lowest of its nodes; then each label is replaced by its own label.
        low = np.full(len(used), n, dtype=np.int64)
        np.minimum.at(low, at.ravel(), np.repeat(label, k))
        new = low[at].min(axis=1)
        new = new[new]
        if np.array_equal(new, label):
            break
        label = new
    return cast(IntArray, np.unique(label, return_inverse=True)[1].reshape(-1))


def corners_only(x: FloatArray, nodes: IntArray) -> IntArray:
    """Ten-node tetrahedra stand in the file with their first mid-side nodes in
    place of the last corners of a hexahedron: only the corners are kept."""
    nodes = nodes.copy()
    p = x[nodes]
    middle = 0.5 * (p[:, 0] + p[:, 1])
    size = np.linalg.norm(p[:, 1] - p[:, 0], axis=1)
    tet = np.linalg.norm(p[:, 4] - middle, axis=1) < 0.25 * size
    nodes[tet, 4:] = nodes[tet, 3:4]
    return nodes


def skin(nodes: IntArray, rows: IntArray) -> tuple[IntArray, IntArray]:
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


def _full(tensor: FloatArray) -> FloatArray:
    """(..., 6) in the order x, y, z, xy, yz, zx -> (..., 3, 3)."""
    x, y, z, xy, yz, zx = np.moveaxis(tensor, -1, 0)
    rows = [np.stack(r, axis=-1) for r in ((x, xy, zx), (xy, y, yz), (zx, yz, z))]
    return cast(FloatArray, np.stack(rows, axis=-2))


def principal(tensor: FloatArray) -> FloatArray:
    """Principal values, ascending, of (..., 6); NaN stays NaN."""
    ok = np.isfinite(tensor).all(axis=-1)
    out = np.full((*tensor.shape[:-1], 3), np.nan)
    if ok.any():
        out[ok] = np.linalg.eigvalsh(_full(tensor[ok]))
    return out


def von_mises(s: FloatArray) -> FloatArray:
    x, y, z, xy, yz, zx = np.moveaxis(s, -1, 0)
    return cast(
        FloatArray,
        np.sqrt(
            0.5 * ((x - y) ** 2 + (y - z) ** 2 + (z - x) ** 2)
            + 3.0 * (xy**2 + yz**2 + zx**2)
        ),
    )


def from_stress(quantity: str, s: FloatArray) -> FloatArray:
    if quantity == "von_mises":
        return von_mises(s)
    if quantity == "pressure":
        return cast(FloatArray, -s[..., :3].mean(axis=-1))
    if quantity == "triaxiality":
        mises = von_mises(s)
        safe = np.where(mises > 0, mises, 1.0)
        return np.where(mises > 0, s[..., :3].mean(axis=-1) / safe, np.nan)
    p = principal(s)
    if quantity == "max_principal_stress":
        return cast(FloatArray, p[..., 2])
    if quantity == "min_principal_stress":
        return cast(FloatArray, p[..., 0])
    return cast(FloatArray, 0.5 * (p[..., 2] - p[..., 0]))
