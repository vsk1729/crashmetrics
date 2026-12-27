"""Geometry and tensor helpers for element results."""

from __future__ import annotations

from typing import cast

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]


def shell_area(corners: FloatArray) -> FloatArray:
    """Areas of shells from their corners, shape (n, 4, 3): half the cross
    product of the diagonals (exact for triangles, whose last corner is
    repeated, and for flat quadrilaterals)."""
    a = corners[:, 2] - corners[:, 0]
    b = corners[:, 3] - corners[:, 1]
    return cast(FloatArray, 0.5 * np.linalg.norm(np.cross(a, b), axis=1))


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
