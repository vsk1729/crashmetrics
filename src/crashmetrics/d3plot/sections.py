"""Section forces from a d3plot: cut any part after the run.

``*DATABASE_CROSS_SECTION`` must be in the deck before the run. This module
gives the force through a plane that nobody thought of before: it adds up the
nodal forces of the elements that the plane cuts, on one side of it, as the
solver does for ``secforc``.

- **Solids and thick shells**: stress times the gradient of the shape
  functions times the volume.
- **Shells**: the force and moment resultants that the file holds per element.
  They are in each element's own axes, of which the solver has two kinds
  (``INN`` of ``*CONTROL_ACCURACY``); the one is taken that fits the stresses in
  the same file. Without resultants, the stresses are added up through the
  thickness.
- **Beams**: axial and shear forces.

The cut is made in the undeformed model and then moves with the material: the
same elements are followed through the whole run, also when they fold.
"""

from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from crashmetrics.d3plot._geometry import (
    _full,
    corners_only,
    direction,
    shell_axes,
    shell_gradients,
)
from crashmetrics.d3plot.reader import D3plot, Parts, States, as_d3plot
from crashmetrics.intrusion import Direction, _unit
from crashmetrics.lsdyna_ascii import AsciiOutput

__all__ = ["SectionCut", "section_force", "section_output"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]

_XI = np.array(
    [
        [-1, -1, -1],
        [1, -1, -1],
        [1, 1, -1],
        [-1, 1, -1],
        [-1, -1, 1],
        [1, -1, 1],
        [1, 1, 1],
        [-1, 1, 1],
    ],
    dtype=float,
)
_HEX_EDGES = (
    *((0, 1), (1, 2), (2, 3), (3, 0)),
    *((4, 5), (5, 6), (6, 7), (7, 4)),
    *((0, 4), (1, 5), (2, 6), (3, 7)),
)
_TETRA_EDGES = ((0, 1), (1, 2), (2, 0), (0, 3), (1, 3), (2, 3))
_QUAD_EDGES = ((0, 1), (1, 2), (2, 3), (3, 0))


# --- Layers through the thickness -----------------------------------------------


@dataclass(frozen=True)
class _Layers:
    """What each layer adds to the force and to the bending moment."""

    weight: FloatArray
    """Force per length = thickness x sum(weight x stress)."""
    arm: FloatArray
    """Moment per length = thickness squared x sum(arm x stress)."""


def _three_layers(points: int) -> _Layers:
    """The middle, inner and outer layer that a d3plot keeps of Gauss points
    through the thickness: the integral of the parabola through them, which for
    three points is the Gauss rule itself. With an even number the middle layer
    is the mean of the two points next to the middle."""
    z = np.polynomial.legendre.leggauss(points)[0]
    outer, inner = z[-1] ** 2, z[points // 2] ** 2
    arm = 1 / (12 * z[-1])
    # Two points: their mean is the middle layer.
    both = 1.0 if outer == inner else (1 / 3 - inner) / (outer - inner)
    return _Layers(np.array([1 - both, both / 2, both / 2]), np.array([0.0, -arm, arm]))


def _gauss_orders(count: int) -> list[tuple[FloatArray, _Layers]]:
    """(heights, layers) of ``count`` Gauss points in the orders in which a file
    may hold them: the middle one first, as public runs with five have it, or from
    bottom to top."""
    z, w = np.polynomial.legendre.leggauss(count)
    orders = [np.arange(count)]
    if count % 2:
        half = count // 2
        orders.insert(0, np.concatenate([[half], np.delete(orders[0], half)]))
    return [(z[k], _Layers(w[k] / 2, w[k] * z[k] / 4)) for k in orders]


def _unbent(layers: FloatArray, height: FloatArray) -> float:
    """Share of the change through the thickness that is not a straight line
    over the height, for stresses (elements, layers, 6); nan without change."""
    change = layers - layers.mean(axis=1, keepdims=True)
    line = np.stack([np.ones_like(height), height], axis=1)
    rest = np.eye(len(height)) - line @ np.linalg.pinv(line)
    total = float((change**2).sum())
    if total <= 0:
        return math.nan
    return float((np.einsum("kl,elc->ekc", rest, layers) ** 2).sum()) / total


def _find_layers(stress: FloatArray) -> tuple[_Layers, bool]:
    """More than three layers, from stresses (elements, layers, 6), and whether
    these bear out the assumed heights: bent elements have a stress that grows
    with the height only in the right order. Layers at the end that are always
    zero are room for points that the run does not have."""
    used = np.flatnonzero(np.any(stress != 0, axis=(0, 2)))
    count = int(used[-1]) + 1 if len(used) else 1
    weight, arm = np.zeros(stress.shape[1]), np.zeros(stress.shape[1])
    if count == 1:
        weight[0] = 1.0
        return _Layers(weight, arm), True
    orders = _gauss_orders(count)
    misfit = [_unbent(stress[:, :count], z) for z, _ in orders]
    clear = bool(np.isfinite(misfit).all())
    best = int(np.argmin(misfit)) if clear else 0
    weight[:count], arm[:count] = orders[best][1].weight, orders[best][1].arm
    return _Layers(weight, arm), not clear or misfit[best] < 0.35


# --- What one element gives -----------------------------------------------------


def _solid_gradients(x: FloatArray) -> FloatArray:
    """Volume times the gradient of each node's shape function at the centre,
    (n, 8, 3). Hexahedra have the volume of one point, as the solver's
    under-integrated ones; collapsed ones (tetrahedra, wedges) their own."""
    jac = np.einsum("ka,nkb->nab", _XI / 8, x)
    g = 8 * np.einsum("nab,ka->nkb", _cofactors(jac), _XI / 8)
    same = np.zeros(len(x), dtype=bool)
    for j in range(1, 8):
        same |= (x[:, :j] == x[:, j : j + 1]).all(axis=2).any(axis=1)
    if same.any():
        one_point = 8 * np.linalg.det(jac[same])
        ratio = _volume(x[same]) / np.where(one_point != 0, one_point, 1.0)
        g[same] *= ratio[:, None, None]
    return cast(FloatArray, g)


def _cofactors(jac: FloatArray) -> FloatArray:
    """Determinant times the inverse, transposed: it exists for flat elements
    too."""
    a, b, c = jac[:, 0], jac[:, 1], jac[:, 2]
    return np.stack([np.cross(b, c), np.cross(c, a), np.cross(a, b)], axis=1)


def _shape_slopes(point: FloatArray) -> FloatArray:
    """Slopes of the eight shape functions at a point of the cube, (8, 3)."""
    s = 1 + _XI * point
    return cast(
        FloatArray,
        np.stack(
            [
                _XI[:, 0] * s[:, 1] * s[:, 2],
                _XI[:, 1] * s[:, 0] * s[:, 2],
                _XI[:, 2] * s[:, 0] * s[:, 1],
            ],
            axis=1,
        )
        / 8,
    )


def _volume(x: FloatArray) -> FloatArray:
    """Exact volume of hexahedra and what they collapse to."""
    total = np.zeros(len(x))
    for point in _XI / math.sqrt(3):
        total += np.linalg.det(np.einsum("ka,nkb->nab", _shape_slopes(point), x))
    # The cube collapsed to a tetrahedron fills only half of it.
    flat = (x[:, 3:4] == x[:, 4:]).all(axis=(1, 2))
    total[flat] = np.linalg.det(x[flat, 1:4] - x[flat, :1]) / 6
    return total


def _eight_points(x: FloatArray, stress: FloatArray) -> FloatArray:
    """Nodal forces of hexahedra, (n, 8, 3), from the stresses at their eight
    points, (n, 8, 3, 3), which come in the order of the nodes."""
    force = np.zeros_like(x)
    for k, point in enumerate(_XI / math.sqrt(3)):
        slopes = _shape_slopes(point)
        g = np.einsum(
            "nab,ka->nkb", _cofactors(np.einsum("ka,nkb->nab", slopes, x)), slopes
        )
        force += np.einsum("nij,nkj->nki", stress[:, k], g)
    return force


# --- The cut ------------------------------------------------------------------------


@dataclass
class _Group:
    """The cut elements of one type."""

    kind: str
    rows: IntArray
    nodes: IntArray
    """Rows of the nodes, (n, 8), (n, 4) or (n, 2)."""
    plus: BoolArray
    """Nodes in front of the plane."""
    ends: IntArray
    """Nodes (rows) of the edges that the plane crosses, (n, k, 2); the last
    point is repeated."""
    share: FloatArray
    """Where on these edges, from the first node, (n, k)."""
    sense: FloatArray
    """-1 for solids whose nodes are numbered inside out."""

    def points(self, x: FloatArray) -> FloatArray:
        """The corners of the cut in each element, (n, k, 3), for the node
        coordinates ``x`` of the whole model."""
        a, b = x[self.ends[..., 0]], x[self.ends[..., 1]]
        return cast(FloatArray, a + self.share[..., None] * (b - a))


def _cut_elements(
    d3: D3plot, kind: str, parts: Parts, height: FloatArray, normal: FloatArray
) -> _Group | None:
    """The elements that a plane cuts; ``height``: of every node above it."""
    rows = d3._rows(kind, parts)
    nodes = d3._connectivity[kind][0][rows]
    if kind == "solid" and d3._layout.control["nel8"] < 0:
        nodes = corners_only(d3.nodes, nodes)
    plus = height[nodes] > 0
    cut = plus.any(axis=1) & ~plus.all(axis=1)
    if not cut.any():
        return None
    rows, nodes, plus = rows[cut], nodes[cut], plus[cut]
    edges = {"shell": _QUAD_EDGES, "beam": ((0, 1),)}.get(kind, _HEX_EDGES)
    # Axes in the plane, to put the corners of a cut solid in order.
    u = np.cross(normal, np.eye(3)[int(np.argmin(np.abs(normal)))])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    ends, share = [], []
    for conn, side in zip(nodes.tolist(), plus.tolist(), strict=True):
        found: dict[tuple[int, int], float] = {}
        tetra = kind == "solid" and len(set(conn[3:])) == 1
        for i, j in _TETRA_EDGES if tetra else edges:
            if side[i] != side[j]:
                a, b = sorted((conn[i], conn[j]))
                found[a, b] = height[a] / (height[a] - height[b])
        pairs = list(found)
        if len(pairs) > 2 and kind != "shell":
            p = np.array(
                [d3.nodes[a] + found[a, b] * (d3.nodes[b] - d3.nodes[a])
                 for a, b in pairs]
            )  # fmt: skip
            p -= p.mean(axis=0)
            order = np.argsort(np.arctan2(p @ v, p @ u), kind="stable")
            pairs = [pairs[int(k)] for k in order]
        ends.append(pairs)
        share.append([found[p] for p in pairs])
    k = max(len(p) for p in ends)
    return _Group(
        kind,
        rows,
        nodes,
        plus,
        np.array([p + [p[-1]] * (k - len(p)) for p in ends], dtype=np.int64),
        np.array([s + [s[-1]] * (k - len(s)) for s in share]),
        np.where(_volume(d3.nodes[nodes]) < 0, -1.0, 1.0)
        if nodes.shape[1] == 8
        else np.ones(len(nodes)),
    )


@dataclass
class _ShellForces:
    """How the forces of the cut shells are read from this file."""

    d3: D3plot
    group: _Group
    layers: int | None
    given: Mapping[int, float]
    """Part ID -> thickness, where the file has none."""
    notes: list[str]
    invariant: bool | None = None
    """Axes of the resultants; None: the stresses are used."""

    def __post_init__(self) -> None:
        layout = self.d3._layout.elements["shell"]
        self.layout = layout
        if layout.resultants is None and not layout.stress:
            raise ValueError(
                "This d3plot has neither stresses nor force resultants of shells "
                "(SIGFLG and RLTFLG of *DATABASE_EXTENT_BINARY), so it has no "
                "section forces."
            )
        self.found: _Layers | None = None
        self.kept = 0
        """Layers in the file."""
        ids = self.d3._numbering["part"][_part_rows(self.d3, self.group) - 1]
        self.fixed = np.array([self.given.get(p, math.nan) for p in ids.tolist()])
        clear = True
        if layout.stress:
            self.kept = layout.points // layout.in_plane
            self.found, clear = self._layers()
        if layout.resultants is not None:
            self._find_axes()
        if self.invariant is None:
            if not clear:
                self.notes.append(
                    "CHECK: the stresses through the thickness do not look like those "
                    f"of {self.kept} Gauss points of one material (plies of a "
                    "composite?), so the force is not reliable."
                )
            if self.thickness(0) is None:
                raise ValueError(
                    "This d3plot has no shell thickness (ENGFLG of "
                    "*DATABASE_EXTENT_BINARY), so the stresses of its shells give no "
                    "force. Give that of the cut parts: thickness={part: value}."
                )
        elif self.thickness(0) is None:
            self.notes.append(
                "The file has no shell thickness, so the area is not known."
            )

    def _layers(self) -> tuple[_Layers, bool]:
        if self.layers is not None and not 2 <= self.layers <= 10:
            raise ValueError("layers must be 2 to 10, or left out.")
        if self.kept == 3:
            return _three_layers(self.layers or 3), True
        if self.kept == 1:
            return _Layers(np.ones(1), np.zeros(1)), True
        # All shells of the cut parts at some times show the order better.
        rows = np.flatnonzero(
            np.isin(
                self.d3._connectivity["shell"][1],
                np.unique(_part_rows(self.d3, self.group)),
            )
        )
        rows = rows[np.unique(np.linspace(0, len(rows) - 1, 3000).astype(int))]
        states = np.unique(np.linspace(0, self.d3.n_states - 1, 6).astype(int))
        return _find_layers(
            np.concatenate([self._by_layer(s, rows) for s in states.tolist()])
        )

    def _by_layer(self, state: int, rows: IntArray) -> FloatArray:
        """Stresses (n, layers, 6). Several points in the plane come one after
        the other, each with all its layers."""
        s = np.nan_to_num(self.d3._tensor("shell", state, rows, False))
        return cast(
            FloatArray, s.reshape(len(s), self.layout.in_plane, -1, 6).mean(axis=1)
        )

    def thickness(self, state: int, rows: IntArray | None = None) -> FloatArray | None:
        """Of the cut shells, or of others."""
        if self.layout.thickness is None:
            known = rows is None and bool(np.isfinite(self.fixed).all())
            return self.fixed if known else None
        t = self.d3._element_data(
            "shell",
            state,
            self.group.rows if rows is None else rows,
            (self.layout.thickness,),
        )
        return cast(FloatArray, np.nan_to_num(t[:, 0]))

    @staticmethod
    def _per_length(
        stress: FloatArray, t: FloatArray, layers: _Layers
    ) -> tuple[FloatArray, FloatArray]:
        """Force and moment per length, global tensors (n, 3, 3), from the
        stresses of the layers."""
        force = np.einsum("k,nkc,n->nc", layers.weight, stress, t)
        return _full(force), _full(np.einsum("k,nkc,n->nc", layers.arm, stress, t**2))

    def _resultants(self, state: int, rows: IntArray) -> FloatArray:
        """(n, 8): Mx, My, Mxy, Qx, Qy, Nx, Ny, Nxy. The solver's moments are
        minus the integral of stress times height: here they are turned."""
        at = self.layout.resultants
        assert at is not None
        r = self.d3._element_data("shell", state, rows, range(at, at + 8))
        r = np.nan_to_num(r)
        r[:, :3] *= -1
        return r

    def _find_axes(self) -> None:
        """Which axes the resultants have is a setting of the run: shells of the
        whole model show it. Then those of the cut shells must fit their
        stresses."""
        if self.found is None:
            self.invariant = False
            self.notes.append(
                "The axes of the shell force resultants cannot be checked without "
                "stresses: those of side 1-2 are used (not right with INN 2 or 4)."
            )
            return
        count = len(self.d3._connectivity["shell"][1])
        some = np.unique(np.linspace(0, count - 1, 3000).astype(np.int64))
        side, middle = self._fit(some, 4)[0]
        # Rectangles are the same in both.
        invariant = middle > side + 1e-9
        fit, loaded = self._fit(self.group.rows, 8)
        if fit[int(invariant)] > 0.9:
            self.invariant = invariant
        elif loaded:
            self.notes.append(
                "CHECK: the shell force resultants in this file do not fit its "
                f"stresses (correlation {max(fit):.2f}), so the stresses are "
                "used. Composite plies, stresses in material axes (CMPFLG) and 2D "
                "elements can be the reason; the force is then not reliable."
            )

    def _fit(self, rows: IntArray, times: int) -> tuple[tuple[float, float], bool]:
        """Correlation of the resultants with membrane forces and bending moments
        from the stresses, for the axes along side 1-2 and for those of invariant
        node numbering; and whether there are any resultants."""
        assert self.found is not None
        choices = [self.found]
        if self.kept == 3 and self.layers is None:
            choices += [_three_layers(n) for n in (2, 4, 5, 7)]
        nodes = self.d3._connectivity["shell"][0][rows]
        used, back = np.unique(nodes, return_inverse=True)
        sums = np.zeros((2, len(choices), 3))
        states = np.unique(np.linspace(0, self.d3.n_states - 1, times).astype(int))
        for s in states.tolist():
            x = self.d3._nodal_values("coordinates", s, used)[back.reshape(nodes.shape)]
            e3 = shell_gradients(x)[1]
            r = self._resultants(s, rows)
            stress = self._by_layer(s, rows)
            t = self.thickness(s, rows)
            thick = np.ones(len(rows)) if t is None else t
            # Six times the moment by the thickness is a force per length too.
            # One layer shows no bending.
            bent = np.zeros(len(rows))
            if self.kept > 1 and t is not None:
                bent = 6 / np.where(t > 0, t, np.inf)
            told = np.concatenate([r[:, 5:8], bent[:, None] * r[:, :3]], axis=1)
            for k in (0, 1):
                axes = shell_axes(x, e3, bool(k))
                for c, layers in enumerate(choices):
                    force, moment = self._per_length(stress, thick, layers)
                    v = np.concatenate(
                        [
                            _in_plane(force, axes),
                            _in_plane(moment, axes) * bent[:, None],
                        ],
                        axis=1,
                    )
                    sums[k, c] += (v * told).sum(), (v**2).sum(), (told**2).sum()
        size = np.sqrt(sums[..., 1] * sums[..., 2])
        fit = np.where(size > 0, sums[..., 0] / np.where(size > 0, size, 1.0), 0.0)
        side, middle = fit.max(axis=1).tolist()
        return (side, middle), bool(sums[0, 0, 2] > 0)

    def nodal(self, state: int, x: FloatArray) -> tuple[FloatArray, FloatArray]:
        """Forces and moments of the nodes, (n, 4, 3)."""
        g, e3, area = shell_gradients(x)
        if self.invariant is None:
            assert self.found is not None
            t = self.thickness(state)
            assert t is not None
            stress = self._by_layer(state, self.group.rows)
            n, m = self._per_length(stress, t, self.found)
        else:
            r = self._resultants(state, self.group.rows)
            axes = shell_axes(x, e3, self.invariant)
            n, m = np.zeros((len(r), 3, 3)), np.zeros((len(r), 3, 3))
            for tensor, at in ((m, 0), (n, 5)):
                tensor[:, 0, 0], tensor[:, 1, 1] = r[:, at], r[:, at + 1]
                tensor[:, 0, 1] = tensor[:, 1, 0] = r[:, at + 2]
            n[:, 0, 2] = n[:, 2, 0] = r[:, 3]
            n[:, 1, 2] = n[:, 2, 1] = r[:, 4]
            n, m = (np.einsum("nai,nab,nbj->nij", axes, v, axes) for v in (n, m))
        force = np.einsum("nij,nkj->nki", n, g)
        moment = np.cross(e3[:, None], np.einsum("nij,nkj->nki", m, g))
        # The transverse shear turns the element; its nodes hold it equally.
        shear = np.einsum("nij,nj->ni", n, e3)
        moment -= (0.25 * area[:, None] * np.cross(shear, e3))[:, None]
        return force, moment


def _in_plane(tensor: FloatArray, axes: FloatArray) -> FloatArray:
    """The components xx, yy and xy of global tensors in the axes of shells."""
    v = np.einsum("nai,nij,nbj->nab", axes, tensor, axes)
    return np.stack([v[:, 0, 0], v[:, 1, 1], v[:, 0, 1]], axis=1)


def _beam_forces(d3: D3plot, group: _Group, state: int, x: FloatArray) -> FloatArray:
    """Force of each beam on its second node, (n, 3)."""
    f = np.nan_to_num(d3._element_data("beam", state, group.rows, (0, 1, 2)))
    first = d3.nodes[group.nodes]
    r0 = direction(first[:, 1] - first[:, 0])
    r = direction(x[:, 1] - x[:, 0])
    third = d3._beam_third_nodes[group.rows]
    o = np.where((third >= 0)[:, None], d3.nodes[third] - first[:, 0], 0.0)
    t0 = direction(np.cross(r0, o))
    s0 = np.cross(t0, r0)
    # The local axes turn with the beam: the smallest turn from r0 to r.
    k, c = np.cross(r0, r), (r0 * r).sum(axis=1)[:, None]

    def turned(v: FloatArray) -> FloatArray:
        along = (k * v).sum(axis=1)[:, None] / np.maximum(1 + c, 1e-9)
        return cast(FloatArray, v * c + np.cross(k, v) + k * along)

    return cast(
        FloatArray, f[:, :1] * r + f[:, 1:2] * turned(s0) + f[:, 2:3] * turned(t0)
    )


# --- The result ---------------------------------------------------------------------


@dataclass(frozen=True)
class SectionCut:
    """Force and moment through a plane at the output times of a d3plot, in
    model units and the global axes."""

    name: str
    parts: tuple[int, ...]
    point: tuple[float, float, float]
    """A point of the plane in the undeformed model."""
    normal: tuple[float, float, float]
    time: FloatArray
    force: FloatArray
    """(states, 3): what the side the normal points to does to the other side.
    Tension is positive along the normal, compression negative."""
    moment: FloatArray
    """(states, 3), about the centroid of the section."""
    centroid: FloatArray
    """(states, 3); it moves with the cut elements."""
    area: FloatArray
    """Cut area of shells and solids (beams have none in the file)."""
    elements: dict[str, int]
    """Element type -> number of elements cut."""
    failed: IntArray
    """Number of these deleted by each time; they carry nothing any more."""
    source: str
    """Where the forces come from."""
    notes: tuple[str, ...] = ()

    @property
    def normal_force(self) -> FloatArray:
        """Force along the normal: tension positive, compression negative."""
        return cast(FloatArray, self.force @ np.asarray(self.normal))

    @property
    def shear_force(self) -> FloatArray:
        """Size of the force in the plane."""
        n = np.asarray(self.normal)
        rest = self.force - self.normal_force[:, None] * n
        return cast(FloatArray, np.linalg.norm(rest, axis=1))

    @property
    def total_force(self) -> FloatArray:
        return cast(FloatArray, np.linalg.norm(self.force, axis=1))

    @property
    def peak(self) -> tuple[float, float]:
        """(normal force of the largest size, its time), at the output times."""
        n = self.normal_force
        k = int(np.argmax(np.abs(n)))
        return float(n[k]), float(self.time[k])

    def summary(self) -> str:
        value, time = self.peak
        most = float(np.max(self.total_force))
        if most == 0:
            force = "no force at any of the times"
        elif abs(value) <= 1e-5 * most:
            force = f"no force along the normal; largest total force {most:.4g}"
        else:
            kind = "compression" if value < 0 else "tension"
            force = (
                f"largest normal force {abs(value):.4g} ({kind}) at {time:.4g}; "
                f"largest total force {most:.4g}"
            )
        what = ", ".join(
            f"{n} {k}{'s' if n > 1 else ''}" for k, n in self.elements.items()
        )
        at = ", ".join(f"{v:.5g}" for v in self.point)
        n = ", ".join(f"{v:.3g}" for v in self.normal)
        step = float(np.median(np.diff(self.time))) if len(self.time) > 1 else math.nan
        lines = [
            f"{self.name}: cut at ({at}), normal ({n}), {what}, "
            f"area {self.area[0]:.4g}",
            f"  {force}",
            f"  {len(self.time)} output times, one every {step:.3g}: a peak between "
            "them is not seen",
            f"  from {self.source}",
        ]
        if self.failed[-1]:
            total = sum(self.elements.values())
            lines.append(f"  {self.failed[-1]} of the {total} cut elements fail")
        lines += [f"  Note: {x}" for x in self.notes]
        return "\n".join(lines)

    def table(self, rows: int = 12) -> str:
        """Markdown table of some output times, with that of the peak."""
        k = np.unique(np.linspace(0, len(self.time) - 1, rows).astype(int))
        k = np.union1d(k, [int(np.argmax(np.abs(self.normal_force)))])
        lines = [
            "| Time | Normal | Shear | Fx | Fy | Fz | Moment | Failed |",
            "| --- | --- | --- | --- | --- | --- | --- | --- |",
        ]
        n, v, m = self.normal_force, self.shear_force, self.moment
        # Rounding noise beside the largest force is a zero.
        small = 1e-5 * float(np.max(self.total_force, initial=0.0))
        turn = 1e-5 * float(np.max(np.linalg.norm(m, axis=1), initial=0.0))
        for i in k.tolist():
            values = [n[i], v[i], *self.force[i]]
            shown = [f"{0.0 if abs(x) <= small else x:.4g}" for x in values]
            size = float(np.linalg.norm(m[i]))
            shown.append(f"{0.0 if size <= turn else size:.4g}")
            lines.append(
                f"| {self.time[i]:.4g} | {' | '.join(shown)} | {self.failed[i]} |"
            )
        return "\n".join(lines)

    def to_csv(self, path: str | Path) -> Path:
        """One row per output time."""
        target = Path(path)
        with target.open("w", newline="", encoding="utf-8") as file:
            w = csv.writer(file)
            w.writerow(
                [
                    *("time", "normal_force", "shear_force", "x_force", "y_force"),
                    *("z_force", "x_moment", "y_moment", "z_moment", "x_centroid"),
                    *("y_centroid", "z_centroid", "area", "failed_elements"),
                ]
            )
            for row in zip(
                self.time,
                self.normal_force,
                self.shear_force,
                *self.force.T,
                *self.moment.T,
                *self.centroid.T,
                self.area,
                strict=True,
            ):
                i = int(np.searchsorted(self.time, row[0]))
                w.writerow([f"{v:.9g}" for v in row] + [int(self.failed[i])])
        return target


def _plane(
    d3: D3plot,
    parts: Parts,
    at: float | Sequence[float] | None,
    normal: Direction | None,
) -> tuple[FloatArray, FloatArray]:
    """(a point, the unit normal) of the plane."""
    x = d3.nodes[d3.part_nodes(parts)]
    lo, hi = x.min(axis=0), x.max(axis=0)
    n = np.eye(3)[int(np.argmax(hi - lo))] if normal is None else _unit(normal)
    middle = 0.5 * (lo + hi)
    if at is None:
        return middle, n
    if isinstance(at, (int, float, np.floating, np.integer)):
        # A position along the axis, whatever the sign of the normal.
        axis = np.abs(n) if np.count_nonzero(n) == 1 else n
        return middle + (float(at) - middle @ axis) * axis, n
    p = np.asarray(at, dtype=float)
    if p.shape != (3,) or not np.isfinite(p).all():
        raise ValueError("at must be a position along the normal or a point (x, y, z).")
    return p, n


def section_force(
    run: D3plot | str | Path,
    parts: Parts,
    at: float | Sequence[float] | None = None,
    normal: Direction | None = None,
    *,
    name: str = "",
    states: States = None,
    layers: int | None = None,
    thickness: Mapping[int, float] | None = None,
) -> SectionCut:
    """Force and moment through a plane that cuts the given parts.

    Parameters
    ----------
    run:
        An open d3plot, its path, or the run folder.
    parts:
        Part IDs and title patterns. Only their elements are cut: give every
        part that carries the load there (inner, outer, reinforcement).
    at:
        Where: a position along the normal (``-600`` with ``normal="x"`` is the
        plane x = -600) or a point, in the undeformed model. Default: the middle
        of the parts.
    normal:
        ``"x"``, ``"-y"`` ... or a vector. Default: the longest direction of the
        parts. It decides the sign: tension is positive, compression negative,
        for either direction of the normal; the components of ``force`` change
        their sign with it.
    name:
        Name of the section in tables; default: the titles of the parts.
    states:
        Output states to read; default all.
    layers:
        Integration points through the thickness in the run (``NIP``), for files
        without force resultants that hold three layers; default 3.
    thickness:
        Part ID and shell thickness, for files without thickness.

    Notes
    -----
    The d3plot has the forces at its output times only: 20 to 100 points, not
    filtered. Peaks in between are missed, so a section planned before the run
    (``*DATABASE_CROSS_SECTION``) stays better.

    Not in a d3plot and so not in the result: hourglass and viscous forces,
    what rigid parts, nodal rigid bodies and contacts carry through the plane.
    The bending moment of beams is left out, and so is that inside one solid
    when the file has only its mean stress: with few solids through the
    thickness the moment is too small. The force is not touched by this.
    """
    d3 = as_d3plot(run)
    wanted = d3._state_list(states)
    point, n = _plane(d3, parts, at, normal)
    ids = d3.select_parts(parts)
    height = (d3.nodes - point) @ n
    used = d3.part_nodes(parts)
    # Nodes in the plane, but for rounding, are behind it.
    size = float(np.max(np.ptp(d3.nodes[used], axis=0)))
    height[np.abs(height) < 1e-5 * size] = 0.0
    groups = [
        g
        for kind in d3.kinds
        if (g := _cut_elements(d3, kind, parts, height, n)) is not None
    ]
    if not groups:
        low, high = float(height[used].min()), float(height[used].max())
        raise ValueError(
            "The plane does not cut these parts: along its normal they "
            + (f"begin {low:.4g} in front of it." if low > 0 else
               f"end {abs(high):.4g} behind it." if high < 0 else "end at it.")
        )  # fmt: skip
    notes: list[str] = []
    shells = next(
        (
            _ShellForces(d3, g, layers, thickness or {}, notes)
            for g in groups
            if g.kind == "shell"
        ),
        None,
    )
    sources = _sources(d3, groups, shells, layers)
    force = np.zeros((len(wanted), 3))
    moment = np.zeros((len(wanted), 3))
    centroid = np.zeros((len(wanted), 3))
    area = np.zeros(len(wanted))
    failed = np.zeros(len(wanted), dtype=np.int64)
    loaded = {(g.kind, int(p)): False for g in groups for p in _parts_of(d3, g)}
    # Only the nodes of the cut elements are read.
    read = np.unique(np.concatenate([g.nodes.ravel() for g in groups]))
    everything = np.zeros((d3.n_nodes, 3))
    for i, state in enumerate(wanted):
        everything[read] = d3._nodal_values("coordinates", state, read)
        pieces = []
        weight, middle = [], []
        for g in groups:
            x = everything[g.nodes]
            turn = np.zeros((*g.nodes.shape, 3))
            corners = g.points(everything)
            thick = None
            if g.kind == "shell":
                assert shells is not None
                f, turn = shells.nodal(state, x)
                thick = shells.thickness(state)
            elif g.kind == "beam":
                end = _beam_forces(d3, g, state, x)
                f = np.stack([-end, end], axis=1)
            else:
                f = _solid_forces(d3, g, state, x) * g.sense[:, None, None]
            there = (
                d3._alive(g.kind, state, g.rows)
                if d3.has_failure
                else np.ones(len(g.rows), dtype=bool)
            )
            failed[i] += int((~there).sum())
            f, turn = f * there[:, None, None], turn * there[:, None, None]
            for p in np.unique(_part_rows(d3, g)[np.any(f != 0, axis=(1, 2))]):
                loaded[g.kind, int(d3._numbering["part"][p - 1])] = True
            w, c = _areas(g.kind, corners, thick)
            weight.append(w * there)
            middle.append(c)
            pieces.append((x, f, turn, g.plus))
        w_all, c_all = np.concatenate(weight), np.concatenate(middle)
        area[i] = w_all.sum()
        if area[i] > 0:
            centroid[i] = w_all @ c_all / area[i]
        else:  # beams only, or everything has failed
            centroid[i] = c_all.mean(axis=0)
        for x, f, turn, plus in pieces:
            force[i] += (f * plus[..., None]).sum(axis=(0, 1))
            m = np.cross(x - centroid[i], f) + turn
            moment[i] += (m * plus[..., None]).sum(axis=(0, 1))
    notes += _what_is_missing(d3, groups, loaded, wanted)
    if shells is not None and shells.thickness(0) is None:
        area[:] = math.nan
    titles = [d3.part_names.get(p, "") or str(p) for p in ids]
    return SectionCut(
        name or ", ".join(titles[:3]) + (" ..." if len(titles) > 3 else ""),
        tuple(ids),
        (float(point[0]), float(point[1]), float(point[2])),
        (float(n[0]), float(n[1]), float(n[2])),
        d3.time[wanted],
        force,
        moment,
        centroid,
        area,
        {g.kind: len(g.rows) for g in groups},
        failed,
        ", ".join(sources),
        tuple(dict.fromkeys(notes)),
    )


def _solid_forces(d3: D3plot, g: _Group, state: int, x: FloatArray) -> FloatArray:
    """Nodal forces of solids and thick shells, (n, 8, 3)."""
    layout = d3._layout.elements[g.kind]
    if not layout.stress:
        raise ValueError(
            f"This d3plot has no stresses of {g.kind} elements (SIGFLG of "
            "*DATABASE_EXTENT_BINARY), so it has no section forces."
        )
    s = np.nan_to_num(d3._tensor(g.kind, state, g.rows, False))
    if g.kind == "tshell" and s.shape[1] > 1:
        found = _three_layers(3) if s.shape[1] == 3 else _find_layers(s)[0]
        mean = np.einsum("k,nkc->nc", found.weight, s)
    else:
        mean = s.mean(axis=1)
    force = cast(
        FloatArray, np.einsum("nij,nkj->nki", _full(mean), _solid_gradients(x))
    )
    if g.kind == "solid" and s.shape[1] == 8:
        whole = np.array([len(set(n)) == 8 for n in g.nodes.tolist()])
        if whole.any():
            force[whole] = _eight_points(x[whole], _full(s[whole]))
    return force


def _areas(
    kind: str, corners: FloatArray, thickness: FloatArray | None
) -> tuple[FloatArray, FloatArray]:
    """Cut area of each element and its middle."""
    if kind == "beam":
        return np.zeros(len(corners)), corners[:, 0]
    if kind == "shell":
        a, b = corners[:, 0], corners[:, 1]
        length = np.linalg.norm(b - a, axis=1)
        middle = length[:, None] * 0.5 * (a + b)
        if corners.shape[1] == 4:  # a warped shell, cut twice
            c, d = corners[:, 2], corners[:, 3]
            more = np.linalg.norm(d - c, axis=1)
            length, middle = length + more, middle + more[:, None] * 0.5 * (c + d)
        middle = middle / np.where(length > 0, length, 1.0)[:, None]
        return length * (1.0 if thickness is None else thickness), middle
    total, moment = np.zeros((len(corners), 3)), np.zeros((len(corners), 3))
    sizes = np.zeros(len(corners))
    for k in range(1, corners.shape[1] - 1):
        p, q, r = corners[:, 0], corners[:, k], corners[:, k + 1]
        part = 0.5 * np.cross(q - p, r - p)
        size = np.linalg.norm(part, axis=1)
        total += part
        sizes += size
        moment += size[:, None] * (p + q + r) / 3
    middle = moment / np.where(sizes > 0, sizes, 1.0)[:, None]
    flat = sizes <= 0
    middle[flat] = corners[flat].mean(axis=1)
    return cast(FloatArray, np.linalg.norm(total, axis=1)), middle


def _part_rows(d3: D3plot, g: _Group) -> IntArray:
    return d3._connectivity[g.kind][1][g.rows]


def _parts_of(d3: D3plot, g: _Group) -> IntArray:
    return cast(IntArray, d3._numbering["part"][np.unique(_part_rows(d3, g)) - 1])


def _sources(
    d3: D3plot, groups: list[_Group], shells: _ShellForces | None, layers: int | None
) -> list[str]:
    out = []
    for g in groups:
        if g.kind == "shell":
            assert shells is not None
            if shells.invariant is not None:
                out.append("the force resultants of the shells")
                continue
            kept = shells.kept
            text = f"the stresses of {kept} shell layer{'s' if kept > 1 else ''}"
            if kept > 1:
                text += f" (weights of {layers or kept} Gauss points)"
            out.append(text)
        elif g.kind == "beam":
            out.append("the axial and shear forces of the beams")
        else:
            out.append(f"the stresses of the {g.kind}s")
    return out


def _what_is_missing(
    d3: D3plot,
    groups: list[_Group],
    loaded: dict[tuple[str, int], bool],
    wanted: list[int],
) -> list[str]:
    notes = []
    idle = sorted({p for (_, p), on in loaded.items() if not on})
    if idle and len(wanted) > 1:
        shown = ", ".join(f"{p} {d3.part_names.get(p, '')}".strip() for p in idle[:5])
        notes.append(
            f"Part {shown} carries no force at any time. If it is rigid, the force "
            "through it is not in the file."
        )
    beams = next((g for g in groups if g.kind == "beam"), None)
    if beams is not None and np.any(d3._beam_third_nodes[beams.rows] < 0):
        notes.append(
            "Some beams have no third node, so the direction of their shear force is "
            "not known: it is left out."
        )
    return notes


def section_output(cuts: Sequence[SectionCut] | SectionCut) -> AsciiOutput:
    """Sections as `read_secforc` gives them, numbered 1, 2 ... in the order
    given: for `crashmetrics.loadpath` (``CrashRun(name, energies, sections)``),
    which compares and adds up load paths."""
    found = [cuts] if isinstance(cuts, SectionCut) else list(cuts)
    if not found:
        raise ValueError("Give at least one section.")
    time = found[0].time
    for c in found:
        if not np.array_equal(c.time, time):
            raise ValueError("The sections must have the same output times.")
    data: dict[str, NDArray[np.float64]] = {}
    for what in ("force", "moment"):
        v = np.stack([getattr(c, what) for c in found], axis=1)
        for k, axis in enumerate("xyz"):
            data[f"{axis}_{what}"] = v[:, :, k]
        data[f"total_{what}"] = np.linalg.norm(v, axis=2)
    for k, axis in enumerate("xyz"):
        data[f"{axis}_centroid"] = np.stack([c.centroid[:, k] for c in found], axis=1)
    data["area"] = np.stack([c.area for c in found], axis=1)
    return AsciiOutput(
        "secforc",
        time.copy(),
        tuple(range(1, len(found) + 1)),
        data,
        names={i: c.name for i, c in enumerate(found, 1)},
        title="Sections cut in a d3plot",
    )
