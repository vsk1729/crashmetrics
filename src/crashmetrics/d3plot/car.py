"""A made-up car in a frontal crash that writes a d3plot: the whole-model
view of a run of `crashmetrics.synthetic`.

The front structure has the parts of `crashmetrics.synthetic.frontal_model`,
with the same IDs, and each part shortens as it does in the simulated run, so
the d3plot belongs to the part energies, section forces and spot welds that
`FrontalRun.write` puts beside it. The rest of the car (body, hood, floor,
wheels, engine) is there to look at. Its deformation is prescribed, not
solved: the intrusion of the toe board follows a formula
(`CarModel.intrusion`), so the right answer of an intrusion map is known.

Axes: x forward, y left, z up. Units: mm, ms, kg (GPa, kN, J).

| Parts | What happens |
| --- | --- |
| 100 Bumper beam, 110 and 111 Crash boxes | Fold first |
| 120 and 121 Front rails, 130 and 131 Rear rails | Fold after them |
| 140 and 141 Upper rails | Fold when their gap is closed |
| 150 and 151 Subframe extensions, 152 Subframe | The same, later |
| 160 Flange welds | Beams, deleted when the weld of that ID fails |
| 200 Body and rest of vehicle | Moves with the vehicle |
| 210 Hood, 211 and 212 Fenders, 213 Bumper cover | Buckle and fold |
| 220 Toe board, 221 Front floor | Intrude at footrest and tunnel |
| 222 Rear floor | Moves with the vehicle: the reference |
| 230 Wheels, 240 Engine | Rigid; the front ones are pushed back |
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from crashmetrics.d3plot._geometry import (
    element_centres,
    shell_area,
    shell_axes,
    shell_gradients,
)
from crashmetrics.d3plot.results import D3Elements
from crashmetrics.d3plot.synthetic import _smooth
from crashmetrics.d3plot.writer import D3State, write_d3plot
from crashmetrics.synthetic import FrontalRun

__all__ = ["CarModel", "write_car_run"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

PART_NAMES = {
    100: "Bumper beam",
    110: "Crash box LH",
    111: "Crash box RH",
    120: "Front rail LH",
    121: "Front rail RH",
    130: "Rear rail LH",
    131: "Rear rail RH",
    140: "Upper rail LH",
    141: "Upper rail RH",
    150: "Subframe extension LH",
    151: "Subframe extension RH",
    152: "Subframe",
    160: "Flange welds",
    200: "Body and rest of vehicle",
    210: "Hood",
    211: "Fender LH",
    212: "Fender RH",
    213: "Bumper cover",
    220: "Toe board",
    221: "Front floor",
    222: "Rear floor",
    230: "Wheels",
    240: "Engine",
}
_TOE, _FLOOR, _REAR, _WHEELS, _ENGINE, _WELDS = 220, 221, 222, 230, 240, 160
_DASH = -1150.0
"""x of the front end of the cabin: nothing behind it is crushed."""
_TOE_FOOT, _TOE_SIZE = (-1250.0, 300.0), (240.0, 450.0)
"""Toe board: x and z of its lower edge, its length in x and its height."""
_WIDE, _ACROSS = 832.0, 33
"""Toe board and front floor: half their width, nodes across it."""
_FOOTREST, _TUNNEL = (364.0, 4), (0.0, 2)
"""y and row (from the bottom, of 10) of the two peaks of the intrusion."""
_PEAK, _END_SPRINGBACK = 60.0, 90.0
_PACKED = 0.72
"""Folded structure has this share of its length less."""

# Where each part of a load path lies, front to rear, x in mm.
_SPANS = {
    100: (-50.0, -110.0),
    110: (-110.0, -330.0),
    120: (-330.0, -900.0),
    130: (-900.0, -1800.0),
    140: (-230.0, -1200.0),
    150: (-180.0, -380.0),
    152: (-380.0, -1120.0),
}
_FOLD = {100: 60.0, 110: 44.0, 120: 60.0, 130: 90.0, 140: 60.0, 150: 50.0, 152: 80.0}


def _base(part: int) -> int:
    """The left-hand part of a pair."""
    return part - 1 if part in (111, 121, 131, 141, 151) else part


# --- Mesh ----------------------------------------------------------------------


class _Mesh:
    """Collects nodes and elements part by part."""

    def __init__(self) -> None:
        self.xyz: list[FloatArray] = []
        self.part: list[IntArray] = []
        self.path: list[IntArray] = []
        """Per node: the load path that moves it, or -1."""
        self.wall: list[FloatArray] = []
        """Per node: outward direction of a folding wall, 0 at the corners."""
        self.shells: list[tuple[int, IntArray]] = []
        self.solids: list[tuple[int, IntArray]] = []
        self.count = 0

    def nodes(
        self, part: int, xyz: FloatArray, path: int = -1, wall: FloatArray | None = None
    ) -> int:
        first = self.count
        self.xyz.append(xyz)
        self.part.append(np.full(len(xyz), part, dtype=np.int64))
        self.path.append(np.full(len(xyz), path, dtype=np.int64))
        self.wall.append(np.zeros((len(xyz), 3)) if wall is None else wall)
        self.count += len(xyz)
        return first

    def grid(
        self,
        part: int,
        xyz: FloatArray,
        path: int = -1,
        wall: FloatArray | None = None,
        closed: bool = False,
    ) -> None:
        """Quadrilaterals on a grid of points, shape (n, m, 3); ``closed``: the
        last column meets the first."""
        n, m = xyz.shape[:2]
        first = self.nodes(
            part,
            xyz.reshape(-1, 3),
            path,
            None if wall is None else wall.reshape(-1, 3),
        )
        i, j = np.meshgrid(np.arange(n - 1), np.arange(m if closed else m - 1))
        i, j = i.T.ravel(), j.T.ravel()
        k = (j + 1) % m
        a = np.column_stack([i * m + j, (i + 1) * m + j, (i + 1) * m + k, i * m + k])
        self.shells.append((part, a + first))

    def tube(
        self,
        part: int,
        spine: FloatArray,
        size: tuple[float, float],
        path: int = -1,
        across: tuple[float, float, float] = (0.0, 1.0, 0.0),
    ) -> None:
        """A box section along a line of points, four elements per side."""
        s = np.linspace(-1.0, 1.0, 5)
        one, side = np.ones(4), s[:4]
        ring = np.concatenate(
            [
                np.column_stack([one, side]),
                np.column_stack([-side, one]),
                np.column_stack([-one, -side]),
                np.column_stack([side, -one]),
            ]
        )
        normal = np.repeat(
            np.array([(1.0, 0.0), (0.0, -1.0), (-1.0, 0.0), (0.0, 1.0)]), 4, axis=0
        )
        # Walls fold in and out in turns; their edges stay in place.
        fold = np.tile(np.sin(math.pi * np.arange(4) / 4.0), 4)
        u = np.asarray(across)
        w = np.array([0.0, 0.0, 1.0])
        half = np.asarray(size) / 2.0
        xyz = (
            spine[:, None, :]
            + (ring[:, 0] * half[0])[None, :, None] * u
            + (ring[:, 1] * half[1])[None, :, None] * w
        )
        # Neighbouring walls fold to opposite sides.
        turn = np.repeat(np.array([1.0, 1.0, 1.0, 1.0]), 4)
        out = (normal[:, :1] * u + normal[:, 1:] * w) * (fold * turn)[:, None]
        wall = np.broadcast_to(out, xyz.shape).copy()
        self.grid(part, xyz, path, wall, closed=True)

    def bricks(self, part: int, x: FloatArray, y: FloatArray, z: FloatArray) -> None:
        a, b, c = np.meshgrid(x, y, z, indexing="ij")
        first = self.nodes(part, np.column_stack([a.ravel(), b.ravel(), c.ravel()]))
        n, m = len(y) * len(z), len(z)
        i, j, k = (
            v.ravel()
            for v in np.meshgrid(
                np.arange(len(x) - 1), np.arange(len(y) - 1), np.arange(m - 1)
            )
        )
        base = i * n + j * m + k
        low = [base, base + n, base + n + m, base + m]
        self.solids.append(
            (part, np.column_stack([*low, *(v + 1 for v in low)]) + first)
        )


def _curve(points: list[tuple[float, float]], n: int) -> FloatArray:
    """A smooth line through points, n values evenly spaced along it."""
    p = np.asarray(points, dtype=float)
    q = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(q) - 2):
        t = np.linspace(0.0, 1.0, 24, endpoint=False)[:, None]
        a, b, c, d = q[i - 1 : i + 3]
        out.append(
            0.5
            * (
                2 * b
                + (c - a) * t
                + (2 * a - 5 * b + 4 * c - d) * t**2
                + (3 * b - a - 3 * c + d) * t**3
            )
        )
    line = np.vstack([*out, p[-1:]])
    length = np.concatenate(
        [[0.0], np.cumsum(np.linalg.norm(np.diff(line, axis=0), axis=1))]
    )
    s = np.linspace(0.0, length[-1], n)
    return np.column_stack([np.interp(s, length, line[:, k]) for k in (0, 1)])


def _half_width(x: FloatArray, z: FloatArray) -> FloatArray:
    """Half the width of the body at a place of its side."""
    low = 875.0 - 38.0 * ((np.minimum(z, 950.0) - 650.0) / 350.0) ** 2
    high = np.maximum(z - 950.0, 0.0) * 0.44
    front = np.clip((x + 750.0) / 750.0, 0.0, 1.0)
    rear = np.clip((-3450.0 - x) / 800.0, 0.0, 1.0)
    return cast(FloatArray, (low - high) * (1.0 - 0.13 * front**2 - 0.10 * rear**2))


def _side(mesh: _Mesh, part: int, low: FloatArray, high: FloatArray, n: int) -> None:
    """A panel of the body side between two lines in x and z, on the left
    (part) and on the right (the same part, or the next one for fenders)."""
    v = np.linspace(0.0, 1.0, n)[None, :]
    x = low[:, :1] * (1 - v) + high[:, :1] * v
    z = low[:, 1:] * (1 - v) + high[:, 1:] * v
    y = _half_width(x, z)
    mesh.grid(part, np.stack([x, y, z], axis=2))
    other = part + 1 if part == 211 else part
    mesh.grid(other, np.stack([x, -y, z], axis=2)[:, ::-1])


def _across(
    mesh: _Mesh, part: int, line: FloatArray, n: int, crown: float, bow: float = 0.0
) -> None:
    """A panel from the left to the right body side along a line in x, z;
    ``crown`` and ``bow``: how far its middle is higher and further back."""
    x, z = line[:, :1], line[:, 1:]
    u = np.linspace(1.0, -1.0, n)[None, :]
    y = _half_width(x, z) * u
    middle = 1.0 - u**2
    mesh.grid(part, np.stack([x - bow * middle, y, z + crown * middle], axis=2))


def _body(mesh: _Mesh) -> None:
    arch = 360.0

    def bottom(x: FloatArray, level: FloatArray | float, wheel: float) -> FloatArray:
        inside = np.maximum(arch**2 - (x - wheel) ** 2, 0.0)
        round_wheel = np.where(inside > 0, 330.0 + np.sqrt(inside), 0.0)
        return cast(FloatArray, np.maximum(np.asarray(level) + 0.0 * x, round_wheel))

    # Fenders, with the front wheel arch.
    x = np.linspace(-150.0, _DASH, 23)
    top = _curve([(-150, 735), (-500, 850), (_DASH, 935)], 200)
    high = np.column_stack([x, np.interp(-x, -top[:, 0], top[:, 1])])
    low = np.column_stack([x, bottom(x, 400.0, -830.0)])
    _side(mesh, 211, low, high, 9)
    # Doors and quarter panels, with the rear wheel arch.
    x = np.linspace(_DASH, -4180.0, 67)
    belt = _curve(
        [(_DASH, 935), (-2100, 975), (-3100, 1000), (-3750, 1005), (-4180, 930)], 400
    )
    high = np.column_stack([x, np.interp(-x, -belt[:, 0], belt[:, 1])])
    sill = np.interp(-x, [1150, 3000, 3780, 4180], [280, 280, 400, 430])
    low = np.column_stack([x, bottom(x, sill, -3400.0)])
    _side(mesh, 200, low, high, 14)
    # Pillars and roof rail.
    roof = _curve([(-1880, 1405), (-2500, 1462), (-3200, 1450), (-3760, 1385)], 41)
    under = roof - np.array([[0.0, 62.0]])
    _side(mesh, 200, under, roof, 3)
    for (foot, head), (rear_foot, rear_head), n in (
        (((_DASH - 10, 936), (-1900, 1400)), ((_DASH - 125, 939), (-2005, 1400)), 21),
        (((-2130, 976), (-2230, 1385)), ((-2260, 980), (-2330, 1385)), 10),
        (((-3080, 1000), (-3090, 1395)), ((-3185, 1002), (-3170, 1395)), 10),
        (((-3800, 1003), (-3560, 1360)), ((-4165, 936), (-3760, 1330)), 10),
    ):
        front, back = np.linspace(foot, head, n), np.linspace(rear_foot, rear_head, n)
        _side(mesh, 200, front, back, 5)
    _across(mesh, 200, roof, 29, 45.0)
    # The rear end below the glass, and the header above it.
    rear = np.column_stack([np.full(13, -4180.0), np.linspace(930.0, 430.0, 13)])
    _across(mesh, 200, rear, 35, 0.0, 85.0)
    # Cowl between hood and windscreen, dash panel above the toe board.
    _across(mesh, 200, np.array([[_DASH, 935.0], [_DASH - 70, 945.0]]), 35, 30.0)
    y = np.linspace(-740.0, 740.0, 33)
    toe_x, toe_z = _TOE_FOOT[0] + _TOE_SIZE[0], _TOE_FOOT[1] + _TOE_SIZE[1]
    dash = np.linspace((toe_x, toe_z), (_DASH + 20.0, 925.0), 5)
    mesh.grid(200, _flat(dash, y))
    # Hood, with the plan shape of the front end.
    v = np.linspace(0.0, 1.0, 25)[:, None]
    u = np.linspace(0.985, -0.985, 35)[None, :]
    start = -40.0 - 110.0 * np.abs(u) ** 2.6
    x = start + (_DASH - start) * v
    z = np.interp(-x, -top[:, 0], top[:, 1]) + 48.0 * (1.0 - u**2) * (0.35 + 0.65 * v)
    y2 = _half_width(x, np.full_like(x, 850.0)) * u
    mesh.grid(210, np.stack([x, y2, z], axis=2))
    # Bumper cover around the front end.
    u = np.linspace(1.0, -1.0, 45)[None, :]
    level = np.linspace(405.0, 715.0, 8)[:, None]
    bulge = 26.0 * (1.0 - ((level - 540.0) / 175.0) ** 2)
    x = -30.0 - 120.0 * np.abs(u) ** 2.6 + 0.0 * level + bulge
    wide = _half_width(np.array([-150.0]), np.array([600.0]))[0]
    mesh.grid(213, np.stack([x, wide * u + 0.0 * level, level + 0.0 * u], axis=2))


def _flat(line: FloatArray, y: FloatArray) -> FloatArray:
    """Points of a panel with straight cross lines: a line in x, z by y."""
    out = np.empty((len(line), len(y), 3))
    out[..., 0], out[..., 1], out[..., 2] = line[:, :1], y[None, :], line[:, 1:]
    return out


def _floor(mesh: _Mesh) -> None:
    y = np.linspace(-_WIDE, _WIDE, _ACROSS)
    s = np.linspace(0.0, 1.0, 11)
    toe = np.column_stack(
        [_TOE_FOOT[0] + _TOE_SIZE[0] * s, _TOE_FOOT[1] + _TOE_SIZE[1] * s]
    )
    mesh.grid(_TOE, _flat(toe, y))
    front = np.column_stack(
        [np.linspace(_TOE_FOOT[0], -2150.0, 19), np.full(19, 300.0)]
    )
    mesh.grid(_FLOOR, _flat(front, y))
    x = np.linspace(-2150.0, -4100.0, 40)
    level = 300.0 + 150.0 * _smooth((-2750.0 - x) / 350.0)
    y = np.concatenate(
        [[-835, -740, -642], np.linspace(-635, 635, 27), [642, 740, 835]]
    )
    rear = _flat(np.column_stack([x, level]), y)
    # Wheelhouses over the rear wheels.
    over = np.maximum(385.0**2 - (x + 3400.0) ** 2, 0.0)
    house = np.where(over > 0, 330.0 + np.sqrt(over), 0.0)
    outer = np.abs(y) > 640.0
    rear[:, outer, 2] = np.maximum(level, house)[:, None]
    mesh.grid(_REAR, rear)


def _wheels(mesh: _Mesh) -> None:
    turn = np.linspace(0.0, 2.0 * math.pi, 32, endpoint=False)
    # Half a tyre and rim: distance from the axis, position along it.
    profile = np.array(
        [
            (40, 45),
            (120, 40),
            (205, 60),
            (222, 95),
            (270, 104),
            (312, 96),
            (330, 60),
            (330, 0),
            (330, -60),
            (312, -96),
            (222, -95),
        ],
        dtype=float,
    )
    for x0 in (-830.0, -3400.0):
        for side in (1.0, -1.0):
            r, a = profile[:, 0], profile[:, 1]
            xyz = np.empty((len(profile), len(turn), 3))
            xyz[..., 0] = x0 + r[:, None] * np.cos(turn)
            xyz[..., 1] = side * (755.0 + a[:, None])
            xyz[..., 2] = 330.0 + r[:, None] * np.sin(turn)
            mesh.grid(_WHEELS, xyz, closed=True)


def _structure(mesh: _Mesh, paths: dict[str, int]) -> None:
    def spine(part: int, y: float, z: float, step: float) -> FloatArray:
        a, b = _SPANS[_base(part)]
        x = np.linspace(a, b, max(int(round((a - b) / step)), 2) + 1)
        return np.column_stack([x, np.full(len(x), y), np.full(len(x), z)])

    y = np.linspace(-640.0, 640.0, 45)
    beam = np.column_stack([-80.0 - 55.0 * (y / 640.0) ** 2, y, np.full(len(y), 480.0)])
    # The cross member: its section lies in x and z.
    half = np.asarray((30.0, 55.0))
    ring = np.array(
        [(1, -1), (1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1)],
        dtype=float,
    )
    xyz = np.repeat(beam[:, None, :], 8, axis=1)
    xyz[..., 0] += ring[:, 0] * half[0]
    xyz[..., 2] += ring[:, 1] * half[1]
    mesh.grid(100, xyz, paths["main LH"], closed=True)
    for k, sign in enumerate((1.0, -1.0)):
        side = "LH" if k == 0 else "RH"
        main = paths[f"main {side}"]
        mesh.tube(110 + k, spine(110, 450.0 * sign, 480.0, 11.0), (76.0, 104.0), main)
        mesh.tube(120 + k, spine(120, 450.0 * sign, 480.0, 15.0), (70.0, 120.0), main)
        rear = spine(130, 450.0 * sign, 480.0, 22.0)
        rear[:, 2] = 480.0 - 215.0 * _smooth((-960.0 - rear[:, 0]) / 330.0)
        mesh.tube(130 + k, rear, (78.0, 66.0), main)
        upper = spine(140, 0.0, 0.0, 15.0)
        upper[:, 1] = sign * np.interp(-upper[:, 0], [230, 1200], [655, 735])
        upper[:, 2] = np.interp(-upper[:, 0], [230, 700, 1200], [690, 770, 850])
        mesh.tube(140 + k, upper, (52.0, 70.0), paths[f"upper {side}"])
        lower = paths[f"lower {side}"]
        mesh.tube(150 + k, spine(150, 380.0 * sign, 255.0, 12.0), (56.0, 62.0), lower)
        mesh.tube(152, spine(152, 380.0 * sign, 255.0, 20.0), (64.0, 70.0), lower)
    for x in (-430.0, -1080.0):
        y = np.linspace(-348.0, 348.0, 19)
        cross = np.column_stack([np.full(19, x), y, np.full(19, 255.0)])
        mesh.tube(152, cross, (70.0, 60.0), paths["lower LH"], (1.0, 0.0, 0.0))
    mesh.bricks(
        _ENGINE,
        np.linspace(-520.0, -900.0, 9),
        np.linspace(-310.0, 330.0, 13),
        np.linspace(340.0, 730.0, 9),
    )


# --- The model -----------------------------------------------------------------


@dataclass(frozen=True)
class CarModel:
    """The made-up car and what is prescribed for it."""

    run: FrontalRun
    """The crash that moves it: `crashmetrics.synthetic.simulate`."""
    toe_board_thickness: float = 1.2
    """mm. The intrusions fall with its power of 1.5."""
    footrest_intrusion: float = 140.0
    """Peak rearward intrusion at the driver's footrest for 1.2 mm, at 60 ms."""
    tunnel_intrusion: float = 70.0
    """The same at the tunnel, low on the toe board."""
    springback: float = 0.15
    """Share of the peak that has gone back at 90 ms."""
    failure_strain: float = 0.62
    """Shells at or above it are deleted."""
    pitch: float = 1.8
    """Degrees, nose down, at the end of the crash."""

    @cached_property
    def _paths(self) -> dict[str, int]:
        return {p.name: i for i, p in enumerate(self.run.model.paths)}

    @cached_property
    def _mesh(self) -> tuple[FloatArray, IntArray, dict[str, D3Elements], _Mesh]:
        """Node coordinates, node IDs, elements by type."""
        mesh = _Mesh()
        names = ("main LH", "main RH", "upper LH", "upper RH", "lower LH", "lower RH")
        known = {n: self._paths.get(n, -1) for n in names}
        _structure(mesh, known)
        _body(mesh)
        _floor(mesh)
        _wheels(mesh)
        welds = self._welds(mesh)
        xyz, part = np.concatenate(mesh.xyz), np.concatenate(mesh.part)
        order = np.argsort(part, kind="stable")
        within = np.empty(len(part), dtype=np.int64)
        first = np.concatenate([[True], part[order][1:] != part[order][:-1]])
        start = np.maximum.accumulate(np.where(first, np.arange(len(part)), 0))
        within[order] = np.arange(len(part)) - start
        ids = part * 10_000 + 1 + within

        def elements(kind: str, blocks: list[tuple[int, IntArray]]) -> D3Elements:
            pid = np.concatenate([np.full(len(c), p) for p, c in blocks])
            conn = np.concatenate([c for _, c in blocks])
            by_part = np.argsort(pid, kind="stable")
            pid, conn = pid[by_part].astype(np.int64), conn[by_part].astype(np.int64)
            number = np.concatenate(
                [np.arange(int(n)) for n in np.unique(pid, return_counts=True)[1]]
            )
            return D3Elements(kind, pid * 10_000 + 1 + number, pid, conn)

        kinds = {
            "shell": elements("shell", mesh.shells),
            "solid": elements("solid", mesh.solids),
        }
        if len(welds):
            kinds["beam"] = D3Elements(
                "beam",
                np.asarray(self.run.weld_ids, dtype=np.int64),
                np.full(len(welds), _WELDS, dtype=np.int64),
                welds,
            )
        return xyz, ids, kinds, mesh

    def _welds(self, mesh: _Mesh) -> IntArray:
        """A short beam per spot weld, evenly spaced along its part, in the
        order of the weld IDs of the run."""
        ends: list[tuple[float, float, float]] = []
        path = []
        ids: list[int] = []
        for p in self.run.model.paths:
            for line in p.welds:
                a, b = _SPANS[_base(line.part_id)]
                ids.extend(line.ids)
                nodes = np.concatenate(
                    [x for x, q in zip(mesh.xyz, mesh.part, strict=True)
                     if q[0] == line.part_id]
                )  # fmt: skip
                for x in np.linspace(a, b, line.count + 2)[1:-1].tolist():
                    near = nodes[np.abs(nodes[:, 0] - x) < 12.0]
                    y = float(near[:, 1].mean())
                    ends.append((x, y, float(near[:, 2].max())))
                    path.append(self._paths[p.name])
        if not ends:
            return np.zeros((0, 2), dtype=np.int64)
        low = np.asarray(ends)
        n = len(low)
        both = np.concatenate([low + [0, 0, 1.0], low + [0, 0, 9.0]])
        first = mesh.nodes(_WELDS, both)
        mesh.path[-1] = np.tile(np.asarray(path, dtype=np.int64), 2)
        # The lines come by load path, the IDs of the run by part.
        row = {weld: i for i, weld in enumerate(ids)}
        order = np.array([row[weld] for weld in self.run.weld_ids], dtype=np.int64)
        return np.column_stack([order, order + n]) + first

    # Motion ------------------------------------------------------------------

    def _at(self, y: FloatArray, time: float) -> float:
        return float(np.interp(time, self.run.time, y))

    def _in_time(self, time: float) -> float:
        """Share of the peak intrusion at a time."""
        rise = _smooth((time - 20.0) / (_PEAK - 20.0))
        back = _smooth((time - _PEAK) / (_END_SPRINGBACK - _PEAK))
        return float(rise * (1.0 - self.springback * back))

    @property
    def _scale(self) -> float:
        return (1.2 / self.toe_board_thickness) ** 1.5

    def _bumps(self, y: FloatArray, height: FloatArray) -> FloatArray:
        """Peak rearward intrusion of the toe board, mm."""
        total = np.zeros_like(y)
        for (y0, row), size, wide, high in (
            (_FOOTREST, self.footrest_intrusion, 130.0, 95.0),
            (_TUNNEL, self.tunnel_intrusion, 90.0, 60.0),
        ):
            z0 = _TOE_FOOT[1] + _TOE_SIZE[1] * row / 10.0
            total += size * np.exp(
                -((y - y0) ** 2) / (2 * wide**2) - (height - z0) ** 2 / (2 * high**2)
            )
        return total * self._scale

    @property
    def footrest_node(self) -> int:
        """Node ID of the footrest peak."""
        return _toe_node(*_FOOTREST)

    @property
    def tunnel_node(self) -> int:
        """Node ID of the tunnel peak."""
        return _toe_node(*_TUNNEL)

    def intrusion(self, node_id: int, time: float) -> float:
        """Rearward intrusion of a toe board node relative to the rear floor
        at a time, mm: what `crashmetrics.d3plot.intrusion_map` must return."""
        x, ids, _, _ = self._mesh
        row = int(np.flatnonzero(ids == node_id)[0])
        if node_id // 10_000 != _TOE:
            raise ValueError(f"Node {node_id} is not on the toe board.")
        peak = self._bumps(x[row : row + 1, 1], x[row : row + 1, 2])[0]
        return float(peak * self._in_time(time))

    def _folded(
        self, part: int, path: int, x: FloatArray, time: float
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        """For places of a part in a load path: how far they are pushed back
        (mm), how much the structure there is folded (0 to 1), and the phase of
        the folds."""
        p = self.run.model.paths[path]
        a, b = _SPANS[_base(part)]
        own, behind, found = 0.0, 0.0, False
        for e in p.elements:
            crush = self._at(self.run.crush[(p.name, e.part_id)], time)
            if e.part_id == part:
                own, found = crush, True
            elif found:
                behind += crush
        # Folds form at the front end and move back, each packed to the end.
        from_front = np.clip(a - x, 0.0, a - b)
        packed = max(_PACKED, own / (a - b))
        push = np.maximum(own - packed * from_front, 0.0)
        zone = own / packed
        folded = np.clip((zone - from_front) / 25.0, 0.0, 1.0)
        folded *= packed / _PACKED if own > 1.0 else own
        phase = 2.0 * math.pi * from_front / _FOLD[_base(part)]
        return behind + push, folded, phase

    def _front(self, x: FloatArray, time: float) -> FloatArray:
        """How far the panels around the front structure are pushed back."""
        s = np.clip(-x / -_DASH, 0.0, 1.0)
        return self._at(self.run.displacement, time) * (1.0 - s) ** 1.35

    def _local(self, time: float) -> FloatArray:
        """Deformed coordinates in the vehicle's axes."""
        x0, _, _, mesh = self._mesh
        part, path = np.concatenate(mesh.part), np.concatenate(mesh.path)
        wall = np.concatenate(mesh.wall)
        x = x0.copy()
        for pid in np.unique(part[path >= 0]).tolist():
            for k in np.unique(path[(part == pid) & (path >= 0)]).tolist():
                here = (part == pid) & (path == k)
                if pid == _WELDS:
                    # Each weld moves with its part.
                    line = self.run.model.paths[k]
                    for w in line.welds:
                        a, b = _SPANS[_base(w.part_id)]
                        mine = here & (x0[:, 0] <= a) & (x0[:, 0] >= b)
                        push, _, _ = self._folded(w.part_id, k, x0[mine, 0], time)
                        x[mine, 0] -= push
                    continue
                push, folded, phase = self._folded(pid, k, x0[here, 0], time)
                x[here, 0] -= push
                size = _FOLD[_base(pid)] / math.pi * 0.62
                wave = size * folded * np.sin(phase)
                x[here] += wall[here] * wave[:, None]
        bent = self._at(self.run.displacement, time)
        for pid in (210, 211, 212, 213):
            here = part == pid
            push = self._front(x0[here, 0], time)
            x[here, 0] -= push
            s = np.clip((x0[here, 0] - _DASH) / -_DASH, 0.0, 1.0)
            if pid == 210:
                rise = 0.95 * math.sqrt(max(bent, 0.0) * 1100.0) * 0.36
                x[here, 2] += rise * np.sin(math.pi * s) ** 2 * (1.0 + 0.5 * s)
            elif pid != 213:
                out = np.sign(x0[here, 1]) * 0.075 * bent
                x[here, 1] += (
                    out
                    * np.sin(math.pi * s)
                    * (1.0 + 0.5 * np.sin(7.0 * s + x0[here, 2] / 90.0))
                )
        for pid, centre in ((_ENGINE, -700.0), (_WHEELS, -830.0)):
            here = (part == pid) & (x0[:, 0] > -2000.0)
            x[here, 0] -= self._front(np.array([centre]), time)[0]
        g = self._in_time(time)
        toe = part == _TOE
        d = self._bumps(x0[toe, 1], x0[toe, 2]) * g
        x[toe, 0] -= d
        x[toe, 2] += 0.25 * d
        floor = part == _FLOOR
        fade = np.clip(1.0 - (_TOE_FOOT[0] - x0[floor, 0]) / 250.0, 0.0, 1.0) ** 2
        edge = self._bumps(x0[floor, 1], np.full(int(floor.sum()), _TOE_FOOT[1]))
        edge = edge * g * fade
        x[floor, 0] -= edge
        x[floor, 2] += 0.25 * edge
        return x

    def coordinates(self, time: float) -> FloatArray:
        """Node coordinates in the global system: deformed, then moved with
        the vehicle (translation and pitch)."""
        b = math.radians(self.pitch) * float(_smooth(time / 80.0))
        turn = np.array(
            [[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]]
        )
        centre = np.array([-830.0, 0.0, 330.0])
        x = (self._local(time) - centre) @ turn.T + centre
        x[:, 0] += self._at(self.run.displacement, time)
        return cast(FloatArray, x)

    # Values ------------------------------------------------------------------

    def strain(self, time: float) -> FloatArray:
        """Plastic strain of every shell at a time, as if none failed."""
        x0, _, elements, mesh = self._mesh
        shells = elements["shell"]
        c = element_centres(x0, shells.nodes)
        part = shells.part_ids
        path = np.concatenate(mesh.path)[shells.nodes[:, 0]]
        held = np.isnan(self.run.weld_failure_time) | (
            self.run.weld_failure_time > time
        )
        out = np.zeros(len(shells))
        for pid in np.unique(part[path >= 0]).tolist():
            for k in np.unique(path[(part == pid) & (path >= 0)]).tolist():
                here = (part == pid) & (path == k)
                _, folded, phase = self._folded(pid, k, c[here, 0], time)
                # Where its flange has opened, a part folds more sharply.
                line = [w for w in self.run.model.paths[k].welds if w.part_id == pid]
                open_share = 0.0
                if line:
                    mine = np.isin(self.run.weld_ids, list(line[0].ids))
                    open_share = 1.0 - float(held[mine].mean())
                sharp = 0.24 + 0.30 * np.abs(np.sin(phase)) * (1.0 + 0.5 * open_share)
                angle = np.arctan2(c[here, 2] - 480.0, c[here, 1])
                out[here] = folded * sharp * (0.85 + 0.15 * np.cos(4.0 * angle))
        bent = min(self._at(self.run.displacement, time) / 430.0, 1.1)
        s = np.clip((c[:, 0] - _DASH) / -_DASH, 0.0, 1.0)
        hood = part == 210
        out[hood] = 0.17 * bent * np.exp(-(((s[hood] - 0.55) / 0.1) ** 2))
        for pid, size in ((211, 0.19), (212, 0.19), (213, 0.09)):
            side = part == pid
            ripple = np.sin(9.0 * s[side] + c[side, 2] / 80.0) ** 2
            out[side] = size * bent * s[side] ** 1.4 * (0.35 + 0.65 * ripple)
        grown = float(_smooth((min(time, _PEAK) - 20.0) / (_PEAK - 20.0)))
        toe = part == _TOE
        for (y0, row), size, factor in (
            (_FOOTREST, self.footrest_intrusion, 0.0014),
            (_TUNNEL, self.tunnel_intrusion, 0.0022),
        ):
            z0 = _TOE_FOOT[1] + _TOE_SIZE[1] * row / 10.0
            r2 = (c[toe, 1] - y0) ** 2 + (c[toe, 2] - z0) ** 2
            out[toe] += (
                factor * size * self._scale * np.exp(-r2 / (2 * 60.0**2)) * grown
            )
        return out

    def states(self, times: FloatArray) -> Iterator[D3State]:
        """The output states, to give to `write_d3plot`."""
        _, _, elements, mesh = self._mesh
        node_part = np.concatenate(mesh.part)
        shells = elements["shell"]
        t0 = np.full(len(shells), 0.8)
        for pid, t in ((_TOE, self.toe_board_thickness), (_WHEELS, 5.0)):
            t0[shells.part_ids == pid] = t
        for pid in (100, 110, 111, 120, 121, 130, 131, 140, 141, 150, 151, 152):
            t0[shells.part_ids == pid] = 1.8
        there = np.ones(len(shells), dtype=bool)
        highest = np.zeros(len(shells))
        masses = self.run.part_masses()
        parts = [int(p) for p in np.unique(node_part)]
        mass = {p: masses.get(p, 5.0) for p in parts}
        mass[_ENGINE] = 180.0
        # The energy of a part of the run is that of its matsum.
        energies = self.run.part_energies(times)
        columns = {int(p): j for j, p in enumerate(energies.part_ids)}
        rings, sections = self._rings(shells, times)
        welds = elements.get("beam")
        failed_at = np.where(
            np.isfinite(self.run.weld_failure_time), self.run.weld_failure_time, np.inf
        )
        for i, time in enumerate(times.tolist()):
            h = 1e-3
            x = self.coordinates(time)
            v = (self.coordinates(time + h) - self.coordinates(time - h)) / (2 * h)
            highest = np.maximum(highest, self.strain(time))
            there &= highest < self.failure_strain
            eps = highest
            sigma = np.where(eps > 0, 0.30 + 0.35 * np.sqrt(eps), 0.0)
            corners = x[shells.nodes]
            speed2 = (v**2).sum(axis=1)
            thickness = t0 * (1.0 - 0.4 * eps)
            stress, resultants = _carried(
                corners, sigma, thickness, rings, sections[:, i], there
            )
            volume = shell_area(corners) * thickness
            density = 0.05 * eps
            density[shells.part_ids == _TOE] *= 6.0
            for pid, j in columns.items():
                mine = shells.part_ids == pid
                share = float((density[mine] * volume[mine]).sum())
                if share > 0:
                    density[mine] *= float(energies.internal[i, j]) / share
            beam = {}
            if welds is not None:
                k = int(np.searchsorted(self.run.weld_time, time, side="right")) - 1
                on = failed_at > time
                forces = np.zeros((len(welds), 6))
                forces[:, 0] = np.where(on, self.run.weld_axial[max(k, 0)], 0.0)
                forces[:, 1] = np.where(on, self.run.weld_shear[max(k, 0)], 0.0)
                beam = {"forces": forces, "alive": on}
            yield D3State(
                time,
                x,
                velocity=v,
                shell={
                    "stress": stress,
                    "resultants": resultants,
                    "plastic_strain": eps[:, None],
                    "thickness": thickness,
                    "energy_density": density,
                    "alive": there.copy(),
                },
                solid={"plastic_strain": np.zeros((len(elements["solid"]), 1))},
                beam=beam,
                internal_energy={_ENGINE: 0.0, _WELDS: 0.0},
                kinetic_energy={
                    p: 0.5 * mass[p] * float(speed2[node_part == p].mean())
                    for p in parts
                },
                mass=mass,
            )

    def _rings(
        self, shells: D3Elements, times: FloatArray
    ) -> tuple[IntArray, FloatArray]:
        """The shells around each part with a section, 16 to a ring, (rings,
        16), and the force that a ring carries at each time, (rings, times, 3),
        from the front of the car on what is behind it."""
        out = self.run.section_output(times)
        found: list[IntArray] = []
        force: list[FloatArray] = []
        for k, sid in enumerate(out.ids):
            vector = np.stack([out.data[f"{a}_force"][:, k] for a in "xyz"], axis=1)
            if self.run.sections()[sid][1].direction[0] > 0:
                vector = -vector
            for pid, name in PART_NAMES.items():
                if name == out.names[sid]:
                    mine = np.flatnonzero(shells.part_ids == pid).reshape(-1, 16)
                    found.append(mine)
                    force.append(np.broadcast_to(vector, (len(mine), *vector.shape)))
        if not found:
            return np.zeros((0, 16), dtype=np.int64), np.zeros((0, len(times), 3))
        return np.concatenate(found), np.concatenate(force)


def _carried(
    corners: FloatArray,
    sigma: FloatArray,
    thickness: FloatArray,
    rings: IntArray,
    force: FloatArray,
    there: NDArray[np.bool_],
) -> tuple[FloatArray, FloatArray]:
    """Stresses (n, 1, 6) and force resultants (n, 8) of the shells. Those of
    the rings carry the given forces, so a cut anywhere through such a part
    gives the force of its section; the others are pressed along x."""
    full = np.zeros((len(corners), 3, 3))
    full[:, 0, 0] = -sigma
    g, e3, _ = shell_gradients(corners)
    front = g[:, 0] + g[:, 3]
    wide = np.linalg.norm(front, axis=1)
    d = front / np.where(wide > 0, wide, 1.0)[:, None]
    # The elements that are left share the force by their width.
    total = (wide * there)[rings].sum(axis=1)
    share = force / np.where(total > 0, total, 1.0)[:, None]
    t = np.zeros_like(front)
    t[rings] = share[:, None, :]
    along = (t * d).sum(axis=1)
    both = t[:, :, None] * d[:, None, :]
    n = (
        both
        + both.transpose(0, 2, 1)
        - along[:, None, None] * d[:, :, None] * d[:, None, :]
    )
    mine = np.zeros(len(corners), dtype=bool)
    mine[rings] = True
    full[mine] = n[mine] / thickness[mine, None, None]
    stress = full[:, [0, 1, 2, 0, 1, 2], [0, 1, 2, 1, 2, 0]][:, None, :]
    axes = shell_axes(corners, e3, invariant=False)
    local = np.einsum("nai,nij,nbj->nab", axes, full, axes) * thickness[:, None, None]
    resultants = np.zeros((len(corners), 8))
    for column, (a, b) in enumerate(((0, 2), (1, 2), (0, 0), (1, 1), (0, 1)), 3):
        resultants[:, column] = local[:, a, b]
    return stress, resultants


def _toe_node(y: float, row: int) -> int:
    column = int(round((y + _WIDE) / (2.0 * _WIDE / (_ACROSS - 1))))
    return _TOE * 10_000 + 1 + row * _ACROSS + column


def write_car_run(
    folder: str | Path,
    run: FrontalRun,
    *,
    toe_board_thickness: float = 1.2,
    states: int = 25,
    end_time: float | None = None,
    overwrite: bool = True,
) -> Path:
    """Write the d3plot of the made-up car for a simulated run into a folder
    (`FrontalRun.write` writes its text files).

    Returns the path of the root file, ready for `read_d3plot`.
    """
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    m = CarModel(run, toe_board_thickness=toe_board_thickness)
    x, ids, elements, _ = m._mesh
    end = float(run.time[-1]) if end_time is None else end_time
    files = write_d3plot(
        out / "d3plot",
        x,
        elements.values(),
        m.states(np.linspace(0.0, end, states)),
        title=f"crashmetrics made-up car, {run.model.name} (not LS-DYNA output)",
        node_ids=ids,
        part_names=PART_NAMES,
        overwrite=overwrite,
    )
    return files[0]
