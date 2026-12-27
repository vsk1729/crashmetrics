"""A toy footwell in a frontal crash that writes a d3plot, for examples,
tests and teaching.

The deformation is prescribed, not solved: every displacement, strain and
failure follows a formula, so the right answer of each analysis is known
(`FootwellModel.intrusion`, `FootwellModel.strain`). The vehicle moves
forward, pitches and yaws while the toe board intrudes at the driver's
footrest and at the tunnel, the front rails fold and a foam block is
crushed. Elements above a failure strain are deleted; nodes left without
elements fly off.

Axes: x forward, y left, z up. Units: mm, ms, kg (GPa, kN, J).

| Part | Elements | What happens |
| --- | --- | --- |
| 100 Rear floor | 96 shells | Moves with the vehicle: the reference |
| 110 Front floor | 432 shells | Pushed back at its front edge |
| 120 Toe board | 240 shells | Intrudes at the footrest and the tunnel |
| 130, 131 Front rail LH, RH | 192 shells each | Fold; elements fail (LH) |
| 140 Bumper foam | 64 solids | Crushed |
| 150 Floor welds | 25 beams | Those near the footrest fail |
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path
from typing import Literal, cast

import numpy as np
from numpy.typing import NDArray

from crashmetrics.d3plot._geometry import element_centres, shell_area
from crashmetrics.d3plot.results import D3Elements
from crashmetrics.d3plot.writer import D3State, write_d3plot

__all__ = ["VARIANTS", "FootwellModel", "footwell_model", "write_footwell_run"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_REAR, _FLOOR, _TOE, _LEFT, _RIGHT, _FOAM, _WELD = 100, 110, 120, 130, 131, 140, 150
PART_NAMES = {
    _REAR: "Rear floor",
    _FLOOR: "Front floor",
    _TOE: "Toe board",
    _LEFT: "Front rail LH",
    _RIGHT: "Front rail RH",
    _FOAM: "Bumper foam",
    _WELD: "Floor welds",
}
_FOOTREST = (350.0, 4)
"""y and row (from the bottom) of the toe board node with the footrest peak."""
_TUNNEL = (0.0, 2)
_PEAK, _END_SPRINGBACK = 60.0, 90.0
_SLOPE = (260.0, 450.0)
"""Toe board: length in x and height."""


def _smooth(x: FloatArray | float) -> FloatArray:
    """0 below 0, 1 above 1, smooth in between."""
    u = np.clip(x, 0.0, 1.0)
    return cast(FloatArray, u * u * (3.0 - 2.0 * u))


@dataclass(frozen=True)
class FootwellModel:
    """The toy footwell and what is prescribed for it."""

    name: str = "baseline"
    toe_board_thickness: float = 1.2
    """mm. The intrusions fall with its power of 1.5."""
    footrest_intrusion: float = 140.0
    """Peak rearward intrusion at the driver's footrest for 1.2 mm, at 60 ms."""
    tunnel_intrusion: float = 70.0
    """The same at the tunnel, low on the toe board."""
    springback: float = 0.15
    """Share of the peak that has gone back at 90 ms."""
    floor_strain: float = 0.08
    """Peak plastic strain of the front floor beside the tunnel."""
    rail_strain: float = 0.62
    """Plastic strain the first fold of the LH rail would reach without
    failure; the RH rail has 80 % of it."""
    failure_strain: float = 0.45
    """Shells at or above it are deleted."""
    weld_strength: float = 4.0
    """kN; welds at or above it are deleted."""
    rail_crush: float = 280.0
    """Crush of the front rails, mm."""
    speed: float = 56.0
    """km/h."""
    pitch: float = 2.5
    """Degrees, at the end of the crash."""
    yaw: float = 1.2

    # Mesh --------------------------------------------------------------------

    @cached_property
    def _mesh(self) -> tuple[FloatArray, IntArray, dict[str, D3Elements]]:
        """Node coordinates, node IDs, elements by type."""
        points: list[FloatArray] = []
        ids: list[IntArray] = []
        kinds: dict[str, list[tuple[int, IntArray]]] = {
            "shell": [],
            "solid": [],
            "beam": [],
        }
        count = 0

        def add(part: int, kind: str, xyz: FloatArray, conn: IntArray) -> int:
            nonlocal count
            first = count
            points.append(xyz)
            ids.append(part * 1000 + 1 + np.arange(len(xyz)))
            kinds[kind].append((part, conn + first))
            count += len(xyz)
            return first

        y = np.linspace(-600.0, 600.0, 25)
        add(_REAR, "shell", *_panel(np.linspace(-1400, -600, 9), y[::2]))
        floor = add(_FLOOR, "shell", *_panel(np.linspace(-600, 300, 19), y))
        xyz, conn = _panel(np.linspace(0.0, 1.0, 11), y)
        s = xyz[:, 0].copy()
        xyz[:, 0], xyz[:, 2] = 300.0 + _SLOPE[0] * s, 3.0 + _SLOPE[1] * s
        toe = add(_TOE, "shell", xyz, conn)
        for part, side in ((_LEFT, 420.0), (_RIGHT, -420.0)):
            add(part, "shell", *_tube(np.linspace(560, 1160, 25), side, 120.0))
        add(_FOAM, "solid", *_block())
        # One weld per node of the edge between front floor and toe board.
        n = len(y)
        edge = floor + 18 * n + np.arange(n)
        kinds["beam"].append((_WELD, np.column_stack([edge, toe + np.arange(n)])))
        elements = {}
        for kind, blocks in kinds.items():
            elements[kind] = D3Elements(
                kind,
                np.concatenate([p * 1000 + 1 + np.arange(len(c)) for p, c in blocks]),
                np.concatenate([np.full(len(c), p) for p, c in blocks]).astype(
                    np.int64
                ),
                np.concatenate([c for _, c in blocks]).astype(np.int64),
            )
        return (
            np.concatenate(points),
            np.concatenate(ids).astype(np.int64),
            elements,
        )

    @cached_property
    def _node_parts(self) -> IntArray:
        return cast(IntArray, self._mesh[1] // 1000)

    @property
    def footrest_node(self) -> int:
        """Node ID of the footrest peak."""
        return _toe_node(*_FOOTREST)

    @property
    def tunnel_node(self) -> int:
        """Node ID of the tunnel peak."""
        return _toe_node(*_TUNNEL)

    # Prescribed answers ------------------------------------------------------

    @property
    def _scale(self) -> float:
        return (1.2 / self.toe_board_thickness) ** 1.5

    def _in_time(self, time: float) -> float:
        """Share of the peak intrusion at a time."""
        rise = _smooth((time - 20.0) / (_PEAK - 20.0))
        back = _smooth((time - _PEAK) / (_END_SPRINGBACK - _PEAK))
        return float(rise * (1.0 - self.springback * back))

    def _bumps(self, y: FloatArray, height: FloatArray) -> FloatArray:
        """Peak rearward intrusion of the toe board, mm."""
        total = np.zeros_like(y)
        for (y0, row), size, wide, high in (
            (_FOOTREST, self.footrest_intrusion, 130.0, 95.0),
            (_TUNNEL, self.tunnel_intrusion, 90.0, 60.0),
        ):
            z0 = 3.0 + _SLOPE[1] * row / 10.0
            total += size * np.exp(
                -((y - y0) ** 2) / (2 * wide**2) - (height - z0) ** 2 / (2 * high**2)
            )
        return total * self._scale

    def intrusion(self, node_id: int, time: float) -> float:
        """Rearward intrusion of a toe board node relative to the rear floor
        at a time, mm: what `intrusion_map` must return."""
        x, ids, _ = self._mesh
        row = int(np.flatnonzero(ids == node_id)[0])
        if self._node_parts[row] != _TOE:
            raise ValueError(f"Node {node_id} is not on the toe board.")
        peak = self._bumps(x[row : row + 1, 1], x[row : row + 1, 2])[0]
        return float(peak * self._in_time(time))

    def strain(self, time: float) -> FloatArray:
        """Plastic strain of every shell at a time, as if none failed."""
        x, _, elements = self._mesh
        shells = elements["shell"]
        c = element_centres(x, shells.nodes)
        part = shells.part_ids
        out = np.zeros(len(shells))
        grown = float(_smooth((min(time, _PEAK) - 20.0) / (_PEAK - 20.0)))
        toe = part == _TOE
        for (y0, row), size, factor in (
            (_FOOTREST, self.footrest_intrusion, 0.0014),
            (_TUNNEL, self.tunnel_intrusion, 0.0022),
        ):
            z0 = 3.0 + _SLOPE[1] * row / 10.0
            r2 = (c[toe, 1] - y0) ** 2 + (c[toe, 2] - z0) ** 2
            out[toe] += (
                factor * size * self._scale * np.exp(-r2 / (2 * 55.0**2)) * grown
            )
        floor = part == _FLOOR
        r2 = (c[floor, 0] - 150.0) ** 2 + (c[floor, 1] - 200.0) ** 2
        out[floor] = self.floor_strain * np.exp(-r2 / (2 * 70.0**2)) * grown
        crushed = self._crush(time) / self.rail_crush
        for pid, share in ((_LEFT, 1.0), (_RIGHT, 0.8)):
            rail = part == pid
            u = (c[rail, 0] - 560.0) / 600.0
            fold = np.sin(math.pi * (c[rail, 0] - 560.0) / 100.0) ** 2
            out[rail] = (
                self.rail_strain * share * crushed * u**1.5 * (0.35 + 0.65 * fold)
            )
        return out

    def _crush(self, time: float) -> float:
        return float(self.rail_crush * _smooth((time - 3.0) / (_PEAK - 3.0)))

    def weld_force(self, time: float) -> FloatArray:
        """Axial force of every weld at a time, kN, as if none failed."""
        x, _, elements = self._mesh
        ends = x[elements["beam"].nodes[:, 1]]
        return cast(
            FloatArray,
            0.2 * self._bumps(ends[:, 1], ends[:, 2]) * min(1.0, self._in_time(time)),
        )

    # Motion ------------------------------------------------------------------

    def _local(self, time: float) -> FloatArray:
        """Deformed coordinates in the vehicle's axes."""
        x0, _, _ = self._mesh
        part = self._node_parts
        x = x0.copy()
        g = self._in_time(time)
        toe = part == _TOE
        d = self._bumps(x0[toe, 1], x0[toe, 2]) * g
        x[toe, 0] -= d
        x[toe, 2] += 0.25 * d
        floor = part == _FLOOR
        fade = np.clip(1.0 - (300.0 - x0[floor, 0]) / 250.0, 0.0, 1.0) ** 2
        edge = self._bumps(x0[floor, 1], np.full(int(floor.sum()), 3.0)) * g * fade
        x[floor, 0] -= edge
        x[floor, 2] += 0.25 * edge
        crush = self._crush(time)
        for pid, side in ((_LEFT, 420.0), (_RIGHT, -420.0)):
            rail = part == pid
            u = (x0[rail, 0] - 560.0) / 600.0
            wave = 14.0 * crush / self.rail_crush * u
            wave = wave * np.sin(math.pi * (x0[rail, 0] - 560.0) / 100.0)
            x[rail, 0] -= crush * u**2
            x[rail, 1] += wave * np.sign(x0[rail, 1] - side)
        foam = part == _FOAM
        x[foam, 0] -= crush + 0.6 * crush / self.rail_crush * (x0[foam, 0] - 1160.0)
        return x

    def coordinates(self, time: float) -> FloatArray:
        """Node coordinates in the global system: deformed, then moved with
        the vehicle (translation, pitch, yaw)."""
        turned = float(_smooth(time / 80.0))
        a, b = math.radians(self.yaw) * turned, math.radians(self.pitch) * turned
        yaw = np.array(
            [[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]]
        )
        pitch = np.array(
            [[math.cos(b), 0, math.sin(b)], [0, 1, 0], [-math.sin(b), 0, math.cos(b)]]
        )
        centre = np.array([0.0, 0.0, 500.0])
        stop = 75.0
        v0 = self.speed / 3.6
        t = min(time, stop)
        moved = 0.5 * v0 * (t + stop / math.pi * math.sin(math.pi * t / stop))
        x = (self._local(time) - centre) @ (yaw @ pitch).T + centre
        x[:, 0] += moved
        return cast(FloatArray, x)

    # States ------------------------------------------------------------------

    def states(self, times: FloatArray) -> Iterator[D3State]:
        """The output states, to give to `write_d3plot`."""
        x0, _, elements = self._mesh
        shells, solids, beams = (elements[k] for k in ("shell", "solid", "beam"))
        t0 = np.full(len(shells), 1.0)
        for pid, t in ((_TOE, self.toe_board_thickness), (_LEFT, 2.0), (_RIGHT, 2.0)):
            t0[shells.part_ids == pid] = t
        shell_mass = shell_area(x0[shells.nodes]) * t0 * 7.85e-6
        parts = np.unique(np.concatenate([e.part_ids for e in elements.values()]))
        mass = {
            int(p): float(shell_mass[shells.part_ids == p].sum())
            for p in parts.tolist()
        }
        mass[_FOAM], mass[_WELD] = 0.55, 0.02
        there = np.ones(len(shells), dtype=bool)
        held = np.ones(len(beams), dtype=bool)
        released = np.full(len(x0), np.inf)
        cell = element_centres(x0, solids.nodes)
        for time in times.tolist():
            h = 1e-3
            x = self.coordinates(time)
            v = (self.coordinates(time + h) - self.coordinates(time - h)) / (2 * h)
            eps = self.strain(time)
            there &= eps < self.failure_strain
            force = self.weld_force(time)
            held &= force < self.weld_strength
            # Nodes whose elements have all failed fly off upwards.
            on = np.zeros(len(x0), dtype=bool)
            for nodes in (shells.nodes[there], solids.nodes, beams.nodes[held]):
                on[nodes.ravel()] = True
            released = np.where(on, np.inf, np.minimum(released, time))
            free = np.isfinite(released)
            x[free, 2] += 9.0 * (time - released[free])
            v[free, 2] += 9.0
            sigma = np.where(eps > 0, 0.35 + 0.45 * np.sqrt(eps), 0.0)
            # Mid, inner and outer layer; the outer one has the full strain.
            layers = np.column_stack([0.6 * eps, 0.85 * eps, eps])
            stress = np.zeros((len(shells), 3, 6))
            stress[:, :, 1] = (sigma * np.array([[0.7], [-0.9], [1.0]])).T
            tensor = np.zeros((len(shells), 2, 6))
            for i, share in enumerate((-0.85, 1.0)):
                tensor[:, i, 1] = share * eps
                tensor[:, i, 0] = tensor[:, i, 2] = -0.5 * share * eps
            crushed = self._crush(time) / self.rail_crush
            foam = 0.75 * crushed * (1.0 - 0.3 * np.abs(cell[:, 1]) / 600.0)
            solid_stress = np.zeros((len(solids), 1, 6))
            solid_stress[:, 0, 0] = -0.002 * foam
            solid_strain = np.zeros((len(solids), 1, 6))
            solid_strain[:, 0, 0] = np.log(1.0 - 0.6 * crushed)
            forces = np.zeros((len(beams), 6))
            forces[:, 0], forces[:, 1] = force, 0.3 * force
            speed2 = (v**2).sum(axis=1)
            yield D3State(
                time,
                x,
                velocity=v,
                shell={
                    "stress": stress,
                    "plastic_strain": layers,
                    "thickness": t0 * (1.0 - 0.5 * eps),
                    "strain": tensor,
                    "energy_density": 0.35 * eps + 0.3 * eps**1.5,
                    "alive": there.copy(),
                },
                solid={
                    "stress": solid_stress,
                    "plastic_strain": foam,
                    "strain": solid_strain,
                },
                beam={"forces": forces, "alive": held.copy()},
                internal_energy={_FOAM: 900.0 * crushed, _WELD: 0.0},
                kinetic_energy={
                    int(p): 0.5 * mass[p] * float(speed2[self._node_parts == p].mean())
                    if np.any(self._node_parts == p)
                    else 0.0
                    for p in parts.tolist()
                },
                mass=mass,
            )


def _panel(x: FloatArray, y: FloatArray) -> tuple[FloatArray, IntArray]:
    """A flat panel at z = 0: nodes row by row in x, quadrilaterals."""
    a, b = np.meshgrid(x, y, indexing="ij")
    xyz = np.column_stack([a.ravel(), b.ravel(), np.zeros(a.size)])
    n = len(y)
    i = (np.arange(len(x) - 1)[:, None] * n + np.arange(n - 1)).ravel()
    return xyz, np.column_stack([i, i + n, i + n + 1, i + 1])


def _tube(x: FloatArray, y0: float, z0: float) -> tuple[FloatArray, IntArray]:
    """A box section 70 x 100 mm along x with two elements per side."""
    ring = np.array(
        [
            (35, 0),
            (35, 50),
            (0, 50),
            (-35, 50),
            (-35, 0),
            (-35, -50),
            (0, -50),
            (35, -50),
        ],
        dtype=float,
    )
    xyz = np.array([(a, y0 + y, z0 + z) for a in x for y, z in ring])
    i, j = np.meshgrid(np.arange(len(x) - 1), np.arange(8), indexing="ij")
    a, b = (i * 8 + j).ravel(), (i * 8 + (j + 1) % 8).ravel()
    return xyz, np.column_stack([a, b, b + 8, a + 8])


def _block() -> tuple[FloatArray, IntArray]:
    """The bumper foam: 2 x 16 x 2 bricks in front of the rails."""
    x, y, z = (
        np.linspace(1160, 1240, 3),
        np.linspace(-600, 600, 17),
        (70.0, 120.0, 170.0),
    )
    xyz = np.array([(a, b, c) for a in x for b in y for c in z])
    out = []
    for i in range(2):
        for j in range(16):
            for k in range(2):
                n = [
                    (i + di) * 51 + (j + dj) * 3 + k
                    for di, dj in ((0, 0), (1, 0), (1, 1), (0, 1))
                ]
                out.append(n + [v + 1 for v in n])
    return xyz, np.array(out, dtype=np.int64)


def _toe_node(y: float, row: int) -> int:
    return _TOE * 1000 + 1 + row * 25 + int(round((y + 600.0) / 50.0))


VARIANTS = {
    "baseline": "Toe board 1.2 mm: 140 mm at the footrest, 70 mm at the tunnel",
    "thicker_toe_board": "Toe board 1.5 mm: 28 % less intrusion, but the front floor "
    "now strains more beside the tunnel",
}
"""Variants of `footwell_model` and what changes."""


def footwell_model(variant: str = "baseline") -> FootwellModel:
    """The toy footwell (`VARIANTS` for the variants)."""
    model = FootwellModel(variant)
    if variant == "baseline":
        return model
    if variant == "thicker_toe_board":
        return replace(model, toe_board_thickness=1.5, floor_strain=0.17)
    raise ValueError(f"Unknown variant {variant!r}; known: {list(VARIANTS)}.")


def write_footwell_run(
    folder: str | Path,
    model: FootwellModel | str = "baseline",
    *,
    states: int = 21,
    end_time: float = 100.0,
    precision: Literal["single", "double"] = "single",
    overwrite: bool = True,
) -> Path:
    """Write the d3plot of a toy footwell run into a folder.

    Returns the path of the root file, ready for `read_d3plot`.
    """
    m = footwell_model(model) if isinstance(model, str) else model
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    x, ids, elements = m._mesh
    files = write_d3plot(
        out / "d3plot",
        x,
        elements.values(),
        m.states(np.linspace(0.0, end_time, states)),
        title=f"crashmetrics toy footwell, {m.name} (not LS-DYNA output)",
        node_ids=ids,
        part_names=PART_NAMES,
        precision=precision,
        overwrite=overwrite,
    )
    return files[0]
