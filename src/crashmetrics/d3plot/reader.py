"""Read d3plot files: geometry, motion, element results, failure, energies."""

from __future__ import annotations

import datetime as dt
import re
from collections.abc import Iterable, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import NDArray

from crashmetrics.d3plot._database import Database
from crashmetrics.d3plot._geometry import (
    element_centres,
    from_stress,
    principal,
    shell_area,
)
from crashmetrics.d3plot._layout import DELETION_ORDER, KINDS, UnsupportedD3plot
from crashmetrics.d3plot.results import (
    D3Check,
    D3Elements,
    D3Part,
    ElementPeaks,
    FailedElements,
    PartPeak,
)
from crashmetrics.energy_check import GlobalEnergies, PartEnergies
from crashmetrics.loadpath import Selector, _num, _select
from crashmetrics.lsdyna_ascii import AsciiOutput

__all__ = ["BEAM_FORCES", "D3plot", "find_d3plot", "read_d3plot"]

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
Parts = Selector | Iterable[Selector] | None
Point = int | str
States = int | Iterable[int] | None

BEAM_FORCES = (
    "axial_force",
    "shear_s",
    "shear_t",
    "moment_s",
    "moment_t",
    "torsion",
)
"""Force and moment names of beams, in the order of the file (and of
binout's ``elout/beam``)."""

_LAYERS = ("mid", "inner", "outer")
_SURFACES = ("inner", "outer")
_STRESS_BASED = (
    "von_mises",
    "pressure",
    "triaxiality",
    "max_principal_stress",
    "min_principal_stress",
    "max_shear_stress",
)
_STRAIN_BASED = ("max_principal_strain", "min_principal_strain")
_NODAL = {
    "coordinates": "coordinates",
    "displacement": "coordinates",
    "velocity": "velocity",
    "acceleration": "acceleration",
}


# --- The database ------------------------------------------------------------


class D3plot:
    """The d3plot files of one run (see `read_d3plot`).

    States count from 0; ``-1`` is the last one. LS-PrePost counts from 1:
    its state 5 is state 4 here. Nodes, elements and parts are given by
    their IDs in the input deck; parts also by title pattern
    (``"*rail*"``). Values are in the units of the model. Nothing but the
    geometry is kept in memory: every call reads what it needs.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._db = db = Database(self.path)
        self._layout = layout = db.layout
        self.files: tuple[Path, ...] = db.family.files
        self.title: str = layout.title
        self.release: str = _release(layout.release)
        self.run_date: dt.datetime | None = layout.run_date
        self.precision: Literal["single", "double"] = (
            "single" if layout.word == 4 else "double"
        )
        self.notes: list[str] = db.notes
        self.time: FloatArray = np.array(db.times, dtype=float)
        if self._db.places:
            self._check_nodal_order()

    @property
    def n_states(self) -> int:
        """Number of output states."""
        return len(self._db.places)

    def __len__(self) -> int:
        return self.n_states

    def __repr__(self) -> str:
        return (
            f"D3plot({str(self.path)!r}: {self.n_states} states, "
            f"{self.n_nodes} nodes, {sum(self._layout.counts.values())} elements)"
        )

    def _state(self, state: int) -> int:
        n = self.n_states
        if not -n <= state < n:
            raise IndexError(
                f"State {state} does not exist: the run has {n} states (0 to {n - 1})."
                if n
                else "This d3plot has no states."
            )
        return int(state) % n

    def _state_list(self, states: States) -> list[int]:
        """States in order of time; None: all."""
        self._state(0)
        if states is None:
            return list(range(self.n_states))
        wanted = [states] if isinstance(states, (int, np.integer)) else states
        found = sorted({self._state(s) for s in wanted})
        if not found:
            raise ValueError("Give at least one state.")
        return found

    def nearest_state(self, time: float) -> int:
        """The state whose time is closest to ``time``."""
        self._state(0)
        return int(np.argmin(np.abs(self.time - time)))

    # Geometry ----------------------------------------------------------------

    @property
    def n_nodes(self) -> int:
        """Number of nodes."""
        return self._layout.n_nodes

    @property
    def kinds(self) -> tuple[str, ...]:
        """Element types in the model."""
        return tuple(k for k in KINDS if self._layout.counts[k])

    @cached_property
    def nodes(self) -> FloatArray:
        """Initial node coordinates, shape (nodes, 3)."""
        at = self._layout.geometry.coordinates
        return (
            self._db.family.read(0, at, 3 * self.n_nodes)
            .astype(np.float64)
            .reshape(-1, 3)
        )

    @cached_property
    def _connectivity(self) -> dict[str, tuple[IntArray, IntArray]]:
        """Type -> (rows of `nodes`, internal part number) per element."""
        g, n = self._layout.geometry, self._layout.counts
        out = {}
        for kind, at, words, used in (
            ("solid", g.solids, 9, 8),
            ("tshell", g.tshells, 9, 8),
            ("beam", g.beams, 6, 2),
            ("shell", g.shells, 5, 4),
        ):
            raw = self._db.family.read(0, at, words * n[kind], "i").reshape(-1, words)
            out[kind] = (
                raw[:, :used].astype(np.int64) - 1,
                raw[:, -1].astype(np.int64),
            )
        return out

    @cached_property
    def _beam_third_nodes(self) -> IntArray:
        """Row of the node that gives each beam's direction, -1 without one."""
        n = self._layout.counts["beam"]
        raw = self._db.family.read(0, self._layout.geometry.beams, 6 * n, "i")
        third = raw.reshape(-1, 6)[:, 2].astype(np.int64) - 1
        return np.where((third >= 0) & (third < self.n_nodes), third, -1)

    def _read_ids(self, start: int, count: int) -> IntArray:
        """User IDs from the numbering block (4- or 8-byte integers)."""
        layout = self._layout
        words = layout.id_words
        at = layout.geometry.ids + start * words
        raw = self._db.family.read(0, at, count * words, "i")
        if words == 2:
            raw = np.frombuffer(raw.tobytes(), np.dtype(f"{layout.order}i8"))
        return raw.astype(np.int64)

    @cached_property
    def _numbering(self) -> dict[str, IntArray]:
        """Entity -> user IDs in file order."""
        layout = self._layout
        sizes = [
            ("node", layout.n_nodes),
            ("solid", layout.counts["solid"]),
            ("beam", layout.counts["beam"]),
            ("shell", layout.counts["shell"]),
            ("tshell", layout.counts["tshell"]),
        ]
        n_parts = layout.n_parts
        if not layout.control["narbs"] or not layout.ids_readable:
            out = {k: np.arange(1, n + 1, dtype=np.int64) for k, n in sizes}
            out["part"] = np.arange(1, n_parts + 1, dtype=np.int64)
            return out
        at = 16 if int(self._read_ids(0, 1)[0]) < 0 else 10
        out = {}
        for name, n in sizes:
            out[name] = self._read_ids(at, n)
            at += n
        left = layout.control["narbs"] - at
        out["part"] = (
            self._read_ids(at, n_parts)
            if left >= n_parts
            else np.arange(1, n_parts + 1, dtype=np.int64)
        )
        return out

    @property
    def node_ids(self) -> IntArray:
        """Node IDs, in the order of `nodes`."""
        return self._numbering["node"]

    @cached_property
    def part_names(self) -> dict[int, str]:
        """Part ID -> title.

        Newer versions number the titles by the position of the part in the
        solver's internal order, older ones give the part IDs. The numbers
        tell which it is, and the version if both would fit.
        """
        ids = self._numbering["part"].tolist()
        numbers, titles = self._db.titles.numbers, self._db.titles.texts
        if not titles:
            return {}
        positions = all(1 <= n <= len(ids) for n in numbers)
        user = set(numbers) <= set(ids)
        if positions and user and _major_version(self._layout.release) < 12:
            positions = False
            if any(ids[n - 1] != n for n in numbers):
                self.notes.append(
                    "The numbers of the part titles could be part IDs or positions "
                    "in the model; they were read as IDs. Check a few titles."
                )
        if positions:
            numbers = [ids[n - 1] for n in numbers]
        elif not user:
            self.notes.append("The part titles do not match the part IDs: left out.")
            return {}
        return {n: t for n, t in zip(numbers, titles, strict=True) if t}

    @cached_property
    def parts(self) -> dict[int, D3Part]:
        """Part ID -> part, for every part with elements, in file order."""
        ids, names = self._numbering["part"], self.part_names
        counts = {
            kind: np.bincount(part, minlength=len(ids) + 1)
            for kind, (_, part) in self._connectivity.items()
            if len(part)
        }
        out = {}
        for i, pid in enumerate(ids.tolist(), 1):
            has = {k: int(c[i]) for k, c in counts.items() if c[i]}
            if has:
                out[pid] = D3Part(pid, names.get(pid, ""), i, has)
        return out

    def select_parts(self, parts: Parts) -> list[int]:
        """Part IDs from IDs and title patterns (None: all parts)."""
        if parts is None:
            return list(self.parts)
        return _select(list(self.parts), self.part_names, parts, "part")

    def _part_mask(self, parts: Parts) -> BoolArray:
        """Internal part number -> selected?"""
        mask = np.zeros(self._layout.n_parts + 1, dtype=bool)
        for pid in self.select_parts(parts):
            mask[self.parts[pid].index] = True
        return mask

    def _rows(self, kind: str, parts: Parts) -> IntArray:
        """Rows of the elements of a type in the given parts."""
        if kind not in KINDS:
            raise ValueError(f"Unknown element type {kind!r}; types: {list(KINDS)}.")
        part = self._connectivity[kind][1]
        if parts is None:
            return np.arange(len(part), dtype=np.int64)
        return cast(IntArray, np.flatnonzero(self._part_mask(parts)[part]))

    def elements(self, kind: str, parts: Parts = None) -> D3Elements:
        """The elements of a type (``"solid"``, ``"tshell"``, ``"beam"``,
        ``"shell"``), of all parts or of the given ones."""
        rows = self._rows(kind, parts)
        nodes, part = self._connectivity[kind]
        return D3Elements(
            kind,
            self._numbering[kind][rows],
            self._numbering["part"][part[rows] - 1],
            nodes[rows],
        )

    def element_rows(self, kind: str, ids: int | Sequence[int] | IntArray) -> IntArray:
        """Rows of elements given by ID, in the order given."""
        return _find(self._numbering[kind], ids, f"{kind} element")

    def node_rows(self, ids: int | Sequence[int] | IntArray) -> IntArray:
        """Rows of `nodes` for node IDs, in the order given."""
        return _find(self.node_ids, ids, "node")

    def part_nodes(self, parts: Parts = None) -> IntArray:
        """Rows of `nodes` that the elements of the parts use."""
        mask = self._part_mask(parts)
        used = [
            nodes[mask[part]].ravel()
            for nodes, part in self._connectivity.values()
            if len(part)
        ]
        return np.unique(np.concatenate(used)) if used else np.zeros(0, np.int64)

    # Nodes -------------------------------------------------------------------

    def _check_nodal_order(self) -> None:
        """Compare the first state with the geometry: where the coordinates
        are if temperatures are written too, and whether the file holds
        displacements in their place (IU 2, an option of newer versions)."""
        layout = self._layout
        self._displacements = layout.control["iu"] == 2
        if "coordinates" not in layout.nodal:
            return
        n = self.n_nodes
        rows = np.unique(np.linspace(0, n - 1, min(n, 5000)).astype(np.int64))
        x0 = self.nodes[rows]
        start = layout.nodal["coordinates"][0]
        x = self._db.block(0, start, 3, rows, range(3))
        if start != layout.nodal_start:
            other = self._db.block(0, layout.nodal_start, 3, rows, range(3))
            near = 0.0 * x0 if self._displacements else x0
            if np.mean(np.abs(other - near)) < np.mean(np.abs(x - near)):
                x, pos = other, layout.nodal_start
                for name in ("coordinates", "mass_scaling", "velocity", "acceleration"):
                    if name in layout.nodal:
                        width = layout.nodal[name][1]
                        layout.nodal[name] = (pos, width)
                        pos += width * n
                for name in ("temperature", "temperature_rate"):
                    layout.nodal.pop(name, None)
                self.notes.append(
                    "The coordinates stand in front of the temperatures, unlike "
                    "in the format description: temperatures are not given."
                )
        # A file whose flag says coordinates is not trusted blindly: at the
        # start a structure has its size, displacements are close to zero.
        size, before = (float(np.linalg.norm(np.std(a, axis=0))) for a in (x, x0))
        if self._displacements or size < 0.5 * before:
            self._displacements = True
            self.notes.append(
                "The states hold displacements instead of coordinates; both are "
                "given as usual."
            )

    def _node_selection(self, nodes: Any, parts: Parts) -> IntArray:
        if nodes is not None and parts is not None:
            raise ValueError("Give nodes or parts, not both.")
        if nodes is not None:
            return self.node_rows(nodes)
        if parts is not None:
            return self.part_nodes(parts)
        return np.arange(self.n_nodes, dtype=np.int64)

    def _nodal_values(self, quantity: str, state: int, rows: IntArray) -> FloatArray:
        stored = _NODAL.get(quantity, quantity)
        if stored not in self._layout.nodal:
            raise ValueError(
                f"This d3plot has no {quantity}; stored per node: "
                f"{', '.join(self._layout.nodal) or 'nothing'}."
            )
        start, width = self._layout.nodal[stored]
        if stored == "velocity" and "coordinates" not in self._layout.nodal:
            raise ValueError(
                "This is a thermal result without coordinates. The vector it has "
                "in the place of the velocities is not one, as far as the values "
                "show (probably the heat flux), so it is not given."
            )
        x = self._db.block(state, start, width, rows, range(width))
        if quantity == "displacement" and not self._displacements:
            x -= self.nodes[rows]
        elif quantity == "coordinates" and self._displacements:
            x += self.nodes[rows]
        return x

    def coordinates(
        self,
        state: int = -1,
        nodes: int | Sequence[int] | None = None,
        parts: Parts = None,
    ) -> FloatArray:
        """Node coordinates in one state, shape (n, 3).

        For all nodes (in the order of `node_ids`), for node IDs (in the order
        given) or for the nodes of parts (in the order of `part_nodes`).
        """
        rows = self._node_selection(nodes, parts)
        return self._nodal_values("coordinates", self._state(state), rows)

    def displacement(
        self,
        state: int = -1,
        nodes: int | Sequence[int] | None = None,
        parts: Parts = None,
    ) -> FloatArray:
        """Displacements from the initial position in the global system, shape
        (n, 3); nodes as in `coordinates`. They include the motion of the
        vehicle: see `intrusion_map` for what remains without it."""
        rows = self._node_selection(nodes, parts)
        return self._nodal_values("displacement", self._state(state), rows)

    def velocity(
        self,
        state: int = -1,
        nodes: int | Sequence[int] | None = None,
        parts: Parts = None,
    ) -> FloatArray:
        """Node velocities in one state, shape (n, 3); nodes as in
        `coordinates`."""
        rows = self._node_selection(nodes, parts)
        return self._nodal_values("velocity", self._state(state), rows)

    def acceleration(
        self,
        state: int = -1,
        nodes: int | Sequence[int] | None = None,
        parts: Parts = None,
    ) -> FloatArray:
        """Node accelerations in one state, shape (n, 3); nodes as in
        `coordinates`. Unfiltered values at the output times: for injury
        criteria and pulses use nodout or binout."""
        rows = self._node_selection(nodes, parts)
        return self._nodal_values("acceleration", self._state(state), rows)

    def temperature(
        self,
        state: int = -1,
        nodes: int | Sequence[int] | None = None,
        parts: Parts = None,
    ) -> FloatArray:
        """Node temperatures in one state, shape (n,), or (n, 3) for shell
        inner, middle and outer temperatures."""
        rows = self._node_selection(nodes, parts)
        x = self._nodal_values("temperature", self._state(state), rows)
        return x[:, :3] if x.shape[1] == 6 else x[:, 0]

    def node_history(
        self,
        nodes: int | Sequence[int],
        quantity: str = "coordinates",
    ) -> FloatArray:
        """A nodal quantity over all states, shape (states, nodes, 3), or
        (states, 3) for a single node ID.

        ``quantity``: ``"coordinates"``, ``"displacement"``, ``"velocity"`` or
        ``"acceleration"``. One node's coordinates are what
        `crashmetrics.intrusion` takes.
        """
        if quantity not in _NODAL:
            raise ValueError(f"quantity must be one of {list(_NODAL)}.")
        rows = self.node_rows(nodes)
        out = np.array(
            [self._nodal_values(quantity, s, rows) for s in range(self.n_states)]
        ).reshape(self.n_states, len(rows), 3)
        return out[:, 0] if isinstance(nodes, (int, np.integer)) else out

    def node_output(self, nodes: int | Sequence[int]) -> AsciiOutput:
        """Histories of nodes as `read_nodout` gives them: displacements,
        velocities, accelerations and coordinates at the d3plot times (far
        fewer than nodout has)."""
        rows = self.node_rows(nodes)
        data = {}
        for quantity, name in (
            ("displacement", "displacement"),
            ("velocity", "velocity"),
            ("acceleration", "acceleration"),
            ("coordinates", "coordinate"),
        ):
            if _NODAL[quantity] not in self._layout.nodal:
                continue
            x = np.array(
                [self._nodal_values(quantity, s, rows) for s in range(self.n_states)]
            ).reshape(self.n_states, len(rows), 3)
            for i, c in enumerate("xyz"):
                data[f"{c}_{name}"] = x[:, :, i]
        return AsciiOutput(
            "nodout",
            self.time.copy(),
            tuple(self.node_ids[rows].tolist()),
            data,
            title=self.title,
            version=self.release,
        )

    # Elements ----------------------------------------------------------------

    @cached_property
    def _shell_places(self) -> tuple[IntArray, BoolArray] | None:
        """Row of each shell in the shell data and whether it is there at all:
        rigid shells can be left out (DCOMP 2)."""
        types = self._layout.rigid_types
        if types is None or not self._layout.n_rigid_shells:
            return None
        part = self._connectivity["shell"][1]
        stored = types[part - 1] != 20
        rigid = len(stored) - int(stored.sum())
        if rigid != self._layout.n_rigid_shells:
            raise UnsupportedD3plot(
                f"{rigid} shells belong to rigid parts, but "
                f"{self._layout.n_rigid_shells} are left out of the states."
            )
        return np.cumsum(stored).astype(np.int64) - 1, stored

    def _element_data(
        self, kind: str, state: int, rows: IntArray, columns: Sequence[int]
    ) -> FloatArray:
        """Words of the elements in one state; NaN where none were written
        (rigid shells) and for deleted elements."""
        layout = self._layout.elements[kind]
        places = self._shell_places if kind == "shell" else None
        if places is None:
            out = self._db.block(state, layout.start, layout.width, rows, columns)
        else:
            row, stored = places
            here = stored[rows]
            out = np.full((len(rows), len(columns)), np.nan)
            out[here] = self._db.block(
                state, layout.start, layout.width, row[rows[here]], columns
            )
        if self._layout.deletion == 2:
            out[~self._alive(kind, state, rows)] = np.nan
        return out

    def _alive(self, kind: str, state: int, rows: IntArray) -> BoolArray:
        start = self._layout.deletion_start
        for other in DELETION_ORDER:
            if other == kind:
                break
            start += self._layout.counts[other]
        # Only zero means deleted: composite plies have their own numbers, so
        # the other values are not always the element's part.
        return cast(BoolArray, self._db.block(state, start, 1, rows, (0,))[:, 0] != 0)

    @property
    def has_failure(self) -> bool:
        """Does the file say which elements were deleted?"""
        return self._layout.deletion == 2

    def alive(self, kind: str, state: int = -1, parts: Parts = None) -> BoolArray:
        """False for elements deleted by the time of a state, in the order of
        `elements`."""
        self._need_failure()
        return self._alive(kind, self._state(state), self._rows(kind, parts))

    def _need_failure(self) -> None:
        if not self.has_failure:
            raise ValueError(
                "This d3plot has no table of deleted elements, so failed "
                "elements cannot be found in it."
            )

    @cached_property
    def _beam_points_known(self) -> bool:
        """Do the beam point values have the order found in a real file (axial
        stress, two shear stresses, plastic strain, axial strain)?

        The format description lists the axial stress third, and resultant
        beams write their end moments in these words. So it is checked in up
        to eight states: the mean axial stress must have the sign of the axial
        force, and the plastic strain must be one (not negative, below 10)."""
        layout = self._layout.elements["beam"]
        if not layout.points or not self.n_states:
            return False
        rows = np.arange(layout.count, dtype=np.int64)
        first = list(layout.starts)
        columns = [0, *first, *(s + 3 for s in first)]
        states = np.linspace(self.n_states - 1, 0, min(self.n_states, 8))
        agree: list[NDArray[np.bool_]] = []
        for state in np.unique(states.astype(int)):
            data = self._db.block(int(state), layout.start, layout.width, rows, columns)
            force = data[:, 0]
            strain = data[:, 1 + len(first) :]
            if np.any(strain < 0) or np.any(strain > 10):
                return False
            loaded = np.abs(force) > 0.05 * np.max(np.abs(force), initial=0.0)
            stress = data[loaded, 1 : 1 + len(first)].mean(axis=1)
            agree.append(np.sign(stress) == np.sign(force[loaded]))
        every = np.concatenate(agree)
        return not len(every) or bool(np.mean(every) > 0.9)

    def quantities(self, kind: str) -> list[str]:
        """Names that `values` and `peaks` take for an element type, from what
        this file holds."""
        layout = self._layout.elements[kind]
        if not layout.count or not layout.width:
            return []
        if kind == "beam":
            names = [*BEAM_FORCES, "shear_force", "bending_moment"]
            if layout.points and self._beam_points_known:
                names.append("plastic_strain")
            if layout.energy is not None:
                names.append("energy_density")
            return names
        names = []
        if layout.plastic:
            names.append("plastic_strain")
        if layout.stress:
            names += _STRESS_BASED
        if layout.surface_strain is not None or layout.point_strain is not None:
            names += _STRAIN_BASED
        if layout.thickness is not None:
            names += ["thickness", "thinning"]
        if layout.energy is not None:
            names.append("energy_density")
            if kind == "shell":
                names.append("energy")
        return names + [f"history_{i}" for i in range(1, layout.history + 1)]

    def _kind_for(self, quantity: str, kind: str | None) -> str:
        if kind is not None:
            if kind not in KINDS:
                raise ValueError(
                    f"Unknown element type {kind!r}; types: {list(KINDS)}."
                )
            if quantity not in self.quantities(kind):
                raise ValueError(
                    f"No {quantity!r} for {kind} elements in this file; stored: "
                    f"{', '.join(self.quantities(kind)) or 'nothing'}."
                )
            return kind
        found = [k for k in self.kinds if quantity in self.quantities(k)]
        if len(found) == 1:
            return found[0]
        if found:
            raise ValueError(
                f"{quantity!r} exists for {' and '.join(found)} elements: give kind."
            )
        raise ValueError(
            f"No {quantity!r} in this file; stored: "
            + "; ".join(
                f"{k}: {', '.join(self.quantities(k)) or 'nothing'}" for k in self.kinds
            )
            + "."
        )

    def _point_columns(self, kind: str, at: int, count: int = 1) -> list[int]:
        layout = self._layout.elements[kind]
        return [s + at + i for s in layout.starts for i in range(count)]

    def _tensor(
        self, kind: str, state: int, rows: IntArray, strain: bool
    ) -> FloatArray:
        """(elements, points or surfaces, 6)."""
        layout = self._layout.elements[kind]
        if not strain:
            columns = self._point_columns(kind, 0, 6)
        elif layout.point_strain is not None:
            columns = self._point_columns(kind, layout.point_strain, 6)
        else:
            assert layout.surface_strain is not None
            columns = list(range(layout.surface_strain, layout.surface_strain + 12))
        data = self._element_data(kind, state, rows, columns)
        return data.reshape(len(rows), -1, 6)

    @cached_property
    def _first_thickness(self) -> FloatArray:
        rows = np.arange(self._layout.counts["shell"], dtype=np.int64)
        at = self._layout.elements["shell"].thickness
        assert at is not None
        return self._element_data("shell", 0, rows, (at,))[:, 0]

    def _values(
        self, quantity: str, kind: str, state: int, rows: IntArray
    ) -> FloatArray:
        """(elements, points): one column for values of the whole element."""
        layout = self._layout.elements[kind]
        if quantity in _STRESS_BASED:
            return from_stress(quantity, self._tensor(kind, state, rows, False))
        if quantity in _STRAIN_BASED:
            p = principal(self._tensor(kind, state, rows, True))
            return cast(FloatArray, p[..., 2 if quantity.startswith("max") else 0])
        if kind == "beam" and quantity not in ("plastic_strain", "energy_density"):
            if quantity == "shear_force":
                v = self._element_data(kind, state, rows, (1, 2))
                return cast(FloatArray, np.hypot(v[:, :1], v[:, 1:]))
            if quantity == "bending_moment":
                v = self._element_data(kind, state, rows, (3, 4))
                return cast(FloatArray, np.hypot(v[:, :1], v[:, 1:]))
            return self._element_data(kind, state, rows, (BEAM_FORCES.index(quantity),))
        if quantity == "plastic_strain":
            at = 3 if kind == "beam" else layout.plastic_at
            return self._element_data(kind, state, rows, self._point_columns(kind, at))
        if quantity.startswith("history_"):
            at = layout.history_at + int(quantity[8:]) - 1
            return self._element_data(kind, state, rows, self._point_columns(kind, at))
        assert layout.thickness is not None or layout.energy is not None
        if quantity in ("thickness", "thinning"):
            assert layout.thickness is not None
            t = self._element_data(kind, state, rows, (layout.thickness,))
            if quantity == "thickness":
                return t
            t0 = self._first_thickness[rows][:, None]
            safe = np.where(t0 > 0, t0, np.nan)
            return cast(FloatArray, 100.0 * (1.0 - t / safe))
        assert layout.energy is not None
        density = self._element_data(kind, state, rows, (layout.energy,))
        if quantity == "energy_density":
            return density
        assert layout.thickness is not None
        t = self._element_data(kind, state, rows, (layout.thickness,))
        return cast(FloatArray, density * t * self._shell_areas(state, rows)[:, None])

    def _shell_areas(self, state: int | None, rows: IntArray) -> FloatArray:
        """Shell areas in a state (None: initial)."""
        nodes = self._connectivity["shell"][0][rows]
        used, inverse = np.unique(nodes, return_inverse=True)
        x = (
            self.nodes[used]
            if state is None
            else self._nodal_values("coordinates", state, used)
        )
        return shell_area(x[inverse.reshape(nodes.shape)])

    def _reduce(
        self, values: FloatArray, kind: str, point: Point, surfaces: bool
    ) -> FloatArray:
        """Values per point -> one per element."""
        n = values.shape[1]
        if point == "all":
            return values
        if n == 1:
            return cast(FloatArray, values[:, 0])
        if point == "max":
            return cast(FloatArray, np.max(values, axis=1))
        if point == "min":
            return cast(FloatArray, np.min(values, axis=1))
        if point == "mean":
            return cast(FloatArray, np.mean(values, axis=1))
        return cast(FloatArray, values[:, self._point_index(kind, point, surfaces, n)])

    def _point_index(self, kind: str, point: Point, surfaces: bool, n: int) -> int:
        if isinstance(point, (int, np.integer)):
            if not 1 <= point <= n:
                raise ValueError(f"point must be 1 to {n}, not {point}.")
            return int(point) - 1
        names = _SURFACES if surfaces else _LAYERS
        named = surfaces or (kind in ("shell", "tshell") and n == 3)
        if named and point in names:
            return names.index(str(point))
        if point in (*_LAYERS, *_SURFACES):
            raise ValueError(
                f"There is no {point!r} point: "
                + (
                    "strains are written for the inner and the outer surface."
                    if surfaces
                    else f"this file has {n} points per {kind} element, which are "
                    f"numbered 1 to {n} (only files with three layers have mid, "
                    "inner and outer)."
                )
            )
        raise ValueError(
            "point must be 'max', 'min', 'mean', 'all', a number or, for shells "
            f"with three layers, 'mid', 'inner' or 'outer', not {point!r}."
        )

    def _surfaces(self, quantity: str, kind: str) -> bool:
        return (
            quantity in _STRAIN_BASED
            and self._layout.elements[kind].surface_strain is not None
        )

    def values(
        self,
        quantity: str = "plastic_strain",
        kind: str | None = None,
        state: int = -1,
        parts: Parts = None,
        point: Point = "max",
    ) -> FloatArray:
        """One value per element in one state, in the order of `elements`.

        Parameters
        ----------
        quantity:
            One of `quantities`: ``"plastic_strain"``, ``"von_mises"``,
            ``"triaxiality"``, ``"max_principal_strain"``, ``"thickness"``,
            ``"thinning"`` (% of the thickness in the first state),
            ``"energy"`` (internal energy of a shell), ``"history_1"`` ...,
            and forces and moments for beams.
        kind:
            Element type; may be left out if only one type has the quantity.
        state:
            Output state, -1 for the last.
        parts:
            Part IDs and title patterns; default all.
        point:
            Which of the integration points written per element: ``"max"``
            (default), ``"min"``, ``"mean"``, ``"all"`` (one column each), a
            number from 1, or for shells with three layers ``"mid"``,
            ``"inner"`` or ``"outer"`` (outer: the side of the shell normal).
            Quantities such as the von Mises stress are computed at every
            point first. A run writes only some of the points it computes
            (``MAXINT``, ``NINTSLD``), so the highest value in the file can be
            below the highest in the element.

        Returns
        -------
        Array of shape (elements,), or (elements, points) for
        ``point="all"``. NaN for deleted elements and for rigid shells left
        out of the file.
        """
        kind = self._kind_for(quantity, kind)
        rows = self._rows(kind, parts)
        data = self._values(quantity, kind, self._state(state), rows)
        return self._reduce(data, kind, point, self._surfaces(quantity, kind))

    def plastic_strain(
        self,
        kind: str | None = None,
        state: int = -1,
        parts: Parts = None,
        point: Point = "max",
    ) -> FloatArray:
        """Effective plastic strain per element (see `values`). Some materials
        write another variable in its place; check your material's page."""
        return self.values("plastic_strain", kind, state, parts, point)

    def von_mises(
        self,
        kind: str | None = None,
        state: int = -1,
        parts: Parts = None,
        point: Point = "max",
    ) -> FloatArray:
        """Von Mises stress per element (see `values`)."""
        return self.values("von_mises", kind, state, parts, point)

    def _tensor_of(
        self, strain: bool, kind: str | None, state: int, parts: Parts, point: Point
    ) -> FloatArray:
        kind = self._kind_for(_STRAIN_BASED[0] if strain else "von_mises", kind)
        data = self._tensor(kind, self._state(state), self._rows(kind, parts), strain)
        n = data.shape[1]
        if point == "all":
            return data
        if point == "mean" or n == 1:
            return cast(FloatArray, data.mean(axis=1))
        if point in ("max", "min"):
            raise ValueError("A tensor has no maximum: use 'mean', 'all' or one point.")
        surfaces = strain and self._layout.elements[kind].surface_strain is not None
        return cast(FloatArray, data[:, self._point_index(kind, point, surfaces, n)])

    def stress(
        self,
        kind: str | None = None,
        state: int = -1,
        parts: Parts = None,
        point: Point = "mean",
    ) -> FloatArray:
        """Stress tensors in the global system, shape (elements, 6): x, y, z,
        xy, yz, zx. ``point`` as in `values` (no maximum); ``"all"`` gives
        (elements, points, 6). Runs with ``CMPFLG`` write them in the
        material's axes; stresses such as von Mises do not depend on it."""
        return self._tensor_of(False, kind, state, parts, point)

    def strain(
        self,
        kind: str | None = None,
        state: int = -1,
        parts: Parts = None,
        point: Point = "mean",
    ) -> FloatArray:
        """Strain tensors in the global system, shape (elements, 6): x, y, z,
        xy, yz, zx (tensor shear strains). Only if the run wrote them
        (``STRFLG``). Shells have them at the ``"inner"`` and ``"outer"``
        surface."""
        return self._tensor_of(True, kind, state, parts, point)

    def element_data(
        self, kind: str, state: int = -1, parts: Parts = None
    ) -> FloatArray:
        """All words of the elements in one state as they are in the file,
        shape (elements, words): for values this class has no name for."""
        rows = self._rows(kind, parts)
        width = self._layout.elements[kind].width
        return self._element_data(kind, self._state(state), rows, range(width))

    def element_history(
        self,
        ids: int | Sequence[int],
        quantity: str = "plastic_strain",
        kind: str | None = None,
        point: Point = "max",
    ) -> FloatArray:
        """A quantity of elements over all states, shape (states, elements),
        or (states,) for a single element ID; NaN once an element is gone."""
        if point == "all":
            raise ValueError("Choose one point, or max, min or mean.")
        kind = self._kind_for(quantity, kind)
        rows = self.element_rows(kind, ids)
        surfaces = self._surfaces(quantity, kind)
        out = np.array(
            [
                self._reduce(
                    self._values(quantity, kind, s, rows), kind, point, surfaces
                )
                for s in range(self.n_states)
            ]
        ).reshape(self.n_states, len(rows))
        return out[:, 0] if isinstance(ids, (int, np.integer)) else out

    # Whole runs --------------------------------------------------------------

    @cached_property
    def _flagged(self) -> BoolArray:
        """Internal part number -> no plastic strain in its place? Composite
        materials write failure flags there: 1 for intact in some points of
        every element at the start (0 and -1 in others), in the file seen."""
        n = self._layout.n_parts + 1
        found = np.zeros(n, dtype=bool)
        for kind in self.kinds:
            if "plastic_strain" not in self.quantities(kind):
                continue
            part = self._connectivity[kind][1]
            v = self.values("plastic_strain", kind, 0, point="max")
            other = np.bincount(part, v != 1.0, minlength=n)
            found |= (np.bincount(part, minlength=n) > 0) & (other == 0)
        if found.any():
            ids = self._numbering["part"][np.flatnonzero(found) - 1].tolist()
            shown = ", ".join(str(i) for i in ids[:8])
            more = f" and {len(ids) - 8} more" if len(ids) > 8 else ""
            self.notes.append(
                f"Part {shown}{more}: the place of the plastic strain holds 1 in "
                "every element at the start, as composite materials write it (1: "
                "intact). Left out of plastic strain peaks and hot spots."
            )
        return found

    def peaks(
        self,
        quantity: str = "plastic_strain",
        parts: Parts = None,
        kinds: str | Sequence[str] | None = None,
        point: Point = "max",
        states: States = None,
    ) -> ElementPeaks:
        """Highest value of every element over the run.

        An element that fails keeps the highest value it had while it was
        there. Every state is read once; ``states`` limits that (for
        example ``-1``, which misses what failed before). ``kinds``:
        element types, default all that have the quantity. Parts of
        composite materials have a failure flag in the place of the plastic
        strain: their plastic strain is NaN here (see `notes`).
        """
        if point == "all":
            raise ValueError("Choose one point, or max, min or mean.")
        if quantity in ("min_principal_stress", "min_principal_strain"):
            raise ValueError(
                "peaks keeps the highest value of every element, for "
                f"{quantity} the least compressive one. For the lowest use "
                f"values({quantity!r}, state=..., point='min')."
            )
        wanted = [kinds] if isinstance(kinds, str) else kinds
        if wanted is None:
            wanted = [k for k in self.kinds if quantity in self.quantities(k)]
            if not wanted:
                self._kind_for(quantity, None)
        chosen = [self._kind_for(quantity, k) for k in wanted]
        at = self._state_list(states)
        pieces = []
        for kind in chosen:
            rows = self._rows(kind, parts)
            best = np.full(len(rows), -np.inf)
            when = np.zeros(len(rows), dtype=np.int64)
            surfaces = self._surfaces(quantity, kind)
            for s in at:
                v = self._reduce(
                    self._values(quantity, kind, s, rows), kind, point, surfaces
                )
                with np.errstate(invalid="ignore"):
                    higher = v > best
                best[higher] = v[higher]
                when[higher] = s
            best[np.isneginf(best)] = np.nan
            e = self._connectivity[kind][1][rows]
            if quantity == "plastic_strain":
                best[self._flagged[e]] = np.nan
            pieces.append(
                (
                    np.full(len(rows), KINDS.index(kind), dtype=np.int8),
                    self._numbering[kind][rows],
                    self._numbering["part"][e - 1],
                    best,
                    self.time[when],
                    when,
                )
            )
        code, ids, part_ids, value, time, state = (
            np.concatenate(c) for c in zip(*pieces, strict=True)
        )
        return ElementPeaks(
            quantity, code, ids, part_ids, value, time, state, self.part_names
        )

    def max_plastic_strain(
        self,
        by: Literal["part", "element"] = "part",
        parts: Parts = None,
        point: Point = "max",
    ) -> list[PartPeak] | ElementPeaks:
        """Highest plastic strain over the run: the worst element of each part
        (``by="part"``, highest first), or every element (as `peaks`)."""
        if by not in ("part", "element"):
            raise ValueError("by must be 'part' or 'element'.")
        peaks = self.peaks("plastic_strain", parts, point=point)
        return peaks.by_part() if by == "part" else peaks

    def failed_elements(self, parts: Parts = None) -> FailedElements:
        """Elements deleted by the end of the run: which, in which part, and
        between which output times."""
        self._need_failure()
        self._state(0)
        pieces = []
        totals: dict[int, int] = {}
        for kind in self.kinds:
            rows = self._rows(kind, parts)
            if not len(rows):
                continue
            part_ids = self._numbering["part"][self._connectivity[kind][1][rows] - 1]
            for pid, n in zip(*np.unique(part_ids, return_counts=True), strict=True):
                totals[int(pid)] = totals.get(int(pid), 0) + int(n)
            last_alive = np.full(len(rows), -1, dtype=np.int64)
            for s in range(self.n_states):
                last_alive[self._alive(kind, s, rows)] = s
            gone = np.flatnonzero(last_alive < self.n_states - 1)
            last = last_alive[gone]
            pieces.append(
                (
                    np.full(len(gone), KINDS.index(kind), dtype=np.int8),
                    self._numbering[kind][rows[gone]],
                    part_ids[gone],
                    self.time[last + 1],
                    np.where(last >= 0, self.time[np.maximum(last, 0)], np.nan),
                )
            )
        if not pieces:
            empty = np.zeros(0)
            ids = np.zeros(0, dtype=np.int64)
            return FailedElements(
                np.zeros(0, dtype=np.int8), ids, ids, empty, empty, totals
            )
        code, element_ids, of_part, time, before = (
            np.concatenate(c) for c in zip(*pieces, strict=True)
        )
        k = np.argsort(time, kind="stable")
        return FailedElements(
            code[k],
            element_ids[k],
            of_part[k],
            time[k],
            before[k],
            totals,
            self.part_names,
        )

    @cached_property
    def _globals(self) -> FloatArray:
        n = self._layout.control["nglbv"]
        return np.array(
            [
                self._db.family.read(f, p + self._layout.global_start, n)
                for f, p in self._db.places
            ],
            dtype=np.float64,
        ).reshape(self.n_states, n)

    def _part_globals(self) -> FloatArray:
        """(states, 7, parts): internal and kinetic energy, x, y, z velocity,
        mass, hourglass energy, in internal part order."""
        n = self._layout.n_parts
        if self._layout.control["nglbv"] < 6 + 7 * n or not n:
            raise ValueError("This d3plot has no energies per part.")
        g = self._globals[:, 6 : 6 + 7 * n]
        v = g[:, 2 * n : 5 * n].reshape(-1, n, 3)
        blocks = [g[:, :n], g[:, n : 2 * n], v[..., 0], v[..., 1], v[..., 2]]
        blocks += [g[:, 5 * n : 6 * n], g[:, 6 * n : 7 * n]]
        return np.stack(blocks, axis=1)

    def part_energies(self) -> PartEnergies:
        """Internal, kinetic and hourglass energy of every part at the output
        times, as `read_matsum` gives them (which has more times). ``extra``
        has the masses (``"mass"``) and the mean velocities
        (``"x_rbvelocity"`` ..., the names of binout's matsum).
        ``crashmetrics.loadpath.CrashRun(name, d3.part_energies())`` takes
        them for runs without matsum."""
        g = self._part_globals()
        has = [self.parts.get(int(i)) is not None for i in self._numbering["part"]]
        return PartEnergies(
            self.time.copy(),
            self._numbering["part"][has],
            g[:, 0, has],
            g[:, 1, has],
            g[:, 6, has],
            part_names={p.part_id: p.name for p in self.parts.values() if p.name},
            extra={
                "mass": g[:, 5, has],
                **{f"{c}_rbvelocity": g[:, 2 + i, has] for i, c in enumerate("xyz")},
            },
        )

    def global_energies(self) -> GlobalEnergies:
        """Kinetic and internal energy of the model at the output times.

        For energy checks use glstat: the total that d3plot stores is only
        the sum of these two, without sliding, hourglass or external work,
        so it is not given.
        """
        if self._layout.control["nglbv"] < 3:
            raise ValueError("This d3plot has no global energies.")
        g = self._globals
        return GlobalEnergies(self.time.copy(), g[:, 0], g[:, 1])

    # Checks and summary ------------------------------------------------------

    def verify(self) -> list[D3Check]:
        """Check the reading against the file itself.

        The layout of a d3plot depends on the run's output options. These
        checks use quantities the file holds twice, so they show whether your
        file was read correctly:

        - the coordinates of the first state against the geometry;
        - the parts' internal energies against the model's;
        - the energy density of the shells times their volume, summed per
          part, against the part's energy (this needs the right positions
          of the element data, thickness, nodes and part numbers);
        - the deletion table: only whole numbers.
        """
        out = []
        self._state(0)
        layout = self._layout
        if "coordinates" in layout.nodal:
            d = np.linalg.norm(self.displacement(0), axis=1)
            size = float(np.max(np.ptp(self.nodes, axis=0), initial=0.0)) or 1.0
            moved = float(np.max(d, initial=0.0))
            detail = f"largest difference {_num(moved)} at time {self.time[0]:.4g}"
            if moved > 1e-4 * size:
                detail += " (deformed or moved before the first state)"
            out.append(
                D3Check(
                    "first state against the geometry",
                    float(np.median(d)) < 0.1 * size or self.time[0] > 0,
                    detail,
                )
            )
        try:
            internal = self._part_globals()[:, 0]
        except ValueError:
            pass
        else:
            total, parts = self._globals[:, 1], np.nansum(internal, axis=1)
            scale = float(np.max(np.abs(self._globals[:, :2]), initial=0.0)) or 1.0
            share = float(np.max(np.abs(total - parts), initial=0.0)) / scale
            out.append(
                D3Check(
                    "internal energy: parts against model",
                    share < 0.1,  # a misreading is far off
                    f"largest difference {100 * share:.2g} % of the peak energy",
                )
            )
            if "energy" in self.quantities("shell"):
                out.append(self._check_shell_energy(internal[-1]))
        if layout.deletion == 2:
            n = sum(layout.counts.values())
            file, pos = self._db.places[-1]
            table = self._db.family.read(file, pos + layout.deletion_start, n)
            with np.errstate(invalid="ignore"):
                ok = bool(np.all((table >= 0) & (table == np.floor(table))))
            out.append(
                D3Check(
                    "table of deleted elements",
                    ok,
                    f"{int((table == 0).sum())} of {n} elements deleted at the end",
                )
            )
        return out

    def _check_shell_energy(self, internal: FloatArray) -> D3Check:
        """Part by part, for the parts made of shells only."""
        rows = np.arange(self._layout.counts["shell"], dtype=np.int64)
        part = self._connectivity["shell"][1]
        e = np.nan_to_num(
            self._values("energy", "shell", self.n_states - 1, rows)[:, 0]
        )
        summed = np.bincount(part, e, minlength=self._layout.n_parts + 1)[1:]
        only = np.array(
            [
                (p := self.parts.get(int(i))) is not None
                and set(p.elements) == {"shell"}
                for i in self._numbering["part"]
            ]
        )
        most = float(np.max(internal, initial=1e-300))
        big = only & (internal > 0.01 * most)
        name = "shell energy: elements against part"
        if not big.any():
            return D3Check(name, True, "no shell part with internal energy yet")
        median = float(np.median(np.abs(summed[big] / internal[big] - 1.0)))
        detail = (
            f"median difference {100 * median:.2g} % over {_count(big.sum(), 'part')}"
        )
        if median >= 0.05:
            flat = self._values("energy_density", "shell", self.n_states - 1, rows)[
                :, 0
            ]
            flat = np.nan_to_num(flat) * self._shell_areas(self.n_states - 1, rows)
            summed = np.bincount(part, flat, minlength=self._layout.n_parts + 1)[1:]
            if float(np.median(np.abs(summed[big] / internal[big] - 1.0))) < 0.05:
                return D3Check(
                    name,
                    True,
                    "2D elements: their energy is per unit of depth, so divide "
                    "'energy' by the thickness",
                )
        return D3Check(name, median < 0.05, detail)

    @property
    def contents(self) -> list[str]:
        """What the states hold, in words."""
        layout = self._layout
        names = {
            "temperature": "temperatures",
            "coordinates": "coordinates",
            "mass_scaling": "mass scaling per node",
            "velocity": "velocities",
            "acceleration": "accelerations",
            "residual_force": "residual forces",
        }
        thermal = "coordinates" not in layout.nodal
        out = [
            v
            for k, v in names.items()
            if k in layout.nodal and not (thermal and k == "velocity")
        ]
        for kind in self.kinds:
            e = layout.elements[kind]
            items = ["forces and moments"] if kind == "beam" and e.width else []
            values = self.quantities(kind)
            what = [
                text
                for key, text in (
                    ("von_mises", "stress"),
                    ("plastic_strain", "plastic strain"),
                )
                if key in values
            ]
            if what:
                items.append(f"{' and '.join(what)} at {_count(e.points, 'point')}")
            if e.history:
                items.append(_count(e.history, "history variable"))
            if e.surface_strain is not None or e.point_strain is not None:
                items.append("strain tensor")
            if e.thickness is not None:
                items.append("thickness")
            if items:
                out.append(f"{kind}: {', '.join(items)}")
        out.append("deleted elements" if self.has_failure else "no deletion table")
        return out

    def summary(self, parts: int | None = 12) -> str:
        """Short text description: run, size, contents, largest parts, notes."""
        when = f", {self.run_date:%Y-%m-%d}" if self.run_date else ""
        lines = [
            f"{self.path.name}: {self.title or '(no title)'}",
            f"  {f'LS-DYNA {self.release}' if self.release else 'no version'}, "
            f"{self.precision} precision{when}, {_count(len(self.files), 'file')}",
        ]
        if self.n_states:
            lines.append(
                f"  {_count(self.n_states, 'state')}, time {self.time[0]:.6g} to "
                f"{self.time[-1]:.6g}"
            )
        else:
            lines.append("  no states")
        counts = [_count(self._layout.counts[k], k) for k in self.kinds]
        if self._layout.control["nmsph"]:
            counts.append(f"{self._layout.control['nmsph']} SPH particles (not read)")
        lines.append(f"  {self.n_nodes} nodes, {', '.join(counts) or 'no elements'}")
        lines.append(f"  stored: {'; '.join(self.contents)}")
        rows = sorted(self.parts.values(), key=lambda p: -p.count)
        shown = rows[:parts] if parts is not None else rows
        for p in shown:
            what = ", ".join(_count(n, k) for k, n in p.elements.items())
            lines.append(f"  part {p.part_id}: {p.name or '(no title)'}, {what}")
        if len(rows) > len(shown):
            lines.append(f"  ... {len(rows)} parts in total")
        lines += [f"  note: {n}" for n in self.notes]
        return "\n".join(lines)

    # For the analyses --------------------------------------------------------

    def _centres(self, kind: str, rows: IntArray) -> FloatArray:
        """Initial centres of elements."""
        return element_centres(self.nodes, self._connectivity[kind][0][rows])


# --- Helpers -----------------------------------------------------------------


def _count(n: Any, what: str) -> str:
    """``3 shells``, ``1 shell``."""
    return f"{int(n)} {what}" + ("" if int(n) == 1 else "s")


def _find(known: IntArray, ids: Any, what: str) -> IntArray:
    """Rows of ``ids`` in ``known``, in the order given."""
    wanted = np.atleast_1d(np.asarray(ids, dtype=np.int64))
    order = None
    if np.any(np.diff(known) < 0):
        order = np.argsort(known, kind="stable")
        known = known[order]
    at = np.minimum(np.searchsorted(known, wanted), max(len(known) - 1, 0))
    absent = wanted[known[at] != wanted] if len(known) else wanted
    if len(absent):
        shown = ", ".join(str(i) for i in absent[:10].tolist())
        more = " ..." if len(absent) > 10 else ""
        raise KeyError(f"No {what} {shown}{more} in this d3plot.")
    return cast(IntArray, at if order is None else order[at])


def _major_version(release: str) -> int:
    """``" R14"`` -> 14, ``"R931"`` (R9.3.1) -> 9, ``"R100"`` (R10.0) -> 10;
    development versions count as new."""
    text = release.strip().upper()
    if text.startswith("DEV"):
        return 99
    digits = re.sub(r"\D", "", text)
    if not digits:
        return 0
    if len(digits) >= 3:
        # R712, R931: one digit; R100, R110: two.
        return int(digits[:2]) if digits[0] == "1" else int(digits[0])
    return int(digits)


def _release(release: str) -> str:
    """The release as it is usually written: ``"R931"`` -> ``"R9.3.1"``."""
    text = release.strip()
    digits = re.fullmatch(r"R(\d{3})", text)
    if digits:
        d = digits[1]
        return f"R{d[:2]}.{d[2]}" if d[0] == "1" else f"R{d[0]}.{d[1]}.{d[2]}"
    return text


_PACKED = re.compile(r"d3plot.*\.(fz|gz|bz2|xz|zst|zip|7z)\d*$", re.I)


def find_d3plot(folder: str | Path) -> list[Path]:
    """The d3plot root files of a run folder: ``d3plot``, also with a job
    prefix (``run1.d3plot``), and the later meshes of an adaptive run
    (``d3plotaa``, ``d3plotab`` ...), in name order."""
    pattern = re.compile(r"(^|.*\.)d3plot([a-z]{2})?$", re.I)
    return sorted(
        p for p in Path(folder).iterdir() if p.is_file() and pattern.match(p.name)
    )


def read_d3plot(path: str | Path) -> D3plot:
    """Open a run's d3plot files.

    Parameters
    ----------
    path:
        The root file (``run/d3plot``; its numbered files ``d3plot01`` ...
        are found beside it), or a run folder with one root file.

    Returns
    -------
    D3plot
        ``print(d3.summary())`` lists what is in it, ``d3.notes`` what was
        unusual (missing or incomplete files, restarts), and ``d3.verify()``
        checks the reading against the file itself.

    Raises
    ------
    UnsupportedD3plot
        Compressed or HDF5 files, other databases, and outputs this reader
        does not know. It does not guess.
    """
    p = Path(path)
    if p.is_dir():
        roots = find_d3plot(p)
        if not roots:
            packed = [f.name for f in p.iterdir() if _PACKED.search(f.name)]
            hint = f" Unpack {min(packed)} first." if packed else ""
            raise FileNotFoundError(f"No d3plot file in {p}.{hint}")
        if len(roots) > 1:
            raise ValueError(
                f"{p} has several d3plot root files "
                f"({', '.join(r.name for r in roots[:6])}): give one of them. In "
                "an adaptive run each holds the results of one mesh."
            )
        p = roots[0]
    if not p.is_file():
        raise FileNotFoundError(f"{p} does not exist.")
    stem = re.sub(r"\d{2,}$", "", p.name)
    if stem and stem != p.name and p.with_name(stem).is_file():
        raise ValueError(f"{p.name} holds states of {stem}: give {p.with_name(stem)}.")
    return D3plot(p)


def as_d3plot(run: D3plot | str | Path) -> D3plot:
    """A path or an open d3plot -> an open d3plot."""
    return run if isinstance(run, D3plot) else read_d3plot(run)
