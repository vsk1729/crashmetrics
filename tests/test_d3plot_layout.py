"""d3plot layouts put together word by word from the format description, for
what no licensed public file shows. The builder here shares no code with the
package's reader or writer.

Every number written is different, so a value read from a wrong place never
equals the expected one."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pytest

from crashmetrics.d3plot import UnsupportedD3plot, read_d3plot
from crashmetrics.d3plot._layout import _text

N = 18
SOLIDS, SHELLS, BEAMS, THICK = 4, 5, 2, 2
MARK = -999999.0


def _mesh():
    x = np.array([(i * 10.0 + 5, j * 10.0 + 7, k * 5.0 + 3)
                  for i in range(3) for j in range(3) for k in range(2)])

    def n(i, j, k):
        return i * 6 + j * 2 + k + 1

    quads = [(i, j) for i in range(2) for j in range(2)]
    ring = [(0, 0), (1, 0), (1, 1), (0, 1)]
    solids = [[n(i + a, j + b, k) for k in (0, 1) for a, b in ring] for i, j in quads]
    shells = [[n(i + a, j + b, 1) for a, b in ring] for i, j in quads]
    shells.append([n(0, 0, 0), n(1, 0, 0), n(1, 1, 0), n(1, 1, 0)])
    beams = [[n(0, 0, 1), n(0, 1, 1)], [n(2, 0, 1), n(2, 1, 1)]]
    return x, np.array(solids), np.array(shells), np.array(beams)


X, IX8, IX4, IX2 = _mesh()
SOLID_PART = np.array([1, 1, 1, 1])
SHELL_PART = np.array([2, 2, 3, 3, 2])          # internal part 3 can be rigid
BEAM_PART = np.array([4, 4])
THICK_PART = np.array([5, 5])
USER_PARTS = np.array([10, 20, 30, 40, 50])
IDS = {
    "node": np.arange(N) * 3 + 101,
    "solid": np.array([501, 502, 503, 504]),
    "beam": np.array([601, 602]),
    "shell": np.array([704, 703, 702, 701, 799]),
    "tshell": np.array([801, 802]),
}


@dataclass
class Spec:
    """One file. The defaults are the most common layout."""

    word: int = 4
    order: str = "<"
    release: str = " R13"
    times: tuple[float, ...] = (0.0, 5.0, 10.0)
    points: int = 3
    neips: int = 0
    neiph: int = 0
    strain: bool = False
    plastic_tensor: bool = False
    thermal_tensor: bool = False
    stress_flags: tuple[int, int] = (1000, 1000)
    resultants: bool = True
    thickness: bool = True
    in_plane: bool = False
    solid_points: int = 1
    beam_points: int = 0
    neipb: int = 0
    beam_energy: int = 0
    """Its position among the words of a beam, from 1."""
    thick: bool = False
    deletion: int = 2
    velocity: bool = True
    acceleration: bool = True
    rigid: bool = False
    temperature: int = 0
    degrees: float = 300.0
    rate: bool = False
    mass_scaling: bool = False
    residual: bool = False
    penetration: int = 0
    contact_energy: bool = False
    kinetic_energy: bool = False
    nt3d: int = 0
    ale: int = 0
    sph: int = 0
    bags: int = 0
    bag_version: int = 3
    road: int = 0
    ten_nodes: bool = False
    wide_ids: bool = False
    no_ids: bool = False
    title_numbers: tuple[int, ...] | None = None
    user_parts: tuple[int, ...] | None = None
    titles: bool = True
    states_in_root: bool = False
    displacements: bool = False
    iu: int = 1
    moved: int = 0
    """Displacement before the first state (the states before it are gone)."""
    coordinates_first: bool = False
    other_solver: int = 0
    dead: dict[tuple[str, int], int] = field(default_factory=lambda: {("shell", 1): 2})
    """(type, element) -> state from which it is deleted."""
    control: dict[int, int] = field(default_factory=dict)
    extra: dict[int, int] = field(default_factory=dict)


class Built:
    """Writes a `Spec` and keeps what must be read back."""

    def __init__(self, folder, spec: Spec) -> None:
        self.spec = s = spec
        self.real = np.dtype(f"{s.order}f{s.word}")
        self.whole = np.dtype(f"{s.order}i{s.word}")
        self.counts = {"solid": SOLIDS, "tshell": THICK if s.thick else 0,
                       "beam": BEAMS, "shell": SHELLS}
        self.n_parts = 5 if s.thick else 4
        self.per_point = 6 * (s.stress_flags[0] == 1000) + (s.stress_flags[1] == 1000)
        self.tensors = 6 * (s.strain + s.plastic_tensor + s.thermal_tensor)
        solid_flags = 6 * (s.stress_flags[0] >= 999) + (s.stress_flags[1] >= 999)
        self.widths = {
            "solid": s.solid_points * (solid_flags + s.neiph + self.tensors),
            "tshell": s.points * (self.per_point + s.neips) + 12 * s.strain,
            "beam": 6 + (s.beam_energy > 0) + 5 * s.beam_points
            + s.neipb * (3 + s.beam_points if s.beam_points or s.neipb else 0),
            "shell": s.points * (self.per_point + s.neips) + 8 * s.resultants
            + 4 * s.thickness + 12 * s.strain + 18 * s.plastic_tensor
            + 6 * s.thermal_tensor,
        }
        self.states = [self._state(k) for k in range(len(s.times))]
        self.root = folder / "d3plot"
        geometry = self._geometry()
        data = b"".join(a.tobytes() for a in self.states)
        end = np.array([MARK], self.real).tobytes()
        if s.states_in_root:
            self._write(self.root, geometry + data + end)
        else:
            self._write(self.root, geometry)
            self._write(folder / "d3plot01", data + end)

    def _write(self, path, raw: bytes) -> None:
        block = 512 * self.spec.word
        path.write_bytes(raw + b"\0" * (-len(raw) % block))

    # What is in a state ---------------------------------------------------------
    def value(self, kind: str, state: int) -> np.ndarray:
        """All words of the elements: every one different."""
        n, w = self.counts[kind], self.widths[kind]
        base = {"solid": 1.0, "tshell": 2.0, "beam": 3.0, "shell": 4.0}[kind]
        a = np.arange(n)[:, None] * 0.05 + np.arange(w)[None, :] * 0.0004
        return base + 0.3 * state + a

    def coordinates(self, state: int) -> np.ndarray:
        state += self.spec.moved
        return X + np.array([0.5, -0.25, 0.125]) * state + X[:, ::-1] * 0.001 * state

    def nodal(self, name: str, state: int, width: int) -> np.ndarray:
        base = {"temperature": self.spec.degrees, "rate": 40.0, "mass": 0.5,
                "velocity": -20.0, "acceleration": 900.0, "residual": 70.0,
                "penetration": 0.01, "energy": 0.2, "kinetic": 0.6}[name]
        a = np.arange(N * width).reshape(N, width) * 1e-3
        return base * (1.0 + 0.1 * state) + a

    def alive(self, kind: str, state: int) -> np.ndarray:
        on = np.ones(self.counts[kind], dtype=bool)
        for (k, e), first in self.spec.dead.items():
            if k == kind and state >= first:
                on[e] = False
        return on

    def energies(self, state: int) -> np.ndarray:
        """(7, parts) as in the file: IE, KE, 3 x velocity, mass, hourglass."""
        n = self.n_parts
        return 10.0 * (state + 1) + np.arange(7 * n) * 0.25

    def _state(self, k: int) -> np.ndarray:
        s = self.spec
        x = self.coordinates(k)
        moves = [(x - X if s.displacements else x).ravel()]
        if s.mass_scaling:
            moves.append(self.nodal("mass", k, 1).ravel())
        if s.velocity:
            moves.append(self.nodal("velocity", k, 3).ravel())
        if s.acceleration:
            moves.append(self.nodal("acceleration", k, 3).ravel())
        heat = []
        if s.temperature:
            width = {1: 1, 2: 4, 3: 6}[s.temperature]
            heat.append(self.nodal("temperature", k, width).ravel())
        if s.rate:
            heat.append(self.nodal("rate", k, 1).ravel())
        parts = self.energies(k)
        out = [np.array([s.times[k]]), np.array([1.0, parts[: self.n_parts].sum(), 0,
                                                 0, 0, 0]), parts]
        out += moves + heat if s.coordinates_first else heat + moves
        if s.residual:
            out.append(self.nodal("residual", k, 6).ravel())
        if s.penetration:
            out.append(self.nodal("penetration", k, 3 * s.penetration).ravel())
        if s.contact_energy:
            out.append(self.nodal("energy", k, 1).ravel())
        if s.kinetic_energy:
            out.append(self.nodal("kinetic", k, 1).ravel())
        out.append(np.full(s.nt3d * SOLIDS, 7.5))
        for kind in ("solid", "tshell", "beam", "shell"):
            v = np.where(self.alive(kind, k)[:, None], self.value(kind, k), 0.0)
            if kind == "shell" and s.rigid:
                v = v[SHELL_PART != 3]
            out.append(v.ravel())
        if s.deletion == 2:
            for kind, part in (("solid", SOLID_PART), ("tshell", THICK_PART),
                               ("shell", SHELL_PART), ("beam", BEAM_PART)):
                if self.counts[kind]:
                    out.append(np.where(self.alive(kind, k), part, 0))
        elif s.deletion == 1:
            out.append(np.ones(N))
        if s.sph:
            # material, then what the flags 1, 1, 6, 1, 1, 1, 1, 6, 1, 3 say
            out.append(np.full(s.sph * 23, 6.0))
        if s.bags:
            out.append(np.full(s.bags * 2 + 11 * 14, 0.75))
        if s.road:
            out.append(np.full(6 * s.road, 0.35))
        out.append(np.full(s.other_solver, 0.123))
        return np.concatenate(out).astype(self.real)

    # Geometry -------------------------------------------------------------------
    def _control(self) -> np.ndarray:
        s = self.spec
        c = np.zeros(64, self.whole)
        c[:10] = np.frombuffer(b"built by hand".ljust(10 * s.word), self.whole)
        c[13] = np.frombuffer(s.release.encode().ljust(s.word), self.whole)[0]
        materials = {"solid": 1, "beam": 1, "shell": 2, "tshell": int(s.thick)}
        digits = (s.rate + 10 * s.residual + 100 * s.plastic_tensor
                  + 1000 * s.thermal_tensor)
        if digits >= 100:
            digits += 10000 * s.strain
        solid_width = self.widths["solid"]
        words = {
            10: 1_700_000_000, 11: 1, 12: 971000000,
            15: (5 if s.rigid else 4) + (2 if s.road else 0),
            16: N, 17: 6, 18: 6 + 7 * self.n_parts,
            19: s.temperature + 10 * s.mass_scaling, 20: s.iu, 21: int(s.velocity),
            22: int(s.acceleration), 23: -SOLIDS if s.ten_nodes else SOLIDS,
            24: materials["solid"], 25: -2 if s.in_plane else 2, 27: solid_width,
            28: BEAMS, 29: materials["beam"], 30: self.widths["beam"], 31: SHELLS,
            32: materials["shell"], 33: self.widths["shell"],
            34: s.neiph + self.tensors, 35: s.neips,
            36: {0: s.points, 1: -s.points, 2: -10000 - s.points}[s.deletion],
            37: s.sph, 40: self.counts["tshell"], 41: materials["tshell"],
            42: self.widths["tshell"] if s.thick else 0,
            43: s.stress_flags[0], 44: s.stress_flags[1],
            45: 1000 if s.resultants else 999, 46: 1000 if s.thickness else 999,
            47: s.ale, 48: 67108864 if s.other_solver else 0,
            49: 1 if s.other_solver else 0, 51: self.n_parts,
            54: s.bags + 1000 * s.bag_version if s.bags else 0, 56: digits,
        }
        more = {65: s.nt3d, 67: s.neipb, 78: s.penetration,
                79: int(s.contact_energy), 80: s.beam_energy,
                81: int(s.kinetic_energy), **s.extra}
        count = 0 if s.no_ids else self._ids().size
        if s.wide_ids:
            count = count // 2
            words[11] = 1001
        words[39] = count
        has_more = any(more.values())
        words[57] = 64 if has_more else 0
        for i, v in {**words, **s.control}.items():
            c[i] = v
        if not has_more:
            return c
        e = np.zeros(64, self.whole)
        for i, v in more.items():
            e[i - 64] = v
        return np.concatenate([c, e])

    def _ids(self) -> np.ndarray:
        s = self.spec
        n = self.counts
        parts = np.array(s.user_parts) if s.user_parts else USER_PARTS[: self.n_parts]
        head = [-1, 0, 0, 0, 0, N, n["solid"], n["beam"], n["shell"], n["tshell"],
                0, 0, 0, self.n_parts, 0, self.n_parts]
        blocks = [head, IDS["node"], IDS["solid"], IDS["beam"], IDS["shell"]]
        if s.thick:
            blocks.append(IDS["tshell"])
        blocks += [parts, np.sort(parts), np.arange(self.n_parts)]
        ids = np.concatenate([np.asarray(b, dtype=np.int64) for b in blocks])
        if s.wide_ids:
            wide = ids.astype(f"{s.order}i8").tobytes()
            return np.frombuffer(wide, self.whole)
        return ids.astype(self.whole)

    def _geometry(self) -> bytes:
        s = self.spec
        out = [self._control()]

        def ints(*blocks):
            out.extend(np.asarray(b).astype(self.whole).ravel() for b in blocks)

        if s.rigid:
            ints([int((SHELL_PART == 3).sum()), 4], [1, 24, 20, 100])
        if s.ale:
            ints(np.arange(s.ale) + 7)
        if s.sph:
            ints([11, 1, 1, 6, 1, 1, 1, 1, 6, 1, 3])
        if s.bags:
            geom = 5 if s.bag_version == 4 else 4
            head = [geom, 14, 11, 2] + ([3] if s.bag_version == 4 else [])
            names = np.full(8 * (geom + 16), ord("a"))
            ints(head, np.ones(geom + 16), names)
        out.append(X.astype(self.real).ravel())
        ints(np.column_stack([IX8, SOLID_PART]))
        if s.thick:
            ints(np.column_stack([IX8[:THICK], THICK_PART]))
        junk = np.full((BEAMS, 3), 77)
        ints(np.column_stack([IX2, junk, BEAM_PART]))
        ints(np.column_stack([IX4, SHELL_PART]))
        if not s.no_ids:
            out.append(self._ids())
        ints(np.arange(2 * s.sph) + 1)
        if s.bags:
            ints(np.arange(s.bags * (5 if s.bag_version == 4 else 4)))
        if s.road:
            ints([4, 1, s.road, 1], [1, 2, 3, 4], np.zeros(12), [1, 1, 1, 2, 3, 4])
        if s.ten_nodes:
            ints(np.ones(2 * SOLIDS))
        if s.titles:
            width = 72 // s.word
            numbers = s.title_numbers or tuple(range(1, self.n_parts + 1))
            out.append(np.array([MARK], self.real))
            ints([90001, len(numbers)])
            for k, number in enumerate(numbers, 1):
                text = f"title {k}".encode().ljust(72)
                ints([number], np.frombuffer(text, self.whole))
            ints([90000], np.frombuffer(b"hand-made file".ljust(72), self.whole))
            assert out[-1].size == width
            out.append(np.array([MARK], self.real))
        elif not s.states_in_root:
            out.append(np.array([MARK], self.real))
        return b"".join(a.tobytes() for a in out)


def _check(d3, b: Built) -> None:
    """Everything a layout can get wrong, for every state."""
    s = b.spec
    expected = {
        "The coordinates stand in front": s.coordinates_first,
        "The states hold displacements": s.displacements,
        f"Every state holds {s.other_solver} more words": s.other_solver > 0,
        "The solids are written with 10 nodes": s.ten_nodes,
    }
    assert len(d3.notes) == sum(expected.values()), d3.notes
    for text, there in expected.items():
        assert any(n.startswith(text) for n in d3.notes) == there
    tolerance = {"rtol": 2e-6 if s.word == 4 else 1e-13}
    assert d3.n_states == len(s.times)
    np.testing.assert_allclose(d3.time, s.times, **tolerance)
    np.testing.assert_allclose(d3.nodes, X, **tolerance)
    n_parts = b.n_parts
    parts = s.user_parts or tuple(range(1, n_parts + 1) if s.no_ids
                                  else USER_PARTS[:n_parts].tolist())
    assert sorted(d3.parts) == sorted(parts)
    connectivity = {"solid": IX8, "shell": IX4, "beam": IX2, "tshell": IX8[:THICK]}
    of_part = {"solid": SOLID_PART, "shell": SHELL_PART, "beam": BEAM_PART,
               "tshell": THICK_PART}
    for kind, count in b.counts.items():
        e = d3.elements(kind)
        assert len(e) == count
        if not count:
            continue
        np.testing.assert_array_equal(e.nodes, connectivity[kind] - 1)
        np.testing.assert_array_equal(e.part_ids, np.array(parts)[of_part[kind] - 1])
        if not s.no_ids:
            np.testing.assert_array_equal(e.ids, IDS[kind])
    if not s.no_ids:
        np.testing.assert_array_equal(d3.node_ids, IDS["node"])
    for k in range(len(s.times)):
        x = b.coordinates(k)
        np.testing.assert_allclose(d3.coordinates(k), x, atol=3e-6)
        np.testing.assert_allclose(d3.displacement(k), x - X, atol=5e-6)
        if s.velocity:
            np.testing.assert_allclose(d3.velocity(k), b.nodal("velocity", k, 3),
                                       **tolerance)
        if s.acceleration:
            np.testing.assert_allclose(d3.acceleration(k),
                                       b.nodal("acceleration", k, 3), **tolerance)
        for kind, count in b.counts.items():
            if not count:
                continue
            want = b.value(kind, k)
            if s.deletion == 2:
                alive = b.alive(kind, k)
                np.testing.assert_array_equal(d3.alive(kind, k), alive)
                want = np.where(alive[:, None], want, np.nan)
            else:
                want = np.where(b.alive(kind, k)[:, None], want, 0.0)
            if kind == "shell" and s.rigid:
                want = np.where((SHELL_PART == 3)[:, None], np.nan, want)
            np.testing.assert_allclose(d3.element_data(kind, k), want, **tolerance)
        energies = b.energies(k)
        g = d3.part_energies()
        np.testing.assert_allclose(g.internal[k], energies[:n_parts], **tolerance)
        np.testing.assert_allclose(g.kinetic[k], energies[n_parts:2 * n_parts],
                                   **tolerance)
        np.testing.assert_allclose(g.hourglass[k], energies[6 * n_parts:], **tolerance)
        np.testing.assert_allclose(g.extra["mass"][k],
                                   energies[5 * n_parts:6 * n_parts], **tolerance)
        for i, c in enumerate("xyz"):                 # x, y, z of the first part, ...
            np.testing.assert_allclose(g.extra[f"{c}_rbvelocity"][k],
                                       energies[2 * n_parts + i:5 * n_parts:3],
                                       **tolerance)


LAYOUTS = {
    "common": {},
    "double precision": {"word": 8},
    "big-endian": {"order": ">"},
    "big-endian, double": {"order": ">", "word": 8},
    "strains": {"strain": True},
    "history variables": {"neips": 4, "neiph": 7},
    "history and strains": {"neips": 2, "neiph": 1, "strain": True},
    "plastic strain tensor": {"plastic_tensor": True},
    "all strain tensors": {"strain": True, "plastic_tensor": True,
                           "thermal_tensor": True, "neips": 1, "neiph": 2},
    "five layers": {"points": 5},
    "in-plane points": {"points": 12, "in_plane": True},
    "one layer": {"points": 1},
    "no resultants": {"resultants": False},
    "no thickness": {"resultants": False, "thickness": False, "strain": True},
    "solids only stress": {"stress_flags": (999, 999)},
    "eight solid points": {"solid_points": 8, "neiph": 1},
    "beam points": {"beam_points": 4},
    "beam points and history": {"beam_points": 3, "neipb": 10},
    "beam energy": {"beam_energy": 7},
    "beam energy and points": {"beam_energy": 7, "beam_points": 2},
    "beam energy behind the points": {"beam_energy": 17, "beam_points": 2},
    "thick shells": {"thick": True},
    "thick shells with strains": {"thick": True, "strain": True},
    "rigid shells left out": {"rigid": True},
    "rigid shells, failure and strains": {
        "rigid": True, "strain": True, "dead": {("shell", 1): 1, ("solid", 3): 2}},
    "no deletion table": {"deletion": 0},
    "deletion per node": {"deletion": 1},
    "coordinates only": {"velocity": False, "acceleration": False},
    "no accelerations": {"acceleration": False},
    "mass scaling": {"mass_scaling": True},
    "residual forces": {"residual": True},
    "penetration": {"penetration": 1, "contact_energy": True},
    "penetration, both": {"penetration": 2, "residual": True},
    "kinetic energy per node": {"kinetic_energy": True, "penetration": 1,
                                "contact_energy": True},
    "temperature": {"temperature": 1},
    "temperature and flux": {"temperature": 2, "rate": True},
    "shell temperatures": {"temperature": 3},
    "temperature behind coordinates": {"temperature": 1, "coordinates_first": True},
    "thermal solid data": {"nt3d": 2},
    "ALE fluids": {"ale": 3},
    "SPH particles": {"sph": 6},
    "airbag particles": {"bags": 2},
    "airbag particles, chambers": {"bags": 1, "bag_version": 4},
    "rigid road": {"road": 2},
    "rigid road and rigid shells": {"road": 1, "rigid": True},
    "SPH, airbag, road": {"sph": 4, "bags": 2, "road": 1},
    "10-node solids": {"ten_nodes": True},
    "8-byte IDs": {"wide_ids": True},
    "no user IDs": {"no_ids": True, "title_numbers": (1, 2, 3, 4)},
    "displacements": {"displacements": True, "iu": 2},
    "large displacements at the start": {
        "displacements": True, "iu": 2, "moved": 3000, "word": 8},
    "displacements and temperatures": {"displacements": True, "iu": 2,
                                       "temperature": 1, "degrees": 12.0},
    "temperature behind displacements": {
        "displacements": True, "iu": 2, "temperature": 1, "coordinates_first": True},
    "displacements without their flag": {"displacements": True},
    "states in the root file": {"titles": False, "states_in_root": True},
    "no titles": {"titles": False},
    "other solvers": {"other_solver": 37},
    "one state": {"times": (0.0,), "dead": {}},
    "other solvers, one state": {"times": (0.0,), "dead": {}, "other_solver": 11},
}


@pytest.mark.parametrize("name", LAYOUTS)
def test_every_value_is_read_from_its_place(tmp_path, name):
    b = Built(tmp_path, Spec(**LAYOUTS[name]))
    _check(read_d3plot(b.root), b)


def test_header(tmp_path):
    b = Built(tmp_path, Spec(release="R931"))
    d3 = read_d3plot(tmp_path)
    assert d3.title == "hand-made file"
    assert d3.release == "R9.3.1"
    assert d3.precision == "single"
    assert d3.run_date is not None and d3.run_date.year == 2023
    assert d3.files == (b.root, tmp_path / "d3plot01")
    assert len(d3) == 3
    assert "3 states" in repr(d3)


def test_names_of_the_values(tmp_path):
    """Columns of each named value, for a file with everything."""
    b = Built(tmp_path, Spec(strain=True, neips=2, neiph=3, beam_points=2))
    d3 = read_d3plot(b.root)
    w = b.value("shell", 0)
    np.testing.assert_allclose(d3.stress("shell", 0, point="mid"), w[:, 0:6], 1e-6)
    np.testing.assert_allclose(d3.stress("shell", 0, point="inner"), w[:, 9:15], 1e-6)
    np.testing.assert_allclose(d3.stress("shell", 0, point="outer"), w[:, 18:24], 1e-6)
    np.testing.assert_allclose(d3.stress("shell", 0),
                               (w[:, 0:6] + w[:, 9:15] + w[:, 18:24]) / 3, 1e-6)
    eps = np.column_stack([w[:, 6], w[:, 15], w[:, 24]])
    np.testing.assert_allclose(d3.plastic_strain("shell", 0, point="all"), eps, 1e-6)
    np.testing.assert_allclose(d3.values("history_2", "shell", 0, point=3), w[:, 26],
                               1e-6)
    # 27 words of layers, 8 resultants, thickness, two variables, strains, energy
    np.testing.assert_allclose(d3.values("thickness", state=0), w[:, 35], 1e-6)
    np.testing.assert_allclose(d3.strain("shell", 0, point="inner"), w[:, 38:44], 1e-6)
    np.testing.assert_allclose(d3.strain("shell", 0, point="outer"), w[:, 44:50], 1e-6)
    np.testing.assert_allclose(d3.values("energy_density", state=0), w[:, 50], 1e-6)
    v = b.value("solid", 0)
    np.testing.assert_allclose(d3.stress("solid", 0), v[:, 0:6], 1e-6)
    np.testing.assert_allclose(d3.plastic_strain("solid", 0), v[:, 6], 1e-6)
    np.testing.assert_allclose(d3.values("history_3", "solid", 0), v[:, 9], 1e-6)
    np.testing.assert_allclose(d3.strain("solid", 0), v[:, 10:16], 1e-6)
    f = b.value("beam", 0)
    for i, name in enumerate(("axial_force", "shear_s", "shear_t", "moment_s",
                              "moment_t", "torsion")):
        np.testing.assert_allclose(d3.values(name, state=0), f[:, i], 1e-6)
    np.testing.assert_allclose(d3.values("shear_force", state=0),
                               np.hypot(f[:, 1], f[:, 2]), 1e-6)
    np.testing.assert_allclose(d3.values("bending_moment", state=0),
                               np.hypot(f[:, 3], f[:, 4]), 1e-6)
    # Beam points: axial stress, two shear stresses, plastic strain, axial strain.
    np.testing.assert_allclose(d3.plastic_strain("beam", 0, point="all"), f[:, [9, 14]],
                               1e-6)


@pytest.mark.parametrize(("position", "energy", "eps"), [(7, 6, [10, 15]),
                                                         (17, 16, [9, 14])])
def test_beam_energy(tmp_path, position, energy, eps):
    """R15 and newer: at the position the control words give."""
    b = Built(tmp_path, Spec(beam_energy=position, beam_points=2))
    d3 = read_d3plot(b.root)
    f = b.value("beam", 1)
    np.testing.assert_allclose(d3.values("energy_density", "beam", 1), f[:, energy],
                               1e-6)
    np.testing.assert_allclose(d3.plastic_strain("beam", 1, point="all"), f[:, eps],
                               1e-6)
    with pytest.raises(ValueError, match="shell and beam|beam and shell"):
        d3.values("energy_density")


def test_solid_energy_is_a_history_variable(tmp_path):
    b = Built(tmp_path, Spec(neiph=3, extra={70: 9}))
    d3 = read_d3plot(b.root)
    assert any("history_2 of the solids is their internal energy" in n
               for n in d3.notes)


def test_quantities_follow_the_flags(tmp_path):
    def quantities(kind, name, **options):
        folder = tmp_path / name
        folder.mkdir()
        return read_d3plot(Built(folder, Spec(**options)).root).quantities(kind)

    shell = quantities("shell", "a")
    assert shell[:2] == ["plastic_strain", "von_mises"]
    assert shell[-4:] == ["thickness", "thinning", "energy_density", "energy"]
    solids_only = {"stress_flags": (999, 999)}
    assert quantities("shell", "b", **solids_only) == [
        "thickness", "thinning", "energy_density", "energy"]
    assert quantities("solid", "c", **solids_only)[:2] == shell[:2]
    assert quantities("shell", "d", thickness=False)[-1] == "max_shear_stress"
    assert quantities("solid", "e", strain=True, neiph=1)[-3:] == [
        "max_principal_strain", "min_principal_strain", "history_1"]
    # The strain flag of older files shows in the shells' words only.
    assert "plastic_strain" in quantities("beam", "f", beam_points=1)
    assert "plastic_strain" not in quantities("beam", "g")


def test_solid_points(tmp_path):
    b = Built(tmp_path, Spec(solid_points=8, neiph=1))
    d3 = read_d3plot(b.root)
    v = b.value("solid", 2).reshape(SOLIDS, 8, 8)
    np.testing.assert_allclose(d3.plastic_strain("solid", 2, point="all"), v[:, :, 6],
                               1e-6)
    np.testing.assert_allclose(d3.plastic_strain("solid", 2), v[:, :, 6].max(1), 1e-6)
    np.testing.assert_allclose(d3.stress("solid", 2, point=5), v[:, 4, :6], 1e-6)
    with pytest.raises(ValueError, match="numbered 1 to 8"):
        d3.plastic_strain("solid", point="mid")


def test_thick_shell_strains_follow_the_third_layer(tmp_path):
    b = Built(tmp_path, Spec(thick=True, strain=True, points=5))
    d3 = read_d3plot(b.root)
    w = b.value("tshell", 1)
    np.testing.assert_allclose(d3.strain("tshell", 1, point="inner"), w[:, 21:27], 1e-6)
    np.testing.assert_allclose(d3.plastic_strain("tshell", 1, point=3), w[:, 20], 1e-6)
    np.testing.assert_allclose(d3.plastic_strain("tshell", 1, point=4), w[:, 39], 1e-6)


def test_temperatures(tmp_path):
    b = Built(tmp_path, Spec(temperature=3, rate=True))
    d3 = read_d3plot(b.root)
    np.testing.assert_allclose(d3.temperature(1), b.nodal("temperature", 1, 6)[:, :3],
                               1e-6)
    other = tmp_path / "one"
    other.mkdir()
    b = Built(other, Spec(temperature=1, coordinates_first=True))
    d3 = read_d3plot(b.root)
    assert any("in front of the temperatures" in n for n in d3.notes)
    with pytest.raises(ValueError, match="no temperature"):
        d3.temperature()


def test_displacement_files_are_recognised(tmp_path):
    d3 = read_d3plot(Built(tmp_path, Spec(displacements=True, iu=2)).root)
    assert any("displacements instead of coordinates" in n for n in d3.notes)
    assert all(c.passed for c in d3.verify() if "geometry" in c.name)


def test_failure_needs_the_table(tmp_path):
    d3 = read_d3plot(Built(tmp_path, Spec(deletion=0)).root)
    assert not d3.has_failure
    with pytest.raises(ValueError, match="no table of deleted elements"):
        d3.failed_elements()
    with pytest.raises(ValueError, match="no table of deleted elements"):
        d3.alive("shell")
    assert "no deletion table" in d3.summary()


def test_failure_with_the_table(tmp_path):
    dead = {("shell", 1): 2, ("shell", 4): 1, ("beam", 0): 1, ("solid", 2): 0}
    d3 = read_d3plot(Built(tmp_path, Spec(dead=dead)).root)
    f = d3.failed_elements()
    found = {(f.kind(i), int(f.element_ids[i])): (f.time_before[i], f.time[i])
             for i in range(len(f))}
    assert found.keys() == {("shell", 703), ("shell", 799), ("beam", 601),
                            ("solid", 503)}
    assert found[("shell", 703)] == (5.0, 10.0)
    assert found[("shell", 799)] == (0.0, 5.0)
    assert np.isnan(found[("solid", 503)][0]) and found[("solid", 503)][1] == 0.0
    assert [(r.part_id, r.failed, r.elements) for r in f.by_part()] == [
        (20, 2, 3), (10, 1, 4), (40, 1, 2)]
    assert len(d3.failed_elements(30)) == 0


def test_deleted_value_is_not_the_part(tmp_path):
    """Composite plies: the table holds other numbers than the part's."""
    b = Built(tmp_path, Spec())
    raw = np.fromfile(tmp_path / "d3plot01", "<f4")
    length = len(b.states[0])
    table = length - 11
    for k in range(3):
        part = raw[k * length + table + 4 : k * length + table + 9]
        part[part > 0] += 200
    raw.tofile(tmp_path / "d3plot01")
    d3 = read_d3plot(b.root)
    assert d3.alive("shell", 0).all()
    assert d3.alive("shell", 2).tolist() == [True, False, True, True, True]


# --- Part titles ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("release", "user", "numbers", "expected"),
    [
        # Newer versions: position in internal order.
        (" R12", (10, 20, 30, 40), (1, 2, 3, 4), {10: 1, 20: 2, 30: 3, 40: 4}),
        (" R14", (1, 2, 4, 3), (1, 2, 3, 4), {1: 1, 2: 2, 4: 3, 3: 4}),
        ("DEV", (4, 3, 2, 1), (1, 2, 3, 4), {4: 1, 3: 2, 2: 3, 1: 4}),
        # Older versions: part IDs.
        ("R931", (10, 20, 30, 40), (10, 20, 30, 40), {10: 1, 20: 2, 30: 3, 40: 4}),
        ("R100", (10, 20, 30, 40), (40, 10, 30, 20), {40: 1, 10: 2, 30: 3, 20: 4}),
        ("R910", (1, 2, 4, 3), (1, 2, 3, 4), {1: 1, 2: 2, 3: 3, 4: 4}),
        # Numbers that cannot be part IDs are positions in any version.
        ("R110", (10, 20, 30, 40), (1, 2, 3, 4), {10: 1, 20: 2, 30: 3, 40: 4}),
        # Fewer titles than parts.
        ("R931", (10, 20, 30, 40), (20, 40), {20: 1, 40: 2}),
        (" R13", (10, 20, 30, 40), (1, 2, 4), {10: 1, 20: 2, 40: 3}),
        (" R13", (4, 20, 1, 30), (1, 4), {4: 1, 30: 2}),
        ("R931", (1, 20, 3, 40), (1, 3), {1: 1, 3: 2}),
    ],
)
def test_titles_reach_the_right_parts(tmp_path, release, user, numbers, expected):
    spec = Spec(release=release, user_parts=user, title_numbers=numbers)
    d3 = read_d3plot(Built(tmp_path, spec).root)
    assert d3.part_names == {pid: f"title {k}" for pid, k in expected.items()}
    ambiguous = release == "R910" and user != numbers
    assert any("read as IDs" in n for n in d3.notes) == ambiguous


def test_titles_that_fit_nothing_are_left_out(tmp_path):
    spec = Spec(release="R931", title_numbers=(7, 8, 9, 11))
    d3 = read_d3plot(Built(tmp_path, spec).root)
    assert d3.part_names == {}
    assert "do not match" in d3.summary()
    assert d3.parts[10].name == "" and d3.parts[10].label == "part 10"


@pytest.mark.parametrize(
    ("text", "encoding"),
    [
        ("Toe board", "ascii"),
        ("ダッシュパネル ロア LH", "cp932"),
        ("ダッシュパネル ロア LH", "utf-8"),
        ("Längsträger Tür", "cp1252"),
        ("Längsträger Tür", "utf-8"),
        ("Träger “A” – neu", "cp1252"),
        ("Gerä", "cp1252"),
    ],
)
def test_encoding_of_titles(text, encoding):
    raw = text.encode(encoding)
    assert _text(raw.ljust(72)) == _text(raw.ljust(72, b"\0")) == text


@pytest.mark.parametrize("encoding", ["cp932", "utf-8"])
def test_title_cut_within_a_character(encoding):
    text = "Aダッシュパネル" * 9
    for length in (69, 70, 71, 72):
        got = _text(text.encode(encoding)[:length])
        assert text.startswith(got)
        assert length - 3 < len(got.encode(encoding)) <= length


def test_title_without_text():
    assert _text(b"\0" * 72) == _text(b"") == ""
    assert "\n" not in _text(b"two\nlines")


# --- Files this reader must refuse, or be careful with ---------------------------


@pytest.mark.parametrize(
    ("control", "extra", "message"),
    [
        ({11: 11}, {}, "d3eigv"),
        ({11: 4}, {}, "intfor"),
        ({11: 99}, {}, "type 99"),
        ({15: 3}, {}, "packed"),
        ({15: 8}, {}, "DCOMP 5 or 6"),
        ({}, {74: 1}, "higher-order"),
    ],
)
def test_unsupported(tmp_path, control, extra, message):
    b = Built(tmp_path, Spec(control=control, extra=extra))
    with pytest.raises(UnsupportedD3plot, match=message):
        read_d3plot(b.root)


def test_not_a_d3plot(tmp_path):
    p = tmp_path / "d3plot"
    p.write_bytes(b"\x89HDF\r\n\x1a\n" + b"\0" * 2000)
    with pytest.raises(UnsupportedD3plot, match="HDF5"):
        read_d3plot(p)
    p.write_bytes(b"some text " * 300)
    with pytest.raises(UnsupportedD3plot, match="not a d3plot"):
        read_d3plot(p)
    p.write_bytes(b"short")
    with pytest.raises(UnsupportedD3plot, match="not a d3plot"):
        read_d3plot(p)


def test_compressed_file_keeps_the_header(tmp_path):
    b = Built(tmp_path, Spec())
    b.root.write_bytes(b.root.read_bytes()[: 100 * 4])
    with pytest.raises(UnsupportedD3plot, match="compressed"):
        read_d3plot(b.root)


@pytest.mark.parametrize("nglbv", [30, 38])
def test_unknown_length_is_refused(tmp_path, nglbv):
    """Control words that do not fit the states: refuse, never guess."""
    b = Built(tmp_path, Spec(control={18: nglbv}))
    with pytest.raises(UnsupportedD3plot, match="do not have the length"):
        read_d3plot(b.root)


def test_one_state_shorter_than_its_control_words(tmp_path):
    """Without a deletion table only the end marker shows it."""
    spec = Spec(times=(0.0,), dead={}, deletion=0, control={18: 38})
    with pytest.raises(UnsupportedD3plot, match="do not have the length"):
        read_d3plot(Built(tmp_path, spec).root)


def test_unexplained_shell_words_are_not_named(tmp_path):
    """A state of the right length whose shells have words nothing explains."""
    b = Built(tmp_path, Spec(resultants=False, control={45: 1000}))
    d3 = read_d3plot(b.root)
    assert d3.quantities("shell") == []
    assert any("shell results have" in n for n in d3.notes)
    np.testing.assert_allclose(d3.element_data("shell", 0), b.value("shell", 0), 1e-6)


def test_beam_points_in_another_order_are_not_given(tmp_path):
    """The mean axial stress must follow the axial force (see the guide)."""
    b = Built(tmp_path, Spec(beam_points=2))
    raw = np.fromfile(tmp_path / "d3plot01", "<f4")
    length = len(b.states[0])
    first = length - 11 - SHELLS * b.widths["shell"] - BEAMS * b.widths["beam"]
    at = np.array([[k * length + first + e * b.widths["beam"] for e in range(BEAMS)]
                   for k in range(3)])

    def quantities(change):
        changed = raw.copy()
        change(changed)
        changed.tofile(tmp_path / "d3plot01")
        return read_d3plot(b.root).quantities("beam")

    def another_sign(words):
        words[at] *= -1.0

    def end_moment(words):                      # of a resultant beam, in one state
        words[at[1, 0] + 9] = 250.0

    def negative(words):
        words[at[0, 1] + 14] = -0.01

    assert "plastic_strain" in quantities(lambda words: None)
    for change in (another_sign, end_moment, negative):
        found = quantities(change)
        assert "axial_force" in found and "plastic_strain" not in found


def test_wrong_rigid_shell_count(tmp_path):
    b = Built(tmp_path, Spec(rigid=True))
    raw = np.fromfile(b.root, "<i4")
    raw[66:70] = [1, 24, 24, 20]                # a beam part as the rigid one
    raw.tofile(b.root)
    with pytest.raises(UnsupportedD3plot, match="rigid parts"):
        read_d3plot(b.root).plastic_strain("shell")


def test_unreadable_ids_are_numbered(tmp_path):
    b = Built(tmp_path, Spec())
    raw = np.fromfile(b.root, "<i4")
    ids = 64 + 3 * N + 9 * SOLIDS + 6 * BEAMS + 5 * SHELLS
    raw[ids + 5] += 1
    raw.tofile(b.root)
    d3 = read_d3plot(b.root)
    assert d3.node_ids[:3].tolist() == [1, 2, 3]
    assert any("could not be read" in n for n in d3.notes)
