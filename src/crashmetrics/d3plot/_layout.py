"""The d3plot file layout: control words, positions of the data, file family.

Written from the public format description of LS-DYNA's publisher ("LS-DYNA
Database Binary Output Files", April 2020 revision). Where real files differ
from it, or where it leaves something open, the comments say what was found
in public files. No code of other d3plot readers was used or read.
"""

from __future__ import annotations

import datetime as dt
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

MARKER = -999999.0
"""End of data: what follows in a file is padding, or states of an earlier
run that the file held before."""

FILE_UNIT = 512 * 512
"""Words. The file length of a family is a multiple of it (the solver's
``x=`` option), so only a file of such a length can continue in the next."""

KINDS = ("solid", "tshell", "beam", "shell")
"""Element types, in the order of their values in a state."""

DELETION_ORDER = ("solid", "tshell", "shell", "beam")
"""Element types, in the order of the deletion table."""

FILE_TYPES = {
    1: "d3plot",
    2: "d3drlf",
    3: "d3thdt",
    4: "intfor",
    5: "d3part",
    6: "blstfor",
    7: "d3cpm",
    8: "d3ale",
    11: "d3eigv",
    12: "d3mode",
    13: "d3iter",
    21: "d3ssd",
    22: "d3spcm",
    23: "d3psd",
    24: "d3rms",
    25: "d3ftg",
    26: "d3acs",
}
READABLE_TYPES = (1, 2, 5)

_CONTROL = {
    "run_time": 10,
    "file_type": 11,
    "source": 12,
    "ndim": 15,
    "numnp": 16,
    "icode": 17,
    "nglbv": 18,
    "it": 19,
    "iu": 20,
    "iv": 21,
    "ia": 22,
    "nel8": 23,
    "nummat8": 24,
    "numds": 25,
    "nv3d": 27,
    "nel2": 28,
    "nummat2": 29,
    "nv1d": 30,
    "nel4": 31,
    "nummat4": 32,
    "nv2d": 33,
    "neiph": 34,
    "neips": 35,
    "maxint": 36,
    "nmsph": 37,
    "narbs": 39,
    "nelt": 40,
    "nummatt": 41,
    "nv3dt": 42,
    "ioshl1": 43,
    "ioshl2": 44,
    "ioshl3": 45,
    "ioshl4": 46,
    "ialemat": 47,
    "ncfdv1": 48,
    "ncfdv2": 49,
    "nadapt": 50,
    "nmmat": 51,
    "npefg": 54,
    "nel48": 55,
    "idtdt": 56,
    "extra": 57,
}
_EXTRA = {
    "nt3d": 65,
    "neipb": 67,
    "soleng": 70,
    "quadr": 74,
    "cubic": 75,
    "penout": 78,
    "engout": 79,
    "bemeng": 80,
    "kineng": 81,
}
"""Words of the extended control section (only if ``extra`` > 0). The last two
came with R15 and are in the 2023 edition of the description."""

_MULTI_SOLVER = 67108864
"""NCFDV1 of a run with other solvers (ICFD, EM, CESE ...), which add data
of their own at the end of the geometry and of every state."""


class UnsupportedD3plot(ValueError):
    """The file is a d3plot this reader does not read, or not a d3plot."""


@dataclass(frozen=True)
class Family:
    """The files of one database, read as arrays of words."""

    files: tuple[Path, ...]
    word: int
    """Bytes per word: 4 (single precision) or 8."""
    order: str
    """``"<"`` little-endian, ``">"`` big-endian."""
    sizes: tuple[int, ...]
    """Words per file."""

    def dtype(self, kind: str) -> np.dtype[Any]:
        """``"f"`` or ``"i"`` in the word size of the file."""
        return np.dtype(f"{self.order}{kind}{self.word}")

    def available(self, file: int, pos: int) -> int:
        """Words from ``pos`` of a file to the end of the data that runs on
        from there: a file of full length goes on in the next one."""
        total = self.sizes[file] - pos
        while self.sizes[file] % FILE_UNIT == 0 and file + 1 < len(self.files):
            file += 1
            total += self.sizes[file]
        return total

    def locate(self, file: int, pos: int) -> tuple[int, int]:
        """File and position of a word given by its distance from the start
        of ``file``, which may lie in a later file."""
        while pos >= self.sizes[file]:
            if self.sizes[file] % FILE_UNIT or file + 1 >= len(self.files):
                raise EOFError(f"{self.files[file].name} ends too early.")
            pos -= self.sizes[file]
            file += 1
        return file, pos

    def read(self, file: int, pos: int, count: int, kind: str = "f") -> NDArray[Any]:
        """``count`` words from word ``pos`` of a file (and the next ones)."""
        dtype = self.dtype(kind)
        if count <= 0:
            return np.zeros(0, dtype)
        file, pos = self.locate(file, pos)
        pieces = []
        while True:
            take = min(count, self.sizes[file] - pos)
            piece = np.fromfile(self.files[file], dtype, take, offset=pos * self.word)
            if len(piece) != take:
                raise EOFError(f"{self.files[file].name} ends too early.")
            pieces.append(piece)
            count -= take
            if count == 0:
                break
            file, pos = self.locate(file, self.sizes[file])
        return pieces[0] if len(pieces) == 1 else np.concatenate(pieces)

    def pick(self, file: int, pos: int, index: NDArray[np.int64]) -> NDArray[Any]:
        """Single words at ``pos + index`` (few words, far apart)."""
        at = pos + index
        out = np.empty(at.shape, self.dtype("f"))
        first, last = 0, int(np.max(at)) if at.size else -1
        while first <= last:
            size = self.sizes[file]
            here = (at >= first) & (at < first + size)
            if here.any():
                view = np.memmap(self.files[file], self.dtype("f"), "r", shape=(size,))
                out[here] = view[at[here] - first]
                del view
            first += size
            if first <= last:
                if size % FILE_UNIT or file + 1 >= len(self.files):
                    raise EOFError(f"{self.files[file].name} ends too early.")
                file += 1
        return out


def members(root: Path) -> tuple[list[Path], list[int]]:
    """The numbered files of a root file (``d3plot01`` ..., in the order of
    their numbers: ``d3plot100`` after ``d3plot99``) and those numbers."""
    pattern = re.compile(re.escape(root.name) + r"(\d{2,})")
    found = []
    for p in root.parent.iterdir():
        match = pattern.fullmatch(p.name)
        if match and p.is_file():
            found.append((int(match[1]), p))
    found.sort()
    return [p for _, p in found], [n for n, _ in found]


def _precision(head: bytes, name: str) -> tuple[int, str]:
    """Word size and byte order, from control words with few valid values."""
    if head[:8] == b"\x89HDF\r\n\x1a\n":
        raise UnsupportedD3plot(
            f"{name} is an HDF5 file. This reader reads the binary d3plot "
            "format; write it with the solver's default format."
        )
    for word in (4, 8):
        for order in ("<", ">"):
            if len(head) < 64 * word:
                continue
            a = np.frombuffer(head[: 64 * word], np.dtype(f"{order}i{word}"))
            c = {k: int(a[i]) for k, i in _CONTROL.items()}
            if (
                2 <= c["ndim"] <= 9
                and c["icode"] in (2, 6)
                and 0 < c["numnp"] < 1 << 40
                and 0 <= c["nglbv"] < 1 << 40
                and all(0 <= c[k] < 10 for k in ("iu", "ia"))
                and all(0 <= c[k] < 1 << 40 for k in ("nel2", "nel4", "nelt"))
            ):
                return word, order
    raise UnsupportedD3plot(
        f"{name} is not a d3plot in the solver's binary format. If it was "
        "compressed (FEMZIP or similar), unpack it first."
    )


@dataclass(frozen=True)
class ElementLayout:
    """Where the values of one element type are, and what is stored."""

    kind: str
    count: int
    """Elements in the geometry."""
    start: int
    """First word of their values in a state."""
    width: int
    """Words per element."""
    starts: tuple[int, ...] = ()
    """First word of every integration point in an element's words."""
    in_plane: int = 1
    """In-plane points among them (shells written without averaging)."""
    stress: bool = False
    plastic: bool = False
    history: int = 0
    """History variables per point, without the strain tensors."""
    point_strain: int | None = None
    """Position of the strain tensor in a point's words (solids)."""
    surface_strain: int | None = None
    """First word of the inner and outer strains in an element's words."""
    resultants: int | None = None
    thickness: int | None = None
    energy: int | None = None
    """Position of the internal energy per volume in an element's words."""

    @property
    def points(self) -> int:
        """Integration points stored per element."""
        return len(self.starts)

    @property
    def plastic_at(self) -> int:
        """Position of the plastic strain in a point's words."""
        return 6 if self.stress else 0

    @property
    def history_at(self) -> int:
        return (6 if self.stress else 0) + (1 if self.plastic else 0)


@dataclass(frozen=True)
class Geometry:
    """Positions (words from the start of the family) of the geometry."""

    coordinates: int
    solids: int
    tshells: int
    beams: int
    shells: int
    ids: int
    ids_end: int
    end: int
    """Behind the last block whose length is known."""


@dataclass(frozen=True)
class Titles:
    """What is written behind the geometry."""

    numbers: list[int]
    """Part numbers of the titles."""
    texts: list[str]
    end: int
    """Position (words from the start of the family) behind them."""
    states_follow: bool
    """No titles and no end marker there: the states may start right behind
    the geometry (old versions) instead of in the next file."""


class Layout:
    """Control words of a d3plot and the positions they give."""

    def __init__(self, root: Path) -> None:
        with root.open("rb") as handle:
            head = handle.read(1024)
        self.word, self.order = _precision(head, root.name)
        files, numbers = members(root)
        self.numbers = numbers
        everything = (root, *files)
        sizes = tuple(p.stat().st_size // self.word for p in everything)
        self.family = Family(everything, self.word, self.order, sizes)
        self.notes: list[str] = []
        ints = self.family.read(0, 0, 64, "i")
        c = {k: int(ints[i]) for k, i in _CONTROL.items()}
        more = (
            self.family.read(0, 64, c["extra"], "i")
            if c["extra"] > 0
            else np.zeros(0, np.int64)
        )
        for k, i in _EXTRA.items():
            c[k] = int(more[i - 64]) if i - 64 < len(more) else 0
        self.control = c
        self.title = _text(head[: 10 * self.word])
        self.release = _text(head[13 * self.word : 14 * self.word])
        self.run_date = _date(c["run_time"])
        self._check_type(root.name)
        self.counts = {
            "solid": abs(c["nel8"]),
            "tshell": c["nelt"],
            "beam": c["nel2"],
            "shell": c["nel4"],
        }
        self.n_nodes = c["numnp"]
        self.n_parts = max(
            c["nmmat"], c["nummat8"] + c["nummat2"] + c["nummat4"] + c["nummatt"]
        )
        self.rigid_types: NDArray[np.int64] | None = None
        self.n_rigid_shells = 0
        self._tail = 0
        self.geometry = self._read_geometry()
        self._lay_out_state()

    # Checks -----------------------------------------------------------------

    def _check_type(self, name: str) -> None:
        c = self.control
        number = abs(c["file_type"])
        number = number - 1000 if number > 1000 else number
        self.file_type = FILE_TYPES.get(number, f"type {number}")
        if number not in READABLE_TYPES:
            raise UnsupportedD3plot(
                f"{name} is a {self.file_type} file; this reader reads d3plot, "
                "d3part and d3drlf."
            )
        if c["ndim"] in (2, 3):
            raise UnsupportedD3plot(
                f"{name} has packed element connectivity (written by very old "
                "versions), which this reader does not read."
            )
        if c["ndim"] in (8, 9):
            raise UnsupportedD3plot(
                f"{name} leaves out the nodes of rigid bodies (DCOMP 5 or 6 of "
                "*DATABASE_EXTENT_BINARY), which this reader does not read. "
                "Write the d3plot with DCOMP 1, 2, 3 or 4."
            )
        if c["quadr"] or c["cubic"]:
            raise UnsupportedD3plot(
                f"{name} holds all nodes of higher-order elements (QUADR or "
                "CUBIC of *DATABASE_EXTENT_BINARY), which this reader does not "
                "read."
            )

    # Geometry ---------------------------------------------------------------

    def _ints(self, pos: int, count: int) -> NDArray[Any]:
        return self.family.read(0, pos, count, "i")

    def _read_geometry(self) -> Geometry:
        c = self.control
        pos = 64 + max(0, c["extra"])
        if c["ndim"] in (5, 7):
            # Rigid shells are left out of the states (DCOMP 2).
            n_rigid, n_types = (int(v) for v in self._ints(pos, 2))
            self.rigid_types = self._ints(pos + 2, n_types).astype(np.int64)
            self.n_rigid_shells = n_rigid
            pos += 2 + n_types
        if c["ialemat"] > 0:
            pos += c["ialemat"]
        if c["nmsph"] > 0:
            n_flags = int(self._ints(pos, 1)[0])
            flags = self._ints(pos, n_flags)
            self._tail += c["nmsph"] * (1 + int(flags[1:].sum()))
            pos += n_flags
        gas_geometry = 0
        if 0 < c["npefg"] < 10_000_000:
            bags, version = c["npefg"] % 1000, c["npefg"] // 1000
            head = [int(v) for v in self._ints(pos, 5)]
            n_geom, n_var, n_particles, n_state = head[:4]
            listed = n_geom + n_var + n_state
            pos += (5 if version == 4 else 4) + 9 * listed
            gas_geometry = bags * n_geom
            self._tail += bags * n_state + n_particles * n_var
        n = self.counts
        x = pos
        solids = x + 3 * self.n_nodes
        tshells = solids + 9 * n["solid"]
        beams = tshells + 9 * n["tshell"]
        shells = beams + 6 * n["beam"]
        ids = shells + 5 * n["shell"]
        if ids + c["narbs"] > self.family.available(0, 0):
            # Compressed files keep the control words of the original.
            raise UnsupportedD3plot(
                f"{self.family.files[0].name} is shorter than the geometry that its "
                "header describes. It was compressed (FEMZIP or similar) or cut off "
                "while copying: unpack it, or copy it again."
            )
        self.id_words = self._id_words(ids)
        ids_end = ids + c["narbs"] * self.id_words
        end = ids_end + 2 * c["nmsph"] + gas_geometry
        if c["ndim"] in (6, 7):
            road = [int(v) for v in self._ints(end, 4)]
            if road[3]:
                self._tail += 6 * road[2]
        return Geometry(x, solids, tshells, beams, shells, ids, ids_end, end)

    def _id_words(self, ids: int) -> int:
        """Words per user ID. Single precision files can hold 8-byte IDs; the
        entity counts repeated in front of the IDs show which it is."""
        self.ids_readable = self.control["narbs"] == 0
        if self.control["narbs"] <= 0:
            return 1
        n = self.counts
        want = [self.n_nodes, n["solid"], n["beam"], n["shell"], n["tshell"]]
        if self._ints(ids + 5, 5).tolist() == want:
            self.ids_readable = True
            return 1
        if self.word == 4:
            raw = self.family.read(0, ids, 20, "i").tobytes()
            wide = np.frombuffer(raw, np.dtype(f"{self.order}i8"))
            if wide[5:10].tolist() == want:
                self.ids_readable = True
                return 2
        self.notes.append(
            "The user IDs could not be read; elements, nodes and parts are "
            "numbered in file order."
        )
        return 1

    def _unknown(self, kind: str) -> None:
        self.notes.append(
            f"The {kind} results have {self.elements_width(kind)} words per element, "
            "which the control words do not explain: they are not given."
        )

    def elements_width(self, kind: str) -> int:
        """Words per element of a type in every state."""
        name = {"solid": "nv3d", "tshell": "nv3dt", "beam": "nv1d", "shell": "nv2d"}
        return max(0, self.control[name[kind]])

    # One state ---------------------------------------------------------------

    def _lay_out_state(self) -> None:
        c = self.control
        n = self.n_nodes
        pos = 1
        self.global_start = pos
        pos += c["nglbv"]
        # Nodal data. Public files: a thermal run (temperature, then the
        # vector in the place of the velocities), a run with mass scaling
        # (coordinates, mass scaling, velocities, accelerations) and a run
        # with residual forces (after the accelerations).
        temperature = {0: 0, 1: 1, 2: 4, 3: 6}.get(c["it"] % 10, 0)
        idtdt = c["idtdt"]
        blocks = [
            ("temperature", temperature),
            ("temperature_rate", 1 if idtdt % 10 else 0),
            ("coordinates", 3 if c["iu"] else 0),
            ("mass_scaling", 1 if c["it"] // 10 % 10 else 0),
            ("velocity", 3 if c["iv"] else 0),
            ("acceleration", 3 if c["ia"] else 0),
            ("residual_force", 6 if idtdt // 10 % 10 else 0),
            ("penetration", 3 * c["penout"] if 0 < c["penout"] < 3 else 0),
            ("contact_energy", 1 if c["engout"] == 1 else 0),
            ("kinetic_energy", 1 if c["kineng"] == 1 else 0),
        ]
        self.nodal_start = pos
        self.nodal: dict[str, tuple[int, int]] = {}
        for name, width in blocks:
            if width:
                self.nodal[name] = (pos, width)
                pos += width * n
        self.nodal_end = pos
        pos += max(0, c["nt3d"]) * self.counts["solid"]
        # Element data.
        maxint = c["maxint"]
        self.deletion = 0
        if maxint <= -10000:
            self.deletion, maxint = 2, -maxint - 10000
        elif maxint < 0:
            self.deletion, maxint = 1, -maxint
        self.max_points = maxint
        self.elements: dict[str, ElementLayout] = {}
        for kind in KINDS:
            layout = getattr(self, f"_lay_out_{kind}")(pos)
            self.elements[kind] = layout
            stored = layout.count - (self.n_rigid_shells if kind == "shell" else 0)
            pos += stored * layout.width
        self.deletion_start = pos
        if self.deletion == 2:
            pos += sum(self.counts.values())
        elif self.deletion == 1:
            pos += n
        self.known_length = pos + self._tail
        """Words per state, without data of other solvers."""
        self.other_solvers = c["ncfdv1"] == _MULTI_SOLVER

    def _flags(self, solids: bool) -> tuple[bool, bool]:
        """Stress and plastic strain written? 1000: for shells and solids,
        999: for solids only."""
        c = self.control
        words = (c["ioshl1"], c["ioshl2"])
        if not {999, 1000} & set(words):
            # Not given: written if the words per element have room for them.
            width, more = (c["nv3d"], c["neiph"]) if solids else (c["nv2d"], c["neips"])
            full = width >= (7 + more) * (1 if solids else self.max_points)
            return full, full
        ok = (1000, 999) if solids else (1000,)
        return words[0] in ok, words[1] in ok

    def _strain_tensors(self) -> tuple[bool, bool, bool]:
        """Total, plastic and thermal strain tensors written?"""
        c = self.control
        idtdt = c["idtdt"]
        plastic = idtdt // 100 % 10 > 0
        thermal = idtdt // 1000 % 10 > 0
        if idtdt >= 100:
            return idtdt // 10000 % 10 > 0, plastic, thermal
        # Older files do not say; the words per shell show it (they are set
        # in models without shells too).
        stress, eps = self._flags(solids=False)
        rest = c["nv2d"] - self.max_points * (6 * stress + eps + c["neips"])
        rest -= 8 * (c["ioshl3"] == 1000) + 4 * (c["ioshl4"] == 1000)
        return c["nv2d"] > 0 and rest > 1, plastic, thermal

    def _lay_out_solid(self, pos: int) -> ElementLayout:
        c = self.control
        count, width = self.counts["solid"], self.elements_width("solid")
        stress, eps = self._flags(solids=True)
        per_point = 6 * stress + eps + c["neiph"]
        if per_point <= 0 or not width:
            return ElementLayout("solid", count, pos, width)
        if width % per_point:
            if count:
                self._unknown("solid")
            return ElementLayout("solid", count, pos, width)
        if c["nel8"] < 0:
            self.notes.append(
                "The solids are written with 10 nodes: `nodes` has the first 8 "
                "(of a tetrahedron: 4 corners, 4 mid-side nodes)."
            )
        points = width // per_point
        total, plastic, thermal = self._strain_tensors()
        tensors = 6 * (total + plastic + thermal)
        if tensors > c["neiph"]:
            total = plastic = thermal = False
            tensors = 0
        history = c["neiph"] - tensors
        i = c["soleng"] - 6 * stress - eps
        if count and 0 < i <= history:
            self.notes.append(
                f"history_{i} of the solids is their internal energy per volume "
                f"(SOLENG {c['soleng']} in the control words)."
            )
        return ElementLayout(
            "solid",
            count,
            pos,
            width,
            tuple(per_point * i for i in range(points)),
            stress=stress,
            plastic=eps,
            history=history,
            point_strain=6 * stress + eps + history if total else None,
        )

    def _lay_out_layers(self, kind: str, pos: int, width: int) -> ElementLayout:
        """Shells and thick shells: layers, then values of the element."""
        c = self.control
        count = self.counts[kind]
        stress, eps = self._flags(solids=False)
        per_point = 6 * stress + eps + c["neips"]
        if width <= 0:
            return ElementLayout(kind, count, pos, 0)
        layers = self.max_points if per_point else 0
        starts = [per_point * i for i in range(layers)]
        at = layers * per_point
        total, plastic, thermal = self._strain_tensors()
        resultants = thickness = strain = energy = None
        if kind == "shell":
            if c["ioshl3"] == 1000:
                resultants, at = at, at + 8
            if c["ioshl4"] == 1000:
                # Thickness, two element variables; the energy is the last
                # value of the element, behind the strain tensors.
                thickness, at = at, at + 3
            full = at + 12 * total + 18 * plastic + 6 * thermal
            if thickness is not None and width == full + 1:
                energy = width - 1
        else:
            full = at + 12 * total
        if width not in (full, full + 1):
            if count:
                self._unknown(kind)
            return ElementLayout(kind, count, pos, width)
        if total:
            strain = at
        if kind == "tshell":
            if strain is not None and layers > 3:
                # By the description the strains follow the third layer.
                strain = 3 * per_point
                starts = starts[:3] + [v + 12 for v in starts[3:]]
            if width == at + 12 * total + 1:
                energy = width - 1
        in_plane = 4 if c["numds"] < 0 and self.max_points % 4 == 0 else 1
        return ElementLayout(
            kind,
            count,
            pos,
            width,
            tuple(starts),
            in_plane if kind == "shell" else 1,
            stress=stress,
            plastic=eps,
            history=c["neips"],
            surface_strain=strain,
            resultants=resultants,
            thickness=thickness,
            energy=energy,
        )

    def _lay_out_shell(self, pos: int) -> ElementLayout:
        return self._lay_out_layers("shell", pos, self.elements_width("shell"))

    def _lay_out_tshell(self, pos: int) -> ElementLayout:
        return self._lay_out_layers("tshell", pos, self.elements_width("tshell"))

    def _lay_out_beam(self, pos: int) -> ElementLayout:
        c = self.control
        count, width = self.counts["beam"], self.elements_width("beam")
        # BEMENG is the position, counted from 1: 7 in the files seen.
        energy = c["bemeng"] - 1 if 6 < c["bemeng"] <= width else None
        neipb = max(0, c["neipb"])
        left = width - 6 - (energy is not None) - 3 * neipb
        points = left // (5 + neipb) if left > 0 and left % (5 + neipb) == 0 else 0
        first = 7 if energy == 6 else 6
        return ElementLayout(
            "beam",
            count,
            pos,
            width,
            tuple(first + 5 * i for i in range(points)),
            plastic=points > 0,
            energy=energy,
        )

    # Titles ------------------------------------------------------------------

    def read_titles(self) -> Titles:
        """What is written behind the geometry."""
        family = self.family
        pos = self.geometry.end
        left = family.available(0, 0) - pos
        if left <= 0:
            return Titles([], [], pos, False)
        # The marker follows the geometry. Data of other solvers, or the extra
        # nodes of higher-order elements, can stand in between.
        step = 1 << 16
        at = None
        for first in range(pos, pos + left, step):
            hits = np.flatnonzero(
                family.read(0, first, min(step, pos + left - first)) == MARKER
            )
            if len(hits):
                at = first + int(hits[0]) + 1
                break
        if at is None:
            return Titles([], [], pos, True)
        ids: list[int] = []
        names: list[str] = []
        width = 72 // self.word
        end = pos + left
        titles = False
        while at < end:
            code = int(self._ints(at, 1)[0])
            at += 1
            if code == 90000:
                text = _text(self._ints(at, width).tobytes())
                if text:
                    self.title = text
                at += width
            elif code in (90001, 90002):
                count = int(self._ints(at, 1)[0])
                at += 1
                block = self._ints(at, count * (1 + width)).reshape(count, -1)
                if code == 90001:
                    ids = [int(v) for v in block[:, 0]]
                    names = [_text(row.tobytes()) for row in block[:, 1:]]
                at += count * (1 + width)
            elif code == 900100:
                at += 1 + int(self._ints(at, 1)[0]) * (80 // self.word)
            else:
                break
            titles = True
        if titles or family.read(0, pos, 1)[0] == MARKER:
            return Titles(ids, names, at, False)
        return Titles([], [], pos, True)


def _text(raw: bytes) -> str:
    """A title. The file does not say in which encoding: UTF-8, or the
    Japanese or Western Windows code page. The bytes 0x81 to 0x9F start
    Japanese characters and are no letters in the Western one."""
    full = not raw.endswith((b" ", b"\x00"))
    raw = re.sub(rb"[\x00-\x1f\x7f]", b" ", raw).strip()
    japanese = any(0x80 < b < 0xA0 for b in raw)
    for encoding in ("utf-8", *(("cp932",) if japanese else ()), "cp1252"):
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError as error:
            if full and error.start > 0 and error.end == len(raw):
                # The last character did not fit.
                return raw[: error.start].decode(encoding).rstrip()
    return raw.decode("latin-1")


def _date(seconds: int) -> dt.datetime | None:
    try:
        when = dt.datetime.fromtimestamp(seconds, dt.timezone.utc)
    except (OverflowError, OSError, ValueError):
        return None
    return when if when.year > 1980 else None
