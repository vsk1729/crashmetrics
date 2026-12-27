"""Write d3plot files: for tests, teaching models and edited results."""

from __future__ import annotations

import datetime as dt
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from crashmetrics.d3plot._geometry import shell_area
from crashmetrics.d3plot._layout import (
    DELETION_ORDER,
    FILE_UNIT,
    KINDS,
    MARKER,
    members,
)
from crashmetrics.d3plot.results import D3Elements

__all__ = ["D3State", "write_d3plot"]

FloatArray = NDArray[np.float64]
ElementValues = Mapping[str, ArrayLike]


@dataclass(frozen=True)
class D3State:
    """One output state to write.

    Element values are mappings of arrays with one row per element, in the
    order of the elements given to `write_d3plot`; what is left out is
    written as 0. The first state decides what the file holds.

    | Key | Types | Shape |
    | --- | --- | --- |
    | `stress` | solid, shell | (n, points, 6) or (n, 6) |
    | `plastic_strain` | solid, shell | (n, points) or (n,) |
    | `history` | solid, shell | (n, points, variables) |
    | `strain` | solid; shell | (n, points, 6); (n, 2, 6), inner and outer |
    | `thickness`, `energy_density` | shell | (n,) |
    | `resultants` | shell | (n, 8) |
    | `forces` | beam | (n, 6), in the order of `BEAM_FORCES` |
    | `alive` | all | (n,), False for deleted elements |
    """

    time: float
    coordinates: ArrayLike
    velocity: ArrayLike | None = None
    acceleration: ArrayLike | None = None
    solid: ElementValues = field(default_factory=dict)
    beam: ElementValues = field(default_factory=dict)
    shell: ElementValues = field(default_factory=dict)
    internal_energy: Mapping[int, float] = field(default_factory=dict)
    """Part ID -> energy; for parts left out it is summed from the shells'
    energy density, thickness and area."""
    kinetic_energy: Mapping[int, float] = field(default_factory=dict)
    hourglass_energy: Mapping[int, float] = field(default_factory=dict)
    mass: Mapping[int, float] = field(default_factory=dict)


class _Files:
    """Writes words to a family of files, as the solver does: a new state
    starts a new file when the current one has no room for it, and data
    longer than a file goes on in the next one."""

    def __init__(self, root: Path, dtype: np.dtype[Any], length: int) -> None:
        self.root, self.dtype, self.length = root, dtype, length
        self.paths: list[Path] = []
        self.handle: Any = None
        self.used = 0

    def new_file(self) -> None:
        self.close()
        n = len(self.paths)
        path = self.root if n == 0 else self.root.with_name(f"{self.root.name}{n:02d}")
        self.handle = path.open("wb")
        self.paths.append(path)
        self.used = 0

    def write(self, words: NDArray[Any]) -> None:
        raw = memoryview(np.ascontiguousarray(words)).cast("B")
        size = self.dtype.itemsize
        at, n = 0, len(raw) // size
        while at < n:
            if self.used == self.length:
                self.new_file()
            take = min(n - at, self.length - self.used)
            self.handle.write(raw[at * size : (at + take) * size])
            self.used += take
            at += take

    def state(self, words: NDArray[Any]) -> None:
        if self.used + len(words) > self.length and self.used:
            self.new_file()
        self.write(words)

    def close(self) -> None:
        if self.handle is None:
            return
        if self.used < self.length:
            # End marker, then zeros to a full block.
            pad = np.zeros(-(self.used + 1) % 512 + 1, self.dtype)
            pad[0] = MARKER
            self.handle.write(pad.tobytes())
        self.handle.close()
        self.handle = None


def _shaped(
    values: ElementValues, key: str, shape: tuple[int, ...], where: str
) -> FloatArray:
    """Array of a value in its full shape; zeros if left out."""
    if key not in values:
        return np.zeros(shape)
    a = np.asarray(values[key], dtype=np.float64)
    if a.shape != shape:
        if a.size != int(np.prod(shape)):
            raise ValueError(
                f"{where}: {key} must have the shape {shape}, not {a.shape}."
            )
        a = a.reshape(shape)
    return a


class _Layered:
    """Words per element of solids or shells, from the first state."""

    def __init__(self, kind: str, count: int, first: ElementValues) -> None:
        self.kind, self.count = kind, count
        points = 3 if kind == "shell" else 1
        for key, dims in (("stress", 3), ("plastic_strain", 2), ("history", 3)):
            if key in first:
                a = np.asarray(first[key])
                points = a.shape[1] if a.ndim == dims else 1
                break
        self.points = points
        self.history = 0
        if "history" in first:
            h = np.asarray(first["history"])
            self.history = h.shape[-1] if h.ndim > 1 else 1
        self.strain = "strain" in first
        if kind == "solid":
            self.width = points * (7 + self.history + 6 * self.strain)
        else:
            self.width = points * (7 + self.history) + 8 + 3 + 12 * self.strain + 1

    def table(self, values: ElementValues) -> FloatArray:
        n, p, h = self.count, self.points, self.history
        kind = self.kind
        blocks = [
            _shaped(values, "stress", (n, p, 6), kind),
            _shaped(values, "plastic_strain", (n, p), kind)[..., None],
            _shaped(values, "history", (n, p, h), kind),
        ]
        if kind == "solid":
            if self.strain:
                blocks.append(_shaped(values, "strain", (n, p, 6), kind))
            return np.concatenate(blocks, axis=2).reshape(n, -1)
        parts = [
            np.concatenate(blocks, axis=2).reshape(n, -1),
            _shaped(values, "resultants", (n, 8), kind),
            _shaped(values, "thickness", (n, 1), kind),
            np.zeros((n, 2)),
        ]
        if self.strain:
            parts.append(_shaped(values, "strain", (n, 12), kind))
        parts.append(_shaped(values, "energy_density", (n, 1), kind))
        return np.concatenate(parts, axis=1)


def write_d3plot(
    path: str | Path,
    nodes: ArrayLike,
    elements: Iterable[D3Elements],
    states: Iterable[D3State],
    *,
    title: str = "",
    node_ids: ArrayLike | None = None,
    part_names: Mapping[int, str] | None = None,
    precision: Literal["single", "double"] = "single",
    file_factor: int = 70,
    overwrite: bool = False,
    run_date: dt.datetime | None = None,
) -> list[Path]:
    """Write a d3plot and its numbered files in the layout `read_d3plot` reads.

    Parameters
    ----------
    path:
        The root file; the states go into ``<path>01``, ``<path>02`` ...
    nodes:
        Initial coordinates, shape (nodes, 3).
    elements:
        `D3Elements` of solids, beams and shells (at most one per type).
        Their ``nodes`` are rows of ``nodes``.
    states:
        `D3State` objects in the order of their times.
    title, node_ids, part_names:
        Model title, node IDs (default 1, 2 ...), part ID -> title.
    precision:
        ``"single"`` (4-byte words) or ``"double"``.
    file_factor:
        File length in units of 512 x 512 words, as the solver's ``x=``. A
        state that does not fit in the current file starts the next one; a
        longer one is split over several files.
    overwrite:
        Replace an existing d3plot, including its numbered files.
    run_date:
        Time of the run in the header (default: none).

    Returns
    -------
    list of Path
        The files written.

    Notes
    -----
    For tests, teaching models and edited results. Whether LS-PrePost and
    other tools open the files has not been checked.
    """
    root = Path(path)
    old = [root] if root.exists() else []
    if root.parent.is_dir():
        old += members(root)[0]
    if old:
        if not overwrite:
            raise FileExistsError(
                f"{old[0]} exists. overwrite=True replaces it and its "
                f"{len(old) - 1} numbered files."
            )
        for p in old:
            p.unlink()
    word = {"single": 4, "double": 8}[precision]
    real, whole = np.dtype(f"<f{word}"), np.dtype(f"<i{word}")
    x0 = np.asarray(nodes, dtype=np.float64)
    if x0.ndim != 2 or x0.shape[1] != 3:
        raise ValueError(f"nodes must have the shape (n, 3), not {x0.shape}.")
    ids = (
        np.arange(1, len(x0) + 1)
        if node_ids is None
        else np.asarray(node_ids, dtype=np.int64)
    )
    if len(ids) != len(x0):
        raise ValueError(f"{len(x0)} nodes but {len(ids)} node IDs.")
    given: dict[str, D3Elements] = {}
    for e in elements:
        if e.kind not in ("solid", "beam", "shell"):
            raise ValueError(f"{e.kind!r} elements cannot be written.")
        if e.kind in given:
            raise ValueError(f"Two sets of {e.kind} elements.")
        given[e.kind] = e
    all_states = list(states)
    if not given:
        raise ValueError("Give at least one set of elements.")
    parts = np.unique(np.concatenate([e.part_ids for e in given.values()]))
    parts = parts.astype(np.int64)
    first = all_states[0] if all_states else D3State(0.0, x0)
    solid = _Layered("solid", len(given.get("solid", ())), first.solid)
    shell = _Layered("shell", len(given.get("shell", ())), first.shell)
    counts = {k: len(given[k]) if k in given else 0 for k in KINDS}
    n_parts = {k: len(np.unique(given[k].part_ids)) if k in given else 0 for k in KINDS}
    if sum(n_parts.values()) != len(parts):
        raise ValueError("A part must have elements of one type only.")

    control = np.zeros(64, whole)
    raw = title.encode("latin-1", "replace")[: 10 * word].ljust(10 * word)
    control[:10] = np.frombuffer(raw, whole)
    strain = shell.strain if counts["shell"] else solid.strain
    values = {
        10: 0 if run_date is None else int(run_date.timestamp()),
        11: 1,
        15: 4,
        16: len(x0),
        17: 6,
        18: 6 + 7 * len(parts),
        20: 1,
        21: int(first.velocity is not None),
        22: int(first.acceleration is not None),
        23: counts["solid"],
        24: n_parts["solid"],
        27: solid.width,
        28: counts["beam"],
        29: n_parts["beam"],
        30: 6,
        31: counts["shell"],
        32: n_parts["shell"],
        33: shell.width,
        34: solid.history + 6 * solid.strain,
        35: shell.history,
        36: -(10000 + shell.points),
        39: 16 + len(x0) + sum(counts.values()) + 3 * len(parts),
        43: 1000,
        44: 1000,
        45: 1000,
        46: 1000,
        51: len(parts),
        56: 10000 if strain else 0,
    }
    for i, v in values.items():
        control[i] = v
    if solid.strain != strain and counts["solid"]:
        raise ValueError("Give strains for solids and shells, or for neither.")

    out = _Files(root, real, file_factor * FILE_UNIT)
    out.new_file()
    try:
        out.write(control)
        out.write(x0.astype(real).ravel())
        for kind, width, used in (("solid", 9, 8), ("beam", 6, 2), ("shell", 5, 4)):
            if counts[kind]:
                e = given[kind]
                table = np.zeros((len(e), width), whole)
                table[:, :used] = e.nodes[:, :used] + 1
                table[:, -1] = np.searchsorted(parts, e.part_ids) + 1
                out.write(table.ravel())
        out.write(_numbering(ids, given, counts, parts).astype(whole))
        _titles(out, word, real, whole, title, parts, part_names or {})
        if all_states:
            out.new_file()
        for state in all_states:
            out.state(
                _state_words(state, given, counts, parts, solid, shell, first, real)
            )
    finally:
        out.close()
    return out.paths


def _numbering(
    ids: NDArray[np.int64],
    given: Mapping[str, D3Elements],
    counts: Mapping[str, int],
    parts: NDArray[np.int64],
) -> NDArray[np.int64]:
    n = [len(ids), counts["solid"], counts["beam"], counts["shell"], 0]
    starts = np.cumsum([1, *n[:-1]])
    head = [-1, *starts[1:].tolist(), *n]
    after = 1 + sum(n)
    head += [after, after, after, len(parts), 0, len(parts)]
    blocks = [np.array(head, dtype=np.int64), ids]
    blocks += [given[k].ids for k in ("solid", "beam", "shell") if counts[k]]
    blocks += [parts, parts, np.arange(1, len(parts) + 1)]
    return np.concatenate(blocks)


def _titles(
    out: _Files,
    word: int,
    real: np.dtype[Any],
    whole: np.dtype[Any],
    title: str,
    parts: NDArray[np.int64],
    names: Mapping[int, str],
) -> None:
    def text(t: str) -> NDArray[Any]:
        return np.frombuffer(t.encode("latin-1", "replace")[:72].ljust(72), whole)

    out.write(np.array([MARKER], real))
    out.write(np.array([90001, len(parts)], whole))
    for pid in parts.tolist():
        out.write(np.concatenate([np.array([pid], whole), text(names.get(pid, ""))]))
    out.write(np.concatenate([np.array([90000], whole), text(title)]))


def _state_words(
    state: D3State,
    given: Mapping[str, D3Elements],
    counts: Mapping[str, int],
    parts: NDArray[np.int64],
    solid: _Layered,
    shell: _Layered,
    first: D3State,
    real: np.dtype[Any],
) -> NDArray[Any]:
    where = f"state at {state.time:g}"
    n_nodes = len(np.asarray(first.coordinates))
    x = np.asarray(state.coordinates, dtype=np.float64)
    if x.shape != (n_nodes, 3):
        raise ValueError(f"{where}: coordinates must have the shape ({n_nodes}, 3).")
    words: list[FloatArray] = [np.array([state.time])]
    tables = {}
    if counts["solid"]:
        tables["solid"] = solid.table(state.solid)
    if counts["beam"]:
        tables["beam"] = _shaped(state.beam, "forces", (counts["beam"], 6), where)
    if counts["shell"]:
        tables["shell"] = shell.table(state.shell)
    alive = {}
    for kind in KINDS:
        if counts[kind]:
            flag = getattr(state, kind).get("alive")
            on = (
                np.ones(counts[kind], dtype=bool)
                if flag is None
                else np.asarray(flag, dtype=bool)
            )
            if on.shape != (counts[kind],):
                raise ValueError(f"{where}: alive must have one value per {kind}.")
            alive[kind] = on
            tables[kind] = np.where(on[:, None], tables[kind], 0.0)
    internal = np.zeros(len(parts))
    if counts["shell"]:
        e = given["shell"]
        t = tables["shell"][:, shell.points * (7 + shell.history) + 8]
        w = tables["shell"][:, -1] * t * shell_area(x[e.nodes])
        internal += np.bincount(
            np.searchsorted(parts, e.part_ids), w, minlength=len(parts)
        )
    for i, pid in enumerate(parts.tolist()):
        internal[i] = state.internal_energy.get(pid, internal[i])
    kinetic, hourglass, mass = (
        np.array([m.get(pid, 0.0) for pid in parts.tolist()])
        for m in (state.kinetic_energy, state.hourglass_energy, state.mass)
    )
    total = [kinetic.sum(), internal.sum(), kinetic.sum() + internal.sum(), 0, 0, 0]
    words += [np.array(total, dtype=np.float64), internal, kinetic]
    words += [np.zeros(3 * len(parts)), mass, hourglass]
    words.append(x.ravel())
    for name in ("velocity", "acceleration"):
        if getattr(first, name) is not None:
            v = getattr(state, name)
            a = np.zeros((n_nodes, 3)) if v is None else np.asarray(v, dtype=np.float64)
            if a.shape != (n_nodes, 3):
                raise ValueError(f"{where}: {name} must have the shape ({n_nodes}, 3).")
            words.append(a.ravel())
    words += [tables[k].ravel() for k in KINDS if counts[k]]
    for kind in DELETION_ORDER:
        if counts[kind]:
            number = np.searchsorted(parts, given[kind].part_ids) + 1.0
            words.append(np.where(alive[kind], number, 0.0))
    return cast(NDArray[Any], np.concatenate(words).astype(real))
