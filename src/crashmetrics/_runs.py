"""Shared by the report and the MCP server: unit systems, the outputs of a
run folder, filtering of node signals."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from numpy.typing import NDArray

from crashmetrics.binout import Binout, find_binout, read_binout
from crashmetrics.d3hsp import D3hsp, read_d3hsp
from crashmetrics.energy_check import GlobalEnergies, PartEnergies
from crashmetrics.loadpath import _find_file
from crashmetrics.lsdyna import read_glstat, read_matsum
from crashmetrics.lsdyna_ascii import AsciiOutput, parse_ascii, read_ascii
from crashmetrics.signals import cfc_filter, resample_uniform

FloatArray = NDArray[np.float64]
T = TypeVar("T")

ACCELERATION_UNIT = {
    "mm-ms-kg": "mm/ms^2",
    "mm-s-t": "mm/s^2",
    "mm-s-kg": "mm/s^2",
    "m-s-kg": "m/s^2",
}
"""Unit system -> unit of an acceleration, for `crashmetrics.signals.to_g`."""
SPEED_TO_M_S = {"mm-ms-kg": 1.0, "mm-s-t": 1e-3, "mm-s-kg": 1e-3, "m-s-kg": 1.0}
LENGTH_TO_MM = {"mm-ms-kg": 1.0, "mm-s-t": 1.0, "mm-s-kg": 1.0, "m-s-kg": 1000.0}

LONGEST = 5.0
"""Longest record to filter or rate, s. A run read in the wrong unit system
is 1000 times too long, and rating it would take hours."""


def unit_warning(end_time: float, unit_system: str, option: str = "unit_system") -> str:
    """What is odd about an end time (model units) for a unit system, or ``""``.
    ``option``: what the user has to change."""
    in_ms = unit_system == "mm-ms-kg"
    if in_ms and 0 < end_time < 1:
        looks, better = "seconds", "mm-s-t or m-s-kg"
    elif not in_ms and end_time > 5:
        looks, better = "milliseconds", "mm-ms-kg"
    else:
        return ""
    return (
        f"the data end at {end_time:.4g}, which looks like {looks}, but {unit_system} "
        f"was used. The values may be wrong; repeat with {option} {better}."
    )


def check_length(seconds: float) -> None:
    """Raise for a record that is too long to be a crash signal."""
    if seconds > LONGEST:
        raise ValueError(
            f"The record is {seconds:.4g} s long, too long for a crash signal "
            f"({LONGEST:g} s). Check unit_system: mm-ms-kg is the one with "
            "milliseconds."
        )


def filtered(
    time: FloatArray, values: FloatArray, cfc: float
) -> tuple[FloatArray, FloatArray]:
    """A signal (time in s) filtered on an even time step (10 kHz, or its own
    rate if higher); unchanged for ``cfc`` 0."""
    if not cfc:
        return time, values
    if len(time) < 3:
        raise ValueError(f"{len(time)} samples are too few to filter.")
    check_length(float(time[-1] - time[0]))
    step = float(np.median(np.diff(time)))
    t, v = resample_uniform(time, values, max(10_000.0, round(1.0 / step)))
    return t, cfc_filter(t, v, cfc)


class RunFiles:
    """The outputs of a run folder, each read once when asked for, from its
    text file or else from binout.

    A file that is missing gives None. So does one that cannot be read, with a
    line in ``notes``.
    """

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        if not self.folder.is_dir():
            raise FileNotFoundError(f"{self.folder} is not a folder.")
        self.notes: list[str] = []
        self.used: dict[str, str] = {}
        """Output -> name of the file it was read from."""
        self._read: dict[str, Any] = {}
        self._opened: Binout | None = None
        self._binout_files = find_binout(self.folder)

    def close(self) -> None:
        """Close the binout files."""
        if self._opened is not None:
            self._opened.close()

    def __enter__(self) -> RunFiles:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def binout(self) -> Binout | None:
        if self._opened is None and self._binout_files:
            files, self._binout_files = self._binout_files, []
            try:
                self._opened = read_binout(files)
            except (OSError, ValueError) as error:
                self.notes.append(f"{files[0].name} could not be read: {error}")
        return self._opened

    def _get(
        self,
        kind: str,
        text: Callable[[Path], T],
        binary: Callable[[Binout], T] | None,
        key: str = "",
    ) -> T | None:
        name = key or kind
        if name in self._read:
            return self._read[name]  # type: ignore[no-any-return]
        value: T | None = None
        path = _find_file(self.folder, kind)
        if path is not None:
            try:
                value = text(path)
                self.used[kind] = path.name
            except (OSError, ValueError) as error:
                self.notes.append(f"{path.name} could not be read: {error}")
        if value is None and binary is not None:
            source = self.binout
            if source is not None and kind in source:
                try:
                    value = binary(source)
                    self.used[kind] = source.files[0].name
                except (OSError, ValueError, KeyError) as error:
                    self.notes.append(f"{kind} in binout could not be read: {error}")
        self._read[name] = value
        return value

    @property
    def d3hsp(self) -> D3hsp | None:
        return self._get("d3hsp", read_d3hsp, None)

    @property
    def glstat(self) -> GlobalEnergies | None:
        return self._get("glstat", read_glstat, lambda b: b.glstat())

    @property
    def matsum(self) -> PartEnergies | None:
        return self._get("matsum", read_matsum, lambda b: b.matsum())

    def output(self, kind: str, ids: Iterable[int] | None = None) -> AsciiOutput | None:
        """``secforc``, ``swforc``, ``nodout`` ...; None if it has no state.

        ``ids``: only these entities of a text file (faster for a large
        nodout)."""
        wanted = None if ids is None else sorted(set(ids))
        out = self._get(
            kind,
            lambda p: read_ascii(p, kind, wanted),
            lambda b: b.output(kind),
            f"{kind} {wanted}",
        )
        if out is None or len(out):
            return out
        note = f"{self.used.get(kind, kind)} holds no output that could be read"
        if note not in self.notes:
            self.notes.append(note)
        self.used.pop(kind, None)
        return None

    def node_names(self) -> dict[int, str]:
        """The nodes in nodout with their titles, without reading all of a
        text file that can be large."""
        path = _find_file(self.folder, "nodout")
        if path is None:
            out = self.output("nodout")
        else:
            lines: list[str] = []
            states = 0
            with path.open(encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    # A state has a second table with the rotations.
                    states += "at time" in line
                    if states > 2:
                        break
                    lines.append(line)
            try:
                out = parse_ascii("".join(lines), "nodout")
            except ValueError:
                return {}
        return {} if out is None else {i: out.names.get(i, "") for i in out.ids}
