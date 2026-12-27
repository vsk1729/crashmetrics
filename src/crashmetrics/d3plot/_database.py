"""The files of a run: where the states are, and reading blocks of them."""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from crashmetrics.d3plot._layout import (
    FILE_UNIT,
    MARKER,
    Layout,
    UnsupportedD3plot,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

_CHUNK = 1 << 22
"""Words read at a time from large blocks."""


class Database:
    """Layout, times and positions of the states of one d3plot."""

    def __init__(self, root: Path) -> None:
        self.path = root
        self.layout = Layout(root)
        self.family = self.layout.family
        self.titles = self.layout.read_titles()
        self.notes: list[str] = list(self.layout.notes)
        self.times: list[float] = []
        self.places: list[tuple[int, int]] = []
        """File and first word of every state."""
        self._length = 0
        self._find_states()

    def _word(self, file: int, pos: int) -> float:
        return float(self.family.read(file, pos, 1)[0])

    def _plausible(self, file: int, pos: int, length: int, after: float) -> bool:
        """Can a state of this length start here? Its time goes on and its
        deletion table (behind the element data) holds whole numbers."""
        family, layout = self.family, self.layout
        room = family.available(file, 0) if pos == 0 else family.sizes[file] - pos
        if room < length:
            return False
        t = self._word(file, pos)
        if not (math.isfinite(t) and t >= after):
            return False
        if layout.deletion == 2:
            n = min(sum(layout.counts.values()), 4096)
            table = family.read(file, pos + layout.deletion_start, n)
            with np.errstate(invalid="ignore"):
                return bool(np.all((table >= 0) & (table == np.floor(table))))
        if "coordinates" in layout.nodal:
            start = layout.nodal["coordinates"][0]
            x = family.read(file, pos + start, min(3 * layout.n_nodes, 4096))
            return bool(np.all(np.isfinite(x)) and np.all(np.abs(x) < 1e15))
        return True

    def _marker(self, file: int, pos: int) -> int | None:
        """Position of the first end marker from ``pos`` on, in one file."""
        size = self.family.sizes[file]
        for first in range(pos, size, _CHUNK):
            data = self.family.read(file, first, min(_CHUNK, size - first))
            hits = np.flatnonzero(data == MARKER)
            if len(hits):
                return first + int(hits[0])
        return None

    def _repeats(self, file: int, length: int) -> bool:
        """Do the states of a file follow each other at this distance, up to
        the end marker?"""
        size, pos, last, count = self.family.sizes[file], 0, 0.0, 0
        while pos < size:
            if count and self._word(file, pos) == MARKER:
                return True
            if count and pos + length > size:
                break
            if not self._plausible(file, pos, length, last):
                return False
            last = self._word(file, pos)
            count += 1
            pos += length
        # No marker behind the states: the file is full, or was cut off while a
        # state was written. A marker anywhere else means another length.
        return count > 0 and self._marker(file, 0) is None

    def _find_length(self, first: int) -> int:
        """Words per state: the sum of the known blocks, checked on the first
        file with a complete state. Runs with other solvers have more; the end
        marker shows how much."""
        known = self.layout.known_length
        for file in range(first, len(self.family.sizes)):
            if not self.family.sizes[file] or self._word(file, 0) == MARKER:
                continue
            if self._repeats(file, known):
                return known
            marker = self._marker(file, 1)
            if marker is None and self.family.available(file, 0) < known:
                continue
            for n in range((marker or 0) // known, 0, -1):
                assert marker is not None
                if marker % n == 0 and self._repeats(file, marker // n):
                    self.notes.append(
                        f"Every state holds {marker // n - known} more words than "
                        "its known data (other solvers, or an output this reader "
                        "does not know); they are skipped."
                    )
                    return marker // n
            raise UnsupportedD3plot(
                f"{self.family.files[file].name}: the states do not have the length "
                f"({known} words) that the control words give, so the file holds "
                "data this reader does not know. Please report it (no need to send "
                f"the file): control words {self.layout.control}."
            )
        return known

    def _find_states(self) -> None:
        family = self.family
        sizes, names = family.sizes, [p.name for p in family.files]
        numbers = self.layout.numbers
        missing = sorted(set(range(1, max(numbers, default=0) + 1)) - set(numbers))
        if missing:
            shown = ", ".join(f"{self.path.name}{n:02d}" for n in missing[:5])
            more = f" and {len(missing) - 5} more" if len(missing) > 5 else ""
            self.notes.append(f"Files missing from the run: {shown}{more}.")
        # The geometry can run on into the next files; the states start in the
        # file after it, or right behind it in old versions.
        file, end = family.locate(0, max(0, self.titles.end - 1))
        pos = 0
        known = self.layout.known_length
        if self.titles.states_follow:
            for start in (end + 1, -(-(end + 1) // 512) * 512):
                if start < sizes[file] and self._plausible(file, start, known, 0.0):
                    pos, self._length = start, known
                    break
        if not self._length:
            file += 1
            if file >= len(sizes):
                return
            self._length = self._find_length(file)
        length = self._length
        broken = []
        while file < len(sizes):
            size = sizes[file]
            if pos >= size or self._word(file, pos) == MARKER:
                file, pos = file + 1, 0
                continue
            # A state longer than a file starts at the front of a full one and
            # goes on in the next.
            spans = pos == 0 and length > size and size % FILE_UNIT == 0
            room = family.available(file, 0) if spans else size - pos
            if room < length or not self._plausible(file, pos, length, -math.inf):
                rest = family.read(file, pos, min(size - pos, _CHUNK))
                if np.any(rest != 0):
                    broken.append(names[file])
                file, pos = file + 1, 0
                continue
            time = self._word(file, pos)
            if self.times and time <= self.times[-1]:
                if pos:
                    # Without an end marker: states of an earlier run.
                    file, pos = file + 1, 0
                    continue
                self._restart(time, names[file])
            self.times.append(time)
            self.places.append((file, pos))
            if spans:
                file, _ = family.locate(file, length - 1)
                file, pos = file + 1, 0
            else:
                pos += length
        if broken:
            more = " ..." if len(broken) > 5 else ""
            self.notes.append(
                "Incomplete states (the run stopped while writing them) left out: "
                f"{', '.join(broken[:5])}{more}."
            )
        self._drop_empty_end()

    def _restart(self, time: float, name: str) -> None:
        """A file that goes back in time: its states replace the later ones."""
        keep = int(np.searchsorted(np.array(self.times), time, side="left"))
        if time < self.times[-1]:
            self.notes.append(
                f"{name} goes back from time {self.times[-1]:.6g} to {time:.6g}: "
                f"read as a restart, it replaces {len(self.times) - keep} "
                "earlier states. If it was left over from another run in this "
                "folder, delete it."
            )
        del self.times[keep:], self.places[keep:]

    def _drop_empty_end(self) -> None:
        """A last state whose space was made but not written: nothing alive."""
        layout = self.layout
        if layout.deletion != 2 or len(self.places) < 2:
            return
        n = sum(layout.counts.values())
        now, before = (
            np.any(self.family.read(f, p + layout.deletion_start, n) != 0)
            for f, p in (self.places[-1], self.places[-2])
        )
        if before and not now:
            self.notes.append(
                "The last state is empty (the run stopped while writing it) and "
                "left out."
            )
            del self.times[-1], self.places[-1]

    def block(
        self,
        state: int,
        start: int,
        width: int,
        rows: IntArray,
        columns: Sequence[int],
    ) -> FloatArray:
        """Rows x columns of a table in a state: ``start`` its first word,
        ``width`` words per row."""
        file, pos = self.places[state]
        columns_ = np.asarray(columns, dtype=np.int64)
        n = len(rows)
        if n == 0:
            return np.zeros((0, len(columns_)))
        order = None
        if n > 1 and np.any(np.diff(rows) < 0):
            order = np.argsort(rows, kind="stable")
            rows = rows[order]
        first, last = int(rows[0]), int(rows[-1])
        if n * 40 < last - first:
            index = start + rows[:, None] * width + columns_[None, :]
            out = self.family.pick(file, pos, index).astype(np.float64)
        else:
            out = np.empty((n, len(columns_)))
            whole = n == last - first + 1 and bool(np.all(np.diff(rows) == 1))
            step = max(1, _CHUNK // width)
            for a in range(first, last + 1, step):
                b = min(last + 1, a + step)
                i, j = (
                    (a - first, b - first) if whole else np.searchsorted(rows, (a, b))
                )
                if i == j:
                    continue
                data = self.family.read(file, pos + start + a * width, (b - a) * width)
                table = data.reshape(-1, width)
                out[i:j] = (table if whole else table[rows[i:j] - a])[:, columns_]
        if order is not None:
            back = np.empty_like(out)
            back[order] = out
            return back
        return out
