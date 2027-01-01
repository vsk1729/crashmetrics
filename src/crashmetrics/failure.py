"""Why did my run fail? The likely cause and the part to look at.

Functions:

- `diagnose_run`: diagnose the run in a folder; returns a `RunDiagnosis`.
- `main`: the ``crashmetrics-why`` command.

What is looked at
-----------------
1. **Messages** of LS-DYNA (`crashmetrics.solverlog`): how the run ended,
   its errors, and lines of the system (killed, out of memory, time limit).
2. **Energies** (glstat, matsum, sleout, as text or in binout): parts and
   contacts whose energy jumps just before the end, and where the energy
   ratio leaves its range.
3. **Time step** (glstat): whether it fell, and the element that controls it.
4. **Added mass** (glstat, matsum).
5. **Parts**: elements and nodes named in messages are looked up in the
   d3plot, else in the deck.

Each cause says how sure it is: *stated by LS-DYNA*, *stated by the
system*, or *concluded from the results*. What cannot be known from the
files is said, not guessed.

Limits
------
- The energies are only as fine as the output interval. An instability can
  grow within one interval, and then they show nothing.
- The part with the jump is where to look first. It need not be the cause.
- Everything is in the units of the model; no unit system is needed.
"""

from __future__ import annotations

import argparse
import math
import re
import sys
import time as clock
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from crashmetrics._console import plain_output
from crashmetrics._failure_causes import (
    OTHER,
    STAGES,
    SUMMARY,
    SYSTEM,
    WARNINGS,
    Rule,
    rule_for,
)
from crashmetrics._runs import RunFiles
from crashmetrics.binout import find_binout
from crashmetrics.energy_check import GlobalEnergies
from crashmetrics.loadpath import _find_file
from crashmetrics.solverlog import LogMessage, SolverLog, read_solver_log

__all__ = ["Cause", "RunDiagnosis", "Suspect", "diagnose_run", "main"]

FloatArray = NDArray[np.float64]

STATED = "stated by LS-DYNA"
SYSTEM_STATED = "stated by the system"
CONCLUDED = "concluded from the results"
UNKNOWN = "not known"

JUMP_FACTOR = 10.0
"""A jump is this many times larger than the steps before it (their 95th
percentile)."""
JUMP_SHARE = 0.1
"""... and at least this share of the energy in the model. The start of an
impact gives a part up to 8 % in one output step of healthy public runs."""
LATE = 0.8
"""A ratio that leaves its range after this share of the run is part of the
failure; earlier, it is a drift."""
RATIO_RANGE = 0.1
"""Energy ratio that has left 1 by this much."""
MASS_PERCENT = 5.0
MASS_GROWTH = 1.0
STEP_DROP = 0.5
"""The time step has fallen below this share of its usual value."""
_RECENT = 600.0
"""s: a log written later than this may belong to a run that still runs."""


@dataclass(frozen=True)
class Cause:
    """One reason why the run ended."""

    title: str
    basis: str
    """``"stated by LS-DYNA"``, ``"stated by the system"``, ``"concluded from
    the results"`` or ``"not known"``."""
    why: str
    message: str = ""
    """The first message that shows it, as LS-DYNA or the system wrote it."""
    count: int = 1
    checks: tuple[str, ...] = ()
    name: str = ""
    """Short name of a known cause, e.g. ``"negative_volume"``."""


@dataclass(frozen=True)
class Suspect:
    """A part to look at, and what points to it."""

    part_id: int
    name: str
    reasons: tuple[str, ...]
    score: int

    @property
    def label(self) -> str:
        return f"part {self.part_id}" + (f" ({self.name})" if self.name else "")


@dataclass(frozen=True)
class RunDiagnosis:
    """The result of `diagnose_run`. Times are in the unit of the model."""

    run: str
    state: str
    """``"finished"``, ``"stopped early"``, ``"error"``, ``"no ending"``
    (LS-DYNA wrote no last line: killed, crashed, or still running) or ``"no
    log"`` (only results are here)."""
    time: float | None
    """Last time reached."""
    end_time: float | None
    """Termination time of the deck."""
    cycle: int | None
    causes: tuple[Cause, ...]
    suspects: tuple[Suspect, ...]
    evidence: tuple[str, ...]
    """What the results show, one line each."""
    warnings: tuple[str, ...]
    files: tuple[str, ...]
    notes: tuple[str, ...]
    log: SolverLog

    @property
    def failed(self) -> bool:
        """The run did not reach its end."""
        return self.state != "finished"

    @property
    def cause(self) -> Cause | None:
        """The first and most likely cause."""
        return self.causes[0] if self.causes else None

    def _headline(self) -> str:
        head = {
            "finished": "finished normally",
            "stopped early": "stopped before its end",
            "error": "ERROR TERMINATION",
            "no ending": "the log just ends",
            "no log": "no log of LS-DYNA here; the results end",
        }[self.state]
        at = ""
        if self.time is not None:
            at = f" at time {self.time:.4g}"
            if self.end_time:
                share = f", {self.time / self.end_time:.0%}" if self.failed else ""
                at += f" of {self.end_time:.4g}{share}"
            if self.cycle is not None:
                at += f" (cycle {self.cycle})"
        elif self.state == "error":
            at = " before the first time step"
        return f"{self.run}: {head}{at}"

    def summary(self) -> str:
        """Plain-text answer."""
        lines = [self._headline()]
        for k, c in enumerate(self.causes):
            lines += ["", f"{'Cause' if not k else 'Also'}: {c.title} [{c.basis}]"]
            lines.append(f"  {c.why}")
            if c.message:
                more = f" ({c.count} such messages)" if c.count > 1 else ""
                lines.append(f'  "{_cut(c.message, 200)}"{more}')
        if self.suspects:
            lines += ["", "Look first at:"]
            lines += [f"  {s.label}: {'; '.join(s.reasons)}" for s in self.suspects[:5]]
        if self.evidence:
            lines += ["", "What the results show:"]
            lines += [f"  - {e}" for e in self.evidence]
        checks = list(dict.fromkeys(x for c in self.causes[:2] for x in c.checks))
        if checks:
            lines += ["", "What to check:"]
            lines += [f"  {k}. {x}" for k, x in enumerate(checks, 1)]
        if self.warnings:
            lines += ["", "Warnings of LS-DYNA:"]
            lines += [f"  - {w}" for w in self.warnings]
        if self.notes:
            lines += ["", "Notes:", *(f"  - {n}" for n in self.notes)]
        lines += ["", f"Read: {', '.join(self.files)}"]
        return "\n".join(lines)


def _cut(text: str, most: int) -> str:
    return text if len(text) <= most else text[: most - 3].rstrip() + "..."


# --- Which part --------------------------------------------------------------


@dataclass
class _Places:
    """Elements and nodes -> parts, from the d3plot or else the deck."""

    folder: Path
    deck: Path | None
    input_file: str
    within: tuple[Path, ...]
    notes: list[str]
    used: list[str]
    names: dict[int, str] = field(default_factory=dict)

    def _from_d3plot(self) -> list[tuple[str, Any, Any, Any]]:
        from crashmetrics.d3plot.reader import find_d3plot, read_d3plot

        try:
            if not find_d3plot(self.folder):
                return []
            d = read_d3plot(self.folder)
            out = []
            for kind in d.kinds:
                e = d.elements(kind)
                out.append((kind, e.ids, e.part_ids, d.node_ids[e.nodes]))
            for pid, name in d.part_names.items():
                self.names.setdefault(pid, name)
        except (OSError, ValueError, KeyError) as error:
            self.notes.append(f"The d3plot could not be used: {error}")
            return []
        self.used.append("d3plot")
        return out

    def _from_deck(self) -> list[tuple[str, Any, Any, Any]]:
        from crashmetrics.deck import elements, read_deck
        from crashmetrics.deck.model import _parts

        path = self.deck
        if path is None and self.input_file:
            path = self.folder / self.input_file
            if not path.is_file():
                return []
        if path is None:
            return []
        try:
            deck = read_deck(path, within=self.within or None)
            found = elements(deck)
        except (OSError, ValueError, KeyError) as error:
            self.notes.append(f"The deck {path.name} could not be used: {error}")
            return []
        for pid, record in _parts(deck).items():
            if record.title.strip():
                self.names.setdefault(pid, record.title.strip())
        self.used.append(path.name)
        return [(k, e.ids, e.parts, e.nodes) for k, e in found.items()]

    def find(
        self, elements: Iterable[tuple[str, int]], nodes: Iterable[int]
    ) -> tuple[dict[tuple[str, int], int], dict[int, set[int]]]:
        """(type, element) -> part, and node -> parts."""
        wanted, wanted_nodes = set(elements), set(nodes)
        at: dict[tuple[str, int], int] = {}
        around: dict[int, set[int]] = defaultdict(set)
        for source in (self._from_d3plot, self._from_deck):
            missing = wanted - at.keys()
            if not missing and wanted_nodes <= around.keys():
                break
            for kind, ids, parts, corners in source():
                asked = [i for k, i in missing if k in ("", kind)]
                for row in np.flatnonzero(np.isin(ids, asked)):
                    for k in ("", kind):
                        if (k, int(ids[row])) in missing:
                            at.setdefault((k, int(ids[row])), int(parts[row]))
                rows, _ = np.nonzero(np.isin(corners, list(wanted_nodes)))
                for row in np.unique(rows):
                    for n in corners[row]:
                        if int(n) in wanted_nodes:
                            around[int(n)].add(int(parts[row]))
        return at, dict(around)


# --- What the results show ---------------------------------------------------


@dataclass(frozen=True)
class _Jump:
    id: int
    what: str
    size: float
    """Share of the energy in the model; inf where the values are no numbers."""
    time: float


def _jumps(
    time: FloatArray, values: FloatArray, ids: Any, what: str, reference: float
) -> list[_Jump]:
    """Sudden changes in the last steps of time histories (time, id)."""
    n = len(time)
    if n < 8 or not reference > 0:
        return []
    last = max(2, math.ceil(0.05 * n))
    steps = np.diff(values, axis=0)
    out = []
    for k, i in enumerate(int(i) for i in ids):
        column, step = values[:, k], np.abs(steps[:, k])
        bad = np.flatnonzero(~np.isfinite(column[-last:]))
        before = step[:-last]
        before = before[np.isfinite(before)]
        if not len(before):
            continue
        if len(bad):
            if np.isfinite(column[: n - last]).all():
                out.append(_Jump(i, what, math.inf, float(time[n - last + bad[0]])))
            continue
        row = n - 1 - last + int(np.argmax(step[-last:]))
        size = float(step[row])
        usual = float(np.percentile(before, 95))
        if size > JUMP_FACTOR * usual and size > JUMP_SHARE * reference:
            out.append(_Jump(i, what, size / reference, float(time[row + 1])))
    return out


def _reference(g: GlobalEnergies) -> float:
    """Energy in the model before the last steps, which may have blown up."""
    n = max(1, len(g.time) - max(2, math.ceil(0.05 * len(g.time))))
    parts = [g.kinetic, g.internal]
    if g.total is not None:
        parts.append(g.total)
    early = np.abs(np.concatenate([p[:n] for p in parts]))
    return float(np.max(early[np.isfinite(early)], initial=0.0))


def _controlling(run: RunFiles, g: GlobalEnergies) -> tuple[str, int, int | None]:
    """Element that controls the last time step: type, ID, part."""
    path = _find_file(run.folder, "glstat")
    if path is not None and run.used.get("glstat") == path.name:
        line = re.compile(r"is controlled by\s+(\D+?)\s+(\d+)\s+of part\s+(\d+)")
        found = None
        with path.open(encoding="utf-8", errors="replace") as fh:
            for text in fh:
                if "is controlled by" in text:
                    found = line.search(text) or found
        if found:
            return found[1], int(found[2]), int(found[3])
    element = g.extra.get("ts_element")
    if element is not None and np.isfinite(element[-1]):
        part = g.extra.get("ts_part")
        known = part is not None and np.isfinite(part[-1]) and part[-1] > 0
        pid = int(part[-1]) if known and part is not None else None
        return "element", int(element[-1]), pid
    return "", 0, None


@dataclass
class _Findings:
    """What points to which part, collected."""

    evidence: list[str] = field(default_factory=list)
    reasons: dict[int, list[str]] = field(default_factory=lambda: defaultdict(list))
    score: Counter[int] = field(default_factory=Counter)
    names: dict[int, str] = field(default_factory=dict)
    unstable: bool = False
    mass: bool = False
    step: bool = False

    def point(self, part: int, reason: str, score: int) -> None:
        self.reasons[part].append(reason)
        self.score[part] += score

    def label(self, part: int) -> str:
        name = self.names.get(part, "")
        return f"part {part}" + (f" ({name})" if name else "")


def _share(size: float) -> str:
    if math.isinf(size):
        return "is no longer a number"
    return f"jumps by {size:.0%} of the energy in the model"


def _look_at_energies(run: RunFiles, found: _Findings) -> None:
    g = run.glstat
    if g is None:
        return
    reference = _reference(g)
    ratio = g.ratio()
    outside = ~(np.abs(ratio - 1.0) <= RATIO_RANGE)  # also where it is NaN
    if outside[-1]:
        inside = np.flatnonzero(~outside)
        first = int(inside[-1]) + 1 if len(inside) else 0
        last = ratio[-1]
        value = f"{last:.3g}" if np.isfinite(last) else "no number"
        text = (
            f"The energy ratio leaves 1 at time {g.time[first]:.4g} and is {value} at "
        )
        text += "the end"
        if first >= LATE * (len(ratio) - 1) or not np.isfinite(last):
            text += ": the run was already wrong before it stopped."
            found.unstable = True
        else:
            text += ", but it drifted for long: check the run from there on."
        found.evidence.append(text)
    jumps: list[_Jump] = []
    p = run.matsum
    if p is not None:
        for what, values in (
            ("internal energy", p.internal),
            ("kinetic energy", p.kinetic),
            ("hourglass energy", p.hourglass),
        ):
            if values is not None:
                jumps += _jumps(p.time, values, p.part_ids, what, reference)
    jumps.sort(key=lambda j: -j.size)
    for k, j in enumerate(jumps[:4]):
        found.evidence.append(
            f"The {j.what} of {found.label(j.id)} {_share(j.size)} at time "
            f"{j.time:.4g}."
        )
        found.point(j.id, f"its {j.what} jumps at the end", 2 if k == 0 else 1)
    contacts = run.output("sleout")
    if contacts is not None:
        energy = sum(
            np.nan_to_num(contacts.data[c])
            for c in ("surfa_energy", "surfb_energy")
            if c in contacts.data
        )
        if isinstance(energy, np.ndarray):
            sliding = _jumps(
                contacts.time, energy, contacts.ids, "contact energy", reference
            )
            for j in sorted(sliding, key=lambda j: -j.size)[:2]:
                name = contacts.names.get(j.id, "")
                label = f"contact {j.id}" + (f" ({name})" if name else "")
                found.evidence.append(
                    f"The energy of {label} {_share(j.size)} at time {j.time:.4g}."
                )
                jumps.append(j)
    if jumps:
        found.unstable = True
    elif not found.unstable and len(g.time) >= 8:
        found.evidence.append(
            f"The energies look normal up to the last output at time {g.time[-1]:.4g}. "
            "If the trouble grew after it, only a finer output near the end shows it."
        )


def _look_at_time_step(run: RunFiles, log: SolverLog, found: _Findings) -> None:
    if log.implicit:
        return
    g = run.glstat
    series: FloatArray | None = None if g is None else g.time_step
    if series is None or not len(series):
        series = np.array([s[2] for s in log.time_steps])
    last_logged = log.time_steps[-1][2] if log.time_steps else math.nan
    good = series[np.isfinite(series)]
    if len(good) < 3:
        return
    usual = float(np.median(good[:-1]))
    last = float(good[-1])
    if np.isfinite(last_logged) and last_logged < last:
        last = last_logged
    if not usual > 0 or last >= STEP_DROP * usual:
        return
    found.step = True
    kind, element, part = ("", 0, None) if g is None else _controlling(run, g)
    who = ""
    if element:
        who = f" {kind.capitalize()} {element}"
        who += f" of {found.label(part)} controls it." if part else " controls it."
        if part:
            found.point(part, "it controls the time step at the end", 1)
    if last <= 0:
        found.evidence.append(
            f"The last time step is {last:.3g}: not possible in a sound run.{who}"
        )
        found.unstable = True
    else:
        found.evidence.append(
            f"The time step falls from {usual:.3g} to {last:.3g} at the end.{who}"
        )


def _look_at_mass(run: RunFiles, found: _Findings) -> None:
    g = run.glstat
    if g is None or g.added_mass_percent is None:
        return
    percent = g.added_mass_percent[np.isfinite(g.added_mass_percent)]
    if not len(percent):
        return
    first, last = float(percent[0]), float(percent[-1])
    if last <= MASS_PERCENT and last - first <= MASS_GROWTH:
        return
    found.mass = last - first > MASS_PERCENT
    text = (
        f"Mass scaling has added {last:.3g} % to the model mass ({first:.3g} % at the "
        "start)."
    )
    p = run.matsum
    if p is not None and p.added_mass is not None:
        end = np.nan_to_num(p.added_mass[-1])
        k = int(np.argmax(end))
        if end[k] > 0:
            part = int(p.part_ids[k])
            text += f" Most of it is in {found.label(part)}."
            found.point(part, "it has most of the added mass", 1)
    found.evidence.append(text)


def _plural(n: int, one: str) -> str:
    return f"{n} {one}" + ("" if n == 1 else "s")


def _look_at_messages(
    log: SolverLog, places: _Places, found: _Findings, messages: Sequence[LogMessage]
) -> None:
    """Parts of the elements and nodes that messages and failure lines name."""
    elements = list(dict.fromkeys(e for m in messages for e in m.elements))
    nodes = list(dict.fromkeys(n for m in messages for n in m.nodes))
    failed = [(kind.lower(), i) for kind, i, _ in log.failed_elements]
    at, around = (
        ({}, {})
        if not (elements or nodes or failed)
        else places.find([*elements, *failed[:5000]], nodes[:5000])
    )
    for pid, name in places.names.items():
        found.names.setdefault(pid, name)
    of_parts = Counter(at[e] for e in elements if e in at)
    for part, n in of_parts.most_common(5):
        found.point(part, f"{_plural(n, 'element')} named in the messages", 4)
    for m in messages:
        for part in m.parts:
            if part not in of_parts:
                found.point(part, "named in a message", 4)
                of_parts[part] += 1
    near = Counter(p for n in nodes for p in around.get(n, ()))
    for part, n in near.most_common(5):
        found.point(part, f"has {_plural(n, 'node')} named in the messages", 3)
    lost = [e for e in elements if e not in at]
    if lost:
        names = ", ".join(f"{kind or 'element'} {i}" for kind, i in lost[:5])
        found.evidence.append(
            f"The part of {names}{' ...' if len(lost) > 5 else ''} is not known: there "
            "is no d3plot or deck here that has it. Give the deck to see it."
        )
    if failed:
        parts = Counter(at[e] for e in failed if e in at)
        where = ", ".join(f"{n} in {found.label(p)}" for p, n in parts.most_common(3))
        found.evidence.append(
            f"{_plural(len(failed), 'element')} failed and "
            f"{'was' if len(failed) == 1 else 'were'} deleted before the end"
            + (f" ({where})." if where else ".")
        )


# --- Causes ------------------------------------------------------------------


def _first(messages: Iterable[LogMessage]) -> list[LogMessage]:
    """In the order they happened: by cycle where it is given."""
    known = list(messages)
    return sorted(known, key=lambda m: m.cycle if m.cycle is not None else -1)


def _message_causes(log: SolverLog, messages: Sequence[LogMessage]) -> list[Cause]:
    groups: dict[str, list[LogMessage]] = {}
    rules: dict[str, Rule | None] = {}
    for m in messages:
        rule = rule_for(m.number, m.text)
        other = f"{m.kind} {m.number or m.text}"
        name = rule.name if rule else other
        groups.setdefault(name, []).append(m)
        rules[name] = rule
    causes = []
    for name, members in groups.items():
        rule, m = rules[name], members[0]
        count = len(members)
        words = m.text
        if m.number:
            code = f" ({m.code})" if m.code else ""
            words = f"{m.kind.capitalize()} {m.number}{code}: {m.text}"
        if rule is not None:
            why = rule.why
            if name == "negative_volume" and m.cycle is not None and m.cycle <= 10:
                why += (
                    " It happened at the very start, so the mesh, the IDs or the units "
                    "are wrong rather than the crash."
                )
            causes.append(
                Cause(rule.title, STATED, why, words, count, rule.checks, name)
            )
            continue
        stage = m.code.split("+")[0].upper()
        title, why = STAGES.get(stage, ("Error of LS-DYNA", ""))
        why += " crashmetrics does not know this message: read its text."
        check = "Search the message text in the LS-DYNA manual and support pages."
        causes.append(Cause(title, STATED, why.strip(), words, count, (check,)))
    return causes


def _other(name: str, basis: str, message: str = "") -> Cause:
    title, why, checks = OTHER[name]
    return Cause(title, basis, why, message, 1, checks, name)


def _stop_cause(log: SolverLog) -> Cause | None:
    """A stop that somebody wanted."""
    for m in log.stops:
        if "sense switch" in m.text or "kill file" in m.text:
            return _other("stopped_by_hand", STATED, m.text)
        if "cycle reached" in m.text:
            return _other("cycle_limit", STATED, m.text)
    return None


def _system_cause(log: SolverLog) -> Cause | None:
    for kind in SYSTEM:  # the most telling first
        for line in log.system:
            if line.kind == kind:
                title, why, checks = SYSTEM[kind]
                return Cause(
                    title,
                    SYSTEM_STATED,
                    why,
                    line.text,
                    1,
                    checks,
                    kind.replace(" ", "_"),
                )
    return None


def _started(log: SolverLog) -> bool:
    return log.last_time is not None


def _license_cause(log: SolverLog) -> Cause | None:
    """Licence lines are also written by runs that then start, so they count
    only when nothing else happened."""
    if not log.license_lines or _started(log) or log.settings:
        return None
    rule = rule_for(70022, "")
    assert rule is not None
    return Cause(
        rule.title,
        STATED,
        rule.why,
        log.license_lines[0],
        len(log.license_lines),
        rule.checks,
        rule.name,
    )


def _concluded(found: _Findings) -> Cause | None:
    """A cause from the results alone."""
    if found.mass:
        return _other("mass_increase", CONCLUDED)
    if found.unstable:
        return _other("unstable", CONCLUDED)
    if found.step:
        return _other("time_step", CONCLUDED)
    return None


def _newest(folder: Path) -> float:
    """Age of the newest file, s."""
    times = [p.stat().st_mtime for p in folder.iterdir() if p.is_file()]
    return clock.time() - max(times, default=0.0)


def _state(log: SolverLog) -> str:
    end, last = log.settings.get("end_time"), log.last_time
    early = _stop_cause(log) is not None
    if log.banner == "normal":
        short = bool(end and last is not None and last < 0.99 * end)
        small = any(m.number == 40041 for m in log.warnings)
        return "stopped early" if early or short or small else "finished"
    if early:
        return "stopped early"
    return "error" if log.banner == "error" or log.errors else "no ending"


def _warning_lines(counts: Mapping[tuple[str, int], int], log: SolverLog) -> list[str]:
    lines = []
    texts = {m.number: m.text for m in reversed(log.warnings)}
    ranked = sorted(
        ((n, c) for (kind, n), c in counts.items() if kind == "warning"),
        key=lambda item: (item[0] not in WARNINGS, -item[1]),
    )
    said: dict[str, list[str]] = {}
    for n, c in ranked:
        meaning = WARNINGS.get(n) or f'"{_cut(texts.get(n, ""), 90)}"'
        said.setdefault(meaning, []).append(f"{n} ({c}x)")
    for meaning, numbers in said.items():
        lines.append(f"{', '.join(numbers)}: {meaning}")
    more = [f"... {len(lines) - 8} more kinds"] if len(lines) > 8 else []
    return [*lines[:8], *more]


def diagnose_run(
    run: str | Path,
    deck: str | Path | None = None,
    *,
    name: str | None = None,
    within: Iterable[str | Path] = (),
) -> RunDiagnosis:
    """Find out why an LS-DYNA run ended, and which part to look at.

    Parameters
    ----------
    run:
        Run folder with ``messag``, ``mes0000`` ..., ``d3hsp`` or the output
        of the job, and as much as there is of glstat, matsum, sleout (or
        binout) and d3plot.
    deck:
        Keyword deck, to find the part of an element when there is no d3plot.
        By default the input file named in the log, if it is in the folder.
    name:
        Name of the run in the answer (default: the folder name).
    within:
        Folders that include files of the deck may be read from (default:
        anywhere).
    """
    folder = Path(run)
    try:
        log = read_solver_log(folder)
        state = _state(log)
    except FileNotFoundError:
        if not folder.is_dir() or (
            _find_file(folder, "glstat") is None and not find_binout(folder)
        ):
            raise
        log, state = SolverLog(files=()), "no log"
    last_time = log.last_time
    notes: list[str] = []
    if log.runs_in_file > 1:
        notes.append(
            f"The log holds {log.runs_in_file} runs one after the other; this is the "
            "last one."
        )
    found = _Findings()
    used: list[str] = []
    messages: list[LogMessage] = []
    causes: list[Cause] = []
    with RunFiles(folder) as files:
        if state != "finished":
            p = files.matsum
            if p is not None:
                found.names.update({i: n for i, n in p.part_names.items() if n})
            messages = _first(
                [
                    m
                    for m in (*log.errors, *log.stops, *log.warnings)
                    if m.number not in SUMMARY
                    and "termination time" not in m.text
                    and (m.kind != "warning" or m.number == 40041)
                ]
            )
            stop = _stop_cause(log)
            if stop is not None:
                messages = [m for m in messages if m.text != stop.message]
            places = _Places(
                folder,
                None if deck is None else Path(deck),
                log.input_file,
                tuple(Path(w) for w in within),
                notes,
                used,
            )
            _look_at_messages(log, places, found, messages)
            if _started(log) or files.glstat is not None:
                _look_at_energies(files, found)
                _look_at_time_step(files, log, found)
            causes = _message_causes(log, messages)
            if not causes and stop is not None:
                causes.append(stop)
            elif stop is not None:
                causes.insert(0, stop)
            outside = _license_cause(log) or (
                _system_cause(log) if state != "stopped early" else None
            )
            if outside is not None and not any(c.name == outside.name for c in causes):
                causes.append(outside)
        _look_at_mass(files, found)
        if state != "finished":
            guess = _concluded(found)
            hidden = {
                "mass_increase",
                "unstable",
                "out_of_range",
                "negative_volume",
                "sound_speed",
                "energy_ratio",
                "time_step_limit",
            }
            if guess is not None and not any(c.name in hidden for c in causes):
                causes.append(guess)
        notes += files.notes
        if state == "no log" and files.glstat is not None:
            last_time = float(files.glstat.time[-1])
        used = [*log.files, *dict.fromkeys(files.used.values()), *used]
    if state == "no ending" and not any(c.basis != CONCLUDED for c in causes):
        recent = _newest(folder) < _RECENT
        causes.insert(0, _other("running" if recent else "no_ending", UNKNOWN))
    elif state != "finished" and not causes:
        names = {"error": "no_reason", "no log": "no_log"}
        why = names.get(state, "ended_early")
        causes.append(_other(why, UNKNOWN))
    suspects = (
        tuple(
            Suspect(part, found.names.get(part, ""), tuple(found.reasons[part]), score)
            for part, score in sorted(found.score.items(), key=lambda s: (-s[1], s[0]))
        )
        if state != "finished"
        else ()
    )
    return RunDiagnosis(
        run=name or folder.resolve().name,
        state=state,
        time=last_time,
        end_time=log.settings.get("end_time"),
        cycle=log.last_cycle,
        causes=tuple(causes),
        suspects=suspects,
        evidence=tuple(found.evidence),
        warnings=tuple(_warning_lines(log.counts, log)),
        files=tuple(dict.fromkeys(used)),
        notes=tuple(dict.fromkeys(notes)),
        log=log,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """``crashmetrics-why RUN``: why an LS-DYNA run ended. Exit code 0: it
    finished; 1: it did not; 2: nothing to read."""
    plain_output()
    parser = argparse.ArgumentParser(
        prog="crashmetrics-why",
        description="Why did this LS-DYNA run fail? Reads its messages, energies, time "
        "step and added mass, and names the likely cause and part.",
    )
    parser.add_argument("runs", nargs="+", help="run folders")
    parser.add_argument("--deck", help="keyword deck, to find the part of an element")
    args = parser.parse_args(argv)
    code = 0
    for k, run in enumerate(args.runs):
        if k:
            print("\n" + "-" * 72 + "\n")
        try:
            result = diagnose_run(run, args.deck)
        except (OSError, ValueError) as error:
            print(f"ERROR: {error}", file=sys.stderr)
            code = 2
            continue
        print(result.summary())
        code = max(code, int(result.failed))
    return code
