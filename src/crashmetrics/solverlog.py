"""LS-DYNA message files: how a run ended and what the solver said.

Functions:

- `read_solver_log`: read the logs of a run folder into a `SolverLog`.

What is read
------------
- ``messag`` (SMP) or ``mes0000``, ``mes0001`` ... (MPP, all of them),
  ``d3hsp``, and the output of the job caught in a file (``*.log``,
  ``*.out``, ``*.err``, ``slurm-*``, ``*.o123`` ...).
- Every numbered message (``*** Error 40509 (SOL+509)``) with its text and
  the elements, nodes, parts, cycle and time it names.
- Why LS-DYNA stopped: end time, end cycle, a kill file, a sense switch, a
  limit (``*** termination due to ...``), or no reason at all.
- Progress lines (cycle, time, time step), elements that failed, the
  settings that can stop a run, the smallest time steps table.
- Lines of the system in the job output: killed, out of memory, time limit,
  disk full, program crash.

Files are read line by line, so a very large d3hsp is no problem. When a
file holds several runs one after the other, the last one counts.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

from crashmetrics.d3hsp import (
    _MESSAGE,
    _NUMBER,
    _TERMINATION,
    _TIMESTEP_ROW,
    TimestepElement,
    _number,
)

__all__ = ["LogMessage", "SolverLog", "SystemLine", "read_solver_log"]

_PROGRESS = re.compile(
    rf"^\s*(\d+) t\s*({_NUMBER})\s*dt\s*({_NUMBER}|nan|inf)", re.IGNORECASE
)
_IMPLICIT_STEP = re.compile(rf"^\s*BEGIN implicit .*step\s+(\d+)\s+t=\s*({_NUMBER})")
_STOP = re.compile(r"^\s*\*\*\*\s*(termination\b.*?|kill file\b.*?)[\s*]*$", re.I)
_PLAIN_ERROR = re.compile(r"^\s*\*\*\*\s*Error\s+(?!\d)(\S.*?)[\s*]*$", re.I)
_FAILED = re.compile(
    r"(solid|thick shell|tshell|shell|beam)\s+element\s+(\d+)\s+failed at time\s+"
    rf"({_NUMBER})",
    re.I,
)
_LICENSE = re.compile(
    r"license problem|license client cannot|\[license/error\]|"
    r"network task control inconsistency",
    re.I,
)
_NO_TEXT = re.compile(r"^\s*(?:expanding|contracting)\s+memory|^\s*[-=*]{5,}\s*$", re.I)
_OTHER_PROGRAM = re.compile(r"ls-?prepost|lspp\d", re.I)
_SYSTEM = (
    (
        "memory",
        re.compile(
            r"oom[-_ ]?kill|out of memory|exceeded .*memory limit|TERM_MEMLIMIT|"
            r"cannot allocate memory",
            re.I,
        ),
    ),
    (
        "time limit",
        re.compile(
            r"due to time limit|walltime .*exceeded|TERM_RUNLIMIT|"
            r"exceeded .*wall ?time",
            re.I,
        ),
    ),
    ("disk", re.compile(r"no space left on device|disk quota exceeded", re.I)),
    (
        "crash",
        re.compile(
            r"SIGSEGV|segmentation fault|forrtl: severe|SIGFPE|SIGBUS|"
            r"bad termination of one of your application processes|MPI_ABORT was",
            re.I,
        ),
    ),
    ("killed", re.compile(r"\bKilled\b|\bCANCELLED\b|TERM_OWNER|signal 9\b")),
)
_ELEMENT = re.compile(
    r"\b(?:(solid|brick|thick shell|tshell|shell|beam|discrete)\s+)?"
    r"element\s*(?:id\s*=?|number|#)?\s*(\d+)",
    re.I,
)
_NODE = re.compile(r"\bnode\s*(?:id\s*=?|number|#)?\s*(\d+)", re.I)
_PART = re.compile(r"\bpart\s*(?:id\s*=?|number|#)?\s*(\d+)", re.I)
_CYCLE = re.compile(r"\bcycle\s+(\d+)", re.I)
_TIME = re.compile(rf"\btime\s+({_NUMBER})", re.I)

_SETTINGS = {
    "termination time.": "end_time",
    "termination cycle.": "end_cycle",
    "reduction factor for minimum time step": "minimum_step_factor",
    "percent change in energy ratio for termination": "energy_limit",
    "percent change in total mass for termination": "mass_limit",
    "time step scale factor.": "scale_factor",
    "time step size for mass scaled solution": "dt2ms",
}
_KINDS = {"brick": "solid", "thick shell": "tshell"}
_LONGEST_TEXT = 14


@dataclass(frozen=True)
class LogMessage:
    """One message of the solver."""

    kind: str
    """``"error"``, ``"warning"``, or ``"stop"`` for ``*** termination due
    to ...`` and a kill file."""
    number: int
    """0 where LS-DYNA gives none."""
    code: str
    """e.g. ``"SOL+509"``: KEY input, STR and INI setting up, SOL
    calculation, IMP implicit, OTH other."""
    text: str
    elements: tuple[tuple[str, int], ...] = ()
    """(type, ID); the type is ``""`` where the message does not say it."""
    nodes: tuple[int, ...] = ()
    parts: tuple[int, ...] = ()
    cycle: int | None = None
    time: float | None = None
    file: str = ""
    line: int = 0


@dataclass(frozen=True)
class SystemLine:
    """A line that the system or the queue wrote, not LS-DYNA."""

    kind: str
    """``"memory"``, ``"time limit"``, ``"disk"``, ``"crash"`` or
    ``"killed"``."""
    text: str
    file: str


@dataclass(frozen=True)
class SolverLog:
    """What the logs of a run say. Times are in the unit of the model."""

    files: tuple[str, ...]
    banner: str = ""
    """``"normal"``, ``"error"``, or ``""`` when LS-DYNA wrote neither."""
    messages: tuple[LogMessage, ...] = ()
    """Each different message once, in the order of the log."""
    counts: dict[tuple[str, int], int] = field(default_factory=dict)
    """(kind, number) -> how often it was written."""
    system: tuple[SystemLine, ...] = ()
    license_lines: tuple[str, ...] = ()
    settings: dict[str, float] = field(default_factory=dict)
    """``end_time``, ``end_cycle``, ``minimum_step_factor``,
    ``energy_limit``, ``mass_limit``, ``scale_factor``, ``dt2ms``."""
    last_cycle: int | None = None
    last_time: float | None = None
    time_steps: tuple[tuple[int, float, float], ...] = ()
    """(cycle, time, time step) of the progress lines, at most some hundred
    of them, always with the last."""
    implicit: bool = False
    failed_elements: tuple[tuple[str, int, float], ...] = ()
    """(type, ID, time)."""
    smallest_timesteps: tuple[TimestepElement, ...] = ()
    input_file: str = ""
    """Name of the deck, without its folder."""
    runs_in_file: int = 1

    @property
    def errors(self) -> tuple[LogMessage, ...]:
        return tuple(m for m in self.messages if m.kind == "error")

    @property
    def warnings(self) -> tuple[LogMessage, ...]:
        return tuple(m for m in self.messages if m.kind == "warning")

    @property
    def stops(self) -> tuple[LogMessage, ...]:
        return tuple(m for m in self.messages if m.kind == "stop")


@dataclass
class _File:
    """One log file, or its last run."""

    banners: list[str] = field(default_factory=list)
    messages: dict[tuple[str, int, str], LogMessage] = field(default_factory=dict)
    counts: Counter[tuple[str, int]] = field(default_factory=Counter)
    system: list[tuple[str, str]] = field(default_factory=list)
    license: list[str] = field(default_factory=list)
    settings: dict[str, float] = field(default_factory=dict)
    steps: list[tuple[int, float, float]] = field(default_factory=list)
    implicit: bool = False
    implicit_last: tuple[int, float] | None = None
    problem_time: float | None = None
    failed: list[tuple[str, int, float]] = field(default_factory=list)
    smallest: list[TimestepElement] = field(default_factory=list)
    input_file: str = ""
    runs: int = 1

    @property
    def is_log(self) -> bool:
        """LS-DYNA wrote something into it."""
        return bool(
            self.banners
            or self.messages
            or self.steps
            or self.settings
            or self.license
            or self.input_file
            or self.implicit
        )


def _lines(path: Path) -> Iterator[str]:
    with path.open(encoding="utf-8", errors="replace") as fh:
        for line in fh:
            yield line.rstrip("\r\n")[:2000]


def _message(
    kind: str, number: int, code: str, body: list[str], file: str, line: int
) -> LogMessage:
    text = " ".join(" ".join(body).split())
    nodes = [int(m[1]) for m in _NODE.finditer(text)]
    if "out-of-range" in text:  # a list of nodes below the message
        nodes += [
            int(w)
            for row in body[1:]
            if re.fullmatch(r"[\s\d]+", row)
            for w in row.split()
        ]
    found = [
        (_KINDS.get((m[1] or "").lower(), (m[1] or "").lower()), int(m[2]))
        for m in _ELEMENT.finditer(text)
    ]
    cycle, time = _CYCLE.search(text), _TIME.search(text)
    return LogMessage(
        kind,
        number,
        code,
        text,
        tuple(dict.fromkeys(found)),
        tuple(dict.fromkeys(nodes)),
        tuple(dict.fromkeys(int(m[1]) for m in _PART.finditer(text))),
        int(cycle[1]) if cycle else None,
        _number(time[1]) if time else None,
        file,
        line,
    )


def _thin(steps: list[tuple[int, float, float]]) -> list[tuple[int, float, float]]:
    return steps if len(steps) < 800 else [*steps[:-1][::2], steps[-1]]


def _scan(path: Path, job: bool) -> _File:
    """Read one file. ``job``: the output of the job, where the system writes
    too."""
    out = _File()
    settings_open = True
    pending: tuple[str, int, str, int] | None = None
    body: list[str] = []
    in_table = False

    def close() -> None:
        nonlocal pending, body
        if pending is not None:
            kind, number, code, line = pending
            m = _message(kind, number, code, body, path.name, line)
            out.counts[kind, number] += 1
            key = (kind, number, m.text)
            if len(out.messages) < 20_000:
                out.messages.setdefault(key, m)
        pending, body = None, []

    for number, line in enumerate(_lines(path), 1):
        # A large d3hsp is mostly tables: plain searches first, they are fast.
        if not (
            pending is not None
            or in_table
            or job
            or "***" in line
            or " t " in line
            or "e r m i n" in line
            or "failed at" in line
            or "implicit" in line
            or "Input file:" in line
            or "Problem time" in line
            or "smallest timesteps" in line
            or "Beginning of k" in line
            or (settings_open and "..." in line)
        ):
            continue
        stripped = line.strip()
        if "Beginning of keyword reader" in line and (out.banners or out.steps):
            close()
            runs = out.runs + 1
            out = _File(runs=runs)
            settings_open = True
        if "***" in line:
            if m := _MESSAGE.match(line):
                close()
                pending = (
                    m["kind"].lower(),
                    int(m["number"]),
                    (m["code"] or "").strip(),
                    number,
                )
                body = [m["rest"].strip(" *")] if m["rest"].strip(" *") else []
                continue
            stop = _STOP.match(line)
            plain = stop or _PLAIN_ERROR.match(line)
            if plain:
                close()
                pending = ("stop" if stop else "error", 0, "", number)
                body = [plain[1].strip()]
                if _LICENSE.search(line):
                    out.license.append(stripped.strip("* "))
                continue
        progress = _PROGRESS.match(line)
        if pending is not None:
            over = progress or not stripped or len(body) >= _LONGEST_TEXT
            if over and (body or progress):
                close()
            elif not over and not _NO_TEXT.match(line):
                if not (_TERMINATION.match(line) or stripped.startswith("When error")):
                    body.append(stripped.strip("* "))
        if progress:
            step = progress[3]
            value = float(step) if step[0] in "nNiI" else _number(step)
            out.steps.append((int(progress[1]), _number(progress[2]), value))
            out.steps = _thin(out.steps)
            continue
        if not stripped:
            continue
        if stripped[0] in "NE" and (m := _TERMINATION.match(line)):
            close()
            out.banners.append("normal" if m["kind"][0] == "N" else "error")
        elif stripped.startswith("BEGIN implicit"):
            out.implicit = True
            if m := _IMPLICIT_STEP.match(line):
                out.implicit_last = int(m[1]), _number(m[2])
        elif stripped.startswith("Input file:"):
            name = re.split(r"[\\/]", stripped.split(":", 1)[1].strip())[-1]
            out.input_file = out.input_file or name
        elif stripped.startswith("Problem time"):
            if m := re.search(rf"=\s*({_NUMBER})\s*$", line):
                out.problem_time = _number(m[1])
        elif "smallest timesteps" in line:
            in_table, out.smallest = True, []
        elif in_table and (m := _TIMESTEP_ROW.match(line)):
            out.smallest.append(
                TimestepElement(
                    m["type"], int(m["eid"]), int(m["pid"]), _number(m["dt"])
                )
            )
        elif in_table and not stripped.startswith(("-", "element")):
            in_table = False
        if "failed at time" in line and (m := _FAILED.search(line)):
            kind = m[1].lower()
            out.failed.append((_KINDS.get(kind, kind), int(m[2]), _number(m[3])))
        elif settings_open and "..." in line:
            # From here on the file holds the energies of every output.
            settings_open = not stripped.startswith("kinetic energy")
            for label, name in _SETTINGS.items():
                if stripped.startswith(label) and name not in out.settings:
                    if m := re.search(rf"({_NUMBER})\s*$", line):
                        out.settings[name] = _number(m[1])
        if job and len(out.system) < 50 and not _OTHER_PROGRAM.search(line):
            for kind, pattern in _SYSTEM:
                if pattern.search(line):
                    out.system.append((kind, stripped[:200]))
                    break
        if job and _LICENSE.search(line):
            out.license.append(stripped.strip("* ")[:200])
    close()
    return out


def _named(folder: Path) -> tuple[list[Path], list[Path], list[Path]]:
    """Message files, d3hsp files and job outputs of a folder."""
    message, d3hsp, job = [], [], []
    for p in sorted(folder.iterdir()):
        name = p.name.lower()
        if not p.is_file():
            continue
        if re.fullmatch(r"(.*\.)?(messag|mes\d{4,})", name):
            message.append(p)
        elif re.fullmatch(r"(.*\.)?d3hsp", name):
            d3hsp.append(p)
        elif re.fullmatch(
            r".*\.(log|out|err)(\.txt)?|slurm-.*|.*\.[oe]\d+|.*\.(stdout|stderr)", name
        ):
            job.append(p)
    return message, d3hsp, job


def read_solver_log(folder: str | Path) -> SolverLog:
    """Read the logs of a run folder.

    The message files count first, then d3hsp, then the output of the job.
    Raises FileNotFoundError when there is none of them.
    """
    place = Path(folder)
    if not place.is_dir():
        raise FileNotFoundError(f"{folder} is not a folder.")
    used: list[str] = []
    groups: list[list[_File]] = []
    system: dict[tuple[str, str], SystemLine] = {}
    for job, paths in zip((False, False, True), _named(place), strict=True):
        group = []
        for path in paths:
            f = _scan(path, job)
            if f.is_log:
                group.append(f)
            if f.is_log or f.system:
                used.append(path.name)
            for kind, text in f.system:
                system.setdefault((kind, text), SystemLine(kind, text, path.name))
        groups.append(group)
    if not used:
        raise FileNotFoundError(
            f"No LS-DYNA log (messag, mes0000, d3hsp or the output of the job) in "
            f"{place.name}."
        )
    solver = [f for group in groups[:2] for f in group]
    every = [f for group in groups for f in group]
    # The output of the job may be of another run, so it is asked only for what
    # the system said when LS-DYNA's own files are there.
    speaking = solver or every

    banner = ""
    for group in groups:
        found = {b for f in group for b in f.banners[-1:]}
        if found:
            banner = "error" if "error" in found else "normal"
            break
    messages: dict[tuple[str, int, str], LogMessage] = {}
    counts: dict[tuple[str, int], int] = {}
    settings: dict[str, float] = {}
    for f in speaking:
        for key, m in f.messages.items():
            messages.setdefault(key, m)
        for what, n in f.counts.items():
            counts[what] = max(counts.get(what, 0), n)
    for f in speaking:
        for name, value in f.settings.items():
            settings.setdefault(name, value)

    steps = max(
        (f.steps for f in speaking), key=lambda s: s[-1][0] if s else -1, default=[]
    )
    reached: list[tuple[int | None, float]] = [(c, t) for c, t, _ in steps[-1:]]
    reached += [f.implicit_last for f in speaking if f.implicit_last]
    if not reached:  # 0 also when the calculation never began
        reached = [(None, f.problem_time) for f in speaking if f.problem_time]
    last: tuple[int | None, float | None] = max(
        reached, key=lambda r: r[1], default=(None, None)
    )
    failed = dict.fromkeys(e for f in speaking for e in f.failed)
    return SolverLog(
        files=tuple(used),
        banner=banner,
        messages=tuple(messages.values()),
        counts=counts,
        system=tuple(system.values()),
        license_lines=tuple(dict.fromkeys(x for f in every for x in f.license)),
        settings=settings,
        last_cycle=last[0],
        last_time=last[1],
        time_steps=tuple(steps),
        implicit=any(f.implicit for f in speaking),
        failed_elements=tuple(failed),
        smallest_timesteps=next(
            (tuple(f.smallest) for f in speaking if f.smallest), ()
        ),
        input_file=next((f.input_file for f in speaking if f.input_file), ""),
        runs_in_file=max((f.runs for f in speaking), default=1),
    )
