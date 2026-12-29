"""What the AI can ask crashmetrics to calculate: one method per tool.

Every method reads files of the shared folders (or takes numbers), calls
the crashmetrics function an engineer would call, and returns text. No
method writes, changes or deletes anything.
"""

from __future__ import annotations

import math
import os
import re
from collections import OrderedDict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar

import numpy as np
from numpy.typing import NDArray
from pydantic import Field

from crashmetrics import d3plot as d3
from crashmetrics import deck as dk
from crashmetrics import loadpath, quality, spotweld
from crashmetrics.binout import find_binout, read_binout
from crashmetrics.bncap import (
    PROTOCOL,
    FrontalOccupant,
    SideOccupant,
    TestResult,
    colour,
    score_frontal,
    score_side,
)
from crashmetrics.bncap_channels import (
    _convert,
    channels_from_isomme,
    frontal_occupant_from_channels,
)
from crashmetrics.bncap_report import scorecard
from crashmetrics.correlation import compare
from crashmetrics.d3hsp import read_d3hsp
from crashmetrics.features import head_features, pulse_features
from crashmetrics.homologation import check_r94_occupant, check_r95_occupant
from crashmetrics.isomme import Channel, IsoMmeTest, read_isomme
from crashmetrics.lsdyna_ascii import KINDS, AsciiOutput, detect_kind, read_run
from crashmetrics.materials.keyword import (
    KeywordDeck,
    check_gissmo,
    check_keyword,
    read_keyword,
)
from crashmetrics.materials.library import card_summary, summary_markdown
from crashmetrics.mcp_server.access import SharedFolders
from crashmetrics.mcp_server.arguments import (
    Cfc,
    ChannelName,
    Deck,
    Every,
    FrontalValues,
    Parts,
    Reference,
    Rows,
    Run,
    SideValues,
    Source,
    Units,
    UnitSystem,
)
from crashmetrics.mcp_server.label import NOTICE
from crashmetrics.pedestrian.ais100 import check_flexpli
from crashmetrics.signals import cfc_filter, resample_uniform, resultant, to_g

__all__ = ["CrashTools"]

FloatArray = NDArray[np.float64]
T = TypeVar("T")

# --- Helpers ------------------------------------------------------------------

_MS_TIME = {"mm-ms-kg"}
_ACCELERATION = {
    "mm-ms-kg": "mm/ms^2",
    "mm-s-t": "mm/s^2",
    "mm-s-kg": "mm/s^2",
    "m-s-kg": "m/s^2",
}
_SPEED_TO_M_S = {"mm-ms-kg": 1.0, "mm-s-t": 1e-3, "mm-s-kg": 1e-3, "m-s-kg": 1.0}
_DECKS = {".k", ".key", ".dyn", ".inc"}
_LISTED = 80
_SCANNED = 50_000
_CARD_LINES = 60
_LONGEST = 5.0
"""Longest record to filter or rate, s. A run read in the wrong unit system
is 1000 times too long, and rating it would take hours."""


class _Recent:
    """The last few things read, read again when a file changed."""

    def __init__(self, size: int):
        self.size = size
        self._items: OrderedDict[Any, tuple[Any, list[Path], Any]] = OrderedDict()

    @staticmethod
    def _stamp(paths: Iterable[Path]) -> list[tuple[str, int, int]]:
        out = []
        for p in paths:
            try:
                s = p.stat()
            except OSError:
                return []
            out.append((str(p), s.st_mtime_ns, s.st_size))
        return out

    def get(self, key: Any, read: Callable[[], tuple[T, list[Path]]]) -> T:
        """What ``read`` gives: (value, files it came from; none: not kept)."""
        if key in self._items:
            stamp, paths, value = self._items[key]
            if stamp and stamp == self._stamp(paths):
                self._items.move_to_end(key)
                return value  # type: ignore[no-any-return]
        fresh, paths = read()
        self._items[key] = (self._stamp(paths), paths, fresh)
        self._items.move_to_end(key)
        while len(self._items) > self.size:
            self._items.popitem(last=False)
        return fresh


@dataclass(frozen=True)
class _Signal:
    name: str
    time: FloatArray
    """s"""
    values: FloatArray
    unit: str
    note: str = ""


def _table(head: Sequence[str], rows: Iterable[Sequence[object]]) -> str:
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(str(c) for c in row) + " |" for row in lines)


def _parts(parts: Sequence[int | str] | None) -> list[int | str] | None:
    """Part numbers may come as text."""
    if not parts:
        return None
    return [int(p) if isinstance(p, str) and p.strip().isdigit() else p for p in parts]


def _more(count: int, shown: int) -> list[str]:
    return [f"... {count - shown} more"] if count > shown else []


def _unit_note(end_time: float, unit_system: str) -> str:
    """A warning when the end time does not fit the unit system."""
    in_ms = unit_system in _MS_TIME
    if in_ms and 0 < end_time < 1:
        return (
            f"CHECK THE UNITS: the data end at {end_time:.4g}, which looks like "
            f"seconds, but {unit_system} was used. The values may be wrong; repeat "
            "with unit_system mm-s-t or m-s-kg."
        )
    if not in_ms and end_time > 5:
        return (
            f"CHECK THE UNITS: the data end at {end_time:.4g}, which looks like "
            f"milliseconds, but {unit_system} was used. The values may be wrong; "
            "repeat with unit_system mm-ms-kg."
        )
    return f"Unit system: {unit_system}."


def _check_length(seconds: float) -> None:
    if seconds > _LONGEST:
        raise ValueError(
            f"The record is {seconds:.4g} s long, too long for a crash signal "
            f"({_LONGEST:g} s). Check unit_system: mm-ms-kg is the one with "
            "milliseconds."
        )


def _outputs(names: Iterable[str]) -> list[str]:
    """The LS-DYNA outputs among the file names of a folder."""
    found = set()
    for name in names:
        low = name.lower()
        for kind in ("d3hsp", "glstat", "matsum"):
            if low == kind or low.endswith("." + kind):
                found.add(kind)
        if re.search(r"(^|\.)d3plot([a-z]{2})?$", low):
            found.add("d3plot")
        elif re.search(r"(^|\.)binout\d*$", low):
            found.add("binout")
        elif low in KINDS or low.rpartition(".")[2] in KINDS:
            found.add(detect_kind(low))
    return sorted(found)


def _size(path: str) -> str:
    try:
        size = float(os.path.getsize(path))
    except OSError:
        return "?"
    for unit in ("B", "kB", "MB"):
        if size < 1000:
            return f"{size:.0f} {unit}"
        size /= 1000
    return f"{size:.1f} GB"


def _peak_as_history(force: float, sign: float = 1.0) -> tuple[FloatArray, FloatArray]:
    """A force known by its peak only: reached for an instant."""
    t = np.linspace(0.0, 0.1, 1001)
    f = np.zeros_like(t)
    f[500] = sign * abs(force)
    return t, f


def _points_table(result: TestResult) -> str:
    rows = []
    for occupant, regions in result.regions.items():
        for name, r in regions.items():
            cells = []
            for criterion, points in r.criteria.items():
                value = r.values.get(criterion)
                shown = "" if value is None else f" {value:.4g}"
                cells.append(f"{criterion}{shown}: {points:.3f}")
            rows.append(
                (occupant, name, f"{r.points:.3f}", colour(r.points), "; ".join(cells))
            )
    return _table(("Occupant", "Region", "Points", "Colour", "Value: points"), rows)


# --- The tools ----------------------------------------------------------------


class CrashTools:
    """The tools, for the files of some shared folders.

    Parameters
    ----------
    folders:
        The folders the tools may read.
    logged:
        Whether the server keeps a copy of its answers (`what_is_sent` says so).
    """

    def __init__(self, folders: SharedFolders, *, logged: bool = False):
        self.folders = folders
        self.logged = logged
        self._decks = _Recent(2)
        self._outputs_read = _Recent(6)

    # Files

    def what_is_sent(self) -> str:
        """Tell the user which data leave their computer through this server, which
        folders are shared, and how to stop it."""
        shared = ", ".join(self.folders.names)
        log = (
            "A copy of every answer is kept in the log file on the user's computer "
            "(option --log): open it to see everything that was sent."
            if self.logged
            else "No log is kept; the option --log FILE keeps a copy of every answer."
        )
        return (
            f"{NOTICE}\n\nShared folders: {shared}.\n{log}\n"
            "To stop: remove crashmetrics from the MCP servers in the settings of the "
            "AI app and restart it."
        )

    def list_files(
        self,
        contains: Annotated[
            str, Field(description="Only names that contain this text; empty: all")
        ] = "",
    ) -> str:
        """List the LS-DYNA runs, keyword decks and ISO-MME dummy tests in the shared
        folders. Use these names in the other tools."""
        runs, decks, tests = [], [], []
        seen, complete = 0, True
        wanted = contains.strip().lower()
        for root in self.folders.paths:
            for folder, below, names in os.walk(root):
                below[:] = sorted(b for b in below if not b.startswith("."))
                seen += len(names)
                if seen > _SCANNED:
                    complete = False
                    break
                here = self.folders.show(folder)
                outputs = _outputs(names)
                if outputs and wanted in here.lower():
                    runs.append(f"  {here}: {', '.join(outputs)}")
                for name in sorted(names):
                    shown = f"{here}/{name}"
                    suffix = os.path.splitext(name)[1].lower()
                    if wanted not in shown.lower():
                        continue
                    if suffix in _DECKS:
                        decks.append(f"  {shown} ({_size(os.path.join(folder, name))})")
                    elif suffix == ".mme":
                        tests.append(f"  {shown}")
        lines = [f"Shared folders: {', '.join(self.folders.names)}"]
        for title, found in (
            ("Runs", runs),
            ("Keyword files", decks),
            ("ISO-MME tests", tests),
        ):
            lines += [f"{title}: {len(found)}", *found[:_LISTED]]
            lines += [f"  {m}" for m in _more(len(found), _LISTED)]
        if not complete:
            lines.append("Not everything was searched: the shared folders are large.")
        return "\n".join(lines)

    # Before the run: keyword decks

    def _deck(self, name: str) -> dk.Deck:
        path = self.folders.file(name)

        def read() -> tuple[dk.Deck, list[Path]]:
            deck = dk.read_deck(path, within=self.folders.paths)
            missing = any("not found" in note for note in deck.notes)
            return deck, [] if missing else [f.path for f in deck.files]

        return self._decks.get(path, read)

    def deck_summary(
        self,
        deck: Deck,
        top: Rows = 20,
        unit_system: UnitSystem | None = None,
    ) -> str:
        """Parts, elements, thicknesses, materials, mass and centre of gravity of an
        LS-DYNA keyword deck, before any run (heaviest parts first). The unit system is
        found from the deck if not given."""
        d = self._deck(deck)
        summary = dk.model_summary(d, unit_system)
        return "\n".join([d.info.summary(), summary.summary(), "", summary.table(top)])

    def check_deck(self, deck: Deck, unit_system: UnitSystem | None = None) -> str:
        """Check an LS-DYNA keyword deck before running it: missing include files,
        undefined or duplicate IDs, parts in no contact, spot welds without a tied
        contact, bad elements, smallest time step."""
        return dk.check_deck(self._deck(deck), unit_system=unit_system).summary()

    def deck_load_case(self, deck: Deck, unit_system: UnitSystem | None = None) -> str:
        """What a deck will run: end time, initial velocity, walls, contacts, energy
        settings; and whether its outputs are enough for the analyses after the run."""
        d = self._deck(deck)
        return "\n\n".join(
            [
                dk.load_case(d, unit_system).summary(),
                dk.output_requirements(d, unit_system=unit_system).summary(),
            ]
        )

    def deck_time_step(
        self,
        deck: Deck,
        top: Rows = 10,
        unit_system: UnitSystem | None = None,
    ) -> str:
        """Estimated time step of a deck: the smallest elements, the smallest step of
        each part, and the mass that mass scaling would add."""
        d = self._deck(deck)
        steps = dk.time_steps(d, top, unit_system)
        titles = {p.id: p.title for p in dk.model_summary(d, unit_system).parts}
        worst = sorted(steps.by_part.items(), key=lambda item: item[1])
        rows = [(pid, titles.get(pid, ""), f"{dt:.4g}") for pid, dt in worst[:top]]
        table = _table(("Part", "Title", "Smallest time step (model units)"), rows)
        return "\n".join([steps.summary(), "", table, *_more(len(worst), len(rows))])

    def deck_cards(
        self,
        deck: Deck,
        keyword: Annotated[
            str,
            Field(
                description="Keyword or pattern: PART, SECTION_SHELL*, CONTACT_*, "
                "MAT_*, DEFINE_CURVE*"
            ),
        ],
        id: Annotated[int, Field(description="Only the card with this ID; 0: all")] = 0,
        most: Annotated[int, Field(description="Cards to show", ge=1, le=20)] = 5,
    ) -> str:
        """Show cards of a deck as they are written, to explain or correct them. Sends
        the card lines themselves."""
        d = self._deck(deck)
        found: list[str] = []
        for block in d.find(keyword if keyword.strip(" *") else "?*"):
            records = block.records()
            if not records:
                if not id:
                    found.append(self._card(block, block.lines))
                continue
            for record in records:
                numbers = [v for v in record.values.values() if isinstance(v, int)]
                if id and (not numbers or numbers[0] != id):
                    continue
                first, last = record.lines
                lines = block.lines
                if len(records) > 1 and last > first:
                    lines = [block.lines[0], *block.lines[first:last]]
                found.append(self._card(block, lines))
        if not found:
            known = sorted({b.keyword for b in d.blocks})
            what = f" with ID {id}" if id else ""
            return f"No *{keyword.lstrip('*')} card{what}. Keywords in the deck: " + (
                ", ".join(known)
            )
        return "\n\n".join(found[:most] + _more(len(found), most))

    @staticmethod
    def _card(block: dk.Block, lines: Sequence[str]) -> str:
        shown = [*lines[:_CARD_LINES], *_more(len(lines), _CARD_LINES)]
        return "\n".join([f"{block.where()}:", *shown])

    def check_material_cards(
        self, deck: Deck, unit_system: UnitSystem | None = None
    ) -> str:
        """Check the *MAT_024 (*MAT_PIECEWISE_LINEAR_PLASTICITY) and
        *MAT_ADD_DAMAGE_GISSMO cards of a deck and its include files: units, falling or
        crossing curves, missing curves; with a table of the materials."""
        d = self._deck(deck)
        cards = read_keyword("\n".join(f.text() for f in d.files) + "\n")
        checks = check_keyword(cards, unit_system=unit_system)
        if cards.gissmo:
            checks += check_gissmo(cards, unit_system=unit_system)
        if not checks:
            return "No *MAT_024 and no *MAT_ADD_DAMAGE_GISSMO card in the deck."
        lines = [c.summary() for c in checks]
        table = self._materials(cards, unit_system)
        return "\n".join(lines + (["", table] if table else []))

    @staticmethod
    def _materials(cards: KeywordDeck, unit_system: str | None) -> str:
        read = []
        for mid in cards.materials:
            try:
                read.append(cards.material(mid, unit_system))
            except (ValueError, KeyError):  # the check says what is wrong
                continue
        return summary_markdown(card_summary(read)) if read else ""

    # After the run: outputs

    def check_run(
        self,
        run: Run,
        unit_system: Units = "mm-ms-kg",
        target_mass_kg: Annotated[
            float | None, Field(description="Mass the vehicle should have, kg")
        ] = None,
    ) -> str:
        """Can this LS-DYNA run be trusted? Termination, errors and warnings (d3hsp),
        added mass, time step, energy ratio, hourglass and contact energy, as one
        pass/fail sheet."""
        folder = self.folders.run(run)
        lines = []
        end = math.nan
        log = loadpath._find_file(folder, "d3hsp")
        if log is not None:
            d3hsp = read_d3hsp(log)
            end = d3hsp.problem_time or math.nan
            text = d3hsp.summary()
            if d3hsp.input_file:  # its name is enough: the path tells who ran it
                name = re.split(r"[\\/]", d3hsp.input_file)[-1]
                text = text.replace(d3hsp.input_file, name)
            lines += [text, ""]
        sheet = quality.check_model(
            folder,
            self.folders.show(folder),
            unit_system=unit_system,
            target_mass=target_mass_kg,
        )
        return "\n".join([*lines, sheet.summary(), _unit_note(end, unit_system)])

    def load_paths(
        self, run: Run, unit_system: Units = "mm-ms-kg", top: Rows = 15
    ) -> str:
        """Which parts absorb the crash energy (matsum) and what the cross-sections
        carry (secforc): peak and mean force, impulse, times."""
        data = self._crash_run(run, unit_system)
        lines = [f"Run {data.name}"]
        end = math.nan
        if data.energies is not None:
            end = float(data.energies.time[-1])
            lines += ["", loadpath.energy_ranking(data).table(top)]
        if data.sections is not None:
            end = float(data.sections.time[-1])
            metrics = loadpath.force_metrics(loadpath.section_forces(data))
            metrics = tuple(sorted(metrics, key=lambda m: -m.peak))
            rows = [
                (
                    f"{m.name} ({m.section_id})",
                    f"{m.peak:.4g}",
                    f"{m.peak_time:.4g}",
                    f"{m.mean:.4g}",
                    f"{m.impulse:.4g}",
                )
                for m in metrics[:top]
            ]
            head = ("Section", "Peak kN", "At ms", "Mean kN", "Impulse N s")
            lines += ["", _table(head, rows), *_more(len(metrics), len(rows))]
        return "\n".join([*lines, "", _unit_note(end, unit_system)])

    def _crash_run(self, run: str, unit_system: str) -> loadpath.CrashRun:
        folder = self.folders.run(run)
        name = self.folders.show(folder)
        return loadpath.load_run(folder, name, unit_system=unit_system)

    def spot_welds(
        self,
        run: Run,
        unit_system: Units = "mm-ms-kg",
        axial_limit_kn: Annotated[
            float | None, Field(description="Axial strength of a weld, kN", gt=0)
        ] = None,
        shear_limit_kn: Annotated[
            float | None, Field(description="Shear strength of a weld, kN", gt=0)
        ] = None,
        top: Rows = 15,
    ) -> str:
        """Failed spot welds of a run (swforc): how many, when, in which order. With
        both strengths also the welds close to failure."""
        folder = self.folders.run(run)
        if (axial_limit_kn is None) != (shear_limit_kn is None):
            raise ValueError("Give both strengths, axial and shear, or none.")
        limits = None
        if axial_limit_kn is not None and shear_limit_kn is not None:
            limits = spotweld.WeldLimits(axial_limit_kn, shear_limit_kn)
        welds = spotweld.load_welds(
            folder, self.folders.show(folder), unit_system=unit_system
        )
        report = spotweld.weld_report(welds, limits=limits, top=top)
        return f"{report}\n{_unit_note(self._end(welds, unit_system), unit_system)}"

    @staticmethod
    def _end(welds: spotweld.WeldRun, unit_system: str) -> float:
        """Last time in model units (the weld times are in ms)."""
        return float(welds.time[-1]) / loadpath.UNITS[unit_system][2]

    def compare_runs(
        self,
        baseline: Run,
        variants: Annotated[
            list[str], Field(description="One or more run folders", min_length=1)
        ],
        unit_system: Units = "mm-ms-kg",
    ) -> str:
        """Compare runs with a baseline: run quality side by side, the parts that
        explain the change in energy, section forces, and new weld failures."""
        folders = [self.folders.run(name) for name in (baseline, *variants)]
        names = [self.folders.show(f) for f in folders]
        lines: list[str] = []
        ends: list[float] = []

        def section(title: str, build: Callable[[], list[str]]) -> None:
            try:
                text = build()
            except (OSError, ValueError, KeyError) as error:
                text = [f"Not compared: {_message(error)}"]
            lines.extend([f"## {title}", "", *text, ""])

        def sheets() -> list[str]:
            made = [
                quality.check_model(f, n, unit_system=unit_system)
                for f, n in zip(folders, names, strict=True)
            ]
            return [quality.quality_matrix(made)]

        def energies() -> list[str]:
            runs = [self._crash_run(str(f), unit_system) for f in folders]
            for data in (runs[0].energies, runs[0].sections):
                ends.extend([] if data is None else [float(data.time[-1])])
            seconds = max(ends) * loadpath.UNITS[unit_system][2] / 1000.0
            return [
                loadpath.compare_runs(runs[0], r, rate=seconds <= _LONGEST).summary()
                for r in runs[1:]
            ]

        def welds() -> list[str]:
            runs = [
                spotweld.load_welds(f, n, unit_system=unit_system)
                for f, n in zip(folders, names, strict=True)
            ]
            ends.append(self._end(runs[0], unit_system))
            return [spotweld.compare_welds(runs[0], r).summary() for r in runs[1:]]

        section("Run quality", sheets)
        section("Energy and section forces", energies)
        section("Spot welds", welds)
        return "\n".join([*lines, _unit_note(max(ends, default=0.0), unit_system)])

    # Channels of runs and tests

    def _output(self, folder: Path, kind: str) -> AsciiOutput:
        """One output of a run folder, from its text file or binout."""
        if kind not in KINDS:
            raise ValueError(
                f"{kind!r} has no channels to read here. Outputs with channels: "
                f"{', '.join(KINDS)}. For energies use check_run and load_paths."
            )

        def read() -> tuple[AsciiOutput, list[Path]]:
            files = [p for p in folder.iterdir() if p.is_file()]
            found = read_run(folder, [kind])
            if kind not in found:
                have = _outputs(p.name for p in files)
                raise ValueError(
                    f"No {kind} in {self.folders.show(folder)}; it has "
                    f"{', '.join(have) or 'no LS-DYNA output'}."
                )
            return found[kind], files

        return self._outputs_read.get((folder, kind), read)

    def _test(self, source: str) -> IsoMmeTest | None:
        """The ISO-MME test of a name, or None if it is not one."""
        path = self.folders.find(source)
        if path.is_dir():
            files = [p for p in path.iterdir() if p.suffix.lower() == ".mme"]
            if len(files) != 1:
                return None
            path = files[0]
        if path.suffix.lower() not in (".mme", ".zip"):
            return None
        if path.suffix.lower() == ".mme":
            self.folders.check_links(path.parent.rglob("*"))
        return read_isomme(path)

    def _signal(self, source: str, channel: str, unit_system: str) -> _Signal:
        test = self._test(source)
        if test is not None:
            return self._test_channel(test, channel)
        folder = self.folders.run(source)
        words = channel.split()
        if len(words) < 2 or words[0].lower() not in KINDS:
            raise ValueError(
                f"Channel {channel!r} is not '<output> <channel> <ID>', such as "
                "'nodout x_acceleration 1001'. list_channels shows them."
            )
        output = self._output(folder, words[0].lower())
        entity = None
        if len(words) > 2:
            if not words[2].lstrip("-").isdigit():
                raise ValueError(f"The ID in {channel!r} is not a number.")
            entity = int(words[2])
        elif len(output.ids) > 1:
            raise ValueError(
                f"{words[0]} has {len(output.ids)} entities: add the ID to {channel!r}."
            )
        values = np.asarray(output.channel(words[1], entity), dtype=float)
        title = output.name(entity) if entity is not None else ""
        ms = loadpath.UNITS[unit_system][2]
        ok = np.isfinite(values)
        if not ok.any():
            raise ValueError(f"Channel {channel!r} has no values.")
        return _Signal(
            channel + (f" ({title})" if title else ""),
            np.asarray(output.time, dtype=float)[ok] * ms / 1000.0,
            values[ok],
            "model units",
            _unit_note(float(output.time[-1]), unit_system),
        )

    @staticmethod
    def _test_channel(test: IsoMmeTest, channel: str) -> _Signal:
        found = test.find(channel.strip())
        if len(found) != 1:
            codes = [c.code for c in found] or list(test.channels)
            raise ValueError(
                f"{len(found)} channels match {channel!r}: {', '.join(codes[:20])}"
                + (" ..." if len(codes) > 20 else "")
            )
        c: Channel = found[0]
        if c.time is None:
            raise ValueError(f"Channel {c.code} has no time base.")
        values = np.asarray(c.values, dtype=float)
        ok = np.isfinite(values)
        name = f"{c.code} {c.name}".strip()
        return _Signal(name, np.asarray(c.time, dtype=float)[ok], values[ok], c.unit)

    def list_channels(
        self,
        source: Source,
        output: Annotated[
            str,
            Field(
                description="Output of a run to list in detail (nodout, secforc, "
                "rcforc ...); empty: only which outputs there are"
            ),
        ] = "",
    ) -> str:
        """List what a run's time history outputs or a dummy test (ISO-MME) contain:
        channel names, entity IDs and titles, for channel_values, compare_channels,
        head_injury and crash_pulse."""
        test = self._test(source)
        if test is not None:
            rows = [
                (c.code, c.name, c.unit, len(c.values)) for c in test.channels.values()
            ]
            title = f"ISO-MME test {test.test_number}: {test.info('Test type')}"
            table = _table(("Code", "Name", "Unit", "Samples"), rows[:200])
            return "\n".join([title, "", table, *_more(len(rows), 200)])
        folder = self.folders.run(source)
        if not output:
            names = [p.name for p in folder.iterdir()]
            have = [k for k in _outputs(names) if k in KINDS]
            binout = find_binout(folder)
            if binout:
                with read_binout(binout) as b:
                    have = sorted({*have, *(k for k in b.branches if k in KINDS)})
            if not have:
                return f"{self.folders.show(folder)} has no time history output."
            return (
                f"{self.folders.show(folder)} has: {', '.join(have)}. Give one of them "
                "as output to see its channels and IDs."
            )
        data = self._output(folder, output.strip().lower())
        ids = [
            f"  {i} {data.names[i]}" if data.names.get(i) else f"  {i}"
            for i in data.ids
        ]
        end = f"{data.time[0]:.5g} to {data.time[-1]:.5g}"
        lines = [
            f"{data.kind} of {self.folders.show(folder)}: {len(data)} states, {end}",
            f"Channels: {', '.join(data.channels)}",
            f"IDs: {len(ids)}",
            *ids[:200],
            *_more(len(ids), 200),
        ]
        example = f"{data.kind} {data.channels[0]} {data.ids[0]}" if data.ids else ""
        return "\n".join([*lines, f"Write a channel as: {example}" if example else ""])

    def channel_values(
        self,
        source: Source,
        channel: ChannelName,
        cfc: Cfc = 0,
        points: Annotated[
            int, Field(description="Points of the curve to return", ge=0, le=200)
        ] = 25,
        unit_system: Units = "mm-ms-kg",
    ) -> str:
        """Peak, minimum and curve of one channel of a run or test, for example a node
        acceleration, a section force or a chest deflection."""
        s = self._signal(source, channel, unit_system)
        t, v = self._filtered(s, cfc)
        high, low = int(np.argmax(v)), int(np.argmin(v))
        lines = [
            f"{s.name} [{s.unit}]" + (f", CFC {cfc:g}" if cfc else ""),
            f"max {v[high]:.5g} at {t[high] * 1000:.5g} ms",
            f"min {v[low]:.5g} at {t[low] * 1000:.5g} ms",
            f"last {v[-1]:.5g} at {t[-1] * 1000:.5g} ms; {len(v)} samples",
        ]
        if points:
            even = np.linspace(0, len(t) - 1, min(points, len(t))).round().astype(int)
            chosen = sorted({*even.tolist(), high, low})
            rows = [(f"{t[i] * 1000:.5g}", f"{v[i]:.5g}") for i in chosen]
            lines += ["", _table(("Time ms", "Value"), rows)]
        return "\n".join([*lines, *(["", s.note] if s.note else [])])

    @staticmethod
    def _filtered(s: _Signal, cfc: float) -> tuple[FloatArray, FloatArray]:
        """A signal filtered on an even time step (10 kHz or its own)."""
        if not cfc:
            return s.time, s.values
        if len(s.time) < 3:
            raise ValueError(f"{len(s.time)} samples are too few to filter.")
        _check_length(float(s.time[-1] - s.time[0]))
        step = float(np.median(np.diff(s.time)))
        rate = max(10_000.0, round(1.0 / step))
        t, v = resample_uniform(s.time, s.values, rate)
        return t, cfc_filter(t, v, cfc)

    def compare_channels(
        self,
        reference: Source,
        reference_channel: ChannelName,
        other: Source,
        other_channel: ChannelName,
        scale: Annotated[
            float,
            Field(
                description="Factor that brings the other curve to the unit and sign "
                "of the reference (mm/ms^2 to g: 101.97; to m/s^2: 1000)"
            ),
        ] = 1.0,
        cfc: Cfc = 0,
        start_ms: float | None = None,
        end_ms: float | None = None,
        unit_system: Units = "mm-ms-kg",
    ) -> str:
        """Compare two curves, for example a test (reference) and the CAE run (other):
        ISO/TS 18571 rating and grade, corridor and cross-correlation rating, peak and
        timing errors."""
        a = self._signal(reference, reference_channel, unit_system)
        b = self._signal(other, other_channel, unit_system)
        ta, va = self._filtered(a, cfc)
        tb, vb = self._filtered(b, cfc)
        start = None if start_ms is None else start_ms / 1000.0
        end = None if end_ms is None else end_ms / 1000.0
        first = max(ta[0], tb[0], *([] if start is None else [start]))
        last = min(ta[-1], tb[-1], *([] if end is None else [end]))
        _check_length(float(last - first))
        result = compare(
            ta, va, vb * scale, comparison_time=tb, t_start=start, t_end=end
        )
        peaks = [
            f"{label}: {s.name} [{unit}], largest {v[i]:.5g} at {t[i] * 1000:.5g} ms"
            for label, s, unit, t, v in (
                ("Reference", a, a.unit, ta, va),
                ("Other", b, f"{b.unit} x {scale:g}", tb, vb * scale),
            )
            for i in [int(np.argmax(np.abs(v)))]
        ]
        notes = dict.fromkeys(s.note for s in (a, b) if s.note)
        return "\n".join([*peaks, result.summary(), *notes])

    def head_injury(
        self,
        source: Source,
        head: Annotated[
            str,
            Field(
                description="Run: node ID of the head in nodout. ISO-MME test: code of "
                "the head's x acceleration. Empty: the only node or head"
            ),
        ] = "",
        unit_system: Units = "mm-ms-kg",
    ) -> str:
        """HIC15, HIC36, 3 ms clip and peak resultant acceleration of a dummy head or
        headform (each axis filtered with CFC 1000)."""
        test = self._test(source)
        if test is not None:
            name, step, axes = self._test_head(test, head)
            note = ""
        else:
            name, step, axes, note = self._node_head(source, head, unit_system)
        t = axes[0][0]
        a = resultant(*(v for _, v in axes))
        f = head_features(t, a, shape=False)
        hic36 = f["head_hic36"]
        rows = [
            ("HIC15", f"{f['head_hic15']:.4g}"),
            ("HIC15 from", f"{f['head_hic15_t1_ms']:.4g} ms"),
            ("HIC15 to", f"{f['head_hic15_t2_ms']:.4g} ms"),
            ("HIC36", f"{hic36:.4g}" if hic36 == hic36 else "record under 36 ms"),
            ("3 ms clip", f"{f['head_a3ms']:.4g} g"),
            ("Peak", f"{f['head_peak_g']:.4g} g at {f['head_t_peak_ms']:.4g} ms"),
        ]
        lines = [f"Head {name}, resultant, CFC 1000", _table(("Result", "Value"), rows)]
        if step > 1.05e-4:
            lines.append(
                f"CHECK THE OUTPUT INTERVAL: one value every {step * 1000:.3g} ms. "
                "SAE J211 needs 0.1 ms or less for the head; HIC can be wrong."
            )
        return "\n".join([*lines, *([note] if note else [])])

    @staticmethod
    def _test_head(
        test: IsoMmeTest, head: str
    ) -> tuple[str, float, list[tuple[FloatArray, FloatArray]]]:
        given = head.strip()
        if given and len(given) != 16:
            raise ValueError(f"{head!r} is not a channel code (16 characters).")
        name = given or "??HEAD??????ACX?"
        axes, step = [], 0.0
        for axis in "XYZ":
            code = name[:14] + axis + name[15:]
            found = test.find(code)
            if len(found) != 1:
                heads = [c.code for c in test.find("??HEAD??????AC*")]
                raise ValueError(
                    f"{len(found)} channels match {code!r}. Head accelerations in the "
                    f"test: {', '.join(heads) or 'none'}."
                )
            c = found[0]
            if c.time is None:
                raise ValueError(f"Channel {c.code} has no time base.")
            g = _convert(np.asarray(c.values, dtype=float), c.unit, "g", c.code)
            t = np.asarray(c.time, dtype=float)
            step = float(np.median(np.diff(t)))
            s = _Signal(c.code, t, g, "g")
            # A channel with a filter class in its code is filtered already.
            axes.append((t, g) if c.cfc else CrashTools._filtered(s, 1000))
        return name, step, axes

    def _node_head(
        self, source: str, head: str, unit_system: str
    ) -> tuple[str, float, list[tuple[FloatArray, FloatArray]], str]:
        nodes = self._output(self.folders.run(source), "nodout")
        node = self._node(nodes, head)
        t = np.asarray(nodes.time, dtype=float) * loadpath.UNITS[unit_system][2] / 1000
        axes = []
        for axis in "xyz":
            raw = nodes.channel(f"{axis}_acceleration", node)
            g = to_g(raw, _ACCELERATION[unit_system])
            axes.append(self._filtered(_Signal("", t, g, "g"), 1000))
        title = nodes.name(node)
        name = f"node {node}" + (f" ({title})" if title else "")
        step = float(np.median(np.diff(t)))
        return name, step, axes, _unit_note(float(nodes.time[-1]), unit_system)

    @staticmethod
    def _node(nodes: AsciiOutput, text: str) -> int:
        text = text.strip()
        if text.isdigit() and int(text) in nodes.ids:
            return int(text)
        if not text and len(nodes.ids) == 1:
            return nodes.ids[0]
        known = [f"{i} {nodes.name(i)}".strip() for i in nodes.ids[:40]]
        more = " ..." if len(nodes.ids) > 40 else ""
        raise ValueError(f"Give one of the nodes in nodout: {', '.join(known)}{more}")

    def crash_pulse(
        self,
        run: Run,
        node: Annotated[
            str,
            Field(
                description="Node ID in nodout on the undeformed body (B-pillar base, "
                "tunnel)"
            ),
        ] = "",
        cfc: Cfc = 60,
        unit_system: Units = "mm-ms-kg",
    ) -> str:
        """Vehicle crash pulse from a body node (nodout): OLC, delta-V, rebound, dynamic
        crush, peak and mean deceleration. The direction is that of the node's initial
        velocity."""
        nodes = self._output(self.folders.run(run), "nodout")
        nid = self._node(nodes, node)
        to_m_s = _SPEED_TO_M_S[unit_system]
        start = [float(nodes.channel(f"{a}_velocity", nid)[0]) * to_m_s for a in "xyz"]
        k = int(np.argmax(np.abs(start)))
        axis, v0 = "xyz"[k], abs(start[k])
        if not v0 > 0.5:
            raise ValueError(
                f"Node {nid} does not move at the start ({v0:.3g} m/s): the pulse "
                "needs a node of the moving vehicle."
            )
        sign = math.copysign(1.0, start[k])
        t = np.asarray(nodes.time, dtype=float) * loadpath.UNITS[unit_system][2] / 1000
        raw = nodes.channel(f"{axis}_acceleration", nid)
        g = sign * to_g(raw, _ACCELERATION[unit_system])
        t, a = self._filtered(_Signal("", t, g, "g"), cfc)
        f = pulse_features(t, a * 9.80665, v0, shape=False)
        title = nodes.name(nid)
        rows = [
            ("Initial speed", f"{v0 * 3.6:.4g} km/h along {'-' * (sign < 0)}{axis}"),
            ("OLC", f"{f['pulse_olc_g']:.4g} g"),
            ("Delta-V", f"{f['pulse_delta_v'] * 3.6:.4g} km/h"),  # type: ignore[operator]
            ("Rebound speed", f"{f['pulse_rebound_velocity'] * 3.6:.4g} km/h"),  # type: ignore[operator]
            ("Dynamic crush", f"{f['pulse_max_crush_mm']:.4g} mm"),
            ("at", f"{f['pulse_t_max_crush_ms']:.4g} ms"),
            ("Peak deceleration", f"{f['pulse_peak_decel_g']:.4g} g"),
            ("Mean deceleration", f"{f['pulse_mean_decel_g']:.4g} g"),
        ]
        name = f"Node {nid}" + (f" ({title})" if title else "")
        note = _unit_note(float(nodes.time[-1]), unit_system)
        filtered = f"CFC {cfc:g}" if cfc else "not filtered"
        return "\n".join(
            [f"{name}, {filtered}", _table(("Result", "Value"), rows), note]
        )

    # The whole model: d3plot

    def _d3plot(self, run: str) -> d3.D3plot:
        path = self.folders.find(run)
        self.folders.run(run)
        return d3.read_d3plot(path)

    @staticmethod
    def _states(plot: d3.D3plot, every: int) -> list[int]:
        return sorted({*range(0, plot.n_states, every), plot.n_states - 1})

    def d3plot_parts(
        self,
        run: Run,
        parts: Parts = None,
        reference_parts: Reference = None,
        top: Rows = 15,
        every: Every = 1,
    ) -> str:
        """What is in a d3plot, and per part: highest plastic strain with element and
        time, failed elements, thinning, internal energy, displacement."""
        plot = self._d3plot(run)
        lines = [plot.summary(top)]
        failed = [c for c in plot.verify() if not c.passed]
        lines += [f"CHECK THE READING: {c.name}: {c.detail}" for c in failed]
        table = d3.part_table(
            plot,
            _parts(parts),
            reference_parts=_parts(reference_parts),
            states=self._states(plot, every),
        )
        lines += ["", table.table(top)]
        if plot.has_failure:
            gone = plot.failed_elements(_parts(parts))
            if gone.by_part():
                lines += ["", "Failed elements", "", gone.table()]
        return "\n".join([*lines, *self._notes(plot)])

    @staticmethod
    def _notes(plot: d3.D3plot) -> list[str]:
        return [f"Note: {note}" for note in plot.notes]

    def strain_hot_spots(
        self,
        run: Run,
        threshold: Annotated[float, Field(description="Plastic strain", gt=0)] = 0.1,
        parts: Parts = None,
        top: Rows = 10,
        every: Every = 1,
    ) -> str:
        """Places where the plastic strain is above a threshold (d3plot), highest first,
        one line per place: part, element, position, time, failed elements."""
        plot = self._d3plot(run)
        chosen = _parts(parts)
        peaks = plot.peaks("plastic_strain", chosen, states=self._states(plot, every))
        spots = d3.hot_spots(
            plot, threshold=threshold, parts=chosen, top=top, peaks=peaks
        )
        if not spots:
            return f"No plastic strain above {threshold:g}."
        return "\n".join([d3.hot_spot_table(spots), *self._notes(plot)])

    def intrusion(
        self,
        run: Run,
        parts: Annotated[
            list[int | str],
            Field(
                description="Panel to measure, by part ID or title pattern (toe board, "
                "dash, door inner)",
                min_length=1,
            ),
        ],
        reference_parts: Reference = None,
        direction: Annotated[
            Literal["x", "-x", "y", "-y", "z", "-z"] | None,
            Field(
                description="Direction of intrusion in the axes of the model: -x for a "
                "toe board if the car drives to +x. Empty: resultant"
            ),
        ] = None,
    ) -> str:
        """Intrusion of every node of a panel relative to undeformed parts (d3plot): the
        largest value with its node and time, and a map of the panel in model length
        units."""
        plot = self._d3plot(run)

        def measure(along: str | None) -> d3.IntrusionMap:
            return d3.intrusion_map(
                plot,
                _parts(parts),
                reference_parts=_parts(reference_parts),
                direction=along,
            )

        m = measure(direction)
        lines = [m.summary(), "", m.grid()]
        if direction is not None:
            back = direction[1:] if direction.startswith("-") else f"-{direction}"
            other = measure(back).peak.dynamic
            if other > m.peak.dynamic:
                lines.append(
                    f"CHECK THE DIRECTION: along {back} the largest value is "
                    f"{other:.4g}. That is probably the intrusion."
                )
        if not reference_parts:
            lines.append(
                "Measured from the ground: give reference_parts for the vehicle."
            )
        return "\n".join([*lines, *self._notes(plot)])

    def compare_d3plots(
        self,
        baseline: Run,
        variant: Run,
        parts: Parts = None,
        reference_parts: Reference = None,
        top: Rows = 15,
        every: Every = 1,
    ) -> str:
        """Compare two runs part by part (d3plot): plastic strain, failed elements,
        thinning, energy and displacement, largest changes first. The meshes may
        differ; parts are matched by ID."""

        def table(run: str) -> d3.PartTable:
            plot = self._d3plot(run)
            return d3.part_table(
                plot,
                _parts(parts),
                reference_parts=_parts(reference_parts),
                states=self._states(plot, every),
            )

        changes = d3.compare_parts(table(baseline), table(variant))
        return d3.comparison_table(changes, top)

    # Ratings and limits, from numbers or a test

    def bharat_ncap_2023_score(
        self,
        driver: FrontalValues | None = None,
        passenger: FrontalValues | None = None,
        side: SideValues | None = None,
    ) -> str:
        """Bharat NCAP adult occupant points and stars (AIS-197, 2023 edition) from
        injury values: the frontal test needs driver and passenger, the side test side,
        the star rating all three. Ask the user for missing values; never invent
        them."""
        frontal = None
        if (driver is None) != (passenger is None):
            raise ValueError("The frontal test needs both driver and passenger.")
        if driver is not None and passenger is not None:
            frontal = score_frontal(_frontal(driver), _frontal(passenger))
        lateral = None
        if side is not None:
            lateral = score_side(
                SideOccupant(
                    hic15=side.hic15,
                    head_a3ms=side.head_a3ms_g,
                    rib_deflection=side.rib_deflection_mm,
                    rib_vc=side.rib_vc,
                    abdominal_force=side.abdominal_force_n,
                    pubic_force=side.pubic_force_n,
                    modifiers=side.modifiers,
                )
            )
        note = (
            "Neck and femur forces were given as peaks only and are scored as if held "
            "for an instant. Forces that last longer can score lower: use the curves "
            "for a final score."
        )
        if frontal is not None and lateral is not None:
            return f"{scorecard(frontal, lateral).markdown()}\n{note}"
        if frontal is not None:
            return "\n".join(
                [
                    f"Frontal test: {frontal.points:.3f} / 16 points",
                    PROTOCOL,
                    "",
                    _points_table(frontal),
                    note,
                ]
            )
        if lateral is not None:
            return "\n".join(
                [
                    f"Side test: {lateral.points:.3f} / 16 points",
                    PROTOCOL,
                    "",
                    _points_table(lateral),
                ]
            )
        raise ValueError("Give driver and passenger, side, or all three.")

    def bharat_ncap_2023_frontal_test(
        self,
        test: Annotated[str, Field(description="ISO-MME test as list_files names it")],
        driver_pedal_rearward_mm: Annotated[
            float, Field(description="Worst rearward pedal displacement, mm")
        ],
        driver_position: str = "1",
        passenger_position: str = "3",
        driver_modifiers: Annotated[
            dict[str, float] | None,
            Field(description="Penalty points per region, as in the test report"),
        ] = None,
        passenger_modifiers: dict[str, float] | None = None,
    ) -> str:
        """Bharat NCAP frontal points (AIS-197, 2023 edition) from the Hybrid III
        channels of an ISO-MME test: filters them, calculates every criterion with the
        full force-duration curves, and scores driver and passenger."""
        data = self._test(test)
        if data is None:
            raise ValueError(f"{test!r} is not an ISO-MME test.")
        driver = frontal_occupant_from_channels(
            channels_from_isomme(data, position=driver_position),
            filtered=True,
            pedal_rearward=driver_pedal_rearward_mm,
            modifiers=driver_modifiers,
        )
        passenger = frontal_occupant_from_channels(
            channels_from_isomme(data, position=passenger_position),
            driver=False,
            filtered=True,
            modifiers=passenger_modifiers,
        )
        result = score_frontal(driver, passenger)
        lines = [f"Frontal test: {result.points:.3f} / 16 points", PROTOCOL, ""]
        lines.append(_points_table(result))
        if driver_modifiers is None and passenger_modifiers is None:
            lines.append("No modifiers were given: the official score can be lower.")
        return "\n".join(lines)

    def check_un_r94_occupant(
        self,
        hpc: Annotated[
            float | None, Field(description="Head performance criterion (HIC36)")
        ] = None,
        head_a3ms_g: float | None = None,
        neck_extension_nm: float | None = None,
        chest_compression_mm: float | None = None,
        viscous_criterion: float | None = None,
        tibia_compression_n: float | None = None,
        tibia_index: float | None = None,
        knee_slider_mm: float | None = None,
    ) -> str:
        """Check injury values of a Hybrid III against the limits of UN R94 (AIS-098 in
        India). Values that are not given are reported as not assessed; neck and femur
        forces need their curves and are not checked here."""
        return check_r94_occupant(
            hpc=hpc,
            head_a3ms=head_a3ms_g,
            neck_extension=neck_extension_nm,
            thcc=chest_compression_mm,
            vc=viscous_criterion,
            tibia_compression=tibia_compression_n,
            tibia_index=tibia_index,
            knee_slider=knee_slider_mm,
        ).summary()

    def check_un_r95_occupant(
        self,
        hpc: Annotated[
            float | None, Field(description="Head performance criterion (HIC36)")
        ] = None,
        rib_deflection_mm: float | None = None,
        viscous_criterion: float | None = None,
        pubic_force_n: float | None = None,
        abdominal_force_n: float | None = None,
    ) -> str:
        """Check injury values of an ES-2 against the limits of UN R95 (AIS-099 in
        India). Values that are not given are reported as not assessed."""
        return check_r95_occupant(
            hpc=hpc,
            rdc=rib_deflection_mm,
            vc=viscous_criterion,
            pspf=pubic_force_n,
            apf=abdominal_force_n,
        ).summary()

    def check_ais_100_flexpli(
        self,
        tibia_moment_nm: float,
        mcl_mm: float,
        acl_mm: float,
        pcl_mm: float,
        relaxed_zone: Annotated[
            bool, Field(description="Point in the nominated relaxation width")
        ] = False,
    ) -> str:
        """Check Flex-PLI legform peaks against AIS-100 Rev.1 (pedestrian protection,
        India)."""
        result = check_flexpli(tibia_moment_nm, mcl_mm, acl_mm, pcl_mm, relaxed_zone)
        rows = [
            (name, f"{value:g}", f"<= {result.limits[name]:g}", f"{use:.0%}")
            for (name, value), use in zip(
                result.values.items(), result.utilisation.values(), strict=True
            )
        ]
        verdict = "PASS" if result.passed else "FAIL"
        table = _table(("Criterion", "Value", "Limit", "Used"), rows)
        return f"AIS-100 Rev.1 Flex-PLI: {verdict}\n{table}"


def _frontal(v: FrontalValues) -> FrontalOccupant:
    return FrontalOccupant(
        neck_shear=_peak_as_history(v.neck_shear_n),
        neck_tension=_peak_as_history(v.neck_tension_n),
        neck_extension=v.neck_extension_nm,
        chest_compression=v.chest_compression_mm,
        viscous_criterion=v.viscous_criterion,
        femur=(
            _peak_as_history(v.femur_force_left_n, -1.0),
            _peak_as_history(v.femur_force_right_n, -1.0),
        ),
        knee_displacement=(v.knee_slider_left_mm, v.knee_slider_right_mm),
        tibia_index=(v.tibia_index_left, v.tibia_index_right),
        tibia_force=(v.tibia_force_left_n, v.tibia_force_right_n),
        hic15=v.hic15,
        head_a3ms=v.head_a3ms_g,
        hard_contact=v.head_hard_contact,
        pedal_rearward=v.pedal_rearward_mm,
        modifiers=v.modifiers,
    )


def _message(error: Exception) -> str:
    """The text of an error (a KeyError would show it in quotes)."""
    if isinstance(error, KeyError) and error.args:
        return str(error.args[0])
    return str(error)
