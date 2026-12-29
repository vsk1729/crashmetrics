"""Everything the report shows about one run, read and worked out once.

The numbers come from the functions of the other modules; nothing is
calculated here that they do not calculate.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from functools import cached_property
from pathlib import Path

import numpy as np
from numpy.typing import NDArray

from crashmetrics import loadpath, spotweld
from crashmetrics._runs import LENGTH_TO_MM, RunFiles, filtered, unit_warning
from crashmetrics.d3plot.analysis import (
    HotSpot,
    IntrusionMap,
    PartTable,
    _Attached,
    hot_spots,
    intrusion_history,
    intrusion_map,
    main_direction,
    part_table,
)
from crashmetrics.d3plot.picture import Camera, Scene, encode_png, ghost
from crashmetrics.d3plot.reader import D3plot, find_d3plot, read_d3plot
from crashmetrics.d3plot.results import FailedElements
from crashmetrics.loadpath import CrashRun, EnergyRanking, SectionForces
from crashmetrics.node_results import (
    HeadResult,
    PulseResult,
    head_from_nodout,
    pulse_from_nodout,
)
from crashmetrics.quality import QualityLimits, QualitySheet, check_model_data
from crashmetrics.spotweld import FailureHistory, WeldRun

FloatArray = NDArray[np.float64]
Part = int | str

SIDE_VIEWS = ("side", "top")


@dataclass(frozen=True)
class Options:
    """What to put into the report (see `crashmetrics.report.run_report`)."""

    unit_system: str = "mm-ms-kg"
    target_mass: float | None = None
    limits: QualityLimits | None = None
    heads: tuple[int, ...] = ()
    head_limits: str = "frontal"
    pulses: tuple[int, ...] = ()
    intrusion: tuple[Part, ...] = ()
    reference: tuple[Part, ...] = ()
    direction: str = "auto"
    exclude: tuple[Part, ...] = ()
    view: str = "iso"
    pictures: int = 13
    every: int = 1
    cfc: float = 0.0
    strain: float = 0.1
    top: int = 12
    d3plot: bool = True


@dataclass(frozen=True)
class Missing:
    """Something the report could show, and what it needs."""

    title: str
    why: str


@dataclass(frozen=True)
class Film:
    """The pictures of a run at several times."""

    times: tuple[float, ...]
    """ms."""
    pictures: tuple[bytes, ...]
    camera: Camera


@dataclass(frozen=True)
class Place:
    """A strain hot spot and where it lies at the end of the run."""

    spot: HotSpot
    end: FloatArray


@dataclass(frozen=True)
class Intrusion:
    """An intrusion map in mm, and the history of its largest value."""

    map: IntrusionMap
    direction: str
    """``"-x"`` ..., or ``"resultant"``."""
    chosen: bool
    """The direction was found, not given."""
    time: FloatArray
    """ms."""
    history: FloatArray
    """mm, of the node with the largest value."""


class RunResults:
    """The results of a run folder.

    ``strict``: raise for a node or part of the options that the run does not
    have. Else it is left out, with a note (the baseline may lack it).
    """

    def __init__(
        self,
        folder: str | Path,
        options: Options,
        name: str | None = None,
        *,
        strict: bool = True,
        say: Callable[[str], None] = lambda _: None,
    ) -> None:
        self.options, self.strict, self.say = options, strict, say
        self.files = RunFiles(folder)
        self.name = name or self.files.folder.resolve().name or "run"
        self.missing: list[Missing] = []
        self.notes: list[str] = []
        self.force, self.energy, self.ms = loadpath.UNITS[options.unit_system]
        self.mm = LENGTH_TO_MM[options.unit_system]
        self._times: list[tuple[str, float]] = []
        self.walls = 0
        """Number of rigid walls."""

        say(f"{self.name}: reading the text and binout files")
        self.d3hsp = self.files.d3hsp
        self.glstat = self.files.glstat
        self.quality = self._quality()
        self.crash = self._crash()
        self.wall = self._wall()
        self.welds, self.weld_groups = self._welds()
        self.heads: list[HeadResult] = []
        self.pulses: list[PulseResult] = []
        self._nodes()
        self.plot = self._open_plot()
        for kind, data in (
            ("glstat", self.glstat),
            ("secforc", self.crash.sections if self.crash else None),
            ("matsum", self.crash.energies if self.crash else None),
        ):
            if data is not None and len(data.time):
                self._times.append((kind, float(data.time[-1])))
        if not self._times or not self.end > 0:
            raise ValueError(self._nothing())
        self._check_exclude()

    def _check_exclude(self) -> None:
        """A part to leave out that is nowhere is probably a slip."""
        if not self.strict or (self.plot is None and self.files.matsum is None):
            return
        for part in self.options.exclude:
            known = self.crash is not None and self.crash.energies is not None
            if known and self.crash is not None and _find(self.crash, part):
                continue
            if self.plot is not None and self._known([part], "exclude"):
                continue
            raise ValueError(f"exclude: {self.name} has no part {part!r}.")

    def _nothing(self) -> str:
        """Why there is nothing to report."""
        folder = self.files.folder
        if self._times:
            return f"{folder} holds only the start of a run: no output after time 0."
        names = self.files.node_names()
        if names:
            return (
                f"{folder} holds only a nodout. Name a node with --head or --pulse; it "
                f"has {_listed(names)}."
            )
        reasons = [m.why for m in self.missing if m.why.startswith("the d3plot")]
        reasons += self.files.notes
        if reasons:
            return f"{folder} holds no output that can be read: {'; '.join(reasons)}"
        return (
            f"{folder} holds no output with a time history: no glstat, matsum, "
            "secforc, swforc, nodout, rwforc, binout or d3plot."
        )

    # --- Text and binout outputs ------------------------------------------------

    @property
    def end(self) -> float:
        """End of the longest record, ms."""
        return max(t for _, t in self._times) * self.ms

    @property
    def plot_end(self) -> float:
        """Time of the last state of the d3plot, ms."""
        return math.nan if self.plot is None else float(self.plot.time[-1]) * self.ms

    @property
    def unit_warning(self) -> str:
        """What is odd about the end time for the unit system, or ``""``."""
        return unit_warning(
            max(t for _, t in self._times), self.options.unit_system, "--units"
        )

    def _missing(self, title: str, why: str) -> None:
        self.missing.append(Missing(title, why))

    def _quality(self) -> QualitySheet | None:
        contacts = self.files.output("sleout")
        read = (self.d3hsp, self.glstat, self.files.matsum, contacts)
        if all(x is None for x in read):
            self._missing(
                "Model quality", "needs d3hsp, glstat, matsum or sleout in the folder"
            )
            return None
        return check_model_data(
            self.name,
            d3hsp=self.d3hsp,
            glstat=self.glstat,
            matsum=self.files.matsum,
            sleout=contacts,
            unit_system=self.options.unit_system,
            target_mass=self.options.target_mass,
            limits=self.options.limits,
        )

    def _crash(self) -> CrashRun | None:
        energies, sections = self.files.matsum, self.files.output("secforc")
        if energies is None:
            self._missing("Energy per part", "needs matsum (*DATABASE_MATSUM)")
        if sections is None:
            self._missing("Section forces", "needs secforc (*DATABASE_SECFORC)")
        if energies is None and sections is None:
            return None
        return CrashRun(self.name, energies, sections, self.options.unit_system)

    @cached_property
    def ranking(self) -> EnergyRanking | None:
        """Parts by absorbed energy, without the excluded ones."""
        if self.crash is None or self.crash.energies is None:
            return None
        known = {i for p in self.options.exclude for i in _find(self.crash, p)}
        if len(known) == len(self.crash.energies.part_ids):
            return None
        return loadpath.energy_ranking(self.crash, exclude=sorted(known) or None)

    @cached_property
    def sections(self) -> SectionForces | None:
        """Section forces in kN over ms."""
        if self.crash is None or self.crash.sections is None:
            return None
        cfc = self.options.cfc or None
        return loadpath.section_forces(self.crash, cfc=cfc)

    def _wall(self) -> tuple[FloatArray, FloatArray] | None:
        """Force on all rigid walls together, ms and kN."""
        out = self.files.output("rwforc")
        if out is None or "normal_force" not in out.data:
            return None
        self.walls = len(out.ids)
        self._times.append(("rwforc", float(out.time[-1])))
        total = np.nansum(np.abs(out.data["normal_force"]), axis=1)
        return self._wall_curve(np.asarray(out.time, dtype=float), total)

    def _wall_curve(
        self, time: FloatArray, force: FloatArray
    ) -> tuple[FloatArray, FloatArray]:
        t, f = time * self.ms, force * self.force
        if self.options.cfc and len(t) > 2:
            s, f = filtered(t / 1000.0, f, self.options.cfc)
            t = s * 1000.0
        return t, f

    def wall_along(self, axis: str) -> tuple[FloatArray, FloatArray] | None:
        """Force of the rigid walls along an axis (``"x"``, ``"-y"``), ms and
        kN, the main load positive. A wall that is the ground adds only its
        friction."""
        out = self.files.output("rwforc") if self.wall is not None else None
        if out is None:
            return None
        parts = out.data.get(f"{axis[-1]}_force")
        if parts is None:
            return self.wall
        total = np.nansum(parts, axis=1)
        main = float(total[int(np.argmax(np.abs(total)))])
        if main == 0.0:
            return None
        return self._wall_curve(
            np.asarray(out.time, dtype=float), total * math.copysign(1.0, main)
        )

    def _welds(self) -> tuple[WeldRun | None, dict[str, list[int]]]:
        out = self.files.output("swforc")
        if out is None:
            self._missing("Spot welds", "needs swforc (*DATABASE_SWFORC)")
            return None, {}
        run = spotweld.load_welds(out, self.name, unit_system=self.options.unit_system)
        self._times.append(("swforc", float(out.time[-1])))
        names: dict[int, str] = {}
        if self.files.matsum is not None:
            names = {int(k): v for k, v in self.files.matsum.part_names.items() if v}
        # Welds are often numbered by part or flange: find that numbering.
        for divisor in (1000, 10_000, 100_000, 1_000_000):
            groups = spotweld.groups_by_id(run, divisor, names)
            if 1 < len(groups) <= 24 and len(run.ids) >= 3 * len(groups):
                return run, groups
        return run, {"All welds": list(run.ids)}

    @cached_property
    def weld_history(self) -> FailureHistory | None:
        if self.welds is None:
            return None
        return spotweld.failure_history(self.welds, groups=self.weld_groups)

    # --- Nodes --------------------------------------------------------------------

    def _nodes(self) -> None:
        names = self.files.node_names()
        wanted = (*self.options.heads, *self.options.pulses)
        listed = _listed(names)
        if not names:
            for title, given in (
                ("Head injury", self.options.heads),
                ("Vehicle pulse", self.options.pulses),
            ):
                self._missing(title, "needs nodout (*DATABASE_NODOUT)")
                if given and self.strict:
                    raise ValueError(
                        f"{self.name} has no nodout, so node {given[0]} cannot be read."
                    )
            return
        for title, option, given in (
            ("Head injury", "--head", self.options.heads),
            ("Vehicle pulse", "--pulse", self.options.pulses),
        ):
            if not given:
                self._missing(
                    title,
                    f"name its node with {option}; nodout holds {listed}",
                )
        unknown = [n for n in wanted if n not in names]
        if unknown and self.strict:
            raise ValueError(
                f"Node {unknown[0]} is not in the nodout of {self.name}. It holds "
                f"{listed}."
            )
        for n in unknown:
            self.notes.append(f"{self.name}: node {n} is not in its nodout")
        there = [n for n in wanted if n in names]
        if not there:
            return
        out = self.files.output("nodout", there)
        if out is None:
            return
        self._times.append(("nodout", float(out.time[-1])))
        units = self.options.unit_system
        try:
            for n in self.options.heads:
                if n in names:
                    self.heads.append(head_from_nodout(out, n, unit_system=units))
            for n in self.options.pulses:
                if n in names:
                    self.pulses.append(pulse_from_nodout(out, n, unit_system=units))
        except (ValueError, KeyError) as error:
            text = str(error.args[0]) if error.args else str(error)
            if self.strict:
                raise ValueError(f"{self.name}: {text}") from error
            self.notes.append(f"{self.name}: {text}")

    # --- The whole model ------------------------------------------------------------

    def _open_plot(self) -> D3plot | None:
        named = self.options.intrusion or self.options.reference
        title = "Pictures, strain and intrusion"
        if not self.options.d3plot:
            self._missing(title, "left out (--no-d3plot)")
            return None
        if not find_d3plot(self.files.folder):
            self._missing(title, "needs the d3plot files in the folder")
            if named and self.strict:
                raise ValueError(
                    f"{self.name} has no d3plot, so there is no intrusion map."
                )
            return None
        try:
            plot = read_d3plot(self.files.folder)
            if plot.n_states:
                plot.coordinates(0, plot.node_ids[:1].tolist())
        except (OSError, ValueError) as error:
            if named and self.strict:
                raise
            self._missing(title, f"the d3plot could not be read: {error}")
            return None
        if not plot.n_states:
            self._missing(title, "the d3plot holds no state yet")
            return None
        self._times.append(("d3plot", float(plot.time[-1])))
        self.files.used["d3plot"] = plot.path.name
        return plot

    @cached_property
    def _states(self) -> list[int]:
        assert self.plot is not None
        n = self.plot.n_states
        return sorted({*range(0, n, max(self.options.every, 1)), n - 1})

    def _known(self, parts: Sequence[Part], what: str) -> list[Part]:
        """The parts of an option that the d3plot has."""
        assert self.plot is not None
        out: list[Part] = []
        for p in parts:
            try:
                self.plot.select_parts([p])
            except (KeyError, ValueError) as error:
                text = str(error.args[0]) if error.args else str(error)
                if self.strict and what != "exclude":
                    raise ValueError(f"{self.name}, {what}: {text}") from error
                if what != "exclude":
                    self.notes.append(f"{self.name}, {what}: {text}")
                continue
            out.append(p)
        return out

    @cached_property
    def shown_parts(self) -> list[int]:
        """Parts for the pictures and the strain tables."""
        assert self.plot is not None
        gone: set[int] = set()
        left_out = self._known(self.options.exclude, "exclude")
        if left_out:
            gone = set(self.plot.select_parts(left_out))
        parts = [p for p in self.plot.select_parts(None) if p not in gone]
        if not parts:
            raise ValueError("--exclude leaves no part of the d3plot.")
        return parts

    @cached_property
    def reference(self) -> list[Part]:
        return self._known(self.options.reference, "reference")

    @cached_property
    def _strained(self) -> tuple[PartTable, tuple[Place, ...]]:
        """The part table and the hot spots, from one pass over the states."""
        assert self.plot is not None
        plot = self.plot
        self.say(
            f"{self.name}: strain and failure in {len(self._states)} states of the "
            "d3plot"
        )
        peaks = None
        if any("plastic_strain" in plot.quantities(k) for k in plot.kinds):
            peaks = plot.peaks("plastic_strain", self.shown_parts, states=self._states)
        table = part_table(
            plot,
            self.shown_parts,
            threshold=self.options.strain,
            reference_parts=self.reference or None,
            states=self._states,
            peaks=peaks,
        )
        spots: list[HotSpot] = []
        if peaks is not None and len(peaks.order()):
            spots = hot_spots(
                plot,
                threshold=self.options.strain,
                parts=self.shown_parts,
                top=8,
                peaks=peaks,
            )
        return table, tuple(Place(s, self._at_end(s)) for s in spots)

    @property
    def table(self) -> PartTable:
        return self._strained[0]

    @property
    def places(self) -> tuple[Place, ...]:
        return self._strained[1]

    def _at_end(self, spot: HotSpot) -> FloatArray:
        """Where a place lies in the last state: it moves with the nearest node
        of its part that still belongs to an element."""
        assert self.plot is not None
        plot = self.plot
        start = np.asarray(spot.position, dtype=float)
        last = plot.n_states - 1
        rows = np.flatnonzero(_Attached(plot, [spot.part_id], last).always)
        if not len(rows):
            return start
        x0 = plot.nodes[rows]
        k = int(np.argmin(np.linalg.norm(x0 - start, axis=1)))
        moved = plot._nodal_values("coordinates", last, rows[k : k + 1])[0] - x0[k]
        out: FloatArray = start + moved
        return out

    @cached_property
    def failed(self) -> FailedElements | None:
        if self.plot is None or not self.plot.has_failure:
            return None
        return self.plot.failed_elements(self.shown_parts)

    @cached_property
    def intrusion(self) -> Intrusion | None:
        """The intrusion map in mm."""
        if self.plot is None or not self.options.intrusion:
            return None
        parts = self._known(self.options.intrusion, "intrusion")
        if not parts:
            return None
        self.say(f"{self.name}: intrusion map")
        plot, reference = self.plot, self.reference or None
        along = self.options.direction
        if along == "auto":
            along = main_direction(
                plot, parts, reference_parts=reference, states=self._states
            )
        axis = None if along == "resultant" else along
        found = intrusion_map(
            plot, parts, reference_parts=reference, direction=axis, states=self._states
        )
        t, history = intrusion_history(
            plot,
            found.peak.node_id,
            reference_parts=reference,
            direction=axis,
            states=self._states,
        )
        return Intrusion(
            found,
            along,
            self.options.direction == "auto",
            t * self.ms,
            history[:, 0] * self.mm,
        )

    # --- Pictures -------------------------------------------------------------------

    @cached_property
    def scene(self) -> Scene | None:
        if self.plot is None or self.options.pictures < 1:
            return None
        try:
            return Scene(self.plot, self.shown_parts)
        except ValueError:
            return None

    def film_states(self) -> list[int]:
        """Evenly spaced states for the pictures, with the first and the last."""
        assert self.plot is not None
        n = min(self.options.pictures, self.plot.n_states)
        if n == 1:
            return [self.plot.n_states - 1]
        t = self.plot.time
        wanted = np.linspace(float(t[0]), float(t[-1]), n)
        return sorted({self.plot.nearest_state(float(v)) for v in wanted})

    def film(self, camera: Camera, states: Sequence[int]) -> Film:
        assert self.plot is not None and self.scene is not None
        self.say(f"{self.name}: {len(states)} pictures of the model")
        pictures = tuple(self.scene.pictures(camera, states))
        times = tuple(float(self.plot.time[s]) * self.ms for s in states)
        return Film(times, pictures, camera)

    @cached_property
    def _strained_scene(self) -> Scene | None:
        """The parts with hot spots; None if they are all beams."""
        if self.scene is None or self.plot is None or not self.places:
            return None
        try:
            return Scene(self.plot, sorted({p.spot.part_id for p in self.places}))
        except ValueError:
            return None

    @property
    def has_xray(self) -> bool:
        return self._strained_scene is not None

    def xray(self, view: str, width: int) -> tuple[bytes, Camera]:
        """The parts with the hot spots in the last state, seen through the rest
        of the model."""
        inner = self._strained_scene
        assert self.scene is not None and inner is not None
        travel = self.scene.travel()
        camera = inner.camera(view, (-1,), width, tallest=0.6, travel=travel)
        # Some of what is around them, to see where they are.
        wide, high = camera.width / camera.scale, camera.height / camera.scale
        room = 0.16 * wide
        scale = camera.width / (wide + 2.0 * room)
        camera = replace(
            camera,
            left_edge=camera.left_edge - room,
            top_edge=camera.top_edge + room,
            scale=scale,
            height=int(round((high + 2.0 * room) * scale)),
        )
        around = self.scene.draw(camera, -1, quantity=None)
        return encode_png(ghost(around, inner.draw(camera, -1))), camera


def _listed(names: dict[int, str]) -> str:
    """The nodes of a nodout with their titles."""
    text = ", ".join(f"{i} {n}".strip() for i, n in list(names.items())[:12])
    return text + (f" and {len(names) - 12} more" if len(names) > 12 else "")


def _find(run: CrashRun, part: Part) -> list[int]:
    """Parts of matsum that an option names; none if it has no such part."""
    try:
        return loadpath.select_parts(run, part)
    except (KeyError, ValueError):
        return []


def finite(*values: float) -> bool:
    return all(math.isfinite(v) for v in values)
