"""Dummy injuries from curves, and the seat and belt regulations.

`CrashTools` has these methods too. They take channels by name, bring them
to N, N m, mm and g, filter them as SAE J211 and the regulations ask, and
say which signs they expect: a wrong sign gives a wrong criterion.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import Annotated, Any, Literal

import numpy as np
from pydantic import Field

from crashmetrics._runs import ACCELERATION_UNIT, LENGTH_TO_MM, filtered
from crashmetrics.acceleration import clip_3ms
from crashmetrics.bncap_channels import _convert
from crashmetrics.homologation import (
    ComplianceResult,
    check_r94_occupant,
    check_r95_occupant,
    check_r135_occupant,
)
from crashmetrics.isomme import IsoMmeTest
from crashmetrics.loadpath import UNITS
from crashmetrics.lower_extremity import (
    TIBIA_INDEX_CRITICAL_VALUES,
    knee_slider_displacement,
    tibia_compression,
    tibia_index,
)
from crashmetrics.lsdyna_ascii import AsciiOutput
from crashmetrics.mcp_server._common import FloatArray, _Signal, _table
from crashmetrics.mcp_server.arguments import (
    CurveName,
    Position,
    Run,
    SignedChannel,
    Source,
    Units,
)
from crashmetrics.neck import (
    FMVSS208_NECK_FORCE_LIMITS,
    neck_loads,
    nij,
)
from crashmetrics.pedestrian.ais100 import check_headform_tests, check_headform_zones
from crashmetrics.signals import resultant, to_g
from crashmetrics.strength import (
    check_r14_09,
    check_r17_08_deceleration,
    check_r17_08_energy_dissipation,
    check_r17_08_head_restraint,
    check_r17_08_seat_back,
    r14_09_test_loads,
)
from crashmetrics.thorax import CTI_INTERCEPTS, chest_deflection, cti, viscous_criterion
from crashmetrics.whiplash import nic, nkm

__all__ = ["InjuryTools"]

Quantity = Literal["force", "moment", "length", "acceleration"]
_ISO_UNIT = {"force": "N", "moment": "N m", "length": "mm", "acceleration": "g"}
_STANDARD_GRAVITY = 9.80665

_DUMMIES = {
    "hybrid3_50": "Hybrid III 50th",
    "hybrid3_05": "Hybrid III 5th",
    "hybrid3_95": "Hybrid III 95th",
    "thor_50": "THOR 50th",
    "worldsid_50": "WorldSID 50th",
    "es2": "ES-2",
}


@dataclass(frozen=True)
class _Curve:
    """A channel in N, N m, mm or g, filtered."""

    name: str
    time: FloatArray
    """s"""
    values: FloatArray
    notes: tuple[str, ...] = ()

    def until(self, end_ms: float | None) -> _Curve:
        if end_ms is None:
            return self
        keep = self.time <= end_ms / 1000.0 + 1e-12
        if keep.sum() < 5:
            raise ValueError(f"No curve is left before end_ms {end_ms:g}.")
        return replace(self, time=self.time[keep], values=self.values[keep])

    def on(self, time: FloatArray) -> FloatArray:
        """The values at the times of another channel."""
        if len(time) == len(self.time) and np.array_equal(time, self.time):
            return self.values
        if time[0] < self.time[0] - 1e-3 or time[-1] > self.time[-1] + 1e-3:
            raise ValueError(f"{self.name} does not cover the time of the others.")
        return np.interp(time, self.time, self.values)


def _notes(*curves: _Curve) -> list[str]:
    return list(dict.fromkeys(note for c in curves for note in c.notes))


def _names(**curves: _Curve) -> str:
    return "\n".join(f"{label}: {c.name}" for label, c in curves.items())


def _verdicts(*results: ComplianceResult) -> list[str]:
    """The assessed limits of some regulations as one table."""
    rows = []
    for result in results:
        for r in result.requirements.values():
            if r.passed is None:
                continue
            limit = "" if r.limit is None else f"{r.relation} {r.limit:.4g} {r.unit}"
            rows.append(
                (
                    f"{result.regulation}: {r.name}",
                    "" if r.value is None else f"{r.value:.4g} {r.unit}".strip(),
                    limit.strip() or r.note,
                    "" if r.utilisation is None else f"{r.utilisation:.0%}",
                    "ok" if r.passed else "FAIL",
                )
            )
    if not rows:
        return []
    head = ("Limit", "Value", "Allowed", "Used", "Verdict")
    return ["", _table(head, rows)]


def _sign_check(what: str, wanted: float, opposite: float) -> list[str]:
    """A note when most of the load is in the direction that does not count."""
    if opposite <= wanted or opposite <= 0:
        return []
    return [
        f"CHECK THE SIGN of {what}: the largest value is in the other direction "
        f"({opposite:.4g} against {wanted:.4g}). If the sign of the channel is the "
        "opposite of the one below, put '-' before its name."
    ]


class InjuryTools:
    """The part of `CrashTools` for dummies, seats and belts."""

    # `CrashTools` reads the files.

    def _signal(self, source: str, channel: str, unit_system: str) -> _Signal:
        raise NotImplementedError

    def _test(self, source: str) -> IsoMmeTest | None:
        raise NotImplementedError

    def _coordinates(self, run: str, node: int, unit_system: str) -> Any:
        raise NotImplementedError

    def _curve(
        self,
        source: str,
        channel: str,
        quantity: Quantity,
        unit_system: str,
        cfc: float,
        code: str = "",
        scale: float = 0.0,
    ) -> _Curve:
        """A channel by name ('-' before it: reversed), or the test channel that
        matches ``code`` when no name is given. ``scale``: factor to the wanted
        unit instead of the unit system."""
        name = channel.strip()
        sign = 1.0
        if name.startswith("-"):
            name, sign = name[1:].strip(), -1.0
        name = name or code
        s = self._signal(source, name, unit_system)
        if scale:
            v = s.values * scale
        elif s.unit != "model units":
            v = _convert(s.values, s.unit, _ISO_UNIT[quantity], s.name)
        elif quantity == "acceleration":
            v = to_g(s.values, ACCELERATION_UNIT[unit_system])
        else:
            force, energy, _ = UNITS[unit_system]  # to kN and kJ
            factor = {
                "force": force * 1000.0,
                "moment": energy * 1000.0,
                "length": LENGTH_TO_MM[unit_system],
            }[quantity]
            v = s.values * factor
        notes = [s.note] if s.note else []
        t = s.time
        if s.cfc and cfc and s.cfc != cfc:
            notes.append(
                f"{s.name} was saved with CFC {s.cfc:g}; CFC {cfc:g} is asked for."
            )
        if cfc and not s.cfc:
            step = float(np.median(np.diff(t))) * 1000.0
            if step > 1.05 * 100.0 / cfc:
                notes.append(
                    f"CHECK THE OUTPUT INTERVAL: {s.name} has one value every "
                    f"{step:.3g} ms; CFC {cfc:g} needs {100.0 / cfc:.2g} ms or less."
                )
            t, v = filtered(t, v, cfc)
        shown = f"-({s.name})" if sign < 0 else s.name
        return _Curve(shown, t, sign * v, tuple(notes))

    def _axes(
        self, source: str, channel: str, unit_system: str, cfc: float
    ) -> tuple[_Curve, ...]:
        """The three axes of an acceleration, given that of x."""
        name = channel.strip().lstrip("-").strip()
        if self._test(source) is not None:
            if len(name) != 16 or name[14] not in "Xx":
                raise ValueError(
                    f"Give the code (16 characters) of the x acceleration, not "
                    f"{channel!r}."
                )
            names = [name[:14] + axis + name[15:] for axis in "XYZ"]
        else:
            if "x_acceleration" not in name:
                raise ValueError(
                    f"Give the x acceleration ('nodout x_acceleration 3304'), not "
                    f"{channel!r}; y and z are read with it."
                )
            names = [name.replace("x_acc", f"{axis}_acc") for axis in "xyz"]
        return tuple(
            self._curve(source, n, "acceleration", unit_system, cfc) for n in names
        )

    def _wanted(self, source: str, given: Iterable[str], what: str) -> bool:
        """Whether the source is a test, whose channels can be found by code."""
        if self._test(source) is not None:
            return True
        if not all(g.strip() for g in given):
            raise ValueError(
                f"Give {what} as '<output> <channel> <ID>', for example 'secforc "
                "z_force 1' (upper neck section). list_channels shows them."
            )
        return False

    # Dummy injuries

    def neck_injury(
        self,
        source: Source,
        shear_fx: SignedChannel = "",
        axial_fz: SignedChannel = "",
        moment_my: SignedChannel = "",
        dummy: Literal["hybrid3_50", "hybrid3_05"] = "hybrid3_50",
        position: Position = "1",
        at_condyle: Annotated[
            bool,
            Field(
                description="True if the moment is already the one at the occipital "
                "condyle; False: at the upper neck load cell, 17.78 mm above it"
            ),
        ] = False,
        end_ms: Annotated[
            float | None, Field(description="Ignore the curves after this time")
        ] = None,
        unit_system: Units = "mm-ms-kg",
    ) -> str:
        """Upper neck injury of a Hybrid III from its force and moment curves: shear,
        tension, compression, flexion and extension moment, Nij (FMVSS 208) and the
        force-duration limits of UN R94. An ISO-MME test needs no channel names. Tell
        the user which signs were assumed."""
        self._wanted(
            source,
            (shear_fx, axial_fz, moment_my),
            "shear_fx, axial_fz and moment_my",
        )
        neck = f"?{position}NECKUP00??"
        wanted: tuple[tuple[str, Quantity, float, str], ...] = (
            (shear_fx, "force", 1000, f"{neck}FOX?"),
            (axial_fz, "force", 1000, f"{neck}FOZ?"),
            (moment_my, "moment", 600, f"{neck}MOY?"),
            (shear_fx, "force", 600, f"{neck}FOX?"),
            (axial_fz, "force", 600, f"{neck}FOZ?"),
        )
        load = [
            self._curve(source, channel, quantity, unit_system, cfc, code).until(end_ms)
            for channel, quantity, cfc, code in wanted
        ]
        fx, fz, my, fx6, fz6 = load
        t = fz.time
        distance = 0.0 if at_condyle else 0.01778
        peaks = neck_loads(t, fx.on(t), fz.values, my.on(t), oc_distance=distance)
        n = nij(
            t,
            fz6.on(t),
            my.on(t),
            fx6.on(t),
            dummy=dummy,
            oc_distance=distance,
        )
        rows = []
        for names, pair, unit in (
            (
                ("Shear Fx, positive", "Shear Fx, negative"),
                (peaks.shear_positive, peaks.shear_negative),
                "N",
            ),
            (("Tension", "Compression"), (peaks.tension, peaks.compression), "N"),
            (
                ("Extension moment", "Flexion moment"),
                (peaks.extension_moment, peaks.flexion_moment),
                "N m",
            ),
        ):
            # Under 1 % of the other direction it is filter ringing: a time
            # would say nothing.
            least = 0.01 * max(p.value for p in pair)
            for label, p in zip(names, pair, strict=True):
                at = f"{p.time_ms:.4g}" if p.value > least else "-"
                rows.append((label, f"{p.value:.4g} {unit}", at))
        rows.append((f"Nij ({n.category})", f"{n.value:.3g}", f"{n.time * 1000:.4g}"))
        tension, compression = FMVSS208_NECK_FORCE_LIMITS[dummy]
        us = [
            (f"FMVSS 208: {name}", f"{v:.4g}", f"<= {lim:g}", f"{v / lim:.0%}", verdict)
            for name, v, lim in (
                ("Nij", n.value, 1.0),
                ("tension, N", peaks.tension.value, tension),
                ("compression, N", peaks.compression.value, compression),
            )
            for verdict in ["ok" if v <= lim else "FAIL"]
        ]
        lines = [
            f"Upper neck, {_DUMMIES[dummy]}",
            _names(Fx=fx, Fz=fz, My=my),
            "",
            _table(("Result", "Value", "At ms"), rows),
            "",
            _table(("Limit", "Value", "Allowed", "Used", "Verdict"), us),
        ]
        if dummy == "hybrid3_50":
            lines += _verdicts(
                check_r94_occupant(
                    neck_tension=(t, fz.values),
                    neck_shear=(t, fx.on(t)),
                    neck_extension=peaks.extension_moment.value,
                )
            )
        return "\n".join(
            [
                *lines,
                "",
                "Signs assumed (SAE J211): Fx + head pushed to the rear against the "
                "chest, Fz + tension, My + flexion (chin to chest). Reverse a channel "
                "with '-' before its name.",
                "Filters: forces CFC 1000, moment and Nij CFC 600. Moments at the "
                "occipital condyle.",
                *_notes(*load),
            ]
        )

    def chest_injury(
        self,
        source: Source,
        deflection: SignedChannel = "",
        acceleration: Annotated[
            str,
            Field(
                description="Optional: x acceleration of the chest (y and z are read "
                "with it), for the 3 ms clip and CTI: 'nodout x_acceleration 3304' or "
                "a test code"
            ),
        ] = "",
        dummy: Literal[
            "hybrid3_50", "hybrid3_05", "hybrid3_95", "worldsid_50", "es2"
        ] = "hybrid3_50",
        position: Position = "1",
        mm_per_unit: Annotated[
            float,
            Field(
                description="Only if the channel is no length: mm per unit, for "
                "example of the rotation of the chest potentiometer. 0: a length"
            ),
        ] = 0,
        unit_system: Units = "mm-ms-kg",
    ) -> str:
        """Chest (or one side rib) injury from its deflection curve: deflection and
        viscous criterion VC, with the UN R94 limits for a Hybrid III 50th and the UN
        R95 limits for an ES-2; with the chest acceleration also its 3 ms clip and
        CTI."""
        self._wanted(source, (deflection,), "deflection")
        d = self._curve(
            source,
            deflection,
            "length",
            unit_system,
            180,
            f"?{position}CHST??????DSX?",
            mm_per_unit,
        )
        peak = chest_deflection(d.time, d.values)
        vc = viscous_criterion(d.time, d.values, dummy=dummy)
        rows = [
            ("Deflection", f"{peak.value:.4g} mm", f"{peak.time_ms:.4g}"),
            ("VC", f"{vc.value:.3g} m/s", f"{vc.time * 1000:.4g}"),
        ]
        curves = [d]
        if acceleration.strip():
            axes = self._axes(source, acceleration, unit_system, 180)
            curves += axes
            t = axes[0].time
            a = resultant(*(c.on(t) for c in axes))
            clip = clip_3ms(t, a)
            i = int(np.argmax(a))
            rows += [
                ("3 ms clip", f"{clip:.4g} g", ""),
                ("Peak acceleration", f"{a[i]:.4g} g", f"{t[i] * 1000:.4g}"),
            ]
            if dummy in CTI_INTERCEPTS:
                value = cti(clip, max(peak.value, 0.0), dummy=dummy)
                rows.append(("CTI", f"{value:.3g}", ""))
        limits: list[str] = []
        if dummy == "hybrid3_50":
            limits = _verdicts(check_r94_occupant(thcc=peak.value, vc=vc.value))
        elif dummy == "es2":
            limits = _verdicts(check_r95_occupant(rdc=peak.value, vc=vc.value))
        return "\n".join(
            [
                f"Chest, {_DUMMIES[dummy]}",
                _names(Deflection=d),
                *_sign_check(
                    "the deflection", peak.value, float(-np.min(d.values, initial=0.0))
                ),
                "",
                _table(("Result", "Value", "At ms"), rows),
                *limits,
                "",
                "Sign assumed: compression positive. Reverse it with '-' before the "
                "name. Filter CFC 180.",
                *_notes(*curves),
            ]
        )

    def leg_injury(
        self,
        source: Source,
        femur_fz: SignedChannel = "",
        tibia_fz: SignedChannel = "",
        tibia_mx: SignedChannel = "",
        tibia_my: SignedChannel = "",
        knee_slider: SignedChannel = "",
        leg: Annotated[
            Literal["left", "right"], Field(description="Which leg of an ISO-MME test")
        ] = "left",
        dummy: Literal[
            "hybrid3_50", "hybrid3_05", "hybrid3_95", "thor_50"
        ] = "hybrid3_50",
        position: Position = "1",
        unit_system: Units = "mm-ms-kg",
    ) -> str:
        """Injury of one leg from its curves: femur force with the force-duration limit
        of UN R94, tibia index and compression, knee slider. Give what there is (the
        tibia needs Fz, Mx and My at one height); an ISO-MME test needs no channel
        names."""
        test = self._test(source)
        side = "LE" if leg == "left" else "RI"
        found: dict[str, Any] = {}
        rows: list[tuple[str, str, str]] = []
        warnings: list[str] = []
        curves: list[_Curve] = []

        def curve(name: str, code: str, quantity: Quantity, cfc: float) -> _Curve:
            c = self._curve(source, name, quantity, unit_system, cfc, code)
            curves.append(c)
            return c

        def there(code: str) -> bool:
            return test is not None and bool(test.find(code))

        femur = f"?{position}FEMR{side}00??FOZ?"
        if femur_fz.strip() or there(femur):
            f = curve(femur_fz, femur, "force", 600)
            i = int(np.argmin(f.values))
            force = max(-float(f.values[i]), 0.0)
            rows.append(
                ("Femur compression", f"{force:.4g} N", f"{f.time[i] * 1000:.4g}")
            )
            warnings += _sign_check("the femur force", force, float(np.max(f.values)))
            found["femur_left" if leg == "left" else "femur_right"] = (f.time, f.values)
        given = (tibia_fz, tibia_mx, tibia_my)
        heights = [("", given)] if any(g.strip() for g in given) else []
        if heights and not all(g.strip() for g in given):
            raise ValueError("The tibia index needs tibia_fz, tibia_mx and tibia_my.")
        if not heights:
            heights = [
                (f" {h.lower()}", ("", "", ""))
                for h in ("UPPER", "LOWER")
                if there(f"?{position}TIBI{side}{h[:2]}??FOZ?")
            ]
        for height, names in heights:
            code = f"?{position}TIBI{side}{height.strip()[:2].upper()}??"
            fz = curve(names[0], f"{code}FOZ?", "force", 600)
            mx = curve(names[1], f"{code}MOX?", "moment", 600)
            my = curve(names[2], f"{code}MOY?", "moment", 600)
            t = fz.time
            ti = tibia_index(t, mx.on(t), my.on(t), fz.values, dummy=dummy)
            squeeze = tibia_compression(t, fz.values)
            rows += [
                (f"Tibia index{height}", f"{ti.value:.3g}", f"{ti.time * 1000:.4g}"),
                (
                    f"Tibia compression{height}",
                    f"{squeeze.value:.4g} N",
                    f"{squeeze.time_ms:.4g}",
                ),
            ]
            warnings += _sign_check(
                "the tibia force", squeeze.value, float(np.max(fz.values))
            )
            found["tibia_index"] = max(found.get("tibia_index", 0.0), ti.value)
            found["tibia_compression"] = max(
                found.get("tibia_compression", 0.0), squeeze.value
            )
        knee = f"?{position}KNSL{side}00??DSX?"
        if knee_slider.strip() or there(knee):
            k = curve(knee_slider, knee, "length", 180)
            slip = knee_slider_displacement(k.time, k.values)
            rows.append(("Knee slider", f"{slip.value:.4g} mm", f"{slip.time_ms:.4g}"))
            warnings += _sign_check(
                "the knee slider", slip.value, float(np.max(k.values))
            )
            found["knee_slider"] = slip.value
        if not rows:
            raise ValueError(
                "No leg channel: give femur_fz, the three tibia channels or "
                "knee_slider. list_channels shows them."
            )
        limits = _verdicts(check_r94_occupant(**found)) if dummy == "hybrid3_50" else []
        moment, force = TIBIA_INDEX_CRITICAL_VALUES[dummy]
        which = f"{leg} leg" if test is not None else "Leg"
        return "\n".join(
            [
                f"{which[0].upper()}{which[1:]}, {_DUMMIES[dummy]}",
                *(f"Channel: {c.name}" for c in curves),
                *warnings,
                "",
                _table(("Result", "Value", "At ms"), rows),
                *limits,
                "",
                "Signs assumed: compression and knee slider negative. Reverse a "
                "channel with '-' before its name. Filters: forces and moments CFC "
                f"600, knee CFC 180. Tibia index with {moment:g} N m and {force:g} N.",
                *_notes(*curves),
            ]
        )

    def whiplash_injury(
        self,
        source: Source,
        t1_ax: SignedChannel = "",
        head_ax: SignedChannel = "",
        neck_fx: SignedChannel = "",
        neck_my: SignedChannel = "",
        neck_fz: SignedChannel = "",
        end_ms: Annotated[
            float | None,
            Field(
                description="End of the contact with the head restraint, from the "
                "start of the record; later values do not count. Empty: whole record"
            ),
        ] = None,
        unit_system: Units = "mm-ms-kg",
    ) -> str:
        """Neck criteria of a rear impact (BioRID): NIC from the x accelerations of T1
        and the head, Nkm from upper neck Fx and My, peak shear and tension. Give
        t1_ax and head_ax, or neck_fx and neck_my, or all. It gives no points."""
        rows: list[tuple[str, str]] = []
        curves: list[_Curve] = []
        end = None if end_ms is None else end_ms / 1000.0

        def curve(name: str, quantity: Quantity, cfc: float) -> _Curve:
            c = self._curve(source, name, quantity, unit_system, cfc)
            curves.append(c)
            return c

        for a, b, names in (
            (t1_ax, head_ax, "t1_ax and head_ax"),
            (neck_fx, neck_my, "neck_fx and neck_my"),
        ):
            if bool(a.strip()) != bool(b.strip()):
                raise ValueError(f"Give both {names}.")
        if t1_ax.strip():
            t1, head = (
                curve(t1_ax, "acceleration", 60),
                curve(head_ax, "acceleration", 60),
            )
            t = t1.time
            value = nic(
                t - t[0],
                t1.values * _STANDARD_GRAVITY,
                head.on(t) * _STANDARD_GRAVITY,
                t_end=end,
            )
            rows.append(("NIC", f"{value:.4g} m2/s2"))
        for name, label in ((neck_fx, "Upper neck shear, + Fx"), (neck_fz, "Tension")):
            if name.strip():
                f = curve(name, "force", 1000)
                f = f.until(None if end_ms is None else end_ms + f.time[0] * 1000)
                i = int(np.argmax(f.values))
                rows.append(
                    (label, f"{f.values[i]:.4g} N at {f.time[i] * 1000:.4g} ms")
                )
        if neck_fx.strip():
            fx, my = (
                curves[-2 if neck_fz.strip() else -1],
                curve(neck_my, "moment", 600),
            )
            t = fx.time
            k = nkm(t - t[0], fx.values, my.on(t), t_end=end)
            rows.append((f"Nkm ({k.mode})", f"{k.value:.3g} at {k.time * 1000:.4g} ms"))
        if not rows:
            raise ValueError("Give t1_ax and head_ax, or neck_fx and neck_my.")
        return "\n".join(
            [
                "Rear impact neck criteria (Euro NCAP CP 005)",
                *(f"Channel: {c.name}" for c in curves),
                "",
                _table(("Result", "Value"), rows),
                "",
                "Signs assumed: accelerations + forward, Fx + head pushed to the rear "
                "against the chest, Fz + tension, My + flexion. Reverse a channel with "
                "'-' before its name. Filters: accelerations CFC 60, forces CFC 1000, "
                "moment CFC 600.",
                *([] if end_ms else ["The whole record counts: no end_ms was given."]),
                *_notes(*curves),
            ]
        )

    # Regulations

    def check_un_r135_01_occupant(
        self,
        hic36: float | None = None,
        shoulder_force_n: float | None = None,
        thorax_rib_deflection_mm: float | None = None,
        abdominal_rib_deflection_mm: float | None = None,
        lower_spine_a3ms_g: Annotated[
            float | None, Field(description="Lower spine resultant, 3 ms clip, g")
        ] = None,
        pubic_force_n: float | None = None,
    ) -> str:
        """Check injury values of a WorldSID 50th against the limits of UN R135 (pole
        side impact, 01 series). Values that are not given are reported as not
        assessed."""
        return check_r135_occupant(
            hic36=hic36,
            shoulder_force=shoulder_force_n,
            thorax_rib_deflection=thorax_rib_deflection_mm,
            abdominal_rib_deflection=abdominal_rib_deflection_mm,
            lower_spine=lower_spine_a3ms_g,
            pubic_force=pubic_force_n,
        ).summary()

    def check_ais_100_rev1_headform(
        self,
        hic1000_zone: Annotated[
            list[float] | None,
            Field(description="HIC15 of every impact point in the HIC1000 zone"),
        ] = None,
        hic1700_zone: Annotated[
            list[float] | None,
            Field(description="HIC15 of every impact point in the HIC1700 zone"),
        ] = None,
        child_area: Annotated[
            float | None, Field(description="Child headform test area, projected")
        ] = None,
        adult_area: float | None = None,
        hic1000_child_area: Annotated[
            float | None, Field(description="Part of it in the HIC1000 zone")
        ] = None,
        hic1000_adult_area: float | None = None,
    ) -> str:
        """Check pedestrian headform results against AIS-100 Rev.1 (India): HIC limits
        per zone and, with the four areas (one unit), the size of the HIC1000 zone.
        head_injury gives the HIC15 of an impact."""
        parts = []
        results: list[tuple[Literal["hic1000", "hic1700"], float]] = [
            *(("hic1000", h) for h in hic1000_zone or ()),
            *(("hic1700", h) for h in hic1700_zone or ()),
        ]
        areas = (child_area, adult_area, hic1000_child_area, hic1000_adult_area)
        if results:
            parts.append(("Worst HIC per zone", check_headform_tests(results)))
        if any(a is not None for a in areas):
            child, adult, child_1000, adult_1000 = areas
            if child is None or adult is None or child_1000 is None:
                raise ValueError("The zone check needs all four areas.")
            if adult_1000 is None:
                raise ValueError("The zone check needs all four areas.")
            parts.append(
                (
                    "Size of the HIC1000 zone",
                    check_headform_zones(child, adult, child_1000, adult_1000),
                )
            )
        if not parts:
            raise ValueError("Give the HIC values of the zones, the areas, or both.")
        lines = []
        for title, check in parts:
            rows = [
                (name, f"{v:.4g}", f"{check.limits[name]:.4g}", f"{use:.0%}")
                for (name, v), use in zip(
                    check.values.items(), check.utilisation.values(), strict=True
                )
            ]
            verdict = "PASS" if check.passed else "FAIL"
            lines += [
                f"AIS-100 Rev.1, {title}: {verdict}",
                _table(("Item", "Value", "Limit", "Used"), rows),
                *check.notes,
                "",
            ]
        return "\n".join(lines).rstrip()

    def check_un_r14_09_anchorages(
        self,
        run: Run,
        forces: Annotated[
            dict[Literal["torso", "lower", "lap", "seat"], CurveName],
            Field(
                description="Force curve on each loading block: torso and lower for a "
                "three-point belt, lap for a lap belt, seat for the mass of a seat "
                "that holds anchorages. {'torso': 'rcforc surfa_x_force 1', ...}",
                min_length=1,
            ),
        ],
        category: Annotated[
            Literal["M1", "N1", "M2", "N2", "M3", "N3"],
            Field(description="Vehicle category"),
        ] = "M1",
        seat_mass_kg: Annotated[
            float | None,
            Field(description="Mass of the seat if anchorages are on it"),
        ] = None,
        hold_ms: Annotated[
            float,
            Field(
                description="Time to hold the load; 200 in the regulation, shorter "
                "only for a time-scaled run",
                gt=0,
            ),
        ] = 200,
        upper_anchorage_node: Annotated[
            int | None,
            Field(description="Node in nodout at the upper anchorage (optional)"),
        ] = None,
        r_point: Annotated[
            list[float] | None,
            Field(description="R point x, y, z in mm, for the upper anchorage"),
        ] = None,
        forward: Annotated[
            Literal["-x", "+x", "-y", "+y"] | None,
            Field(description="Model axis to the front of the car"),
        ] = None,
        anchorage_on_seat: Annotated[
            bool, Field(description="M1 up to 2.5 t, upper anchorage on the seat")
        ] = False,
        unit_system: Units = "mm-ms-kg",
    ) -> str:
        """Check a seat belt anchorage pull test in CAE against UN R14 (09 series): is
        the required force of each block reached and held, and does the upper anchorage
        stay behind its plane."""
        if ("lap" in forces) == ("torso" in forces or "lower" in forces):
            raise ValueError(
                "Give torso and lower (three-point belt), or lap (lap belt)."
            )
        if "lap" not in forces and not {"torso", "lower"} <= set(forces):
            raise ValueError("A three-point belt needs both torso and lower.")
        targets = r14_09_test_loads(
            category, "lap" if "lap" in forces else "three_point", seat_mass_kg
        )
        if set(targets) != set(forces):
            raise ValueError(
                f"Loads to check: {', '.join(targets)}; forces given: "
                f"{', '.join(forces)}. 'seat' goes with seat_mass_kg."
            )
        curves = {
            str(k): self._curve(run, name, "force", unit_system, 0)
            for k, name in forces.items()
        }
        t = next(iter(curves.values())).time
        path = None
        if upper_anchorage_node is not None:
            if r_point is None or forward is None or len(r_point) != 3:
                raise ValueError("The upper anchorage needs r_point (3) and forward.")
            when, where = self._coordinates(run, upper_anchorage_node, unit_system)
            path = np.column_stack([np.interp(t, when, where[:, k]) for k in range(3)])
        result = check_r14_09(
            t,
            {k: np.abs(c.on(t)) for k, c in curves.items()},
            targets,
            upper_anchorage=path,
            r_point=None if path is None else r_point,
            plane="r_and_c" if anchorage_on_seat else "inclined",
            forward=None if path is None else forward,
            hold=hold_ms / 1000.0,
        )
        peaks = [
            (k, f"{targets[k]:.5g} N", f"{np.max(np.abs(c.values)):.5g} N", c.name)
            for k, c in curves.items()
        ]
        return "\n".join(
            [
                result.summary(),
                "",
                _table(("Block", "Required", "Largest force", "Channel"), peaks),
                "The direction of the forces and the spacing of the anchorages are not "
                "checked.",
                *_notes(*curves.values()),
            ]
        )

    def check_un_r17_08_seat(
        self,
        source: Source,
        test: Annotated[
            Literal[
                "seat_back", "head_restraint", "deceleration", "energy_dissipation"
            ],
            Field(
                description="seat_back: 530 N m about the R point. head_restraint: "
                "373 N m, then 890 N. deceleration: 20 g for 30 ms. "
                "energy_dissipation: headform on the rear of the seat"
            ),
        ],
        moment: Annotated[
            str,
            Field(description="Moment about the R point (seat_back, head_restraint)"),
        ] = "",
        displacement: Annotated[
            str, Field(description="Rearward displacement of the sphere")
        ] = "",
        force: Annotated[
            str, Field(description="Force on the head restraint (optional)")
        ] = "",
        acceleration: Annotated[
            str,
            Field(
                description="deceleration: the channel along the car. "
                "energy_dissipation: x acceleration of the headform; y and z are read "
                "with it"
            ),
        ] = "",
        broke: Annotated[
            bool | None,
            Field(description="Did the seat or head restraint break or a lock open"),
        ] = None,
        unit_system: Units = "mm-ms-kg",
    ) -> str:
        """Check a seat strength run or test against UN R17 (08 series): seat
        back, head restraint, seat deceleration or energy dissipation.
        Ask the user whether something broke: the curves do not tell."""

        def need(**given: str) -> None:
            missing = [name for name, value in given.items() if not value.strip()]
            if missing:
                raise ValueError(f"The test {test} needs {' and '.join(missing)}.")

        curves: Sequence[_Curve]
        if test == "seat_back":
            need(moment=moment)
            m = self._curve(source, moment, "moment", unit_system, 0)
            curves = [m]
            result = check_r17_08_seat_back(m.time, m.values, broke=broke)
        elif test == "head_restraint":
            need(moment=moment, displacement=displacement)
            m = self._curve(source, moment, "moment", unit_system, 0)
            x = self._curve(source, displacement, "length", unit_system, 0)
            curves = [m, x]
            f = None
            if force.strip():
                f = self._curve(source, force, "force", unit_system, 0)
                curves = [m, x, f]
            result = check_r17_08_head_restraint(
                m.time,
                m.values,
                x.on(m.time),
                force=None if f is None else f.on(m.time),
                head_restraint_broke=broke,
            )
        elif test == "deceleration":
            need(acceleration=acceleration)
            a = self._curve(source, acceleration, "acceleration", unit_system, 60)
            curves = [a]
            result = check_r17_08_deceleration(
                a.time,
                a.values,
                failure=broke,
                locks_released=False if broke is False else None,
            )
        else:
            need(acceleration=acceleration)
            curves = self._axes(source, acceleration, unit_system, 600)
            t = curves[0].time
            result = check_r17_08_energy_dissipation(
                t, resultant(*(c.on(t) for c in curves))
            )
        how = {
            "deceleration": "Filter CFC 60.",
            "energy_dissipation": "Filter CFC 600.",
        }
        return "\n".join(
            [
                result.summary(),
                "",
                *(f"Channel: {c.name}" for c in curves),
                how.get(test, "Not filtered."),
                *_notes(*curves),
            ]
        )


def _node_path(nodes: AsciiOutput, node: int, unit_system: str) -> Any:
    """(time in s, coordinates in mm) of a node in nodout."""
    if node not in nodes.ids:
        raise ValueError(f"Node {node} is not in nodout.")
    xyz = [
        np.asarray(nodes.channel(f"{axis}_coordinate", node), dtype=float)
        for axis in "xyz"
    ]
    return (
        np.asarray(nodes.time, dtype=float) * UNITS[unit_system][2] / 1000.0,
        np.column_stack(xyz) * LENGTH_TO_MM[unit_system],
    )
