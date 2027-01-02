"""The physical dimension of every field of a keyword card.

`rule_for` gives, for a keyword name, its cards written as text with one
token per field, in card order:

- ``.``: no unit (IDs, flags, factors, strains, angles in degrees).
- a name of `DIMENSIONS`: ``l`` length, ``t`` time, ``m`` mass, ``d``
  density, ``p`` stress, ``f`` force, ``e`` energy or moment, ``v``
  velocity, ``a`` acceleration, ``r`` strain rate or frequency ...
- ``@x:y``: the ID of a curve with abscissa ``x`` and ordinate ``y``;
  ``@x:y,z``: also a table of such curves with values ``z``. Rates
  written ``rl`` may be natural logarithms (a negative first value).
- ``?``: known to be there, but its unit is not known here; a value that
  is not zero is reported.
- ``~``: kept as it is, with a note (absolute solver tolerances).
- ``a~b``: ``a`` for positive values, ``b`` for negative ones.
- a final ``!``: a blank or 0 is reported, since what it means depends on
  the unit.
- a card ``*``: text and IDs only (ID and heading cards).
- a final ``#16``: the field is 16 characters wide (10 if not said).

A card can also be a function of the values read so far (`Values`), for
cards whose meaning depends on a flag. Keywords that are not in the table
are never guessed: `rule_for` returns None and the converter reports them.

The table is written from the keyword format and checked against the
field names in the comment lines that LS-PrePost writes into decks.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from crashmetrics.deck.cards import ASCII_OUTPUTS, MATERIAL_NAMES

__all__ = ["DIMENSIONS", "Rule", "Token", "Values", "parse_token", "rule_for"]

Exponents = tuple[int, int, int]

DIMENSIONS: dict[str, Exponents] = {
    ".": (0, 0, 0),
    "l": (1, 0, 0),
    "t": (0, 1, 0),
    "m": (0, 0, 1),
    "A": (2, 0, 0),  # area
    "V": (3, 0, 0),  # volume
    "I": (4, 0, 0),  # second moment of area
    "l5": (5, 0, 0),
    "d": (-3, 0, 1),  # density
    "p": (-1, -2, 1),  # stress, pressure, modulus
    "f": (1, -2, 1),  # force
    "e": (2, -2, 1),  # energy, moment
    "v": (1, -1, 0),
    "a": (1, -2, 0),
    "r": (0, -1, 0),  # rate, frequency
    "rl": (0, -1, 0),  # rate, or its natural logarithm
    "r2": (0, -2, 0),
    "1/v": (-1, 1, 0),
    "k": (0, -2, 1),  # force per length, energy per area
    "c": (0, -1, 1),  # force per velocity, mass per time
    "et": (2, -1, 1),  # moment per rotation rate
    "J": (2, 0, 1),  # moment of inertia
    "m/A": (-2, 0, 1),
    "m/l": (-1, 0, 1),
    "pt": (-1, -1, 1),  # viscosity
    "p/l": (-2, -2, 1),
    "1/p3": (3, 6, -3),
    "p2t": (-2, -3, 2),
    "cp": (2, -2, 0),  # energy per mass
    "kth": (1, -3, 1),  # conductivity (per degree)
    "h": (0, -3, 1),  # heat flow per area (per degree)
}
"""Dimension -> exponents of length, time and mass."""


@dataclass(frozen=True)
class Token:
    """One field: what a positive and a negative value are."""

    kind: str
    """A dimension, ``@`` (curve), ``?`` or ``~``."""
    curve: tuple[str, str, str] = ("", "", "")
    """Abscissa, ordinate and table value of a curve (`""`: no table)."""
    negative: Token | None = None
    default: bool = False
    width: int = 10


def parse_token(text: str) -> Token:
    width = 10
    if "#" in text:
        text, w = text.split("#")
        width = int(w)
    default = text.endswith("!")
    text = text.rstrip("!")
    negative = None
    if "~" in text and text != "~":
        text, other = text.split("~")
        negative = parse_token(other)
    if text.startswith("@"):
        axes, _, table = text[1:].partition(",")
        x, y = axes.split(":")
        for name in (x, y, table or "."):
            if name not in DIMENSIONS:
                raise ValueError(f"unknown dimension {name!r} in {text!r}")
        return Token("@", (x, y, table), negative, default, width)
    if text not in DIMENSIONS and text not in ("?", "~"):
        raise ValueError(
            f"unknown dimension {text!r} (one of {', '.join(DIMENSIONS)}, '?', "
            "'~' or '@x:y')"
        )
    return Token(text, negative=negative, default=default, width=width)


@dataclass
class Values:
    """The values of one record, for cards that depend on them (cards and
    fields counted from 1): ``v(card, field)`` of a card read before,
    ``last(field)`` of the card before this one, ``now(field)`` of the
    card the tokens are asked for."""

    options: frozenset[str] = frozenset()
    cards: list[list[str]] = field(default_factory=list)
    line: list[str] = field(default_factory=list)
    """The fields of the card the tokens are asked for (10 characters
    each)."""
    number: Callable[[str], float] = float
    rotational: Callable[[int], bool] = lambda mid: False
    """Whether the springs of a material are torsional."""

    def v(self, card: int, position: int) -> float:
        return self._number(self.text(card, position))

    def _number(self, t: str) -> float:
        try:
            return self.number(t) if t else 0.0
        except (ValueError, KeyError):
            return 0.0

    def last(self, position: int, back: int = 1) -> float:
        return self.v(len(self.cards) + 1 - back, position)

    def now(self, position: int) -> float:
        return self._number(self.text_now(position))

    def text_now(self, position: int) -> str:
        return self.line[position - 1].strip() if position <= len(self.line) else ""

    def text(self, card: int, position: int) -> str:
        if not 0 < card <= len(self.cards) or position > len(self.cards[card - 1]):
            return ""
        return self.cards[card - 1][position - 1].strip()


CardRule = str | Callable[[Values], "str | list[str] | None"]
"""The tokens of a card, or a function giving them: None when there is no
such card, a list for several cards in a row."""


@dataclass(frozen=True)
class Rule:
    cards: tuple[CardRule, ...] = ()
    rows: str = ""
    """Tokens of the lines that follow, until the block ends."""
    title: bool = False
    """A title line starts each record."""
    repeat: bool = False
    no_units: bool = False
    """Nothing on these cards has a unit."""


def _r(*cards: CardRule, **kw: Any) -> Rule:
    return Rule(tuple(cards), **kw)


_NONE = Rule(no_units=True)
_8 = ". . . . . . . ."


# --- Materials ----------------------------------------------------------------

_NAMES = {
    **{v: k for k, v in MATERIAL_NAMES.items()},
    "ORTHOTROPIC_ELASTIC": "002",
    "ELASTIC_PLASTIC_THERMAL": "004",
    "VISCOELASTIC": "006",
    "HIGH_EXPLOSIVE_BURN": "008",
    "JOHNSON_COOK": "015",
    "POWER_LAW_PLASTICITY": "018",
    "RIGID_DISCRETE": "220",
    "COMPOSITE_DAMAGE": "022",
    "HONEYCOMB": "026",
    "FABRIC": "034",
    "LAMINATED_COMPOSITE_FABRIC": "058",
    "LINEAR_ELASTIC_DISCRETE_BEAM": "066",
    "NONLINEAR_ELASTIC_DISCRETE_BEAM": "067",
    "CABLE_DISCRETE_BEAM": "071",
    "GENERAL_VISCOELASTIC": "076",
    "HYPERELASTIC_RUBBER": "077_H",
    "OGDEN_RUBBER": "077_O",
    "VACUUM": "140",
    "SPOTWELD_DAIMLERCHRYSLER": "100_DA",
    "SPRING_NONLINEAR_ELASTIC": "S04",
    "DAMPER_NONLINEAR_VISCOUS": "S05",
}
_NAMES.pop("TAILORED_PROPERTIES", None)
_VARIANTS = {"024": {"LOG_INTERPOLATION"}, "083": {"LOG_LOG_INTERPOLATION"}}
"""Name endings that do not change the cards."""


def _spring(linear: str, rotational: str) -> Callable[[Values], str]:
    return lambda s: rotational if s.rotational(int(s.now(1))) else linear


def _cohesive_density(s: Values) -> str:
    return "m/A" if s.now(3) == 1 else "d"


def _first(rest: str) -> Callable[[Values], str]:
    """MID RO ROFLG INTFAIL of cohesive materials: RO per volume or area."""
    return lambda s: f". {_cohesive_density(s)} . . {rest}"


def _power_law(s: Values) -> str:
    """SIGY EPSF VP of ``*MAT_018``: up to 0.02, SIGY is the strain at yield."""
    return "? . ." if 0 < s.now(1) <= 0.02 else "p . ."


def _barlat_law(s: Values) -> str:
    return {1: "p p", 2: "p .", 3: "? ?"}.get(int(s.now(5)), "? ?")


def _fabric_forms(s: Values) -> str | None:
    """Card of the stress-strain curves of fabric forms 4, 14, -14, 24."""
    if abs(int(s.v(3, 6))) in (4, 14, 24):
        return "@.:p @.:p @.:p @.:p @.:p @.:p ."
    return None


def _leakage(s: Values, opt: int) -> str:
    """FLC and FAC: factors, or above FVOPT 6 a flow speed."""
    if abs(s.now(opt)) >= 7:
        return ".~? v~?"
    return ".~? .~?"


def _fabric_coating(s: Values) -> str | None:
    if int(s.v(3, 6)) == -14:
        return "? ? ? . p p l"
    return None


def _tfail(s: Values) -> str:
    """TFAIL of *MAT_054: a time step up to 0.1, a ratio above."""
    return "t" if s.now(1) <= 0.1 else "."


_PLASTIC_POINTS = (_8, "p p p p p p p p")

_MAT: dict[str, Rule] = {
    "001": _r(". d p . ? ? p"),
    "002": _r(
        ". d p p p . . .",
        "p p p . p p",
        "l l l . . . . .",
        _8,
    ),
    "003": _r(". d p . p p .", "r . . ."),
    "004": _r(". d", _8, _8.replace(".", "p"), _8, _8, *[_8.replace(".", "p")] * 2),
    "006": _r(". d p p p r"),
    "008": _r(". d v p . p p p"),
    "009": _r(". d p pt . . p ."),
    "015": _r(
        ". d p p . t . .",
        lambda s: f"p p . . . . . r{'!' if s.now(4) else ''}",
        "cp p . . . . . .",
        ". ? . . . ? ?",
    ),
    "018": _r(
        ". d p . p . r .",
        _power_law,
    ),
    "020": _r(". d p . . . . .", ". . . . l l l", _8),
    "220": _r(". d p ."),
    "022": _r(
        ". d p p p . . .",
        "p p p p . . .",
        "l l l . . .",
        _8,
        "p p p p 1/p3 p p p",
    ),
    "024": _r(
        ". d p . p p .~? t",
        "r . @.:p,rl @r:. . ?",
        *_PLASTIC_POINTS,
    ),
    "026": _r(
        ". d p . p . . p",
        "@.:p~? @.:p~? @.:p~? @.:p~? @.:p~? @.:p~? @.:p~? @r:.",
        "p p p p p p . .",
        "l l l . . . .",
        _8,
    ),
    "027": _r(". d . p p .", "l l l @l:f"),
    "034": _r(
        ". d p p p . . .",
        "p p p . p . . .",
        lambda s: f". {_leakage(s, 7)} . . . . .",
        ". t . . . . . .",
        ". . . . . . . .",
        _fabric_forms,
        _fabric_coating,
    ),
    "036": _r(
        lambda s: f". d p . . {_barlat_law(s)} .",
        ". . . . @.:p,rl . ? .",
        ". r . ? . ?",
        "l l l . . .",
        _8,
    ),
    "037": _r(". d p . p p . @.:p"),
    "054": _r(
        ". d p p p . . .",
        "p p p p . . .",
        "l l l . . . .",
        _8,
        lambda s: f"{_tfail(s)} 1/p3 . . . . . .",
        "p p p p p . .",
        ". . . . .",
        "? ? ? ? ? ? ? ?",
        "? ? ? ? ? ? ? ?",
    ),
    "057": _r(". d p @.:p p . r .", ". . . p r p ."),
    "058": _r(
        ". d p~? p~? p~? . p .",
        "p~? p~? p~? . . . . .",
        ". t . . . . . .",
        "l l l . . . . .",
        _8,
        ". . . . . ? ? ?",
        "p~? p~? p~? p~? p~? ? ? ?",
    ),
    "063": _r(". d p . @.:p,r p . ."),
    "066": _r(". d k k k e e e", "c c c et et et", "f f f e e e"),
    "067": _r(
        ". d @l:f @l:f @l:f @.:e @.:e @.:e",
        "@v:f @v:f @v:f @r:e @r:e @r:e",
        "f f f e e e",
        "f f f e e e",
        "l l l . . .",
    ),
    "071": _r(". d p~k @.:p f t t .", "? ? ? ? ? ? ? ?"),
    "076": _r(". d p . . . . .", "@t:p . r t @t:p . r t", rows="p r p r"),
    "077_H": _r(
        ". d . . . p p .",
        lambda s: "l l l @l:f . @t:p r t" if s.v(1, 4) > 0 else "p p p p p p ? ?",
        rows="p r p p ? ?",
    ),
    "077_O": _r(
        ". d . . . p p .",
        lambda s: "l l l @l:f . @t:p r t" if s.v(1, 4) > 0 else "p p p p p p p p",
        lambda s: None if s.v(1, 4) > 0 else _8,
        rows="p r ? ?",
    ),
    "081": _r(". d p . p p . t", "r . @.:p,rl @r:. . . @.:. .", *_PLASTIC_POINTS),
    "083": _r(
        ". d p p p . . @.:p,r",
        _8,
        "? ? ? ? ? ? ? ?",
        "? ? ? . p r r .",
        ". r . ? ? ? ? ?",
    ),
    "089": _r(". d p .", "r . @.:p,rl @r:.", ". . . @r:. ."),
    "098": _r(". d p . .", lambda s: f"p p . . . p p r{'!' if s.now(4) else ''}"),
    "100": _r(". d p . p~@.:p p t t", ".~? f f f e e e ."),
    "100_DA": _r(
        ". d p . p p t t", ". ? ? ? ? ? ? .", ". ? ? l . ? ? ?", "? ? ? ? ? ? ? ?"
    ),
    "123": _r(". d p . p p .~? t", "r . @.:p,rl @r:. . . . .", *_PLASTIC_POINTS),
    "124": _r(
        ". d p . r . .~? t",
        "@.:p @.:p @r:. @r:. . @r:. p .",
        "p p p p .",
        "p",
        rows="p r",
    ),
    "138": _r(_first("p/l p/l k~? k~?"), ". p~? p~? l l . ? ?"),
    "140": _r(". d"),
    "181": _r(
        ". d p . p p . .",
        "l l l @l:f,r . . . .",
        "@l:f . . . . . ? ?",
    ),
    "184": _r(_first("p/l p/l p p")),
    "186": _r(_first(". @.:. k~? k~?"), ". p~? p~? . @.:."),
    "187": _r(
        ". d p p p . . .",
        "@.:p,r @.:p,r @.:p,r @.:p,r .~@.:. @.:. . .",
        "@.:. .~? . @.:. @l:. ? ? ?",
        _8,
        "@r:p r . ? ? ? ? ?",
    ),
    "240": _r(
        _first("p p l ."),
        "k~? k r p~? p r . ?",
        "k~? k r p~? p r . ?",
    ),
    "B01": _r(". m/l @.:f @.:f l . . p", "? ? ? ? ? ? ? ?"),
    "S01": _r(_spring(". k", ". e")),
    "S02": _r(_spring(". c", ". et")),
    "S04": _r(_spring(". @l:f @v:.", ". @.:e @r:.")),
    "S05": _r(_spring(". @v:f", ". @r:e")),
}


_MAT_ADD: dict[str, Rule] = {
    "EROSION": _r(
        ". ? p . . . . .",
        "p p p .~@r:. . p p2t t",
        lambda s: (
            ". . @.:. .~@.:. . . .~@l:. @l:."
            if s.now(1) in (0, 1)
            else "? ? ? ? ? ? ? ?"
        ),
        ". l . @rl:. . . ? ?",
    ),
    "THERMAL_EXPANSION": _NONE,
    "AIRBAG_POROSITY_LEAKAGE": _r(lambda s: f". {_leakage(s, 5)} . . . . ."),
}


_MAT_ADD["DAMAGE_GISSMO"] = _r(
    ". . l . ? ? ? ?",
    "@.:. .~@.:. . . .~@l:. @l:. ? ?",
    "@rl:. . . ? ? ? ? ?",
    "? ? ? ? ? ? ? ?",
)

_THERMAL = {
    "ISOTROPIC": _r(". d ? ? . cp", "cp kth"),
    "ORTHOTROPIC": _r(". d ? ? . . cp", "cp kth kth kth", "l l l . . .", ". . ."),
}


def _material(name: str) -> Rule | None:
    number = ""
    m = re.match(r"^(\d{3}(?:_H|_O|_DA)?|[SB]\d\d)(?:_(.+))?$", name)
    variant = ""
    if m:
        number, variant = m.group(1), m.group(2) or ""
    elif name in _NAMES:
        number = _NAMES[name]
    else:
        for full in _NAMES:
            if name.startswith(full + "_") and name[len(full) + 1 :] in _VARIANTS.get(
                _NAMES[full], ()
            ):
                number = _NAMES[full]
    if variant and variant not in _VARIANTS.get(number, ()):
        return None
    return _MAT.get(number)


# --- Sections -----------------------------------------------------------------


def _beam(s: Values) -> str:
    form = int(s.v(1, 2))
    first = s.text_now(1)
    if form in (0, 1, 4, 5, 7, 8, 9, 11):
        return "l l l l . . . ."
    if form in (2, 3, 12, 13) and first[:1].isalpha():
        return ". l l l l l l ."
    if form in (2, 12, 13):
        return "A I I I A I ? ?"
    if form == 3:
        return "A t p ? ? ? ? ?"
    if form == 6:
        return "V J . A l ? ? ?"
    return "? ? ? ? ? ? ? ?"


def _discrete_section(s: Values) -> str:
    return ". . . r . ." if s.now(2) == 1 else ". . . v l l"


_ANGLES = _8


def _layers(s: Values) -> int:
    nip = int(s.v(1, 4)) or 2
    return -(-nip // 8) if s.v(1, 7) == 1 else 0


def _angle_card(i: int) -> Callable[[Values], str | None]:
    return lambda s: _ANGLES if _layers(s) > i else None


_SECTIONS: dict[str, Rule] = {
    "SHELL": _r(
        lambda s: _8 if s.now(2) < 100 else "? ? ? ? ? ? ? ?",
        "l l l l . m/A . .",
        *[_angle_card(i) for i in range(20)],
        repeat=True,
    ),
    "SOLID": _r(
        lambda s: ". . . . . . . l" if s.now(2) < 100 else "? ? ? ? ? ? ? ?",
        repeat=True,
    ),
    "TSHELL": _r(_8, *[_angle_card(i) for i in range(20)], repeat=True),
    "BEAM": _r(". . . . . . m/l .", _beam, repeat=True),
    "DISCRETE": _r(
        _discrete_section,
        lambda s: ". ." if s.v(1, 2) == 1 else "l l",
        repeat=True,
    ),
    "SEATBELT": _r(". A l", repeat=True),
    "SPH": _r(". . . . l t t .", repeat=True),
}


# --- Contacts -----------------------------------------------------------------

_STANDARD = re.compile(
    r"^(AUTOMATIC_(SINGLE_SURFACE|SURFACE_TO_SURFACE|NODES_TO_SURFACE|GENERAL"
    r"|BEAMS_TO_SURFACE|ONE_WAY_SURFACE_TO_SURFACE)"
    r"|SURFACE_TO_SURFACE|NODES_TO_SURFACE|SINGLE_SURFACE|ONE_WAY_SURFACE_TO_SURFACE"
    r"|FORMING_(SURFACE_TO_SURFACE|NODES_TO_SURFACE|ONE_WAY_SURFACE_TO_SURFACE)"
    r"|AIRBAG_SINGLE_SURFACE|FORCE_TRANSDUCER(_PENALTY|_CONSTRAINT)?"
    r"|ERODING_(SINGLE_SURFACE|SURFACE_TO_SURFACE|NODES_TO_SURFACE)"
    r"|TIED_(SURFACE_TO_SURFACE|NODES_TO_SURFACE|SHELL_EDGE_TO_SURFACE"
    r"|SHELL_EDGE_TO_SOLID)|SPOTWELD|SPOTWELD_WITH_TORSION)"
    r"(_(MORTAR|TIEBREAK|THERMAL|OFFSET|BEAM_OFFSET|CONSTRAINED_OFFSET|SMOOTH"
    r"|MORTAR_TIED))*$"
)


def _friction(s: Values) -> str:
    """FS FD DC VC: FS 2 makes FD a table."""
    if s.now(1) in (2, -2):
        return ". ? 1/v p"
    return ". . 1/v p"


def _tiebreak(s: Values) -> str:
    """OPTION NFLS SFLS PARAM ERATEN ERATES CT2CN CN."""
    option = abs(int(s.now(1)))
    if option in (6, 8):  # PARAM: critical distance
        return ". p~? p~? l k k . p/l"
    if option in (2, 3, 7, 9, 10, 11):  # PARAM: angle, exponent or flag
        return ". p~? p~? . k k . p/l"
    return ". ? ? ? ? ? ? ?"


def _contact(keyword: str) -> Rule | None:
    words = keyword.split("_")[1:]
    options = {w for w in words if w in ("ID", "TITLE", "MPP")}
    sub = "_".join(w for w in words if w not in ("ID", "TITLE", "MPP"))
    if sub == "INTERIOR":
        return _NONE
    if not _STANDARD.match(sub):
        return None
    cards: list[CardRule] = []
    if options & {"ID", "TITLE"}:
        cards.append("*")
    if "MPP" in options:
        cards.append(". . @t:. . . . . .")
        cards.append(lambda s: ". . . . ." if s.text_now(1).startswith("&") else None)
    cards += [
        _8,
        lambda s: f"{_friction(s)} . . t t",
        ". . l l . . . .",
    ]
    if "TIEBREAK" in sub:
        cards.append(_tiebreak)
    if "THERMAL" in sub:
        cards.append("kth h h l l . . .")
    if sub.startswith("ERODING"):
        cards.append(". . .")
    pen = "." if sub.startswith("AUTOMATIC") and "MORTAR" not in sub else "l"
    cards += [
        ". . @t:. . . . . .",
        f"{pen} . . . . . l p",
        ". . . t . . . .",
        ". t . . . . . .",
        _8,
        _8,
        "? ? ? ? ? ? ? ?",
    ]
    return Rule(tuple(cards))


# --- Constraints --------------------------------------------------------------


_INERTIA: tuple[CardRule, ...] = (
    "l l l m . .",
    "J J J J J J",
    "v v v r r r",
    lambda s: "l l l l l l ." if s.last(5, back=3) == 1 else None,
)
"""The cards of a rigid body's mass and inertia; the last one only with a
local system (IRCS 1)."""


_JOINTS = {
    "SPHERICAL",
    "REVOLUTE",
    "CYLINDRICAL",
    "PLANAR",
    "UNIVERSAL",
    "TRANSLATIONAL",
    "LOCKING",
}


def _constrained(keyword: str) -> Rule | None:
    words = keyword.split("_")[1:]
    sub = "_".join(words)
    if sub.startswith("EXTRA_NODES") or sub in (
        "RIGID_BODIES",
        "ADAPTIVITY",
        "TIED_NODES_FAILURE",
        "SHELL_TO_SOLID",
        "LINEAR_GLOBAL",
        "LINEAR_LOCAL",
        "INTERPOLATION",
        "INTERPOLATION_LOCAL",
    ):
        return _NONE
    if sub in ("NODE_SET", "NODE_SET_ID"):
        head = ("*",) if sub.endswith("ID") else ()
        return Rule((*head, ". . t"), repeat=True)
    if sub in ("SPOTWELD", "SPOTWELD_ID"):
        head = ("*",) if sub.endswith("ID") else ()
        return Rule((*head, ". . f f . . t ."), repeat=True)
    if words[:3] == ["NODAL", "RIGID", "BODY"]:
        opts = set(words[3:])
        if not opts <= {"SPC", "INERTIA", "TITLE", "OVERRIDE"} or "OVERRIDE" in opts:
            return None
        if not opts - {"TITLE"}:
            return _NONE
        cards: list[CardRule] = [_8]
        if "SPC" in opts:
            cards.append(_8)
        if "INERTIA" in opts:
            cards += _INERTIA
        return Rule(tuple(cards), title="TITLE" in opts)
    if words[0] == "JOINT" and len(words) > 1:
        if words[1] in _JOINTS:
            opts = set(words[2:])
            if not opts <= {"ID", "TITLE", "LOCAL", "FAILURE"}:
                return None
            cards = ["*"] if opts & {"ID", "TITLE"} else []
            cards.append(_8)
            if "LOCAL" in opts:
                cards.append(". .")
            if "FAILURE" in opts:
                cards += [". t .", "f f f e e e"]
            return Rule(tuple(cards), repeat=True)
        if words[1:3] == ["STIFFNESS", "GENERALIZED"]:
            if not set(words[3:]) <= {"TITLE"}:
                return None
            return _r(
                _8,
                "@.:e @.:e @.:e @r:e @r:e @r:e",
                "e e~@.:e e e~@.:e e e~@.:e",
                ". . . . . .",
                title="TITLE" in words,
                repeat=True,
            )
        if words[1:3] == ["STIFFNESS", "TRANSLATIONAL"]:
            if not set(words[3:]) <= {"TITLE"}:
                return None
            return _r(
                _8,
                "@l:f @l:f @l:f @v:f @v:f @v:f",
                "k f~@l:f k f~@l:f k f~@l:f",
                "l l l l l l",
                title="TITLE" in words,
                repeat=True,
            )
    return None


# --- Load case ----------------------------------------------------------------


def _motion(s: Values) -> str:
    dof, vad = abs(int(s.now(2))), int(s.now(3))
    turn = dof in (5, 6, 7, 8, 9, 10, 11)
    names = (("v", "a", "l", "?", "l"), ("r", "r2", ".", "?", "?"))[turn]
    y = names[vad] if 0 <= vad < len(names) else "?"
    return f". . . {'?' if y == '?' else f'@t:{y}'} . . t t"


def _motion_offsets(s: Values) -> str | None:
    if abs(int(s.last(2))) in (9, 10, 11) or int(s.last(3)) == 4:
        return "l l . . ."
    return None


def _boundary(keyword: str) -> Rule | None:
    k = keyword[len("BOUNDARY_") :]
    words = k.split("_")
    if k.startswith(("SPC_NODE", "SPC_SET")):
        opts = set(words[2:])
        if "BIRTH" not in opts:
            return _NONE
        head = ("*",) if "ID" in opts else ()
        return Rule((*head, _8, "t t"), repeat=True)
    if k.startswith("PRESCRIBED_MOTION_"):
        what, opts = words[2], set(words[3:])
        if what not in ("NODE", "SET", "RIGID") or not opts <= {"ID", "LOCAL"}:
            return None
        head = ("*",) if "ID" in opts else ()
        return Rule((*head, _motion, _motion_offsets), repeat=True)
    if k in ("TEMPERATURE_NODE", "TEMPERATURE_SET"):
        return _r(". @t:. . . t t", repeat=True)
    if k == "CONVECTION_SET":
        return _r(
            ". .",
            lambda s: ". h @t:. . ." if s.now(1) == 0 else "@t:h . @t:. . .",
            repeat=True,
        )
    if k == "NON_REFLECTING":
        return _NONE
    return None


def _point_load(s: Values) -> str:
    dof = abs(int(s.now(2)))
    y = "f" if dof in (1, 2, 3, 4) else "e" if dof in (5, 6, 7, 8) else "?"
    return f". . {'?' if y == '?' else f'@t:{y}'} . . . . ."


def _more_nodes(s: Values) -> str | None:
    return ". . ." if s.last(8) > 0 else None


def _load(keyword: str) -> Rule | None:
    k = keyword[len("LOAD_") :]
    if k in ("BODY_X", "BODY_Y", "BODY_Z"):
        return _r("@t:a . @t:a l l l .")
    if k in ("BODY_RX", "BODY_RY", "BODY_RZ"):
        return _r("@t:r . @t:r l l l .")
    if k == "BODY_PARTS":
        return _NONE
    if k in ("NODE_POINT", "NODE_SET", "RIGID_BODY"):
        return _r(_point_load, repeat=True)
    if k in ("SEGMENT", "SEGMENT_ID"):
        head = ("*",) if k.endswith("ID") else ()
        return Rule((*head, "@t:p . t . . . . .", _more_nodes), repeat=True)
    if k in ("SEGMENT_SET", "SEGMENT_SET_ID"):
        head = ("*",) if k.endswith("ID") else ()
        return Rule((*head, ". @t:p . t . ."), repeat=True)
    if k in ("SHELL_ELEMENT", "SHELL_SET", "SHELL_ELEMENT_ID", "SHELL_SET_ID"):
        head = ("*",) if k.endswith("ID") else ()
        return Rule((*head, ". @t:p . t"), repeat=True)
    if k in ("GRAVITY_PART", "GRAVITY_PART_SET"):
        return _r(". . @t:. a @t:. . .", repeat=True)
    return None


def _stresses(before: int, points: Callable[[Values], float], history: int) -> Rule:
    """Initial stresses: a header, then for every point ``before`` values
    without a unit, six stresses, the plastic strain and the history
    variables (field ``history`` of the header), whose units depend on the
    material. In the large format there are 5 values of 16 characters."""
    large = {3: 4, 4: 6, 6: 5}[history]

    def cards(s: Values) -> list[str]:
        values = ["."] * before + ["p"] * 6 + ["."]
        more = ["?"] * int(s.last(history))
        if s.last(large):
            row = [f"{t}#16" for t in values + more]
            one = [" ".join(row[i : i + 5]) for i in range(0, len(row), 5)]
        else:
            one = [" ".join(values)]
            one += [" ".join(more[i : i + 8]) for i in range(0, len(more), 8)]
        return one * int(points(s))

    head = {
        3: ". . . . . ? ? ?",  # solids
        4: ". . . . ? . ? ?",  # shells
        6: ". . . . . . ?",  # beams
    }[history]
    return Rule((head, cards), repeat=True)


def _initial(keyword: str) -> Rule | None:
    k = keyword[len("INITIAL_") :]
    if k == "VELOCITY":
        return _r(
            ". . . . .",
            "v v v r r r",
            lambda s: "v v v r r r" if s.v(1, 2) > 0 else None,
            repeat=True,
        )
    if k in ("VELOCITY_NODE", "VELOCITY_RIGID_BODY"):
        return _r(". v v v r r r .", repeat=True)
    if k == "VELOCITY_GENERATION":
        return _r(". . r v v v . .", "l l l . . . . .", repeat=True)
    if k in ("TEMPERATURE_NODE", "TEMPERATURE_SET", "VOID_PART", "VOID_SET"):
        return _NONE
    if k in ("STRAIN_SOLID", "STRAIN_SHELL"):
        return _NONE
    if k == "STRESS_SOLID":
        return _stresses(0, lambda s: s.last(2), 3)
    if k == "STRESS_SHELL":
        return _stresses(1, lambda s: s.last(2) * s.last(3), 4)
    if k == "STRESS_BEAM":
        # One point: a resultant beam, with forces and moments.
        rule = _stresses(0, lambda s: s.last(3), 6)
        return Rule(
            (
                lambda s: ". . ? . . . ?" if s.now(3) <= 1 else ". . . . . . ?",
                rule.cards[1],
            ),
            repeat=True,
        )
    if k in ("AXIAL_FORCE_BEAM", "AXIAL_FORCE_BEAM_SET"):
        return _r(". @t:f . .", repeat=True)
    if k == "DETONATION":
        return _r(". l l l t . .", repeat=True)
    if k == "FOAM_REFERENCE_GEOMETRY":
        return _r(rows=".#8 l#16 l#16 l#16")
    return None


def _wall(keyword: str) -> Rule | None:
    words = keyword.split("_")[1:]
    opts = set(words[1:])
    head: list[CardRule] = ["*"] if opts & {"ID", "TITLE"} else []
    opts -= {"ID", "TITLE"}
    if words[0] == "PLANAR":
        if not opts <= {"ORTHO", "FINITE", "MOVING", "FORCES"}:
            return None
        cards = [*head, ". . . l t t .", "l l l l l l . v"]
        if "ORTHO" in opts:
            cards += [". . . . 1/v 1/v", ". . . . ."]
        if "FINITE" in opts:
            cards.append("l l l l l")
        if "MOVING" in opts:
            cards.append("m v")
        if "FORCES" in opts:
            cards.append(_8)
        return Rule(tuple(cards))
    if words[0] != "GEOMETRIC" or len(words) < 2:
        return None
    shape = {
        "FLAT": "l l l l l",
        "PRISM": "l l l l l l",
        "CYLINDER": "l l ?",
        "SPHERE": "l",
    }.get(words[1])
    opts -= {words[1]}
    if shape is None or not opts <= {"MOTION", "DISPLAY"}:
        return None
    cards = [*head, ". . . t t", "l l l l l l .", shape]
    if "MOTION" in opts:
        cards.append(
            lambda s: (
                f"@t:{'v' if s.now(2) == 0 else 'l'} . . . ."
                if s.now(2) in (0, 1)
                else "? . . . ."
            )
        )
    if "DISPLAY" in opts:
        cards.append(". d p .")
    return Rule(tuple(cards))


# --- Control, output, definitions ---------------------------------------------

_CONTROL: dict[str, Rule] = {
    "TERMINATION": _r("t . . . . . ."),
    "TIMESTEP": _r("t . . t t @t:t . .", ". @t:t . . . . . ."),
    "ENERGY": _NONE,
    "HOURGLASS": _NONE,
    "SHELL": _NONE,
    "ACCURACY": _NONE,
    "BULK_VISCOSITY": _NONE,
    "SOLID": _NONE,
    "PARALLEL": _NONE,
    "CPU": _NONE,
    "RIGID": _NONE,
    "SOLUTION": _NONE,
    "OUTPUT": _r(". . . . t . . .", ". . . . . t . .", _8, _8),
    "CONTACT": _r(_8, _8, ". . 1/v p l . . .", _8, ". . . t . . . .", _8, _8),
    "DYNAMIC_RELAXATION": _r(". . . t . . . .", _8),
    "IMPLICIT_GENERAL": _r(".~@t:. t . . . . . ."),
    "IMPLICIT_AUTO": _r(".~@t:t . . t t~@t:t t . ."),
    "IMPLICIT_SOLUTION": _r(
        ". . . . . . . ~",
        ". . . . .~l . .",
        ". . ? . . . . ?",
        ". . . l . . .",
    ),
    "IMPLICIT_SOLVER": _NONE,
    "IMPLICIT_DYNAMICS": _r(".~@t:. . . t t t . ."),
    "IMPLICIT_STABILIZATION": _r(". .~@t:. t t"),
    "IMPLICIT_EIGENVALUE": _r(". r . r . r . ?", _8),
    "SPH": _r(". . t . . . t v", _8, _8),
    "THERMAL_SOLVER": _r(". . . . . . . h", ". . ~ . . . . ."),
    "THERMAL_NONLINEAR": _NONE,
    "THERMAL_TIMESTEP": _r(". . t t t . . @t:t"),
}


def _control(keyword: str) -> Rule | None:
    k = keyword[len("CONTROL_") :]
    if k.startswith("MPP_") and "REGION" not in k:
        return _NONE
    return _CONTROL.get(k)


_PLOT = "t @t:t . . . . . ."
_BINARY = {
    "D3PLOT": _r(_PLOT, ". t r t . ."),
    "D3THDT": _r(_PLOT),
    "INTFOR": _r(_PLOT, _8),
    "D3PART": _r(_PLOT),
    "FSIFOR": _r(_PLOT),
    "D3DUMP": _r(_8),
    "RUNRSF": _r(_8),
    "D3DRLF": _r(_8),
    "D3PROP": _NONE,
}


def _database(keyword: str) -> Rule | None:
    k = keyword[len("DATABASE_") :]
    words = k.split("_")
    if k in ASCII_OUTPUTS:
        return _r("t . @t:t . ? ? ? ?")
    if words[0] == "BINARY":
        return _BINARY.get("_".join(words[1:]))
    if words[0] == "HISTORY" or k in (
        "EXTENT_BINARY",
        "FORMAT",
        "NODAL_FORCE_GROUP",
        "EXTENT_INTFOR",
    ):
        return _NONE
    if k.startswith("CROSS_SECTION_SET"):
        return _NONE
    if k in ("CROSS_SECTION_PLANE", "CROSS_SECTION_PLANE_ID"):
        head = ("*",) if k.endswith("ID") else ()
        return Rule((*head, ". l l l l l l l", "l l l l l . . ."), repeat=True)
    return None


_TRANSFORMATIONS = {
    "TRANSL": ". l l l",
    "SCALE": _8,
    "ROTATE": ". . . . l l l .",
    "MIRROR": ". l l l l l l .",
    "POINT": ". . l l l",
    "POS6P": _8,
    "POS6N": _8,
    "TRANSL2ND": ". . . l",
    "ROTATE3NA": _8,
}


def transformation(option: str) -> str:
    """The card of one line of ``*DEFINE_TRANSFORMATION``."""
    return _TRANSFORMATIONS.get(option.upper(), ". ? ? ? ? ? ? ?")


def _connection(s: Values) -> str:
    """CONID PRUL AREAEQ - DGTYP MOARFL: AREAEQ 1 and -1 are formulas for
    millimetres and metres."""
    return ". . ? . . . ? ?"


def _weld_strength(s: Values) -> str:
    """- DSIGY DETAN DDGPR DRANK DSN DSB DSS: functions with PRUL."""
    return "? ? ? ? ? ? ? ?" if s.last(2) else ". p p . . p p p"


_DEFINE: dict[str, Rule] = {
    "BOX": _r(". l l l l l l", repeat=True),
    "COORDINATE_SYSTEM": _r(". l l l l l l .", "l l l .", repeat=True),
    "CURVE_SMOOTH": _r(". . l t t t v ."),
    "COORDINATE_NODES": _NONE,
    "COORDINATE_VECTOR": _NONE,
    "VECTOR": _r(". l l l l l l .", repeat=True),
    "SD_ORIENTATION": _NONE,
    "CONNECTION_PROPERTIES": _r(
        _connection, _weld_strength, ". . . @r:. @r:. @r:. ? ?"
    ),
    "FRICTION": _r(". . . 1/v p . . .", rows=". . . . 1/v p . ."),
}


def _define(keyword: str) -> Rule | None:
    k = keyword[len("DEFINE_") :]
    return _DEFINE.get(k)


_DAMPING: dict[str, Rule] = {
    "GLOBAL": _r("@t:r r . . . . . ."),
    "PART_MASS": _r(
        ". @t:r . .",
        lambda s: ". . . . . ." if s.last(4) == 1 else None,
        repeat=True,
    ),
    "PART_STIFFNESS": _r(". .~t", repeat=True),
    "FREQUENCY_RANGE": _r(". r r . . . ."),
    "FREQUENCY_RANGE_DEFORM": _r(". r r . . . ."),
    "RELATIVE": _r(". r . . . @t:."),
}
for _name in ("PART_MASS", "PART_STIFFNESS"):
    _DAMPING[_name + "_SET"] = _DAMPING[_name]


def _sensor(s: Values) -> str:
    return {
        1: ". . a t . . . .",
        2: ". v t . . . . .",
        3: "t . . . . . . .",
        4: ". . l l . . . .",
    }.get(int(s.last(2)), "? ? ? ? ? ? ? ?")


def _pretension(s: Values) -> str:
    kind = int(s.last(2))
    return ". t @t:l f ? ? ? ?" if kind == 1 else "? ? ? ? ? ? ? ?"


_ELEMENTS: dict[str, Rule] = {
    "MASS": _r(rows=".#8 .#8 m#16 .#8"),
    "MASS_NODE_SET": _r(rows=".#8 .#8 m#16 .#8"),
    "MASS_PART": _r(rows=".#8 m#16 m#16 .#8"),
    "MASS_PART_SET": _r(rows=".#8 m#16 m#16 .#8"),
    "INERTIA": _r(".#8 .#8 .#8", "J J J J J J m", repeat=True),
    "INERTIA_OFFSET": _r(".#8 .#8 .#8", "J J J J J J m", "l l l", repeat=True),
    "DISCRETE": _r(rows=".#8 .#8 .#8 .#8 .#8 .#16 .#8 l#16"),
    "SEATBELT": _r(rows=".#8 .#8 .#8 .#8 .#8 l#16 .#8 .#8"),
    "SEATBELT_ACCELEROMETER": _r(rows=". . . . . . m"),
    "SEATBELT_SENSOR": _r(". . .", _sensor, repeat=True),
    "SEATBELT_RETRACTOR": _r(_8, "t l @l:f @l:f l ? ? ?", repeat=True),
    "SEATBELT_PRETENSIONER": _r(_8, _pretension, repeat=True),
    "SEATBELT_SLIPRING": _r(". . . .~@t:. . t .~@t:. .", repeat=True),
    "SPH": _r(rows=".#8 .#8 m~V#16 .#8"),
    "DISCRETE_SPHERE": _r(rows=".#8 .#8 m#16 J#16 l#16 .#8"),
    "DISCRETE_SPHERE_VOLUME": _r(rows=".#8 .#8 V#16 l5#16 l#16 .#8"),
}
_ELEMENT_EXTRAS: dict[str, dict[str, str]] = {
    "SHELL": {
        "THICKNESS": "l#16 l#16 l#16 l#16 .#16",
        "BETA": "l#16 l#16 l#16 l#16 .#16",
        "MCID": "l#16 l#16 l#16 l#16 .#16",
        "OFFSET": "l#16",
        "DOF": ".",
    },
    "SOLID": {"ORTHO": "", "DOF": "."},
    "TSHELL": {"BETA": "."},
    "BEAM": {
        "ORIENTATION": ".",
        "PID": ".",
        "SCALAR": "V#16 J#16 . . .",
        "SCALR": "V#16 J#16 . . .",
        "THICKNESS": "?#16 ?#16 ?#16 ?#16 ?#16",
        "SECTION": ". l l l l l l",
    },
}


def _element(keyword: str) -> Rule | None:
    k = keyword[len("ELEMENT_") :]
    if k in _ELEMENTS:
        return _ELEMENTS[k]
    words = k.split("_")
    table = _ELEMENT_EXTRAS.get(words[0])
    if table is None or not set(words[1:]) <= {
        *table,
        "TITLE",
        *("H20", "H27", "TET4TOTET10", "H8TOH20", "H8TOH27"),
    }:
        return None
    extra = [table[w] for w in words[1:] if w in table]
    if all(set(x.split()) <= {"."} for x in extra):
        return _NONE
    return Rule(
        ("*", *[x if "l" in x or "V" in x or "?" in x else "*" for x in extra]),
        repeat=True,
    )


def _part(keyword: str) -> Rule | None:
    words = keyword.split("_")[1:]
    if words[:1] == ["COMPOSITE"]:
        opts = set(words[1:])
        if not opts <= {"TSHELL", "CONTACT"}:
            return None
        cards: list[CardRule] = [
            _8 if "TSHELL" in opts else ". . . . m/A . . .",
        ]
        if "CONTACT" in opts:
            cards.append(". . 1/v p l . . .")
        return Rule(tuple(cards), rows=". l . . . l . .", title=True)
    if keyword == "PART_MOVE":
        return _r(rows=".#8 l#16 l#16 l#16 .#8")
    opts = set(words)
    if not opts <= {
        *("INERTIA", "CONTACT", "PRINT", "TITLE"),
        *("ATTACHMENT", "NODES", "REPOSITION"),
    }:
        return None
    if not opts & {"INERTIA", "CONTACT"}:
        return _NONE
    cards = [_8]
    if "INERTIA" in opts:
        cards += _INERTIA
    if "REPOSITION" in opts:
        cards.append(_8)
    if "CONTACT" in opts:
        cards.append(". . 1/v p l . . .")
    if "PRINT" in opts:
        cards.append("*")
    if "ATTACHMENT" in opts:
        cards.append("*")
    return Rule(tuple(cards), title=True, repeat=True)


_EOS = {
    "GRUNEISEN": _r(". v . . . . . p", ". ?"),
    "LINEAR_POLYNOMIAL": _r(". p p p p . . .", "p ."),
    "JWL": _r(". p p . . . p ."),
}


def _gas(s: Values) -> str | None:
    """LOU TEXT A B MW GASC, only without CV."""
    return "? . e e m e" if s.last(1) == 0 else None


def _airbag(keyword: str) -> Rule | None:
    head: tuple[CardRule, ...] = ("*",) if keyword.endswith("_ID") else ()
    k = keyword.removesuffix("_ID")
    first = ". . . . . V r ."
    if k == "AIRBAG_SIMPLE_AIRBAG_MODEL":
        return Rule((*head, first, "cp cp . @t:c .~? A~? p d", _gas))
    if k == "AIRBAG_WANG_NEFSKE":
        return Rule(
            (
                *head,
                first,
                "cp cp . @t:. @t:c V ? .",
                ". @t:. A ? . @t:. A ?",
                "p d . ? p p . t",
                ". A V d . ?",
                lambda s: "? ? ? ? ? ? ? ?" if s.v(len(head) + 2, 1) == 0 else None,
            )
        )
    return None


_NO_UNIT_FAMILIES = ("SET_", "INTERFACE_SPRINGBACK", "CASE")
_NO_UNIT_KEYWORDS = {
    "COMMENT",
    "END",
    "INCLUDE",
    "INCLUDE_PATH",
    "INCLUDE_PATH_RELATIVE",
    "INCLUDE_TRANSFORM",
    "INTEGRATION_SHELL",
    "KEYWORD",
    "TITLE",
}


def rule_for(
    keyword: str, extra: Mapping[str, Sequence[str]] | None = None
) -> tuple[Rule | None, bool]:
    """(rule, title line) of a keyword; the rule is None when its units are
    not known here. ``extra`` adds cards for more keywords."""
    k = keyword.upper()
    for name, cards in (extra or {}).items():
        if k in (name.upper().lstrip("*"), name.upper().lstrip("*") + "_TITLE"):
            return Rule(tuple(cards)), k.endswith("_TITLE")
    title = k.endswith("_TITLE")
    base = k.removesuffix("_TITLE")
    rule: Rule | None = None
    if k in _NO_UNIT_KEYWORDS or k.startswith(_NO_UNIT_FAMILIES):
        return _NONE, False
    if k.startswith("MAT_ADD_"):
        rule = _MAT_ADD.get(base[len("MAT_ADD_") :])
    elif k.startswith("MAT_THERMAL_"):
        rule = _THERMAL.get(base[len("MAT_THERMAL_") :])
    elif k.startswith("MAT_"):
        rule = _material(base[len("MAT_") :])
    elif k.startswith("EOS_"):
        rule = _EOS.get(base[len("EOS_") :])
    elif k.startswith("SECTION_"):
        rule = _SECTIONS.get(base[len("SECTION_") :])
    elif base == "HOURGLASS":
        rule = _NONE
    elif k == "PART" or k.startswith("PART_"):
        rule = _part(k)
        return rule, bool(rule and rule.title)
    elif k.startswith("CONTACT_"):
        return _contact(k), False
    elif k.startswith("CONSTRAINED_"):
        rule = _constrained(k)
        return rule, bool(rule and rule.title)
    elif k.startswith("INITIAL_"):
        return _initial(k), False
    elif k.startswith("RIGIDWALL_"):
        return _wall(k), False
    elif k.startswith("BOUNDARY_"):
        return _boundary(k), False
    elif k.startswith("LOAD_"):
        return _load(k), False
    elif k.startswith("CONTROL_"):
        return _control(k), False
    elif k.startswith("DATABASE_"):
        return _database(k), False
    elif k.startswith("DAMPING_"):
        rule = _DAMPING.get(base[len("DAMPING_") :])
    elif k.startswith("DEFINE_"):
        rule = _define(base)
    elif k.startswith("ELEMENT_"):
        return _element(k), False
    elif k.startswith("AIRBAG_"):
        return _airbag(k), False
    return rule, title
