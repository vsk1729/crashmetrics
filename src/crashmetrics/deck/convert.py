"""Convert a whole keyword deck to another unit system.

`convert_units` changes every value with a unit, in every file of the
deck: nodes, thicknesses, materials, curves and tables, contacts, walls,
velocities, loads, masses, controls, output intervals and parameters. The
deck it is given is not changed.

**Nothing is guessed.** What a field measures comes from a table of card
layouts (`crashmetrics.deck._dimensions`). A keyword, an option or a field
that is not in the table is listed in `UnitConversion.issues`, and
`UnitConversion.write` then refuses to write the deck, because a deck
converted only in part runs and gives wrong results.

Curves are converted by what uses them: the same ``*DEFINE_CURVE`` holds
stresses for a material and velocities for a motion. A curve used for two
different things is copied, one copy for each. Tables of strain rates
given as natural logarithms are shifted, and get one more rate in front
if the logarithm of the first one would no longer be negative (the sign is
how LS-DYNA recognises logarithms).
"""

from __future__ import annotations

import copy
import functools
import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from crashmetrics.deck._dimensions import (
    DIMENSIONS,
    Rule,
    Token,
    Values,
    parse_token,
    rule_for,
    transformation,
)
from crashmetrics.deck._fields import (
    Slot,
    format_value,
    is_param,
    param_name,
    replace_field,
    split_line,
    to_float,
)
from crashmetrics.deck.bulk import _file_offset, record_id
from crashmetrics.deck.model import (
    declared_units,
    guess_units,
    model_summary,
    time_steps,
)
from crashmetrics.deck.reader import Block, Deck, DeckFile, Parameter, read_deck

__all__ = ["UnitConversion", "UnitIssue", "convert_units", "unit_factors"]

_LENGTH = {"mm": 1.0, "cm": 10.0, "m": 1000.0, "in": 25.4, "ft": 304.8}
_TIME = {"us": 1e-3, "ms": 1.0, "s": 1000.0}
_MASS = {
    "mg": 1e-6,
    "g": 1e-3,
    "kg": 1.0,
    "t": 1000.0,
    "slinch": 175.126835246477,
    "slug": 14.5939029372064,
}
_UNIT_NAMES = {
    **{"us": "micro_s", "ms": "ms", "s": "sec", "in": "inch", "ft": "foot"},
    "t": "mtrc_ton",
}
"""Names of ``*CONTROL_UNITS`` where they differ."""

Factors = tuple[float, float, float]


def unit_factors(system: str) -> Factors:
    """Length, time and mass unit of a system in mm, ms and kg. A system is
    written length-time-mass: ``mm-ms-kg``, ``mm-s-t``, ``mm-ms-g``,
    ``cm-us-g``, ``m-s-kg``, ``in-s-slinch`` ..."""
    parts = system.strip().lower().split("-")
    if len(parts) == 3:
        try:
            return _LENGTH[parts[0]], _TIME[parts[1]], _MASS[parts[2]]
        except KeyError:
            pass
    raise ValueError(
        f"Unknown unit system {system!r}: write length-time-mass, for example "
        f"mm-ms-kg (lengths {', '.join(_LENGTH)}; times {', '.join(_TIME)}; "
        f"masses {', '.join(_MASS)})."
    )


@dataclass(frozen=True)
class UnitIssue:
    """Something that was not converted."""

    keyword: str
    """Empty for a check of the whole deck that failed."""
    where: str
    reason: str

    def __str__(self) -> str:
        return f"{self.name} ({self.where}): {self.reason}"

    @property
    def name(self) -> str:
        return f"*{self.keyword}" if self.keyword else "Check"


@dataclass
class UnitConversion:
    """A converted deck, and what could not be converted."""

    deck: Deck
    from_system: str
    to_system: str
    issues: tuple[UnitIssue, ...]
    """What has or may have a unit and was not converted. The deck must not
    be run before these are settled by hand."""
    changed: dict[str, int]
    """Keyword -> number of values changed."""
    checks: tuple[tuple[str, float, float], ...] = ()
    """(quantity, before, after), both in mm, ms and kg: they must be equal."""
    notes: tuple[str, ...] = ()
    rounding: float = 0.0
    """Largest relative rounding of a value to fit its field."""

    @property
    def complete(self) -> bool:
        """True when every value with a unit was converted."""
        return not self.issues

    def summary(self, max_items: int = 10) -> str:
        n = sum(self.changed.values())
        state = "COMPLETE" if self.complete else "NOT COMPLETE, do not run it"
        lines = [
            f"{self.deck.main.name}: {self.from_system} to {self.to_system}: {state}",
            f"  {n} values changed in {len(self.changed)} keyword types, "
            f"{len(self.deck.files)} file{'s' if len(self.deck.files) != 1 else ''}",
        ]
        if self.issues:
            groups: dict[tuple[str, str], list[str]] = defaultdict(list)
            for i in self.issues:
                groups[i.name, i.reason].append(i.where)
            lines.append(f"  Not converted ({len(self.issues)}):")
            for (k, reason), where in list(groups.items())[:max_items]:
                more = f" and {len(where) - 1} more" if len(where) > 1 else ""
                lines.append(f"    {k} ({where[0]}{more}): {reason}")
            if len(groups) > max_items:
                lines.append(f"    ... {len(groups) - max_items} more kinds")
        if self.checks:
            lines.append("  Same model in mm, ms, kg (before / after):")
            for name, a, b in self.checks:
                flag = "" if _same(a, b) else "  <- DIFFERENT"
                lines.append(f"    {name}: {a:.6g} / {b:.6g}{flag}")
        lines += [f"  Note: {x}" for x in self.notes]
        return "\n".join(lines)

    def table(self) -> str:
        """Markdown table: values changed per keyword."""
        rows = ["| Keyword | Values changed |", "| --- | --- |"]
        rows += [f"| *{k} | {n} |" for k, n in sorted(self.changed.items())]
        return "\n".join(rows)

    def write(self, folder: str | Path, *, incomplete: bool = False) -> list[Path]:
        """Write the converted deck, with all its include files, into a
        folder other than the original's. Raises if the conversion is not
        complete; ``incomplete=True`` writes it all the same, with the open
        points as comments at the top of the main file.

        Include files from outside the deck's folder are written to
        ``external/``, so the new deck never reads an unconverted file."""
        out = Path(folder).resolve()
        root = self.deck.root.resolve()
        if out == root:
            raise ValueError(
                f"{out} is the folder of the original deck; give another one."
            )
        if self.issues and not incomplete:
            raise ValueError(
                f"{_count(len(self.issues), 'point', 'points')} not converted, the "
                "first: "
                f"{self.issues[0]}. Settle them (see summary()), give the cards' "
                "units with extra=, or write with incomplete=True and finish "
                "the deck by hand."
            )
        _bring_in_files(self.deck)
        written = list(dict.fromkeys(self.deck.write(out)))
        again = read_deck(out / self.deck.main.name, within=[out])
        if len(again.files) != len(self.deck.files):
            raise RuntimeError(
                f"{out}: {len(again.files)} of {len(self.deck.files)} files are found "
                f"again ({'; '.join(again.notes[:3])}). Do not use this deck."
            )
        return written


def _count(n: int, one: str, many: str) -> str:
    return f"{n} {one if n == 1 else many}"


def _same(a: float, b: float) -> bool:
    return (math.isnan(a) and math.isnan(b)) or math.isclose(
        a, b, rel_tol=2e-4, abs_tol=1e-6
    )


# --- Files --------------------------------------------------------------------


def _bring_in_files(deck: Deck) -> None:
    """Give every include file a place inside the deck's folder, and name it
    so that it is found there."""
    used = {f.path for f in deck.files}
    moved: dict[Path, Path] = {}
    for f in deck.files:
        if f.path in moved:
            f.path = moved[f.path]
            continue
        try:
            f.path.relative_to(deck.root)
        except ValueError:
            target = deck.root / "external" / f.path.name
            n = 2
            while target in used:
                target = deck.root / "external" / f"{f.path.stem}_{n}{f.path.suffix}"
                n += 1
            used.add(target)
            moved[f.path] = target
            f.path = target
    for f in deck.files:
        for block in f.blocks:
            children = [c for c in f.children if c.include is block]
            if children:
                _name_includes(deck, f, block, children)


def _name_includes(
    deck: Deck, file: DeckFile, block: Block, children: list[DeckFile]
) -> None:
    names: list[tuple[int, int, str]] = []  # first line, last line, name
    first, text = -1, ""
    for i, line in block.data_lines():
        t = line.rstrip()
        first = i if first < 0 else first
        if t.endswith(" +"):
            text += t[:-2].strip()
            continue
        if (text + t).strip():
            names.append((first, i, text + t.strip()))
        first, text = -1, ""
        if block.keyword == "INCLUDE_TRANSFORM":
            break
    todo = list(children)
    for first, last, name in reversed(names):
        if not todo:
            break
        p = Path(name.strip().strip("\"'"))
        child = next((c for c in reversed(todo) if c.path.name == p.name), None)
        if child is None and "external" in {c.path.parent.name for c in todo}:
            child = next(
                (c for c in reversed(todo) if c.path.stem.startswith(p.stem)), None
            )
        if child is None:
            continue
        todo.remove(child)
        near = (file.path.parent / p, deck.root / p)
        if not p.is_absolute() and child.path in [n.resolve() for n in near]:
            continue
        block.lines[first : last + 1] = [child.path.relative_to(deck.root).as_posix()]
        block.modified = file.modified = True


# --- The conversion -----------------------------------------------------------


@functools.lru_cache(maxsize=None)
def _tokens(text: str) -> tuple[Token, ...]:
    return tuple(parse_token(t) for t in text.split())


@dataclass(frozen=True)
class _Role:
    """What a curve measures: factors, and whether logarithms are allowed."""

    x: float
    y: float
    table: float | None
    """Factor of the table values (None: a curve, not a table)."""
    log_x: bool
    log_table: bool

    def values(self) -> tuple[float, float]:
        return round(self.x, 15), round(self.y, 15)


@dataclass
class _Use:
    role: _Role
    keyword: str
    where: str
    place: tuple[Block, int, Slot] | None
    """The field with the curve's ID (None: it cannot be changed)."""
    sign: int = 1


@dataclass
class _ParameterUse:
    factors: dict[float, str] = field(default_factory=dict)
    """Factor -> where it is needed."""


_IDENTIFIER = re.compile(r"(?<![0-9.\w])[A-Za-z_]\w*")


class _Converter:
    def __init__(
        self,
        deck: Deck,
        from_system: str,
        to_system: str,
        extra: Mapping[str, Sequence[str]] | None,
    ) -> None:
        self.deck = deck
        a, b = unit_factors(from_system), unit_factors(to_system)
        ratio = [x / y for x, y in zip(a, b)]
        self.factors = {
            name: _clean(math.prod(r**e for r, e in zip(ratio, exponents)))
            for name, exponents in DIMENSIONS.items()
        }
        self.to_system = to_system
        self.extra = extra
        self.issues: list[UnitIssue] = []
        self.notes: list[str] = []
        self.changed: Counter[str] = Counter()
        self.rounding = 0.0
        self.uses: dict[int, list[_Use]] = defaultdict(list)
        self.parameters: dict[int, tuple[Parameter, _ParameterUse]] = {}
        self.rotational = _rotational_materials(deck)
        self.definitions: dict[int, Block] = {}
        """Curves and tables by ID."""
        self.next_id = 1

    # Small tools --------------------------------------------------------------

    def issue(self, block: Block, line: int, reason: str) -> None:
        i = UnitIssue(block.keyword, block.where(line), reason)
        if i not in self.issues[-3:]:
            self.issues.append(i)

    def put(
        self, block: Block, line: int, slot: Slot, value: float, factor: float
    ) -> None:
        """Write ``value * factor`` into a field."""
        new = _clean(value * factor)
        text = _number(new, 20 if slot.comma else slot.width)
        self.rounding = max(self.rounding, abs(to_float(text) - new) / abs(new))
        self.write(block, line, slot, text)
        self.changed[block.keyword] += 1

    def write(self, block: Block, line: int, slot: Slot, text: str) -> None:
        block.lines[line] = replace_field(block.lines[line], slot, text)
        self.mark(block)

    def mark(self, block: Block) -> None:
        block.modified = True
        block.file.modified = True

    def lookup(self, block: Block, text: str) -> Parameter | None:
        name = param_name(text)
        f: DeckFile | None = block.file
        while f is not None:
            p = self.deck.local_parameters.get((id(f), name))
            if p is not None:
                return p
            f = f.parent
        return self.deck.parameters.get(name)

    def use_parameter(self, p: Parameter, factor: float, where: str) -> None:
        self.parameters.setdefault(id(p), (p, _ParameterUse()))[1].factors.setdefault(
            factor, where
        )

    def number(self, block: Block, text: str) -> float:
        if is_param(text):
            p = self.lookup(block, text)
            if p is None:
                raise KeyError(f"parameter {text.strip()} is not defined")
            v = float(p.value)
            return -v if text.strip().startswith("-") else v
        return to_float(text)

    def quantity(
        self, block: Block, line: int, slot: Slot, text: str, factor: float
    ) -> None:
        """Convert one field that holds a quantity."""
        try:
            v = self.number(block, text)
        except (ValueError, KeyError, TypeError) as exc:
            self.issue(block, line, f"cannot read {text.strip()!r} ({exc})")
            return
        if is_param(text):
            p = self.lookup(block, text)
            if p is not None and v != 0:
                self.use_parameter(p, factor, block.where(line))
        elif v != 0 and factor != 1:
            self.put(block, line, slot, v, factor)

    def plain_parameters(self, block: Block) -> None:
        """Parameters on cards without units keep their values."""
        for i, line in block.data_lines():
            if "&" not in line:
                continue
            for name in re.findall(r"&\s*(\w+)", line):
                p = self.lookup(block, name)
                if p is not None:
                    self.use_parameter(p, 1.0, block.where(i))

    # Cards --------------------------------------------------------------------

    def widths(self, block: Block, tokens: tuple[Token, ...]) -> list[int]:
        if block.long:
            return [max(t.width, 20) for t in tokens]
        if block.flag == "%":
            return [max(t.width, 10) for t in tokens]
        return [t.width for t in tokens]

    def card(self, block: Block, line: int, tokens: str) -> None:
        """Convert the fields of one line."""
        text = block.lines[line]
        if tokens == "*":
            for name in re.findall(r"&\s*(\w+)", text):
                p = self.lookup(block, name)
                if p is not None:
                    self.use_parameter(p, 1.0, block.where(line))
            return
        toks = _tokens(tokens)
        widths = self.widths(block, toks)
        for n, (tok, (value, slot)) in enumerate(
            zip(toks, split_line(text, widths)), 1
        ):
            if not value:
                if tok.default:
                    self.issue(
                        block, line, f"field {n} is blank: its default has a unit"
                    )
                continue
            if " " in value:
                self.issue(
                    block,
                    line,
                    f"field {n} is {value!r}: the values are not in their columns",
                )
                continue
            if tok.kind == "." and tok.negative is None:
                if is_param(value):
                    p = self.lookup(block, value)
                    if p is not None:
                        self.use_parameter(p, 1.0, block.where(line))
                continue
            self.field(block, line, n, tok, value, slot)
        self.beyond(block, line, text, widths)

    def beyond(self, block: Block, line: int, text: str, widths: list[int]) -> None:
        """Values after the fields that are known."""
        if "," in text:
            rest = text.split(",")[len(widths) :]
        else:
            at, end = sum(widths), 160 if block.long else 80
            rest = text[at:end].split() if len(text) > at else []
        if any(_has_value(x) for x in rest):
            self.issue(
                block, line, f"values after field {len(widths)} have no known unit"
            )

    def field(
        self, block: Block, line: int, n: int, tok: Token, text: str, slot: Slot
    ) -> None:
        try:
            v = self.number(block, text)
        except (ValueError, KeyError, TypeError) as exc:
            self.issue(block, line, f"field {n}: cannot read {text!r} ({exc})")
            return
        if v == 0:
            if tok.default:
                self.issue(block, line, f"field {n} is 0: its default has a unit")
            return
        t = tok.negative if v < 0 and tok.negative is not None else tok
        if t.kind == "?":
            self.issue(block, line, f"the unit of field {n} ({text}) is not known")
        elif t.kind == "~":
            self.notes.append(
                f"*{block.keyword} ({block.where(line)}): field {n} ({text}) is an "
                "absolute tolerance and was kept."
            )
        elif t.kind == "@":
            self.curve_field(block, line, n, t, v, text, slot)
        else:
            self.quantity(block, line, slot, text, self.factors[t.kind])

    def curve_field(
        self,
        block: Block,
        line: int,
        n: int,
        tok: Token,
        v: float,
        text: str,
        slot: Slot,
    ) -> None:
        if v != int(v):
            self.issue(block, line, f"field {n} ({text}) is no curve ID")
            return
        place: tuple[Block, int, Slot] | None = (block, line, slot)
        if is_param(text):
            place = None
            p = self.lookup(block, text)
            if p is not None:
                self.use_parameter(p, 1.0, block.where(line))
        x, y, table = tok.curve
        role = _Role(
            self.factors[x],
            self.factors[y],
            self.factors[table] if table else None,
            x == "rl",
            table == "rl",
        )
        cid = int(abs(v)) + _file_offset(block.file, "curve")
        self.uses[cid].append(
            _Use(role, block.keyword, block.where(line), place, -1 if v < 0 else 1)
        )

    def block(self, block: Block) -> None:
        k = block.keyword
        if k == "NODE":
            return self.nodes(block)
        if k == "CONTROL_UNITS":
            return self.control_units(block)
        if k.startswith("PARAMETER") or _is_curve(k):
            return None
        if k.startswith("DEFINE_TRANSFORMATION"):
            return self.transformation(block)
        if k.startswith("SET_"):
            self.set_attributes(block)
        rule, title = rule_for(k, self.extra)
        if rule is None:
            if block.data_lines():
                self.issue(block, 0, "the units of this keyword are not known here")
                self.plain_parameters(block)
            return None
        if rule.no_units:
            return self.plain_parameters(block)
        return self.records(block, rule, title)

    def records(self, block: Block, rule: Rule, title: bool) -> None:
        data = block.data_lines()
        pos = 0
        offset = _file_offset(block.file, "material")
        while pos < len(data):
            start = pos
            if title:
                pos += 1
            values = Values(
                number=lambda t: self.number(block, t),
                rotational=lambda mid: mid + offset in self.rotational,
            )
            for c in rule.cards:
                if pos >= len(data):
                    break
                i = data[pos][0]
                text = block.lines[i]
                fields = [
                    t for t, _ in split_line(text, [20 if block.long else 10] * 8)
                ]
                values.line = fields
                tokens = c if isinstance(c, str) else c(values)
                if tokens is None:
                    continue
                if isinstance(tokens, list):
                    for t in tokens:
                        if pos < len(data):
                            self.card(block, data[pos][0], t)
                            pos += 1
                    continue
                values.cards.append(fields)
                self.card(block, i, tokens)
                pos += 1
            if rule.rows:
                while pos < len(data):
                    self.card(block, data[pos][0], rule.rows)
                    pos += 1
            if not rule.repeat or pos == start:
                break
        for i, text in data[pos:]:
            if any(_has_value(x) for x in re.split(r"[,\s]+", text)):
                self.issue(block, i, "cards after the known ones have no known unit")
                break

    # Keywords with their own layout -------------------------------------------

    def nodes(self, block: Block) -> None:
        f = self.factors["l"]
        if f == 1:
            return self.plain_parameters(block)
        w = [20] * 4 if block.long else [10 if block.flag == "%" else 8, 16, 16, 16]
        lines = block.lines
        a, b, c, d = w[0], w[0] + w[1], w[0] + 2 * w[1], w[0] + 3 * w[1]
        width = w[1]
        n = 0
        for i, line in block.data_lines():
            if "," in line or "&" in line:
                for text, slot in split_line(line, w)[1:]:
                    if text:
                        self.quantity(block, i, slot, text, f)
                continue
            if not line.strip():
                continue
            out = line[:a]
            try:
                for lo, hi in ((a, b), (b, c), (c, d)):
                    t = line[lo:hi]
                    v = to_float(t) if t.strip() else 0.0
                    if v:
                        v = _clean(v * f)
                        t = _number(v, width)
                        n += 1
                    out += t.ljust(width)
            except ValueError:
                n += self.loose_node(block, i, line, f)
                continue
            lines[i] = (out + line[d:]).rstrip()
        self.changed[block.keyword] += n
        self.mark(block)
        return None

    def loose_node(self, block: Block, i: int, line: str, factor: float) -> int:
        """A node whose fields are not in their columns, separated by blanks
        (as `crashmetrics.deck.nodes` reads it)."""
        words = list(re.finditer(r"\S+", line))[:4]
        try:
            int(words[0].group())
            xyz = [float(w.group()) for w in words[1:]]
        except (ValueError, IndexError):
            xyz = []
        if len(xyz) < 3:
            self.issue(block, i, "cannot read this node")
            return 0
        for w, v in reversed(list(zip(words[1:], xyz))):
            if v:
                start = len(line[: w.start()].rstrip()) + 1
                text = _number(_clean(v * factor), w.end() - start)
                line = line[:start] + text + line[w.end() :]
        block.lines[i] = line
        return sum(1 for v in xyz if v)

    def control_units(self, block: Block) -> None:
        data = block.data_lines()
        if not data:
            return
        i, line = data[0]
        names = [_UNIT_NAMES.get(x, x) for x in self.to_system.split("-")]
        for (_, slot), name in zip(
            split_line(line, [20 if block.long else 10] * 3), names
        ):
            self.write(block, i, slot, name.ljust(slot.width))
        self.changed[block.keyword] += 3

    def transformation(self, block: Block) -> None:
        data = block.data_lines()
        first = 2 if "TITLE" in block.keyword.split("_") else 1
        for i, line in data[first:]:
            w = 20 if block.long else 10
            option = split_line(line, [w])[0][0]
            if option:
                self.card(block, i, transformation(option))

    def set_attributes(self, block: Block) -> None:
        """DA1 to DA4 of a set can be contact data with units."""
        data = block.data_lines()
        at = 1 if "TITLE" in block.options else 0
        if len(data) <= at:
            return
        w = 20 if block.long else 10
        fields = [t for t, _ in split_line(data[at][1], [w] * 5)][1:]
        if any(_has_value(t) for t in fields):
            self.issue(
                block,
                data[at][0],
                "the default attributes DA1 to DA4 may have units",
            )
        if block.subtype == "SEGMENT" and not {"GENERAL", "ADD"} & block.options:
            for i, line in data[at + 1 :]:
                if "," not in line and len(line) > 4 * w:
                    if any(_has_value(t) for t in line[4 * w : 8 * w].split()):
                        self.issue(block, i, "segment attributes may have units")
                        break

    # Curves -------------------------------------------------------------------

    def curves(self) -> None:
        """Convert every curve and table by what uses it."""
        definitions = self.definitions
        order: list[tuple[int, Block]] = []
        for b in self.deck.blocks:
            if not _is_curve(b.keyword):
                continue
            head = self.curve_head(b)
            if head is None:
                continue
            cid = head[0]
            order.append((cid, b))
            definitions.setdefault(cid, b)
            if b.keyword.startswith("DEFINE_FUNCTION") or "FUNCTION" in b.keyword:
                self.issue(b, 0, "a function is not converted")
        children = self.table_children(order)
        self.next_id = max(definitions, default=0) + 1
        queue = [c for c in list(self.uses) if c in definitions]
        done: set[int] = set()
        # Tables first: they pass on what their curves measure.
        for cid in queue:
            b = definitions[cid]
            if "TABLE" in b.keyword and cid not in done:
                done.add(cid)
                self.table(cid, b, children.get(cid, []))
        for cid in list(self.uses):
            d = definitions.get(cid)
            if d is None:
                where = self.uses[cid][0]
                self.notes.append(
                    f"*{where.keyword} ({where.where}): curve {cid} is not in the deck."
                )
            elif "TABLE" not in d.keyword and "FUNCTION" not in d.keyword:
                self.curve(cid, d)
        in_tables = {c for v in children.values() for c, _ in v}
        unused = [
            cid for cid, b in order if cid not in self.uses and cid not in in_tables
        ]
        if unused:
            self.notes.append(
                f"{_count(len(unused), 'curve or table', 'curves or tables')} that no "
                "converted card uses kept the old units: "
                + ", ".join(str(c) for c in unused[:10])
                + (" ..." if len(unused) > 10 else "")
            )
        for _, b in order:
            self.plain_curve_ids(b)

    def plain_curve_ids(self, b: Block) -> None:
        head = self.curve_head(b)
        if head is not None:
            text = split_line(b.lines[head[1]], [20 if b.long else 10])[0][0]
            if is_param(text):
                p = self.lookup(b, text)
                if p is not None:
                    self.use_parameter(p, 1.0, b.where(head[1]))

    def curve_head(self, b: Block) -> tuple[int, int] | None:
        """(curve ID, line of its first card)."""
        data = b.data_lines()
        at = 1 if "TITLE" in b.keyword.split("_") else 0
        if len(data) <= at:
            return None
        i, line = data[at]
        try:
            v = self.number(b, split_line(line, [20 if b.long else 10])[0][0])
        except (ValueError, KeyError, TypeError) as exc:
            self.issue(b, i, f"cannot read the curve's ID ({exc})")
            return None
        return int(v) + _file_offset(b.file, "curve"), i

    def table_children(
        self, order: list[tuple[int, Block]]
    ) -> dict[int, list[tuple[int, tuple[Block, int, Slot] | None]]]:
        """Table -> its curves, with the field that names each (None for
        ``*DEFINE_TABLE``, whose curves are the ones that follow it)."""
        out: dict[int, list[tuple[int, tuple[Block, int, Slot] | None]]] = {}
        for n, (tid, b) in enumerate(order):
            if "TABLE" not in b.keyword:
                continue
            head = self.curve_head(b)
            assert head is not None
            rows = [(i, t) for i, t in b.data_lines() if i > head[1] and t.strip()]
            found: list[tuple[int, tuple[Block, int, Slot] | None]] = []
            if "_2D" in b.keyword or "_3D" in b.keyword:
                for i, line in rows:
                    text, slot = split_line(line, [20, 20])[1]
                    try:
                        cid = int(self.number(b, text)) + _file_offset(b.file, "curve")
                    except (ValueError, KeyError, TypeError) as exc:
                        self.issue(b, i, f"cannot read a curve ID ({exc})")
                        continue
                    found.append((cid, None if is_param(text) else (b, i, slot)))
            else:
                follow = [
                    c
                    for c, d in order[n + 1 : n + 1 + len(rows)]
                    if "CURVE" in d.keyword
                ]
                if len(follow) < len(rows):
                    self.issue(
                        b, 0, f"{len(rows)} values but {len(follow)} curves follow"
                    )
                found = [(c, None) for c in follow]
            out[tid] = found
        return out

    def table(
        self,
        tid: int,
        b: Block,
        children: list[tuple[int, tuple[Block, int, Slot] | None]],
    ) -> None:
        uses = self.uses[tid]
        kinds = {
            (
                *u.role.values(),
                None if u.role.table is None else round(u.role.table, 15),
            )
            for u in uses
        }
        role = uses[0].role
        if len(kinds) > 1:
            where = ", ".join(f"*{u.keyword} ({u.where})" for u in uses[:3])
            self.issue(b, 0, f"table {tid} is used for different quantities: {where}")
            return
        if role.table is None:
            if role.values() != (1.0, 1.0):
                self.issue(
                    b,
                    0,
                    f"table {tid} is used where a curve is expected "
                    f"(*{uses[0].keyword}, {uses[0].where})",
                )
            return
        if "_3D" in b.keyword:
            if role.values() != (1.0, 1.0) or role.table != 1:
                self.issue(b, 0, "three-dimensional tables are not converted")
            return
        head = self.curve_head(b)
        assert head is not None
        w = 20 if b.long else 10
        _, sfa, offa = split_line(b.lines[head[1]], [w] * 3)
        rows = [(i, t) for i, t in b.data_lines() if i > head[1] and t.strip()]
        first = self.safe_number(b, split_line(rows[0][1], [20])[0][0]) if rows else 0.0
        if role.log_table and first < 0:
            if _has_value(offa[0]) or (_has_value(sfa[0]) and to_float(sfa[0]) != 1):
                self.issue(b, head[1], "logarithmic rates with a scale or an offset")
                return
            self.log_rows(b, rows, role.table, children)
        else:
            if offa[0]:
                self.quantity(b, head[1], offa[1], offa[0], role.table)
            for i, line in rows:
                text, slot = split_line(line, [20])[0]
                self.quantity(b, i, slot, text, role.table)
        inner = _Role(role.x, role.y, None, role.log_x, False)
        for cid, place in children:
            self.uses[cid].append(_Use(inner, b.keyword, b.where(), place))

    def log_rows(
        self,
        b: Block,
        rows: list[tuple[int, str]],
        factor: float,
        children: list[tuple[int, tuple[Block, int, Slot] | None]],
    ) -> None:
        """Shift the logarithms of a table's rates."""
        shift = math.log(factor)
        if shift == 0:
            return
        new = []
        for i, line in rows:
            text, slot = split_line(line, [20])[0]
            if is_param(text):
                self.issue(b, i, "a logarithmic rate is a parameter")
                return
            new.append(round(to_float(text) + shift, 9))
            if "," in line:
                self.write(b, i, slot, f"{new[-1]!r}")
            else:
                self.write(
                    b, i, slot, _number(new[-1], 20) if new[-1] else f"{'0.0':>20}"
                )
            self.changed[b.keyword] += 1
        if new[0] < -1e-6:  # not just the rounding of a zero
            return
        # The sign of the first value tells the solver that these are
        # logarithms: a copy of the slowest curve at a lower rate keeps it.
        i = rows[0][0]
        if "_2D" in b.keyword:
            _, slot = split_line(rows[0][1], [20, 20])[1]
            row = replace_field(
                rows[0][1], split_line(rows[0][1], [20])[0][1], f"{'-1.0':>20}"
            )
            b.lines.insert(i, row)
            # The rows moved down by one line.
            for n, (cid, place) in enumerate(children):
                if place is not None:
                    children[n] = (cid, (b, place[1] + 1, place[2]))
            children.append((children[0][0], (b, i, slot)))
        else:
            b.lines.insert(i, f"{'-1.0':>20}")
            source = self.block_of(children[0][0])
            if source is None:
                self.issue(b, i, "the first curve of the table is not found")
                return
            at = b.file.blocks.index(b)
            cid = self.new_id()
            clone = self.clone(source, cid, b.file, at + 1)
            self.changed[clone.keyword] += 1
            children.append((cid, None))
        self.notes.append(
            f"Table {b.where()}: a rate was added in front (ln = -1, a copy of the "
            "slowest curve), so the rates are still read as logarithms."
        )

    def block_of(self, cid: int) -> Block | None:
        for b in self.deck.blocks:
            if _is_curve(b.keyword):
                head = self.curve_head(b)
                if head is not None and head[0] == cid:
                    return b
        return None

    def new_id(self) -> int:
        cid = self.next_id
        self.next_id += 1
        return cid

    def clone(self, source: Block, cid: int, file: DeckFile, at: int) -> Block:
        """A copy of a curve with another ID, as block ``at`` of a file."""
        b = Block(file, list(source.lines), source.start)
        head = self.curve_head(source)
        assert head is not None
        slot = split_line(b.lines[head[1]], [20 if source.long else 10])[0][1]
        raw = cid - _file_offset(file, "curve")
        b.lines[head[1]] = replace_field(
            b.lines[head[1]], slot, f"{raw:>{slot.width or 1}d}"
        )
        file.blocks.insert(at, b)
        self.definitions[cid] = b
        self.deck._order = None
        self.mark(b)
        return b

    def safe_number(self, b: Block, text: str) -> float:
        try:
            return self.number(b, text)
        except (ValueError, KeyError, TypeError):
            return 0.0

    def curve(self, cid: int, b: Block) -> None:
        groups: dict[tuple[float, float], list[_Use]] = defaultdict(list)
        for u in self.uses[cid]:
            groups[u.role.values()].append(u)
        if "CURVE_SMOOTH" in b.keyword:
            want = (round(self.factors["t"], 15), round(self.factors["v"], 15))
            if any(k != want for k in groups):
                self.issue(b, 0, "a smooth curve that is no velocity over time")
            return
        original = list(b.lines)
        # What cannot be given another curve keeps this one.
        kept = sorted(groups.values(), key=lambda g: all(u.place for u in g))
        for n, uses in enumerate(kept):
            if n == 0:
                self.points(b, uses[0].role)
                continue
            if any(u.place is None for u in uses):
                self.issue(
                    b,
                    0,
                    f"curve {cid} is used for different quantities "
                    f"({uses[0].keyword} {uses[0].where} and {kept[0][0].keyword} "
                    f"{kept[0][0].where}); give each its own curve",
                )
                continue
            new = self.new_id()
            twin = Block(b.file, original, b.start)
            clone = self.clone(twin, new, b.file, b.file.blocks.index(b) + 1)
            self.points(clone, uses[0].role)
            for u in uses:
                assert u.place is not None
                block, line, slot = u.place
                raw = u.sign * (new - _file_offset(block.file, "curve"))
                self.write(block, line, slot, f"{raw:>{slot.width or 1}d}")
            self.notes.append(
                f"Curve {cid} ({b.where()}) is used for two quantities: "
                f"*{uses[0].keyword} ({uses[0].where}) now uses its copy {new}."
            )

    def points(self, b: Block, role: _Role) -> None:
        head = self.curve_head(b)
        assert head is not None
        w = 20 if b.long else 10
        fields = split_line(b.lines[head[1]], [w] * 8)
        rows = [(i, t) for i, t in b.data_lines() if i > head[1]]
        first = self.safe_number(b, split_line(rows[0][1], [20])[0][0]) if rows else 0.0
        logs = role.log_x and first < 0
        if logs and role.x != 1:
            if _has_value(fields[4][0]) or self.safe_number(b, fields[2][0]) not in (
                0,
                1,
            ):
                self.issue(b, head[1], "logarithmic rates with a scale or an offset")
                return
            self.log_points(b, rows, math.log(role.x))
        for at, factor in ((4, 1.0 if logs else role.x), (5, role.y)):
            if fields[at][0]:
                self.quantity(b, head[1], fields[at][1], fields[at][0], factor)
        for i, _ in [(i, t) for i, t in b.data_lines() if i > head[1]]:
            # Each field is read from the line as it is now.
            for n, factor in ((0, 1.0 if logs else role.x), (1, role.y)):
                text, slot = split_line(b.lines[i], [20, 20])[n]
                if text:
                    self.quantity(b, i, slot, text, factor)

    def log_points(self, b: Block, rows: list[tuple[int, str]], shift: float) -> None:
        new = []
        for i, line in rows:
            text, slot = split_line(line, [20])[0]
            if is_param(text):
                self.issue(b, i, "a logarithmic rate is a parameter")
                return
            v = round((to_float(text) if text else 0.0) + shift, 9)
            new.append(v)
            self.write(b, i, slot, _number(v, 20) if v else f"{'0.0':>20}")
            self.changed[b.keyword] += 1
        if new and new[0] >= -1e-6:
            i = rows[0][0]
            slot = split_line(rows[0][1], [20])[0][1]
            b.lines.insert(i, replace_field(b.lines[i], slot, f"{'-1.0':>20}"))

    # Parameters ---------------------------------------------------------------

    def convert_parameters(self) -> None:
        own: dict[int, float] = {}
        for key, (p, use) in self.parameters.items():
            factors = list(use.factors)
            if len(factors) > 1:
                places = ", ".join(use.factors.values())
                self.issue(
                    p.block,
                    p.slot[0] if p.slot else 0,
                    f"parameter {p.name} is used with different units ({places}); "
                    "give each use its own parameter",
                )
                continue
            own[key] = factors[0]
        every = [*self.deck.parameters.values(), *self.deck.local_parameters.values()]
        for p in every:
            f = own.get(id(p), 1.0)
            if p.expression:
                self.expression(p, f, own)
            elif f != 1:
                self.literal(p, f)

    def literal(self, p: Parameter, factor: float) -> None:
        assert p.slot is not None
        line, slot = p.slot
        value = _clean(float(p.value) * factor)
        if p.kind == "I" and value != int(value):
            self.issue(
                p.block,
                line,
                f"integer parameter {p.name} would become {value:g}; make it real (R)",
            )
            return
        if p.kind == "I":
            self.write(p.block, line, slot, f"{int(value):>{slot.width or 1}d}")
            self.changed[p.block.keyword] += 1
        else:
            self.put(p.block, line, slot, float(p.value), factor)

    def expression(self, p: Parameter, factor: float, own: dict[int, float]) -> None:
        """The same expression in the new units: each converted parameter in
        it is divided by its factor, and the result multiplied by its own."""

        def old_value(m: re.Match[str]) -> str:
            q = self.lookup(p.block, m.group(0))
            if q is None or own.get(id(q), 1.0) == 1:
                return m.group(0)
            return f"({m.group(0)}/{own[id(q)]:.12G})"

        new = _IDENTIFIER.sub(old_value, p.expression)
        if factor != 1:
            new = f"({new})*{factor:.12G}"
        if new == p.expression:
            return
        if p.slot is None or p.kind == "I":
            self.issue(
                p.block,
                p.slot[0] if p.slot else 0,
                f"the expression of parameter {p.name} must be changed by hand to "
                f"{new}",
            )
            return
        line, slot = p.slot
        text = p.block.lines[line][: slot.start]
        room = 80 - slot.start
        parts = [new[i : i + room] for i in range(0, len(new), room)]
        p.block.lines[line] = text + parts[0]
        for n, part in enumerate(parts[1:], 1):
            p.block.lines.insert(line + n, " " * slot.start + part)
            self.shift_slots(p.block, line + n)
        self.mark(p.block)
        self.changed[p.block.keyword] += 1

    def shift_slots(self, block: Block, at: int) -> None:
        """A line was added to a block of parameters: the later ones moved."""
        for q in [*self.deck.parameters.values(), *self.deck.local_parameters.values()]:
            if q.block is block and q.slot is not None and q.slot[0] >= at:
                q.slot = (q.slot[0] + 1, q.slot[1])


def _is_curve(keyword: str) -> bool:
    return keyword.startswith(("DEFINE_CURVE", "DEFINE_TABLE", "DEFINE_FUNCTION"))


def _has_value(text: str) -> bool:
    """False for blanks and zeros; True for other numbers and parameters."""
    t = text.strip()
    if not t:
        return False
    if is_param(t):
        return True
    try:
        return to_float(t) != 0
    except ValueError:
        return False


def _clean(v: float, digits: int = 12) -> float:
    """Without the noise of the multiplication."""
    return float(f"{v:.{digits}g}")


def _number(v: float, width: int) -> str:
    s = repr(v)
    if "e" in s:
        mantissa, exponent = s.split("e")
        s = f"{mantissa if '.' in mantissa else mantissa + '.0'}E{int(exponent):+03d}"
    if len(s) <= width:
        return s.rjust(width)
    return format_value(v, width, "f")


def _rotational_materials(deck: Deck) -> set[int]:
    """Materials of parts whose springs are torsional (DRO 1)."""
    turning = {
        record_id(r, "secid", "section")
        for r in deck.records("SECTION_DISCRETE*")
        if r.get("dro") == 1
    }
    if not turning:
        return set()
    return {
        record_id(r, "mid", "material")
        for r in deck.records("PART*")
        if r.block.family == "PART" and record_id(r, "secid", "section") in turning
    }


# --- Checks -------------------------------------------------------------------


def _measure(deck: Deck, system: str) -> dict[str, float]:
    """Key figures of a deck in mm, ms and kg."""
    length, time, mass = unit_factors(system)
    out: dict[str, float] = {}
    s = model_summary(deck)
    if s.total_mass:
        out["mass [kg]"] = s.total_mass * mass
        # Rounding noise beside the size of the model is a zero.
        size = np.nanmax(np.abs([s.cg, *(p.cg for p in s.parts)]), initial=0.0)
        for axis, c in zip("xyz", s.cg):
            noise = abs(c) < 1e-9 * size
            out[f"centre of gravity {axis} [mm]"] = 0.0 if noise else c * length
    steps = time_steps(deck, 1)
    if steps.smallest:
        out["smallest time step [ms]"] = steps.smallest[0].dt * time
    for r in deck.records("CONTROL_TERMINATION"):
        out["end time [ms]"] = float(r.get("endtim", 0.0)) * time
    speeds = [
        float(np.linalg.norm([float(r.get(x, 0.0)) for x in ("vx", "vy", "vz")]))
        for r in deck.records("INITIAL_VELOCITY*")
    ]
    if any(speeds):
        out["largest initial speed [km/h]"] = max(speeds) * length / time * 3.6
    return out


def convert_units(
    deck: Deck | str | Path,
    to_system: str,
    from_system: str | None = None,
    *,
    extra: Mapping[str, Sequence[str]] | None = None,
    check: bool = True,
) -> UnitConversion:
    """A copy of a deck in another unit system.

    ``to_system`` and ``from_system`` are written length-time-mass
    (`unit_factors`); ``from_system`` is read from ``*CONTROL_UNITS`` or
    guessed from the materials if not given.

    ``extra`` gives the units of keywords that are not known here, as one
    text per card with one token per field: ``{"MAT_USER_DEFINED": [". d p
    .", "p @.:p"]}``. The tokens are ``.`` (no unit), ``l t m`` (length,
    time, mass), ``d`` density, ``p`` stress, ``f`` force, ``e`` energy or
    moment, ``v``, ``a``, ``r`` (strain rate), ``k`` (force per length) and
    others (`crashmetrics.deck._dimensions.DIMENSIONS`), and ``@x:y`` for the
    ID of a curve.

    With ``check``, the mass, centre of gravity, time step, end time and
    initial speed of both decks are compared in the same units; a difference
    is an issue.
    """
    source = deck if isinstance(deck, Deck) else read_deck(deck)
    declared = declared_units(source) or guess_units(source)
    system = from_system or declared
    if system is None:
        raise ValueError(
            "The unit system of the deck is not clear from its materials; give "
            "from_system, for example 'mm-ms-kg'."
        )
    unit_factors(system), unit_factors(to_system)
    for cards in (extra or {}).values():
        for c in cards:
            _tokens(c)
    cache, source.cache = source.cache, {}
    try:
        new = copy.deepcopy(source)
    finally:
        source.cache = cache
    new.refresh()
    job = _Converter(new, system, to_system, extra)
    if from_system and declared and unit_factors(declared) != unit_factors(system):
        job.notes.append(
            f"The deck looks like {declared}, but {system} was given. Check this "
            "first: a wrong unit system makes every value wrong."
        )
    for note in source.notes:
        if "not found" in note or "not followed" in note:
            job.issues.append(UnitIssue("INCLUDE", source.main.name, note))
        elif "defined again" in note:
            job.issues.append(UnitIssue("PARAMETER", source.main.name, note))
    for b in list(new.blocks):
        job.block(b)
    job.curves()
    job.convert_parameters()
    _same_files(new, job)
    checks: list[tuple[str, float, float]] = []
    new.refresh()
    if check:
        before, after = _measure(source, system), _measure(new, to_system)
        checks = [(k, v, after.get(k, math.nan)) for k, v in before.items()]
        for name, a, b_ in checks:
            if not _same(a, b_):
                job.issues.append(
                    UnitIssue(
                        "",
                        source.main.name,
                        f"the {name} changed from {a:.6g} to {b_:.6g}",
                    )
                )
    if job.rounding > 1e-3:
        job.notes.append(
            f"Values were rounded by up to {job.rounding:.2%} to fit their fields; "
            "the long format (*KEYWORD LONG=Y) has room for more digits."
        )
    result = UnitConversion(
        new,
        system.lower(),
        to_system.lower(),
        tuple(job.issues),
        dict(job.changed),
        tuple(checks),
        tuple(dict.fromkeys(job.notes)),
        job.rounding,
    )
    _stamp(result)
    return result


def _same_files(deck: Deck, job: _Converter) -> None:
    """A file that is included twice must come out the same both times."""
    first: dict[Path, DeckFile] = {}
    for f in deck.files:
        other = first.setdefault(f.path, f)
        if other is not f and other.text() != f.text():
            job.issues.append(
                UnitIssue(
                    "INCLUDE",
                    f.name,
                    "this file is included twice and its curves mean different "
                    "things each time",
                )
            )


def _stamp(result: UnitConversion) -> None:
    """Say in the main file where the deck comes from."""
    lines = [
        f"$ Units converted from {result.from_system} to {result.to_system} "
        "by crashmetrics"
    ]
    if result.issues:
        lines.append("$ NOT COMPLETE, DO NOT RUN. Still in the old units:")
        lines += [f"$   {i}"[:80] for i in result.issues[:50]]
        if len(result.issues) > 50:
            lines.append(f"$   ... {len(result.issues) - 50} more")
    main = result.deck.main
    first = main.blocks[0] if main.blocks else None
    if first is not None and first.keyword == "KEYWORD":
        first.lines[1:1] = lines
    else:
        main.preamble += lines
    main.modified = True
