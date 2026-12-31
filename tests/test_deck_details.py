"""More of crashmetrics.deck: details of the keyword format, masses, time
steps, edits and load cases that the public decks do not contain.

The decks are small enough to work out the answers by hand.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from crashmetrics import deck as dk
from crashmetrics.deck._fields import format_value, replace_field, split_line, to_int


def f10(*values: object) -> str:
    return "".join(f"{v:>10}" for v in values)


def f8(*values: object) -> str:
    return "".join(f"{v:>8}" for v in values)


def _nodes(points) -> str:
    rows = [f"{i:>8}" + "".join(f"{c:>16}" for c in p) for i, p in points.items()]
    return "*NODE\n" + "\n".join(rows) + "\n"


SQUARE = {1: (0, 0, 0), 2: (10, 0, 0), 3: (10, 10, 0), 4: (0, 10, 0)}
SHELL = _nodes(SQUARE) + f"*ELEMENT_SHELL\n{f8(1, 1, 1, 2, 3, 4)}\n"
STEEL = f"*MAT_ELASTIC\n{f10(1, 7.85e-6, 210.0, 0.3)}\n"
SECTION = f"*SECTION_SHELL\n{f10(1, 2)}\n{f10(1.0, 1.0, 1.0, 1.0)}\n"
PART = f"*PART\npanel\n{f10(1, 1, 1)}\n"
MODEL = SHELL + STEEL + SECTION + PART
PANEL = 100 * 1.0 * 7.85e-6
"""Mass of the panel in kg."""


def parse(text: str) -> dk.Deck:
    return dk.parse_deck(f"*KEYWORD\n{text}*END\n")


def total(text: str) -> dk.ModelSummary:
    return dk.model_summary(parse(text), "mm-ms-kg")


def check(deck: dk.Deck, name: str) -> dk.DeckCheck | None:
    return next((c for c in dk.check_deck(deck).checks if c.name == name), None)


@pytest.fixture
def include(tmp_path):
    """A main file that includes a child with offsets (100 for every ID)."""

    def build(child, *, tranid=0, length=1.0, main=""):
        (tmp_path / "child.k").write_text(f"*KEYWORD\n{child}*END\n")
        (tmp_path / "main.k").write_text(
            f"*KEYWORD\n{main}*INCLUDE_TRANSFORM\nchild.k\n{f10(*[100] * 7)}\n"
            f"{f10(100)}\n{f10(1.0, 1.0, length)}\n{f10(tranid)}\n*END\n"
        )
        return dk.read_deck(tmp_path / "main.k")

    return build


# --------------------------------------------------------------------------
# Time step of solids: linear bulk viscosity


def _brick(size, *, before="", hgid=0) -> str:
    x, y, z = size
    corners = [(0, 0), (x, 0), (x, y), (0, y)]
    points = {i + 1: (*corners[i % 4], z * (i // 4)) for i in range(8)}
    return (
        f"{before}{_nodes(points)}*ELEMENT_SOLID\n{f8(1, 1, *range(1, 9))}\n{STEEL}"
        f"*SECTION_SOLID\n{f10(1, -1)}\n*PART\nplate\n{f10(1, 1, 1, 0, hgid)}\n"
    )


def _step(text: str) -> float:
    return dk.time_steps(parse(text), unit_system="mm-ms-kg").dt


def test_solid_time_step_equals_the_solver():
    """LS-DYNA R12 printed 2.1187E-04 ms for this brick of a bolted joint
    (steel, 3.571 x 3.571 x 1.5 mm, TSSFAC 0.9) and the same for 591 others
    whose smallest edge is 1.5 mm; shells of the same run have no such term."""
    assert _step(_brick((3.571, 3.571, 1.5))) == pytest.approx(2.1187e-4, abs=5e-9)


def test_time_step_follows_the_bulk_viscosity_cards():
    size = (4.0, 4.0, 2.0)
    c = math.sqrt(210.0 * 0.7 / (1.3 * 0.4 * 7.85e-6))

    def expected(q):
        return pytest.approx(0.9 * 2.0 / c / (q + math.sqrt(1 + q * q)), rel=1e-9)

    control = f"*CONTROL_BULK_VISCOSITY\n{f10(1.5, 0.2)}\n"
    part = f"*HOURGLASS\n{f10(9, 4, 0.05, 0, 1.5, 0.1)}\n"
    blank = f"*HOURGLASS_TITLE\nsoft\n{f10(9, 4, 0.05)}\n"
    zero = f"*CONTROL_BULK_VISCOSITY\n{f10(1.5, 0.0)}\n"
    assert _step(_brick(size)) == expected(0.06)
    assert _step(_brick(size, before=zero)) == expected(0.06)  # 0 is the default
    assert _step(_brick(size, before=control)) == expected(0.2)
    assert _step(_brick(size, before=control + part)) == expected(0.2)  # not used
    assert _step(_brick(size, before=control + part, hgid=9)) == expected(0.1)
    assert _step(_brick(size, before=control + blank, hgid=9)) == expected(0.2)


def test_hourglass_card_in_an_include(include):
    hourglass = f"*HOURGLASS\n{f10(9, 4, 0, 0, 0, 0.3)}\n"
    child = _brick((4.0, 4.0, 2.0), hgid=9) + hourglass
    deck = include(child)
    plain = _step(_brick((4.0, 4.0, 2.0)))
    q = 0.3 + math.sqrt(1.09)
    assert dk.time_steps(deck).dt == pytest.approx(
        plain * (0.06 + math.sqrt(1.0036)) / q, rel=1e-9
    )


def test_shell_time_step_has_no_viscosity():
    c = math.sqrt(210.0 / (7.85e-6 * 0.91))
    assert _step(MODEL) == pytest.approx(0.9 * 10.0 / c, rel=1e-9)


def test_added_mass_uses_the_thickness_of_the_element():
    thick = MODEL.replace(
        f"*ELEMENT_SHELL\n{f8(1, 1, 1, 2, 3, 4)}\n",
        f"*ELEMENT_SHELL_THICKNESS\n{f8(1, 1, 1, 2, 3, 4)}\n"
        + f"{2.0:>16}" * 4 + "\n",
    )
    scaling = f"*CONTROL_TIMESTEP\n{f10(0.0, 0.9, 0, 0.0, -4e-3)}\n"
    one, two = (dk.time_steps(parse(scaling + m)) for m in (MODEL, thick))
    assert total(thick).total_mass == pytest.approx(2 * PANEL)
    assert two.added_mass == pytest.approx(2 * one.added_mass) and one.added_mass > 0
    assert "Mass scaling to 0.0036 ms would add" in two.summary()
    warned = check(parse(scaling + MODEL), "Mass scaling")
    assert warned is not None and warned.status == "WARN"


# --------------------------------------------------------------------------
# Masses


def test_mass_of_a_node_set_is_spread_over_it():
    s = total(MODEL + f"*ELEMENT_MASS_NODE_SET\n{f8(1, 7)}{6.0:>16}\n"
              f"*SET_NODE_LIST\n{f10(7)}\n{f10(1, 2)}\n")
    assert s.lumped_mass == pytest.approx(6.0)               # not 6 per node
    centre = (6.0 * np.array([5.0, 0, 0]) + PANEL * np.array([5.0, 5.0, 0]))
    np.testing.assert_allclose(s.cg, centre / (6.0 + PANEL))
    assert "lumped masses without a part: 6" in s.summary()
    lost = total(MODEL + f"*ELEMENT_MASS_NODE_SET\n{f8(1, 7)}{6.0:>16}\n")
    assert lost.lumped_mass == 0 and "node set 7 not found" in lost.notes[0]


def test_mass_added_to_parts():
    two = MODEL.replace(PART, PART + f"*PART\nother\n{f10(2, 1, 1)}\n").replace(
        f8(1, 1, 1, 2, 3, 4), f8(1, 1, 1, 2, 3, 4) + "\n" + f8(2, 2, 1, 2, 3, 0))

    def mass(card, add, final, extra=""):
        s = total(f"{two}*{card}\n{1:>8}{add:>16}{final:>16}\n{extra}")
        return s.part(1).mass, s.part(2).mass

    assert mass("ELEMENT_MASS_PART", 0.5, 0.0) == pytest.approx(
        (PANEL + 0.5, PANEL / 2))
    assert mass("ELEMENT_MASS_PART", 0.0, 0.7) == pytest.approx((0.7, PANEL / 2))
    parts = f"*SET_PART_LIST\n{f10(1)}\n{f10(1, 2)}\n"
    # A set: shared in proportion to the masses, here 2 to 1.
    assert mass("ELEMENT_MASS_PART_SET", 0.3, 0.0, parts) == pytest.approx(
        (PANEL + 0.2, PANEL / 2 + 0.1))
    assert mass("ELEMENT_MASS_PART_SET", 0.0, 0.9, parts) == pytest.approx((0.6, 0.3))
    assert "set not found" in total(
        f"{two}*ELEMENT_MASS_PART_SET\n{5:>8}{1.0:>16}\n").notes[0]


def test_mass_and_inertia_elements():
    s = total(MODEL + f"*ELEMENT_MASS\n{f8(1, 3)}{2.0:>16}{1:>8}\n"
              f"{f8(2, 99)}{2.0:>16}\n*ELEMENT_INERTIA\n{f8(5, 2)}\n"
              f"{f10(1, 0, 0, 1, 0, 1, 3.0)}\n")
    assert s.part(1).mass == pytest.approx(PANEL + 2.0)
    assert s.lumped_mass == pytest.approx(3.0)
    assert s.notes == ("Mass element 2 at undefined node 99.",)


def test_part_inertia():
    card = (f"*PART_INERTIA\nblock\n{f10(1, 1, 1)}\n{{}}\n{f10(1, 0, 0, 1, 0, 1)}\n"
            f"{f10(0, 0, 0)}\n")
    base = SHELL + STEEL + SECTION
    given = total(base + card.format(f10(1.0, 2.0, 3.0, 5.0)))
    assert given.total_mass == 5.0 and given.cg == pytest.approx((1.0, 2.0, 3.0))
    # NODEID: the centre is that node, the coordinates do not count.
    node = total(base + card.format(f10(1.0, 2.0, 3.0, 5.0, 0, 3)))
    assert node.cg == pytest.approx((10.0, 10.0, 0.0))


def test_composite_part():
    layers = f"{f10(1, 0.5, 0, 0, 2, 1.5, 0, 0)}\n{f10(1, 1.0)}\n"
    foam = f"*MAT_ELASTIC\n{f10(2, 1e-6, 1.0, 0.3)}\n"
    s = total(SHELL + STEEL + foam + f"*PART_COMPOSITE\nroof\n{f10(1, 2)}\n{layers}")
    assert s.total_mass == pytest.approx(100 * (1.5 * 7.85e-6 + 1.5 * 1e-6))
    assert s.part(1).thickness == 3.0 and s.part(1).section_type == "COMPOSITE"


@pytest.mark.parametrize(
    ("section", "area"),
    [
        ((1, 1.0, 2, 1), (8.0, 8.0, 6.0, 6.0)),
        ((1, 1.0, 2, 0), (4.0, 4.0, 3.0, 3.0)),
        ((2, 1.0, 2, 0), (25.0, 1.0, 1.0, 1.0)),
        ((6, 1.0, 2, 0), (1.0, 1.0, 1.0, 1.0)),
    ],
)
def test_beam_mass(section, area):
    elform, _, _, cst = section
    expected = {1: math.pi / 4 * (64 - 36) if cst else 12.0, 2: 25.0, 6: None}[elform]
    s = total(_nodes(SQUARE) + f"*ELEMENT_BEAM\n{f8(1, 1, 1, 2, 3)}\n{STEEL}{PART}"
              f"*SECTION_BEAM\n{f10(1, *section)}\n{f10(*area)}\n")
    if expected is None:
        assert s.total_mass == 0 and "area is not known" in s.notes[0]
    else:
        assert s.total_mass == pytest.approx(expected * 10 * 7.85e-6)


def test_units_from_the_control_card():
    units = f"*CONTROL_UNITS\n{'mm':<10}{'mtrc_ton':<10}{'sec':<10}\n"
    assert dk.guess_units(parse(units)) == "mm-s-t"
    assert dk.guess_units(parse(units.replace("sec", "s  "))) == "mm-s-t"
    assert dk.guess_units(parse("")) is None
    with pytest.raises(ValueError, match="Unknown unit_system"):
        dk.model_summary(parse(MODEL), "inch")
    bare = dk.model_summary(parse(MODEL.replace("7.85e-06", "1.0")))
    assert bare.unit_system is None and math.isnan(bare.mass_kg)
    assert "model units" in bare.table() and "[model units]" in bare.summary()
    with pytest.raises(KeyError, match="No part 5"):
        bare.part(5)


# --------------------------------------------------------------------------
# Include files


def test_offsets_reach_contacts_histories_and_masses(include):
    contact = (f"*CONTACT_AUTOMATIC_SINGLE_SURFACE\n{f10(3, 0, 2, 0)}\n"
               f"{f10(0.2)}\n{f10(1.0)}\n")
    deck = include(
        f"{MODEL}{contact}*SET_PART_LIST\n{f10(3)}\n{f10(1)}\n"
        f"*DATABASE_HISTORY_NODE\n{f10(2, 3)}\n*DATABASE_HISTORY_NODE_SET\n{f10(4)}\n"
        f"*SET_NODE_LIST\n{f10(4)}\n{f10(1)}\n"
        f"*ELEMENT_INERTIA\n{f8(1, 2)}\n{f10(1, 0, 0, 1, 0, 1, 2.0)}\n"
        f"*ELEMENT_MASS_PART\n{1:>8}{0.5:>16}{0.0:>16}\n"
    )
    assert check(deck, "Parts in a contact").status == "PASS"
    case = dk.load_case(deck)
    assert case.history_nodes == (102, 103) and case.history_node_sets == (104,)
    s = dk.model_summary(deck, "mm-ms-kg")
    assert s.lumped_mass == 2.0 and s.part(101).mass == pytest.approx(PANEL + 0.5)
    assert s.notes == () and not dk.check_deck(deck).failures


@pytest.mark.parametrize(
    ("option", "values", "third"),
    [
        ("ROTATE", (0, 0, 1, 0, 0, 0, 90), (-10, 10, 0)),
        ("ROTATE", (0, 0, 2, 10, 0, 0, 180), (10, -10, 0)),
        ("TRANSL", (1, 2, 3), (11, 12, 3)),
        ("SCALE", (2, 3, 1), (20, 30, 0)),
        ("SCALE", (2, 0, 0), (20, 10, 0)),
    ],
)
def test_transformations(include, option, values, third):
    card = f"*DEFINE_TRANSFORMATION\n{f10(7)}\n{option:<10}{f10(*values)}\n"
    nodes = dk.nodes(include(MODEL, tranid=7, main=card))
    np.testing.assert_allclose(nodes.xyz[2], third, atol=1e-12)
    assert nodes.ids.tolist() == [101, 102, 103, 104]


def test_transformations_in_order_and_length_factor(include):
    card = (f"*DEFINE_TRANSFORMATION\n{f10(7)}\n{'SCALE':<10}{f10(2, 2, 2)}\n"
            f"{'TRANSL':<10}{f10(1, 0, 0)}\n")
    nodes = dk.nodes(include(MODEL, tranid=7, length=10.0, main=card))
    np.testing.assert_allclose(nodes.xyz[1], (201, 0, 0))


def test_transformations_not_known(include):
    card = f"*DEFINE_TRANSFORMATION\n{f10(7)}\n{'MIRROR':<10}{f10(1, 0, 0)}\n"
    deck = include(MODEL, tranid=7, main=card)
    np.testing.assert_allclose(dk.nodes(deck).xyz[2], (10, 10, 0))
    assert any("MIRROR is not applied" in n for n in deck.notes)


def test_missing_circular_and_other_includes(tmp_path):
    (tmp_path / "a.k").write_text("*KEYWORD\n*INCLUDE\nb.k\n*END\n")
    (tmp_path / "b.k").write_text(
        "*KEYWORD\n*INCLUDE\na.k\nnowhere.k\n*INCLUDE_STAMPED_PART\nc.dyn\n*END\n")
    deck = dk.read_deck(tmp_path / "a.k")
    notes = "\n".join(deck.notes)
    assert "includes itself" in notes and "'nowhere.k' not found" in notes
    assert "INCLUDE_STAMPED_PART is not followed" in notes
    assert check(deck, "Include files").status == "FAIL"
    with pytest.raises(FileNotFoundError, match="No keyword file"):
        dk.read_deck(tmp_path / "nothing.k")


def test_include_name_on_two_lines_and_paths(tmp_path):
    folder = tmp_path / "shared" / "materials"
    folder.mkdir(parents=True)
    (folder / "steel.k").write_text(f"*KEYWORD\n{STEEL}*END\n")
    run = tmp_path / "run"
    run.mkdir()
    (run / "main.k").write_text(
        "*KEYWORD\n*INCLUDE_PATH_RELATIVE\n../shared\n*INCLUDE\nmateri +\nals/steel.k\n"
        f"{SHELL}{SECTION}{PART}*END\n")
    deck = dk.read_deck(run / "main.k")
    assert not deck.notes and dk.model_summary(deck).total_mass == pytest.approx(PANEL)


def test_written_deck_still_finds_files_outside(tmp_path):
    (tmp_path / "steel.k").write_text(f"*KEYWORD\n{STEEL}*END\n")
    run = tmp_path / "run"
    run.mkdir()
    (run / "main.k").write_text(
        f"*KEYWORD\n*INCLUDE\n$ comment\n../steel.k\n{SHELL}{SECTION}{PART}*END\n")
    written = dk.read_deck(run / "main.k").write(tmp_path / "copy")
    assert [p.name for p in written] == ["main.k"]
    again = dk.read_deck(written[0])
    assert not again.notes
    assert dk.model_summary(again).total_mass == pytest.approx(PANEL)


# --------------------------------------------------------------------------
# Format


def test_expressions_with_commas_and_on_several_lines():
    given = f"*PARAMETER\n{'Ra':<10}{3.0:>10}{'Ib':<10}{2:>10}\n"
    deck = parse(
        f"{given}*PARAMETER_EXPRESSION\n{'Rc':<10}max(a,5.0)*2\n"
        "R d, min(a, 1.0) + b\n"
        f"{'Re':<10}a*2\n{'':<10}+ 10.0\n{'If':<10}7.0/2\n")
    values = {k: p.value for k, p in deck.parameters.items()}
    assert values == {"a": 3.0, "b": 2, "c": 10.0, "d": 3.0, "e": 16.0, "f": 4}
    assert not deck.notes
    dk.set_parameter(deck, "c", "min(a,1.0)")
    dk.set_parameter(deck, "D", "max(b,c)")
    assert (deck.parameters["c"].value, deck.parameters["d"].value) == (1.0, 2.0)
    assert dk.parse_deck(deck.text()).parameters["c"].value == 1.0
    with pytest.raises(ValueError, match="is an expression"):
        dk.set_parameter(deck, "c", 4.0)
    with pytest.raises(ValueError, match="cannot be edited"):
        dk.set_parameter(deck, "e", "1.0")


def test_parameters_that_cannot_be_read():
    deck = parse(f"*PARAMETER\n{'Ra':<10}{'abc':>10}{'':<10}{1.0:>10}\n"
                 f"*PARAMETER_EXPRESSION\n{'Rb':<10}1.0/0.0\n{'Rc':<10}gone*2\n"
                 f"{'Rd':<10}open('x')\n{'':<10}\n")
    assert deck.parameters == {}
    text = "\n".join(deck.notes)
    for part in ("cannot read 'abc'", "division", "undefined parameter", "not allowed"):
        assert part in text
    with pytest.raises(KeyError, match="'speed' is not defined"):
        dk.set_parameter(deck, "speed", 1.0)


def test_local_parameters_are_edited_where_they_are_unique(tmp_path):
    local = f"*PARAMETER_LOCAL\n{'Rt':<10}{1.0:>10}\n"
    for name in ("a.k", "b.k"):
        (tmp_path / name).write_text(f"*KEYWORD\n{local}*END\n")
    (tmp_path / "one.k").write_text("*KEYWORD\n*INCLUDE\na.k\n*END\n")
    (tmp_path / "two.k").write_text("*KEYWORD\n*INCLUDE\na.k\nb.k\n*END\n")
    one = dk.read_deck(tmp_path / "one.k")
    dk.set_parameter(one, "t", 2.5)
    assert [p.value for p in one.local_parameters.values()] == [2.5]
    with pytest.raises(KeyError, match="locally in several files"):
        dk.set_parameter(dk.read_deck(tmp_path / "two.k"), "t", 2.5)


@pytest.mark.parametrize(
    ("line", "heading"),
    [
        (f"{5:>10}Front rail, LH", "Front rail, LH"),
        (f"{5:>10}Front rail LH", "Front rail LH"),
        ("5,Front rail, LH", "Front rail, LH"),
        ("5,Front rail", "Front rail"),
        ("5", ""),
    ],
)
def test_titles_may_contain_commas(line, heading):
    cards = f"{f10(0, 0, 5)}\n{f10(0.2)}\n{f10(1.0)}\n"
    deck = parse(f"*CONTACT_AUTOMATIC_SINGLE_SURFACE_ID\n{line}\n{cards}")
    (r,) = deck.records("CONTACT_*")
    assert (r["cid"], r["heading"], r["ssid"], r["fs"]) == (5, heading, 0, 0.2)
    if heading:
        r.set("heading", "Sill, RH")
        (again,) = dk.parse_deck(deck.text()).records("CONTACT_*")
        assert (again["cid"], again["heading"]) == (5, "Sill, RH")
    assert not deck.notes


def test_sets():
    deck = parse(
        f"*SET_NODE_COLUMN\n{f10(1)}\n{f10(11, 3, 0.5)}\n{f10(12, 4)}\n"
        f"*SET_PART_LIST_GENERATE\n{f10(2)}\n{f10(1, 3, 7, 8)}\n"
        f"*SET_PART_LIST_GENERATE_INCREMENT\n{f10(3)}\n{f10(1, 10, 4)}\n"
        f"*SET_PART_ADD\n{f10(4)}\n{f10(2, 3)}\n*SET_PART_ADD\n{f10(5)}\n{f10(99)}\n"
        f"*SET_SEGMENT_TITLE\nfloor\n{f10(6)}\n{f10(1, 2, 3, 4)}\n{f10(5, 6, 7, 0)}\n"
        f"*SET_PART_LIST_GENERAL\n{f10(7)}\n{'ALL':<10}\n"
        f"*SET_NODE_LIST\n{f10(8)}\n{f10(1, 'x')}\n"
        f"*SET_NODE_LIST\n{f10('y')}\n{f10(1)}\n"
        f"*SET_SEGMENT\n{f10(9)}\n{f10(1, 'z')}\n")
    sets = dk.sets(deck)
    assert sets["node", 1].members == [11, 12]             # not their attributes
    assert sets["part", 2].members == [1, 2, 3, 7, 8]
    assert sets["part", 3].members == [1, 5, 9]
    assert sorted(sets["part", 4].members) == [1, 1, 2, 3, 5, 7, 8, 9]
    assert not sets["part", 5].resolved and not sets["part", 7].resolved
    floor = sets["segment", 6]
    assert floor.title == "floor" and floor.segments == [(1, 2, 3, 4), (5, 6, 7)]
    assert len(deck.notes) == 3


def test_fields_details():
    slots = split_line("1,,2.5", [10] * 4)
    assert [t for t, _ in slots] == ["1", "", "2.5", ""]
    assert replace_field("1,,2.5", slots[3][1], " 7.0") == "1,,2.5,7.0"
    assert to_int("5.0") == 5
    with pytest.raises(ValueError, match="not an integer"):
        to_int("5.5")
    for value, kind in (("a very long title", "s"), (12345678901, "i"), (1e-100, "f")):
        with pytest.raises(ValueError, match="does not fit"):
            format_value(value, 5, kind)


# --------------------------------------------------------------------------
# Contacts


def test_a_contact_that_exempts_parts():
    """SSTYP 6: every part but those of the set."""

    def status(member):
        c = check(parse(
            f"{MODEL}*CONTACT_AUTOMATIC_SINGLE_SURFACE\n{f10(3, 0, 6, 0)}\n{f10(0.2)}\n"
            f"{f10(1.0)}\n*SET_PART_LIST\n{f10(3)}\n{f10(member)}\n"),
            "Parts in a contact")
        return c.status

    assert status(1) == "WARN"
    assert status(9) == "PASS"


@pytest.mark.parametrize(
    ("cards", "status"),
    [
        ("0 0 0 0", "WARN"),
        ("1 0 3 0", "PASS"),
        ("0 0 5 0", "PASS"),
        ("8 0 0 0", "INFO"),  # a segment set: the parts are not known
    ],
)
def test_contact_coverage(cards, status):
    text = f"{f10(*map(int, cards.split()))}\n{f10(0.2)}\n{f10(1.0)}\n"
    deck = parse(f"{MODEL}*CONTACT_AUTOMATIC_SINGLE_SURFACE\n{text}")
    assert check(deck, "Parts in a contact").status == status


def test_weld_elements_need_a_contact():
    weld = (f"*ELEMENT_BEAM\n{f8(2, 2, 1, 3, 0)}\n*PART\nweld\n{f10(2, 2, 2)}\n"
            f"*SECTION_BEAM\n{f10(2, 9, 1.0, 2, 1)}\n{f10(5.0, 5.0)}\n"
            f"*MAT_SPOTWELD\n{f10(2, 7.85e-6, 210.0, 0.3)}\n")
    assert check(parse(MODEL + weld), "Spot welds").status == "WARN"
    tied = (f"*CONTACT_SPOTWELD_ID\n{f10(4)}welds\n{f10(2, 1, 3, 3)}\n{f10(0.0)}\n"
            f"{f10(1.0)}\n")
    c = check(parse(MODEL + weld + tied), "Spot welds")
    assert c.status == "PASS" and "1 spot weld elements" in c.value
    assert "| Contacts | Spot welds |" in dk.check_deck(parse(MODEL + weld)).table()


# --------------------------------------------------------------------------
# Load case


def test_load_case_text():
    deck = parse(
        f"{MODEL}*CONTROL_TERMINATION\n{f10(80.0)}\n"
        f"*INITIAL_VELOCITY\n{f10(0)}\n{f10(-15.0, 0.0, 0.0)}\n"
        f"*INITIAL_VELOCITY_RIGID_BODY\n{f10(1, 0.0, 5.0, 0.0)}\n"
        f"*INITIAL_VELOCITY_NODE\n{f10(3, 0.0, 0.0, 2.0)}\n"
        f"*RIGIDWALL_PLANAR_MOVING_FINITE_ID\n{f10(1)}barrier\n{f10(0)}\n"
        f"{f10(100.0, 0, 0, 0, 0, 0, 0.3)}\n{f10(1.0, 1.0, 0, 500.0, 300.0)}\n"
        f"{f10(900.0, 8.0)}\n"
        f"*RIGIDWALL_GEOMETRIC_CYLINDER\n{f10(6)}\n"
        f"*BOUNDARY_PRESCRIBED_MOTION_RIGID\n{f10(1, 1, 0, 5, 2.0)}\n"
        f"*LOAD_BODY_Z\n{f10(5, 0.00981)}\n*CONTACT_2D_AUTOMATIC_SINGLE_SURFACE\n"
        f"{f10(1)}\n*DATABASE_CROSS_SECTION_PLANE_ID\n{f10(4)}rail\n{f10(0)}\n{f10(0)}\n"
        f"*DATABASE_HISTORY_NODE_ID\n{f10(2)}pedal\n"
        f"*CONTROL_IMPLICIT_GENERAL\n{f10(1, 0.1)}\n")
    case = dk.load_case(deck, "mm-ms-kg")
    text = case.summary()
    for part in (
        "End time 80 ms, implicit", "all nodes: (-15, 0, 0) (54.0 km/h)",
        "rigid part 1: (0, 5, 0)", "node 3: (0, 0, 2)",
        "planar at (100, 0, 0), normal (-100, 0, 0), friction 0.3, moving: mass 900, "
        "speed 8, finite 500 x 300",
        "geometric cylinder, slave nodes: set 6", "rigid 1: dof 1", "curve 5 x 2",
        "Z: curve 5 x 0.00981", "contact_2d_automatic_single_surface (not read here)",
        "Cross sections: 4 rail", "History nodes: 1 nodes",
    ):
        assert part in text
    unknown = dk.load_case(parse(f"*CONTROL_TERMINATION\n{f10(0.08)}\n"))
    assert "0.08 (model time)" in unknown.summary() and math.isnan(unknown.kmh(1.0))


def test_output_requirements_unknown_name():
    with pytest.raises(ValueError, match="Unknown analyses"):
        dk.output_requirements(parse(MODEL), ["noise"])


# --------------------------------------------------------------------------
# Edits


def test_copying_one_of_several_sections():
    """The keyword holds two sections; only the part's own one is copied."""
    both = SECTION + f"{f10(2, 16)}\n{f10(3.0, 3.0, 3.0, 3.0)}\n"
    deck = parse(SHELL + STEEL + both + PART + f"*PART\nother\n{f10(5, 1, 1)}\n"
                 f"*PART\nthird\n{f10(6, 2, 1)}\n")
    assert dk.set_thickness(deck, 1, 2.5, shared="copy") == 3
    again = dk.parse_deck(deck.text())
    sections = [(r["secid"], r["t1"], r["elform"]) for r in again.records("SECTION_*")]
    assert sorted(sections) == [(1, 1.0, 2), (2, 3.0, 16), (3, 2.5, 2)]
    parts = {r["pid"]: r["secid"] for r in again.records("PART")}
    assert parts == {1: 3, 5: 1, 6: 2}
    # The second section of the keyword, with a title.
    titled = both.replace("SECTION_SHELL\n", "SECTION_SHELL_TITLE\nfirst\n").replace(
        f10(2, 16), f"second\n{f10(2, 16)}")
    deck = parse(SHELL + STEEL + titled + f"*PART\na\n{f10(1, 2, 1)}\n"
                 f"*PART\nb\n{f10(2, 2, 1)}\n")
    assert dk.set_thickness(deck, 2, 0.8, shared="copy") == 3
    again = dk.parse_deck(deck.text())
    assert [(r.title, r["secid"], r["t1"]) for r in again.records("SECTION_*")] == [
        ("first", 1, 1.0), ("second", 2, 3.0), ("second", 3, 0.8)]


def test_changing_parts():
    deck = parse(MODEL + f"*MAT_ELASTIC\n{f10(2, 2.7e-6, 70.0, 0.33)}\n"
                 f"*SECTION_SHELL\n{f10(2, 16)}\n{f10(3.0, 3.0, 3.0, 3.0)}\n"
                 f"*SECTION_SOLID\n{f10(3, 1)}\n")
    dk.set_material(deck, 1, 2)
    dk.set_section(deck, 1, 2)
    s = dk.model_summary(dk.parse_deck(deck.text()), "mm-ms-kg")
    assert s.total_mass == pytest.approx(100 * 3.0 * 2.7e-6)
    for call, message in (
        (lambda: dk.set_material(deck, 1, 9), "No material 9"),
        (lambda: dk.set_section(deck, 1, 9), "No section 9"),
        (lambda: dk.set_thickness(deck, 7, 1.0), r"No \*PART 7"),
    ):
        with pytest.raises(KeyError, match=message):
            call()
    with pytest.raises(ValueError, match="shared must be"):
        dk.set_thickness(deck, 1, 1.0, shared="yes")
    dk.set_section(deck, 1, 3)
    with pytest.raises(ValueError, match="not a shell section"):
        dk.set_thickness(deck, 1, 1.0)


def test_changing_parts_of_an_include(include):
    deck = include(MODEL + f"*MAT_ELASTIC\n{f10(2, 2.7e-6, 70.0, 0.33)}\n")
    dk.set_material(deck, 101, 102)
    (r,) = deck.records("PART")
    assert r["mid"] == 2                          # its own numbering in the file
    assert dk.model_summary(deck).part(101).density == pytest.approx(2.7e-6)


def test_controls_are_added_or_changed():
    deck = parse(MODEL)
    for _ in range(2):  # added, then changed
        dk.set_end_time(deck, 60.0)
        dk.set_mass_scaling(deck, -1e-3, tssfac=0.8)
        dk.set_output(deck, "*DATABASE_glstat", 0.1, binary=3)
    dk.add_history_nodes(deck, range(1, 11))
    again = dk.parse_deck(deck.text())
    case = dk.load_case(again)
    assert (case.end_time, case.dt2ms, case.tssfac) == (60.0, -1e-3, 0.8)
    assert case.outputs["GLSTAT"].binary == 3
    assert case.history_nodes == tuple(range(1, 11))
    assert len(again.find("CONTROL_TERMINATION")) == 1
    with pytest.raises(ValueError, match="at least one node"):
        dk.add_history_nodes(deck, [])


def test_initial_velocities():
    two = (f"*INITIAL_VELOCITY\n{f10(0)}\n{f10(3.0, 4.0, 0.0)}\n"
           f"*INITIAL_VELOCITY_RIGID_BODY\n{f10(1, 0.0, 0.0, 0.0)}\n")
    deck = parse(MODEL + two)
    assert dk.set_initial_velocity(deck, speed=10.0, which=0) == 1
    assert dk.load_case(deck).speeds == pytest.approx((10.0, 0.0))
    (first, _) = deck.records("INITIAL_VELOCITY*")
    assert (first["vx"], first["vy"]) == pytest.approx((6.0, 8.0))
    with pytest.raises(ValueError, match="velocity is zero"):
        dk.set_initial_velocity(deck, speed=10.0)
    assert dk.set_initial_velocity(deck, (1.0, 0.0, 0.0)) == 2
    with pytest.raises(ValueError, match="velocity or speed"):
        dk.set_initial_velocity(deck)
    with pytest.raises(KeyError, match="no initial velocity"):
        dk.set_initial_velocity(parse(MODEL), speed=1.0)


def test_prepare_outputs_makes_the_deck_ready():
    deck = parse(f"{MODEL}*CONTROL_TERMINATION\n{f10(80.0)}\n"
                 f"*DATABASE_NODOUT\n{f10(1.0)}\n*DATABASE_HISTORY_NODE\n{f10(1)}\n")
    done = dk.prepare_outputs(deck, ["quality", "nodes"], 0.5, node_dt=0.1)
    assert "NODOUT every 0.1" in done and "CONTROL_ENERGY: HGEN, RWEN, SLNTEN 2" in done
    again = dk.parse_deck(deck.text())
    assert dk.output_requirements(again, ["quality", "nodes"]).passed
    assert dk.prepare_outputs(again, ["quality", "nodes"], 0.5, node_dt=0.1) == []


def test_blocks_and_records():
    deck = parse(MODEL)
    (part,) = deck.records("PART")
    part.set_title("dash panel")
    assert next(iter(dk.parse_deck(deck.text()).records("PART"))).title == "dash panel"
    with pytest.raises(KeyError, match="not a field"):
        part.set("thickness", 1.0)
    (mat,) = deck.records("MAT_*")
    with pytest.raises(ValueError, match="no title line"):
        mat.set_title("steel")
    with pytest.raises(IndexError):
        mat.block.set_line(0, "*MAT_RIGID")
    with pytest.raises(ValueError, match="starts with its keyword"):
        deck.main.insert("no keyword")
    linked = parse(f"*PARAMETER\n{'Rt':<10}{1.5:>10}\n"
                   + MODEL.replace(f10(1.0, 1.0, 1.0, 1.0), f10(*["&t"] * 4)))
    with pytest.raises(ValueError, match="is the parameter &t"):
        dk.set_thickness(linked, 1, 2.0)
    dk.set_parameter(linked, "&t", 2.0)
    assert dk.model_summary(linked).total_mass == pytest.approx(2 * PANEL)


def test_variants_of_an_edited_deck(tmp_path):
    deck = parse(MODEL)
    dk.set_end_time(deck, 1.0)
    with pytest.raises(ValueError, match="unsaved edits"):
        dk.write_variants(deck, (["t"], [[1.0]]), tmp_path)


# --------------------------------------------------------------------------
# False errors found with public decks


@pytest.mark.parametrize("field, keyword, word", [
    (1, "SET_SOLID", "solid"), (2, "SET_BEAM", "beam"), (3, "SET_SHELL_LIST", "shell"),
    (4, "SET_TSHELL", "tshell"), (5, "SET_DISCRETE", "discrete"),
])
def test_cross_section_set_fields(field, keyword, word):
    """NSID HSID BSID SSID TSID DSID: H is for the solids (hexahedra)."""
    ids = [1, 0, 0, 0, 0, 0]
    ids[field] = 5
    section = (f"*DATABASE_CROSS_SECTION_SET_ID\n{f10(1)}neck\n{f10(*ids)}\n"
               f"*SET_NODE_LIST\n{f10(1)}\n{f10(1, 2)}\n")
    good = parse(f"{MODEL}{section}*{keyword}\n{f10(5)}\n{f10(1)}\n")
    names = {c.name for c in dk.check_deck(good).checks}
    assert not {n for n in names if n.startswith("Missing") and "sets" in n}
    bad = [c for c in dk.check_deck(parse(MODEL + section)).checks
           if c.name.startswith("Missing") and "sets" in c.name]
    assert [c.status for c in bad] == ["FAIL"]
    assert f"Missing {word}" in bad[0].name


BELT = (
    f"*ELEMENT_SEATBELT\n{f8(1, 1, 1, 2)}\n"
    f"*ELEMENT_SEATBELT_RETRACTOR\n{f10(1, 1, 1, 1)}\n{f10(0.0, 0.0, 7, 8, 0.0)}\n"
    f"*ELEMENT_SEATBELT_SLIPRING\n{f10(1, 1, 2, 0.2, 3)}\n"
    f"*ELEMENT_SEATBELT_PRETENSIONER\n{f10(1, 1, 1)}\n{f10(1, 0.0, 9)}\n"
    f"*ELEMENT_SEATBELT_SENSOR\n{f10(1, 3)}\n{f10(5.0)}\n"
)


def test_belt_devices_are_not_belt_elements():
    deck = parse(MODEL + BELT)
    assert dk.elements(deck)["seatbelt"].ids.tolist() == [1]
    assert not deck.notes
    report = dk.check_deck(deck)
    assert not [c.name for c in report.checks if c.status == "FAIL"]
    assert set(deck.info.unknown) == {
        f"ELEMENT_SEATBELT_{n}"
        for n in ("RETRACTOR", "SLIPRING", "PRETENSIONER", "SENSOR")}


def test_accelerometer_nodes():
    text = MODEL + "*ELEMENT_SEATBELT_ACCELEROMETER\n"
    deck = parse(text + f"{f10(33377, 1, 2, 3, 1, 1, 0.0)}\n")
    assert "seatbelt" not in dk.elements(deck) and not deck.notes
    assert check(deck, "Missing nodes") is None
    missing = check(parse(text + f"{f10(33377, 1, 2, 99)}\n"), "Missing nodes")
    assert missing.status == "FAIL" and "99" in " ".join(missing.items)


@pytest.mark.parametrize("keyword", [
    "ELEMENT_DISCRETE_SPHERE_VOLUME", "ELEMENT_BEAM_PULLEY", "ELEMENT_BEAM_SOURCE",
    "ELEMENT_SHELL_NURBS_PATCH", "ELEMENT_SOLID_NURBS_PATCH"])
def test_other_element_keywords_are_not_read_as_elements(keyword):
    deck = parse(f"{MODEL}*{keyword}\n{f10(1, 1, 1, 2)}\n")
    assert {k: len(e.ids) for k, e in dk.elements(deck).items()} == {"shell": 1}
    assert keyword in deck.info.unknown and not deck.notes


@pytest.mark.parametrize("flags, implicit", [
    ((1,), True), ((0,), False), ((), False), ((6,), False), ((-7,), False),
    ((4,), False), ((1, 0), False)])
def test_no_added_mass_in_an_implicit_run(flags, implicit):
    """IMFLAG 1 is implicit to the end. The others have explicit phases, in
    which mass scaling adds mass."""
    text = MODEL + f"*CONTROL_TIMESTEP\n{f10(0.0, 0.9, 0, 0.0, -1.0)}\n"
    text += "".join(f"*CONTROL_IMPLICIT_GENERAL\n{f10(i, 0.1)}\n" for i in flags)
    deck = parse(text)
    steps, scaling = dk.time_steps(deck), check(deck, "Mass scaling")
    assert steps.implicit is implicit
    if implicit:
        assert steps.added_mass == 0 and scaling.status == "INFO"
        assert "not used" in steps.summary() and "implicit" in scaling.value
    else:
        assert steps.added_mass > PANEL and scaling.status == "WARN"
