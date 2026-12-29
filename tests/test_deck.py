"""Tests for crashmetrics.deck (keyword deck reader, checks, load case, edits).

Real decks (``tests/data/lsdyna``, MIT) are compared with what LS-DYNA
itself printed for them (``d3hsp``); synthetic decks cover the formats
and keywords those decks do not use.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest

from crashmetrics import deck as dk
from crashmetrics.deck._fields import format_value, replace_field, split_line, to_float
from crashmetrics.deck.reader import evaluate
from crashmetrics.mesh import read_mesh

DATA = Path(__file__).parent / "data" / "lsdyna"
COLD = DATA / "kagent" / "cold_start" / "ball_drop.k"
CRASH = DATA / "kagent" / "crash" / "crash.k"
IMPACT = DATA / "lsprepost_mcp" / "impact.k"
BROKEN = DATA / "lsprepost_mcp" / "impact_broken.k"
PLADE = DATA / "pladebuk" / "deck" / "main.k"


def f10(*values: object) -> str:
    """A fixed-format card of 10-character fields."""
    return "".join(f"{v:>10}" for v in values)


# --------------------------------------------------------------------------
# Real decks against the solver's own numbers


def test_cold_start_matches_d3hsp():
    deck = dk.read_deck(COLD)
    assert len(deck.files) == 3 and not deck.notes
    assert deck.info.title.startswith("cold start: steel ball drop")
    s = dk.model_summary(deck)
    assert s.unit_system == "mm-s-t"
    assert s.nodes == 988 and s.elements == {"shell": 900, "solid": 8}
    # d3hsp of the same run (R14.1.1): part masses and mass centre
    assert s.part(1).mass == pytest.approx(1.2149954e-04, rel=1e-5)  # single precision
    assert s.part(2).mass == pytest.approx(1.2569384e-05, rel=1e-6)
    assert s.cg[2] == pytest.approx(2.8125846, rel=1e-6)  # model mass centre
    assert s.part(2).rigid and s.part(1).thickness == 2.0
    assert s.mass_kg == pytest.approx(0.134069, rel=1e-5)
    ts = dk.time_steps(deck)
    assert ts.dt == pytest.approx(8.4091e-07, rel=1e-4)  # d3hsp smallest step
    assert ts.skipped == {"rigid (solid)": 8}
    sheet = dk.check_deck(deck)
    assert sheet.passed and not sheet.warnings
    lc = dk.load_case(deck)
    assert lc.end_time == pytest.approx(3e-3)
    assert lc.kmh(lc.speeds[0]) == pytest.approx(14.4)
    assert lc.energy == {"hgen": 2, "rwen": 2, "slnten": 2, "rylen": 2}
    assert lc.outputs["GLSTAT"].binary == 0 and lc.outputs["GLSTAT"].ascii


def test_real_decks_checks_and_versions():
    broken = dk.check_deck(dk.read_deck(BROKEN))
    assert not broken.passed
    (fail,) = broken.failures
    assert fail.name == "Missing sections" and "3: *PART" in fail.items[0]
    assert dk.check_deck(dk.read_deck(IMPACT)).passed
    assert dk.check_deck(dk.read_deck(CRASH)).passed

    plade = dk.read_deck(PLADE)
    info = plade.info
    assert info.version == "LS-PrePost 2024/R2(4.11.14)-25Feb2025"
    assert "CONTROL_IMPLICIT_SOLVER" in info.unknown
    assert any("geometry.k" in n and "not found" in n for n in plade.notes)
    sheet = dk.check_deck(plade)
    assert "Include files" in [c.name for c in sheet.failures]
    lc = dk.load_case(plade)
    assert lc.implicit and lc.unit_system is None
    assert lc.outputs["NODOUT"].binary == 3
    # *PARAMETER_DUPLICATION and titled curves are read
    assert len(dk.curves(plade)) >= 14


def test_crash_round_trip_and_edits(tmp_path):
    deck = dk.read_deck(CRASH)
    out = tmp_path / "same"
    deck.write(out)
    for name in ("crash.k", "mesh_tube.k"):
        assert (out / name).read_bytes() == (CRASH.parent / name).read_bytes()

    dk.set_thickness(deck, 1, 1.8)
    dk.set_end_time(deck, 6e-3)
    assert dk.set_initial_velocity(deck, speed=1.5e4) == 1
    done = dk.prepare_outputs(
        deck, ["quality", "contacts", "nodes"], 1e-5, node_dt=1e-6
    )
    assert "SLEOUT every 1e-05" in done and "NODOUT every 1e-06" in done
    dk.add_history_nodes(deck, [1, 2, 3])
    written = deck.write(tmp_path / "edit", only_modified=True)
    assert [p.name for p in written] == ["crash.k"]
    before = CRASH.read_text(encoding="utf-8").splitlines()
    before = before[:-1]  # new blocks go before *END
    after = written[0].read_text(encoding="utf-8").splitlines()
    changed = [a for a, b in zip(before, after) if a != b]
    assert len(changed) == 3  # thickness, end time, velocity lines

    again = dk.read_deck(written[0])
    assert dk.model_summary(again).part(1).thickness == 1.8
    assert dk.load_case(again).speeds[0] == pytest.approx(1.5e4)
    req = dk.output_requirements(again, ["quality", "contacts", "nodes"])
    assert req.passed


# --------------------------------------------------------------------------
# Fields


def test_fields():
    assert to_float("1.5+3") == 1500.0 and to_float("2.0D-1") == 0.2
    assert to_float("") == 0.0
    assert format_value(0.1, 10, "f").strip() == "0.1"
    assert format_value(2.1e5, 10, "f").strip() in ("210000.0", "2.1E+5")
    assert len(format_value(1 / 3, 10, "f")) == 10
    assert float(format_value(1 / 3, 10, "f")) == pytest.approx(1 / 3, rel=1e-6)
    with pytest.raises(ValueError):
        format_value(12345678901, 10, "i")
    (a, sa), (b, sb) = split_line("  1,2.5", [10, 10])
    assert (a, b) == ("1", "2.5") and sb.comma
    assert replace_field("1,2.5,3", sb, "7.0") == "1,7.0,3"
    ((_, slot),) = split_line("         1", [10])
    assert replace_field("         1", slot, format_value(42, 10, "i")).endswith("42")


def test_parameter_expressions():
    names = {"a": 2.0, "b": 3.0}.__getitem__
    assert evaluate("a*b + 2^2", names) == 10.0
    assert evaluate("sqrt(a*8) + max(a, b)", names) == 7.0
    with pytest.raises(ValueError):
        evaluate("__import__('os')", names)


# --------------------------------------------------------------------------
# Synthetic decks: formats, includes, parameters, keywords


PLATE = "\n".join(
    [
        "*KEYWORD",
        "*TITLE",
        "synthetic plate",
        "*PARAMETER",
        "R thick   1.5       I mat     7",
        "*PARAMETER_EXPRESSION",
        "R twice   thick*2",
        "*PART",
        "plate",
        f10(1, 1, "&mat"),
        "*SECTION_SHELL",
        f10(1, 2),
        f10("&thick", "&thick", "&thick", "&thick"),
        "*MAT_ELASTIC",
        f10(7, "7.85E-9", "2.1E+5", 0.3),
        "*NODE",
        f"{1:8d}{0.0:16.1f}{0.0:16.1f}{0.0:16.1f}",
        f"{2:8d}{10.0:16.1f}{0.0:16.1f}{0.0:16.1f}",
        f"{3:8d}{10.0:16.1f}{10.0:16.1f}{0.0:16.1f}",
        f"{4:8d}{0.0:16.1f}{10.0:16.1f}{0.0:16.1f}",
        "*ELEMENT_SHELL",
        f"{1:8d}{1:8d}{1:8d}{2:8d}{3:8d}{4:8d}",
        "*SET_NODE_LIST_GENERATE",
        f10(5),
        f10(1, 3),
        "*SET_NODE_ADD",
        f10(6),
        f10(5),
        "*DEFINE_CURVE",
        f10(9, 0, 2.0, 0.5),
        f"{0.0:20}{0.0:20}",
        f"{1.0:20}{1.0:20}",
        "*ELEMENT_MASS",
        f"{1:8d}{3:8d}{0.25:16}",
        "*CONTROL_TERMINATION",
        f10(5.0),
        "*END",
        "",
    ]
)


def test_parameters_sets_curves_masses():
    deck = dk.parse_deck(PLATE)
    assert deck.parameters["thick"].value == 1.5
    assert deck.parameters["twice"].value == 3.0
    sec = next(deck.records("SECTION_SHELL"))
    assert sec["t1"] == 1.5 and sec.params["t1"] == "thick"
    part = dk.part_card(deck, 1)
    assert part["mid"] == 7
    s = dk.model_summary(deck, "mm-s-t")
    assert s.part(1).mass == pytest.approx(100 * 1.5 * 7.85e-9)
    assert s.lumped_mass == pytest.approx(0.25)
    st = dk.sets(deck)
    assert st[("node", 5)].members == [1, 2, 3]
    assert st[("node", 6)].members == [1, 2, 3] and st[("node", 6)].add == [5]
    c = dk.curves(deck)[9]
    np.testing.assert_allclose(c.x, [0.0, 2.0])
    np.testing.assert_allclose(c.y, [0.0, 0.5])
    (m,) = dk.mass_elements(deck)
    assert (m.kind, m.target, m.mass) == ("node", 3, 0.25)

    with pytest.raises(ValueError, match="parameter"):
        sec.set("t1", 2.0)
    dk.set_parameter(deck, "thick", 2.0)
    assert next(deck.records("SECTION_SHELL"))["t1"] == 2.0
    assert deck.parameters["twice"].value == 4.0
    assert deck.text().splitlines()[4] == "R thick          2.0I mat     7"


def test_long_comma_and_percent_formats():
    long_deck = "\n".join(
        [
            "*KEYWORD LONG=Y",
            "*PART",
            "long part",
            f"{1:>20}{2:>20}{3:>20}",
            "*SECTION_SHELL",
            f"{2:>20}{16:>20}",
            f"{1.2:>20}{1.2:>20}{1.2:>20}{1.2:>20}",
            "*MAT_RIGID",
            f"{3:>20}{'7.85E-9':>20}{'2.1E+5':>20}{0.3:>20}",
            "*NODE",
            f"{1:>20}{0.0:>20}{0.0:>20}{0.0:>20}",
            "*END",
        ]
    )
    deck = dk.parse_deck(long_deck)
    assert deck.long_format and deck.info.long_format
    sec = next(deck.records("SECTION_SHELL"))
    assert sec["elform"] == 16 and sec["t1"] == 1.2
    sec.set("t1", 1.25)
    assert deck.text().splitlines()[6] == f"{1.25:>20}" + f"{1.2:>20}" * 3

    comma = (
        "*KEYWORD\n*PART\ncomma part\n1, 2, 3\n"
        "*SECTION_SHELL\n2,16\n1.0,1.0,1.0,1.0\n*END"
    )
    deck = dk.parse_deck(comma)
    sec = next(deck.records("SECTION_SHELL"))
    sec.set("t2", 0.75)
    assert "1.0,0.75,1.0,1.0" in deck.text()

    pct = "*KEYWORD\n*NODE %\n" + f"{123456789:10d}{1.0:16}{2.0:16}{3.0:16}\n*END"
    n = dk.nodes(dk.parse_deck(pct))
    assert n.ids.tolist() == [123456789]
    np.testing.assert_allclose(n.xyz, [[1.0, 2.0, 3.0]])


def test_includes_transform_and_local_parameters(tmp_path):
    sub = tmp_path / "sub"
    sub.mkdir()
    (sub / "part.k").write_text(
        "\n".join(
            [
                "*KEYWORD",
                "*PARAMETER_LOCAL",
                "R t       0.8",
                "*PART",
                "included",
                f10(1, 1, 1),
                "*SECTION_SHELL",
                f10(1),
                f10("&t", "&t", "&t", "&t"),
                "*MAT_ELASTIC",
                f10(1, "7.85E-9", "2.1E+5", 0.3),
                "*NODE",
                f"{1:8d}{0.0:16}{0.0:16}{0.0:16}",
                f"{2:8d}{1.0:16}{0.0:16}{0.0:16}",
                f"{3:8d}{1.0:16}{1.0:16}{0.0:16}",
                "*ELEMENT_SHELL",
                f"{1:8d}{1:8d}{1:8d}{2:8d}{3:8d}{3:8d}",
                "*END",
            ]
        )
    )
    (tmp_path / "main.k").write_text(
        "\n".join(
            [
                "*KEYWORD",
                "*INCLUDE_PATH_RELATIVE",
                "sub",
                "*INCLUDE",
                "part.k",
                "*INCLUDE_TRANSFORM",
                "part.k",
                f10(1000, 1000, 100, 100, 100, 100, 100),
                f10(0),
                f10(0.0, 0.0, 0.0),
                f10(1),
                "*DEFINE_TRANSFORMATION",
                f10(1),
                f10("TRANSL", 0.0, 0.0, 50.0),
                "*INCLUDE",
                "missing.k",
                "*END",
            ]
        )
    )
    deck = dk.read_deck(tmp_path / "main.k")
    assert len(deck.files) == 3
    assert any("missing.k" in n for n in deck.notes)
    n = dk.nodes(deck)
    assert sorted(n.ids.tolist()) == [1, 2, 3, 1001, 1002, 1003]
    np.testing.assert_allclose(n.xyz[n.index([1003])][0], [1.0, 1.0, 50.0])
    s = dk.model_summary(deck, "mm-s-t")
    assert {p.id for p in s.parts} == {1, 101}
    assert s.part(101).thickness == 0.8 and s.part(101).cg[2] == pytest.approx(50)
    sheet = dk.check_deck(deck)
    assert "Include files" in [c.name for c in sheet.failures]
    assert not any("Duplicate" in c.name for c in sheet.checks if c.status != "PASS")


def test_duplicates_and_missing_references():
    text = "\n".join(
        [
            "*KEYWORD",
            "*PART",
            "a",
            f10(1, 1, 1),
            "*PART",
            "b",
            f10(1, 1, 9),
            "*SECTION_SHELL",
            f10(1),
            f10(1.0, 1.0, 1.0, 1.0),
            "*MAT_ELASTIC",
            f10(1, "7.85E-9", "2.1E+5", 0.3),
            "*END",
        ]
    )
    sheet = dk.check_deck(dk.parse_deck(text), unit_system="mm-s-t")
    names = {c.name for c in sheet.failures}
    assert "Duplicate parts" in names and "Missing materials" in names


def test_contact_id_mpp_and_parts():
    text = "\n".join(
        [
            "*KEYWORD",
            "*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE_ID_MPP",
            f10(7) + "  my contact",
            f10(1, 1, 0, 0, 0, 0, 0, 0),
            f10(1, 2, 3, 3),
            f10(0.3, 0.2),
            "",
            "*END",
        ]
    )
    deck = dk.parse_deck(text)
    (c,) = deck.records("CONTACT_*")
    assert c["ssid"] == 1 and c["msid"] == 2 and c["fs"] == 0.3
    lc = dk.load_case(deck)
    assert "part 1 / part 2" in lc.contacts[0]


def test_write_variants(tmp_path):
    from crashmetrics.doe import latin_hypercube

    src = tmp_path / "plate.k"
    src.write_text(PLATE)
    design = latin_hypercube({"thick": (1.0, 2.0), "end": (2.0, 4.0)}, 3, seed=1)
    table = dk.write_variants(
        src,
        design,
        tmp_path / "runs",
        setters={"end": dk.set_end_time},
    )
    rows = table.read_text(encoding="utf-8").splitlines()
    assert rows[0] == "run,thick,end" and len(rows) == 4
    for i, row in enumerate(design.values, 1):
        d = dk.read_deck(tmp_path / "runs" / f"run_{i:03d}" / "plate.k")
        assert d.parameters["thick"].value == pytest.approx(row[0], rel=1e-6)
        assert dk.load_case(d).end_time == pytest.approx(row[1], rel=1e-6)


def test_thickness_shared_sections():
    text = PLATE.replace(
        "*SECTION_SHELL", "*PART\nsecond\n" + f10(2, 1, 7) + "\n*SECTION_SHELL", 1
    ).replace(f10("&thick", "&thick", "&thick", "&thick"), f10(1.0, 1.0, 1.0, 1.0))
    deck = dk.parse_deck(text)
    with pytest.raises(ValueError, match="also used by parts"):
        dk.set_thickness(deck, 1, 2.0)
    new = dk.set_thickness(deck, 1, 2.0, shared="copy")
    assert new == 2
    assert dk.part_card(deck, 1)["secid"] == 2 and dk.part_card(deck, 2)["secid"] == 1
    s = dk.model_summary(deck, "mm-s-t")
    assert s.part(1).thickness == 2.0
    assert not dk.check_deck(deck, unit_system="mm-s-t").failures


def test_cli(capsys, tmp_path):
    code = dk.main([str(CRASH), "--csv", str(tmp_path / "parts.csv")])
    out = capsys.readouterr().out
    assert code == 0 and "20.27 kg" in out and "tube self contact" in out
    assert (tmp_path / "parts.csv").read_text(encoding="utf-8").startswith("part,")
    assert dk.main([str(BROKEN)]) == 1


def test_time_step_with_mass_scaling():
    deck = dk.read_deck(CRASH)
    dk.set_mass_scaling(deck, -6e-7)
    ts = dk.time_steps(deck)
    assert ts.added_mass > 0
    assert ts.added_mass / ts.model_mass < 0.5
    assert not math.isnan(ts.dt)


# --------------------------------------------------------------------------
# Public decks that were judged wrongly up to 0.24.0


def _curve(cid: int, sfa: object = 1.0) -> str:
    return (f"*DEFINE_CURVE\n{f10(cid, 0, sfa, 1.0)}\n"
            f"{0.0:>20}{0.4:>20}\n{1.0:>20}{0.5:>20}\n")


def _checks(text: str) -> dict[str, dk.DeckCheck]:
    sheet = dk.check_deck(dk.parse_deck(f"*KEYWORD\n{text}*END\n"))
    return {c.name: c for c in sheet.checks}


@pytest.mark.parametrize("head", ["*DEFINE_TABLE\n", "*DEFINE_TABLE_TITLE\nrates\n",
                                  "*DEFINE_TABLE_2D\n"])
def test_a_table_is_defined_once(head):
    table = f"{head}{f10(110)}\n{0.0:>20}{111:>20}\n{5.0:>20}{112:>20}\n"
    assert _checks(table + _curve(111) + _curve(112))["Duplicate IDs"].status == "PASS"
    # a table and a curve share one ID space: a real duplicate is still found
    twice = _checks(table + _curve(111) + _curve(112) + _curve(110))
    dup = twice["Duplicate curves and tables"]
    assert dup.status == "FAIL" and "110" in dup.items[0]


def test_gaps_in_a_generated_set_are_allowed():
    mesh = (f"*NODE\n{1:>8}{0.0:>16}{0.0:>16}{0.0:>16}\n"
            f"{50:>8}{1.0:>16}{0.0:>16}{0.0:>16}\n")
    ok = _checks(mesh + f"*SET_NODE_LIST_GENERATE\n{f10(9)}\n{f10(1, 100)}\n")
    assert ok["All references"].status == "PASS"
    assert "Empty _GENERATE sets" not in ok
    empty = _checks(mesh + f"*SET_NODE_LIST_GENERATE\n{f10(9)}\n{f10(200, 300)}\n")
    assert empty["Empty _GENERATE sets"].status == "WARN"
    # a listed ID that does not exist is still an error
    listed = _checks(mesh + f"*SET_NODE_LIST\n{f10(9)}\n{f10(1, 2)}\n")
    assert listed["Missing nodes"].status == "FAIL"


@pytest.mark.parametrize("text", [
    _curve(1, "&scale"),
    f"*DEFINE_CURVE\n{f10(1)}\n{'&scale':>20}{0.4:>20}\n",
    f"*SET_SEGMENT\n{f10(1)}\n{f10('&scale', 2, 3, 4)}\n",
    f"*SET_NODE_LIST\n{f10(1)}\n{f10('&scale')}\n",
])
def test_an_undefined_parameter_is_reported_not_raised(text):
    par = _checks(text)["Parameters"]
    assert par.status == "FAIL"
    assert any("&scale is not defined" in i for i in par.items)


# --------------------------------------------------------------------------
# Solids with their nodes on more than one card

CUBE = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0),
        (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]


def _solid_deck(xyz, cards: str, option: str = "", elform: int = 1) -> str:
    grid = "".join(f"{i:>8}" + "".join(f"{float(v):>16}" for v in p) + "\n"
                   for i, p in enumerate(xyz, 1))
    return (f"*KEYWORD\n*NODE\n{grid}*ELEMENT_SOLID{option}\n{cards}"
            f"*PART\nblock\n{f10(1, 1, 1)}\n*SECTION_SOLID\n{f10(1, elform)}\n"
            f"*MAT_ELASTIC\n{f10(1, 2.0, 210.0, 0.3)}\n*END\n")


def _i8(*ids: int) -> str:
    return "".join(f"{i:>8}" for i in ids) + "\n"


@pytest.mark.parametrize("n, option", [(20, "_H20"), (27, "_H27")])
def test_second_order_hexahedra(n, option, tmp_path):
    # nodes 9 ... n: only their being used matters for the checks and the mass
    xyz = CUBE + [(0.5, 0.5, k / 100) for k in range(n - 8)]
    ids = list(range(1, n + 1))
    nodes = "".join(_i8(*ids[k:k + 10]) for k in range(0, n, 10))
    text = _solid_deck(xyz, _i8(11, 1) + nodes + _i8(12, 1) + nodes, option, 23)
    deck = dk.parse_deck(text)
    solids = dk.elements(deck)["solid"]
    assert solids.ids.tolist() == [11, 12] and solids.parts.tolist() == [1, 1]
    assert solids.nodes[0].tolist() == ids[:8]
    assert solids.mid_nodes[0] == tuple(ids[8:])
    assert not deck.notes
    checks = {c.name: c for c in dk.check_deck(deck).checks}
    assert not [c for c in checks.values() if c.status == "FAIL"]
    assert "Free nodes" not in checks or checks["Free nodes"].status == "PASS"
    assert dk.model_summary(deck).parts[0].mass == pytest.approx(2 * 2.0)
    assert dk.time_steps(deck).skipped == {"second-order element (solid)": 2}
    # an undefined edge node is found
    broken = _solid_deck(xyz[:-1], _i8(11, 1) + nodes, option, 23)
    missing = {c.name: c for c in dk.check_deck(dk.parse_deck(broken)).checks}
    assert str(n) in missing["Missing nodes"].items[0]
    # the plain mesh reader
    path = tmp_path / "mesh.k"
    path.write_text(text)
    assert read_mesh(path).elements["solid"] == {11: (1, tuple(ids)),
                                                 12: (1, tuple(ids))}


def test_h20_with_missing_nodes_is_noted():
    deck = dk.parse_deck(_solid_deck(CUBE, _i8(11, 1) + _i8(*range(1, 9)), "_H20", 23))
    assert "solid" not in dk.elements(deck)
    assert "unreadable *ELEMENT_SOLID_H20 line" in deck.notes[0]


def test_ten_node_tetrahedron(tmp_path):
    corners = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1)]
    edges = [(0, 1), (1, 2), (0, 2), (0, 3), (1, 3), (2, 3)]
    xyz = corners + [tuple((a + b) / 2 for a, b in zip(corners[i], corners[j]))
                     for i, j in edges]
    text = _solid_deck(xyz, _i8(5, 1) + _i8(*range(1, 11)), elform=16)
    deck = dk.parse_deck(text)
    part = dk.model_summary(deck).parts[0]
    assert part.mass == pytest.approx(2.0 / 6)
    assert part.cg == pytest.approx((0.25, 0.25, 0.25))
    assert not dk.check_deck(deck).failures
    path = tmp_path / "mesh.k"
    path.write_text(text)
    assert read_mesh(path).elements["solid"] == {5: (1, tuple(range(1, 11)))}


def test_solver_converted_solids():
    text = _solid_deck(CUBE, _i8(1, 1, *range(1, 9)), "_H8TOH20", 23)
    deck = dk.parse_deck(text)
    assert dk.model_summary(deck).parts[0].mass == pytest.approx(2.0)
    assert dk.time_steps(deck).skipped == {"second-order element (solid)": 1}
    assert not deck.notes


# --------------------------------------------------------------------------
# Cohesive elements (adhesive bonds) may have zero thickness


def _bond(gap: float, elform: int = 19, roflg: int = 0, width: float = 2.0) -> str:
    low = [(0, 0, 0), (width, 0, 0), (width, 3, 0), (0, 3, 0)]
    grid = "".join(f"{i:>8}" + "".join(f"{float(v):>16}" for v in p) + "\n"
                   for i, p in enumerate(low + [(x, y, gap) for x, y, _ in low], 1))
    return (f"*KEYWORD\n*NODE\n{grid}*ELEMENT_SOLID\n{_i8(7, 1, *range(1, 9))}"
            f"*PART\nadhesive\n{f10(1, 1, 1)}\n*SECTION_SOLID\n{f10(1, elform)}\n"
            f"*MAT_COHESIVE_MIXED_MODE\n{f10(1, 0.5, roflg, 1.0, 1e3, 1e3, 1.0, 1.0)}\n"
            f"{f10(1.0, 50.0, 30.0)}\n*END\n")


def _degenerate(text: str) -> dk.DeckCheck:
    sheet = dk.check_deck(dk.parse_deck(text))
    return next(c for c in sheet.checks if c.name == "Degenerate elements")


@pytest.mark.parametrize("elform", [19, 20, 21, 22, -19, -21])
def test_zero_thickness_cohesive_solids_are_allowed(elform):
    assert _degenerate(_bond(0.0, elform)).status == "PASS"
    assert not dk.check_deck(dk.parse_deck(_bond(0.0, elform))).failures


def test_other_flat_solids_and_bonds_without_area_still_fail():
    assert _degenerate(_bond(0.0, elform=1)).items == ("solid 7: zero volume",)
    no_area = _degenerate(_bond(0.0, width=0.0))
    assert no_area.items == ("solid 7: cohesive element with zero bond area",)


def test_zero_length_cohesive_shell_is_allowed():
    def text(elform: int) -> str:
        return (f"*KEYWORD\n*NODE\n{1:>8}{0.0:>16}{0.0:>16}{0.0:>16}\n"
                f"{2:>8}{1.0:>16}{0.0:>16}{0.0:>16}\n{3:>8}{1.0:>16}{0.0:>16}{0.0:>16}\n"
                f"{4:>8}{0.0:>16}{0.0:>16}{0.0:>16}\n"
                f"*ELEMENT_SHELL\n{_i8(3, 1, 1, 2, 3, 4)}*PART\nseam\n{f10(1, 1, 1)}\n"
                f"*SECTION_SHELL\n{f10(1, elform)}\n{f10(1.0, 1.0, 1.0, 1.0)}\n"
                f"*MAT_COHESIVE_ELASTIC\n{f10(1, 0.5, 0, 1.0)}\n*END\n")

    assert _degenerate(text(29)).status == "PASS"
    assert _degenerate(text(2)).status == "FAIL"


@pytest.mark.parametrize("gap, roflg, mass", [
    (0.2, 0, 0.5 * 6 * 0.2), (0.2, 1, 0.5 * 6), (0.0, 1, 0.5 * 6), (0.0, 0, 0.0)])
def test_cohesive_mass_per_volume_or_area(gap, roflg, mass):
    deck = dk.parse_deck(_bond(gap, roflg=roflg))
    part = dk.model_summary(deck).parts[0]
    assert part.mass == pytest.approx(mass)
    if mass:
        assert part.cg == pytest.approx((1.0, 1.5, gap / 2))
    assert part.material_type == "138 COHESIVE_MIXED_MODE"
    assert dk.time_steps(deck).skipped == {"cohesive element (solid)": 1}


# --------------------------------------------------------------------------
# Outputs for d3plot analyses


def _outputs(*lines):
    deck = dk.parse_deck(
        "\n".join(["*KEYWORD", "*CONTROL_TERMINATION", f10(100.0), *lines, "*END"])
    )
    return dk.output_requirements(deck, ["d3plot"], unit_system="mm-ms-kg"), deck


def _status(sheet):
    return {c.name: (c.status, c.value) for c in sheet.checks}


def test_d3plot_missing_is_added_with_its_own_interval():
    sheet, deck = _outputs()
    assert not sheet.passed
    assert "add *DATABASE_BINARY_D3PLOT" in _status(sheet)["binary_d3plot"][1]
    # Not every 0.1 ms like the histories: a 20th of the run.
    assert dk.prepare_outputs(deck, ["d3plot"], 0.1) == ["BINARY_D3PLOT every 5"]
    again = _status(dk.output_requirements(deck, ["d3plot"]))
    assert again["output times"][0] == "PASS"
    assert again["output times"][1].startswith("21 states")
    _, deck = _outputs()
    done = dk.prepare_outputs(deck, ["d3plot"], 0.1, plot_dt=2.5)
    assert done == ["BINARY_D3PLOT every 2.5"]


@pytest.mark.parametrize(
    ("card", "status", "text"),
    [
        (f10(5.0), "PASS", "21 states"),
        (f10(20.0), "WARN", "6 states"),
        (f10(0.0, 0, 0, 40), "PASS", "40 states"),
        (f10(0.0, 7), "PASS", "written"),
    ],
)
def test_d3plot_output_times(card, status, text):
    sheet, deck = _outputs("*DATABASE_BINARY_D3PLOT", card)
    found = _status(sheet)["output times"]
    assert found[0] == status and found[1].startswith(text)
    assert deck.info.unknown == ()


@pytest.mark.parametrize(
    ("strflg", "dcomp", "written", "passed"),
    [
        (0, 0, False, True),
        (1, 2, True, True),
        (10, 1, False, True),
        (11, 5, True, False),
    ],
)
def test_d3plot_contents(strflg, dcomp, written, passed):
    sheet, deck = _outputs(
        "*DATABASE_BINARY_D3PLOT", f10(5.0),
        "*DATABASE_EXTENT_BINARY", f10(0, 0, 3, strflg), f10(0, 0, 0, dcomp),
    )
    assert sheet.passed == passed
    text = _status(sheet)["strain tensors"][1]
    assert text.startswith(f"STRFLG {strflg}: " + ("written" if written else "not"))
    if not passed:
        assert "use 2" in _status(sheet)["dcomp"][1]
    assert deck.info.unknown == ()


def test_binout_only_outputs_are_fine():
    """Every analysis reads binout."""
    deck = dk.parse_deck("\n".join(["*KEYWORD", "*CONTROL_TERMINATION", f10(100.0),
                                    "*DATABASE_SWFORC", f10(0.1, 2), "*END"]))
    sheet = dk.output_requirements(deck, ["spot_welds"], unit_system="mm-ms-kg")
    assert sheet.passed
    assert "to binout only" in sheet.checks[0].value


def test_rounding_noise_in_the_summary():
    s = dk.model_summary(dk.read_deck(COLD))
    assert "centre of gravity (0, 0, 2.813)" in s.summary()
