"""Unit conversion of whole decks: every expected value is worked out by hand."""

import math
from pathlib import Path

import numpy as np
import pytest

from crashmetrics import deck as dk
from crashmetrics.deck._dimensions import _MAT, DIMENSIONS, parse_token, rule_for
from crashmetrics.deck.cards import references

DATA = Path(__file__).parent / "data" / "lsdyna"
BALL = DATA / "kagent" / "cold_start" / "ball_drop.k"
TUBE = DATA / "kagent" / "crash" / "crash.k"


def row(*values, width=10):
    return "".join(f"{v:>{width}}" for v in values)


def fields(block, line, width=10):
    """The fields of data line ``line`` (from 0) of a block."""
    text = block.data_lines()[line][1]
    return [text[i : i + width].strip() for i in range(0, len(text), width)]


def num(block, line, position, width=10):
    return float(fields(block, line, width)[position - 1])


def convert(text, to="mm-s-t", source="mm-ms-kg", **kw):
    return dk.convert_units(
        dk.parse_deck("*KEYWORD\n" + text + "*END\n"), to, source, **kw
    )


def only(c, keyword):
    found = c.deck.find(keyword)
    assert len(found) == 1
    return found[0]


STEEL = "*MAT_PIECEWISE_LINEAR_PLASTICITY\n" + row(1, 7.85e-6, 210.0, 0.3, 0.35) + "\n"


# --- Unit systems ----------------------------------------------------------


def test_unit_factors():
    assert dk.unit_factors("mm-ms-kg") == (1, 1, 1)
    assert dk.unit_factors("mm-s-t") == (1, 1000, 1000)
    assert dk.unit_factors("CM-us-g") == (10, 1e-3, 1e-3)
    for name, factors in dk.UNIT_SYSTEMS.items():
        assert dk.unit_factors(name) == factors
    for wrong in ("mm-ms", "mm-kg-ms", "", "km-s-kg"):
        with pytest.raises(ValueError, match="length-time-mass"):
            dk.unit_factors(wrong)


def test_control_units_order_is_length_time_mass():
    deck = dk.parse_deck("*CONTROL_UNITS\nmm        ms        kg\n")
    assert dk.guess_units(deck) == "mm-ms-kg"
    # A system without tables here is still read by the converter.
    c = convert(
        "*CONTROL_UNITS\nmm        ms        g\n*CONTROL_TERMINATION\n"
        + row(5.0)
        + "\n",
        "mm-s-t",
        None,
    )
    assert c.from_system == "mm-ms-g"
    assert c.complete
    assert only(c, "CONTROL_UNITS").lines[1].split() == ["mm", "sec", "mtrc_ton"]
    assert dk.guess_units(c.deck) == "mm-s-t"


def test_unknown_source_system():
    with pytest.raises(ValueError, match="from_system"):
        convert("*CONTROL_TERMINATION\n" + row(5.0) + "\n", "mm-s-t", None)
    c = convert(STEEL, "m-s-kg", "mm-s-t")
    assert "looks like mm-ms-kg, but mm-s-t was given" in " ".join(c.notes)


# --- Materials -------------------------------------------------------------


def test_steel_card_by_hand():
    """kg/mm3 -> t/mm3: /1000; GPa -> MPa: x1000; C in 1/ms -> 1/s: x1000."""
    text = (
        "*MAT_PIECEWISE_LINEAR_PLASTICITY_TITLE\nsteel, 2 mm\n"
        + row(1, 7.85e-6, 210.0, 0.3, 0.35, 1.5, 0.25, 1e-4)
        + "\n"
        + row(0.04, 5.0, 0, 0, 1.0)
        + "\n"
        + row(0.0, 0.1, 0.2)
        + "\n"
        + row(0.35, 0.4, 0.45)
        + "\n"
    )
    b = only(convert(text), "MAT_*")
    assert b.lines[1] == "steel, 2 mm"
    assert num(b, 1, 2) == pytest.approx(7.85e-9, rel=1e-12)
    assert [num(b, 1, i) for i in (3, 4, 5, 6, 7, 8)] == [
        *(210_000, 0.3, 350, 1500, 0.25),
        1e-7,
    ]
    assert [num(b, 2, i) for i in (1, 2, 5)] == [40, 5, 1]
    assert [float(x) for x in fields(b, 3)] == [0, 0.1, 0.2]
    assert [float(x) for x in fields(b, 4)] == [350, 400, 450]


def test_negative_values_can_mean_something_else():
    # *MAT_100: SIGY below 0 is a curve; *DAMPING_PART_STIFFNESS: COEF below 0
    # is a time.
    text = (
        "*MAT_SPOTWELD\n"
        + row(1, 7.85e-6, 210.0, 0.3, -7, 1.0)
        + "\n"
        + row(0.2, 5.0, 4.0, 4.0, 10.0)
        + "\n*DEFINE_CURVE\n"
        + row(7)
        + "\n"
        + row(0.0, 0.4, width=20)
        + "\n*DAMPING_PART_STIFFNESS\n"
        + row(1, -0.002)
        + "\n"
        + row(2, 0.1)
        + "\n"
    )
    c = convert(text)
    b = only(c, "MAT_SPOTWELD")
    assert fields(b, 0)[4] == "-7"
    # kN -> N and kN mm -> N mm: x1000
    assert [num(b, 1, i) for i in (1, 2, 3, 5)] == [0.2, 5000, 4000, 10_000]
    assert num(only(c, "DEFINE_CURVE"), 1, 2, 20) == 400
    d = only(c, "DAMPING*")
    assert num(d, 0, 2) == -2e-6
    assert num(d, 1, 2) == 0.1


def test_values_whose_meaning_depends_on_their_size():
    # SIGY of *MAT_018 up to 0.02 is a strain: not touched, but reported.
    card = "*MAT_POWER_LAW_PLASTICITY\n" + row(1, 7.85e-6, 210.0, 0.3, 0.6, 0.2) + "\n"
    assert convert(card + row(0.3) + "\n").complete
    c = convert(card + row(0.01) + "\n")
    assert "field 1" in c.issues[0].reason


def test_cohesive_density_per_area():
    """*MAT_138 with ROFLG 1: RO in kg/mm2 -> t/mm2, /1000; to m-s-kg x1e6."""
    card = "*MAT_COHESIVE_MIXED_MODE\n{}\n" + row(1.0, 0.03, 0.04, 0.01, 0.02) + "\n"
    first = card.format(row(1, 1.2e-6, 1, 1.0, 2.0, 2.0, 0.001, 0.002))
    b = only(convert(first, "m-s-kg"), "MAT*")
    assert num(b, 0, 2) == pytest.approx(1.2)  # kg/m2
    assert num(b, 0, 5) == pytest.approx(2e12)  # 2 GPa/mm = 2e9 Pa / 1e-3 m
    assert num(b, 0, 7) == pytest.approx(1000)  # kN/mm = 1e6 N/m
    assert num(b, 1, 2) == pytest.approx(3e7)
    assert num(b, 1, 4) == pytest.approx(1e-5)
    first = card.format(row(1, 1.2e-6, 0, 1.0, 2.0, 2.0, 0.001, 0.002))
    assert num(only(convert(first, "m-s-kg"), "MAT*"), 0, 2) == pytest.approx(1200)


def test_torsional_spring_uses_its_section():
    """10 kN/mm -> 10000 N/mm; 10 kN mm/rad -> 10000 N mm/rad; in m-s-kg
    the first is 1e7 N/m and the second 10 N m/rad."""
    text = "".join(
        f"*PART\np\n{row(i, i, i)}\n*SECTION_DISCRETE\n{row(i, i - 1)}\n"
        f"*MAT_SPRING_ELASTIC\n{row(i, 10.0)}\n"
        for i in (1, 2)
    )
    c = convert(text, "m-s-kg")
    a, b = c.deck.find("MAT_SPRING_ELASTIC")
    assert num(a, 0, 2) == pytest.approx(1e7)
    assert num(b, 0, 2) == pytest.approx(10)


def test_rate_constant_left_blank_is_reported():
    card = "*MAT_SIMPLIFIED_JOHNSON_COOK\n" + row(1, 7.85e-6, 210.0, 0.3) + "\n"
    c = convert(card + row(0.3, 0.5, 0.2, 0.01) + "\n")
    assert "field 8 is blank" in c.issues[0].reason
    c = convert(card + row(0.3, 0.5, 0.2, 0.01, 0, 0, 0, 0.0) + "\n")
    assert "default has a unit" in c.issues[0].reason
    c = convert(card + row(0.3, 0.5, 0.2, 0.01, 0, 0, 0, 0.001) + "\n")
    assert c.complete
    assert num(only(c, "MAT*"), 1, 8) == 1


# --- Curves and tables -----------------------------------------------------


def curve(cid, *points, head=""):
    lines = "".join(row(x, y, width=20) + "\n" for x, y in points)
    return f"*DEFINE_CURVE\n{row(cid)}{head}\n{lines}"


MOTION = "*BOUNDARY_PRESCRIBED_MOTION_RIGID\n"


def points(block):
    return [[float(t[:20]), float(t[20:40])] for _, t in block.data_lines()[1:]]


@pytest.mark.parametrize(
    ("vad", "dof", "y"),
    [
        (0, 1, 5000.0),  # mm/ms -> mm/s
        (1, 1, 5e6),  # mm/ms2 -> mm/s2
        (2, 1, 5.0),  # mm
        (0, 5, 5000.0),  # rad/ms -> rad/s
        (1, 5, 5e6),
        (2, 5, 5.0),
    ],
)
def test_motion_curve_depends_on_its_flag(vad, dof, y):
    c = convert(MOTION + row(1, dof, vad, 9, 1.0) + "\n" + curve(9, (0, 0), (10, 5)))
    assert points(only(c, "DEFINE_CURVE")) == [[0, 0], [0.01, y]]
    assert c.complete


def test_offsets_follow_their_axis_and_the_reader_agrees():
    # Ordinate = SFO (value + OFFO), abscissa = SFA (value + OFFA).
    text = curve(9, (0, 0), (10, 5), head=row(0, 2.0, 3.0, 1.0, 0.5))
    before = dk.curves(dk.parse_deck(text))[9]
    assert before.x.tolist() == [2, 22]
    assert before.y.tolist() == [1.5, 16.5]
    c = convert(MOTION + row(1, 1, 0, 9) + "\n" + text)
    after = dk.curves(c.deck)[9]
    np.testing.assert_allclose(after.x, before.x / 1000)
    np.testing.assert_allclose(after.y, before.y * 1000)


def test_curve_used_for_two_quantities_is_copied():
    text = (
        MOTION
        + row(1, 1, 0, 9)
        + "\n"
        + row(1, 2, 2, 9)
        + "\n"
        + row(1, 3, 0, 9)
        + "\n"
        + curve(9, (0, 1), (10, 1))
    )
    c = convert(text)
    assert c.complete
    b = only(c, "BOUNDARY*")
    assert [fields(b, i)[3] for i in range(3)] == ["9", "10", "9"]
    a = {k: v.y.tolist() for k, v in dk.curves(c.deck).items()}
    assert a == {9: [1000, 1000], 10: [1, 1]}
    assert "now uses its copy 10" in " ".join(c.notes)


TABLE_MAT = (
    "*MAT_PIECEWISE_LINEAR_PLASTICITY\n"
    + row(1, 7.85e-6, 210.0, 0.3)
    + "\n"
    + row(0.0, 0.0, 50)
    + "\n"
)


def rates(deck, tid=50):
    """{ln rate or rate: curve values} of a table, as the solver reads it."""
    b = next(b for b in deck.find("DEFINE_TABLE*") if int(fields(b, 0)[0]) == tid)
    values = [float(t[:20]) for _, t in b.data_lines()[1:]]
    if "_2D" in b.keyword:
        ids = [int(t[20:40]) for _, t in b.data_lines()[1:]]
    else:
        order = [int(fields(x, 0)[0]) for x in deck.find("DEFINE_CURVE")]
        at = deck.blocks.index(b)
        after = [x for x in deck.blocks[at + 1 :] if x.keyword == "DEFINE_CURVE"]
        ids = [int(fields(x, 0)[0]) for x in after[: len(values)]]
        assert set(ids) <= set(order)
    cs = dk.curves(deck)
    return [(v, cs[i].y.tolist()) for v, i in zip(values, ids)]


def table(kind, *values):
    ids = range(51, 51 + len(values))
    rows = "".join(
        f"{v:>20}{i if kind == '_2D' else '':>20}".rstrip() + "\n"
        for v, i in zip(values, ids)
    )
    return f"*DEFINE_TABLE{kind}\n{row(50)}\n{rows}" + "".join(
        curve(i, (0, 0.1 * n), (1, 0.2 * n)) for n, i in enumerate(ids, 3)
    )


@pytest.mark.parametrize("kind", ["", "_2D"])
def test_rate_table(kind):
    c = convert(TABLE_MAT + table(kind, 0.001, 0.1, 1.0))
    assert c.complete
    got = rates(c.deck)
    assert [r for r, _ in got] == [1, 100, 1000]
    np.testing.assert_allclose(
        [y for _, y in got], [[300, 600], [400, 800], [500, 1000]]
    )


@pytest.mark.parametrize("kind", ["", "_2D"])
def test_logarithmic_rates_keep_a_negative_first_value(kind):
    """ln of 0.001, 0.1 and 1 per ms. Per second they are 1, 100, 1000, with
    ln 0, 4.605, 6.908: a first value of 0 would be read as plain rates."""
    logs = [round(math.log(r), 9) for r in (0.001, 0.1, 1.0)]
    c = convert(TABLE_MAT + table(kind, *logs))
    assert c.complete
    got = rates(c.deck)
    np.testing.assert_allclose(
        [r for r, _ in got], [-1, 0, math.log(100), math.log(1000)], atol=2e-9
    )
    # The added rate has the slowest curve, so nothing changes below it.
    assert got[0][1] == got[1][1]
    np.testing.assert_allclose(got[1][1], [300, 600])
    assert "a rate was added in front" in " ".join(c.notes)
    # Back again, the logarithms stay negative without another rate.
    back = dk.convert_units(c.deck, "mm-ms-kg", "mm-s-t")
    np.testing.assert_allclose([r for r, _ in rates(back.deck)][1:], logs, atol=1e-8)


def test_table_where_a_curve_belongs_and_functions():
    c = convert(MOTION + row(1, 1, 0, 50) + "\n" + table("", 0.0, 1.0))
    assert "used where a curve is expected" in c.issues[0].reason
    c = convert(
        MOTION
        + row(1, 1, 0, 9)
        + "\n*DEFINE_CURVE_FUNCTION\n"
        + row(9)
        + "\nSIN(TIME)\n"
    )
    assert "function" in c.issues[0].reason


# --- Parameters ------------------------------------------------------------


def test_parameters_and_expressions():
    text = (
        "*PARAMETER\n"
        + row("R tend", 120.0, "R v", 15.0, "I n", 4, "R half", 0.5)
        + "\n*PARAMETER_EXPRESSION\n"
        + f"{'R dt':<10}tend/200\n{'R v2':<10}half*v+1\n"
        + "*CONTROL_TERMINATION\n"
        + row("&tend", "&n")
        + "\n*DATABASE_GLSTAT\n"
        + row("&dt")
        + "\n*INITIAL_VELOCITY_GENERATION\n"
        + row(1, 2, 0.0, "&v", "-&v2")
        + "\n"
        + row(0.0)
        + "\n"
    )
    c = convert(text)
    assert c.complete
    p = {k: v.value for k, v in c.deck.parameters.items()}
    assert p["tend"] == pytest.approx(0.12)
    assert p["v"] == pytest.approx(15_000)
    assert p["n"] == 4
    assert p["half"] == 0.5
    assert p["dt"] == pytest.approx(0.6e-3)  # 0.6 ms
    assert p["v2"] == pytest.approx(8500)  # 8.5 mm/ms
    r = next(c.deck.records("INITIAL_VELOCITY*"))
    assert r["vy"] == pytest.approx(-8500)


def test_parameter_with_two_units_is_reported():
    text = (
        "*PARAMETER\n"
        + row("R a", 2.0)
        + "\n*CONTROL_TERMINATION\n"
        + row("&a")
        + "\n*SECTION_SHELL\n"
        + row(1, 2)
        + "\n"
        + row("&a", "&a", "&a", "&a")
        + "\n"
    )
    c = convert(text)
    assert "parameter a is used with different units" in str(c.issues[0])
    with pytest.raises(ValueError, match="not converted"):
        c.write("unused")
    # A parameter that is 0 fits every unit.
    assert convert(text.replace("2.0", "0.0")).complete


def test_integer_parameter():
    text = (
        "*PARAMETER\n" + row("I t", 120) + "\n*CONTROL_TERMINATION\n" + row("&t") + "\n"
    )
    assert "make it real" in convert(text).issues[0].reason
    c = convert(text, "mm-ms-kg", "mm-s-t")
    assert c.deck.parameters["t"].value == 120_000


# --- Mesh, contacts, walls and other cards ---------------------------------


NODE_LINE = (
    "*NODE\n" + row(1, width=8) + row(10.0, -2.5, 0.0, width=16) + "{:>8}{:>8}\n"
)


def test_nodes_in_every_format():
    for text in (
        NODE_LINE.format(0, 0),
        "*NODE\n1,10.0,-2.5,0.0\n",
        "*NODE %\n         1            10.0            -2.5             0.0\n",
        "*NODE +\n" + row(1, 10.0, -2.5, 0.0, width=20) + "\n",
        # 10-character IDs in the 8-character format: read, so converted too.
        "*NODE\n         1   1.0000000e+01  -2.5000000e+00   0.0000000e+00\n",
    ):
        c = convert(text, "m-s-kg")
        n = dk.nodes(c.deck)
        assert n.ids.tolist() == [1]
        np.testing.assert_allclose(n.xyz, [[0.01, -0.0025, 0]])
    c = convert(
        NODE_LINE.format(3, 7),
        "m-s-kg",
    )
    assert only(c, "NODE").lines[1].split()[-2:] == ["3", "7"]


def test_contact_cards():
    text = (
        "*CONTACT_AUTOMATIC_SINGLE_SURFACE_MPP_ID\n"
        + row(5)
        + "all, parts\n"
        + row(0, 200)
        + "\n"
        + "&"
        + row(0)[1:]
        + "\n"
        + row(0, 0, 5)
        + "\n"
        + row(0.2, 0.1, 2.0, 0.3, 20.0, 0, 5.0, 100.0)
        + "\n"
        + row(1.0, 1.0, 1.5, -2.0)
        + "\n"
        + row(2, 0.1, 8, 1.025)
        + "\n"
        + row(0.4, 0, 0, 0, 0, 0, 1.5, 3.0)
        + "\n"
    )
    b = only(convert(text + curve(8, (10, 1), (20, 0)), "m-s-kg"), "CONTACT*")
    assert [num(b, 4, i) for i in range(1, 9)] == [
        # DC: ms/mm = s/m; VC: GPa -> Pa; birth and death: ms -> s
        *(0.2, 0.1, 2.0, 3e8, 20.0, 0, 0.005, 0.1),
    ]
    assert [num(b, 5, i) for i in (1, 2, 3, 4)] == [1, 1, 0.0015, -0.002]
    assert [num(b, 7, i) for i in (1, 7, 8)] == [0.4, 0.0015, 3e9]


def test_wall_mass_elements_and_loads():
    text = (
        "*RIGIDWALL_PLANAR_MOVING_ID\n"
        + row(1)
        + "barrier\n"
        + row(0, 0, 0, 1.0, 0.0, 50.0)
        + "\n"
        + row(-10.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.3)
        + "\n"
        + row(1500.0, 15.0)
        + "\n*ELEMENT_MASS\n"
        + f"{1:>8}{7:>8}{2.5:>16}{0:>8}\n"
        + "*LOAD_BODY_Z\n"
        + row(3, 0.00981)
        + "\n"
        + curve(3, (0, 1), (100, 1))
    )
    c = convert(text)
    b = only(c, "RIGIDWALL*")
    assert num(b, 1, 6) == 0.05
    assert [num(b, 3, i) for i in (1, 2)] == [1.5, 15_000]
    assert dk.mass_elements(c.deck)[0].mass == 0.0025
    # Gravity: the scale factor keeps its value, the curve gets the unit.
    assert num(only(c, "LOAD_BODY_Z"), 0, 2) == 0.00981
    assert dk.curves(c.deck)[3].y.tolist() == [1e6, 1e6]


def test_part_inertia_and_transformation():
    text = (
        "*PART_INERTIA\nblock, heavy\n"
        + row(1, 1, 1)
        + "\n"
        + row(10.0, 0.0, 0.0, 5.0, 1)
        + "\n"
        + row(100.0, 0.0, 0.0, 200.0, 0.0, 300.0)
        + "\n"
        + row(1.0, 0.0, 0.0, 0.5)
        + "\n"
        + row(1000.0)
        + "\n*DEFINE_TRANSFORMATION\n"
        + row(9)
        + "\n"
        + row("TRANSL", 50.0, 0.0, 20.0)
        + "\n"
        + row("ROTATE", 0.0, 0.0, 1.0, 100.0, 0.0, 0.0, 90.0)
        + "\n"
        + row("SCALE", 2.0, 2.0, 2.0)
        + "\n"
    )
    c = convert(text, "m-s-kg")
    b = only(c, "PART_INERTIA")
    assert [num(b, 2, i) for i in (1, 4, 5)] == [0.01, 5, 1]
    assert num(b, 3, 1) == pytest.approx(1e-4)  # kg mm2 -> kg m2
    assert [num(b, 4, i) for i in (1, 4)] == [1, 500]  # mm/ms = m/s, 1/ms -> 1/s
    assert num(b, 5, 1) == 1
    t = only(c, "DEFINE_TRANSFORMATION")
    assert [num(t, 1, i) for i in (2, 4)] == [0.05, 0.02]
    assert [num(t, 2, i) for i in (4, 5, 8)] == [1, 0.1, 90]
    assert num(t, 3, 2) == 2


def test_initial_stresses():
    small = "*INITIAL_STRESS_SHELL\n" + row(1, 1, 2, 0, 0, 0) + "\n"
    small += 2 * (row(-0.5, 0.1, 0.2, 0.0, 0.0, 0.0, 0.0, 0.03) + "\n")
    b = only(convert(small), "INITIAL*")
    assert [num(b, 2, i) for i in (1, 2, 3, 8)] == [-0.5, 100, 200, 0.03]
    large = "*INITIAL_STRESS_SOLID\n" + row(1, 1, 0, 1) + "\n"
    large += row(0.1, 0.2, 0.3, 0.0, 0.0, width=16) + "\n" + row(0.4, 0.05, width=16)
    b = only(convert(large + "\n"), "INITIAL*")
    assert [num(b, 1, i, 16) for i in (1, 2, 3)] == [100, 200, 300]
    assert [num(b, 2, i, 16) for i in (1, 2)] == [400, 0.05]
    history = "*INITIAL_STRESS_SOLID\n" + row(1, 1, 2, 0) + "\n"
    history += row(0.1) + "\n" + row(7.0, 0.0) + "\n"
    assert "field 1 (7.0)" in convert(history).issues[0].reason


# --- Nothing is guessed ----------------------------------------------------


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("*MAT_USER_DEFINED_MATERIAL_MODELS\n" + row(1, 1.0) + "\n", "not known here"),
        ("*MAT_PIECEWISE_LINEAR_PLASTICITY_STOCHASTIC\n" + row(1) + "\n", "not known"),
        (STEEL + 4 * (row(0.0) + "\n") + row(1.0) + "\n", "cards after the known ones"),
        (
            "*CONTROL_TERMINATION\n" + row(1.0, 0, 0, 0, 0, 0, 0, 3.0) + "\n",
            "after field",
        ),
        ("*MAT_ELASTIC\n         1  7.85E-6     2.1E+02       0.3\n", "columns"),
        ("*SET_NODE_LIST\n" + row(1, 0.3) + "\n" + row(5) + "\n", "DA1 to DA4"),
        ("*SECTION_BEAM\n" + row(1, 20) + "\n" + row(5.0) + "\n", "field 1 (5.0)"),
        ("*INCLUDE\nmissing.k\n", "not found"),
    ],
)
def test_what_is_not_known_is_reported(text, said, tmp_path):
    c = convert(text)
    assert not c.complete
    assert said in str(c.issues[0])
    assert "NOT COMPLETE, do not run it" in c.summary()
    with pytest.raises(ValueError, match="not converted"):
        c.write(tmp_path / "out")
    assert not (tmp_path / "out").exists()
    c.write(tmp_path / "out", incomplete=True)
    assert "$ NOT COMPLETE, DO NOT RUN" in (tmp_path / "out" / "deck.k").read_text()


def test_units_given_for_an_unknown_keyword():
    text = "*MAT_USER_DEFINED\n" + row(1, 7.85e-6, 0.5) + "\n" + row(4, 2.0) + "\n"
    text += curve(4, (0, 0.3))
    c = convert(text, extra={"*MAT_USER_DEFINED": [". d p", "@.:p l"]})
    assert c.complete
    b = only(c, "MAT*")
    assert num(b, 0, 3) == 500
    assert dk.curves(c.deck)[4].y.tolist() == [300]
    with pytest.raises(ValueError, match="unknown dimension"):
        convert(text, extra={"MAT_USER_DEFINED": [". zz"]})


def test_the_original_is_not_changed():
    deck = dk.read_deck(BALL)
    text = deck.text()
    before = dk.model_summary(deck)
    c = dk.convert_units(deck, "mm-ms-kg")
    assert deck.text() == text
    assert dk.model_summary(deck) == before
    assert not any(b.modified for b in deck.blocks)
    assert c.deck.text() != text


# --- Real decks ------------------------------------------------------------


@pytest.mark.parametrize("path", [BALL, TUBE])
@pytest.mark.parametrize("system", ["mm-ms-kg", "m-s-kg", "cm-us-g", "in-s-slinch"])
def test_real_deck_keeps_its_physics_and_comes_back(path, system):
    deck = dk.read_deck(path)
    c = dk.convert_units(deck, system)
    assert c.complete, c.summary()
    assert c.from_system == "mm-s-t"
    for name, a, b in c.checks:
        assert b == pytest.approx(a, rel=1e-4, abs=1e-6), name
    back = dk.convert_units(c.deck, "mm-s-t", system)
    assert back.complete
    for name in ("MAT_*", "SECTION_*", "CONTROL_*", "CONTACT_*", "INITIAL_*"):
        for a, b in zip(deck.find(name), back.deck.find(name), strict=True):
            for (_, x), (_, y) in zip(a.data_lines(), b.data_lines(), strict=True):
                for at in range(0, 80, 10):
                    u, v = x[at : at + 10].strip(), y[at : at + 10].strip()
                    try:
                        want = float(u)
                    except ValueError:
                        assert u == v
                        continue
                    assert float(v) == pytest.approx(want, rel=2e-4), (x, y)


def test_same_result_as_the_material_converter():
    from crashmetrics.materials import read_keyword

    c = dk.convert_units(dk.read_deck(TUBE), "mm-ms-kg")
    new, old = read_keyword(c.deck.text()), read_keyword(TUBE)
    for mid in old.materials:
        a, b = old.material(mid), new.material(mid)
        assert b.density == pytest.approx(a.density)
        assert b.modulus == pytest.approx(a.modulus)
        strain = np.linspace(0, 0.3, 7)
        np.testing.assert_allclose(b.stress(strain), a.stress(strain), rtol=1e-6)


# --- Files -----------------------------------------------------------------


def test_include_files(tmp_path):
    model, lib = tmp_path / "model", tmp_path / "library"
    (model / "sub").mkdir(parents=True)
    lib.mkdir()
    (lib / "steel.k").write_text("*KEYWORD\n" + STEEL + "*END\n")
    (model / "sub" / "mesh.k").write_text("*NODE\n1,10.0,0.0,0.0\n")
    (model / "main.k").write_text(
        f"*KEYWORD\n*INCLUDE\nsub/mesh.k\n{lib / 'steel.k'}\n"
        f"*INCLUDE_PATH\n{model / 'sub'}\n*CONTROL_TERMINATION\n{row(100.0)}\n*END\n"
    )
    c = dk.convert_units(model / "main.k", "m-s-kg", "mm-ms-kg")
    with pytest.raises(ValueError, match="folder of the original"):
        c.write(model)
    out = tmp_path / "si"
    files = c.write(out)
    assert sorted(f.relative_to(out).as_posix() for f in files) == [
        *("external/steel.k", "main.k", "sub/mesh.k"),
    ]
    new = dk.read_deck(out / "main.k", within=[out])
    assert len(new.files) == 3
    assert dk.nodes(new).xyz[0, 0] == 0.01
    assert next(new.records("MAT_*"))["ro"] == 7850
    # The originals are as they were.
    assert "1,10.0" in (model / "sub" / "mesh.k").read_text()
    assert "7.85e-06" in (lib / "steel.k").read_text()
    assert (
        (out / "main.k")
        .read_text()
        .splitlines()[1]
        .startswith("$ Units converted from mm-ms-kg to m-s-kg")
    )


def test_include_transform_keeps_its_factors(tmp_path):
    """An include in metres with FCTLEN 1000: its nodes are converted by the
    same factor, so the model is the same."""
    (tmp_path / "part.k").write_text("*NODE\n1,0.01,0.0,0.0\n*END\n")
    (tmp_path / "main.k").write_text(
        "*KEYWORD\n*INCLUDE_TRANSFORM\npart.k\n"
        + row(100)
        + "\n"
        + row(0)
        + "\n"
        + row(1.0, 1.0, 1000.0)
        + "\n"
        + row(1)
        + "\n*DEFINE_TRANSFORMATION\n"
        + row(1)
        + "\n"
        + row("TRANSL", 5.0)
        + "\n*END\n"
    )
    deck = dk.read_deck(tmp_path / "main.k")
    assert dk.nodes(deck).xyz[0, 0] == 15
    c = dk.convert_units(deck, "m-s-kg", "mm-ms-kg")
    assert dk.nodes(c.deck).xyz[0, 0] == pytest.approx(0.015)


# --- The table of units ----------------------------------------------------


def test_every_token_of_the_table_is_valid():
    from crashmetrics.deck import _dimensions as dims

    tables = [dims._MAT, dims._MAT_ADD, dims._THERMAL, dims._SECTIONS, dims._CONTROL]
    tables += [dims._BINARY, dims._DEFINE, dims._DAMPING, dims._ELEMENTS, dims._EOS]
    n = 0
    for t in tables:
        for rule in t.values():
            for c in [*rule.cards, rule.rows]:
                if isinstance(c, str) and c != "*":
                    for token in c.split():
                        parse_token(token)
                        n += 1
    assert n > 1000
    assert all(len(v) == 3 for v in DIMENSIONS.values())


def test_every_curve_field_of_the_deck_reader_has_a_unit():
    """A field that refers to a curve must say what the curve measures."""
    from crashmetrics.deck.cards import spec_for
    from crashmetrics.deck.convert import _tokens

    names = ["MAT_024", "MAT_123", "LOAD_BODY_X", "CONTROL_TIMESTEP"]
    names += ["DATABASE_GLSTAT", "DATABASE_BINARY_D3PLOT"]
    for name in names:
        sp = spec_for(name)[0]
        rule = rule_for(name)[0]
        for number, c in enumerate(sp.cards):
            tokens = _tokens(rule.cards[number])
            for i, f in enumerate(c.fields):
                if f.ref == "curve":
                    assert tokens[i].kind == "@", (name, f.name)
        assert list(references(sp))


def test_materials_by_number_and_name_are_the_same():
    assert rule_for("MAT_024")[0] is rule_for("MAT_PIECEWISE_LINEAR_PLASTICITY")[0]
    assert rule_for("MAT_024_TITLE") == (_MAT["024"], True)
    assert rule_for("MAT_24")[0] is None
    assert rule_for("MAT_SPOTWELD_DAMAGE-FAILURE")[0] is None


# --- Command ---------------------------------------------------------------


def test_command(tmp_path, capsys):
    out = tmp_path / "ms"
    assert dk.main([str(TUBE), "--convert", "mm-ms-kg", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "mm-s-t to mm-ms-kg: COMPLETE" in text
    assert dk.guess_units(dk.read_deck(out / "crash.k")) == "mm-ms-kg"
    bad = tmp_path / "bad.k"
    bad.write_text("*KEYWORD\n*MAT_USER\n" + row(1, 2.0) + "\n*END\n")
    args = [str(bad), "--convert", "mm-s-t", "--units", "mm-ms-kg", "--out"]
    assert dk.main([*args, str(tmp_path / "x")]) == 1
    assert "Not written" in capsys.readouterr().out
    assert dk.main([*args, str(tmp_path / "x"), "--incomplete"]) == 1
    assert (tmp_path / "x" / "bad.k").exists()
    for wrong in (["--out", "x"], ["--convert", "nonsense"], ["--units", "feet"]):
        with pytest.raises(SystemExit):
            dk.main([str(TUBE), *wrong])
