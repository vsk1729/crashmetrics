"""Parts joined to nothing: small models whose answer is clear by eye."""

from __future__ import annotations

import numpy as np
import pytest

from crashmetrics import deck as dk
from crashmetrics.deck.connections import _components, _near, _triangle_distance


def f10(*values: object) -> str:
    return "".join(f"{v:>10}" for v in values) + "\n"


def f8(*values: object) -> str:
    return "".join(f"{v:>8}" for v in values) + "\n"


class Model:
    """Square plates of one 10 x 10 mm shell, 1 mm thick, and what joins
    them. Plate ``i`` has the nodes 10 i + 1 ... 10 i + 4."""

    def __init__(self) -> None:
        self.nodes: dict[int, tuple[float, float, float]] = {}
        self.cards = (
            "*MAT_ELASTIC\n"
            + f10(1, 7.85e-6, 210.0, 0.3)
            + "*MAT_RIGID\n"
            + f10(2, 7.85e-6, 210.0, 0.3)
            + f10(0.0)
            + f10(0)
            + "*MAT_SPOTWELD\n"
            + f10(3, 7.85e-6, 210.0, 0.3)
            + "*SECTION_SHELL\n"
            + f10(1, 2)
            + f10(1.0, 1.0, 1.0, 1.0)
            + "*SECTION_BEAM\n"
            + f10(2, 9)
            + f10(6.0, 6.0)
        )

    def add(self, text: str) -> Model:
        self.cards += text
        return self

    def plate(self, i: int, x=0.0, z=0.0, *, material=1, part=0, size=10.0) -> Model:
        n = [10 * i + k for k in range(1, 5)]
        at = [(x, 0, z), (x + size, 0, z), (x + size, size, z), (x, size, z)]
        self.nodes.update(zip(n, at))
        self.add("*ELEMENT_SHELL\n" + f8(i, part or i, *n))
        if not part:
            self.add(f"*PART\nplate {i}\n" + f10(i, 1, material))
        return self

    def weld(self, pid: int, *ends: tuple[float, float, float]) -> Model:
        ids = [1000 + 10 * pid + k for k in range(2)]
        self.nodes.update(zip(ids, ends))
        self.add("*ELEMENT_BEAM\n" + f8(1000 + pid, pid, *ids, 1))
        return self.add(f"*PART\nweld {pid}\n" + f10(pid, 2, 3))

    def deck(self) -> dk.Deck:
        rows = "".join(
            f"{i:>8}" + "".join(f"{c:>16}" for c in p) + "\n"
            for i, p in self.nodes.items()
        )
        return dk.parse_deck(f"*KEYWORD\n*NODE\n{rows}{self.cards}*END\n")

    def result(self) -> dk.LooseParts:
        return dk.loose_parts(self.deck())

    def groups(self) -> list[set[int]]:
        return [{p.id for p in g.parts} for g in self.result().groups]


def two(gap=5.0, **kw) -> Model:
    return Model().plate(1).plate(2, z=gap, **kw)


def node_set(sid: int, *ids: int) -> str:
    return "*SET_NODE_LIST\n" + f10(sid) + f10(*ids)


# --- What is found ---------------------------------------------------------


def test_two_plates_that_touch_nothing():
    r = two().result()
    assert [g.status for g in r.groups] == ["main", "free"]
    assert not r.passed
    g = r.free[0]
    assert g.names() == "2 plate 2"
    assert g.elements == 1
    assert g.mass == pytest.approx(100 * 7.85e-6)
    assert g.centre == (5, 5, 5)
    assert g.size == (10, 10, 0)
    assert g.node == 21
    assert r.line() == "1 group beside the main one: 1 joined to nothing"
    assert "FREE: joined to nothing: 2 plate 2" in r.summary()
    assert "| free | 2 plate 2 | 1 |" in r.table()


def test_shared_node():
    m = two()
    m.add("*ELEMENT_SHELL\n" + f8(3, 2, 11, 12, 22, 21))
    assert m.groups() == [{1, 2}]
    assert m.result().line() == "all parts hang together"


def test_piece_of_a_part():
    """Part 1 has two plates; only one of them is attached to part 2."""
    m = Model().plate(1).plate(2).plate(3, x=50.0, part=1)
    m.add(node_set(7, 11, 21) + "*CONSTRAINED_NODAL_RIGID_BODY\n" + f10(900, 0, 7))
    r = m.result()
    assert str(r.free[0].parts[0]) == "1 plate 1 (1 of its 2 elements)"
    assert r.free[0].mass == pytest.approx(100 * 7.85e-6)


def test_third_node_of_a_beam_joins_nothing():
    m = Model().plate(1)
    m.weld(50, (0, 0, 20), (0, 0, 25))  # its third node is node 1
    m.nodes[1] = (0.0, 0.0, 0.0)
    m.cards = m.cards.replace(f8(1050, 50, 1500, 1501, 1), f8(1050, 50, 1500, 1501, 11))
    assert m.groups() == [{1}, {50}]


@pytest.mark.parametrize(
    "joint",
    [
        "*CONSTRAINED_NODAL_RIGID_BODY\n" + f10(900, 0, 7),
        "*CONSTRAINED_NODE_SET\n" + f10(7, 7),
        "*CONSTRAINED_SPOTWELD\n" + f10(11, 21, 5.0, 5.0),
        "*CONSTRAINED_GENERALIZED_WELD_SPOT_ID\n" + f10(1) + f10(7) + f10(1e20),
        "*CONSTRAINED_RIVET\n" + f10(11, 21),
        "*CONSTRAINED_JOINT_SPHERICAL_ID\n" + f10(1) + f10(11, 21),
        "*CONSTRAINED_JOINT_REVOLUTE\n" + f10(12, 22, 11, 21),
        "*CONSTRAINED_INTERPOLATION\n" + f10(1, 11, 123) + f10(21, 123),
        "*CONSTRAINED_INTERPOLATION\n" + f10(1, 11, 123, 0, 1) + f10(8, 123),
        "*CONSTRAINED_SHELL_TO_SOLID\n" + f10(11, 8),
        "*CONSTRAINED_LINEAR_GLOBAL\n" + f10(1) + f10(11, 1) + f10(21, 1),
        "*ELEMENT_DISCRETE\n" + f8(5, 9, 11, 21) + "*PART\nspring\n" + f10(9, 9, 9),
    ],
)
def test_joints(joint):
    m = two().add(node_set(7, 11, 21) + node_set(8, 21, 22)).add(joint)
    assert len(m.groups()) == 1
    assert {1, 2} <= m.groups()[0]


def test_joint_between_rigid_bodies():
    """The joint's nodes belong to no element: extra nodes hold them."""
    m = Model().plate(1, material=2).plate(2, z=5.0, material=2)
    m.nodes.update({101: (0, 0, 2), 102: (0, 0, 2)})
    m.add("*CONSTRAINED_JOINT_SPHERICAL\n" + f10(101, 102))
    assert len(m.groups()) == 2
    m.add("*CONSTRAINED_EXTRA_NODES_NODE\n" + f10(1, 101) + f10(2, 102))
    assert m.groups() == [{1, 2}]


def test_rigid_bodies_merged():
    m = Model().plate(1, material=2).plate(2, z=5.0, material=2)
    assert [g.status for g in m.result().groups] == ["main", "rigid"]
    assert m.result().passed  # a rigid body of its own is listed, not blamed
    m.add("*CONSTRAINED_RIGID_BODIES\n" + f10(1, 2))
    assert m.groups() == [{1, 2}]


def test_tied_nodes_at_the_same_place():
    m = Model().plate(1).plate(2, x=10.0)
    ids = [11, 12, 13, 14, 21, 22, 23, 24]
    m.add(node_set(7, *ids))
    assert len(m.groups()) == 2
    m.add("*CONSTRAINED_TIED_NODES_FAILURE\n" + f10(7, 0.1))
    assert m.groups() == [{1, 2}]


# --- Tied contacts: near enough or not -------------------------------------


def tied(kind="TIED_SURFACE_TO_SURFACE", a=(2, 3), b=(1, 3), sst=0.0, mst=0.0) -> str:
    return (
        f"*CONTACT_{kind}_ID\n"
        + f10(77)
        + f10(a[0], b[0], a[1], b[1])
        + f10(0.0)
        + f10(1.0, 1.0, sst, mst)
    )


@pytest.mark.parametrize(
    ("gap", "sst", "mst", "groups"),
    [
        # 0.6 (1 + 1) = 1.2 mm; 5 % of the diagonal of 14.14 mm = 0.707 mm
        (1.19, 0, 0, 1),
        (1.21, 0, 0, 2),
        # Contact thicknesses of 2 mm: 2.4 mm
        (2.39, 2.0, 2.0, 1),
        (2.41, 2.0, 2.0, 2),
        # Negative: 0.6 x |-0.5 - 0.5| = 0.6 mm and no more
        (0.59, -0.5, -0.5, 1),
        (0.61, -0.5, -0.5, 2),
    ],
)
def test_tying_distance(gap, sst, mst, groups):
    m = two(gap).add(tied(sst=sst, mst=mst))
    r = m.result()
    assert len(r.groups) == groups
    assert r.ties[0].tied == (4 if groups == 1 else 0)
    if groups == 2:
        assert "0 of 4 nodes are near enough to be tied" in r.summary()


def test_distance_from_the_diagonal_of_large_segments():
    """Plates of 100 mm: 5 % of 141.4 mm = 7.07 mm."""
    for gap, groups in ((7.0, 1), (7.1, 2)):
        m = Model().plate(1, size=100.0).plate(2, z=gap, size=100.0).add(tied())
        assert len(m.groups()) == groups


def test_sliding_contact_is_no_joint():
    m = two(1.0).add("*CONTACT_AUTOMATIC_SURFACE_TO_SURFACE\n" + f10(2, 1, 3, 3))
    assert len(m.groups()) == 2
    m = two(1.0).add(tied("AUTOMATIC_SURFACE_TO_SURFACE_TIEBREAK"))
    assert len(m.groups()) == 1


def test_node_and_segment_sets():
    m = two(1.0).add(node_set(7, 21)).add(tied("TIED_NODES_TO_SURFACE", a=(7, 4)))
    assert m.groups() == [{1, 2}]
    m = two(1.0).add(
        "*SET_SEGMENT\n"
        + f10(5)
        + f10(11, 12, 13, 14)
        + "*SET_SEGMENT\n"
        + f10(6)
        + f10(21, 22, 23, 24)
        + tied(a=(6, 0), b=(5, 0))
    )
    assert m.groups() == [{1, 2}]


WELDS = "*SET_PART_LIST\n" + f10(40) + f10(1, 2)


def test_weld_between_two_sheets():
    """A 2 mm weld beam between two sheets, and one 30 mm beside them."""
    spot = tied("SPOTWELD", a=(50, 3), b=(40, 2))
    m = two(2.0).weld(50, (5, 5, 0), (5, 5, 2)).add(WELDS + spot)
    r = m.result()
    assert m.groups() == [{1, 2, 50}]
    assert r.ties == (dk.Tie("*CONTACT_SPOTWELD_ID 77", 2, 2, r.ties[0].where, True),)
    m = two(2.0).weld(50, (40, 5, 0), (40, 5, 2)).add(WELDS + spot)
    r = m.result()
    assert [g.status for g in r.groups] == ["main", "free", "weld"]
    assert "WELDS joined to nothing: 50 weld 50" in r.summary()


def test_weld_with_one_free_end_is_told_by_the_contact():
    """The upper sheet is 10 mm higher than the weld reaches."""
    spot = tied("SPOTWELD", a=(50, 3), b=(40, 2))
    r = two(12.0).weld(50, (5, 5, 0), (5, 5, 2)).add(WELDS + spot).result()
    assert r.free[0].names() == "2 plate 2"
    assert "1 of 2 nodes are near enough" in r.summary()


def test_solids_are_tied_by_their_faces():
    """Two cubes 0.5 mm apart: 5 % of the face diagonal is 0.707 mm."""
    for gap, groups in ((0.5, 1), (0.8, 2)):
        m = Model()
        for i, z in ((1, 0.0), (2, 10.0 + gap)):
            n = [10 * i + k for k in range(1, 9)]
            c = [(0, 0), (10, 0), (10, 10), (0, 10)]
            m.nodes.update(zip(n, [(x, y, z + h) for h in (0, 10) for x, y in c]))
            m.add("*ELEMENT_SOLID\n" + f8(i, i, *n) + f"*PART\ncube\n{f10(i, 9, 1)}")
        m.add("*SECTION_SOLID\n" + f10(9, 1)).add(tied())
        assert len(m.groups()) == groups


# --- Held, notes, the sheet and the command --------------------------------


def test_held_by_a_boundary_condition():
    m = two().add("*BOUNDARY_SPC_NODE\n" + f10(21, 0, 1, 1, 1))
    assert [g.status for g in m.result().groups] == ["main", "held"]
    m = two().add(node_set(7, 21) + "*BOUNDARY_SPC_SET\n" + f10(7, 0, 0, 0, 0, 1, 1, 1))
    assert m.result().groups[1].status == "free"  # only rotations
    m = two(material=2).add("*BOUNDARY_PRESCRIBED_MOTION_RIGID\n" + f10(2, 3, 0, 1))
    assert m.result().groups[1].status == "held"
    # A rigid material fixed in space (CMO 1, CON1 7)
    m = two(material=2)
    m.cards = m.cards.replace(
        f10(2, 7.85e-6, 210.0, 0.3) + f10(0.0),
        f10(2, 7.85e-6, 210.0, 0.3) + f10(1.0, 7, 7),
    )
    assert m.result().groups[1].status == "held"


def test_what_is_not_read_is_said():
    m = two().add("*CONSTRAINED_BEAM_IN_SOLID\n" + f10(1, 2))
    assert "*CONSTRAINED_BEAM_IN_SOLID" in m.result().notes[0]
    m = two().add(tied(a=(99, 0)))
    assert "missing or not read" in m.result().notes[0]
    m = two().add("*INCLUDE\nwelds.k\n")
    assert "not complete" in m.result().notes[0]


def test_ids_moved_by_an_include(tmp_path):
    """The second plate, its set and the rigid body are moved by 100."""
    a, b = Model().plate(1), Model().plate(1, z=5.0)
    b.add(node_set(7, 11) + "*CONSTRAINED_EXTRA_NODES_SET\n" + f10(5, 7))
    (tmp_path / "b.k").write_text(b.deck().text())
    a.add(f"*INCLUDE_TRANSFORM\nb.k\n{f10(*[100] * 7)}{f10(100)}{f10(1.0)}{f10(0)}")
    a.add(node_set(3, 11) + "*CONSTRAINED_EXTRA_NODES_SET\n" + f10(105, 3))
    (tmp_path / "a.k").write_text(a.deck().text())
    r = dk.loose_parts(dk.read_deck(tmp_path / "a.k"))
    assert [{p.id for p in g.parts} for g in r.groups] == [{1, 101}]


def test_deck_sheet_and_command(tmp_path, capsys):
    deck = two().deck()
    c = next(c for c in dk.check_deck(deck).checks if c.name == "Loose parts")
    assert (c.status, c.items) == ("WARN", ("2 plate 2",))
    names = [c.name for c in dk.check_deck(deck, loose=False).checks]
    assert "Loose parts" not in names
    (tmp_path / "two.k").write_text(deck.text())
    assert dk.main([str(tmp_path / "two.k"), "--loose"]) == 1
    assert "FREE: joined to nothing" in capsys.readouterr().out
    joined = two().add(node_set(7, 11, 21) + "*CONSTRAINED_NODE_SET\n" + f10(7, 7))
    (tmp_path / "one.k").write_text(joined.deck().text())
    assert dk.main([str(tmp_path / "one.k"), "--loose"]) == 0


def test_empty_deck():
    r = dk.loose_parts(dk.parse_deck("*KEYWORD\n*END\n"))
    assert (r.groups, r.passed, r.line()) == ((), True, "all parts hang together")


# --- The tools underneath --------------------------------------------------


def test_components_against_a_plain_search():
    rng = np.random.default_rng(1)
    for _ in range(20):
        n = 60
        a, b = rng.integers(0, n, (2, int(rng.integers(1, 80))))
        label = list(range(n))
        for _ in range(n):  # spread the smallest label until nothing changes
            for i, j in zip(a, b):
                label[i] = label[j] = min(label[i], label[j])
        assert _components(n, a, b).tolist() == label


def test_distance_from_a_triangle():
    t = np.array([[[0, 0, 0], [10, 0, 0], [0, 10, 0]]], dtype=float)
    for p, d in (
        ((2, 2, 3), 3),  # above the inside
        ((-3, 4, 4), 5),  # beside an edge
        ((13, 0, 4), 5),  # past a corner
        ((10, 10, 0), np.sqrt(50)),  # beyond the long side
    ):
        assert _triangle_distance(np.array([p], dtype=float), t)[0] == pytest.approx(d)


def test_near_pairs_against_every_pair():
    rng = np.random.default_rng(2)
    points = rng.uniform(0, 100, (400, 3))
    corner = rng.uniform(0, 100, (300, 1, 3))
    size = np.where(np.arange(300) < 5, 90.0, 6.0)  # a few very large ones
    faces = corner + rng.uniform(0, 1, (300, 4, 3)) * size[:, None, None]
    reach = rng.uniform(0, 2, 300)
    lo = faces.min(axis=1) - reach[:, None]
    hi = faces.max(axis=1) + reach[:, None]
    every = {
        (i, j)
        for j in range(300)
        for i in np.flatnonzero(np.all((points >= lo[j]) & (points <= hi[j]), axis=1))
    }
    p, f = _near(points, faces, reach)
    assert every <= set(zip(p.tolist(), f.tolist()))
