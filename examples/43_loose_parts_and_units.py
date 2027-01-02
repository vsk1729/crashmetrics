"""Example 43: find loose parts in a deck, and convert a deck to other units.

1. Loose parts: a made-up model of a rail, a cover plate and a bracket, each
   joined with two spot welds. The bracket sits 5 mm too high, so its welds
   do not reach it, although the contact lists it.
2. Move the bracket down and look again.
3. Units: the real tube crush deck (MIT licence, see
   tests/data/lsdyna/README.md) from mm-s-t to mm-ms-kg. The mass, the time
   step and the speed stay the same.
4. A card whose unit is not known: reported, and the deck is not written,
   until its units are given.
"""

from pathlib import Path

from crashmetrics import deck as dk

data = Path(__file__).resolve().parents[1] / "tests" / "data" / "lsdyna"


def line(*values, width=10):
    return "".join(f"{v:>{width}}" for v in values) + "\n"


def model(bracket_height):
    """A rail (part 1), a cover (2) and a bracket (3) of 2 mm steel sheet,
    meshed with 10 mm shells; spot welds (part 9) as beams."""
    nodes, shells, welds = "", "", ""
    sheets = ((1, 0, 0.0, 20), (2, 0, 2.0, 8), (3, 140, bracket_height, 4))
    for part, x0, z, nx in sheets:
        for i in range(nx + 1):
            for j in range(5):
                nodes += line(1000 * part + 10 * i + j, width=8)[:-1]
                nodes += line(x0 + 10.0 * i, 10.0 * j, z, width=16)
        for i in range(nx):
            for j in range(4):
                n = 1000 * part + 10 * i + j
                shells += line(n, part, n, n + 10, n + 11, n + 1, width=8)
    for k, x in enumerate((15.0, 65.0, 145.0, 175.0)):
        for end, z in ((1, 0.0), (2, 2.0)):
            nodes += line(9000 + 10 * k + end, width=8)[:-1]
            nodes += line(x, 25.0, z, width=16)
        welds += line(9000 + k, 9, 9001 + 10 * k, 9002 + 10 * k, 1000, width=8)
    parts = "".join(
        f"*PART\n{name}\n{line(pid, sec, mat)}"
        for pid, name, sec, mat in (
            (1, "rail", 1, 1), (2, "cover", 1, 1), (3, "bracket", 1, 1),
            (9, "spot welds", 2, 2),
        )
    )
    return dk.parse_deck(
        "*KEYWORD\n*TITLE\nRail with bracket (made-up)\n" + parts
        + "*SECTION_SHELL\n" + line(1, 2) + line(2.0, 2.0, 2.0, 2.0)
        + "*SECTION_BEAM\n" + line(2, 9) + line(6.0, 6.0)
        + "*MAT_ELASTIC\n" + line(1, 7.85e-6, 210.0, 0.3)
        + "*MAT_SPOTWELD\n" + line(2, 7.85e-6, 210.0, 0.3, 0.4)
        + "*SET_PART_LIST\n" + line(5) + line(1, 2, 3)
        + "*CONTACT_SPOTWELD_ID\n" + line(1) + line(9, 5, 3, 2) + line(0.0) + line(1.0)
        + "*NODE\n" + nodes + "*ELEMENT_SHELL\n" + shells + "*ELEMENT_BEAM\n" + welds
        + "*END\n",
        "rail.k",
    )


# --- 1. A bracket that the welds do not reach -------------------------------------
print(dk.loose_parts(model(bracket_height=7.0)).summary())

# --- 2. The bracket in its place --------------------------------------------------
print()
print(dk.loose_parts(model(bracket_height=2.0)).summary())

# --- 3. A real deck in other units ------------------------------------------------
tube = data / "kagent" / "crash" / "crash.k"
result = dk.convert_units(tube, "mm-ms-kg")  # from mm-s-t, seen from the steel
print()
print(result.summary())
print(result.table())
files = result.write("tube_mm_ms_kg")
print("written:", ", ".join(f.name for f in files))
for deck in (dk.read_deck(tube), dk.read_deck(files[0])):
    card = next(deck.records("MAT_*"))
    print(f"{dk.guess_units(deck)}: RO {card['ro']:g}, E {card['e']:g}")

# --- 4. A card that is not known ----------------------------------------------------
own = dk.parse_deck(
    "*KEYWORD\n*MAT_USER_DEFINED_FOAM\n" + line(4, 5.0e-8, 0.02, 7)
    + "*DEFINE_CURVE\n" + line(7) + line(0.0, 0.0, width=20)
    + line(0.6, 0.001, width=20) + "*END\n",
    "foam.k",
)
result = dk.convert_units(own, "mm-s-t", "mm-ms-kg")
print()
print(result.summary())
try:
    result.write("foam_mm_s_t")
except ValueError as problem:
    print("not written:", str(problem)[:58], "...")
# Its units: ID, density, stress, a curve of strain (no unit) and stress
units = {"MAT_USER_DEFINED_FOAM": [". d p @.:p"]}
result = dk.convert_units(own, "mm-s-t", "mm-ms-kg", extra=units)
print(result.summary())
