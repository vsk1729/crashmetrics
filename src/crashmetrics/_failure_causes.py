"""What the known messages of LS-DYNA mean and what to check.

Numbers and texts are those seen in public logs and support pages (listed in
docs/protocol-notes.md); the explanations are our own words.
"""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class Rule:
    """One known cause: the messages that show it, and the advice."""

    name: str
    numbers: frozenset[int]
    pattern: re.Pattern[str] | None
    title: str
    why: str
    checks: tuple[str, ...]


def _rule(
    name: str,
    numbers: tuple[int, ...],
    pattern: str,
    title: str,
    why: str,
    *checks: str,
) -> Rule:
    compiled = re.compile(pattern, re.IGNORECASE) if pattern else None
    return Rule(name, frozenset(numbers), compiled, title, why, checks)


SUMMARY = frozenset({10133, 20018, 30006})
"""Errors that only count the errors before them."""

RULES = (
    _rule(
        "negative_volume",
        (40509,),
        r"negative volume",
        "Negative volume in solid elements",
        "A solid element was squashed or twisted until it turned inside out.",
        "Look at the last d3plot states around these elements: what squashes them, "
        "a contact, a load, or a part that is too soft?",
        "Foam and rubber: make the stress-strain curve rise steeply at high strain, "
        "and cover the strain that is reached.",
        "Foam between stiff parts: try *CONTACT_INTERIOR.",
        "Lower TSSFAC in *CONTROL_TIMESTEP, for example from 0.9 to 0.67.",
        "Only if these elements may be lost: ERODE = 1 in *CONTROL_TIMESTEP with "
        "DTMIN in *CONTROL_TERMINATION deletes them instead of stopping.",
    ),
    _rule(
        "sound_speed",
        (40510,),
        r"complex sound speed",
        "The material of an element became unstable (complex sound speed)",
        "The stiffness that the material model or equation of state gives for the "
        "state of this element is not physical.",
        "Check the material and *EOS of the part: units, signs, bulk modulus.",
        "Check how far the element is deformed: the curves may end before that.",
        "Repeat with the double precision version: if it then runs, rounding was "
        "the trouble.",
    ),
    _rule(
        "out_of_range",
        (40500,),
        r"out-of-range (?:velocit|force|moment)|\bNaN",
        "Nodes flew away (out-of-range velocities or forces)",
        "The calculation became unstable: forces grew from step to step until they "
        "were no numbers any more. The nodes named are where it was noticed, often "
        "not where it began.",
        "Set ISNAN = 1 in *CONTROL_SOLUTION and run again: LS-DYNA then stops at the "
        "first bad nodes.",
        "Check the material data of the parts at these nodes: units, density, "
        "Young's modulus, curves.",
        "Check the contacts there: initial penetration, very thin shells, the same "
        "parts in two contacts.",
        "Lower TSSFAC in *CONTROL_TIMESTEP (0.9 to 0.67), and try double precision.",
    ),
    _rule(
        "mass_increase",
        (),
        r"termination due to mass increase",
        "Too much mass was added by mass scaling",
        "Mass scaling (DT2MS) added more mass than ENDMAS in *CONTROL_TERMINATION "
        "allows. Elements that collapse during the crash need more and more mass.",
        "Find the part that gains the mass (matsum), and look at its small or "
        "crushed elements.",
        "Mesh that part coarser, let its elements fail, or use a smaller DT2MS.",
        "Raise ENDMAS only if the added mass is acceptable.",
    ),
    _rule(
        "energy_ratio",
        (),
        r"termination due to .*energy",
        "The energy balance left the allowed range",
        "The energy ratio changed more than ENDENG in *CONTROL_TERMINATION allows.",
        "Find the part or contact with the jump in energy (matsum, sleout).",
        "Look for negative contact energy and hourglass energy before the stop.",
    ),
    _rule(
        "time_step_limit",
        (40041,),
        r"minimum (?:time )?step|time step .*(?:below|small)",
        "The time step fell to its limit",
        "An element became so small or stiff that the time step reached DTMIN "
        "times the first time step (*CONTROL_TERMINATION).",
        "Find the element that controls the time step (glstat names it) and see why "
        "it collapses.",
        "Let the material fail, or delete such elements with ERODE = 1 in "
        "*CONTROL_TIMESTEP.",
    ),
    _rule(
        "no_equilibrium",
        (60004,),
        r"failed to find equilibrium",
        "The implicit solver found no equilibrium",
        "The iterations did not converge, even with the smallest step allowed.",
        "Look at the last state for parts that are free to move, buckle, or lose "
        "their contact.",
        "Check that every part is held, by supports or by a contact that is closed "
        "at the start.",
        "Apply the load in smaller steps (*CONTROL_IMPLICIT_AUTO), or as a dynamic "
        "implicit run.",
    ),
    _rule(
        "airbag_volume",
        (20975,),
        r"control volume initialization",
        "The airbag is not a closed volume",
        "LS-DYNA could not close the control volume of an airbag at the start.",
        "Check the fabric for holes, free edges and double elements.",
        "Check that all segments of the airbag point the same way.",
        "Cover intended holes with a part of null material.",
    ),
    _rule(
        "card_format",
        (10246,),
        r"improperly formatted data",
        "A line of the deck cannot be read",
        "A field holds text, or a number in the wrong column, or a card of the "
        "keyword is missing, so that the next line was read in its place.",
        "Open the deck at the line named, and count the cards of the keyword "
        "before it.",
        "Look for a missing card, a title line that should not be there, or a "
        "decimal point where a whole number belongs.",
    ),
    _rule(
        "not_defined",
        (10157, 10182, 10183, 10304),
        r"\bnot (?:found|defined)|does not exist|undefined",
        "The deck uses something that is not defined",
        "A part, section, material, curve or set is used, but is not in the deck.",
        "Check that all include files were read, and that the IDs match.",
        "Run check_deck of crashmetrics: it lists every undefined ID without LS-DYNA.",
    ),
    _rule(
        "memory",
        (70021,),
        r"words short|insufficient memory",
        "LS-DYNA had too little memory",
        "The memory given on the command line is smaller than the model needs.",
        "Raise memory= (and memory2= for MPP) on the command line. It counts words, "
        "not bytes.",
    ),
    _rule(
        "license",
        (70022,),
        r"license|network task control",
        "LS-DYNA got no licence",
        "The program could not reach the licence server, or no licence was free.",
        "Check the licence variables (LSTC_LICENSE, LSTC_LICENSE_SERVER or "
        "ANSYSLMD_LICENSE_FILE) on the machine that runs the job.",
        "Ask whether the server is up and has a free licence.",
    ),
)

STAGES = {
    "KEY": ("Error in the deck", "LS-DYNA stopped while reading the keywords."),
    "STR": (
        "Error while setting up the model",
        "The deck was read, but the model could not be built from it.",
    ),
    "INI": (
        "Error in the initialization",
        "The model was built, but could not be started.",
    ),
    "SOL": ("Error during the calculation", "LS-DYNA stopped itself while it ran."),
    "IMP": ("Error of the implicit solver", "LS-DYNA stopped itself while it ran."),
    "OTH": ("Error of LS-DYNA", "The message does not belong to the model itself."),
}
"""Part of the message code -> title and explanation, for other messages."""

SYSTEM = {
    "memory": (
        "The machine ran out of memory",
        "The system ended LS-DYNA because the job used more memory than it may.",
        ("Ask for more memory in the job, or use fewer processes per machine.",),
    ),
    "time limit": (
        "The job reached its time limit",
        "The queue ended LS-DYNA; the model itself may be fine.",
        (
            "Give the job more time, or continue from the last d3dump with a restart.",
            "If the run is far slower than planned, look at the time step.",
        ),
    ),
    "disk": (
        "The disk is full",
        "LS-DYNA could not write its results.",
        ("Free some space, and write fewer d3plot and d3dump files.",),
    ),
    "crash": (
        "The program itself crashed",
        "LS-DYNA (or MPI) ended with a program error and no message of its own.",
        (
            "Look at the last lines of every mes file (MPP).",
            "Try another release of LS-DYNA, or another number of processes.",
        ),
    ),
    "killed": (
        "The job was killed",
        "LS-DYNA was ended from outside: by a person, the queue, or the system when "
        "memory ran out.",
        (
            "Ask who or what ended the job (queue log, system log).",
            "If nobody did, the machine was probably out of memory.",
        ),
    ),
}

OTHER = {
    "stopped_by_hand": (
        "Somebody stopped the run",
        "LS-DYNA was told to stop (a sense switch such as sw1, or a kill file); the "
        "model itself may be fine.",
        ("Ask who stopped it, and why: often the results looked wrong.",),
    ),
    "cycle_limit": (
        "The run was limited to a number of cycles",
        "ENDCYC in *CONTROL_TERMINATION ended it before the end time.",
        ("Set ENDCYC to 0.",),
    ),
    "mass_increase": (
        "Mass scaling ran away",
        "The added mass grew strongly during the run: elements collapse and need more "
        "and more mass.",
        (
            "Find the part that gains the mass (matsum) and look at its crushed "
            "elements.",
        ),
    ),
    "unstable": (
        "The calculation became unstable",
        "Energy appears from nowhere shortly before the end.",
        (
            "Look at the parts named here in the last d3plot states.",
            "Check their material data and contacts, and lower TSSFAC in "
            "*CONTROL_TIMESTEP (0.9 to 0.67).",
        ),
    ),
    "time_step": (
        "The time step collapsed",
        "An element became very small or stiff, so the run slowed down or stopped.",
        ("Look at the element that controls the time step.",),
    ),
    "running": (
        "The run may still be running",
        "Files were written in the last ten minutes, and there is no last line yet.",
        (),
    ),
    "no_ending": (
        "LS-DYNA was ended from outside, or crashed",
        "There is no last line and no error message, as after a kill, a time limit, a "
        "full disk or a crash of the machine. The files do not say which.",
        (
            "Look in the log of the queue: time limit, memory, killed.",
            "Check for free space on the disk.",
            "MPP: look at the end of every mes file.",
        ),
    ),
    "no_reason": (
        "LS-DYNA gives no reason in the files here",
        "It ended with an error, but no error message was found.",
        ("Copy the messag file, or for MPP all mes files, into the folder.",),
    ),
    "no_log": (
        "Not to be seen from the results",
        "There is no log of LS-DYNA in the folder, and the energies and the time step "
        "show no failure.",
        ("Copy messag (or all mes files) and d3hsp into the folder.",),
    ),
    "ended_early": (
        "The run ended before its end time",
        "LS-DYNA ended normally without saying why. A sensor, a displacement limit or "
        "a restart with another end time can do that.",
        ("Check *CONTROL_TERMINATION and *TERMINATION_... in the deck.",),
    ),
}
"""Causes that no numbered message gives."""

WARNINGS = {
    20282: "shells are strongly warped",
    20289: "shells are strongly warped",
    20535: "a contact was changed from SOFT=2 to SOFT=1",
    30100: "badly shaped elements that may become unstable",
    30105: "airbag segments point the wrong way and were turned",
    30106: "airbag segments point the wrong way and were turned",
    30107: "airbag segments point the wrong way and were turned",
    30128: "nodes without mass",
    30131: "nodes without mass",
    60124: "negative eigenvalues: the structure buckles or is not held",
    60303: "IGAP = 1 may give zero contact forces",
}


def rule_for(number: int, text: str) -> Rule | None:
    """The rule of a message: by its number, else by its text."""
    if number in SUMMARY:
        return None
    for rule in RULES:
        if number in rule.numbers:
            return rule
    for rule in RULES:
        if rule.pattern is not None and rule.pattern.search(text):
            return rule
    return None
