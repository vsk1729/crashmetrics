"""The list of tools: name, title and what an answer sends."""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["TOOLS", "ToolInfo"]


@dataclass(frozen=True)
class ToolInfo:
    """One tool: its method, its title, and what an answer sends."""

    name: str
    title: str
    sends: str


TOOLS = (
    ToolInfo("what_is_sent", "What this server sends", "the names of shared folders"),
    ToolInfo("list_files", "List runs, decks and tests", "file and folder names"),
    ToolInfo(
        "deck_summary",
        "Parts, mass and centre of gravity of a deck",
        "deck title, part names, masses, thicknesses, material names",
    ),
    ToolInfo(
        "check_deck",
        "Check a deck before the run",
        "IDs and names with a problem, file names, the smallest time step",
    ),
    ToolInfo(
        "find_loose_parts",
        "Parts of a deck that are joined to nothing",
        "part names and IDs, masses, positions, names of tied contacts",
    ),
    ToolInfo(
        "check_unit_conversion",
        "What changing the units of a deck would change, and what it cannot",
        "keyword names and counts, file names and lines, values not converted, mass, "
        "centre of gravity, time step, speed",
    ),
    ToolInfo(
        "deck_load_case",
        "Load case and outputs of a deck",
        "end time, velocities, walls, contact names, output settings",
    ),
    ToolInfo(
        "deck_time_step",
        "Time step and mass scaling of a deck",
        "part names, element IDs, time steps, added mass",
    ),
    ToolInfo(
        "deck_cards",
        "Show cards of a deck",
        "the lines of the cards asked for, as they are in the deck",
    ),
    ToolInfo(
        "check_material_cards",
        "Check *MAT_024 and GISSMO cards of a deck",
        "material names, elastic data, points of the hardening curves",
    ),
    ToolInfo(
        "check_run",
        "Check the quality of a finished run",
        "solver version, input file name, warnings, mass, energies, time step",
    ),
    ToolInfo(
        "why_run_failed",
        "Why a run failed, and the part to look at",
        "messages of LS-DYNA, element and node IDs, part and contact names, energies, "
        "time step, added mass",
    ),
    ToolInfo(
        "load_paths",
        "Energy of the parts and section forces of a run",
        "part and section names, energies, forces",
    ),
    ToolInfo("spot_welds", "Failed spot welds of a run", "weld IDs, forces, times"),
    ToolInfo(
        "compare_runs",
        "Compare runs with a baseline",
        "part, section and weld names, energies, forces, run quality",
    ),
    ToolInfo(
        "list_channels",
        "List the channels of a run or test",
        "output, channel and entity names",
    ),
    ToolInfo(
        "channel_values",
        "Peak and curve of a channel",
        "the peak and up to 200 points of the curve",
    ),
    ToolInfo(
        "compare_channels",
        "Compare two curves (test and CAE)",
        "ratings, peaks and times",
    ),
    ToolInfo("head_injury", "HIC, 3 ms clip and peak of a head", "the injury values"),
    ToolInfo(
        "neck_injury",
        "Neck forces, moments and Nij of a dummy",
        "channel names, the injury values, pass or fail per limit",
    ),
    ToolInfo(
        "chest_injury",
        "Chest deflection, VC, 3 ms clip and CTI of a dummy",
        "channel names, the injury values, pass or fail per limit",
    ),
    ToolInfo(
        "leg_injury",
        "Femur, tibia and knee of a dummy",
        "channel names, the injury values, pass or fail per limit",
    ),
    ToolInfo(
        "whiplash_injury",
        "NIC and Nkm of a rear impact",
        "channel names, the injury values",
    ),
    ToolInfo(
        "crash_pulse",
        "OLC, delta-V and crush of a vehicle pulse",
        "the pulse values",
    ),
    ToolInfo(
        "d3plot_parts",
        "Strain, failure and energy per part (d3plot)",
        "part names, strains, failed elements, displacements",
    ),
    ToolInfo(
        "strain_hot_spots",
        "Places with high plastic strain (d3plot)",
        "part names, element IDs, positions, strains",
    ),
    ToolInfo(
        "intrusion",
        "Intrusion of a panel (d3plot)",
        "part names, node IDs, intrusion values",
    ),
    ToolInfo(
        "section_force",
        "Force through a plane, cut after the run (d3plot)",
        "part names, forces and moments over time",
    ),
    ToolInfo(
        "part_gap",
        "Closest distance between parts over time (d3plot)",
        "part names, element IDs, distances, positions",
    ),
    ToolInfo(
        "compare_d3plots",
        "Compare two runs part by part (d3plot)",
        "part names, strains, failed elements, displacements",
    ),
    ToolInfo(
        "bharat_ncap_2023_score",
        "Bharat NCAP (AIS-197, 2023) points and stars from values",
        "the scores of the values given",
    ),
    ToolInfo(
        "bharat_ncap_2023_frontal_test",
        "Bharat NCAP (AIS-197, 2023) frontal points from an ISO-MME test",
        "the injury values and scores",
    ),
    ToolInfo(
        "euroncap_2026_test_score",
        "Euro NCAP 2026 points of a frontal or side test from values",
        "the scores and colours of the values given",
    ),
    ToolInfo(
        "euroncap_2026_star_rating",
        "Euro NCAP stars (2026 scheme) from the four stages",
        "the stars, and the scores given",
    ),
    ToolInfo(
        "check_un_r94_occupant",
        "UN R94 / AIS-098 frontal limits",
        "pass or fail per limit",
    ),
    ToolInfo(
        "check_un_r95_occupant",
        "UN R95 / AIS-099 side limits",
        "pass or fail per limit",
    ),
    ToolInfo(
        "check_un_r135_01_occupant",
        "UN R135 (01 series) pole side impact limits",
        "pass or fail per limit",
    ),
    ToolInfo(
        "check_un_r14_09_anchorages",
        "UN R14 (09 series) seat belt anchorage test",
        "channel names, forces and times, pass or fail per limit",
    ),
    ToolInfo(
        "check_un_r17_08_seat",
        "UN R17 (08 series) seat and head restraint strength",
        "channel names, the values, pass or fail per limit",
    ),
    ToolInfo(
        "check_ais_100_flexpli", "AIS-100 Flex-PLI limits", "pass or fail per limit"
    ),
    ToolInfo(
        "check_ais_100_rev1_headform",
        "AIS-100 Rev.1 pedestrian headform limits",
        "pass or fail per limit",
    ),
)
"""Every tool, with what its answer sends. The documentation shows this list."""
