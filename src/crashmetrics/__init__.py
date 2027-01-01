"""Python tools for automotive crash engineering.

Modules
-------
crashmetrics.signals
    CFC filtering, resultants, unit conversion and resampling.
crashmetrics.pedestrian
    HIC, Euro NCAP pedestrian scoring (headform, legforms, total),
    Flex-PLI criteria and scoring, and AIS-100 compliance checks.
crashmetrics.pedestrian.clearance
    Bonnet clearance to the hard parts and headform impacts from nodout:
    bottoming out, its time and cause, why a point is red.
crashmetrics.mesh
    Nodes, elements and part titles of an LS-DYNA keyword file.
crashmetrics.deck
    LS-DYNA keyword decks before a run: includes and parameters, parts
    with mass and time step, checks, load case and output requirements,
    edits and DOE variants.
crashmetrics.acceleration
    Peak acceleration and the 3 ms clip.
crashmetrics.energy
    Energy and force-displacement metrics.
crashmetrics.lsdyna, crashmetrics.d3hsp
    LS-DYNA glstat, matsum and d3hsp readers.
crashmetrics.strength
    Homologation strength checks by Regulation and series: UN R14 09
    anchorages, R17 08 seats, R21 01 interior fittings, R12 04 steering.
crashmetrics.binout
    LS-DYNA binout files: every output as the ASCII readers return it.
crashmetrics.d3plot
    LS-DYNA d3plot files: motion, strain and failure of the whole model,
    intrusion maps, hot spots, run comparison, ML features.
crashmetrics.lsdyna_ascii
    LS-DYNA ASCII output readers (nodout, rcforc, sleout, secforc, rwforc,
    sbtout, deforc, jntforc, abstat, rbdout, spcforc, swforc).
crashmetrics.loadpath
    Load paths from matsum and secforc: energy ranking, load split, crush
    sequence, culprit parts between runs.
crashmetrics.spotweld
    Spot weld failure from swforc: failed and critical welds, failure
    sequence, bursts, comparison between runs.
crashmetrics.euroncap_rating
    Euro NCAP 2026 Crash Protection total and stars from the four stages.
crashmetrics.failure, crashmetrics.solverlog
    Why a run failed: cause and part to look at; LS-DYNA message files.
crashmetrics.quality
    Model quality check sheet of a run: termination, mass, added mass,
    time step, energy balance, contact energies.
crashmetrics.synthetic
    A toy frontal crash writing LS-DYNA-style matsum, secforc, swforc,
    glstat, sleout and d3hsp (crashmetrics.pedestrian.synthetic: a bonnet
    and its headform impacts, writing a keyword mesh and nodout).
crashmetrics.energy_check
    Simulation energy checks for any load case.
crashmetrics.pulse
    Occupant Load Criterion and crash pulse summary.
crashmetrics.head
    DAMAGE, BrIC and the frontal loading phase.
crashmetrics.neck
    Neck loads, occipital condyle moment, force-duration limits and Nij.
crashmetrics.thorax
    Chest deflection, VC, THOR Rmax and abdomen deflection, and CTI.
crashmetrics.pelvis
    THOR acetabulum force and iliac force drop.
crashmetrics.lower_extremity
    Tibia Index, tibia compression, knee slider and femur force.
crashmetrics.frontal_scoring
    Euro NCAP MPDB and full width test scoring.
crashmetrics.doe, crashmetrics.sensitivity
    Design of experiments and sensitivity ranking.
crashmetrics.margins, crashmetrics.uncertainty
    Margins to limits as ML targets; probabilistic scores and ratings.
crashmetrics.virtual_testing
    Euro NCAP frontal sled and virtual testing (VTC).
crashmetrics.isomme
    ISO-MME (ISO/TS 13499) test data: read and write.
crashmetrics.side
    ES-2 side impact criteria.
crashmetrics.bncap
    Bharat NCAP (AIS-197, 2023 edition) adult occupant scoring and star
    rating.
crashmetrics.materials
    Tensile tests to LS-DYNA ``*MAT_024`` cards (hardening, strain rate,
    unit systems), GISSMO failure (``*MAT_ADD_DAMAGE_GISSMO``), and
    reading, checking and converting existing cards.
crashmetrics.bncap_channels, crashmetrics.bncap_report
    Bharat NCAP occupants from dummy channels; adult occupant scorecard.
"""

# Single source of the package version; pyproject.toml reads it.
__version__ = "0.29.0"
