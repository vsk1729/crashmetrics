# Changelog

All notable changes to this project are listed here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and versions
follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **Loose parts**: `crashmetrics.deck.loose_parts` and `crashmetrics-deck
  MAIN.k --loose` find the parts, and separate pieces of parts, that are
  joined to nothing: no shared node, rigid body, joint, weld or tied contact.
  Tied contacts are checked for distance, so a weld that does not reach its
  sheet is found. `check_deck` has it as *Connections / Loose parts*.
- **Units of a whole deck**: `crashmetrics.deck.convert_units` and
  `crashmetrics-deck MAIN.k --convert mm-s-t --out FOLDER` convert every file
  of a deck. Curves are converted by what uses them. What is not known is
  listed, and the deck is then not written. Mass, centre of gravity, time step
  and speed are compared before and after.
- **Section force after the run**: `crashmetrics.d3plot.section_force` and
  `crashmetrics-d3plot RUN --section PART --at -600 --normal x` cut any part of
  a finished d3plot with any plane and give force, moment, centroid and area over
  time, where no `*DATABASE_CROSS_SECTION` was planned. Solids, thick shells,
  shells and beams. `section_output` gives the sections to
  `crashmetrics.loadpath`, for example for a load split.
- **Gap between parts**: `crashmetrics.d3plot.part_gap` and
  `crashmetrics-d3plot RUN --gap Engine "Toe board*"` give the closest distance
  over time, surface to surface less the shell thickness, with the elements, the
  place and the first contact. Without a second side it finds the part that comes
  near first.
- MCP server (DATA GOES TO AI SERVER): `find_loose_parts`,
  `check_unit_conversion` (writes nothing), `section_force` and `part_gap`, 41
  tools in all.
- Guides "Loose parts", "Convert a deck to other units", "Section force from a
  d3plot" and "Gap between parts", and examples 43 and 44.

### Changed

- The deck check of a full car (1.2 million elements) takes about 20 s, not 75:
  values of a part are worked out once, and the part table is remembered.
- The shells of the made-up car carry the section forces of its run, so a cut
  through its d3plot gives back its secforc. Their stresses are different from
  before; its motion, strains and energies are the same.
- `crashmetrics-d3plot --info` leaves out the tables per part, but still gives
  `--section` and `--gap`.

### Fixed

- **Curves and tables with a scale factor and an offset** (SFA and OFFA, SFO
  and OFFO): the offset is added before scaling, as LS-DYNA does; it was added
  after it. Affects `crashmetrics.deck.curves` and
  `crashmetrics.materials.read_keyword`, only where both are used.
- `*CONTROL_UNITS` was read as length, mass, time; its order is length, time,
  mass. The units were then seen from the materials instead.

## [0.29.0] - 2027-01-01

### Added

- **Euro NCAP stars (2026 to 2028)**: `crashmetrics.euroncap_rating` with
  `euroncap_2026_crash_protection` (the 100 points from all crash tests, and
  the red critical body regions) and `euroncap_2026_rating` (stars from the
  four stages, compensation between stages, what one more star needs), after
  the Overall Assessment Protocol v10.1.
- `RegionScore.colour`: the published colour of a body region, after
  modifiers.
- MCP server (DATA GOES TO AI SERVER): `euroncap_2026_test_score` and
  `euroncap_2026_star_rating`, 37 tools in all.
- Guide "Euro NCAP stars" and example 42.

### Changed

- **Euro NCAP frontal, sled and virtual, and side scores are lower for orange
  and brown body regions**: 40 and 20 % of the points, not 60 and 40 %. The
  protocols v1.2 (July 2026) no longer have the text of v1.1 that
  contradicted their tables. `band_fractions=BAND_FRACTIONS_V1_1` gives the
  old scores; `BAND_FRACTIONS` has the new values.
- `crashmetrics.frontal_scoring` follows the Frontal Impact Protocol v1.2 and
  CP 007 v1.2, `crashmetrics.side_scoring` the Side Impact Protocol v1.2. All
  other limits, points and modifiers of the frontal protocol are unchanged.
- `score_pole(head_pole_contact=True)`: a head that touches the pole caps the
  test at 0 points (CP 007 v1.2).

## [0.28.0] - 2027-01-01

### Added

- **Why did my run fail?** `crashmetrics.failure.diagnose_run` and the command
  `crashmetrics-why RUN`: the cause, the part to look at first, what the
  results show and what to check. It reads the messages (messag, mes0000 ...,
  d3hsp, output of the job), the energies of parts and contacts, the time step
  and the added mass, and finds the parts of the elements and nodes named in
  messages in the d3plot or the deck. Each cause says whether LS-DYNA states
  it or whether it is only concluded from the results. Works offline.
- `crashmetrics.solverlog.read_solver_log`: the messages of LS-DYNA as data.
- MCP server (DATA GOES TO AI SERVER): new tool `why_run_failed`, 35 tools in
  all.
- Demo data: a failed run, `runs/failed1`. `crashmetrics.synthetic`:
  `write_messag`, and `write_glstat(controlling=...)`.
- Guide "Why did my run fail?" and example 41.

## [0.27.0] - 2027-01-01

### Added

- MCP server (DATA GOES TO AI SERVER): eight new tools, 34 in all.
  - Dummy injuries from the curves of a run or an ISO-MME test:
    `neck_injury` (forces, moments, Nij, UN R94 force-duration limits, FMVSS
    208), `chest_injury` (deflection, VC, 3 ms clip, CTI), `leg_injury`
    (femur, tibia index, knee slider) and `whiplash_injury` (NIC, Nkm).
    Units are converted, channels filtered, and the signs assumed are part
    of every answer.
  - Regulations: `check_un_r135_01_occupant`, `check_un_r14_09_anchorages`,
    `check_un_r17_08_seat` and `check_ais_100_rev1_headform`.

### Fixed

- binout: `sbtout` (belts, slip rings, retractors) came back without its
  values, because its IDs are stored in another place than those of other
  outputs.
- MCP `list_channels` did not list `jntforc` of a binout.

## [0.26.2] - 2027-01-01

### Fixed

False errors of the deck check, found with public decks:

- `*DATABASE_CROSS_SECTION_SET`: the solid and shell sets were taken for each
  other, so a correct deck failed with "Missing shell sets".
- `*ELEMENT_SEATBELT_RETRACTOR`, `_SLIPRING`, `_PRETENSIONER`, `_SENSOR` and
  `_ACCELEROMETER` were read as belt elements, which gave duplicate elements
  and missing nodes. The accelerometers now have their own layout and their
  nodes are checked; the others are kept unchanged and listed as not
  interpreted. The same holds for `*ELEMENT_DISCRETE_SPHERE`,
  `*ELEMENT_BEAM_PULLEY` and `_SOURCE`, and the NURBS patches.
- Mass scaling in an implicit run (`*CONTROL_IMPLICIT_GENERAL` IMFLAG 1): the
  check and `time_steps` no longer report added mass, because DT2MS is not
  used there. `TimeStepEstimate.implicit` says so. Runs with an explicit
  phase are checked as before.

## [0.26.1] - 2026-12-30

### Fixed

- Demo car (`crashmetrics.d3plot.car`): the weld beams in its d3plot had the
  IDs of other welds, so the failed ones were deleted on the wrong rail. Each
  weld now lies on its own part. The weld results (swforc) of the demo were
  right, and real runs are not affected.

## [0.26.0] - 2026-12-30

### Added

- `crashmetrics.report` and the command `crashmetrics-report`: a run folder
  as one HTML page. Findings, main results, the events of the crash in
  order, model check, energies, load paths, spot welds, vehicle pulse, head
  injury against the limits, pictures of the deformed model over time, the
  places with the most strain, failed elements and an intrusion map, each if
  the run has the data.
  - `--baseline` shows another run beside it in every chart and table, and
    says what changed.
  - Deceleration over crush (G-S curve) and wall force over crush (F-S
    curve), with the energy under it beside the kinetic energy at the start.
  - One time cursor runs through all charts and pictures; CSV of every
    chart; light and dark; prints to PDF.
  - The page is one file that works offline. It loads nothing and sends
    nothing.
  - `--demo` writes made-up runs and their report to try it with.
- `crashmetrics.d3plot.write_picture` and `crashmetrics-d3plot --picture`:
  the deformed model as a PNG file, plastic strain in colour, from any side,
  without a post-processor or graphics card.
- `crashmetrics.d3plot.intrusion_history`: intrusion of chosen nodes over
  time. `IntrusionMap.zones`: the largest intrusion per zone as numbers.
- `crashmetrics.node_results`: `head_from_nodout` (HIC15, HIC36, 3 ms value)
  and `pulse_from_nodout` (OLC, delta-V, crush, rebound) in one call.
- `crashmetrics.demo.write_demo`: made-up crash runs, a deck and a dummy
  test, now with a whole car in the d3plot (`crashmetrics.d3plot.car`);
  `crashmetrics.synthetic.write_rwforc`.
- `part_table(peaks=...)` takes strain peaks that are known already, so the
  states of a large run are read once.
- Guide, live sample, example 40 and API pages for the report.
- `crashmetrics.mcp_server` and the command `crashmetrics-mcp`: an MCP
  server, with which AI assistants (Claude Desktop, Claude Code, VS Code,
  Cursor and others) use crashmetrics on your decks, runs and tests.
  **Data label: data goes to AI server.** Its answers go to your AI app and
  from there to the server of the AI company; everything else in
  crashmetrics still works offline and sends nothing. The label is on every
  tool, every answer, the command and its documentation.
  - 26 tools: decks (parts, checks, load case, time step, cards, materials),
    runs (quality, load paths, spot welds, comparison, channels, HIC, crash
    pulse), d3plot (parts, hot spots, intrusion, comparison), Bharat NCAP
    2023, UN R94, UN R95 and AIS-100 values.
  - Reads only the folders given with `--share-with-ai`, also not through
    links or `*INCLUDE` files, and never writes.
  - `--print-config` prints the settings for the AI app, `--log` keeps a copy
    of everything that was sent, `--demo` writes made-up data to try it with.
  - An optional install, `pip install "crashmetrics[mcp]"`; crashmetrics
    itself still needs only NumPy.
- `crashmetrics.deck.read_deck(within=...)`: read include files only from
  these folders, for decks from someone else.
- Guide, example 39 and API page for the MCP server.

### Changed

- The model check writes "no drop" for a constant time step, not "-0.0 %".

## [0.25.1] - 2026-12-29

### Fixed

- `crashmetrics.deck.time_steps`: the time step of solids was 6 % too
  large (and the mass added by mass scaling too small), because the linear
  bulk viscosity was left out. It is now read from `*HOURGLASS` or
  `*CONTROL_BULK_VISCOSITY` (default 0.06), and the steps equal the
  solver's. Shells were right and do not change.
- `crashmetrics.deck.time_steps`: mass scaling uses an element's own
  thickness where the element has one.
- `crashmetrics.deck.model_summary`: `*ELEMENT_MASS_NODE_SET` counted its
  mass once per node; it is the mass of the whole set. `*PART_INERTIA` with
  a `NODEID` takes the centre of gravity from that node.
- `crashmetrics.deck.check_deck`: a contact with surface type 6 covers all
  parts except those of its set, not only those. Part and set numbers of
  contacts, history nodes and node sets, and `*ELEMENT_INERTIA` get the
  offsets of `*INCLUDE_TRANSFORM`.
- `crashmetrics.deck.set_thickness(shared="copy")` copied every section of
  the keyword block, which gave duplicate section numbers.
- `*PARAMETER_EXPRESSION` with commas in the expression, and expressions
  continued on the next line, which stopped the reader.
- Titles with commas in fixed-format cards; `*SET_..._COLUMN`, whose
  attributes were read as members; the unit names `sec` and `msec`.
- Windows: text files are read and written as UTF-8 instead of in the code
  page, and the commands no longer stop when their output, with signs such
  as ✅ or ≤, goes to a file or another program. Paths in Markdown reports
  use `/` everywhere.
- Deck summary: a centre of gravity of 0 is printed as 0, not as rounding
  noise such as `5.054e-17`.

### Changed

- The tests also run on Windows and macOS.
- `crashmetrics.deck`: 52 more tests, each checked by hand calculation.

## [0.25.0] - 2026-12-28

### Added

- `crashmetrics.d3plot`: LS-DYNA d3plot files (`read_d3plot`), NumPy only,
  written from the publisher's public format description.
  - Displacements, coordinates, velocities and accelerations of any node or
    part; stress, plastic strain, strain, thickness and history variables of
    solids, shells and thick shells at any stored integration point; beam
    forces; energies per part.
  - `failed_elements`: deleted elements per part and when; `peaks` and
    `max_plastic_strain`: the highest value of every element and part.
  - `intrusion_map`: intrusion of every node of the toe board, dash or door
    relative to undeformed parts, as a table, CSV or SVG picture.
  - `hot_spots`: one entry per place with high strain.
  - `part_table`, `compare_parts`: every part of a run, and two runs side by
    side; `run_features` and `write_npz` for machine learning; `write_vtu`
    for ParaView.
  - `verify`: checks the reading against quantities the file holds twice.
  - `write_d3plot` and a toy footwell with known answers
    (`crashmetrics.d3plot.synthetic`).
  - Compressed, HDF5 and unknown files are refused with a message.
- Command `crashmetrics-d3plot`: contents, checks, table per part and hot
  spots of a run, the intrusion map of a panel (`--map`), the change against
  another run (`--baseline`); CSV, SVG and ParaView files.
- `crashmetrics.deck`: the output check covers d3plot (written, number of
  states, strain tensors, DCOMP); `prepare_outputs(plot_dt=...)` adds it;
  layout of `*DATABASE_EXTENT_BINARY`.
- Guide, example 38 and API page for d3plot; two real LS-DYNA runs (R10 and
  R14, MIT licence) as test data.

### Changed

- Deck output check: outputs written only to binout (`BINARY 2`) pass; every
  analysis has read binout since 0.23.0.

## [0.24.3] - 2026-12-28

### Fixed

- Deck check: cohesive elements with zero thickness (adhesive bonds:
  solid ELFORM 19 to 22, -19 and -21, shell ELFORM 29 and -29) were
  reported as degenerate. Cohesive solids now fail only without bond area.
- Deck mass: cohesive materials with a density per area (`ROFLG = 1`)
  are weighed by bond area instead of volume.
- Cohesive elements are named as such among the elements whose time step
  is not estimated.

## [0.24.2] - 2026-12-28

### Fixed

- Deck reader: 20- and 27-node solids (`*ELEMENT_SOLID_H20`, `_H27`) are
  read with all their node cards. Their second card was read as another
  element, which gave false missing parts, zero volumes and densities.
- Deck reader: 10-node tetrahedra were read as 8-node bricks, so the mass
  and centre of gravity of their parts were wrong. They now use the four
  corners.
- `read_mesh` reads solids whose nodes are on their own cards.
- The time step of parts with second-order solids is counted as not
  estimated instead of estimated from the corner nodes.

## [0.24.1] - 2026-12-27

### Fixed

- Deck check: `*DEFINE_TABLE` was reported as a duplicate ID in every deck
  that has one; gaps in the ID ranges of `*SET_..._GENERATE` were reported
  as missing IDs (LS-DYNA takes the IDs that exist). A range without any
  defined ID is now a warning.
- Deck check: an undefined parameter in a curve's scale factors or offsets,
  or in a segment set, raised an error; it is now reported by the
  parameter check, as for other cards.
- binout: when an MPP run split one output over several files, only the
  entities of the last file were kept, without a message. The files are
  now joined by entity and time; an entity with different values in two
  files is an error.
- binout: continuation files (`binout0000%001`) are now found in a run
  folder.

## [0.24.0] - 2026-11-30

### Added

- `crashmetrics.strength`: homologation strength checks, each named by
  Regulation and series so later series can be added beside them:
  UN R14 09 series (`r14_09_test_loads`, `check_r14_09`: anchorage
  loads per category and seat mass, holding time, upper anchorage
  against the R-point planes), UN R17 08 series (seat-back moment,
  20 g / 30 ms deceleration, head restraint, rear-of-seat headform,
  luggage displacement), UN R21 01 series (headform, projections under
  37.8 daN), UN R12 04 series (column movement, body block, headform
  with cumulative 3 ms and CFC 600 peak). Results are the
  `ComplianceResult` of `crashmetrics.homologation`.
- `Requirement.relation` ("<=", "<" or ">="), so a requirement can be a
  minimum (a load held for at least 0.2 s).
- Guide "Homologation strength checks" and example 37.

### Project

- Issue forms (bug report, protocol or limit correction, feature
  request, question), a pull request template, a code of conduct and a
  security policy.
- Test coverage measured in CI (summary of the Python 3.12 test job) and
  shown as a README badge, published with the documentation site.

## [0.23.0] - 2026-11-17

### Added

- `crashmetrics.binout`: LS-DYNA binout reader, written from the binary
  layout of the files (worked out from public binout files and checked
  against the ASCII files of the same runs; no code of other readers
  used). `read_binout` (a run folder, one file or several), `Binout`:
  `branches`, `metadata`, `variables`, `time`, `read` (one variable over
  all states), `legend`, `output` (any output as the `AsciiOutput` the
  ASCII readers return: rcforc sides, sleout single-sided contacts,
  spcforc resultants, deforc rotational springs, swforc failure times
  and jntforc split by joint type handled), `glstat` (`GlobalEnergies`), `matsum`
  (`PartEnergies`), `to_csv`, `summary`, `verify` (symbol tables against
  the records). Single and double precision, several files (MPP),
  restarts, outputs with kinds (`elout/shell`, `ncforc/slave_1` ...),
  files cut off while writing. `write_binout`, `find_binout`, and the
  `crashmetrics-binout` command.
- Run folders with binout only: `read_run`, `check_run`, `check_model`,
  `load_run` and `load_welds` read the outputs they need from binout
  files when the ASCII file is missing.
- `crashmetrics.synthetic`: `write(folder, binout=True)` writes the run's
  time histories as a binout.
- The plate run's binout, glstat and matsum (MIT) in
  `tests/data/lsdyna/pladebuk/`, next to its rcforc and spcforc.
- Guide "LS-DYNA binout" and example 36.

## [0.22.0] - 2026-11-17

### Added

- `crashmetrics.pedestrian.clearance`: why a headform point is red.
  `clearance` (free space under each impact point to the hard parts, a
  165 mm sphere swept along the impact direction and along the surface
  normal), `clearance_map`, `required_clearance` and `clearance_table`
  (deformation space a HIC15 target needs for a pulse shape),
  `head_impact` (the headform's motion from nodout, CFC 1000),
  `assess_impact` (HIC15, first peak, plateau, penetration, bottoming
  out from the geometry and the pulse with its time, residual speed and
  energy, extra space needed, diagnosis), `assess_grid` (map, table,
  points lost per cause, head score, CSV), `compare_grids`,
  `read_impact_points`, `HEADFORMS`, `impact_direction`.
- `crashmetrics.mesh`: `read_mesh` (nodes, shell, solid and beam
  elements and part titles of a keyword file, fixed, long and comma
  formats), `Mesh` (node coordinates per part, find parts by title,
  merge), `write_mesh`.
- `crashmetrics.pedestrian.synthetic`: a bonnet over hard parts and a
  headform impact at each of 130 grid points, writing a keyword mesh,
  the grid points and a nodout per impact; variants `lower_engine` and
  `stiff_inner`, with the truth of every impact.
- `crashmetrics.synthetic.write_nodout`.
- Guide "Bonnet clearance and bottoming out" and example 34.
- Validation page: what every function is checked against (real data,
  independent implementations, protocol examples, closed forms,
  synthetic truth) and what is not validated yet.
- Real crash test data: vehicle acceleration channels of NHTSA tests
  2320 and 4429 (`tests/data/nhtsa/`). `pulse_summary` with CFC 60
  reproduces the peak, crush, time and restitution an independent
  project reports for test 2320 (restitution 0.162 against 0.163), and the two cars of test 4429 satisfy
  momentum conservation within 10 %.
- `crashmetrics.deck`: LS-DYNA keyword decks before a run.
  - Reading: `read_deck` / `parse_deck` follow `*INCLUDE`,
    `*INCLUDE_PATH(_RELATIVE)` and `*INCLUDE_TRANSFORM` (ID offsets,
    `*DEFINE_TRANSFORMATION`), read `*PARAMETER`, `_LOCAL`,
    `_EXPRESSION` and `_DUPLICATION`, in fixed, long, `%` and comma
    formats, and keep every line, so a deck written back is unchanged
    except where edited. `Deck.records` gives typed card values for parts,
    sections, materials, contacts, connections, initial conditions,
    walls, boundary conditions, controls, outputs and definitions;
    `nodes`, `elements`, `mass_elements`, `sets`, `curves` for bulk data.
    `Deck.info`: title, files, the tool and version that wrote the deck,
    keywords without a layout (kept unchanged).
  - Model tables: `model_summary` (parts with elements, section,
    thickness, material, density, mass and centre of gravity; total;
    units from `*CONTROL_UNITS` or guessed), `time_steps` (estimated
    element time steps, mass that mass scaling would add).
  - Checks: `check_deck` (include files, parameters, duplicate IDs,
    missing references, parts without elements, thickness or density,
    degenerate elements, free nodes, parts in no contact, spot welds
    without a tied contact, time step and mass scaling, unused
    definitions).
  - Load case: `load_case` and `output_requirements` (whether the outputs
    give what the model quality, load path, spot weld, node channel,
    contact and rigid wall analyses read, including the nodout rate for
    CFC 1000).
  - Edits: `set_parameter`, `set_thickness` (shared sections changed or
    copied), `set_material`, `set_section`, `set_end_time`,
    `set_mass_scaling`, `set_initial_velocity`, `set_output`,
    `add_history_nodes`, `prepare_outputs`; `write_variants` writes one
    deck per DOE row with a `design.csv`.
  - `crashmetrics-deck` command.
- Real keyword decks (MIT) in `tests/data/lsdyna/`: the ball drop deck
  whose d3hsp was already included (part masses, centre of gravity and
  smallest time step from the deck equal the solver's), a tube crush, a
  block-on-plate deck and a copy with one fault, and an LS-PrePost
  2024/R2 thermal deck.
- Guide "Keyword decks: check before you run" and example 35.

### Changed

- `crashmetrics.mesh`: long-format keyword files are read with
  20-character node and element fields, and `%` files with 10-character
  IDs.

## [0.21.0] - 2026-11-10

### Added

- `crashmetrics.quality`: model quality check sheet of a run from
  d3hsp, glstat, matsum and sleout. `check_model` / `check_model_data`
  (termination, end time, errors and warnings; total mass and centre of
  gravity against targets; added mass at the start, at its peak, its
  growth and per part; time step, mass scaling and the smallest
  elements; the energy checks; negative energy per contact), each with
  PASS / FAIL / WARN / INFO / SKIP; `QualityLimits`; `QualitySheet`
  (summary, Markdown table, failures); `quality_matrix` for several runs.
- `read_d3hsp` reads the mass centre of the model (`D3hsp.mass_center`).
- `crashmetrics.synthetic`: `ModelQuality` (added mass, time step,
  contact energies, warnings, error termination) and the files `glstat`,
  `sleout` and `d3hsp` (`write_glstat`, `write_sleout`, `write_d3hsp`);
  variant `poor_model_quality`.
- Guide "Model quality check sheet" and example 33.

- `crashmetrics.spotweld`: spot weld and connection failure from swforc.
  `load_welds` (kN and ms for any unit system, failure time of each
  weld); `WeldLimits` (force criterion and utilisation); `weld_summary`
  (peak forces, forces before failure, utilisation; failed and critical
  welds; per group); `failure_history` (failed welds over time, failure
  sequence, first failure per group, unzipping bursts); `compare_welds`
  (new, recovered, earlier and later failures, utilisation increases);
  `groups_by_id`; `weld_report` (Markdown).
- `crashmetrics.synthetic`: spot weld lines (`WeldLine`) on the crash
  boxes and rails that can fail and weaken their part; `swforc` written
  with `matsum` and `secforc` (`write_swforc`); variant
  `weak_welds_front_rail_lh`.
- Guide "Spot weld failure" and example 32.

## [0.20.0] - 2026-11-07

### Added

- `crashmetrics.loadpath`: load paths and energy from matsum and
  secforc. `load_run`, `select_parts` / `select_sections` (IDs or title
  patterns); `energy_ranking` (absorbed energy per part and group, share,
  cumulative share, 10 / 50 / 90 % times, hourglass share) and
  `energy_history`; `section_forces` (component, consistent sign, CFC
  filter with resampling of uneven MPP output) and `force_metrics`;
  `load_split` (share of each load path against a target, over time);
  `crush_sequence` (order of chains of parts); `compare_runs` (energy and
  section changes, culprit parts, ISO/TS 18571 similarity of force
  curves); `energy_matrix` (runs side by side, CSV); `loadpath_report`
  (Markdown). Results in kJ, kN and ms for any unit system.
- `crashmetrics.synthetic`: a toy full-width frontal crash with upper,
  middle and lower load paths that writes LS-DYNA-style matsum and
  secforc (`write_matsum`, `write_secforc`), with variants of known
  cause (weak front rail, no lower load path).
- Guide "Load paths and energy across runs", examples 30 and 31.
- Test data: a second helmet study secforc (MIT) to compare two real
  runs.

## [0.19.1] - 2026-11-07

### Changed

- README and documentation home start with who the package is for and an
  overview figure (HIC window, Bharat NCAP point losses, `*MAT_024` curve,
  GISSMO failure curves), made from the examples by
  `tools/make_readme_images.py`.
- Documentation pages carry share-card metadata (Open Graph, X) with a
  social preview image, and a hook for the Google Search Console
  verification tag (`extra.google_site_verification` in `mkdocs.yml`).
- Package summary on PyPI names what the package covers.

## [0.19.0] - 2026-11-02

### Added

- `crashmetrics.materials.gissmo`: GISSMO failure from fracture tests.
  Stress states (`TRIAXIALITY`, `triaxiality_from_strain_ratio`,
  `plane_stress_strains`, `lode_parameter`, `average_triaxiality`);
  `FractureTest` with the loading path of each test; `fit_failure_curve`
  (Hosford-Coulomb, Johnson-Cook or tabulated, fitted so that the damage
  reaches 1 at every measured fracture along its path);
  `instability_from_flc` (ECRIT from a forming limit curve);
  `regularization_estimate` and `RegularizationCurve` (LCREGD);
  `integrate_damage` (D, instability, stress fading along a path).
- `GissmoCard`: the `*MAT_ADD_DAMAGE_GISSMO` card with its failure,
  instability, regularisation, fading and rate curves in mm-ms-kg,
  mm-s-t, mm-s-kg or m-s-kg; `check` (including large elements that
  fail without fading); `damage` along a path with the card's curves.
- `Mat024.write(..., damage=card)` writes the `*MAT_024` and its GISSMO
  card into one include file.
- `read_keyword` reads `*MAT_ADD_DAMAGE_GISSMO` (`KeywordDeck.gissmo`,
  `KeywordDeck.damage`); `check_gissmo` checks the cards of a deck.
- Guide "Failure with GISSMO" and example 29.

## [0.18.0] - 2026-11-02

### Added

- `crashmetrics.materials` (first steps towards LS-DYNA `*MAT_024`
  cards): `read_tensile` reads tensile tests from CSV / text (any
  separator, decimal commas) and `.xlsx`, as force-elongation with the
  specimen size or as stress-strain, with columns and units from the
  headers; `clean_tensile` cuts after fracture, smooths
  (Savitzky-Golay) and corrects the toe region; `tensile_properties`
  gives E, Rp0.2, Rm, Ag/Agt and A/At (ISO 6892-1 definitions).
- Guide "Material cards: tensile tests to *MAT_024" and example 23.
- `crashmetrics.materials.corrections`: `luders_plateau` (ReH, ReL with
  the ISO 6892-1 transient rule, yield point elongation Ae) and
  `smooth_luders` (plateau flat at ReL, or removed so hardening starts at
  the yield point); `correct_compliance` removes the machine compliance
  from cross-head strains using the known Young's modulus.
- `crashmetrics.materials.specimens`: `mean_curve` (mean, standard
  deviation, minimum and maximum of several specimens at equal strain)
  and `property_scatter` / `scatter_summary` (mean, std and CV of E,
  Rp, Rm, Ag, A). Example 24.
- `crashmetrics.materials.hardening`: `true_curve`, `necking_point`
  (maximum force with the Considère check), `plastic_curve` (true stress
  against effective plastic strain from Rp0.2 or the end of the linear
  part to necking), `fit_hardening` (Swift, Voce, Hockett-Sherby,
  Swift-Voce; NumPy-only Levenberg-Marquardt; RMS, R² and the Considère
  ratio at necking), `compare_fits`, `extrapolate_curve` (measured to
  necking, law beyond, no step) and `n_value` (n and K). Example 25.
- `crashmetrics.materials.rate`: `fit_cowper_symonds` (C and P from
  tests at several rates, with a non-static reference test),
  `fit_johnson_cook_rate`, `rate_table_from_model` /
  `rate_table_from_curves`, `RateTable.check` (crossing curves, rate
  order, ln-rate form, softening, spacing) and `RateTable.keyword`
  (`*DEFINE_TABLE` with its `*DEFINE_CURVE` cards in mm-ms-kg, mm-s-t,
  mm-s-kg or m-s-kg; linear or ln rates). Example 26.
- `crashmetrics.materials.card`: `Mat024` writes the complete
  `*MAT_PIECEWISE_LINEAR_PLASTICITY` card with its `*DEFINE_CURVE` or
  `*DEFINE_TABLE` from engineering units (kg/m³, MPa, 1/s) in mm-ms-kg,
  mm-s-t, mm-s-kg or m-s-kg; `write` adds a provenance header;
  `failure_strain` / `fracture_strain` give a simple element-size
  dependent FAIL; `keyword_number` formats fixed fields. Example 27.
- `Mat024.stress(strain, rate)`: the stress a card gives (Cowper-Symonds
  scaling, table interpolation in ln(rate), linear extrapolation);
  `keyword(points=None)` keeps the curve's own points; TDEL is given in
  seconds and converted on writing.
- `crashmetrics.materials.keyword`: `read_keyword` (*MAT_024 with its
  curves and tables; fixed, long and comma formats), `guess_unit_system`,
  `KeywordDeck.material`, `check_keyword` (unit mix-ups, curve and table
  errors, slope above E, crossing rate curves, LCINT re-discretisation
  loss and more), `convert_keyword`, `compare_cards`.
- `crashmetrics.materials.verify`: `single_element_deck` (one-element
  tension test model), `verify_single_element` (spcforc and nodout read
  back and compared with the card), `compare_tension`.
- `crashmetrics.materials.library`: `card_summary`, `summary_markdown`
  and `MaterialLibrary` (JSON cards with provenance: save, load, info,
  summary, export). Example 28.

## [0.17.0] - 2026-10-31

### Added

- `crashmetrics.bncap_channels`: Bharat NCAP inputs straight from dummy
  channels. `frontal_occupant_from_channels` (Hybrid III 50th: HIC15,
  3 ms, hard contact above 80 g, neck histories and extension, chest
  compression and VC, femur, knee, worst Tibia Index and compression),
  `side_occupant_from_channels` (ES-2, with the backplate and T12
  modifiers from their channels), `pole_test_from_channels`, and
  `channels_from_isomme` (Hybrid III codes of Euro NCAP CP 005, unit
  conversion, CFC filtering).
- `crashmetrics.bncap_report.scorecard`: adult occupant scorecard with
  points, colour and governing criterion per region, criterion values
  against the limits, where the points are lost, and the points to the
  next star; Markdown and CSV rows.
- `bncap.frontal_modifiers` and `bncap.side_modifiers`: every Annexure
  VII modifier by name (airbag, steering wheel, compartment integrity,
  shoulder belt, knee contact, footwell rupture, sliding ones), returning
  the points per region.
- Bharat NCAP edition and validity years: `EDITION` (2023), `VALID_FROM`
  (1 October 2023), `VALID_UNTIL` (30 September 2027), `PROTOCOL`,
  `edition_for_date`. The scoring functions take `edition=2023` and
  refuse 2027 (Bharat NCAP 2.0, not implemented yet); `TestResult`,
  `AopRating`, `CopScore` and `BncapRating` carry a `protocol` field, and
  ratings refuse results scored under another protocol.
- `RegionResult.values`: the criterion values behind each region score.
- Modifiers checked against AIS-197 Annexure VII: `incorrect_airbag_deployment`
  takes several regions (1 point each) in `frontal_modifiers` and, new,
  in `side_modifiers`; `knee_variable_contact_areas` gives the driver's
  0.5-point column / facia split when no knee has the concentrated
  loading modifier.
- Example 22: Bharat NCAP from unfiltered channels to the scorecard.

- `CONTRIBUTING.md`: contributor guide (set-up, coding standards,
  adding a criterion, an LS-DYNA reader, an example or a test, licensing
  and sources, pull request checklist), linked from the README and the
  development page.

### Changed

- `BncapRating.summary()` prints the protocol and its validity years.

## [0.16.0] - 2026-10-30

### Added

- `calculate_hic(..., method="exact")`: the exact HIC maximum over
  continuous end points of the linearly interpolated signal (closed-form
  stationary points, window-length and record-limit cases, with a
  branch-and-bound search), verified against closed forms and
  independent searches.
- Documentation page "HIC accuracy and performance": verification,
  grid-search accuracy against the exact value and run times;
  `examples/hic_convergence.py` reproduces it.
- Release workflow: the built wheel is installed and tested on Python
  3.10, 3.11, 3.12 and 3.13 before publishing.

### Changed

- The HIC grid search is vectorised: 100 000 samples take about 0.1 s
  instead of 5 s. Records of more than 20 000 samples that are over four
  times as dense as the grid use the grid points only as end-point
  candidates (the integral is still exact); results for other records
  are unchanged.
- A tiny negative integral from rounding on a zero signal no longer
  produces a NumPy warning.

## [0.15.0] - 2026-10-30

### Added

- `crashmetrics.doe`: Latin hypercube (`latin_hypercube`), Halton
  (`halton`), full factorial (`full_factorial`) and Morris trajectory
  (`morris_design`) designs as a `Design` with `rows()`; LS-DYNA
  `*PARAMETER` cards per run (`lsdyna_parameters`).
- `crashmetrics.sensitivity`: Spearman (`rank_correlation`), partial
  rank correlation (`partial_rank_correlation`), standardised regression
  coefficients with R² (`regression_coefficients`), a ranked table from
  run rows (`rank_sensitivity`) and Morris elementary effects
  (`morris_effects`). Checked against SciPy and SALib.
- `crashmetrics.margins`: distance of criteria to their limits
  (`position`, `margin_lpl`, `margin_hpl`, `sliding`) for any limits or
  the Euro NCAP frontal limits (`euroncap_margins`), flattened for
  feature tables (`margin_features`).
- `crashmetrics.uncertainty`: Monte Carlo of any scoring function
  (`monte_carlo`) with normal, relative, uniform and scale scatter;
  probabilities, distributions, percentiles and star probabilities.
- Guide "DOE, sensitivity and probabilistic ratings", examples
  `20_doe_margins_sensitivity.py` and `21_probabilistic_rating.py`.
- Zenodo DOI badge and a "Citing" section in the README; DOI in
  `CITATION.cff`. The API reference index lists every module.

## [0.14.0] - 2026-10-30

### Added

- `crashmetrics.virtual_testing`: Euro NCAP frontal sled and virtual
  testing (VTC), from the Crash Protection Virtual Testing Protocol
  v1.0.2 and the Frontal Impact Protocol v1.2: the load case matrix
  (`FRONTAL_LOAD_CASES`), model quality criteria
  (`check_model_quality`, with `model_quality_inputs` from LS-DYNA
  glstat and matsum), the end time (`frontal_end_time`), ISO/TS 18571
  sensor scores with test-peak axis weights (`sensor_score`),
  assessment criteria deviations (`kpi_check`, `kpi_checks`), load case
  acceptance (`validate_load_case`) and the 10-point sled and virtual
  score per occupant (`score_sled_virtual`: two sled and three virtual
  load cases, default virtual lower leg points, HBM halving, sled only
  if not validated).
- `crashmetrics.isomme`: read ISO-MME (ISO/TS 13499) tests from a
  folder, `.mme` file or zip (implicit and explicit time bases,
  `NOVALUE`, UTF-8 / Windows-1252 / ISO-8859-1), find channels by code
  pattern, parse channel codes, and write ISO-MME 1.6 test folders (for
  example simulation results for a virtual testing submission).
- `frontal_scoring.score_dummy(..., exclude=...)`: leave criteria out of
  the assessment (used for virtual tests).
- Guide "Euro NCAP sled and virtual testing (VTC)", protocol notes,
  example `19_euroncap_virtual_testing.py`; ISO-MME in "Loading your
  data". Test data: the pyisomme ISO-MME fixtures (MIT).

## [0.13.0] - 2026-10-29

### Added

- `crashmetrics.lsdyna_ascii`: readers for LS-DYNA ASCII time-history
  output: `nodout`, `rcforc`, `sleout`, `secforc`, `rwforc`, `sbtout`,
  `deforc`, `jntforc`, `abstat`, `rbdout`, `spcforc` and `swforc`
  (`read_nodout` ... `read_swforc`, `read_ascii` with type detection,
  `read_run` for a whole run directory). Each returns an `AsciiOutput`
  with times, entity IDs and legend titles, one array per channel (binout
  variable names), file totals, `to_csv` and `summary`. Handles touching
  numbers, Fortran exponents without `E`, overflow fields, restarts,
  `slave`/`master` and `SURFA`/`SURFB` labels, and an `ids` filter for
  large files. Also importable from `crashmetrics.lsdyna`.
- `crashmetrics-ascii` command: summarise the ASCII files of runs and
  write them to CSV.
- Test data: real LS-DYNA R16 `nodout` and `secforc` of a helmeted
  Hybrid III head and R14 `rcforc` and `spcforc` (MIT-licensed public
  projects); the readers reproduce the helmet study's HIC, BrIC and neck
  moment. Guide "LS-DYNA ASCII output", protocol notes and example
  `18_lsdyna_ascii.py`.

### Changed

- Documentation: "Loading your data" reads LS-DYNA output with the new
  readers (a `read_nodout` headform loader, `read_run`, CSV export); the
  README quick example starts from a `nodout`; the intrusion, energy
  check, batch and machine learning guides point to the readers.

## [0.12.0] - 2026-10-29

### Added

- `crashmetrics.whiplash`: BioRID `nic` and `nkm` (CP 005), the 2026
  rear impact score (Crash Protection Rear Impact Protocol v1.2): pulse
  scores for the medium and high severity sled tests with all capping
  limits (`score_whiplash_pulse`), front seat geometry and the 4-point
  front seat score (`front_geometry_score`, `score_front_seat`), rear
  seat geometry and non-use position (`rear_seat_score`,
  `score_rear_seats`) and the 5-point total (`score_whiplash`). Guide
  "Rear impact (whiplash)", protocol notes and example
  `17_whiplash.py`.

- `crashmetrics.bncap_cop`: Bharat NCAP child occupant protection
  (AIS-197 Annexure V, 49 points): Q1.5 and Q3 dynamic scores in the
  ODB frontal and MDB side tests with all penalties (ejection, forward
  facing Q1.5, head contact with the vehicle, no recommendation), CRS
  installation (CRSi, installation list and recommended seats, halving;
  reproduces the standard's worked example 9.143), vehicle based
  assessments (13 points; two-seaters 10) and the COP total and stars.
- `crashmetrics.bncap_rating`: safety assist qualifiers (Annexure VI:
  pedestrian AIS-100, SBR AIS-145, ESC, side head protection with pole
  test and fitment share by publication year) as the highest allowed
  adult star level, and `bncap_rating` for the complete adult and child
  rating with what is missing for the next star. Guide "Bharat NCAP
  child occupant and complete rating", protocol notes and example
  `16_bharat_ncap_cop_rating.py`.

- `crashmetrics.side_scoring`: Euro NCAP 2026 side impact (Crash
  Protection Side Impact Protocol v1.1): AE-MDB (WorldSID 50th, Q10,
  Q6; 15 points) and pole (10 points) with colour bands, hard-contact
  rule, automatic shoulder and VC modifiers, airbag and test modifiers
  (doors, head protection zone, rollover); far side (10 points) with
  head excursion zones (`far_side_zone`), capping limits, pelvis/lumbar
  modifier, robustness, occupant-to-occupant and the disqualification
  rules (17-point near side threshold, structural or restraint
  failure); `score_side` for the 35-point total. Guide "Euro NCAP side
  and far side", protocol notes and example `15_euroncap_side.py`.

## [0.11.0] - 2026-10-29

### Added

- `crashmetrics.homologation`: pass/fail compliance checks per
  requirement, with clause, limit and utilisation, for UN R94 / AIS-098
  (05 series; occupant and vehicle, neck and femur force-duration
  curves from time histories), UN R95 / AIS-099 (ES-2) and UN R135
  (01 series, WorldSID; lower spine from the time history), and
  post-crash electrical safety (R94 and R137 5.2.8: voltage, energy,
  physical protection and isolation per high-voltage bus, electrolyte,
  REESS retention, fire). Unmeasured requirements are reported as not
  assessed. Guide "Homologation compliance", protocol notes and
  example `14_homologation.py`.

- `crashmetrics.intrusion`: `intrusion` (displacement of a point
  relative to the global system, one reference node, or a best-fit
  vehicle frame of three or more nodes that removes translation and
  rotation; dynamic and static values, overall and along a direction;
  reference fit error), `intrusions` (many points), `node_distance`
  (closing, opening and remaining space between two points) and
  `node_track`. Works on CAE time histories and on before/after test
  measurements. Guide "Intrusion measurement", protocol notes and
  example `13_intrusion.py`, which feeds the Bharat NCAP steering
  column, A-pillar and pedal modifiers.

### Changed

- **Renamed** `cora`, `CORAParameters` and `CORAResult` to `cc_rating`,
  `CCParameters` and `CCResult` (corridor and cross-correlation
  rating), `Comparison.cora` to `Comparison.cc` and the
  `cora_parameters` argument of `compare` to `cc_parameters`. The
  results are unchanged. The method is the published one of Gehre et
  al. (2009); the new names avoid implying a link to PDB's CORA tool.
- Disclaimer: ISO and PDB added to the organisations crashmetrics is not
  affiliated with, and the sources of the correlation methods stated.

## [0.10.0] - 2026-10-28

### Added

- `crashmetrics.features` for analytics and machine learning:
  `signal_features` (peaks, timing, rise time, pulse width, impulse,
  energy centroid, number of impacts, frequency content of any channel),
  `head_features` and `pulse_features` (criteria plus shape),
  `flatten` (any result object, however nested, as flat columns),
  `feature_table` (one row per run with design parameters; failing runs
  recorded in an `error` column), and `write_csv`, `to_dataframe` and
  `to_matrix` for CSV, pandas and NumPy. Guide "Features for machine
  learning" and example `11_ml_features.py`.
- `crashmetrics.correlation` for test-versus-CAE correlation:
  `iso18571` (ISO/TS 18571:2024 corridor, phase, magnitude and slope
  scores, overall rating and grade; verified against TU Graz's
  `objective-rating-metrics` to machine precision), `cora` (corridor
  and cross-correlation phase, size and shape ratings; the defaults are
  the commonly cited CORA 3.6 values, not yet checked against the
  official manual, so check them against your CORA version and set
  `CORAParameters` to match), `error_measures` (peak and peak-time errors, RMSE,
  NRMSE, correlation, R², Sprague & Geers, Russell), `compare` (all
  three, with a text summary) and `resample_pair` (signals with
  different time bases). Guide "Test-versus-CAE correlation", protocol
  notes and example `12_test_cae_correlation.py`.
- `CITATION.cff`, so GitHub shows "Cite this repository" and papers can
  cite the package; a test keeps its version in step with the package.

### Changed

- The Euro NCAP legform and Flex-PLI scores and the Bharat NCAP region
  scores share one sliding-scale implementation. `bncap.sliding_points`
  now gives the same, more detailed error messages as
  `pedestrian.sliding_scale`; results are unchanged.
- Test and release workflows use the current GitHub Actions versions
  (Node 24).

## [0.9.1] - 2026-10-28

### Added

- Documentation site (<https://vsk1729.github.io/crashmetrics/>): getting
  started, units and sign conventions, ten step-by-step guides, protocol
  notes listing every interpretation, and the API reference generated
  from the docstrings. Built on every pull request and published to
  GitHub Pages from `main`.
- Ten runnable examples in `examples/`, one per topic, with their
  expected output; the test suite checks that output.
- `docs` optional dependencies (`pip install -e ".[docs]"`).

### Changed

- The README is now a short overview that links to the documentation.
- Module docstrings use Markdown lists and tables so they render in the
  API reference.

### Fixed

- `bncap.curve_points` reported a duration of 0 ms when the curve scored
  full points; it now reports the duration at the peak level.

## [0.9.0] - 2026-10-27

### Added

- AIS-100 pedestrian compliance checks (`crashmetrics.pedestrian`):
  Flex-PLI to bumper (Rev.1, 2024) and legacy legform (original
  edition) limits, upper legform to bumper, `bumper_legform` (which test
  applies by lower bumper height), the 264 mm relaxation width, and the
  HIC1000 / HIC1700 zone area and test rules.
- Flex-PLI: `assessment_interval` (AIS-100 Rev.1 3.2 / UN GTR 9),
  `flexpli_peaks`, and Euro NCAP (v10.0.5, 2014-2022) Flex-PLI point and
  grid scores (`flexpli_point_score`, `flexpli_score`).

## [0.8.0] - 2026-10-27

### Added

- `crashmetrics.frontal_scoring`: Euro NCAP frontal scoring to the
  Crash Protection Frontal Impact Protocol v1.1 (2026-2028) and CP 007
  v1.1: colour bands from HPL / LPL (`colour_band`), limits for the
  Hybrid III 5th / 50th / 95th, THOR 50th, Q6 and Q10, body region and
  dummy scores with occupant modifiers (`score_dummy`), and the MPDB
  (`score_mpdb`) and full width (`score_fwdb`) test scores with
  full-scale modifiers; the CP 007 compatibility penalty
  (`compatibility_penalty`, checked against its worked examples),
  `damage_modifier`, and the protocol's modifier tables. The full width
  test uses the 35 km/h chest limits.
- `crashmetrics.bncap`: Bharat NCAP adult occupant protection scoring to
  AIS-197: sliding scales, exceedance-curve scoring of neck shear,
  neck tension and femur compression, ODB frontal and MDB side test
  scores with modifiers and capping, the pole test check, the AOP star
  rating with its caps and the child occupant star thresholds.
- `crashmetrics.side`: ES-2 rib deflection and VC (worst rib), total
  abdominal force and pubic symphysis force; `"es2"` VC constants.

## [0.7.0] - 2026-10-27

### Added

- Frontal impact dummy criteria for the Hybrid III and THOR, following
  Euro NCAP CP 005 v1.4.1 unless noted:
  - `crashmetrics.head`: DAMAGE from angular velocity or acceleration
    (`damage`, `damage_from_acceleration`) with the Euro NCAP window
    (T0, 200 ms, external force below -500 N), BrIC (`bric`; Takhounts
    et al. 2013) and `loading_phase_end`.
  - `crashmetrics.neck`: `occipital_condyle_moment`, `neck_loads`
    (shear, tension, compression, extension and flexion moments),
    `neck_force_criterion` with the UN-ECE R94 tension and shear
    force-duration limits, and Nij (`nij`; FMVSS 208 intercepts).
  - `crashmetrics.thorax`: `chest_deflection`, `viscous_criterion`,
    THOR `thor_rib_displacement` / `thor_chest_deflection` (Rmax),
    `thor_abdomen_deflection`, and CTI (`cti`, `cti_from_signals`;
    Eppinger et al. 1999).
  - `crashmetrics.pelvis`: THOR `acetabulum_force` and
    `iliac_force_drop`.
  - `crashmetrics.lower_extremity`: `tibia_compression` (with the R94
    limit) and `knee_slider_displacement`.
- `crashmetrics.acceleration.exceedance_check`: checks any signal
  against a force-duration (exceedance) limit, for positive, negative or
  absolute values.

### Changed

- `femur_force_criterion` uses `exceedance_check`; results are
  unchanged.

## [0.6.0] - 2026-10-26

### Added

- `crashmetrics.d3hsp` (also in `crashmetrics.lsdyna`): `read_d3hsp` /
  `parse_d3hsp` for LS-DYNA d3hsp files: run information, termination
  status, warnings and errors, model size, echoed settings, keyword
  counts, part masses, smallest time steps, timing and memory. Built and
  tested on real LS-DYNA R14.1 and R16.1 SMP files; MPP-tolerant.
- Energy checks: part names from the matsum legend and per-part added
  mass (`+mass=`) in `PartEnergies` and `PartResult`; the summary lists
  the parts with the most added mass.
- Real LS-DYNA R14.1 test data (glstat, matsum, d3hsp excerpt) from the
  MIT-licensed K-agent project, with attribution.

### Changed

- The d3hsp test file now holds only the machine-readable lines the
  reader uses; LS-DYNA's descriptive text was removed (67 KB -> 11 KB).
- README: trademarks and non-affiliation notice.

### Fixed

- glstat labels that wrap onto a second line ("number of shell elements
  that" / "reached the minimum time step") are read as one label.

## [0.5.0] - 2026-10-26

### Added

- Euro NCAP legform scoring in `crashmetrics.pedestrian` for the 2026
  and 2023 protocols:
  - `sliding_scale`, `round_score` and `leg_colour`
  - `apli_point_score` and `apli_score`: femur (worst femur bending
    moment) and knee/tibia (lower of tibia moment and MCL elongation)
    points
  - `upper_legform_point_score` and `upper_legform_score`: pelvis points
    from the sum of forces
  - `upper_legform_alpha` and `upper_legform_energy`: impact angle,
    nominal energy, test velocity and the 160 J rule
  - untested grid points filled by symmetry and the worst adjacent
    result per body region, with asymmetric points and the 10 % energy
    rule
- `vru_score`: total passive VRU crash protection points (20 in 2026,
  36 in 2023).
- `crashmetrics.energy_check`: solver-agnostic energy checks for any
  load case: energy ratio, hourglass / internal energy, negative contact
  energy, system damping, added mass, eroded energy, and per-part
  hourglass and negative internal energy, with configurable
  `EnergyLimits` and a text summary.
- `crashmetrics.lsdyna`: glstat and matsum ASCII readers (label-based,
  Fortran exponents) and `check_run`.
- `crashmetrics-energy` command: checks one or more run directories,
  exit code 0 (pass), 1 (fail) or 2 (unreadable).

## [0.4.0] - 2026-10-26

### Added

- `crashmetrics.pedestrian` headform grid scoring for Euro NCAP 2026
  (Crash Protection - VRU Impacts v1.1, head maximum 10 points, A-pillar
  rewards) and 2023 (VRU Assessment Protocol v11.4, 18 points):
  `hic_colour`, `verification_colour` (10 % tolerance),
  `correction_factor` and `headform_score`, with blue, default red and
  A-pillar points and the 100 % cap.

## [0.3.0] - 2026-10-25

### Added

- `crashmetrics.pulse`: Occupant Load Criterion (`olc`) following the
  Euro NCAP definition, and `pulse_summary` (delta-V, time to zero
  velocity, maximum displacement, rebound, restitution, peak and mean
  deceleration).
- `crashmetrics.lower_extremity`: `tibia_index` with Euro NCAP critical
  values for Hybrid III 50th/5th/95th and THOR, and
  `femur_force_criterion` against force-time limits, including the
  UN-ECE R94 Hybrid III 50th limit.
- `crashmetrics.acceleration.exceedance_level` and
  `exceedance_duration`, generalising the 3 ms clip to any duration
  and signal.
- Release workflow publishing to TestPyPI (manual run) and PyPI (GitHub
  release) with Trusted Publishing.

### Fixed

- LICENSE now contains the complete MIT licence text, including the
  limitation of liability clause, and is included in the distributions.

## [0.2.0] - 2026-10-25

### Added

- `crashmetrics.signals`: SAE J211 CFC filter (`cfc_filter`),
  `resultant`, unit conversion (`to_g`, `to_seconds`) and
  `resample_uniform`.
- `crashmetrics.acceleration`: `peak` and the 3 ms clip (`clip_3ms`),
  cumulative or continuous.
- `crashmetrics.energy`: `integrate_acceleration`, `absorbed_energy`,
  `crush_metrics` (energy, mean and peak force, CFE, SEA, stroke limit)
  and `kinetic_energy`.
- `HICResult.start_time_ms` and `end_time_ms`, and `PeakResult.time_ms`.
- Type hints on the public API and a `py.typed` marker.
- CI on Python 3.10–3.13 and NumPy 1.24, with ruff and mypy checks.

### Changed

- `calculate_hic` no longer raises `ValueError` when the record is
  shorter than `window_ms`. It issues a `UserWarning` and evaluates
  HIC over the available duration.
- The package version is defined once, in `crashmetrics.__version__`.

### Fixed

- The test suite no longer needs NumPy 2.0 (`np.trapezoid`), matching
  the declared `numpy>=1.24` requirement.
- README no longer lists unimplemented features or a PyPI install.

## [0.1.0]

### Added

- `crashmetrics.pedestrian.calculate_hic` for HIC on a refined,
  linearly interpolated time grid.

[Unreleased]: https://github.com/vsk1729/crashmetrics/compare/v0.29.0...main
[0.29.0]: https://github.com/vsk1729/crashmetrics/compare/v0.28.0...v0.29.0
[0.28.0]: https://github.com/vsk1729/crashmetrics/compare/v0.27.0...v0.28.0
[0.27.0]: https://github.com/vsk1729/crashmetrics/compare/v0.26.2...v0.27.0
[0.26.2]: https://github.com/vsk1729/crashmetrics/compare/v0.26.1...v0.26.2
[0.26.1]: https://github.com/vsk1729/crashmetrics/compare/v0.26.0...v0.26.1
[0.26.0]: https://github.com/vsk1729/crashmetrics/compare/v0.25.1...v0.26.0
[0.25.1]: https://github.com/vsk1729/crashmetrics/compare/v0.25.0...v0.25.1
[0.25.0]: https://github.com/vsk1729/crashmetrics/compare/v0.24.3...v0.25.0
[0.24.3]: https://github.com/vsk1729/crashmetrics/compare/v0.24.2...v0.24.3
[0.24.2]: https://github.com/vsk1729/crashmetrics/compare/v0.24.1...v0.24.2
[0.24.1]: https://github.com/vsk1729/crashmetrics/compare/v0.24.0...v0.24.1
[0.24.0]: https://github.com/vsk1729/crashmetrics/compare/v0.23.0...v0.24.0
[0.23.0]: https://github.com/vsk1729/crashmetrics/compare/v0.22.0...v0.23.0
[0.22.0]: https://github.com/vsk1729/crashmetrics/compare/v0.21.0...v0.22.0
[0.21.0]: https://github.com/vsk1729/crashmetrics/compare/v0.20.0...v0.21.0
[0.20.0]: https://github.com/vsk1729/crashmetrics/compare/v0.19.1...v0.20.0
[0.19.1]: https://github.com/vsk1729/crashmetrics/compare/v0.19.0...v0.19.1
[0.19.0]: https://github.com/vsk1729/crashmetrics/compare/v0.18.0...v0.19.0
[0.18.0]: https://github.com/vsk1729/crashmetrics/compare/v0.17.0...v0.18.0
[0.17.0]: https://github.com/vsk1729/crashmetrics/compare/v0.16.0...v0.17.0
[0.16.0]: https://github.com/vsk1729/crashmetrics/compare/v0.15.0...v0.16.0
[0.15.0]: https://github.com/vsk1729/crashmetrics/compare/v0.14.0...v0.15.0
[0.14.0]: https://github.com/vsk1729/crashmetrics/compare/v0.13.0...v0.14.0
[0.13.0]: https://github.com/vsk1729/crashmetrics/compare/v0.12.0...v0.13.0
[0.12.0]: https://github.com/vsk1729/crashmetrics/compare/v0.11.0...v0.12.0
[0.11.0]: https://github.com/vsk1729/crashmetrics/compare/v0.10.0...v0.11.0
[0.10.0]: https://github.com/vsk1729/crashmetrics/compare/v0.9.1...v0.10.0
[0.9.1]: https://github.com/vsk1729/crashmetrics/compare/v0.9.0...v0.9.1
[0.9.0]: https://github.com/vsk1729/crashmetrics/compare/v0.8.0...v0.9.0
[0.8.0]: https://github.com/vsk1729/crashmetrics/compare/v0.7.0...v0.8.0
[0.7.0]: https://github.com/vsk1729/crashmetrics/compare/v0.6.0...v0.7.0
[0.6.0]: https://github.com/vsk1729/crashmetrics/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/vsk1729/crashmetrics/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/vsk1729/crashmetrics/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/vsk1729/crashmetrics/compare/03d71b7...v0.3.0
[0.2.0]: https://github.com/vsk1729/crashmetrics/compare/80a5615...03d71b7
[0.1.0]: https://github.com/vsk1729/crashmetrics/tree/80a5615
