# API reference

Generated from the docstrings in the source code. Every public function
lists its parameters, units and return value; every result is a
dataclass, so `dataclasses.asdict(result)` turns it into a plain dict.

| Module | Contents |
| --- | --- |
| [`signals`](signals.md) | CFC filter, resultant, unit conversion, resampling |
| [`acceleration`](acceleration.md) | Peak, 3 ms clip, exceedance curves and force–duration limits |
| [`pedestrian`](pedestrian.md) | HIC, headform and legform grid scoring, Flex-PLI, AIS-100 |
| [`pedestrian.clearance`](clearance.md) | Bonnet clearance to the hard parts, deformation space needed, headform impacts from nodout: bottoming out, its time and cause, why a point is red; a synthetic bonnet and its impacts (`pedestrian.synthetic`) |
| [`mesh`](mesh.md) | Nodes, elements and part titles of an LS-DYNA keyword file; node coordinates per part |
| [`deck`](deck.md) | LS-DYNA keyword decks: every include and parameter read, parts with mass and centre of gravity, time step estimate, checks (missing includes and IDs, duplicates, contacts, welds), load case and output requirements, loose parts, edits written back unchanged elsewhere, DOE variants, conversion of the whole deck to other units; `crashmetrics-deck` command |
| [`head`](head.md) | DAMAGE, BrIC, loading phase |
| [`neck`](neck.md) | Neck loads, occipital condyle moment, R94 limits, Nij |
| [`thorax`](thorax.md) | Chest deflection, VC, THOR Rmax and abdomen, CTI |
| [`pelvis`](pelvis.md) | Acetabulum force, iliac force drop |
| [`lower_extremity`](lower_extremity.md) | Tibia Index, tibia compression, knee slider, femur force |
| [`side`](side.md) | ES-2 rib deflection and VC, abdominal and pubic forces |
| [`frontal_scoring`](frontal_scoring.md) | Euro NCAP 2026 MPDB and full width scoring |
| [`virtual_testing`](virtual_testing.md) | Euro NCAP frontal sled and virtual testing (VTC): model quality, ISO sensor scores, validation, 10-point score |
| [`bncap`](bncap.md) | Bharat NCAP (AIS-197, 2023 edition) scoring, named modifiers, star rating, edition and validity dates |
| [`bncap_channels` and `bncap_report`](bncap_channels.md) | Bharat NCAP occupants from dummy channels (and ISO-MME); adult occupant scorecard |
| [`pulse`](pulse.md) | OLC and pulse summary |
| [`energy`](energy.md) | Integration, absorbed energy, crush metrics |
| [`energy_check` and `lsdyna`](lsdyna.md) | Energy balance checks, glstat / matsum / d3hsp readers |
| [`isomme`](isomme.md) | ISO-MME (ISO/TS 13499) test data: read and write |
| [`lsdyna_ascii`](lsdyna_ascii.md) | nodout, rcforc, sleout, secforc, rwforc, sbtout, deforc, jntforc, abstat, rbdout, spcforc, swforc readers |
| [`binout`](binout.md) | LS-DYNA binout files: every output as the ASCII readers return it (and glstat and matsum as energies), variables, metadata, restarts, several files, symbol table check, CSV; `crashmetrics-binout` command |
| [`d3plot`](d3plot.md) | LS-DYNA d3plot files: motion of every node, stress, strain, thickness and history variables of every element, failed elements, energies per part; intrusion maps (CSV, SVG), intrusion over time, section forces through any plane, closest distance between parts, pictures of the deformed model (PNG), strain hot spots, part tables and comparisons, ML features, NumPy and ParaView files; a check of the reading on your own file; a writer, a toy footwell and a made-up car; `crashmetrics-d3plot` command |
| [`loadpath`](loadpath.md) | Load paths from matsum and secforc: energy ranking and groups, section forces, load split, crush sequence, run comparison with culprit parts, energy matrix, Markdown report |
| [`spotweld`](spotweld.md) | Spot weld failure from swforc: peak forces and utilisation of every weld, failed and critical welds, failure sequence and bursts, baseline against variant |
| [`quality`](quality.md) | Model quality check sheet of a run: termination, mass and centre of gravity, added mass, time step, energy balance, contact energies; several runs side by side |
| [`failure`](failure.md) | Why a run failed: causes with their basis, parts to look at, what the results show; `crashmetrics-why` command; the reader of LS-DYNA message files (`crashmetrics.solverlog`) |
| [`report`](report.md) | A run folder as one offline HTML page, alone or against a baseline; the findings, events and main results as data; made-up runs to try it (`crashmetrics.demo`); `crashmetrics-report` command |
| [`node_results`](node_results.md) | Head injury values and the vehicle pulse from one node of nodout, with the curves behind them |
| [`synthetic`](synthetic.md) | A toy full-width frontal crash with upper, middle and lower load paths and spot welds that writes LS-DYNA-style matsum, secforc, swforc, glstat, sleout and d3hsp; variants with known causes; nodout and rwforc writers |
| [`side_scoring`](side_scoring.md) | Euro NCAP 2026 side impact: AE-MDB, pole and far side scoring |
| [`euroncap_rating`](euroncap_rating.md) | Euro NCAP 2026 to 2028: Crash Protection total and stars from the four stages |
| [`whiplash`](whiplash.md) | BioRID NIC and Nkm, 2026 rear impact score |
| [`bncap_cop` and `bncap_rating`](bncap_cop.md) | Bharat NCAP child occupant protection and complete rating with safety assist |
| [`homologation`](homologation.md) | UN R94 / AIS-098, UN R95 / AIS-099, UN R135 and post-crash electrical safety checks |
| [`strength`](strength.md) | Homologation strength checks, named by Regulation and series: UN R14 09 (anchorages), R17 08 (seats, head restraints, luggage), R21 01 (interior fittings), R12 04 (steering, AIS-096) |
| [`intrusion`](intrusion.md) | Intrusion relative to the vehicle, node distances |
| [`correlation`](correlation.md) | ISO/TS 18571, CC rating, error measures |
| [`features`](features.md) | Signal shape features, feature tables, CSV / pandas / NumPy output |
| [`doe`](doe.md) | Latin hypercube, Halton, full factorial, Morris designs; LS-DYNA *PARAMETER cards |
| [`sensitivity`](sensitivity.md) | PRCC, Spearman, SRC and Morris sensitivity ranking |
| [`margins`](margins.md) | Distance to performance limits as continuous ML targets |
| [`materials`](materials.md) | Tensile tests: read (CSV, text, xlsx), clean, properties (E, Rp0.2, Rm, Ag, A); Lüders plateau, machine compliance; mean curve and scatter of several specimens; true stress, necking, plastic strain, Swift / Voce / Hockett-Sherby / Swift-Voce extrapolation, n and K; Cowper-Symonds and Johnson-Cook rate fits, strain-rate `*DEFINE_TABLE` with checks; the `*MAT_024` card in any unit system; GISSMO failure: failure curves from fracture tests with their paths (Hosford-Coulomb, Johnson-Cook, tabulated), instability from the forming limit curve, element size regularisation, damage along a path, `*MAT_ADD_DAMAGE_GISSMO` written, read and checked; read, check, convert and compare existing cards; single-element verification deck; material library |
| [`uncertainty`](uncertainty.md) | Monte Carlo scatter of inputs, probabilistic scores and star ratings |
| [`mcp_server`](mcp_server.md) | MCP server for AI assistants (⚠️ **data goes to AI server**): 41 read-only tools on the folders you share, data label, log of everything sent, demo data; `crashmetrics-mcp` command |
