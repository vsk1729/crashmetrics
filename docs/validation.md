# Validation

What every part of crashmetrics is checked against, in one place. Use
it to judge how far to trust a result before you validate it on your own
data, which you should always do (see the
[disclaimer](about/disclaimer.md)).

Everything listed here is a test in the repository's test suite and
runs on every change, on Python 3.10 to 3.13 with NumPy 1.24 and the
latest NumPy, and on Windows and macOS. The few checks that were done once during development, or
only on files that cannot be redistributed, are marked as such.

## Kinds of evidence

| Evidence | What it means | Strength |
| --- | --- | --- |
| **Real data** | Real test or solver data, with a result that someone else computed or that physics fixes | Strongest: the whole chain is checked, from file to number |
| **Independent implementation** | The same input run through another group's code gives the same number | Strong for the algorithm |
| **Protocol example** | A worked example printed in the protocol or standard is reproduced | Strong for scoring rules |
| **Closed form or hand calculation** | An exact formula, a calculation worked by hand, or a brute-force search | Shows the formula is coded correctly |
| **Synthetic truth** | Data generated from a model whose answer is known | Shows the analysis finds what was put in |

Limit values and tables are checked against the source document in
every scoring module; that is not repeated in each row below.

## Signals and generic criteria

| Function | Checked against | Evidence | Tests |
| --- | --- | --- | --- |
| CFC filter | Frequency response inside the SAE J211 corridor for every class and several sample rates; equal to the J211 recursion written out; zero phase | Closed form | `test_signals.py` |
| CFC filter, CFC 60 | NHTSA test 2320 (see [Pulse](#vehicle-pulse-energy-and-intrusion)) | Real data | `test_nhtsa.py` |
| HIC | Constant acceleration and triangle pulse optima to 1e-10; brute-force search over all window pairs; a second optimiser | Closed form | `test_hic.py`, `test_hic_exact.py`, `test_hic_reference.py` |
| HIC15, CFC 1000 | LS-DYNA head drop (helmeted Hybrid III): 194.60 against the study's own 195.24 (0.3 %) | Real data | `test_lsdyna_ascii.py`, `test_clearance.py` |
| 3 ms clip, exceedance curves | Constant, triangle and plateau pulses; brute-force reference on random signals, cumulative and continuous | Closed form | `test_acceleration.py` |

## Dummy injury criteria

| Criterion | Checked against | Evidence | Tests |
| --- | --- | --- | --- |
| DAMAGE | The model developers' reference implementation (UVA-CAB/DAMAGE 2.0) for the same input; modal solution of a coupled step | Independent implementation | `test_head.py` |
| BrIC | Hand calculation; critical values of the source paper (Takhounts 2013) | Hand calculation | `test_head.py` |
| BrIC | LS-DYNA head drop: the study's own value reproduced | Real data | `test_lsdyna_ascii.py` |
| Nij, neck loads, occipital condyle moment | FMVSS 208 intercepts; hand calculations for all four load cases and both dummy sizes | Hand calculation | `test_neck.py` |
| Peak neck moment | LS-DYNA pendulum test (secforc): the study's own value reproduced | Real data | `test_lsdyna_ascii.py` |
| Chest deflection, VC, THOR Rmax, abdomen, CTI | VC of a sinusoid; the five-point velocity exact for a cubic; THOR rib geometry; hand calculations | Closed form | `test_thorax.py` |
| Acetabulum force, iliac force drop | Hand calculations | Hand calculation | `test_pelvis.py` |
| Tibia Index, femur force-duration, knee slider | Hand calculations; brute-force search for the femur curve | Closed form | `test_lower_extremity.py` |
| Side dummy criteria (rib deflection, VC, abdominal and pubic force) | Sinusoid and hand calculations | Closed form | `test_side.py` |
| NIC, Nkm (whiplash) | Closed form and hand calculations | Closed form | `test_whiplash.py` |

!!! warning "Not yet checked on physical crash test data"
    No dummy criterion has yet been compared with the value a test lab
    reported for a physical vehicle crash test. See
    [What is not validated yet](#what-is-not-validated-yet).

## Scoring: Euro NCAP, Bharat NCAP, regulations

| Area | Checked against | Evidence | Tests |
| --- | --- | --- | --- |
| Pedestrian headform grid | Worked examples of both protocols: 10.554 of 18 points (VRU v11.4, 2023) and correction factor 1.120 (VRU Impacts v1.1, 2026) | Protocol example | `test_headform.py` |
| Pedestrian legforms, VRU total | Worked examples of both protocols (upper legform, femur, knee and tibia) | Protocol example | `test_legform.py` |
| Flex-PLI score and assessment interval | Hand calculations | Hand calculation | `test_flexpli.py` |
| AIS-100 checks | Limit values; hand cases | Hand calculation | `test_ais100.py` |
| Euro NCAP MPDB and full width | Hand-worked MPDB example; compatibility penalty examples of CP 007 | Protocol example, hand calculation | `test_frontal_scoring.py` |
| Euro NCAP sled and virtual testing | Thresholds of the Virtual Testing Protocol v1.0.2; a score example worked by hand | Hand calculation | `test_virtual_testing.py` |
| Euro NCAP side, pole, far side | Hand cases for bands, capping and modifiers | Hand calculation | `test_side_scoring.py` |
| Euro NCAP stars | Every threshold of every year at the limit and one point below; compensation, rounding and red region cases by hand; thresholds equal in the Euro NCAP (v10.1) and ANCAP (v10.0) editions | Hand calculation | `test_euroncap_rating.py` |
| Euro NCAP whiplash | Sliding scales, capping and seat scores by hand | Hand calculation | `test_whiplash.py` |
| Bharat NCAP adult occupant, rating | Frontal and side scores worked by hand; exceedance curves; balance, capping and qualifier rules | Hand calculation | `test_bncap.py`, `test_bncap_channels.py`, `test_bncap_report.py` |
| Bharat NCAP child occupant, complete rating | Clause by clause against AIS-197 Annexures V, VI and VIII, including the standard's own CRS installation example | Protocol example | `test_bncap_cop.py` |
| UN R94, R95, R135, EV safety | Limit values; hand cases at and around each limit | Hand calculation | `test_homologation.py` |
| UN R14, R17, R21, R12 strength checks | Loads from the tables; holding times of ramps and plateaus; anchorage positions against both R14 planes; interpolation at 373 N m; half-sine headform pulses with exact time above 80 g; cumulative against continuous 3 ms | Hand calculation | `test_strength.py` |

## Vehicle pulse, energy and intrusion

| Function | Checked against | Evidence | Tests |
| --- | --- | --- | --- |
| Pulse summary | **NHTSA test 2320** (1996 Dodge Neon, 56.5 km/h rigid barrier): peak 35.2 g, crush 740 mm at 78 ms, restitution 0.162, against 35.2 g, 740 mm, 78 ms and 0.163 that an independent project computed from the same channel | Real data, independent implementation | `test_nhtsa.py` |
| Pulse summary | **NHTSA test 4429** (1999 Lincoln Navigator into 1996 Dodge Neon, head-on): the velocity changes of the two cars are in the inverse ratio of their masses within 10 % (1.96 against 2.08), and both end at the common velocity of a plastic impact within 1 m/s | Real data | `test_nhtsa.py` |
| OLC | Constant deceleration; an independent numerical formulation; independent of sampling | Closed form | `test_pulse.py` |
| Integration, absorbed energy, crush metrics | Exact integrals; work done equals kinetic energy lost | Closed form | `test_energy.py` |
| Intrusion | Local deformation recovered exactly under rigid-body motion; with measurement noise | Synthetic truth | `test_intrusion.py` |

## LS-DYNA readers and run analysis

| Area | Checked against | Evidence | Tests |
| --- | --- | --- | --- |
| nodout, secforc | LS-DYNA R16 head drop and pendulum runs; HIC, BrIC and the neck moment of the study reproduced | Real data | `test_lsdyna_ascii.py` |
| rcforc, spcforc | LS-DYNA R14 plate buckling run | Real data | `test_lsdyna_ascii.py` |
| glstat, matsum | LS-DYNA R14.1.1 drop test | Real data | `test_lsdyna.py`, `test_quality.py` |
| d3hsp | LS-DYNA R14.1.1 file; expected values read from the raw file | Real data | `test_d3hsp.py` |
| binout | LS-DYNA R14 plate run: rcforc, glstat and matsum values equal to the ASCII files the same run wrote, spcforc to their 5 printed digits, entity order and titles equal; symbol tables agree with every record | Real data | `test_binout.py` |
| binout, LS-DYNA's converter | The ASCII files LS-DYNA's l2a converter wrote from four public binouts (run locally): the same numbers to the printed digits for nodout, glstat, matsum, rcforc, sleout, spcforc, swforc, deforc and abstat; the same 32 failed welds of 394 | Independent implementation (checked locally) | — |
| binout, whole run | The synthetic frontal crash as binout: energy ranking, section forces, spot weld failures, model quality sheet and energy checks equal to those from its ASCII files | Synthetic truth | `test_binout.py` |
| d3plot: displacements | Ball on a beam grid (LS-DYNA R10): z displacements of three nodes equal to the values LS-PrePost gives (published by the LS-PrePost-MCP project) to all printed digits | Real data, independent implementation | `test_d3plot.py` |
| d3plot: failure, stress, plastic strain | Projectile through a plate (LS-DYNA R14, double precision): 614 of 5664 elements deleted; no plastic strain above the material's failure strain of 0.8; von Mises stress never above the yield stresses | Real data | `test_d3plot.py` |
| d3plot: every output option | Files built word by word from the format description, for every option that changes the layout: each number read from its place, unknown layouts refused | Synthetic truth | `test_d3plot_layout.py` |
| d3plot, whole run | LS-DYNA R12 bolted joint against the binout of the same run: displacements, part energies and the axial beam force within 0.2 % of their peaks (interpolated between the output times); largest displacement and smallest thickness equal to published LS-PrePost values; shell energies add up to the part energies to seven digits | Real data, independent implementation (checked locally) | — |
| d3plot: intrusion map, hot spots, part tables, ML features | A toy footwell with prescribed deformation, strain and failure: every result equal to its formula, also with vehicle motion and freed nodes | Synthetic truth | `test_d3plot.py` |
| d3plot: section forces | The force inside a projectile (LS-DYNA R14) against mass × acceleration of its rear (0.05 %), the moment within 1 %; cantilevers of shells and solids (R9.2): the same shear in every section, moment = shear × lever (0.03 %, shells); free nodes of a beam grid (R10) in balance to 2.5 %; the made-up car gives back its secforc; bars and sheets with known stress. Locally: a bolted joint (R12) against its pull force (0.1 %), a tensile test (0.01 %), every free node of a plate (0.2 to 0.6 %). Not compared with a secforc of a real run | Real data, closed form, synthetic truth | `test_d3plot_sections.py` |
| d3plot: gap between parts | Random surfaces against every pair of triangles; known distances of blocks, sheets, wedges and beams; a real projectile before and after the impact. Not compared with another post-processor | Closed form, real data | `test_d3plot_gaps.py` |
| d3plot: pictures | Which element is in front: panels at every angle without holes, crossing panels, faces seen from the edge; values between the nodes exact for a plane; the outside of bricks, wedges and tetrahedra; the PNG decoded by the standard and compared | Closed form | `test_picture.py` |
| Made-up car (demo) | The intrusion map returns the prescribed intrusion (0.001 mm); part energies in the d3plot equal the matsum of the same run; the same welds fail as in swforc | Synthetic truth | `test_picture.py` |
| Head and pulse from nodout | A square-wave head pulse and a half-sine crash with exact speed, crush and delta-V; four unit systems; equal to the functions called step by step | Closed form | `test_node_results.py` |
| HTML report | Every main result equal to a direct call of its function, for the run and the baseline; the curves in the page turned back into numbers; the area under the wall force over the crush equal to the kinetic energy at the start (0.1 %), also with a ground wall; text and binout runs, and two unit systems, give the same report; every output alone; damaged files; hostile titles shown as text; no outside link, and a rule that blocks connections. Locally: 27 public LS-DYNA runs, and the page in Chrome (light, dark, phone, print) | Synthetic truth, real data (checked locally) | `test_report.py` |
| Other ASCII files (sleout, rwforc, sbtout, deforc, jntforc, abstat, rbdout, swforc) | Short files written in the solver's layout | Synthetic truth | `test_lsdyna_ascii.py` |
| Energy checks | Balanced and faulty energy histories | Synthetic truth | `test_energy_check.py` |
| Load paths | Synthetic frontal runs with a known cause; two real secforc runs compared | Synthetic truth, real data | `test_loadpath.py` |
| Spot welds | Synthetic runs with known failure times | Synthetic truth | `test_spotweld.py` |
| Why a run failed | Every known message in the layout of public logs; runs that are cut off, killed, stopped by hand or limited; MPP files; made-up instabilities in part energies, time step and added mass. Checked locally: real failed, killed and stopped runs of public projects, and 137 public run folders cut off at 13 points each (some hold the same run), with no false energy jump in a part | Synthetic truth, real data | `test_failure.py` |
| Model quality sheet | Synthetic runs with known faults; the real drop test files | Synthetic truth, real data | `test_quality.py` |
| Keyword mesh | Fixed, long and comma formats; round trip | Synthetic truth | `test_mesh.py` |
| Keyword decks: masses, centre of gravity, time step | LS-DYNA R14.1.1 ball drop deck: part masses, the model's centre of gravity and the smallest time step equal what the solver printed in its d3hsp (to its single-precision output). The factor of the linear bulk viscosity for solids is a formula test; the steps of 592 solids and 208 shells of an R12 bolted joint were compared once, locally (within 0.002 %) | Real data, closed form | `test_deck.py`, `test_deck_details.py` |
| Keyword decks: reading, checks, write-back | Four real decks (R14 drop and tube crush, a deck with one deliberate fault, an LS-PrePost 2024/R2 thermal deck with missing includes); unchanged write-back byte for byte; synthetic decks for every format, parameters, includes and edits | Real data, synthetic truth | `test_deck.py` |
| Keyword decks: loose parts | Small models with every kind of joint; gaps just below and above the tying distance, calculated by hand; the cell search against every pair. Locally: the public Yaris model (908 parts of the car, all joined; its joints, rigid bodies or contacts removed in turn). Not compared with the untied nodes that LS-DYNA lists | Synthetic truth, closed form | `test_deck_connections.py` |
| Keyword decks: unit conversion | Hand calculation per card type; two real decks to four systems and back; the material cards against `crashmetrics.materials`. Mass, centre of gravity, time step and speed are compared in every conversion. Locally: 838 public decks. No deck was solved in both unit systems | Closed form, real data | `test_deck_convert.py` |
| Bonnet clearance | 130 synthetic impacts with known bottoming; analytic geometry; the square-wave limit; the real head drop nodout | Synthetic truth, closed form, real data | `test_clearance.py` |
| MCP server | Every tool called through the protocol, in memory and as a separate process; numbers equal to the functions called directly; the faults of the demo data found; the dummy injuries of the demo test equal to those the Bharat NCAP scoring uses; the neck moment of a real pendulum run (MIT data) against the study's own value; paths, links and include files outside the shared folders refused; the data label on every tool, answer, error and documentation page; the log equal to what was sent | Synthetic truth, real data | `test_mcp_server.py`, `test_mcp_injuries.py` |
| ISO-MME | Hand-built containers of another project (pyisomme) in three encodings | Synthetic truth | `test_isomme.py` |

The binout reader was also checked on four further runs (LS-DYNA R9.3.1
to R12, SMP and MPP, single precision, up to 1501 states and 81 MB): node
coordinates equal the initial coordinates plus the displacements, glstat
totals equal the sum of their parts, matsum part energies add up to the
glstat internal energy, and every symbol table agrees with its records.
The d3plot reader was run on seventeen public runs (LS-DYNA R7.1 to R14
and a development version of 2024); its check of the reading passed on
all of them ([details](guides/d3plot.md#tested-with)).
Several readers were also run on real files whose licences do not allow
copying them into the repository (a full-width frontal crash with 394
spot welds, a hat section crush, a bolted joint and others). Those
checks are described in the guides and are not part of the test suite.

## Test versus CAE, materials, statistics

| Area | Checked against | Evidence | Tests |
| --- | --- | --- | --- |
| ISO/TS 18571 rating | objective-rating-metrics 1.3 (Vehicle Safety Institute, TU Graz): corridor, phase, magnitude, slope and overall rating equal to 1e-10 for three signal pairs, and its published examples | Independent implementation | `test_correlation.py` |
| CC rating, error measures | Scaled and shifted signals with known results | Closed form | `test_correlation.py` |
| Tensile evaluation, hardening, strain rate | Synthetic steels with a known law: every property and every fit must return the law | Synthetic truth | `test_materials_tensile.py`, `test_materials_hardening.py`, `test_materials_rate.py` |
| `*MAT_024` cards, unit conversion, card checks | Round trip; hand-written cards in all formats | Synthetic truth | `test_materials_card.py`, `test_materials_keyword.py` |
| GISSMO | Analytic stress states; fits return the generating criterion; damage of a constant state | Closed form, synthetic truth | `test_materials_gissmo.py` |
| DOE sampling | Values worked by hand; identical to SciPy's Halton during development | Hand calculation | `test_doe.py` |
| Sensitivity ranking | Exact cases; equal to SciPy and SALib during development | Closed form | `test_sensitivity.py` |
| Margins, probabilistic ratings | Hand cases | Hand calculation | `test_margins_uncertainty.py` |
| Features and batch tables | Signals with known features | Closed form | `test_features.py` |

## The examples

All 38 example scripts run in the test suite, and their printed output
must match the files shown in the guides character for character
(`test_examples.py`). So every number in the documentation is the
number the current code prints.

## What is not validated yet

Be aware of these gaps when you use the results:

- **Dummy criteria on physical crash tests.** HIC, Nij, chest
  deflection, femur loads and the others have not been compared with
  values a test lab reported for a real vehicle crash test. The real
  head and neck checks above are from simulations.
- **Published ratings.** No score has been compared with a published
  Euro NCAP or Bharat NCAP datasheet of a real car.
- **Solver runs of the generated cards.** The `*MAT_024` and GISSMO
  cards and the single-element deck are checked as text and against
  exact responses, not by running LS-DYNA. Decks edited by
  `crashmetrics.deck` are checked by reading them back, not by a run.
- **ASCII files without a real sample in the repository** (the row
  "Other ASCII files" above).
- **d3plot of a full vehicle.** None was found that is public, and none
  with rigid shells left out, thick shells or airbag particles. These
  layouts are only checked on files built from the format description.
  `D3plot.verify()` checks the reading on your own file.
- **Synthetic models.** The frontal crash, bonnet, footwell and car models are
  teaching models. They test the analysis, and they are not vehicle
  simulations.
- **Protocol versions.** Each module states the protocol version it
  implements; later versions are not covered until they are added.

## Real data in the repository

| Data | Source | Licence | Used for |
| --- | --- | --- | --- |
| NHTSA tests 2320 and 4429, vehicle accelerations | NHTSA Vehicle Crash Test Database, through an MIT-licensed repository | NHTSA public information; MIT | Pulse, CFC filter |
| Head drop and pendulum runs (LS-DYNA R16) | A helmet fit study | MIT | nodout, secforc, HIC, BrIC, neck moment |
| Drop test (LS-DYNA R14.1.1) | An LS-DYNA modelling project | MIT | glstat, matsum, d3hsp; its keyword deck |
| Tube crush deck (LS-DYNA R14 template) | The same LS-DYNA modelling project | MIT | Keyword deck reader, edits |
| Block on plate decks | An LS-PrePost automation project | MIT | Keyword deck checks |
| Plate buckling (LS-DYNA R14) | A plate buckling study | MIT | binout, rcforc, spcforc, glstat, matsum; its main keyword deck (LS-PrePost 2024/R2) |
| Ball on a beam grid (LS-DYNA R10), projectile through a plate (LS-DYNA R14) | Ansys example-data | MIT | d3plot |
| Cantilevers of shells and solids (LS-DYNA R9.2) | Test data of lasso-python | BSD-3-Clause | d3plot |
| ISO-MME containers | pyisomme | MIT | ISO-MME reader |

Each folder under `tests/data/` has a README with the exact source,
commit and licence file.

## Run it yourself

```bash
git clone https://github.com/vsk1729/crashmetrics
cd crashmetrics
python -m pip install -e ".[dev]"
python -m pytest
```

If a result differs from your own validated tool or from a protocol,
please open an issue on
[GitHub](https://github.com/vsk1729/crashmetrics/issues) with the input
and the expected value.
