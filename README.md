# crashmetrics

[![PyPI](https://img.shields.io/pypi/v/crashmetrics)](https://pypi.org/project/crashmetrics/)
[![Python](https://img.shields.io/pypi/pyversions/crashmetrics)](https://pypi.org/project/crashmetrics/)
[![Tests](https://github.com/vsk1729/crashmetrics/actions/workflows/tests.yml/badge.svg)](https://github.com/vsk1729/crashmetrics/actions/workflows/tests.yml)
[![Docs](https://github.com/vsk1729/crashmetrics/actions/workflows/docs.yml/badge.svg)](https://vsk1729.github.io/crashmetrics/)
[![Coverage](https://img.shields.io/endpoint?url=https%3A%2F%2Fvsk1729.github.io%2Fcrashmetrics%2Fcoverage.json)](https://github.com/vsk1729/crashmetrics/actions/workflows/tests.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/vsk1729/crashmetrics/blob/main/LICENSE)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23806423.svg)](https://doi.org/10.5281/zenodo.23806423)

**For crash CAE engineers: Euro NCAP and Bharat NCAP scores, dummy injury criteria and LS-DYNA material cards, in Python.**

[![Four results from the crashmetrics examples: the HIC15 window of a headform pulse, where a car loses Bharat NCAP points, a tensile test turned into a *MAT_024 curve, and Hosford-Coulomb against Johnson-Cook GISSMO failure curves](https://raw.githubusercontent.com/vsk1729/crashmetrics/main/docs/assets/overview.png)](https://vsk1729.github.io/crashmetrics/)

Open-source Python for automotive crash safety calculations: injury
criteria, Euro NCAP and Bharat NCAP scoring, pedestrian protection
(with bonnet clearance and bottoming out), homologation checks, test-versus-CAE correlation, LS-DYNA keyword deck checks, d3plot, binout and ASCII output readers,
intrusion maps, energy and model quality checks, load path and spot weld analysis across runs.
One command turns a run folder into [one HTML report](#a-crash-run-as-one-html-page).
An optional MCP server lets an AI assistant use all of this on your runs.

**Your data:** crashmetrics works offline and sends nothing. The one
exception is the optional [MCP server for AI assistants](https://vsk1729.github.io/crashmetrics/guides/mcp-server/):
its answers go to the server of your AI company. It is marked everywhere with
![Data label: data goes to AI server](https://img.shields.io/badge/DATA%20LABEL-DATA%20GOES%20TO%20AI%20SERVER-c62828)

**Documentation: <https://vsk1729.github.io/crashmetrics/>**, with
step-by-step guides, runnable examples, the full API reference and the
[protocol notes](https://vsk1729.github.io/crashmetrics/protocol-notes/)
(every interpretation the package makes).

**Development status:** alpha. Validate results against the official
protocol; the package does not certify regulatory compliance.

## Install

```bash
python -m pip install crashmetrics
```

Python 3.10 or later; the only dependency is NumPy 1.24 or later. For the
[MCP server](https://vsk1729.github.io/crashmetrics/guides/mcp-server/) (data goes to AI server!)
install `"crashmetrics[mcp]"` instead.

## A crash run as one HTML page

```bash
crashmetrics-report --demo crash-demo --open      # made-up runs, to try it
crashmetrics-report runs/loop12 --baseline runs/loop11
```

[![Top of the report: two made-up cars at 100 ms with the plastic strain in colour, a time ruler, the findings and the main results of both runs](https://raw.githubusercontent.com/vsk1729/crashmetrics/main/docs/assets/report.png)](https://vsk1729.github.io/crashmetrics/sample-report.html)

**[Open the live sample](https://vsk1729.github.io/crashmetrics/sample-report.html)**, press Play, and move
over a curve: the time cursor runs through every chart, and the car shows
that moment. The report has the model check, energies, load paths, spot
welds, vehicle pulse with G-S and F-S curves, HIC against the limits,
strain, failed elements and the intrusion map, each if the run has the data,
and both runs side by side with `--baseline`. It is one file, written on
your computer; it loads nothing and sends nothing. [The report guide](https://vsk1729.github.io/crashmetrics/guides/html-report/)

## What it covers

| Area | Highlights | Guide |
| --- | --- | --- |
| Signals | SAE J211 CFC filter, resultants, unit conversion, HIC (grid search or exact maximum, [verified](https://vsk1729.github.io/crashmetrics/guides/hic-accuracy/)), peak, 3 ms clip, exceedance curves | [Signals](https://vsk1729.github.io/crashmetrics/guides/signals/) |
| Pedestrian (Euro NCAP) | Headform grid with correction factor, blue / default-red / A-pillar points; aPLI, upper legform, total VRU score | [Headform](https://vsk1729.github.io/crashmetrics/guides/pedestrian-headform/), [Legforms](https://vsk1729.github.io/crashmetrics/guides/pedestrian-legforms/) |
| Bonnet clearance | Free space under every headform point to the hard parts, from the keyword mesh; space a HIC target needs; each impact's nodout: bottoming out, its time, hard part and residual energy, or a stiff bonnet; a map of why each point is red, points lost per cause, two design loops compared | [Bonnet clearance](https://vsk1729.github.io/crashmetrics/guides/bonnet-clearance/) |
| Pedestrian (India) | AIS-100 compliance: Flex-PLI and legacy legform, upper legform, HIC1000 / HIC1700 zones; Flex-PLI assessment interval and Euro NCAP Flex-PLI score | [Flex-PLI and AIS-100](https://vsk1729.github.io/crashmetrics/guides/flexpli-ais100/) |
| Frontal dummies | DAMAGE, BrIC, neck loads, Nij, R94 limits, chest deflection, VC, CTI, THOR Rmax and abdomen, acetabulum, iliac force drop, femur, Tibia Index, knee slider | [Frontal criteria](https://vsk1729.github.io/crashmetrics/guides/frontal-dummy-criteria/) |
| Euro NCAP 2026 | MPDB (20 points) and full width (10 points) with modifiers and the compatibility penalty; sled and virtual testing (VTC: model quality, ISO/TS 18571 validation, 10 points); side impact AE-MDB (15), pole (10) and far side (10) | [MPDB and full width](https://vsk1729.github.io/crashmetrics/guides/euroncap-frontal/), [Virtual testing](https://vsk1729.github.io/crashmetrics/guides/euroncap-virtual-testing/), [Side and far side](https://vsk1729.github.io/crashmetrics/guides/euroncap-side/) |
| Euro NCAP stars (2026 to 2028) | The 100 points of Crash Protection from all crash tests, red critical body regions, stars from the four stages for the year of the rating, points from an adjacent stage, and what one more star needs | [Euro NCAP stars](https://vsk1729.github.io/crashmetrics/guides/euroncap-stars/) |
| Homologation | UN R94 / AIS-098, UN R95 / AIS-099 and UN R135 pass/fail per requirement with clause and utilisation; strength checks named by Regulation and series: R14 09 anchorages, R17 08 seats and head restraints, R21 01 interior fittings, R12 04 steering (AIS-096); post-crash electrical safety (voltage, energy, IPXXB, isolation, electrolyte, REESS, fire) | [Homologation](https://vsk1729.github.io/crashmetrics/guides/homologation/), [Strength checks](https://vsk1729.github.io/crashmetrics/guides/strength-checks/) |
| Whiplash | BioRID NIC and Nkm; 2026 rear impact score (front seat geometry and medium/high sled pulses with capping, rear seats; 5 points) | [Rear impact](https://vsk1729.github.io/crashmetrics/guides/whiplash/) |
| Bharat NCAP | AIS-197 (2023 edition, ratings to September 2027) ODB frontal and MDB side scores, ES-2 criteria, pole test, star rating; scores straight from dummy channels or ISO-MME; named modifiers; scorecard with point losses and the next star; child occupant protection (Q1.5/Q3 dynamic, CRS installation, vehicle based); safety assist star qualifiers | [Bharat NCAP](https://vsk1729.github.io/crashmetrics/guides/bharat-ncap/), [Child occupant and rating](https://vsk1729.github.io/crashmetrics/guides/bharat-ncap-cop/) |
| Intrusion | Pedal, steering column, A-pillar, footwell intrusion relative to the vehicle (best-fit frame of reference nodes), one node or ground; dynamic and static; survival space between nodes | [Intrusion](https://vsk1729.github.io/crashmetrics/guides/intrusion/) |
| Vehicle | OLC, delta-V, rebound, crush, absorbed energy, CFE, SEA | [Pulse and energy](https://vsk1729.github.io/crashmetrics/guides/pulse-energy/) |
| Materials | Tensile tests from machine exports (CSV, text, xlsx): fracture cut, smoothing, toe correction; E, Rp0.2, Rm, Ag, A; Lüders plateau, machine compliance, mean curve and scatter of several specimens; true stress, necking, Swift / Voce / Hockett-Sherby / Swift-Voce extrapolation, n and K; Cowper-Symonds / Johnson-Cook rate fits and checked strain-rate `*DEFINE_TABLE`; the complete `*MAT_024` card in mm-ms-kg, mm-s-t, mm-s-kg or m-s-kg; GISSMO failure: failure strain against triaxiality from fracture tests and their paths (Hosford-Coulomb, Johnson-Cook, tabulated), instability from the FLC, element size regularisation, `*MAT_ADD_DAMAGE_GISSMO` written, read and checked; read, check, convert and compare existing cards, single-element verification, material library | [Material cards](https://vsk1729.github.io/crashmetrics/guides/material-cards/), [GISSMO](https://vsk1729.github.io/crashmetrics/guides/gissmo/) |
| Data formats | ISO-MME (ISO/TS 13499) read and write for test and simulation channels | [Virtual testing](https://vsk1729.github.io/crashmetrics/guides/euroncap-virtual-testing/), [Loading data](https://vsk1729.github.io/crashmetrics/getting-started/loading-data/) |
| LS-DYNA | binout reader (every output, several files, restarts; run folders with binout only work in every analysis), `crashmetrics-binout`; ASCII output readers (nodout, rcforc, sleout, secforc, rwforc, sbtout, deforc, jntforc, abstat, rbdout, spcforc, swforc), `crashmetrics-ascii` to CSV; glstat / matsum energy checks, d3hsp run summary, `crashmetrics-energy` command | [binout](https://vsk1729.github.io/crashmetrics/guides/binout/), [ASCII output](https://vsk1729.github.io/crashmetrics/guides/lsdyna-ascii/), [LS-DYNA energy](https://vsk1729.github.io/crashmetrics/guides/lsdyna-energy/) |
| Whole model (d3plot) | Intrusion map of the toe board, dash or door relative to the vehicle (table, CSV, SVG); PNG pictures of the deformed car without a post-processor; failed elements and plastic strain per part, when and where; strain hot spots; two runs part by part; one feature row per run or the fields on the mesh for ML; files for ParaView; the reading checked on your own file; `crashmetrics-d3plot` | [d3plot](https://vsk1729.github.io/crashmetrics/guides/d3plot/) |
| Section force after the run | Cut any part with any plane in a finished d3plot: force, moment, area and load split where no cross-section was planned; shells, solids, beams; `crashmetrics-d3plot --section` | [Section force](https://vsk1729.github.io/crashmetrics/guides/section-force/) |
| Gap between parts | Closest distance over time, surface to surface with the sheet thickness: engine to toe board, battery to sill; place, first contact, which part comes near first; `crashmetrics-d3plot --gap` | [Gap](https://vsk1729.github.io/crashmetrics/guides/part-gap/) |
| Keyword decks | Read a deck with every include and `*PARAMETER` (fixed, long, comma formats); parts with mass and centre of gravity, time step and mass scaling estimate before the run; missing includes and IDs, duplicates, parts in no contact, welds without a tied contact; load case summary and whether the outputs give what the analyses need; edits written back with only the edited fields changed, DOE variants; `crashmetrics-deck` command | [Keyword decks](https://vsk1729.github.io/crashmetrics/guides/keyword-decks/) |
| Loose parts | Parts, and pieces of parts, that no shared node, rigid body, joint, weld or tied contact holds; tied contacts are checked for distance, so a weld that does not reach its sheet is found; `crashmetrics-deck --loose` | [Loose parts](https://vsk1729.github.io/crashmetrics/guides/loose-parts/) |
| Units of a whole deck | Convert every file of a deck between unit systems (mm-ms-kg, mm-s-t, m-s-kg ...): curves by what uses them, logarithmic rates, parameters, includes; everything whose unit is not known is listed, never guessed; `crashmetrics-deck --convert` | [Unit conversion](https://vsk1729.github.io/crashmetrics/guides/unit-conversion/) |
| Load paths | Energy absorbed per part and group (matsum), section forces (secforc), load split between upper, middle and lower paths, crush sequence check, baseline against variant with the culprit parts, energy matrix of many runs; a synthetic frontal crash (matsum, secforc, swforc, glstat, sleout, d3hsp) to try it without a solver | [Load paths](https://vsk1729.github.io/crashmetrics/guides/load-paths/) |
| Spot welds | Failed and critical welds from swforc, utilisation against force limits, failure sequence and unzipping bursts, new and earlier failures against a baseline | [Spot weld failure](https://vsk1729.github.io/crashmetrics/guides/spot-welds/) |
| Model quality | One pass/fail sheet per run from d3hsp, glstat, matsum and sleout: termination, mass and centre of gravity against targets, added mass, time step and smallest elements, energy balance, negative contact energy; runs side by side | [Model quality](https://vsk1729.github.io/crashmetrics/guides/model-quality/) |
| Why did my run fail? | The likely cause, the part to look at first and what to check, from the messages (messag, mes0000, d3hsp, job output), energies, time step and added mass; says what LS-DYNA states and what is only concluded; `crashmetrics-why` | [Why did my run fail?](https://vsk1729.github.io/crashmetrics/guides/why-run-failed/) |
| HTML report | One command, one offline HTML file per run: findings, main results, events in time, every chart with one time cursor, pictures of the crash, intrusion map, comparison with a baseline; prints to PDF; `crashmetrics-report` | [HTML report](https://vsk1729.github.io/crashmetrics/guides/html-report/) |
| Test vs CAE | ISO/TS 18571 rating (corridor, phase, magnitude, slope) and grade, corridor and cross-correlation (CC) rating, peak / timing / RMSE / Sprague & Geers / Russell errors | [Test-versus-CAE correlation](https://vsk1729.github.io/crashmetrics/guides/test-cae-correlation/) |
| Analytics and ML | Batch runs into tables; signal shape features, criteria and design parameters per run as a training set; DOE sampling (Latin hypercube, Halton, Morris) with LS-DYNA parameters; margins to limits as targets; sensitivity ranking (PRCC, Morris); probabilistic star ratings (Monte Carlo) | [Batch and analytics](https://vsk1729.github.io/crashmetrics/guides/batch-analytics/), [ML features](https://vsk1729.github.io/crashmetrics/guides/ml-features/), [DOE and sensitivity](https://vsk1729.github.io/crashmetrics/guides/doe-sensitivity/) |
| AI assistants (MCP) ⚠️ **data goes to AI server** | An MCP server with 41 tools for Claude Desktop, Claude Code, VS Code, Cursor and others: ask in plain words, crashmetrics calculates; reads only the folders you share and changes nothing; a log of everything sent; demo data; `crashmetrics-mcp` | [Ask an AI](https://vsk1729.github.io/crashmetrics/guides/mcp-server/) |

## Quick examples

```python
from crashmetrics.lsdyna import read_nodout
from crashmetrics.pedestrian import calculate_hic, check_flexpli, hic_colour
from crashmetrics.signals import cfc_filter, resample_uniform, resultant, to_g, to_seconds

# HIC15 from an LS-DYNA nodout (mm-ms-kg): resample, filter each axis, then the resultant
nodout = read_nodout("run01/nodout", ids=[1001])            # headform CG node
t_s = to_seconds(nodout.time, "ms")
axes = []
for c in "xyz":
    t, a = resample_uniform(t_s, to_g(nodout.channel(f"{c}_acceleration"), "mm/ms^2"),
                            sample_rate=10_000.0)
    axes.append(cfc_filter(t, a, cfc=1000))
hic = calculate_hic(t, resultant(*axes), window_ms=15.0)
print(hic.value, hic_colour(hic.value))          # Euro NCAP headform colour

# AIS-100 Rev.1 Flex-PLI check (peaks in N m and mm)
check = check_flexpli(tibia_moment=300, mcl=20, acl=6, pcl=5)
print(check.passed, check.worst, check.utilisation)
```

Bharat NCAP star rating, Euro NCAP MPDB score, legform grids and more
are in the [guides](https://vsk1729.github.io/crashmetrics/guides/).

## Ask an AI about your runs (MCP server)

![Data label: data goes to AI server](https://img.shields.io/badge/DATA%20LABEL-DATA%20GOES%20TO%20AI%20SERVER-c62828)

> ⚠️ **DATA LABEL: DATA GOES TO AI SERVER.** crashmetrics calculates on your
> computer, but **every answer of these tools goes to your AI app, and the app
> sends it to the server of its AI company** (unless the app runs its AI model
> on your own computer).
>
> - **Sent:** the answers: file, part and contact names, IDs, masses,
>   energies, forces, strains, curve values, scores, and the card lines you ask
>   for.
> - **Not sent:** the files themselves, and anything outside the folders you
>   share.
> - **Do not share folders with confidential data** unless your company has
>   approved that AI service.

[![Your computer holds the shared folder, crashmetrics and the AI app. The answers cross to the AI server: names, IDs, numbers and curves](https://raw.githubusercontent.com/vsk1729/crashmetrics/main/docs/assets/mcp-data-label.png)](https://vsk1729.github.io/crashmetrics/guides/mcp-server/)

You ask in plain words, the assistant picks a tool, crashmetrics calculates,
and the assistant explains the numbers.

**1. Install** (Python 3.10 or later):

```bash
python -m pip install "crashmetrics[mcp]"
```

**2. Make data to try it with**: four runs, a deck with mistakes and a dummy
test, all made up, nothing confidential:

```bash
crashmetrics-mcp --demo crash-demo
```

(If your computer does not find `crashmetrics-mcp`, write
`python -m crashmetrics.mcp_server` instead, here and in step 3.)

**3. Print the settings** for your AI app, with the right paths for your
computer:

```bash
crashmetrics-mcp --share-with-ai crash-demo --print-config
```

`--share-with-ai` names the folder whose results may go to the AI. The server
reads nothing else, and never writes, changes or deletes a file (except the log,
if you ask for one).

**4. Connect your AI app:**

| App | What to do |
| --- | --- |
| Claude Desktop | Settings → Developer → Edit Config: paste the first block, save, quit the app fully and start it again |
| Claude Code | Run the printed line `claude mcp add crashmetrics -- ...` once |
| VS Code | Paste the second block into `.vscode/mcp.json` |
| Cursor | Paste the first block into `.cursor/mcp.json` |

**5. Ask**, for example:

- *Which runs and decks do I have in crashmetrics?*
- *Can I submit decks/tube.k tonight? Show me the cards to correct.*
- *Can I trust loop 3?*
- *Compare loop 2 with loop 1. Which parts and welds cause the change?*
- *HIC15 and 3 ms clip of the driver's head in loop 1?*
- *Why did my last run fail, and which part do I look at first?*
- *Neck, chest and legs of the driver in the test: which limit is closest?*
- *How far does the toe board move in, relative to the rear floor?*
- *How well does the B-pillar pulse of loop 1 match the test?*
- *How many Bharat NCAP points do I win if chest compression drops from 32 to 28 mm?*
- *What data did you send?*

**See what was sent, or stop it:** add `--log sent.txt` in step 3 to keep a copy
of every answer, word for word. To stop, remove `crashmetrics` from the
settings of the app and restart it.

All 41 tools with what each one sends, your own data, unit systems, safety and
help when it does not start: [the MCP guide](https://vsk1729.github.io/crashmetrics/guides/mcp-server/).

## Why did my run fail?

```bash
crashmetrics-why runs/loop12
```

It names the cause LS-DYNA gives, the part behind the elements and nodes in
the messages, what the energies, the time step and the added mass show, and
what to check: [the guide](https://vsk1729.github.io/crashmetrics/guides/why-run-failed/).
Works offline.

## Runnable examples

The [`examples/`](https://github.com/vsk1729/crashmetrics/tree/main/examples)
folder has 44 scripts, one per topic, from `01_signals_hic.py` to
`44_section_and_gap.py`, with synthetic data except the seven LS-DYNA
examples, which read real output files and decks. The test suite checks that
each one still prints exactly its documented output.

```bash
python examples/07_bharat_ncap.py
```

## Where the numbers come from

Formulas and limits come from publicly available protocols and
standards: Euro NCAP (assessment protocols, CP 005, CP 007), Bharat NCAP
(AIS-197), AIS-100, UN R94 and R127, UN GTR 9, FMVSS 208, SAE J211 and
published research. The tests reproduce the protocols' own worked
examples where they give one, and check other formulas against hand
calculations and closed-form solutions.

## Citing

If you use crashmetrics in your work, please cite it (Zenodo,
[doi:10.5281/zenodo.23806423](https://doi.org/10.5281/zenodo.23806423);
the "Cite this repository" button on GitHub gives the reference from
`CITATION.cff`).

## Contributing

Issues and pull requests are welcome, from code and test data to
protocol corrections. Start with
[CONTRIBUTING.md](https://github.com/vsk1729/crashmetrics/blob/main/CONTRIBUTING.md)
(setup, coding standards, how to add a criterion, an LS-DYNA reader or
an example, and the pull request checklist); see
[Development and releases](https://vsk1729.github.io/crashmetrics/about/development/)
for the checks CI runs, and the
[changelog](https://github.com/vsk1729/crashmetrics/blob/main/CHANGELOG.md)
for what changed.

## Validation

The [Validation](https://vsk1729.github.io/crashmetrics/validation/)
page lists what every function is checked against: protocol worked
examples, independent implementations (ISO/TS 18571, DAMAGE), closed
forms, real LS-DYNA output and real NHTSA crash test signals. It also
lists what is not validated yet.

## Disclaimer and trademarks

crashmetrics is an engineering calculation aid and an independent
open-source project. It is not affiliated with, endorsed by or sponsored
by Ansys, Euro NCAP, Bharat NCAP, ARAI, UNECE, ISO, PDB or any other organisation
whose software, file formats, protocols or regulations it refers to.
LS-DYNA, LS-PrePost, Ansys, Euro NCAP, ANSA, HyperMesh and PRIMER are
trademarks or registered trademarks of their respective owners, used here
only to describe compatibility; so are Claude, Visual Studio Code and Cursor. The LS-DYNA readers were written from the
text layout of output files, the binout reader from the binary layout of
binout files (worked out from public files), the d3plot reader from the
publisher's public description of the format, and the keyword deck reader
from the keyword file format; no LS-DYNA code or documentation, and no
code of other d3plot, binout or keyword readers, is included.

## License

MIT. See the [LICENSE](https://github.com/vsk1729/crashmetrics/blob/main/LICENSE) file.

The real LS-DYNA files (output and keyword decks) and ISO-MME files in `tests/data/` come from other
projects under the MIT licence (one under BSD-3-Clause) and keep their own copyright notices: each folder
has its licence file and a README naming the source and commit. The
NHTSA crash test signals are public information of the NHTSA Vehicle
Crash Test Database, copied from an MIT-licensed project.
