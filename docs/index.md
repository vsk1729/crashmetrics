# crashmetrics

**For crash CAE engineers: Euro NCAP and Bharat NCAP scores, dummy injury criteria and LS-DYNA material cards, in Python.**

![Four results from the crashmetrics examples: the HIC15 window of a headform pulse, where a car loses Bharat NCAP points, a tensile test turned into a *MAT_024 curve, and Hosford-Coulomb against Johnson-Cook GISSMO failure curves](assets/overview.png)

**Open-source Python for automotive crash safety calculations:** injury
criteria, Euro NCAP and Bharat NCAP scoring, pedestrian protection
(with bonnet clearance and bottoming out), homologation checks, test-versus-CAE correlation, LS-DYNA keyword deck checks, d3plot, binout and ASCII output readers,
intrusion maps, energy and model quality checks, load path and spot weld analysis across runs, all in one package.
One command turns a run folder into [one HTML report](guides/html-report.md): [open the live sample](sample-report.html).
An optional MCP server lets an AI assistant use it on your runs.

```bash
pip install crashmetrics
```

!!! warning "Alpha software"
    crashmetrics is an engineering calculation aid. Validate its results
    against the official protocol you assess to; it does not certify
    regulatory compliance. See [Protocol notes](protocol-notes.md) for
    every interpretation the package makes.

!!! danger "Your data: only the MCP server sends any"
    crashmetrics works offline and sends nothing. The one exception is the
    optional [MCP server for AI assistants](guides/mcp-server.md).
    **DATA LABEL: DATA GOES TO AI SERVER.** Its answers go to your AI app and
    from there to the server of the AI company.

## A crash run as one HTML page

```bash
crashmetrics-report runs/loop12 --baseline runs/loop11
```

[![Top of the report: two made-up cars at 100 ms with the plastic strain in colour, a time ruler, the findings and the main results of both runs](assets/report.png)](sample-report.html)

[Open the live sample](sample-report.html), press Play and move over a
curve. How to make yours: [the report guide](guides/html-report.md).

## What it covers

| Area | What you can calculate | Guide |
| --- | --- | --- |
| Signals | SAE J211 CFC filtering, resultants, unit conversion, resampling, HIC (grid search or exact maximum, [verified](guides/hic-accuracy.md)), peak, 3 ms clip | [Signals](guides/signals.md) |
| Pedestrian (Euro NCAP) | Headform grid score with correction factor, blue / default-red / A-pillar points; aPLI and upper legform grids; total VRU score | [Headform](guides/pedestrian-headform.md), [Legforms](guides/pedestrian-legforms.md) |
| Bonnet clearance | Free space under every headform point from the mesh; bottoming out, its time and hard part, or a stiff bonnet, from each impact's nodout; why each point is red | [Bonnet clearance](guides/bonnet-clearance.md) |
| Pedestrian (India) | AIS-100 compliance: Flex-PLI and legacy legform limits, upper legform, HIC1000 / HIC1700 zones; Flex-PLI assessment interval and Euro NCAP Flex-PLI score | [Flex-PLI and AIS-100](guides/flexpli-ais100.md) |
| Frontal dummies | DAMAGE, BrIC, neck loads, Nij, R94 limits, chest deflection, VC, CTI, THOR Rmax and abdomen, acetabulum, iliac force drop, femur, Tibia Index, knee slider | [Frontal criteria](guides/frontal-dummy-criteria.md) |
| Euro NCAP 2026 | MPDB (20 points) and full width (10 points) scores with modifiers and the compatibility penalty; sled and virtual testing (VTC, 10 points); side impact AE-MDB (15), pole (10) and far side (10) | [MPDB and full width](guides/euroncap-frontal.md), [Virtual testing](guides/euroncap-virtual-testing.md), [Side and far side](guides/euroncap-side.md) |
| Euro NCAP stars (2026 to 2028) | Crash Protection total, red critical body regions and stars from the four stages, and what one more star needs | [Euro NCAP stars](guides/euroncap-stars.md) |
| Homologation | UN R94 / AIS-098, UN R95 / AIS-099, UN R135 and post-crash electrical safety, pass/fail per requirement; strength checks R14, R17, R21, R12 by series | [Homologation](guides/homologation.md), [Strength checks](guides/strength-checks.md) |
| Whiplash | BioRID NIC and Nkm; 2026 rear impact score, 5 points | [Rear impact](guides/whiplash.md) |
| Bharat NCAP | AIS-197 (2023 edition, ratings to September 2027) adult occupant scoring (ODB frontal, MDB side), pole test, star rating; scores from dummy channels or ISO-MME, named modifiers, scorecard; child occupant protection; safety assist star qualifiers | [Bharat NCAP](guides/bharat-ncap.md), [Child occupant and rating](guides/bharat-ncap-cop.md) |
| Intrusion | Pedal, steering column, A-pillar and footwell intrusion relative to the vehicle; dynamic and static; survival space; maps of whole panels from d3plot | [Intrusion](guides/intrusion.md), [d3plot](guides/d3plot.md) |
| Vehicle | OLC, delta-V, rebound, dynamic crush, crash box energy, CFE, SEA | [Pulse and energy](guides/pulse-energy.md) |
| Materials | Tensile tests from machine exports: cleaning and E, Rp0.2, Rm, Ag, A; Lüders plateau, machine compliance, mean curve of several specimens; necking and extrapolated hardening curve (Swift, Voce, ...), n and K; strain-rate fits and checked `*DEFINE_TABLE`; the complete `*MAT_024` card in any unit system; GISSMO failure from fracture tests (Hosford-Coulomb failure curve, FLC instability, element size regularisation) and `*MAT_ADD_DAMAGE_GISSMO`; checking, converting and comparing existing cards; material library | [Material cards](guides/material-cards.md), [GISSMO](guides/gissmo.md) |
| Data formats | ISO-MME (ISO/TS 13499) read and write | [Virtual testing](guides/euroncap-virtual-testing.md) |
| LS-DYNA | binout reader (every output, as the ASCII readers return it), `crashmetrics-binout`; ASCII output readers (nodout, rcforc, sleout, secforc, rwforc, sbtout, abstat and more), `crashmetrics-ascii` to CSV; glstat / matsum energy balance checks, d3hsp run summary, `crashmetrics-energy` command | [binout](guides/binout.md), [ASCII output](guides/lsdyna-ascii.md), [LS-DYNA energy](guides/lsdyna-energy.md) |
| Whole model (d3plot) | Intrusion maps, pictures of the deformed car, failed elements, plastic strain and hot spots per part, two runs side by side, features and mesh fields for ML, ParaView files; `crashmetrics-d3plot` | [d3plot](guides/d3plot.md) |
| Section force after the run | Cut any part with any plane in a finished d3plot: force, moment, load split where no section was planned; `crashmetrics-d3plot --section` | [Section force](guides/section-force.md) |
| Gap between parts | Closest distance over time, such as engine to toe board or battery to sill, with place and first contact; `crashmetrics-d3plot --gap` | [Gap](guides/part-gap.md) |
| Keyword decks | Includes and parameters read; mass, centre of gravity and time step before the run; missing IDs, duplicates, contacts; load case and output requirements; edits and DOE variants | [Keyword decks](guides/keyword-decks.md) |
| Loose parts | Parts and pieces of parts that are joined to nothing, with the distance of tied contacts checked; `crashmetrics-deck --loose` | [Loose parts](guides/loose-parts.md) |
| Units of a whole deck | Every file of a deck in other units; what is not known is listed, never guessed; `crashmetrics-deck --convert` | [Unit conversion](guides/unit-conversion.md) |
| Load paths | Part energies and section forces: energy ranking, load split, crush sequence, culprit parts between runs; synthetic frontal runs to try it | [Load paths](guides/load-paths.md) |
| Spot welds | Failed and critical welds from swforc, failure sequence and bursts, new failures against a baseline | [Spot weld failure](guides/spot-welds.md) |
| Model quality | One pass/fail sheet per run: termination, mass, added mass, time step, energy balance, contact energies | [Model quality](guides/model-quality.md) |
| Why did my run fail? | The likely cause, the part to look at first and what to check, from messages, energies, time step and added mass; `crashmetrics-why` | [Why did my run fail?](guides/why-run-failed.md) |
| HTML report | One command, one offline HTML file per run with every chart, pictures of the crash, HIC against the limits, intrusion map and the comparison with a baseline; `crashmetrics-report` | [HTML report](guides/html-report.md) |
| Test vs CAE | ISO/TS 18571 rating and grade, corridor and cross-correlation (CC) rating, peak, timing and RMSE errors | [Test-versus-CAE correlation](guides/test-cae-correlation.md) |
| Analytics and ML | Batch runs into tables; signal shape features, criteria and design parameters per run as a training set; DOE sampling, margins as targets, sensitivity ranking, probabilistic star ratings | [Batch and analytics](guides/batch-analytics.md), [ML features](guides/ml-features.md), [DOE and sensitivity](guides/doe-sensitivity.md) |
| AI assistants (MCP) ⚠️ **data goes to AI server** | Ask Claude Desktop, Claude Code, VS Code, Cursor and others about your runs in plain words: 41 tools that read only the folders you share; a log of everything sent; `crashmetrics-mcp` | [Ask an AI](guides/mcp-server.md) |

## A first taste

```python
from crashmetrics.pedestrian import check_flexpli, hic_colour

hic_colour(620)                                   # Euro NCAP headform colour
# 'green'
check_flexpli(tibia_moment=300, mcl=20, acl=6, pcl=5).passed   # AIS-100 Rev.1
# True
```

A full Bharat NCAP rating from dummy results takes about 30 lines; see
the [Bharat NCAP guide](guides/bharat-ncap.md).

## How to use these docs

1. **[Getting started](getting-started/installation.md)**: install, run a
   first calculation, load your own test or CAE data, and learn the units
   and sign conventions.
2. **[Guides](guides/index.md)**: one step-by-step page per load case,
   each built around a runnable example with its real output.
3. **[Protocol notes](protocol-notes.md)**: where a protocol is
   ambiguous or silent, what crashmetrics does and why.
4. **[Validation](validation.md)**: what every function is checked
   against, and what is not validated yet.
5. **[API reference](reference/index.md)**: every function, parameter and
   result field.

## Where the numbers come from

Every formula and limit comes from publicly available protocols and
standards: Euro NCAP (assessment protocols, CP 005, CP 007), Bharat NCAP
(AIS-197), AIS-100, UN regulations (R94, R127), UN GTR 9, FMVSS 208,
SAE J211 and published research. The test suite reproduces the
protocols' own worked examples wherever they give one, and checks the
other formulas against hand calculations, closed-form solutions,
independent implementations and real test data. The
[Validation](validation.md) page lists the evidence for every function.

crashmetrics is an independent project and is not affiliated with or
endorsed by any of these organisations.
