# A crash run as one HTML page

Module: `crashmetrics.report` (NumPy only). Command: `crashmetrics-report`.

One command reads a run folder and writes **one HTML file**: the model
check, energies, load paths, spot welds, vehicle pulse, head injury,
pictures of the deformed car, strain, failed elements and intrusion. Give
a baseline, and every chart and table shows both runs.

```bash
crashmetrics-report runs/loop12 --baseline runs/loop11
```

[![Top of the report: two made-up cars at 100 ms with the plastic strain in colour, a time ruler, the findings and the main results of both runs](../assets/report.png)](../sample-report.html)

**[Open the sample report](../sample-report.html)** (made-up data): press
Play, then move over any curve.

!!! success "Your data stays with you"
    The page is written on your computer. It loads nothing from the
    internet and sends nothing: a rule in the page (a Content Security
    Policy) makes the browser block every connection. All curves and
    pictures are inside the file, so treat it like the run itself: whoever
    gets the file gets the results.

## 1. Try it with made-up data

```bash
python -m pip install --upgrade crashmetrics
crashmetrics-report --demo crash-demo --open
```

This writes three made-up runs into the new folder `crash-demo`, and the
report `crash-demo/loop2_report.html`, which `--open` shows in your
browser. In `loop2` the spot welds of the left front rail are too weak.
Can you see where the report says so?

If your computer does not find the command, write
`python -m crashmetrics.report` instead of `crashmetrics-report`.

## 2. Your own run, step by step

**Step 1.** Name the run folder. The report shows what the files allow:

```bash
crashmetrics-report runs/loop12
```

The file `loop12_report.html` is written into the folder you are in
(`-o` chooses another name). Its last section, *Not in this report*, says
what is missing and what it needs. It also lists the nodes in your nodout:

```text
Head injury: name its node with --head; nodout holds 1001 Driver head CG, 2001 B-pillar base LH.
```

**Step 2.** Name the nodes, for the head and for the vehicle pulse:

```bash
crashmetrics-report runs/loop12 --head 1001 --pulse 2001
```

**Step 3.** Name the panel for the intrusion map, and parts that stay
undeformed. The intrusion is measured against those:

```bash
crashmetrics-report runs/loop12 --head 1001 --pulse 2001 \
    --intrusion "Toe board*" --reference "Rear floor*"
```

Parts are given by ID or by title pattern, as in the
[d3plot guide](d3plot.md#step-2-parts-nodes-and-motion). On Windows, write
the command on one line, without the `\`.

**Step 4.** Compare with another run:

```bash
crashmetrics-report runs/loop12 --baseline runs/loop11 --head 1001 --pulse 2001 \
    --intrusion "Toe board*" --reference "Rear floor*"
```

!!! warning "Check the unit system"
    The default is `mm-ms-kg`. If your model is in mm, s and t, add
    `--units mm-s-t`. The report always shows mm, ms, kg, kN, kJ and g. If
    the end time does not fit the unit system, the first finding says so.

## 3. What is on the page

| Section | Shows | Needs |
| --- | --- | --- |
| Pictures | The deformed model over time, plastic strain in colour; both runs side by side | d3plot |
| Findings | Failed checks and warnings first, then the main facts in one sentence each | |
| Main results | Mass, energy, wall force, welds, speed, OLC, crush, HIC, strain, intrusion; with the change from the baseline | |
| What happened when | The crash as a list of events; click a time to go there | |
| Against the baseline | Main results that changed by 5 % or more, then the causes: which parts absorb more or less, which force curves changed (ISO/TS 18571 rating), new weld failures, strain per part | a baseline |
| [Model quality](model-quality.md) | Every check with its limit | d3hsp, glstat, matsum, sleout |
| [Energy balance](lsdyna-energy.md) | Energies, energy ratio, hourglass energy, added mass, time step | glstat |
| [Load paths](load-paths.md) | Energy per part and **when** each part takes it, wall force, section forces | matsum, secforc, rwforc |
| [Spot welds](spot-welds.md) | Which welds fail, when, and lines of welds that unzip | swforc |
| [Vehicle pulse](pulse-energy.md) | Acceleration, speed, OLC, delta-V, crush, rebound; deceleration over crush (**G-S curve**) and wall force over crush (**F-S curve**) | nodout and `--pulse`; rwforc for the F-S curve |
| [Head injury](signals.md) | Resultant, HIC15 with its window, HIC36, 3 ms value against the limits | nodout and `--head` |
| [Strain and failure](d3plot.md) | The places with the most strain, drawn through the pale rest of the car; every part; failed elements | d3plot |
| [Intrusion](intrusion.md) | Map of the panel, largest value per zone, its history | d3plot, `--intrusion`, `--reference` |

Text files and [binout](binout.md) both work. A section appears if the run
has its data.

![The vehicle pulse of two runs: acceleration and speed over time, deceleration over crush (G-S curve) and wall force over crush (F-S curve), with the same moment marked in all four](../assets/report-crush.png)

## 4. One clock for the whole page

![The wall force with the time cursor at 41.2 ms; the same cursor in all section force charts, and the car at that time in the lower left corner](../assets/report-clock.png)

- **Move over any curve.** The time cursor moves in all charts, and the
  small car on the left shows the model at that time. So you see what the
  structure does when the force jumps. In the G-S and F-S curves a dot moves
  along the curve.
- **Play** runs the crash in six seconds. The ruler goes to any time.
- **Keyboard:** click a chart, then use the left and right arrow keys (with
  Shift for larger steps).
- **CSV** saves the points of a chart for Excel.
- **Click the head of a table column** to sort by it.
- **Move over the intrusion map** to read the value at that point.
- **Print** (Ctrl+P, *Save as PDF*) gives a clean PDF with four pictures of
  the crash. Tables that you open before are printed too.

The page follows the light or dark mode of your computer and also works on
a phone.

## 5. Options

| Option | Meaning |
| --- | --- |
| `-o FILE`, `--open` | File to write; show it in the browser |
| `--baseline RUN` | Another run folder to compare with |
| `--name NAME` | Name of the run on the page |
| `--units` | `mm-ms-kg` (default), `mm-s-t`, `mm-s-kg`, `m-s-kg` |
| `--target-mass KG` | Target mass for the model check |
| `--head NODE ...`, `--pulse NODE ...` | Nodes in nodout |
| `--head-limits` | `frontal` (UN R94 04 and 05 series, Bharat NCAP 2023), `side` (UN R95, Bharat NCAP 2023), `pole` (UN R135 01 series), `pedestrian` (AIS-100 Rev.1) or `none` |
| `--intrusion PART ...`, `--reference PART ...` | Panel, and undeformed parts |
| `--direction` | Direction of the intrusion, for example `-x`; default: the main direction of the largest movement; `resultant`: none |
| `--exclude PART ...` | Leave parts out of pictures and tables: `"*barrier*" "*foam*"` |
| `--view` | `iso`, `side`, `top`, `front`, or the side to look from: `y`, `-y` ... |
| `--pictures N`, `--every N` | Number of pictures; use every N-th state for the tables |
| `--no-d3plot` | Leave the d3plot out: the report takes a second |
| `--cfc N` | Filter class for section and wall forces; default: as the solver wrote them |
| `--strain X` | Plastic strain that counts as high (default 0.1) |
| `--top N` | Rows per table before the rest is folded away |

A report of the same name is replaced. Any other file of that name is left
alone, and the command says so.

## 6. From Python

```python
from crashmetrics.report import run_report

report = run_report(
    "runs/loop12",
    baseline="runs/loop11",
    heads=[1001],
    pulses=[2001],
    intrusion=["Toe board*"],
    reference=["Rear floor*"],
)
report.save("loop12.html")
```

The results are there as data too, so a script can react to them:

```python
report.value("hic15")                     # one main result
for v in report.values:                   # all of them, with the baseline
    print(v.key, v.value, v.unit, v.baseline)
for f in report.findings:                 # FAIL, WARN, INFO
    print(f.status, f.text)
for m in report.missing:                  # what the run has no data for
    print(m.title, m.why)
```

Every night, a report for every new run:

```python
from pathlib import Path

for run in Path("runs").iterdir():
    if (run / "d3hsp").is_file():
        run_report(run, baseline="runs/base").save(f"reports/{run.name}.html")
```

`limits=QualityLimits(added_mass=3.0)` puts the limits of your own
guideline into the model check
([all of them](model-quality.md)).

## 7. How the values are calculated

The report calculates nothing itself: it calls the functions of the other
guides. What it chooses:

- **Head:** each axis is resampled to at least 10 kHz if needed and
  filtered with CFC 1000, then the resultant, then HIC15, HIC36 and the
  cumulative 3 ms value. If nodout has fewer than 10 values per
  millisecond, a warning says that HIC can be wrong (SAE J211).
- **Vehicle pulse:** the direction is that of the node's initial velocity;
  acceleration with CFC 60; the dynamic crush is the node's displacement in
  the file.
- **G-S and F-S curves:** the crush is the displacement of the pulse node.
  The F-S curve takes the wall forces along the direction of travel, so a
  rigid wall that is the ground adds only its friction. The area under it
  until the largest crush should be close to the kinetic energy at the
  start; the page shows both numbers, a good check of the whole run.
- **Forces:** as the solver wrote them, unless you give `--cfc`. A section
  shows its main component, with the main load positive. Over time, the
  forces of several rigid walls are added up.
- **Weld groups:** welds are often numbered by part or flange. Welds with
  the same leading digits form a group, with the title of the part that has
  this number.
- **Hot spots:** neighbouring elements above the threshold are one place.
- **Intrusion:** relative to the rigid motion of the reference parts.
- **Findings** are facts and broken limits. The report does not judge the
  design; you do.

`crashmetrics.node_results` has the head and pulse calculation on its own:

```python
from crashmetrics.lsdyna import read_nodout
from crashmetrics.node_results import head_from_nodout, pulse_from_nodout

nodout = read_nodout("runs/loop12/nodout", ids=[1001, 2001])
head = head_from_nodout(nodout, 1001)
print(head.hic15, head.hic15_window, head.a3ms)
pulse = pulse_from_nodout(nodout, 2001)
print(pulse.olc, pulse.max_crush, pulse.max_crush_time)
```

## 8. Large models

The pictures have the same size whatever the size of the model, so the
page stays between 0.1 and 3 MB. A generated run with one million shells
and 21 states (2.3 GB of d3plot) took 31 s and 2.2 GB of memory on a
two-core computer. For very large runs:

- `--every 5` uses every fifth state for the strain tables,
- `--pictures 6` draws fewer pictures,
- `--no-d3plot` gives a report of the other files at once.

## 9. If something is missing or wrong

| You see | What to do |
| --- | --- |
| A section is missing | Look at *Not in this report* at the end of the page |
| *Check the unit system* | Repeat with `--units` |
| *Node 5 is not in the nodout* | The message lists the nodes it has; add yours to `*DATABASE_HISTORY_NODE` for the next run |
| The barrier hides the car | `--exclude "*barrier*"`, or another `--view` |
| Foam has the highest strain | `--exclude "*foam*"`: such materials write another variable in the place of the plastic strain |
| The intrusion is hundreds of mm | Name undeformed parts with `--reference` |
| No colours in the pictures | The run has no plastic strain in its d3plot |
| *One value every 0.5 ms* | Set `*DATABASE_NODOUT` to 0.1 ms or less for the head |
| The mail program removes the file | Many block HTML files: send it as a ZIP or PDF |
| The page looks empty in a preview | Save the file and open it in a browser |

## Complete example

```python
--8<-- "examples/40_html_report.py"
```

Output:

```text
--8<-- "examples/expected/40_html_report.txt"
```

The runs come from `crashmetrics.demo`: a lumped frontal crash
([`crashmetrics.synthetic`](../reference/synthetic.md)) writes the text
files, and a made-up car (`crashmetrics.d3plot.car`), whose parts fold as
they do in that crash, writes the d3plot. Nothing in them comes from a real
vehicle.

## Tested with

- **The values** of the page are compared with direct calls of the
  functions, for both runs; the curves in the page are turned back into
  numbers and compared with the files.
- **27 public LS-DYNA runs** (R7.1 to R14: airbag, bird strike, bolted
  joint, drop tests, a projectile through a plate, a heart model),
  checked locally: every folder gives a report or says why not.
- **Hostile titles:** part and node names with HTML and script code are
  shown as text.
- **Chrome**, light and dark, wide and phone width, printed to PDF; a test
  connection from inside the page is blocked. Firefox, Safari and Edge
  were not checked.

Not checked: full-vehicle runs from a real project. If yours looks wrong,
please [open an issue](https://github.com/vsk1729/crashmetrics/issues)
with the text of the page, without confidential data.
