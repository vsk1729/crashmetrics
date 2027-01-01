# Why did my run fail?

Module: `crashmetrics.failure` (NumPy only). Command: `crashmetrics-why`.
It works offline and sends nothing.

Give it the folder of a run that stopped. It reads the messages, energies,
time step and added mass, and answers three questions: **why did it stop,
which part should I look at, and what should I check?**

```bash
crashmetrics-why runs/loop12
```

```python
from crashmetrics.failure import diagnose_run

print(diagnose_run("runs/loop12").summary())
```

If Windows does not find the command, write
`python -m crashmetrics.failure` instead of `crashmetrics-why`.

## An answer

From the made-up run `runs/failed1` of `crashmetrics-report --demo crash-demo`:

```text
--8<-- "examples/expected/41_why_did_my_run_fail.txt"
```

## Which files it needs

One of the logs is enough. Every further file makes the answer better:

| File | What it adds |
| --- | --- |
| `messag`, or all `mes0000`, `mes0001` ... of an MPP run | The errors, and how the run ended |
| `d3hsp` | The same, and the end time of the deck |
| Output of the job: `*.log`, `*.out`, `*.err`, `slurm-*`, `*.o123` | Killed, out of memory, time limit, disk full |
| `glstat`, `matsum`, `sleout`, or `binout` | Which part or contact gained energy, time step, added mass |
| `d3plot`, or the deck | The part of an element or node that a message names |

Without a d3plot, give the deck: `crashmetrics-why runs/loop12 --deck car.k`
(or `diagnose_run(run, deck)`). The deck that the log names is found by
itself if it is in the folder.

With only results and no log, the answer comes from the results alone.

## How sure is the answer?

Each cause says where it comes from. Read this first:

| Basis | Meaning |
| --- | --- |
| stated by LS-DYNA | LS-DYNA wrote it. This is why it stopped, but not always where the trouble began |
| stated by the system | The queue or the system wrote it: the model may be fine |
| concluded from the results | No message says it. The results point to it |
| not known | The files do not say why |

## Causes it knows

| Cause | Message |
| --- | --- |
| Negative volume in solid elements | 40509 |
| Unstable material (complex sound speed) | 40510 |
| Out-of-range velocities or forces | 40500, `termination due to out-of-range forces` |
| Too much added mass | `termination due to mass increase` |
| Energy ratio out of range (ENDENG) | `termination due to ... energy ...` |
| Time step at its limit (DTMIN) | 40041 |
| No equilibrium (implicit) | 60004 |
| Airbag volume not closed | 20975 |
| Line of the deck not readable | 10246 |
| Part, section or material not defined | 10157, 10182, 10183, 10304 |
| Too little memory, no licence | 70021, 70022 |
| Stopped by hand, or by ENDCYC | `sense switch`, `kill file`, `termination cycle reached` |
| Killed, out of memory, time limit, disk full, program crash | Lines of the system |

Any other error is shown in the words of LS-DYNA, with the stage at which
it happened (reading, setting up, calculating).

## What the results are checked for

- **Energy jumps.** In the last 5 % of the outputs, a part or contact gains
  or loses more than 10 % of the energy in the model in one step, and ten
  times more than in its steps before.
- **Energy ratio.** It leaves 0.9 to 1.1 near the end. If it left long
  before, that is called a drift.
- **Time step.** It falls below half of its usual value, or is not
  positive. `glstat` names the element.
- **Added mass.** More than 5 %, or a growth of more than 1 percentage point.

!!! warning "The part named is where to look first"
    It is where the trouble shows. The cause can be next to it: a contact,
    a load, or a part that pushes on it. And an instability can grow within
    one output interval. Then the energies show nothing, and the answer says
    so.

## In a script

```python
for folder in sorted(Path("runs").iterdir()):
    d = diagnose_run(folder)
    if d.failed:
        print(d.run, d.state, d.cause.name, [s.part_id for s in d.suspects])
```

`crashmetrics-why` takes several folders. Its exit code is 0 when all of
them finished, 1 when one did not, and 2 when there was nothing to read.

For a run that did finish, [the check sheet](model-quality.md) tells
whether it can be trusted. To ask an AI the same question, see
[Ask an AI](mcp-server.md) (DATA GOES TO AI SERVER).

## Example

Script:
[`examples/41_why_did_my_run_fail.py`](https://github.com/vsk1729/crashmetrics/blob/main/examples/41_why_did_my_run_fail.py)

```python
--8<-- "examples/41_why_did_my_run_fail.py"
```
