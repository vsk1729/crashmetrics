"""A crash run as one HTML page: `run_report` and the ``crashmetrics-report``
command.

The page shows what happened in a run, from the files LS-DYNA wrote: a check of
the model, energies, load paths, spot welds, vehicle pulse, head injury values
against the limits, pictures of the deformed car, strain and failed elements,
and the intrusion of a panel. Every section appears if the run has the data for
it; the page says what is missing and what it needs. With a baseline run, every
chart and table shows both runs, and a section says what changed.

```python
from crashmetrics.report import run_report

report = run_report(
    "runs/loop2",
    baseline="runs/loop1",
    heads=[1001],                # nodes in nodout
    pulses=[2001],
    intrusion=["Toe board"],     # parts of the d3plot
    reference=["Rear floor"],
)
report.save("loop2.html")
for f in report.findings:
    print(f.status, f.text)
```

The page is one file. It holds its pictures and curves, loads nothing from the
internet and sends nothing: a rule in its head makes the browser block every
connection. It is written on your computer.
"""

from crashmetrics.report.command import main
from crashmetrics.report.content import Event, Finding, KeyValue
from crashmetrics.report.head import HEAD_LIMITS, HeadLimit
from crashmetrics.report.page import Report, run_report

__all__ = [
    "HEAD_LIMITS",
    "Event",
    "Finding",
    "HeadLimit",
    "KeyValue",
    "Report",
    "main",
    "run_report",
]
