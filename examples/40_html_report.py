"""Example 40: a crash run as one HTML page.

The runs are made up. In loop2 the spot welds of the left front rail are
weak and the toe board is thicker than in loop1. The page is written to
loop2.html: open it in any browser. It loads nothing from the internet and
sends nothing.

The same from the command line, into the new folder crash-demo:

    crashmetrics-report --demo crash-demo
"""

from crashmetrics.demo import write_demo
from crashmetrics.report import run_report

runs = write_demo("crash-demo") / "runs"     # LS-DYNA files of three made-up runs

report = run_report(
    runs / "loop2",
    baseline=runs / "loop1",
    heads=1001,                              # nodes in nodout
    pulses=2001,
    intrusion="Toe board",                   # parts in the d3plot
    reference="Rear floor",
)
page = report.save("loop2.html")

print("What the report found")
for f in report.findings:
    print(f"  {f.status:<5}{f.text}")

print(f"\n{'Main results':<32}{'loop2':>7}{'loop1':>9}")
for v in report.values:
    print(f"  {v.label:<30}{v.value:7.4g}{v.baseline:9.4g}  {v.unit}".rstrip())

print("\nWhat happened when")
for e in report.events[:8]:
    print(f"  {e.time:5.1f} ms  {e.text}")

print(f"\nWritten: {page}. It is one file, with its curves and pictures inside.")
