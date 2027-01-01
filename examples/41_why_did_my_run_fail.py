"""Why did my run fail? The likely cause and the part to look at first.

Two made-up runs: one that became unstable, and one that the queue killed.
With your own run: print(diagnose_run("runs/loop12").summary())
or, without Python: crashmetrics-why runs/loop12
"""

import os
import tempfile
from pathlib import Path

from crashmetrics.demo import write_demo
from crashmetrics.failure import diagnose_run
from crashmetrics.synthetic import write_messag

runs = write_demo(Path(tempfile.mkdtemp()) / "crash-demo") / "runs"

# 1. LS-DYNA names some nodes. Which part is it, and what do the results show?
result = diagnose_run(runs / "failed1")
print(result.summary())

# 2. The same as data, for a script that looks after many runs
print("\ncause:", result.cause.name, "| basis:", result.cause.basis)
print("first part to look at:", result.suspects[0].part_id)

# 3. The log just stops, and the queue says why
killed = runs / "killed"
killed.mkdir()
write_messag(killed / "messag", end_time=120.0, ending="",
             steps=[(1, 0.0, 1e-3), (61_000, 61.0, 1e-3)])
(killed / "slurm-4711.out").write_text(
    "slurmstepd: error: *** JOB 4711 CANCELLED DUE TO TIME LIMIT ***\n")
for file in killed.iterdir():
    os.utime(file, (0, 0))  # an old run, not one that is still running
print("\n" + "-" * 60 + "\n")
print(diagnose_run(killed).summary())

# 4. All runs of a folder in one line each
print("\n" + "-" * 60)
for folder in sorted(p for p in runs.iterdir() if p.is_dir()):
    d = diagnose_run(folder)
    print(f"{d.run:<8} {d.state:<11} {d.cause.title if d.cause else ''}")
