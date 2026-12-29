"""Hooks of the documentation build (see ``hooks`` in mkdocs.yml).

The site has a live sample of the HTML report, written from the made-up runs
of the demo with the code of this repository, so it is always up to date.
"""

import tempfile
from functools import lru_cache
from pathlib import Path

from mkdocs.structure.files import File


@lru_cache(maxsize=1)
def sample_report() -> str:
    from crashmetrics.demo import B_PILLAR, HEAD, write_demo
    from crashmetrics.report import run_report

    with tempfile.TemporaryDirectory() as tmp:
        runs = write_demo(Path(tmp) / "crash-demo") / "runs"
        report = run_report(
            runs / "loop2",
            baseline=runs / "loop1",
            heads=HEAD,
            pulses=B_PILLAR,
            intrusion="Toe board",
            reference="Rear floor",
        )
    return report.html


def on_files(files, config):
    files.append(File.generated(config, "sample-report.html", content=sample_report()))
    return files
