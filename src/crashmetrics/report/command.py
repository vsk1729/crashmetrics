"""The ``crashmetrics-report`` command."""

from __future__ import annotations

import argparse
import sys
import webbrowser
from collections.abc import Sequence
from pathlib import Path

from crashmetrics._console import plain_output
from crashmetrics.d3plot.picture import VIEWS
from crashmetrics.demo import B_PILLAR, HEAD, write_demo
from crashmetrics.loadpath import UNITS
from crashmetrics.report.head import HEAD_LIMITS
from crashmetrics.report.page import DIRECTIONS, Report, run_report

_MARK = '<meta name="generator" content="crashmetrics'


def main(argv: Sequence[str] | None = None) -> int:
    """``crashmetrics-report RUN``: write the report of a run folder as one
    HTML file.

    ``--baseline`` compares with another run; ``--head``, ``--pulse``,
    ``--intrusion`` and ``--reference`` name the nodes and parts for the
    sections that need them; ``--demo FOLDER`` writes made-up runs and their
    report. Exit code 0: written; 2: a wrong option, or nothing to read.
    """
    plain_output()
    args = _arguments(sys.argv[1:] if argv is None else list(argv))
    try:
        if args.demo:
            return _demo(args)
        if not args.run:
            raise ValueError(
                "Name a run folder, or write made-up runs and their report with "
                "--demo FOLDER."
            )
        # Before the run is read, which can take a while.
        name = args.name or Path(args.run).resolve().name or "run"
        path = _target(args.output, name)
        report = run_report(
            args.run,
            baseline=args.baseline,
            name=args.name,
            unit_system=args.units,
            target_mass=args.target_mass,
            heads=args.head,
            head_limits=args.head_limits,
            pulses=args.pulse,
            intrusion=args.intrusion,
            reference=args.reference,
            direction=args.direction,
            exclude=args.exclude,
            view=args.view,
            pictures=args.pictures,
            every=args.every,
            cfc=args.cfc,
            strain=args.strain,
            top=args.top,
            d3plot=not args.no_d3plot,
            say=_say,
        )
        _write(report, path, args.open)
    except (OSError, ValueError, KeyError) as error:
        text = error.args[0] if isinstance(error, KeyError) else error
        print(f"ERROR: {text}", file=sys.stderr)
        return 2
    return 0


def _say(text: str) -> None:
    print(f"{text} ...", file=sys.stderr, flush=True)


def _arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="crashmetrics-report",
        description="Write the report of an LS-DYNA crash run as one HTML file: model "
        "check, energies, load paths, spot welds, pulse, head injury, pictures, "
        "strain, intrusion. The file loads nothing and sends nothing.",
    )
    add = parser.add_argument
    add("run", nargs="?", help="run folder")
    add(
        "-o", "--output", metavar="FILE", help="file to write (default RUN_report.html)"
    )
    add("--open", action="store_true", help="show the report in the browser")
    add("--baseline", metavar="RUN", help="another run folder to compare with")
    add("--name", help="name of the run on the page (default: name of the folder)")
    add(
        "--units",
        choices=list(UNITS),
        default="mm-ms-kg",
        help="unit system of the model (default mm-ms-kg)",
    )
    add("--target-mass", type=float, metavar="KG", help="target mass of the vehicle")
    nodes = {"type": int, "nargs": "+", "default": [], "metavar": "NODE"}
    add("--head", help="head nodes in nodout", **nodes)  # type: ignore[arg-type]
    add(
        "--head-limits",
        choices=list(HEAD_LIMITS),
        default="frontal",
        help="limits to compare the head with (default frontal)",
    )
    add(
        "--pulse",
        help="nodes in nodout on the undeformed body (B-pillar base, tunnel)",
        **nodes,  # type: ignore[arg-type]
    )
    parts = {"nargs": "+", "default": [], "metavar": "PART"}
    add(
        "--intrusion",
        help="parts of the d3plot for the intrusion map, by ID or title pattern "
        "(toe board, dash, door inner)",
        **parts,  # type: ignore[arg-type]
    )
    add(
        "--reference",
        help="undeformed parts to measure intrusion and displacement against",
        **parts,  # type: ignore[arg-type]
    )
    add(
        "--direction",
        choices=DIRECTIONS,
        default="auto",
        metavar="AXIS",
        help="direction of the intrusion: x, -x, y, -y, z, -z, resultant, or auto (the "
        "main direction of the largest movement; default)",
    )
    add(
        "--exclude",
        help="parts to leave out of pictures and tables (barrier, ground)",
        **parts,  # type: ignore[arg-type]
    )
    add(
        "--view",
        choices=VIEWS,
        default="iso",
        metavar="VIEW",
        help=f"view of the pictures: {', '.join(VIEWS)} (default iso)",
    )
    add(
        "--pictures",
        type=int,
        default=13,
        metavar="N",
        help="pictures over the crash (default 13; 0: none)",
    )
    add(
        "--every",
        type=int,
        default=1,
        metavar="N",
        help="use every N-th state of the d3plot (large models)",
    )
    add("--no-d3plot", action="store_true", help="leave the d3plot out (fast)")
    add(
        "--cfc",
        type=float,
        default=0.0,
        help="filter class for section and wall forces (default: not filtered)",
    )
    add(
        "--strain",
        type=float,
        default=0.1,
        help="plastic strain counted as strained (default 0.1)",
    )
    add("--top", type=int, default=12, help="rows per table (default 12)")
    add(
        "--demo",
        metavar="FOLDER",
        help="write made-up runs and their report into a new folder, and stop",
    )
    # argparse takes the "-x" of "--direction -x" for an option.
    joined: list[str] = []
    for word in argv:
        if joined and joined[-1] in ("--direction", "--view"):
            joined[-1] += f"={word}"
        else:
            joined.append(word)
    args = parser.parse_args(joined)
    for name in ("intrusion", "reference", "exclude"):
        given = [int(v) if v.isdigit() else v for v in getattr(args, name)]
        setattr(args, name, given)
    return args


def _target(output: str | None, name: str) -> Path:
    """The file to write; another file of that name stays as it is."""
    if output:
        path = Path(output)
        if path.is_dir():
            raise ValueError(f"{path} is a folder; name a file.")
    else:
        safe = "".join(c if c.isalnum() or c in " ._-" else "_" for c in name)
        path = Path(f"{safe}_report.html")
    if path.exists():
        with path.open(encoding="utf-8", errors="replace") as fh:
            if _MARK not in fh.read(2000):
                raise ValueError(
                    f"{path} exists and is not a report of crashmetrics; name another "
                    "file with -o."
                )
    return path


def _write(report: Report, path: Path, show: bool) -> None:
    report.save(path)
    print(report.summary())
    for m in report.missing:
        print(f"  not in it: {m.title}: {m.why}")
    print(f"written: {path} ({path.stat().st_size / 1e6:.1f} MB)")
    if show:
        webbrowser.open(path.resolve().as_uri())


def _demo(args: argparse.Namespace) -> int:
    root = write_demo(args.demo)
    _say("Made-up runs written")
    report = run_report(
        root / "runs" / "loop2",
        baseline=root / "runs" / "loop1",
        heads=[HEAD],
        pulses=[B_PILLAR],
        intrusion=["Toe board"],
        reference=["Rear floor"],
        say=_say,
    )
    _write(report, root / "loop2_report.html", args.open)
    print(
        "\nThe same with your own runs:\n"
        f"crashmetrics-report {args.demo}/runs/loop2 --baseline {args.demo}/runs/loop1 "
        f'--head {HEAD} --pulse {B_PILLAR} --intrusion "Toe board" '
        '--reference "Rear floor"'
    )
    return 0
