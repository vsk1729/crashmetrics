"""The ``crashmetrics-d3plot`` command."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from crashmetrics._console import plain_output
from crashmetrics.d3plot.analysis import (
    PartTable,
    compare_parts,
    comparison_table,
    hot_spot_table,
    hot_spots,
    intrusion_map,
    part_table,
)
from crashmetrics.d3plot.export import write_vtu
from crashmetrics.d3plot.gaps import part_gap
from crashmetrics.d3plot.picture import VIEWS, write_picture
from crashmetrics.d3plot.reader import D3plot, read_d3plot
from crashmetrics.d3plot.results import ElementPeaks
from crashmetrics.d3plot.sections import section_force
from crashmetrics.intrusion import _unit


def main(argv: list[str] | None = None) -> int:
    """``crashmetrics-d3plot PATH``: what is in a d3plot, the reading
    checked, a table per part and the strain hot spots.

    ``--map`` adds the intrusion map of a panel, ``--section`` the force
    through a plane, ``--gap`` the closest distance between parts,
    ``--baseline`` the comparison with another run; ``--csv``, ``--svg``,
    ``--picture`` and ``--vtu`` write files. Exit code 0: read; 1: a check of
    the reading failed; 2: not readable, or a wrong option.
    """
    plain_output()
    args = _arguments(sys.argv[1:] if argv is None else argv)
    try:
        return _run(args)
    except (OSError, ValueError, KeyError) as error:
        print(f"ERROR: {_message(error)}")
        return 2


def _message(error: Exception) -> str:
    return str(error.args[0] if isinstance(error, KeyError) else error)


def _arguments(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="crashmetrics-d3plot",
        description="Summarise an LS-DYNA d3plot: parts, plastic strain, failed "
        "elements, hot spots, intrusion map, section forces, gaps. Parts are given by "
        "ID or title pattern.",
    )
    add = parser.add_argument
    add("path", help="d3plot root file or run folder")
    add(
        "--info",
        action="store_true",
        help="no tables per part, which take long on a large model",
    )
    add("--parts", nargs="+", metavar="PART", help="limit the tables to these parts")
    add(
        "--exclude",
        nargs="+",
        metavar="PART",
        help='leave these parts out of the tables ("*foam*", barrier)',
    )
    add(
        "--reference",
        nargs="+",
        metavar="PART",
        help="undeformed parts to measure displacements and intrusion against",
    )
    add(
        "--threshold",
        type=float,
        default=0.1,
        help="plastic strain counted as strained, and for hot spots (default 0.1)",
    )
    add("--top", type=int, default=10, help="rows per table (default 10)")
    add(
        "--every",
        type=int,
        default=1,
        metavar="N",
        help="read every N-th state for the tables, and the last (large models)",
    )
    add("--map", nargs="+", metavar="PART", help="intrusion map of these parts")
    add(
        "--direction",
        help="direction of intrusion: x, -x, y, -y, z or -z (default: resultant)",
    )
    add(
        "--section",
        nargs="+",
        metavar="PART",
        help="force over time through a plane that cuts these parts",
    )
    add(
        "--at",
        nargs="+",
        type=float,
        metavar="POS",
        help="where --section cuts: one or more positions along --normal "
        "(default: the middle of the parts)",
    )
    add(
        "--normal",
        help="direction across the cut: x, -x, y, -y, z or -z (default: the longest "
        "direction of the parts)",
    )
    add(
        "--gap",
        nargs="+",
        metavar="PART",
        help="closest distance over time from the first part to the others given "
        "(only one given: to all other parts)",
    )
    add("--baseline", metavar="PATH", help="another run to compare with, per part")
    add("--csv", metavar="DIR", help="write the tables into this folder")
    add("--svg", metavar="FILE", help="write the intrusion map as a picture")
    add(
        "--picture",
        metavar="FILE",
        help="write a picture (PNG) of the deformed model in the last state",
    )
    add(
        "--view",
        choices=VIEWS,
        default="iso",
        metavar="VIEW",
        help=f"view of the picture: {', '.join(VIEWS)} (default iso)",
    )
    add("--vtu", metavar="FILE", help="write the last state for ParaView")
    # argparse takes the "-x" of "--direction -x" for an option.
    joined: list[str] = []
    for word in argv:
        if joined and joined[-1] in ("--direction", "--normal", "--view"):
            joined[-1] += f"={word}"
        else:
            joined.append(word)
    args = parser.parse_args(joined)
    for name in ("parts", "exclude", "reference", "map", "section", "gap"):
        given = getattr(args, name)
        if given is not None:
            ids = [int(v) if v.isdigit() else v for v in given]
            setattr(args, name, ids)
    return args


def _open(path: str, *selections: Any) -> D3plot:
    """The run, with the parts asked for in it; errors name the run."""
    try:
        d3 = read_d3plot(path)
        for parts in selections:
            d3.select_parts(parts)
    except (OSError, ValueError, KeyError) as error:
        raise ValueError(f"{path}: {_message(error)}") from error
    return d3


def _chosen(d3: D3plot, args: argparse.Namespace) -> list[int]:
    """The parts for the tables."""
    out = d3.select_parts(args.parts)
    if args.exclude:
        gone = set(d3.select_parts(args.exclude))
        out = [pid for pid in out if pid not in gone]
    if not out:
        raise ValueError("--parts and --exclude leave no part.")
    return out


def _run(args: argparse.Namespace) -> int:
    # Wrong options first: the tables of a large run take a while.
    if args.svg and args.map is None:
        raise ValueError("--svg draws the intrusion map: give its parts with --map.")
    for direction in (args.direction, args.normal):
        if direction is not None:
            _unit(direction)
    if args.section is None and (args.at is not None or args.normal is not None):
        raise ValueError("--at and --normal belong to --section: give its parts.")
    if args.every < 1:
        raise ValueError("--every must be 1 or more.")
    d3 = _open(
        args.path,
        *(args.parts, args.exclude, args.reference, args.map, args.section, args.gap),
    )
    _chosen(d3, args)
    before = None
    if args.baseline:
        before = _open(args.baseline, args.parts, args.exclude, args.reference)
        _chosen(before, args)

    print(d3.summary(args.top))
    if not d3.n_states:
        return 0
    checks = d3.verify()
    for c in checks:
        print(f"  {'ok' if c.passed else 'CHECK'}: {c.name}: {c.detail}")
    failed = 0 if all(c.passed for c in checks) else 1
    wanted = args.section is not None or args.gap is not None
    if wanted or not args.info:
        known = len(d3.notes)
        written = [] if args.info else _tables(d3, before, args)
        written += _histories(d3, args)
        for note in d3.notes[known:]:
            print(f"note: {note}")
        for path in written:
            print(f"written: {path}")
    return failed


def _histories(d3: D3plot, args: argparse.Namespace) -> list[Path]:
    """Section forces and gaps; returns the files written."""
    written: list[Path] = []
    folder = Path(args.csv) if args.csv else None
    if folder:
        folder.mkdir(parents=True, exist_ok=True)
    states = [*range(0, d3.n_states, args.every), d3.n_states - 1]
    if args.section is not None:
        places = args.at or [None]
        for k, at in enumerate(places, 1):
            cut = section_force(d3, args.section, at, args.normal, states=states)
            print(f"\n{cut.summary()}\n\n{cut.table(args.top)}")
            if folder:
                name = "section.csv" if len(places) == 1 else f"section_{k}.csv"
                written.append(cut.to_csv(folder / name))
    if args.gap is not None:
        first, *others = args.gap
        gap = part_gap(d3, first, others or None, states=states)
        print(f"\n{gap.summary()}\n\n{gap.table(args.top)}")
        if folder:
            written.append(gap.to_csv(folder / "gap.csv"))
    return written


def _tables(d3: D3plot, before: D3plot | None, args: argparse.Namespace) -> list[Path]:
    """Print the tables; returns the files written."""
    written: list[Path] = []
    folder = None
    if args.csv:
        folder = Path(args.csv)
        folder.mkdir(parents=True, exist_ok=True)

    def states(run: D3plot) -> list[int]:
        return [*range(0, run.n_states, args.every), run.n_states - 1]

    def table_of(run: D3plot, peaks: ElementPeaks | None = None) -> PartTable:
        return part_table(
            run,
            _chosen(run, args),
            threshold=args.threshold,
            reference_parts=args.reference,
            states=states(run),
            peaks=peaks,
        )

    parts = _chosen(d3, args)
    strained = any("plastic_strain" in d3.quantities(k) for k in d3.kinds)
    peaks = d3.peaks("plastic_strain", parts, states=states(d3)) if strained else None
    table = table_of(d3, peaks)
    print(f"\n{table.table(args.top)}")
    if peaks is not None:
        spots = hot_spots(
            d3, threshold=args.threshold, parts=parts, top=args.top, peaks=peaks
        )
        if spots:
            print(f"\n{hot_spot_table(spots)}")
    if args.map is not None:
        intrusion = intrusion_map(
            d3, args.map, reference_parts=args.reference, direction=args.direction
        )
        print(f"\n{intrusion.summary()}\n{intrusion.grid()}")
        if args.svg:
            written.append(intrusion.to_svg(args.svg))
        if folder:
            written.append(intrusion.to_csv(folder / "intrusion.csv"))
    if before is not None:
        changes = compare_parts(table_of(before), table)
        print(f"\nChange from {args.baseline}:\n{comparison_table(changes, args.top)}")
    if folder:
        written.append(table.to_csv(folder / "parts.csv"))
        if peaks is not None:
            written.append(peaks.to_csv(folder / "plastic_strain.csv"))
        if d3.has_failure:
            gone = d3.failed_elements(parts)
            written.append(gone.to_csv(folder / "failed_elements.csv"))
    if args.picture:
        written.append(write_picture(d3, args.picture, view=args.view, parts=parts))
    if args.vtu:
        quantity = ("plastic_strain",) if strained else ()
        written += write_vtu(d3, args.vtu, quantities=quantity, parts=parts)
    return written
