"""The ``crashmetrics-mcp`` command."""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from collections.abc import Sequence

from crashmetrics._console import plain_output
from crashmetrics.mcp_server.access import SharedFolders
from crashmetrics.mcp_server.demo import write_demo
from crashmetrics.mcp_server.label import NOTICE

INSTALL = 'python -m pip install "crashmetrics[mcp]"'


def main(argv: Sequence[str] | None = None) -> int:
    """``crashmetrics-mcp --share-with-ai FOLDER``: serve crashmetrics to an AI
    app over MCP (the app starts this command itself).

    ``--print-config`` prints what to paste into the settings of the app,
    ``--demo FOLDER`` writes made-up data to try it with. Exit code 2: a
    folder cannot be shared, or the ``mcp`` package is missing.
    """
    parser = argparse.ArgumentParser(
        prog="crashmetrics-mcp",
        description="Let an AI assistant use crashmetrics (MCP server).",
        epilog=NOTICE,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--share-with-ai",
        action="append",
        default=[],
        metavar="FOLDER",
        help="folder whose decks and results the AI may ask about; the answers go to "
        "the server of the AI company. Can be given several times. Nothing else is "
        "read",
    )
    parser.add_argument(
        "--log",
        metavar="FILE",
        help="keep a copy of everything that is sent in this text file",
    )
    parser.add_argument(
        "--print-config",
        action="store_true",
        help="print the settings to paste into the AI app, and stop",
    )
    parser.add_argument(
        "--demo",
        metavar="FOLDER",
        help="write made-up runs, a deck and a test into a new folder, and stop",
    )
    args = parser.parse_args(argv)
    try:
        if args.demo:
            return _demo(args.demo)
        if not args.share_with_ai:
            raise ValueError(
                "Nothing to share. Name the folder with --share-with-ai FOLDER, or "
                "write made-up data with --demo FOLDER."
            )
        folders = SharedFolders(args.share_with_ai)
        log = None if args.log is None else os.path.abspath(args.log)
        if log is not None and not os.path.isdir(os.path.dirname(log)):
            raise ValueError(f"The folder of the log {args.log} does not exist.")
    except (OSError, ValueError) as error:
        print(f"{NOTICE}\n\nERROR: {error}", file=sys.stderr)
        return 2
    if args.print_config:
        _print_config(folders, log)
        return 0
    try:
        from crashmetrics.mcp_server.server import create_server
    except ImportError as error:
        print(
            f"ERROR: the MCP server needs one more package ({error}).\n{INSTALL}",
            file=sys.stderr,
        )
        return 2
    # The protocol owns the standard output; people read the error output.
    print(
        f"{NOTICE}\n\nShared with the AI: "
        f"{', '.join(str(p) for p in folders.paths)}\n"
        + (f"Copy of everything sent: {log}\n" if log else "")
        + "Waiting for the AI app (Ctrl+C stops).",
        file=sys.stderr,
        flush=True,
    )
    server = create_server(folders.paths, log=log)
    try:
        server.run()
    except KeyboardInterrupt:
        pass
    return 0


def _command(folders: SharedFolders, log: str | None) -> list[str]:
    """How an app starts this server: with full paths, as it has its own
    working folder and search path."""
    command = [sys.executable, "-m", "crashmetrics.mcp_server"]
    for path in folders.paths:
        command += ["--share-with-ai", str(path)]
    return command + (["--log", log] if log else [])


def _print_config(folders: SharedFolders, log: str | None) -> None:
    plain_output()
    program, *arguments = _command(folders, log)
    entry = {"command": program, "args": arguments}
    quoted = (
        subprocess.list2cmdline([program, *arguments])
        if os.name == "nt"
        else shlex.join([program, *arguments])
    )
    blocks = [
        NOTICE,
        "Claude Desktop: Settings > Developer > Edit Config\nCursor: .cursor/mcp.json\n"
        "Add this (keep other servers that are there), quit the app fully and start it "
        "again:",
        json.dumps({"mcpServers": {"crashmetrics": entry}}, indent=2),
        "VS Code: .vscode/mcp.json in your project:",
        json.dumps({"servers": {"crashmetrics": {"type": "stdio", **entry}}}, indent=2),
        "Claude Code: run this once in a terminal:",
        f"claude mcp add crashmetrics -- {quoted}",
    ]
    print("\n\n".join(blocks))


def _demo(folder: str) -> int:
    plain_output()
    root = write_demo(folder)
    print(f"Made-up crash data written to {root}:")
    for path in sorted(root.rglob("*")):
        if path.is_dir():
            names = sorted(p.name for p in path.iterdir() if p.is_file())
            more = f" ... ({len(names)} files)" if len(names) > 12 else ""
            if names:
                shown = ", ".join(names[:3] if more else names)
                print(f"  {path.relative_to(root).as_posix()}: {shown}{more}")
    print(
        "\nNothing here is confidential, so you can share it with an AI. Next:\n"
        f'  crashmetrics-mcp --share-with-ai "{root}" --print-config'
    )
    return 0
