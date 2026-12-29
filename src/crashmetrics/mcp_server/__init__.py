"""An MCP server: crashmetrics as tools of an AI assistant.

**DATA LABEL: DATA GOES TO AI SERVER.** The calculation runs on your
computer, but the answers go to your AI app, and the app sends them to the
server of its AI company (`NOTICE` in full). Everything else in
crashmetrics works offline and sends nothing.

MCP (Model Context Protocol) is the open standard with which AI apps such
as Claude Desktop, Claude Code, VS Code and Cursor use tools. You ask in
plain words, the assistant picks a tool, crashmetrics calculates, and the
assistant explains the result:

```bash
pip install "crashmetrics[mcp]"
crashmetrics-mcp --demo crash-demo
crashmetrics-mcp --share-with-ai crash-demo --print-config
```

- **Shared folders only**: the server reads the folders given with
  ``--share-with-ai`` and nothing else, also not through links or
  ``*INCLUDE`` files. It never writes to them.
- **Labelled**: every tool title, every answer, the command and the
  instructions to the assistant say that the data go to a server.
- **Visible**: ``--log FILE`` keeps a copy of everything that was sent.

`create_server` builds the server, `CrashTools` has the tools as plain
methods, `TOOLS` lists them with what each one sends, `write_demo` writes
made-up runs, a deck and a test to try it with.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from crashmetrics.mcp_server.access import NotShared, SharedFolders
from crashmetrics.mcp_server.catalog import TOOLS, ToolInfo
from crashmetrics.mcp_server.command import main
from crashmetrics.mcp_server.demo import write_demo
from crashmetrics.mcp_server.label import LABEL, NOTICE, RESULT_LABEL

if TYPE_CHECKING:
    from crashmetrics.mcp_server.server import create_server
    from crashmetrics.mcp_server.tools import CrashTools

__all__ = [
    "LABEL",
    "NOTICE",
    "RESULT_LABEL",
    "TOOLS",
    "CrashTools",
    "NotShared",
    "SharedFolders",
    "ToolInfo",
    "create_server",
    "main",
    "write_demo",
]


def __getattr__(name: str) -> Any:
    # These need the packages of the "mcp" extra; the rest does not.
    if name == "create_server":
        from crashmetrics.mcp_server.server import create_server

        return create_server
    if name == "CrashTools":
        from crashmetrics.mcp_server.tools import CrashTools

        return CrashTools
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
