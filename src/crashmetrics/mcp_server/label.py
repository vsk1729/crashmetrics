"""The data label: what leaves the computer, in the same words everywhere."""

LABEL = "DATA GOES TO AI SERVER"
"""The label itself; every tool title carries it."""

RESULT_LABEL = (
    f"[DATA LABEL: {LABEL}. This answer left your computer: your AI app sends it "
    "to the server of its AI company.]"
)
"""Last line of every answer."""

NOTICE = f"""\
DATA LABEL: {LABEL}

crashmetrics calculates on your computer, but every answer of its MCP tools
goes to your AI app, and the app sends it to the server of its AI company
(unless the app runs its AI model on your own computer).

Sent:      the answers: file, part and contact names, IDs, masses, energies,
           forces, strains, curve values, scores, and the card lines you ask for.
Not sent:  the files themselves, and anything outside the folders you share.
Changed:   nothing. The tools only read.
crashmetrics itself has no account, no telemetry and no server.

Do not share folders with confidential data unless your company has approved
that AI service."""
"""The label in full: shown by the command, the server and the tool
``what_is_sent``."""
