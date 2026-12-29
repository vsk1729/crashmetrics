"""Output of the commands on consoles and files without Unicode."""

from __future__ import annotations

import codecs
import sys

_PLAIN = {
    "≤": "<=",
    "≥": ">=",
    "→": "->",
    "±": "+/-",
    "µ": "u",
    "²": "2",
    "³": "3",
    "°": " deg",
    "✅": "ok",
    "❌": "x",
    "⚠": "!",
    "ℹ": "i",
    "➖": "-",
    "\ufe0f": "",
}


def _plain(error: UnicodeError) -> tuple[str, int]:
    if not isinstance(error, UnicodeEncodeError):
        raise error
    text = error.object[error.start : error.end]
    return "".join(_PLAIN.get(c, "?") for c in text), error.end


def plain_output() -> None:
    """Print plain characters where the output has none of ours.

    Windows writes output that goes to a file or another program in its
    code page, in which signs such as ✅ or ≤ (and many part titles) do not
    exist; printing them would stop the command with a UnicodeEncodeError.
    """
    codecs.register_error("crashmetrics", _plain)
    reconfigure = getattr(sys.stdout, "reconfigure", None)
    if reconfigure is not None:
        reconfigure(errors="crashmetrics")
