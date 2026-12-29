"""The commands on Windows, where redirected output has a code page."""

import io
import os
import subprocess
import sys
from pathlib import Path

import pytest

from crashmetrics import _console

DATA = Path(__file__).parent / "data" / "lsdyna"


@pytest.mark.parametrize("encoding", ["cp1252", "ascii", "cp932", "utf-8"])
def test_command_output_in_a_code_page(encoding):
    deck = DATA / "lsprepost_mcp" / "impact_broken.k"
    run = subprocess.run(
        [sys.executable, "-c", "from crashmetrics.deck import main; main()", str(deck)],
        capture_output=True, check=False,
        env={**os.environ, "PYTHONIOENCODING": encoding, "PYTHONUTF8": "0"})
    text = run.stdout.decode(encoding)
    assert not run.stderr and "FAIL References / Missing sections" in text
    assert ("\u274c" in text) == (encoding == "utf-8")


def test_plain_characters(monkeypatch):
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding="ascii"))
    _console.plain_output()
    print("5 \u2264 6 \u2192 \u26a0\ufe0f 3 \u00b5s \u30c9")
    sys.stdout.flush()
    assert raw.getvalue().split() == b"5 <= 6 -> ! 3 us ?".split()


def test_output_that_cannot_be_changed(monkeypatch):
    monkeypatch.setattr(sys, "stdout", io.StringIO())
    _console.plain_output()  # a notebook, for example
