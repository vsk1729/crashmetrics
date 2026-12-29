from importlib.metadata import version

import crashmetrics


def test_installed_version_matches_package_version():
    """pyproject.toml reads the version from crashmetrics.__version__."""
    assert version("crashmetrics") == crashmetrics.__version__


def test_citation_version_matches_package_version():
    """CITATION.cff must be updated with every release."""
    import re
    from pathlib import Path

    citation = Path(__file__).resolve().parents[1] / "CITATION.cff"
    text = citation.read_text(encoding="utf-8")
    match = re.search(r'^version: "([^"]+)"', text, re.M)
    assert match is not None
    assert match.group(1) == crashmetrics.__version__
