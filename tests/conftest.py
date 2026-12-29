"""Data that several test files read (they must not change it)."""

import pytest

from crashmetrics.demo import write_demo


@pytest.fixture(scope="session")
def demo_folder(tmp_path_factory):
    """The made-up runs, deck and dummy test of ``--demo``."""
    return write_demo(tmp_path_factory.mktemp("work") / "demo")
