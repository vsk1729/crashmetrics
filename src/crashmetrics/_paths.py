"""Keep file access inside given folders."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path


def inside(path: str | Path, folders: Iterable[str | Path]) -> bool:
    """Whether a path, and the file it leads to through links, is in one of
    the folders or below.

    The name alone is compared first. A path that is elsewhere by its name,
    such as a network share written in a deck from someone else, is refused
    without asking the file system (or that network) about it.
    """
    roots = {
        os.path.normcase(form(str(f)))
        for f in folders
        for form in (os.path.abspath, os.path.realpath)
    }

    def below(name: str) -> bool:
        name = os.path.normcase(name)
        return any(
            name == root or name.startswith(root.rstrip(os.sep) + os.sep)
            for root in roots
        )

    try:
        return below(os.path.abspath(path)) and below(os.path.realpath(path))
    except (OSError, ValueError):  # a name no file can have
        return False
