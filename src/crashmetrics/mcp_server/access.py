"""The folders shared with the AI: what may be read, and under which name."""

from __future__ import annotations

import os
import re
from collections.abc import Iterable
from pathlib import Path

from crashmetrics._paths import inside

__all__ = ["NotShared", "SharedFolders"]


class NotShared(ValueError):
    """A path that is not in a shared folder, or not there."""


def _absolute(path: str | Path) -> Path:
    return Path(os.path.abspath(os.path.expanduser(str(path).strip())))


def _home() -> Path | None:
    """The home folder, unless there is none (or it is the whole drive)."""
    try:
        home = Path.home()
    except RuntimeError:
        return None
    return None if home == home.parent else home


class SharedFolders:
    """The only folders the tools read.

    A file is named by its shared folder and the path in it
    (``runs/loop12/d3hsp``), so the answers do not give away where the
    folder is or who is logged in.

    Parameters
    ----------
    folders:
        Existing folders. A whole drive or a home folder is refused: share
        the folder with the runs.
    """

    def __init__(self, folders: Iterable[str | Path]):
        self._roots: dict[str, Path] = {}
        for folder in folders:
            path = _absolute(folder)
            if not path.is_dir():
                raise ValueError(f"{folder} is not a folder.")
            real = Path(os.path.realpath(path))
            home = _home()
            holds_home = home is not None and inside(home, [real])
            if real == real.parent or holds_home:
                raise ValueError(
                    f"{folder} is a whole drive or holds a home folder: share only "
                    "the folder with your runs or decks."
                )
            if path in self._roots.values():
                continue
            name, n = path.name, 2
            while name.lower() in (known.lower() for known in self._roots):
                name, n = f"{path.name}-{n}", n + 1
            self._roots[name] = path
        if not self._roots:
            raise ValueError("No folder to share.")
        self._names = self._patterns()

    @property
    def names(self) -> list[str]:
        """Names of the shared folders."""
        return list(self._roots)

    @property
    def paths(self) -> list[Path]:
        """The shared folders."""
        return list(self._roots.values())

    # --- Finding files --------------------------------------------------------

    def find(self, name: str) -> Path:
        """The file or folder of a name as the tools show it, of a path
        inside a shared folder, or of a full path to one."""
        text = name.strip().strip("\"'").strip()
        for path in self._candidates(text):
            if inside(path, self.paths) and path.exists():
                return path
        raise NotShared(
            f"{name!r} is not in the shared folders ({', '.join(self.names)}). "
            "Tool list_files shows what is there."
        )

    def _candidates(self, text: str) -> list[Path]:
        if not text:
            return []
        if os.path.isabs(text) or text.startswith("~"):
            return [_absolute(text)]
        parts = Path(text).parts
        out = [
            root.joinpath(*parts[1:])
            for name, root in self._roots.items()
            if parts and name.lower() == parts[0].lower()
        ]
        out += [root / text for root in self.paths]
        return [Path(os.path.abspath(p)) for p in out]

    def file(self, name: str) -> Path:
        """`find` for a file."""
        path = self.find(name)
        if not path.is_file():
            raise NotShared(f"{name!r} is a folder; give a file in it.")
        return path

    def run(self, name: str) -> Path:
        """`find` for a run folder (a file in it is taken as its folder).

        Refused if a file in it is a link to a place that is not shared."""
        path = self.find(name)
        folder = path if path.is_dir() else path.parent
        self.check_links(folder.iterdir())
        return folder

    def check_links(self, paths: Iterable[Path]) -> None:
        """Raise if one of the paths leads out of the shared folders."""
        for path in paths:
            if not inside(path, self.paths):
                raise NotShared(
                    f"{self.show(path)} is a link to a place that is not shared. "
                    "Share that folder too, or remove the link."
                )

    # --- Names in answers -----------------------------------------------------

    def show(self, path: str | Path) -> str:
        """The name of a path in answers: ``runs/loop12/d3hsp``."""
        return self.hide(str(path)).replace(os.sep, "/")

    def hide(self, text: str) -> str:
        """Full paths in a text replaced by the names of the shared folders,
        and the home folder by ``~``."""
        for pattern, name in self._names:
            text = pattern.sub(lambda _, name=name: name, text)  # type: ignore[misc]
        return text

    def _patterns(self) -> list[tuple[re.Pattern[str], str]]:
        found: dict[str, str] = {}
        home = _home()
        named = [*self._roots.items(), *([] if home is None else [("~", home)])]
        for name, root in named:
            for path in (root, Path(os.path.realpath(root))):
                for form in (str(path), path.as_posix()):
                    found.setdefault(form, name)
        flags = re.IGNORECASE if os.name == "nt" else 0
        # The longest first: a shared folder inside another, or in the home.
        return [
            (re.compile(re.escape(form) + r"(?![\w.-])", flags), found[form])
            for form in sorted(found, key=len, reverse=True)
        ]
