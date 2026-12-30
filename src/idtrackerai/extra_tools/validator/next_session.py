"""The order of the sessions of a folder."""

import re
from pathlib import Path


def by_name(folder: Path) -> tuple:
    """Sorts names as a file browser does, so that trial3 is before trial15."""
    parts = re.split(r"([0-9]+)", folder.name.casefold())
    return [int(p) if i % 2 else p for i, p in enumerate(parts)], folder.name


def next_session_folder(current: Path) -> Path | None:
    """The session after `current`, by name, in the same folder, or None.

    Only folders with a `session.json` are sessions. Raises OSError if the
    folder cannot be read.
    """
    following = [
        folder
        for folder in current.parent.iterdir()
        if by_name(folder) > by_name(current) and (folder / "session.json").is_file()
    ]
    return min(following, key=by_name, default=None)
