"""Files that survive a drive that goes away in the middle of a save.

External drives disconnect for a moment, and a file that was being written then
stays cut short. So every file is written with another name next to the good one
and takes its place when it is complete, and the last save of a session that is
on another drive is also kept in the home folder.
"""

import logging
import shutil
from contextlib import suppress
from datetime import datetime
from pathlib import Path
from zlib import crc32

from idtrackerai.utils import replace_file

LOCAL_COPIES = "idtrackerai_backups"
"In the home folder."
MIN_FREE = 2_000_000_000
"Bytes that have to stay free on the drive of the home folder."
SAME_TIME = 3
"Seconds. exFAT drives round the time of a file to 2 seconds."
BLOBS, SESSION = "list_of_blobs.pickle", "session.json"


def put_file(source: Path, target: Path) -> None:
    """Copies a file so that `target` is either the old one or all of the new."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".tmp")
    try:
        shutil.copyfile(source, partial)
        if partial.stat().st_size != source.stat().st_size:
            raise OSError(f"{target} could not be written completely")
        shutil.copystat(source, partial)
        replace_file(partial, target)
    except BaseException:
        with suppress(OSError):
            partial.unlink()
        raise


def put_folder(source: Path, target: Path) -> None:
    """Copies the files of a folder over those with the same names in another."""
    for file in sorted(source.rglob("*")):
        if file.is_file():
            put_file(file, target / file.relative_to(source))


def local_folder(session) -> Path:
    """Where the copies of a session go.

    The name says which session it is and when it was tracked. A session that was
    copied to another folder has both the same, so the last part comes from its
    path, without the letter of the drive because that one can change.
    """
    name = session.session_folder.name
    timer = (getattr(session, "timers", None) or {}).get("Tracking session")
    start = getattr(timer, "start_time", None)
    if start is not None:
        name += f"_{start:%Y%m%d_%H%M%S}"
    path = session.session_folder.absolute()
    where = "/".join(path.parts[1:]).lower() + f"|{session.number_of_frames}"
    name += f"_{crc32(where.encode()):08x}"
    return Path.home() / LOCAL_COPIES / name


def keep_local_copy(session, blobs_path: Path) -> Path | None:
    """Copies what was just saved to the home folder. It never raises.

    Nothing is done for sessions that already are on that drive.
    """
    folder = local_folder(session)
    try:
        if blobs_path.resolve().anchor == folder.resolve().anchor:
            return None
        folder.mkdir(parents=True, exist_ok=True)
        if shutil.disk_usage(folder).free < MIN_FREE + blobs_path.stat().st_size:
            logging.warning("No space for a local copy of the session in %s", folder)
            return None
        put_file(session.path_to_session, folder / SESSION)
        put_file(blobs_path, folder / BLOBS)
    except OSError as exc:
        logging.warning("The session could not be copied to %s: %s", folder, exc)
        return None
    return folder


def newer_local_copy(session, blobs_path: Path) -> Path | None:
    """The local copy, if it has corrections that did not reach the session."""
    copy = local_folder(session) / BLOBS
    try:
        copied = copy.stat().st_mtime
    except OSError:
        return None
    try:
        saved = blobs_path.stat().st_mtime
    except OSError:
        return copy
    return copy if copied > saved + SAME_TIME else None


def put_aside(copy: Path) -> None:
    """Keeps a copy that was not wanted where the next save does not replace it."""
    folder = copy.parent
    aside = folder.with_name(f"{folder.name}_not_used_{datetime.now():%m%d_%H%M%S}")
    try:
        folder.rename(aside)
    except OSError as exc:
        logging.warning("%s could not be renamed: %s", folder, exc)


def is_reachable(folder: Path) -> bool:
    try:
        return folder.is_dir()
    except OSError:
        return False
