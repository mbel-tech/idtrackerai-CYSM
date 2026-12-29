"""Saving when the drive of the session goes away."""

import importlib.util
import json
import os
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from qtpy.QtGui import QCloseEvent  # noqa: E402
from qtpy.QtWidgets import QApplication, QMessageBox  # noqa: E402

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="the Validator package imports PyTorch",
)
app = QApplication.instance() or QApplication([])


@pytest.fixture
def home(tmp_path, monkeypatch):
    from idtrackerai.extra_tools.validator import safe_files

    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    monkeypatch.setattr(safe_files, "MIN_FREE", 0)
    return tmp_path / "home"


@pytest.fixture
def session(tmp_path):
    folder = tmp_path / "drive" / "session_x"
    folder.mkdir(parents=True)
    (folder / "session.json").write_text("{}")
    (folder / "list_of_blobs.pickle").write_bytes(b"saved")
    timer = SimpleNamespace(start_time=datetime(2026, 12, 25, 18, 19, 15))
    return SimpleNamespace(
        session_folder=folder,
        path_to_session=folder / "session.json",
        timers={"Tracking session": timer},
        number_of_frames=20,
    )


class TestFiles:
    @pytest.mark.parametrize("fails", ["copyfile", "fsync", "replace"])
    def test_an_interrupted_copy_leaves_the_old_file(
        self, tmp_path, monkeypatch, fails
    ):
        from idtrackerai.extra_tools.validator import safe_files

        source, target = tmp_path / "new", tmp_path / "out" / "file"
        source.write_text("new")
        target.parent.mkdir()
        target.write_text("old")

        def broken(*args):
            raise OSError("the device is not connected")

        module = safe_files.shutil if fails == "copyfile" else os
        with monkeypatch.context() as patch:
            patch.setattr(module, fails, broken)
            with pytest.raises(OSError, match="not connected"):
                safe_files.put_file(source, target)
        assert target.read_text() == "old"
        assert [f.name for f in target.parent.iterdir()] == ["file"]
        safe_files.put_file(source, target)
        assert target.read_text() == "new"

    def test_a_file_in_use_for_a_moment(self, tmp_path, monkeypatch):
        from idtrackerai.utils import replace_file

        (tmp_path / "new").write_text("new")
        calls, replace = [], os.replace

        def busy(*args):
            calls.append(args)
            if len(calls) < 3:
                raise PermissionError("used by another process")
            replace(*args)

        monkeypatch.setattr(os, "replace", busy)
        replace_file(tmp_path / "new", tmp_path / "file")
        assert (tmp_path / "file").read_text() == "new"

    def test_session_json_is_replaced_whole(self, tmp_path, monkeypatch):
        from idtrackerai import Session
        from idtrackerai import session as module

        session = Session()
        session.session_folder = tmp_path
        (tmp_path / "session.json").write_text("the good one")

        def broken(*args, **kwargs):
            args[1].write("{ half of")
            raise OSError("the device is not connected")

        with monkeypatch.context() as patch:
            patch.setattr(module.json, "dump", broken)
            with pytest.raises(OSError):
                session.save()
        assert (tmp_path / "session.json").read_text() == "the good one"
        session.save()
        assert json.loads((tmp_path / "session.json").read_text())

    def test_only_a_newer_copy_is_offered(self, home, session):
        from idtrackerai.extra_tools.validator import safe_files

        blobs = session.session_folder / "list_of_blobs.pickle"
        assert safe_files.newer_local_copy(session, blobs) is None
        copy = safe_files.local_folder(session) / "list_of_blobs.pickle"
        assert copy.is_relative_to(home)
        safe_files.put_file(blobs, copy)
        assert safe_files.newer_local_copy(session, blobs) is None
        time = blobs.stat().st_mtime + 60
        os.utime(copy, (time, time))
        assert safe_files.newer_local_copy(session, blobs) == copy

    def test_another_tracking_with_the_same_name(self, home, session):
        from idtrackerai.extra_tools.validator.safe_files import local_folder

        first = local_folder(session)
        session.timers["Tracking session"].start_time = datetime(2026, 2, 3)
        assert local_folder(session) != first

    def test_a_session_copied_to_another_folder(self, home, session, tmp_path):
        from idtrackerai.extra_tools.validator.safe_files import local_folder

        first = local_folder(session)
        session.session_folder = tmp_path / "other" / "session_x"
        assert local_folder(session) != first

    def test_the_letter_of_the_drive_can_change(self, home, session):
        from idtrackerai.extra_tools.validator.safe_files import local_folder

        folders = set()
        for drive in "DE":
            session.session_folder = Path(f"{drive}:/data/session_x")
            folders.add(local_folder(session))
        assert len(folders) == (1 if os.name == "nt" else 2)

    def test_an_unwanted_copy_is_kept(self, home, session):
        from idtrackerai.extra_tools.validator import safe_files

        copy = safe_files.local_folder(session) / "list_of_blobs.pickle"
        safe_files.put_file(session.session_folder / "list_of_blobs.pickle", copy)
        safe_files.put_aside(copy)
        assert not copy.exists()
        assert len(list(home.rglob("*_not_used_*/list_of_blobs.pickle"))) == 1

    def test_no_copy_on_the_same_drive(self, home, session):
        from idtrackerai.extra_tools.validator.safe_files import keep_local_copy

        blobs = session.session_folder / "list_of_blobs.pickle"
        assert keep_local_copy(session, blobs) is None
        assert not home.exists()


@pytest.fixture
def gui(tmp_path, home, monkeypatch):
    from idtrackerai import ListOfBlobs, Session
    from idtrackerai.extra_tools.validator.validation_GUI import ValidationGUI

    gui = ValidationGUI()
    gui.autosave_timer.stop()
    gui.folder_timer.stop()
    gui.said = []
    for kind in ("info", "warning"):
        monkeypatch.setattr(
            gui.light_popup, kind, lambda title, _text: gui.said.append(title)
        )
        monkeypatch.setattr(QMessageBox, "critical", lambda *a: gui.said.append(a[1]))
        monkeypatch.setattr(QMessageBox, "warning", lambda *a: gui.said.append(a[1]))
    folder = tmp_path / "drive" / "session_x"
    (folder / "preprocessing").mkdir(parents=True)
    session = Session()
    session.session_folder = folder
    session.number_of_animals = 1
    session.version, session.estimated_accuracy = "test", 1.0
    session.width, session.height, session.frames_per_second = 200, 200, 25
    session.median_body_length = 50.0
    session.video_paths = []
    session.number_of_frames = 20
    session.trajectories_formats = ["npy", "csv"]
    blobs = ListOfBlobs([[] for _ in range(20)])
    for frame in range(20):
        blobs.add_blob(frame, (100.0 + frame, 100.0), 1)
    gui.id_labels.load(["1"], ["#ff0000"])
    gui.session, gui.blobs, gui.fragments = session, blobs, None
    gui.blobs_path = session.blobs_path
    gui.n_frames, gui.n_animals = 20, 1
    gui.trajectories = np.full((20, 1, 2), np.nan)
    gui.duplicated = np.zeros((20, 1), bool)
    gui.unidentified = np.zeros(20, bool)
    for widget in (gui.interpolator, gui.errorsExplorer):
        widget.set_references(
            gui.trajectories, gui.unidentified, gui.duplicated, blobs, None
        )
    gui.update_trajectories_range(0, 20)
    gui.unsaved_changes = True
    yield gui
    gui.unsaved_changes = False
    gui.deleteLater()


def drop(gui, gone: bool) -> None:
    """Unplugs or plugs the drive."""
    drive = gui.session.session_folder.parent
    away = drive.with_name("unplugged")
    os.rename(*((drive, away) if gone else (away, drive)))
    # nothing can be created where the drive was
    if gone:
        drive.write_text("")
    elif drive.is_file():
        raise AssertionError


def plug(gui) -> None:
    drive = gui.session.session_folder.parent
    drive.unlink()
    drop(gui, False)


def saved_positions(folder: Path) -> np.ndarray:
    file = folder / "trajectories" / "trajectories.npy"
    return np.load(file, allow_pickle=True).item()["trajectories"][:, 0]


class TestValidator:
    def test_a_drop_and_back(self, gui, home):
        from idtrackerai import ListOfBlobs
        from idtrackerai.extra_tools.validator.safe_files import local_folder

        gui.check_session_folder()
        assert gui.said == []
        drop(gui, True)
        gui.check_session_folder()
        gui.check_session_folder()
        assert gui.said == ["Drive missing"]  # said once
        assert "DRIVE MISSING" in gui.windowTitle()
        copy = ListOfBlobs.load(local_folder(gui.session) / "list_of_blobs.pickle")
        assert len(copy.blobs_in_video) == 20
        assert gui.unsaved_changes
        gui.blobs.remove_identity(5, 1)
        gui.update_trajectories_range(5)
        plug(gui)
        gui.check_session_folder()
        assert gui.save_thread.wait(20000)
        gui.finish_saving()
        assert not gui.unsaved_changes
        assert gui.said[-1] == "Drive back"
        assert "MISSING" not in gui.windowTitle()
        folder = gui.session.session_folder
        np.testing.assert_array_equal(
            np.isnan(saved_positions(folder)[:, 0]), np.arange(20) == 5
        )
        assert not list(folder.rglob("*.tmp"))

    def test_closing_waits_for_the_trajectories(self, gui, monkeypatch):
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Save
        )
        event = QCloseEvent()
        gui.closeEvent(event)
        assert event.isAccepted()
        assert saved_positions(gui.session.session_folder)[3, 0] == 103

    def test_it_stays_open_when_the_trajectories_fail(self, gui, monkeypatch):
        from idtrackerai.extra_tools.validator import validation_GUI

        def broken(*args):
            raise OSError("the device is not connected")

        monkeypatch.setattr(validation_GUI, "put_folder", broken)
        monkeypatch.setattr(
            QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Save
        )
        event = QCloseEvent()
        gui.closeEvent(event)
        assert not event.isAccepted()
        assert gui.said == ["Trajectories not saved"]
        assert gui.unsaved_changes

    def test_closing_without_the_drive(self, gui, monkeypatch):
        from idtrackerai.extra_tools.validator.safe_files import local_folder

        monkeypatch.setattr(
            QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Save
        )
        drop(gui, True)
        event = QCloseEvent()
        gui.closeEvent(event)
        assert event.isAccepted()
        assert gui.said == ["Session saved elsewhere"]
        assert (local_folder(gui.session) / "list_of_blobs.pickle").is_file()
