"""The button of the Validator that opens the next session of the folder."""

import importlib.util
import os
from types import SimpleNamespace

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from qtpy.QtWidgets import QApplication, QMessageBox  # noqa: E402

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="the Validator package imports PyTorch",
)
app = QApplication.instance() or QApplication([])


@pytest.fixture
def folder(tmp_path):
    for name in ("trial15_S1", "trial3_S2", "trial3_S1_cut", "trial4_S1"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "session.json").write_text("{}")
    (tmp_path / "trial3_S3").mkdir()  # not a session
    (tmp_path / "trial3_S4.mp4").write_text("")
    return tmp_path


def test_numbers_are_sorted_as_numbers(folder):
    from idtrackerai.extra_tools.validator.next_session import next_session_folder

    order = [folder / "trial3_S1_cut"]
    while (following := next_session_folder(order[-1])) is not None:
        order.append(following)
    names = [session.name for session in order]
    assert names == ["trial3_S1_cut", "trial3_S2", "trial4_S1", "trial15_S1"]


@pytest.fixture
def gui(folder, monkeypatch):
    from idtrackerai.extra_tools.validator.validation_GUI import ValidationGUI

    gui = ValidationGUI()
    gui.autosave_timer.stop()
    gui.folder_timer.stop()
    gui.said = []
    for kind in ("info", "warning"):
        monkeypatch.setattr(
            gui.light_popup, kind, lambda title, _text: gui.said.append(title)
        )
    monkeypatch.setattr(QMessageBox, "warning", lambda *a: gui.said.append(a[1]))
    gui.session = SimpleNamespace(session_folder=folder / "trial3_S2")
    gui.centralWidget().setEnabled(True)
    yield gui
    gui.unsaved_changes = False
    gui.deleteLater()


def test_the_button_opens_the_next_one(gui, folder, monkeypatch):
    opened = []
    monkeypatch.setattr(gui, "open_session", opened.append)
    gui.next_session_btn.click()
    assert opened == [folder / "trial4_S1"]


def test_the_last_one_and_a_missing_drive_open_nothing(gui, folder, monkeypatch):
    opened = []
    monkeypatch.setattr(gui, "open_session", opened.append)
    gui.session.session_folder = folder / "trial15_S1"
    gui.open_next_session()
    gui.session.session_folder = folder / "gone" / "trial3_S2"
    gui.open_next_session()
    assert opened == []
    assert gui.said == ["Last session", "Folder not found"]


def test_cancel_keeps_the_session(gui, monkeypatch):
    before = gui.session
    gui.unsaved_changes = True
    monkeypatch.setattr(
        QMessageBox, "question", lambda *a: QMessageBox.StandardButton.Cancel
    )
    gui.next_session_btn.click()
    assert gui.session is before and gui.unsaved_changes


def test_a_session_that_does_not_load_does_not_replace_the_open_one(gui, folder):
    before = gui.session
    other = SimpleNamespace(session_folder=folder / "trial4_S1")
    gui._finalize_loading(SimpleNamespace(blobs=None, session=other))
    assert gui.session is before
    assert gui.said == ["Loading session error"]
