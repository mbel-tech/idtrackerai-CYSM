"""Finding possible identity swaps and exchanging identities over a range."""

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from qtpy.QtWidgets import QApplication, QInputDialog  # noqa: E402

# Loaded by path for the reason given in validator_flagged_gaps_test.py
_spec = importlib.util.spec_from_file_location(
    "validator_swaps",
    Path(__file__).parent.parent
    / "src/idtrackerai/extra_tools/validator/widgets/swaps.py",
)
swaps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(swaps)

needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="the Validator package imports PyTorch",
)
app = QApplication.instance() or QApplication([])
N_FRAMES = 300


def walking() -> np.ndarray:
    """Three animals moving 1 px per frame, 200 px from each other."""
    traj = np.empty((N_FRAMES, 3, 2))
    for animal in range(3):
        traj[:, animal, 0] = np.arange(N_FRAMES)
        traj[:, animal, 1] = 100 + 200 * animal
    return traj


def exchange(traj: np.ndarray, start: int, stop: int) -> np.ndarray:
    traj = traj.copy()
    traj[start:stop, [0, 1]] = traj[start:stop, [1, 0]]
    return traj


def find(traj, duplicated=None, min_distance=40):
    if duplicated is None:
        duplicated = np.zeros(traj.shape[:2], bool)
    return swaps.find_swaps(traj, duplicated, min_distance)


class TestFindSwaps:
    def test_clean_tracks_have_none(self):
        assert find(walking()) == []

    def test_the_range_reaches_to_the_swap_back(self):
        assert find(exchange(walking(), 100, 150)) == [
            (1, 2, 100, 50),
            (1, 2, 150, 150),
        ]

    def test_across_a_gap(self):
        traj = exchange(walking(), 100, N_FRAMES)
        traj[90:110, 0] = np.nan
        assert find(traj) == [(1, 2, 110, 190)]

    def test_not_across_a_long_gap(self):
        traj = exchange(walking(), 100, N_FRAMES)
        traj[80:120, 0] = np.nan
        assert find(traj) == []

    def test_one_animal_jumping_is_not_a_swap(self):
        traj = walking()
        traj[100:, 0] += (0, 1500)
        assert find(traj) == []

    def test_duplicated_positions_are_ignored(self):
        traj = exchange(walking(), 100, 101)
        duplicated = np.zeros(traj.shape[:2], bool)
        duplicated[100, 0] = True
        assert find(traj, duplicated) == []

    def test_the_minimum_distance(self):
        traj = exchange(walking(), 100, N_FRAMES)
        assert find(traj, min_distance=390) and not find(traj, min_distance=410)


@needs_torch
class TestInTheValidator:
    @pytest.fixture
    def gui(self, monkeypatch):
        from idtrackerai import ListOfBlobs
        from idtrackerai.extra_tools.validator.validation_GUI import ValidationGUI

        gui = ValidationGUI()
        gui.autosave_timer.stop()
        monkeypatch.setattr(gui.light_popup, "info", lambda *args: None)
        monkeypatch.setattr(gui.video_player, "setCurrentFrame", lambda *args: None)
        monkeypatch.setattr(gui.video_player, "center_canvas_at", lambda *a, **k: None)
        traj = exchange(walking(), 100, 150)
        blobs = ListOfBlobs([[] for _ in range(N_FRAMES)])
        for frame in range(N_FRAMES):
            for animal in range(3):
                blobs.add_blob(frame, tuple(traj[frame, animal]), animal + 1)
        gui.blobs = blobs
        gui.n_frames, gui.n_animals = traj.shape[:2]
        gui.max_zoom = 100  # set when a session is opened
        gui.trajectories = np.full(traj.shape, np.nan)
        gui.duplicated = np.zeros(traj.shape[:2], bool)
        gui.unidentified = np.zeros(N_FRAMES, bool)
        for widget in (gui.interpolator, gui.errorsExplorer):
            widget.set_references(
                gui.trajectories, gui.unidentified, gui.duplicated, blobs, None
            )
        gui.update_trajectories_range(0, N_FRAMES)
        gui.centralWidget().setEnabled(True)
        yield gui
        gui.deleteLater()

    @staticmethod
    def select(gui, start):
        table = gui.errorsExplorer.table
        for row in range(table.rowCount()):
            if table.item(row, 0).text() == "Swap?" and table.item(
                row, 2
            ).text() == str(start):
                table.setCurrentCell(row, 0)
                return
        raise AssertionError(f"no Swap? row at {start}")

    def test_accepting_the_proposed_range(self, gui, monkeypatch):
        # answers with whatever value the dialog proposes
        monkeypatch.setattr(QInputDialog, "getInt", lambda *args: (args[3], True))
        before = gui.trajectories.copy()
        self.select(gui, 100)
        gui.errorsExplorer.swap_btn.click()
        np.testing.assert_array_equal(gui.trajectories, walking())
        assert gui.errorsExplorer.rows_of("Swap?") == []
        gui.undo_manager.undo()
        np.testing.assert_array_equal(gui.trajectories, before)

    def test_a_shorter_range(self, gui, monkeypatch):
        monkeypatch.setattr(QInputDialog, "getInt", lambda *args: (119, True))
        self.select(gui, 100)
        gui.errorsExplorer.swap_btn.click()
        np.testing.assert_array_equal(gui.trajectories, exchange(walking(), 120, 150))

    def test_cancelling_changes_nothing(self, gui, monkeypatch):
        monkeypatch.setattr(QInputDialog, "getInt", lambda *args: (args[3], False))
        before = gui.trajectories.copy()
        self.select(gui, 100)
        gui.errorsExplorer.swap_btn.click()
        np.testing.assert_array_equal(gui.trajectories, before)
        assert gui.undo_manager.stack == []

    def test_not_a_swap(self, gui):
        self.select(gui, 100)
        gui.errorsExplorer.not_a_swap_btn.click()
        assert gui.errorsExplorer.rows_of("Swap?") == [(1, 150, 150)]

    def test_sorting_by_every_column(self, gui):
        for column in range(4):
            gui.errorsExplorer.table.sortItems(column)

    def test_the_buttons_need_a_swap_row(self, gui):
        gui.errorsExplorer.table.setCurrentCell(-1, -1)
        gui.errorsExplorer.swap_btn.click()
        assert "Select a Swap?" in gui.errorsExplorer.missing_summary.text()


@needs_torch
def test_a_crossing_blob_and_an_earlier_removal():
    from idtrackerai import ListOfBlobs

    blobs = ListOfBlobs([[]])
    blobs.add_blob(0, (10.0, 10.0), 1)
    blob = blobs.blobs_in_video[0][0]
    blob.add_centroid((20.0, 20.0), 2)
    blob.add_centroid((30.0, 30.0), 3)
    blob.remove_centroid(3, (30.0, 30.0))
    blobs.swap_identities(0, 1, 2)
    assert list(blob.final_ids_and_centroids) == [(2, (10.0, 10.0)), (1, (20.0, 20.0))]
