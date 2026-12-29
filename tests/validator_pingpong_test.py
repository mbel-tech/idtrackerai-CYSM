"""Finding ping-pong episodes and choosing what to set as missing in them."""

import importlib.util
from pathlib import Path

import numpy as np

# Loaded by path for the reason given in validator_flagged_gaps_test.py
_spec = importlib.util.spec_from_file_location(
    "validator_pingpong",
    Path(__file__).parent.parent
    / "src/idtrackerai/extra_tools/validator/widgets/pingpong.py",
)
pingpong = importlib.util.module_from_spec(_spec)
# dataclasses looks the module up while the class is being built
import sys  # noqa: E402

sys.modules[_spec.name] = pingpong
_spec.loader.exec_module(pingpong)

N_FRAMES = 400
THRESHOLD = 80.0
HOME = np.array([100.0, 100.0])
OTHER = np.array([600.0, 500.0])


def still() -> np.ndarray:
    """Two animals that do not move, 640 px apart."""
    traj = np.empty((N_FRAMES, 2, 2))
    traj[:, 0] = HOME
    traj[:, 1] = OTHER
    return traj


def flipping(stays: list[tuple[int, int]]) -> np.ndarray:
    """Animal 1 is at animal 2's place during `stays`, both ends included."""
    traj = still()
    for first, last in stays:
        traj[first : last + 1, 0] = OTHER
    return traj


def test_no_jumps_no_episode():
    assert pingpong.find_pingpong(still(), THRESHOLD) == []


def test_there_and_back_is_not_ping_pong():
    assert pingpong.find_pingpong(flipping([(100, 104)]), THRESHOLD) == []


def test_three_jumps_make_an_episode():
    # away at 100, back at 103, away at 106 and it stays there
    traj = flipping([(100, 102), (106, N_FRAMES - 1)])
    (episode,) = pingpong.find_pingpong(traj, THRESHOLD)
    assert episode.identity == 1
    assert episode.stays == ((100, 102), (103, 105))
    assert (episode.start, episode.length, episode.n_jumps) == (100, 6, 3)


def test_jumps_far_apart_are_separate():
    traj = flipping([(100, 102), (200, 202)])
    assert pingpong.find_pingpong(traj, THRESHOLD) == []
    traj = flipping([(100, 102), (140, 142)])
    (episode,) = pingpong.find_pingpong(traj, THRESHOLD)
    assert episode.stays == ((100, 102), (103, 139), (140, 142))


def test_a_fast_animal_is_not_an_episode():
    traj = still()
    traj[:, 0, 0] = 100 + 0.9 * THRESHOLD * np.arange(N_FRAMES)
    assert pingpong.find_pingpong(traj, THRESHOLD) == []


def test_missing_frames_inside_a_stay():
    traj = flipping([(100, 104), (110, 114)])
    traj[102, 0] = np.nan
    traj[107:109, 0] = np.nan
    (episode,) = pingpong.find_pingpong(traj, THRESHOLD)
    assert episode.stays == ((100, 104), (105, 109), (110, 114))


def test_no_jump_is_seen_across_a_long_gap():
    traj = flipping([(100, 104), (110, 114)])
    traj[105:110, 0] = np.nan  # six frames between 104 and 110
    assert pingpong.find_pingpong(traj, THRESHOLD) == []


def test_other_identity_is_reported_with_its_own_number():
    traj = still()
    for first in (100, 106, 112):
        traj[first : first + 3, 1] = HOME
    (episode,) = pingpong.find_pingpong(traj, THRESHOLD)
    assert episode.identity == 2
    assert len(episode.stays) == 5


# ---------------------------------------------------------------- Validator

import os  # noqa: E402

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import pytest  # noqa: E402
from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

needs_torch = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="the Validator package imports PyTorch",
)
app = QApplication.instance() or QApplication([])

PLACES = [(100.0, 100.0), (100.0, 300.0), (100.0, 500.0)]
EMPTY = (900.0, 100.0)
FLIPS = [(500, 502), (506, 508), (512, 514)]


@needs_torch
class TestInTheValidator:
    """Three still animals. Identity 1 flips to an empty spot three times,
    identity 2 is not tracked from 600 to 609, and animal 3 is out of the
    picture from 700 to 709."""

    @pytest.fixture
    def gui(self, monkeypatch):
        from idtrackerai import ListOfBlobs
        from idtrackerai.extra_tools.validator.validation_GUI import ValidationGUI
        from idtrackerai.extra_tools.validator.widgets.picture_check import PictureCheck

        gui = ValidationGUI()
        gui.autosave_timer.stop()
        monkeypatch.setattr(gui.light_popup, "info", lambda *args: None)
        traj = np.empty((1000, 3, 2))
        traj[:] = PLACES
        for first, last in FLIPS:
            traj[first : last + 1, 0] = EMPTY
        traj[600:610, 1] = np.nan
        traj[700:710, 2] = np.nan
        blobs = ListOfBlobs([[] for _ in range(len(traj))])
        for frame in range(len(traj)):
            for animal in range(3):
                if not np.isnan(traj[frame, animal, 0]):
                    blobs.add_blob(frame, tuple(traj[frame, animal]), animal + 1)
        gui.blobs = blobs
        gui.n_frames, gui.n_animals = traj.shape[:2]
        gui.max_zoom = 400  # set when a session is opened; a row click needs it
        gui.trajectories = np.full(traj.shape, np.nan)
        gui.duplicated = np.zeros(traj.shape[:2], bool)
        gui.unidentified = np.zeros(len(traj), bool)
        for widget in (gui.interpolator, gui.errorsExplorer):
            widget.set_references(
                gui.trajectories, gui.unidentified, gui.duplicated, blobs, None
            )
        gui.update_trajectories_range(0, gui.n_frames)
        gui.centralWidget().setEnabled(True)

        def read_frame(frame: int) -> np.ndarray:
            image = np.full((600, 1000), 180, np.uint8)
            for animal, (x, y) in enumerate(PLACES):
                if animal == 2 and 700 <= frame < 710:
                    continue
                image[int(y) - 8 : int(y) + 9, int(x) - 25 : int(x) + 26] = 40
            return image

        explorer = gui.errorsExplorer
        explorer.picture_for_tests = PictureCheck(
            np.full((600, 1000), 180, np.uint8), read_frame, 20, source="test"
        )
        explorer.pingpong_speed.setValue(80)
        yield gui
        gui.deleteLater()

    @staticmethod
    def use_picture(explorer) -> None:
        explorer._picture = explorer.picture_for_tests
        explorer._picture_ready = True

    def test_listed_only_when_enabled(self, gui):
        explorer = gui.errorsExplorer
        assert explorer.rows_of("Ping-pong") == [(1, 500, 15)]
        explorer.pingpong_speed.setValue(0)
        assert explorer.rows_of("Ping-pong") == []

    def test_without_a_background_nothing_is_removed(self, gui):
        explorer = gui.errorsExplorer
        before = gui.trajectories.copy()
        explorer.pingpong_to_missing_btn.click()
        np.testing.assert_array_equal(gui.trajectories, before)
        assert "no background" in explorer.missing_summary.text()
        assert gui.undo_manager.stack == []

    def test_the_picture_keeps_the_positions_on_the_animal(self, gui):
        explorer = gui.errorsExplorer
        self.use_picture(explorer)
        before = gui.trajectories.copy()
        explorer.pingpong_to_missing_btn.click()
        expected = before.copy()
        for first, last in FLIPS:
            expected[first : last + 1, 0] = np.nan
        np.testing.assert_array_equal(gui.trajectories, expected)
        assert "9 positions on no animal" in explorer.missing_summary.text()
        assert explorer.rows_of("Ping-pong") == []
        assert len(gui.undo_manager.stack) == 1
        gui.undo_manager.undo()
        np.testing.assert_array_equal(gui.trajectories, before)

    def test_flips_between_real_animals_are_left(self, gui):
        explorer = gui.errorsExplorer
        self.use_picture(explorer)
        for first, last in FLIPS:
            for frame in range(first, last + 1):
                gui.blobs.remove_identity(frame, 1)
                gui.blobs.remove_identity(frame, 3)
                gui.blobs.add_blob(frame, PLACES[2], 1)
        gui.update_trajectories_range(0, gui.n_frames)
        explorer.update_list_of_errors()
        before = gui.trajectories.copy()
        explorer.pingpong_to_missing_btn.click()
        np.testing.assert_array_equal(gui.trajectories, before)
        assert explorer.rows_of("Ping-pong") == [(1, 500, 15)]
        assert "1 rows are left for you" in explorer.missing_summary.text()

    def test_a_jump_onto_an_animal_is_kept(self, gui):
        explorer = gui.errorsExplorer
        self.use_picture(explorer)
        for frame in range(800, 806):
            gui.blobs.remove_identity(frame, 1)
            # an animal for three frames, then an empty spot far from it
            gui.blobs.add_blob(frame, PLACES[2] if frame < 803 else EMPTY, 1)
        gui.update_trajectories_range(0, gui.n_frames)
        explorer.jumps_th.setValue(5)
        explorer.update_list_of_errors()
        assert any(row[1] == 800 for row in explorer.rows_of("Jump"))
        explorer.jumps_to_missing_btn.click()
        assert not np.isnan(gui.trajectories[800:803, 0]).any()
        assert np.isnan(gui.trajectories[803:806, 0]).all()

    def test_a_duplicate_keeps_the_only_position_on_an_animal(self, gui):
        explorer = gui.errorsExplorer
        self.use_picture(explorer)
        for frame in range(200, 230):
            gui.blobs.add_blob(frame, (400.0, 420.0), 1)  # nothing there
        for frame in range(300, 330):
            gui.blobs.add_blob(frame, PLACES[1], 1)  # on animal 2
        gui.update_trajectories_range(0, gui.n_frames)
        explorer.update_list_of_errors()
        assert explorer.rows_of("Dupl") == [(1, 200, 30), (1, 300, 30)]
        explorer.duplicates_to_missing_btn.click()
        np.testing.assert_allclose(gui.trajectories[200:230, 0], [PLACES[0]] * 30)
        assert np.isnan(gui.trajectories[300:330, 0]).all()
        np.testing.assert_allclose(gui.trajectories[300:330, 1], [PLACES[1]] * 30)
        assert explorer.rows_of("Dupl") == []
        assert "30 frames set to miss ID, 30" in explorer.missing_summary.text()
        assert len(gui.undo_manager.stack) == 1
        gui.undo_manager.undo()
        assert explorer.rows_of("Dupl") == [(1, 200, 30), (1, 300, 30)]

    def test_the_pair_filter_is_respected(self, gui):
        explorer = gui.errorsExplorer
        explorer.id_1.setValue(2)
        explorer.id_2.setValue(3)
        explorer.filter_pair_btn.setChecked(True)
        before = gui.trajectories.copy()
        explorer.pingpong_to_missing_btn.click()
        np.testing.assert_array_equal(gui.trajectories, before)
        assert "No ping-pong" in explorer.missing_summary.text()

    def test_an_episode_on_a_duplication_is_left(self, gui):
        explorer = gui.errorsExplorer
        self.use_picture(explorer)
        for frame in range(503, 506):
            gui.blobs.add_blob(frame, (400.0, 420.0), 1)
        gui.update_trajectories_range(0, gui.n_frames)
        explorer.update_list_of_errors()
        before = gui.trajectories.copy()
        explorer.pingpong_to_missing_btn.click()
        np.testing.assert_array_equal(gui.trajectories, before)
        assert "1 touch a duplicate" in explorer.missing_summary.text()

    def flagged(self, explorer) -> list[tuple[int, int, int]]:
        return sorted(explorer.flagged_gaps())

    def test_a_gap_is_flagged_only_where_the_picture_shows_an_animal(self, gui):
        explorer = gui.errorsExplorer
        self.use_picture(explorer)
        explorer.flag_unambiguous_btn.click()
        assert self.flagged(explorer) == [(2, 600, 10)]
        assert (
            "left 1 where the picture shows no animal" in explorer.flag_summary.text()
        )

    def test_the_picture_check_can_be_switched_off(self, gui):
        explorer = gui.errorsExplorer
        self.use_picture(explorer)
        explorer.check_picture.setCheckState(Qt.CheckState.Unchecked)
        explorer.flag_unambiguous_btn.click()
        assert self.flagged(explorer) == [(2, 600, 10), (3, 700, 10)]
        assert "picture" not in explorer.flag_summary.text()

    def test_without_a_background_gaps_are_flagged_as_before(self, gui):
        explorer = gui.errorsExplorer
        explorer.flag_unambiguous_btn.click()
        assert self.flagged(explorer) == [(2, 600, 10), (3, 700, 10)]
        assert "not checked: no background" in explorer.flag_summary.text()

    def test_clicking_a_row_goes_to_the_episode(self, gui):
        explorer = gui.errorsExplorer
        seen = []
        explorer.go_to_error.connect(lambda *args: seen.append(args))
        row = next(
            row
            for row in range(explorer.table.rowCount())
            if explorer.table.item(row, 0).text() == "Ping-pong"
        )
        explorer.cell_clicked(row, 0)
        kind, start, length, where, identity = seen[0]
        assert (kind, start, length, identity) == ("Ping-pong", 500, 15, 1)
        assert where.shape == (16, 2)
