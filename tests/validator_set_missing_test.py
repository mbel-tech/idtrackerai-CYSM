"""Setting jumps and long duplications to missing from the list of errors."""

import importlib.util
import os
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

# Loaded by path for the reason given in validator_flagged_gaps_test.py
_spec = importlib.util.spec_from_file_location(
    "validator_cleanup",
    Path(__file__).parent.parent
    / "src/idtrackerai/extra_tools/validator/widgets/cleanup.py",
)
cleanup = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cleanup)
away_spans = cleanup.away_spans

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(
    not HAS_TORCH, reason="the Validator package imports PyTorch"
)
app = QApplication.instance() or QApplication([])

HOME, FAR = (100.0, 100.0), (900.0, 100.0)


def still(n_frames: int = 1000, n_animals: int = 1) -> np.ndarray:
    traj = np.empty((n_frames, n_animals, 2))
    for animal in range(n_animals):
        traj[:, animal] = (100, 100 + 300 * animal)
    return traj


class TestAwaySpans:
    def test_a_one_frame_spike(self):
        traj = still()
        traj[500, 0] = FAR
        # out and back are consecutive fast steps, so the list has one row
        assert away_spans(traj, [(1, 500, 2)], 200) == ([(1, 500, 1)], [])

    def test_everything_until_the_return_is_blanked(self):
        traj = still()
        traj[500:540, 0] = FAR
        spans = away_spans(traj, [(1, 500, 1), (1, 540, 1)], 200)
        assert spans == ([(1, 500, 40)], [])

    def test_good_positions_between_two_excursions_are_kept(self):
        traj = still()
        traj[500:510, 0] = FAR
        traj[520:530, 0] = FAR
        jumps = [(1, 500, 1), (1, 510, 1), (1, 520, 1), (1, 530, 1)]
        assert away_spans(traj, jumps, 200) == ([(1, 500, 10), (1, 520, 10)], [])

    def test_the_order_of_the_rows_does_not_matter(self):
        traj = still()
        traj[500:510, 0] = FAR
        traj[520:530, 0] = FAR
        jumps = [(1, 530, 1), (1, 520, 1), (1, 510, 1), (1, 500, 1)]
        assert away_spans(traj, jumps, 200) == ([(1, 500, 10), (1, 520, 10)], [])

    def test_a_jump_that_never_returns_is_unresolved(self):
        traj = still()
        traj[500:, 0] = FAR
        assert away_spans(traj, [(1, 500, 1)], 200) == ([], [(1, 500, 1)])

    def test_the_return_has_to_come_in_time(self):
        traj = still()
        traj[400:651, 0] = FAR
        jumps = [(1, 400, 1), (1, 651, 1)]
        assert away_spans(traj, jumps, 200)[0] == []
        traj[650, 0] = HOME
        jumps = [(1, 400, 1), (1, 650, 1)]
        assert away_spans(traj, jumps, 200) == ([(1, 400, 250)], [])

    def test_a_gap_before_the_return_is_part_of_the_span(self):
        traj = still()
        traj[500:510, 0] = FAR
        traj[510:520, 0] = np.nan
        assert away_spans(traj, [(1, 500, 1)], 200) == ([(1, 500, 20)], [])

    def test_a_short_stay_does_not_condemn_the_longer_one(self):
        # five frames at the wrong place, 100 at the right one, five wrong again
        traj = still()
        traj[:5, 0] = np.nan
        traj[5:10, 0] = FAR
        traj[110:115, 0] = FAR
        spans, unresolved = away_spans(
            traj, [(1, 10, 1), (1, 110, 1), (1, 115, 1)], 200
        )
        assert spans == [(1, 110, 5)]
        assert unresolved == [(1, 10, 1)]

    def test_identities_are_independent(self):
        traj = still(n_animals=2)
        traj[500:505, 1] = (900, 400)
        assert away_spans(traj, [(2, 500, 1), (2, 505, 1)], 200)[0] == [(2, 500, 5)]

    def test_the_input_is_not_modified(self):
        traj = still()
        traj[500, 0] = FAR
        copy = traj.copy()
        away_spans(traj, [(1, 500, 2)], 200)
        np.testing.assert_array_equal(traj, copy)


def test_a_path_is_split_where_it_jumps():
    path = still()[:, 0]
    path[500:503] = FAR
    path[501] = np.nan
    stays = cleanup.split_into_stays(path, 490, 510, 200)
    assert stays == [(490, 499), (500, 502), (503, 510)]
    path[:] = np.nan
    assert cleanup.split_into_stays(path, 490, 510, 200) == []


def test_frames_become_spans():
    assert cleanup.as_spans(2, [4, 5, 6, 9]) == [(2, 4, 3), (2, 9, 1)]
    assert cleanup.as_spans(2, []) == []


@needs_torch
class TestInTheValidator:
    @pytest.fixture
    def gui(self, monkeypatch):
        from idtrackerai import ListOfBlobs
        from idtrackerai.extra_tools.validator.validation_GUI import ValidationGUI

        gui = ValidationGUI()
        gui.autosave_timer.stop()
        monkeypatch.setattr(gui.light_popup, "info", lambda *args: None)
        traj = still(n_animals=3)
        traj[500:510, 0] = FAR
        blobs = ListOfBlobs([[] for _ in range(len(traj))])
        for frame in range(len(traj)):
            for animal in range(3):
                blobs.add_blob(frame, tuple(traj[frame, animal]), animal + 1)
        for frame in [*range(200, 230), *range(300, 310)]:  # identity 2 twice
            blobs.add_blob(frame, (400.0, 420.0), 2)
        gui.blobs = blobs
        gui.n_frames, gui.n_animals = traj.shape[:2]
        gui.trajectories = np.full(traj.shape, np.nan)
        gui.duplicated = np.zeros(traj.shape[:2], bool)
        gui.unidentified = np.zeros(len(traj), bool)
        for widget in (gui.interpolator, gui.errorsExplorer):
            widget.set_references(
                gui.trajectories, gui.unidentified, gui.duplicated, blobs, None
            )
        gui.update_trajectories_range(0, gui.n_frames)
        gui.centralWidget().setEnabled(True)
        yield gui
        gui.deleteLater()

    def test_jump_button_and_undo(self, gui):
        before = gui.trajectories.copy()
        jumps_of_the_duplicate = [(2, f, 1) for f in (200, 230, 300, 310)]
        assert gui.errorsExplorer.rows_of("Jump") == [
            (1, 500, 1),
            (1, 510, 1),
            *jumps_of_the_duplicate,
        ]
        gui.errorsExplorer.jumps_to_missing_btn.click()

        expected = before.copy()
        expected[500:510, 0] = np.nan
        np.testing.assert_array_equal(gui.trajectories, expected)
        # those only go away with the duplication
        assert gui.errorsExplorer.rows_of("Jump") == jumps_of_the_duplicate
        assert "4 touch a duplicate" in gui.errorsExplorer.missing_summary.text()
        assert gui.errorsExplorer.rows_of("Miss id") == [(1, 500, 10)]
        assert not gui.unidentified.any()
        assert "1 jump" in gui.errorsExplorer.missing_summary.text()
        assert "was not checked" in gui.errorsExplorer.missing_summary.text()

        assert len(gui.undo_manager.stack) == 1
        gui.undo_manager.undo()
        np.testing.assert_array_equal(gui.trajectories, before)

    def test_only_duplications_longer_than_the_limit(self, gui):
        explorer = gui.errorsExplorer
        assert explorer.rows_of("Dupl") == [(2, 200, 30), (2, 300, 10)]
        explorer.max_duplication.setValue(10)
        explorer.duplicates_to_missing_btn.click()

        assert explorer.rows_of("Dupl") == [(2, 300, 10)]
        assert explorer.rows_of("Miss id") == [(2, 200, 30)]
        assert not gui.unidentified.any()

        gui.undo_manager.undo()
        assert explorer.rows_of("Dupl") == [(2, 200, 30), (2, 300, 10)]

    def test_the_pair_filter_is_respected(self, gui):
        explorer = gui.errorsExplorer
        explorer.id_1.setValue(1)
        explorer.id_2.setValue(3)
        explorer.filter_pair_btn.setChecked(True)
        explorer.duplicates_to_missing_btn.click()
        explorer.filter_pair_btn.setChecked(False)
        assert explorer.rows_of("Dupl") == [(2, 200, 30), (2, 300, 10)]

    def test_a_failure_leaves_nothing_half_done(self, gui, monkeypatch):
        before = gui.trajectories.copy()
        remove = gui.blobs.remove_identity

        def fails_at_505(frame, identity):
            if frame == 505:
                raise RuntimeError
            return remove(frame, identity)

        monkeypatch.setattr(gui.blobs, "remove_identity", fails_at_505)
        with pytest.raises(RuntimeError):
            gui.set_missing([(1, 500, 10)], "test")
        gui.update_trajectories_range(0, gui.n_frames)
        np.testing.assert_array_equal(gui.trajectories, before)
        assert gui.undo_manager.stack == []

    def test_no_id_rows_can_be_hidden(self, gui):
        explorer = gui.errorsExplorer
        for frame in range(700, 720):
            gui.blobs.add_blob(frame, (500.0, 500.0), 0)
        gui.update_trajectories_range(0, gui.n_frames)
        others = len(explorer.rows_of("Dupl"))
        assert explorer.rows_of("No id") == [(-1, 700, 20)]
        explorer.hide_no_id.setChecked(True)
        assert explorer.rows_of("No id") == []
        assert len(explorer.rows_of("Dupl")) == others
        explorer.hide_no_id.setChecked(False)
        assert explorer.rows_of("No id") == [(-1, 700, 20)]

    def interpolate(self, gui, start, end):
        """A gap of identity 3 from `start` to `end`, open in the interpolator."""
        gui.set_missing([(3, start, end - start)], "a gap")
        gui.interpolator.set_interpolation_params(3, start, end)
        gui.interpolator.setActivated(True)

    def test_remove_from_the_gap_to_a_later_frame(self, gui):
        self.interpolate(gui, 600, 610)
        before = gui.trajectories.copy()
        gui.interpolator.current_frame = 640
        gui.interpolator.remove_to_current_frame()
        assert np.isnan(gui.trajectories[600:641, 2]).all()
        assert not np.isnan(gui.trajectories[641, 2]).any()
        assert not np.isnan(gui.trajectories[:, :2]).any()
        assert (gui.interpolator.start, gui.interpolator.end) == (600, 641)
        gui.undo_manager.undo()
        assert np.array_equal(gui.trajectories, before, equal_nan=True)

    def test_remove_from_an_earlier_frame_to_the_gap(self, gui):
        self.interpolate(gui, 600, 610)
        gui.interpolator.current_frame = 580
        gui.interpolator.remove_to_current_frame()
        assert np.isnan(gui.trajectories[580:610, 2]).all()
        assert not np.isnan(gui.trajectories[579, 2]).any()
        assert not np.isnan(gui.trajectories[610, 2]).any()
        assert (gui.interpolator.start, gui.interpolator.end) == (580, 610)

    def test_inside_the_gap_there_is_nothing_to_remove(self, gui, monkeypatch):
        self.interpolate(gui, 600, 610)
        warnings = []
        monkeypatch.setattr(
            gui.interpolator.popup, "warning", lambda *args: warnings.append(args)
        )
        before = gui.trajectories.copy()
        gui.interpolator.current_frame = 605
        gui.interpolator.remove_to_current_frame()
        assert len(warnings) == 1
        assert np.array_equal(gui.trajectories, before, equal_nan=True)


@needs_torch
class TestRemoveIdentity:
    @pytest.fixture
    def blobs(self):
        from idtrackerai import ListOfBlobs

        blobs = ListOfBlobs([[]])
        blobs.add_blob(0, (10.0, 10.0), 1)
        return blobs

    def test_an_identity_twice_in_one_blob(self, blobs):
        blob = blobs.blobs_in_video[0][0]
        blob.add_centroid((20.0, 20.0), 2)
        blob.add_centroid((30.0, 30.0), 1)
        assert blobs.remove_identity(0, 1) == 2
        assert list(blob.final_ids_and_centroids) == [(2, (20.0, 20.0))]

    def test_a_blob_that_already_has_a_removal(self, blobs):
        blob = blobs.blobs_in_video[0][0]
        blob.add_centroid((20.0, 20.0), 2)
        blob.remove_centroid(1, (10.0, 10.0))
        assert blobs.remove_identity(0, 2) == 1
        assert list(blob.final_ids_and_centroids) == []

    def test_a_crossing_as_the_tracker_leaves_it(self, blobs):
        blob = blobs.blobs_in_video[0][0]
        blob.user_generated_identities = blob.user_generated_centroids = None
        blob.identities_corrected_closing_gaps = [1, 3]
        blob.interpolated_centroids = [(10.0, 10.0), (40.0, 40.0)]
        assert blobs.remove_identity(0, 1) == 1
        assert list(blob.final_ids_and_centroids) == [(3, (40.0, 40.0))]

    def test_an_absent_identity_changes_nothing(self, blobs):
        assert blobs.remove_identity(0, 4) == 0
        assert len(list(blobs.blobs_in_video[0][0].final_ids_and_centroids)) == 1
