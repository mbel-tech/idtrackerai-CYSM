"""The left panel of the Validator: one type of error at a time, and its tools."""

import importlib.util
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtWidgets import QApplication  # noqa: E402

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="the Validator package imports PyTorch",
)
app = QApplication.instance() or QApplication([])

N_FRAMES = 1000


@pytest.fixture
def gui(monkeypatch):
    from idtrackerai import ListOfBlobs
    from idtrackerai.extra_tools.validator.validation_GUI import ValidationGUI

    gui = ValidationGUI()
    gui.autosave_timer.stop()
    monkeypatch.setattr(gui.light_popup, "info", lambda *args: None)
    traj = np.empty((N_FRAMES, 3, 2))
    for animal in range(3):
        traj[:, animal] = (100, 100 + 300 * animal)
    traj[500:510, 0] = (900, 100)  # jumps
    blobs = ListOfBlobs([[] for _ in range(N_FRAMES)])
    for frame in range(N_FRAMES):
        for animal in range(3):
            if animal == 2 and (600 <= frame < 610 or 800 <= frame < 805):
                continue  # two gaps
            blobs.add_blob(frame, tuple(traj[frame, animal]), animal + 1)
    for frame in range(200, 230):  # identity 2 twice
        blobs.add_blob(frame, (400.0, 420.0), 2)
    for frame in range(700, 720):
        blobs.add_blob(frame, (500.0, 500.0), 0)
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
    gui.update_trajectories_range(0, gui.n_frames)
    gui.centralWidget().setEnabled(True)
    yield gui
    gui.deleteLater()


def visible(explorer) -> list[tuple[str, int]]:
    """`(type, start)` of the rows that can be seen, from top to bottom."""
    table = explorer.table
    return [
        (table.item(row, 0).text(), int(table.item(row, 2).text()))
        for row in range(table.rowCount())
        if not table.isRowHidden(row)
    ]


def shown_tools(explorer) -> list[str]:
    return [kind for kind, box in explorer.fix_boxes.items() if not box.isHidden()]


class TestOneTypeAtATime:
    def test_a_button_shows_only_its_type(self, gui):
        explorer = gui.errorsExplorer
        everything = visible(explorer)
        assert {kind for kind, _ in everything} == {"Jump", "Miss id", "Dupl", "No id"}
        explorer.type_buttons["Miss id"].click()
        assert sorted(visible(explorer)) == [("Miss id", 600), ("Miss id", 800)]
        explorer.type_buttons["All"].click()
        assert visible(explorer) == everything

    def test_the_counts_do_not_depend_on_the_button(self, gui):
        explorer = gui.errorsExplorer
        texts = {kind: btn.text() for kind, btn in explorer.type_buttons.items()}
        assert texts["Miss id"] == "Miss id  2"
        assert texts["Ping-pong"] == "Ping-pong  0"
        assert texts["All"] == f"All  {explorer.table.rowCount()}"
        explorer.type_buttons["Dupl"].click()
        explorer.update_list_of_errors()
        assert texts == {k: btn.text() for k, btn in explorer.type_buttons.items()}

    def test_the_choice_survives_a_rebuilt_list(self, gui):
        explorer = gui.errorsExplorer
        explorer.type_buttons["Miss id"].click()
        explorer.update_list_of_errors()
        assert sorted(visible(explorer)) == [("Miss id", 600), ("Miss id", 800)]

    @pytest.mark.parametrize("column", [1, 2, 3])
    @pytest.mark.parametrize("order", list(Qt.SortOrder))
    def test_sorting_does_not_bring_other_types_back(self, gui, column, order):
        explorer = gui.errorsExplorer
        explorer.type_buttons["Miss id"].click()
        explorer.table.sortItems(column, order)
        assert sorted(visible(explorer)) == [("Miss id", 600), ("Miss id", 800)]

    def test_next_stays_inside_the_type(self, gui):
        explorer = gui.errorsExplorer
        explorer.type_buttons["Miss id"].click()
        starts = []
        for _ in range(4):
            explorer.select_next_error()
            assert explorer.selected_error[0] == "Miss id"
            starts.append(explorer.selected_error[2])
        assert starts[:2] == starts[2:]
        assert sorted(starts[:2]) == [600, 800]

    def test_next_with_nothing_to_show(self, gui):
        explorer = gui.errorsExplorer
        explorer.type_buttons["Ping-pong"].click()
        explorer.select_next_error()
        assert not hasattr(explorer, "selected_error")

    def test_autoselect_takes_the_first_that_is_shown(self, gui):
        explorer = gui.errorsExplorer
        explorer.type_buttons["Dupl"].click()
        explorer.autoselect_errors.setChecked(True)
        explorer.update_list_of_errors()
        assert explorer.selected_error[0] == "Dupl"

    def test_changing_the_type_keeps_the_flags(self, gui):
        explorer = gui.errorsExplorer
        explorer.flag_unambiguous_btn.click()
        flagged = explorer.flagged_gaps()
        assert len(flagged) == 2
        explorer.type_buttons["Jump"].click()
        explorer.type_buttons["Miss id"].click()
        assert explorer.flagged_gaps() == flagged

    def test_a_hidden_row_is_not_left_selected(self, gui):
        explorer = gui.errorsExplorer
        explorer.type_buttons["Dupl"].click()
        explorer.select_next_error()
        explorer.type_buttons["Miss id"].click()
        assert explorer.table.currentRow() == -1


class TestTools:
    def test_only_the_tools_of_the_type_are_shown(self, gui):
        explorer = gui.errorsExplorer
        for kind in ("Dupl", "Ping-pong", "Jump", "Miss id", "Swap?", "No id"):
            explorer.type_buttons[kind].click()
            assert shown_tools(explorer) == [kind]
            assert explorer.pick_a_row_hint.isHidden()

    def test_with_all_they_follow_the_selected_row(self, gui):
        explorer = gui.errorsExplorer
        assert shown_tools(explorer) == []
        assert not explorer.pick_a_row_hint.isHidden()
        for row in range(explorer.table.rowCount()):
            explorer.table.setCurrentCell(row, 0)
            assert shown_tools(explorer) == [explorer.table.item(row, 0).text()]

    def test_every_tool_is_in_the_box_of_its_type(self, gui):
        explorer = gui.errorsExplorer
        for kind, tools in {
            "Dupl": ["duplicates_to_missing_btn", "max_duplication"],
            "Ping-pong": [
                "pingpong_speed",
                "pingpong_to_missing_btn",
                "setup_background_btn",
            ],
            "Jump": [
                "jumps_th_label",
                "jumps_th",
                "reset_jumps",
                "jumps_to_missing_btn",
            ],
            "Miss id": [
                "vicinity_threshold",
                "check_picture",
                "flag_unambiguous_btn",
                "interpolate_flagged_btn",
                "gap_background_btn",
            ],
            "Swap?": ["min_swap", "swap_btn", "not_a_swap_btn"],
        }.items():
            for tool in tools:
                assert explorer.fix_boxes[kind].isAncestorOf(getattr(explorer, tool))

    def test_the_result_of_a_fix_can_be_read(self, gui):
        explorer = gui.errorsExplorer
        explorer.type_buttons["Jump"].click()
        assert explorer.missing_summary.isHidden()
        explorer.jumps_to_missing_btn.click()
        assert "1 jumps set to miss ID" in explorer.missing_summary.text()
        assert not explorer.missing_summary.isHidden()
        assert explorer.type_buttons["Jump"].text() == "Jump  2"

    def test_a_filter_in_use_can_be_seen_when_the_filters_are_closed(self, gui):
        explorer = gui.errorsExplorer
        assert explorer.filters_box.isHidden()
        assert explorer.filters_btn.text() == "Filters"
        explorer.min_duration.setValue(8)
        assert explorer.filters_btn.text() == "Filters (on)"
        explorer.min_duration.setValue(0)
        explorer.hide_no_id.setChecked(True)
        assert explorer.filters_btn.text() == "Filters (on)"
        explorer.filters_btn.click()
        assert not explorer.filters_box.isHidden()
        assert explorer.filters_box.isAncestorOf(gui.respect_tracking_intervals)

    def test_the_interpolator_shows_where_it_can_be_used(self, gui):
        explorer = gui.errorsExplorer
        explorer.type_buttons["Dupl"].click()
        assert gui.interpolator.isHidden()
        explorer.type_buttons["Miss id"].click()
        assert not gui.interpolator.isHidden()
        explorer.type_buttons["Dupl"].click()
        # started from the double click dialog, it has to be seen anyway
        gui.interpolator.set_interpolation_params(3, 600, 610)
        assert not gui.interpolator.isHidden()
        gui.interpolator.setActivated(False)
        assert gui.interpolator.isHidden()


class TestButtonsUnderTheVideo:
    @pytest.fixture
    def gap(self, gui):
        gui.interpolator.set_interpolation_params(3, 600, 610)
        return gui.interpolator

    def move_to(self, gui, frame: int) -> None:
        gui.interpolator.current_frame = frame

    def test_they_are_not_in_the_interpolator(self, gui):
        for button in (
            gui.interpolator.remove_centroid_btn,
            gui.interpolator.remove_to_here_btn,
        ):
            assert gui.video_player.isAncestorOf(button)
            assert not gui.interpolator.isAncestorOf(button)

    def test_they_only_work_with_a_gap(self, gui):
        interpolator = gui.interpolator
        buttons = (interpolator.remove_centroid_btn, interpolator.remove_to_here_btn)
        assert not any(button.isEnabled() for button in buttons)
        interpolator.set_interpolation_params(3, 600, 610)
        assert all(button.isEnabled() for button in buttons)
        interpolator.setActivated(False)
        assert not any(button.isEnabled() for button in buttons)
        before = gui.trajectories.copy()
        self.move_to(gui, 620)
        for button in buttons:
            button.click()
        assert np.array_equal(gui.trajectories, before, equal_nan=True)

    @pytest.mark.parametrize(
        "frame, first, last, span",
        [
            (620, 610, 620, "from frame 610 to 620"),
            (590, 590, 599, "from frame 590 to 599"),
            (610, 610, 610, "at frame 610"),
        ],
    )
    def test_it_says_what_it_removes_and_removes_that(
        self, gui, gap, frame, first, last, span
    ):
        self.move_to(gui, frame)
        assert gap.remove_to_here_btn.text() == f"Remove ID 3 {span} [Shift+R]"
        before = gui.trajectories.copy()
        gap.remove_to_here_btn.click()
        assert np.isnan(gui.trajectories[first : last + 1, 2]).all()
        assert not np.isnan(
            gui.trajectories[[599 if frame > 600 else 589, 621], 2]
        ).any()
        gui.undo_manager.undo()
        assert np.array_equal(gui.trajectories, before, equal_nan=True)

    def test_inside_the_gap_it_names_no_frames(self, gui, gap):
        self.move_to(gui, 605)
        assert gap.remove_to_here_btn.text() == "Remove from the gap to here [Shift+R]"

    def test_without_a_gap_it_names_no_frames(self, gui, gap):
        self.move_to(gui, 620)
        gap.setActivated(False)
        assert gap.remove_to_here_btn.text() == "Remove from the gap to here [Shift+R]"

    def test_the_shortcut_survives_a_new_text(self, gui, gap):
        for frame in (620, 605, 590):
            self.move_to(gui, frame)
            assert gap.remove_to_here_btn.shortcut().toString() == "Shift+R"
        assert gap.remove_centroid_btn.shortcut().toString() == "R"
