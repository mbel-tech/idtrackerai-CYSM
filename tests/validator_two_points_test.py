"""One animal with two points: finding it and making it one in the Validator."""

import importlib.util
import os

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np  # noqa: E402
import pytest  # noqa: E402
from qtpy.QtCore import Qt  # noqa: E402
from qtpy.QtWidgets import QApplication, QInputDialog  # noqa: E402

pytestmark = pytest.mark.skipif(
    importlib.util.find_spec("torch") is None,
    reason="the Validator package imports PyTorch",
)
app = QApplication.instance() or QApplication([])

N_FRAMES = 400
CUT = range(100, 120)  # animal 1 is cut in two, its tail has no ID
TWICE = range(150, 160)  # animal 2 has its ID next to a point without ID
LOST = range(200, 230)  # animal 3 has no ID
SPLASH = range(250, 255)  # something else touches the whole animal 1
CLOSE = range(300, 310)  # the tail of animal 1 has ID 2, and animal 2 has none


def outline(x: float, y: float, length: float = 100, width: float = 20):
    x, y, w, h = int(x), int(y), int(length / 2), int(width / 2)
    return np.array([[x - w, y - h], [x - w, y + h], [x + w, y + h], [x + w, y - h]])


def make_blob(frame, x, y, identities, length=100, points=None):
    from idtrackerai import Blob

    blob = Blob(outline(x, y, length), frame)
    blob.is_an_individual = len(identities) == 1
    blob.user_generated_identities = list(identities)
    blob.user_generated_centroids = list(points or [(float(x), float(y))])
    return blob


def make_frame(frame):
    x = 200 + frame // 10
    blobs = []
    if frame in CUT:
        blobs.append(make_blob(frame, x - 26, 100, [1], 44))
        blobs.append(make_blob(frame, x + 26, 100, [0], 44))
    elif frame in CLOSE:
        blobs.append(make_blob(frame, x - 26, 100, [1], 44))
        blobs.append(make_blob(frame, x + 26, 100, [2], 44))
    else:
        blobs.append(make_blob(frame, x, 100, [1]))
    if frame in SPLASH:
        blobs.append(make_blob(frame, x, 118, [0], 30))
    if frame in TWICE:
        blobs.append(
            make_blob(frame, x, 300, [0, 2], points=[(x, 300.0), (x + 10.0, 315.0)])
        )
    else:
        blobs.append(make_blob(frame, x, 300, [0 if frame in CLOSE else 2]))
    blobs.append(make_blob(frame, x, 500, [0 if frame in LOST else 3]))
    return blobs


@pytest.fixture
def blobs():
    from idtrackerai import ListOfBlobs

    return ListOfBlobs([make_frame(frame) for frame in range(N_FRAMES)])


@pytest.fixture
def finder(blobs):
    from idtrackerai.extra_tools.validator.widgets.two_points import TwoPoints

    finder = TwoPoints(blobs.blobs_in_video, 3)
    assert finder.update()
    return finder


@pytest.fixture
def gui(monkeypatch, blobs):
    from idtrackerai.extra_tools.validator.validation_GUI import ValidationGUI

    gui = ValidationGUI()
    gui.autosave_timer.stop()
    monkeypatch.setattr(gui.light_popup, "info", lambda *args: None)
    # A question that a test does not expect would wait for an answer forever
    for question in ("getInt", "getItem"):
        monkeypatch.setattr(QInputDialog, question, lambda *a: pytest.fail(str(a)))
    gui.frames_shown = []
    monkeypatch.setattr(
        gui.video_player, "setCurrentFrame", lambda f, *a: gui.frames_shown.append(f)
    )
    monkeypatch.setattr(gui.video_player, "center_canvas_at", lambda *a, **k: None)
    gui.blobs = blobs
    gui.n_frames, gui.n_animals = N_FRAMES, 3
    gui.max_zoom = 100
    gui.trajectories = np.full((N_FRAMES, 3, 2), np.nan)
    gui.duplicated = np.zeros((N_FRAMES, 3), bool)
    gui.unidentified = np.zeros(N_FRAMES, bool)
    for widget in (gui.interpolator, gui.errorsExplorer):
        widget.set_references(
            gui.trajectories, gui.unidentified, gui.duplicated, blobs, None
        )
    gui.update_trajectories_range(0, N_FRAMES)
    gui.centralWidget().setEnabled(True)
    yield gui
    gui.deleteLater()


def state(blobs):
    return [
        [(id(blob), tuple(blob.final_ids_and_centroids)) for blob in frame]
        for frame in blobs.blobs_in_video
    ]


def ids(blobs, frame):
    return sorted(
        identity or 0
        for blob in blobs.blobs_in_video[frame]
        for identity in blob.final_identities
    )


def select(explorer, kind, start):
    table = explorer.table
    for row in range(table.rowCount()):
        if (table.item(row, 0).text(), table.item(row, 2).text()) == (kind, str(start)):
            table.setCurrentCell(row, 0)
            return row
    raise AssertionError(f"no {kind} row at {start}")


class TestFinder:
    def test_runs(self, finder):
        found = {
            (r.kind, r.identity, r.other, r.start, r.length, r.safe)
            for r in finder.runs()
        }
        assert found == {
            ("split", 1, 0, CUT.start, len(CUT), True),
            ("point", 2, 0, TWICE.start, len(TWICE), True),
            ("split", 1, 0, SPLASH.start, len(SPLASH), False),
            ("ids", 1, 2, CLOSE.start, len(CLOSE), False),
        }

    def test_a_cut_animal_is_not_safe_when_another_is_missing(self, blobs):
        from idtrackerai.extra_tools.validator.widgets.two_points import TwoPoints

        # the tail could be the animal whose ID is missing
        for frame in CUT:
            blobs.blobs_in_video[frame][-1].user_generated_identities = [0]
        finder = TwoPoints(blobs.blobs_in_video, 3)
        finder.update()
        assert not [r for r in finder.runs() if r.start == CUT.start and r.safe]

    def test_a_point_on_a_piece_of_another_animal_is_not_safe(self, blobs):
        from idtrackerai.extra_tools.validator.widgets.two_points import TwoPoints

        # the tail of animal 1 has the ID of animal 2 next to its point
        for frame in CUT:
            head, tail, second, _ = blobs.blobs_in_video[frame]
            tail.user_generated_identities = [0, 2]
            tail.user_generated_centroids = [tail.centroid, tail.centroid]
            second.user_generated_identities = [0]
        finder = TwoPoints(blobs.blobs_in_video, 3)
        finder.update()
        assert not [r for r in finder.runs() if r.start == CUT.start and r.safe]

    def test_a_merge_that_leaves_a_step_is_not_safe(self, blobs):
        from idtrackerai.extra_tools.validator.widgets.two_points import TwoPoints

        # before the run the position is far from where the animal is in it
        frame = TWICE.start - 1
        blobs.blobs_in_video[frame][1] = make_blob(frame, 260, 300, [2])
        finder = TwoPoints(blobs.blobs_in_video, 3)
        finder.update()
        assert [r.safe for r in finder.runs() if r.start == TWICE.start] == [False]

    def test_cancelled(self, blobs):
        from idtrackerai.extra_tools.validator.widgets.two_points import TwoPoints

        finder = TwoPoints(blobs.blobs_in_video, 3)
        assert not finder.update(lambda frame: frame >= 200)
        assert not finder.complete
        assert finder.update() and finder.complete

    def test_no_animals(self):
        from idtrackerai.extra_tools.validator.widgets.two_points import TwoPoints

        finder = TwoPoints([[], []], 3)
        assert finder.update()
        assert finder.runs() == []
        assert finder.unlabelled(0, 1) is None

    def test_follow_stops_with_the_case(self, blobs, finder):
        from idtrackerai.extra_tools.validator.widgets.two_points import follow

        frames = [f for f, _ in follow(blobs.blobs_in_video, 105, (0, 1), finder.size)]
        assert frames == list(range(106, CUT.stop))


class TestList:
    def test_it_is_only_looked_for_when_asked(self, gui):
        explorer = gui.errorsExplorer
        button = explorer.type_buttons["2 points"]
        assert button.text() == "2 points  ?"
        assert explorer.rows_of("2 points") == []
        button.click()
        assert button.text() == "2 points  4"
        assert len(explorer.rows_of("2 points")) == 4

    def test_merge_flagged_is_one_undo(self, gui, blobs):
        explorer = gui.errorsExplorer
        explorer.type_buttons["2 points"].click()
        before = state(blobs)
        trajectories = gui.trajectories.copy()
        explorer.merge_flagged_btn.click()
        for frame in (*CUT, *TWICE):
            assert ids(blobs, frame) == [1, 2, 3]
        touched = {f for f in range(N_FRAMES) if state(blobs)[f] != before[f]}
        assert touched == {*CUT, *TWICE}
        x = 200 + 110 // 10
        np.testing.assert_allclose(gui.trajectories[110, 0], (x, 100), atol=1)
        np.testing.assert_allclose(gui.trajectories[155, 1], (215, 300), atol=1)
        assert not np.isnan(gui.trajectories[[*CUT, *TWICE]]).any()
        assert len(gui.undo_manager.stack) == 1
        gui.undo_manager.undo()
        assert state(blobs) == before
        np.testing.assert_array_equal(gui.trajectories, trajectories)
        assert explorer.type_buttons["2 points"].text() == "2 points  4"

    def test_two_ids_ask_which_stays(self, gui, blobs, monkeypatch):
        explorer = gui.errorsExplorer
        explorer.type_buttons["2 points"].click()
        row = select(explorer, "2 points", CLOSE.start)
        flag = explorer.table.item(row, 4)
        assert not flag.flags() & Qt.ItemFlag.ItemIsUserCheckable
        monkeypatch.setattr(QInputDialog, "getItem", lambda *a: ("ID 2", False))
        before = state(blobs)
        explorer.merge_one_btn.click()
        assert state(blobs) == before
        monkeypatch.setattr(QInputDialog, "getItem", lambda *a: ("ID 2", True))
        explorer.merge_one_btn.click()
        assert ids(blobs, CLOSE.start) == [0, 2, 3]

    def test_not_one_animal(self, gui):
        explorer = gui.errorsExplorer
        explorer.type_buttons["2 points"].click()
        select(explorer, "2 points", SPLASH.start)
        explorer.two_animals_btn.click()
        assert SPLASH.start not in [row[1] for row in explorer.rows_of("2 points")]

    def test_the_buttons_need_a_row(self, gui):
        explorer = gui.errorsExplorer
        explorer.type_buttons["2 points"].click()
        explorer.table.setCurrentCell(-1, -1)
        explorer.merge_one_btn.click()
        assert "Select a 2 points" in explorer.missing_summary.text()


class TestMissingIdentity:
    def test_it_is_confirmed_one_by_one(self, gui, blobs):
        explorer = gui.errorsExplorer
        explorer.type_buttons["Miss id"].click()
        before = state(blobs)
        explorer.next_unlabelled_btn.click()
        assert gui.frames_shown[-1] == LOST.start
        assert "ID 3" in explorer.missing_summary.text()
        assert state(blobs) == before  # going there changes nothing
        explorer.give_id_btn.click()
        assert all(ids(blobs, frame) == [1, 2, 3] for frame in LOST)
        assert not np.isnan(gui.trajectories[LOST, 2]).any()
        gui.undo_manager.undo()
        assert state(blobs) == before

    def test_no_suggestion_when_two_are_missing(self, gui, blobs):
        for frame in LOST:
            blobs.blobs_in_video[frame][1].user_generated_identities = [0]
        gui.update_trajectories_range(0, N_FRAMES)
        explorer = gui.errorsExplorer
        select(explorer, "Miss id", LOST.start)
        before = state(blobs)
        explorer.give_id_btn.click()
        assert state(blobs) == before

    def test_no_suggestion_far_away(self, gui, blobs):
        for frame in LOST:
            blobs.blobs_in_video[frame][-1] = make_blob(frame, 3000, 2000, [0])
        gui.update_trajectories_range(0, N_FRAMES)
        gui.errorsExplorer.next_unlabelled_btn.click()
        assert "No gap" in gui.errorsExplorer.missing_summary.text()


class TestMergeWith:
    """The "Merge with..." button of the double-click dialog."""

    def start(self, gui, monkeypatch, frame, index, answers):
        monkeypatch.setattr(
            type(gui), "current_frame_number", property(lambda self: frame), False
        )
        gui.selected_blob = gui.blobs.blobs_in_video[frame][index]
        gui.selected_id = next(iter(gui.selected_blob.final_identities))
        offered = []

        def get_item(_parent, _title, _label, items, current, _editable):
            offered.append(list(items))
            wanted = answers.pop(0)
            return (items[current] if wanted is None else wanted), True

        monkeypatch.setattr(QInputDialog, "getItem", get_item)
        return offered

    @pytest.mark.parametrize("index", [0, 1])
    def test_a_piece_without_id(self, gui, blobs, monkeypatch, index):
        offered = self.start(gui, monkeypatch, 105, index, [None])
        gui.merge_selected_blob(False)
        assert len(offered) == 1 and len(offered[0]) == 1
        assert ids(blobs, 105) == [1, 2, 3]
        assert ids(blobs, 106) == [0, 1, 2, 3]

    def test_it_follows_the_animal(self, gui, blobs, monkeypatch):
        self.start(gui, monkeypatch, 105, 0, [None])
        gui.merge_selected_blob(True)
        assert all(ids(blobs, f) == [1, 2, 3] for f in range(105, CUT.stop))
        assert ids(blobs, 104) == [0, 1, 2, 3]
        assert len(gui.undo_manager.stack) == 1

    def test_one_outline_with_two_points(self, gui, blobs, monkeypatch):
        self.start(gui, monkeypatch, 152, 1, [None])
        gui.merge_selected_blob(True)
        assert ids(blobs, 151) == [0, 1, 2, 3]
        assert all(ids(blobs, f) == [1, 2, 3] for f in range(152, TWICE.stop))
        np.testing.assert_allclose(gui.trajectories[152, 1], (215, 300), atol=1)

    def test_two_ids(self, gui, blobs, monkeypatch):
        offered = self.start(gui, monkeypatch, CLOSE.start, 0, [None, "ID 2"])
        gui.merge_selected_blob(False)
        assert offered[1] == ["ID 1", "ID 2"]
        assert ids(blobs, CLOSE.start) == [0, 2, 3]

    def test_nothing_touches_it(self, gui, monkeypatch):
        asked = []
        monkeypatch.setattr(
            QInputDialog, "getInt", lambda *a: (asked.append(a), (1, False))[1]
        )
        self.start(gui, monkeypatch, 10, 0, [])
        gui.merge_selected_blob(True)
        assert len(asked) == 1  # asks for the other identity, as before
