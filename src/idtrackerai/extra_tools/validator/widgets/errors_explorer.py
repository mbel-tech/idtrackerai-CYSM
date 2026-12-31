import logging

import cv2
import numpy as np
from qtpy.QtCore import Qt, Signal  # type: ignore[reportPrivateImportUsage]
from qtpy.QtGui import QKeyEvent
from qtpy.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QProgressDialog,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QTableWidget,
    QTableWidgetItem,
    QToolButton,
    QVBoxLayout,
    QWidget,
)
from superqt import QToggleSwitch

from pathlib import Path

from idtrackerai import ListOfBlobs, Session
from idtrackerai.GUI_tools import get_icon, key_event_modifier

from .cleanup import as_spans, away_spans, split_into_stays
from .gaps import find_gap_anchors, gap_is_unambiguous, interpolate_gap
from .jumps import find_jumps
from .picture_check import (
    RADIUS_IN_BODY_LENGTHS,
    TANK_BACKGROUND,
    FrameReader,
    PictureCheck,
    background_of,
    build_background,
)
from .pingpong import find_pingpong
from .swaps import find_swaps
from .two_points import IDS, Case, Run, TwoPoints

FLAG_COLUMN = 4
JUMP_PERCENT = 60
"Default jump threshold, in percent of the body length."
PARTNER_ROLE = Qt.ItemDataRole.UserRole + 1
RUN_ROLE = Qt.ItemDataRole.UserRole + 2
TWO_POINTS = "2 points"
ALL = "All"
ERROR_TYPES = {
    "Dupl": ("duplicates", "duplicate", "One ID is on two animals in the same frame."),
    TWO_POINTS: (
        "animals with two points",
        "animal with two points",
        "Two points on one animal, or an animal cut in two outlines.",
    ),
    "Ping-pong": (
        "ping-pongs",
        "ping-pong",
        "The ID flips back and forth between two places.",
    ),
    "Jump": ("jumps", "jump", "The ID lands far away from one frame to the next."),
    "Miss id": ("missing IDs", "missing ID", "The ID has no position in these frames."),
    "Swap?": (
        "possible swaps",
        "possible swap",
        "Two IDs may have changed places here.",
    ),
    "No id": (
        "blobs with no ID",
        "blob with no ID",
        "An outline without an ID. Most need nothing done.",
    ),
}
"""Plural, singular and meaning of each type, in the order to solve them."""


class CustomTableWidget(QTableWidget):
    def keyPressEvent(self, e: QKeyEvent):
        event = key_event_modifier(e)
        if event is not None:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, e: QKeyEvent):
        event = key_event_modifier(e)
        if event is not None:
            super().keyReleaseEvent(event)


class SummaryLabel(QLabel):
    """Tells what a button did. It takes no room while it is empty."""

    def __init__(self):
        super().__init__()
        self.setWordWrap(True)
        self.hide()

    def setText(self, a0: str | None) -> None:
        super().setText(a0)
        self.setHidden(not a0)


def row_of(*widgets: QWidget) -> QHBoxLayout:
    row = QHBoxLayout()
    for widget in widgets:
        row.addWidget(widget)
    row.addStretch()
    return row


class CustomTableWidgetItem(QTableWidgetItem):
    def __init__(self, value: str | int):
        super().__init__("" if value == -1 else str(value))
        self.setData(  # convert numpy ints into Python ints
            Qt.ItemDataRole.UserRole, value if isinstance(value, str) else int(value)
        )
        self.setTextAlignment(Qt.AlignmentFlag.AlignCenter)

    def __lt__(self, other: QTableWidgetItem) -> bool:
        return self.data(Qt.ItemDataRole.UserRole) < other.data(
            Qt.ItemDataRole.UserRole
        )


class ErrorsExplorer(QWidget):
    go_to_error = Signal(str, int, int, np.ndarray, int)
    # kind, start, end, where, id
    interpolate_all_flagged = Signal(list)
    # list of (identity, start, length), identity counted from 1
    set_missing = Signal(list, str)
    remove_points = Signal(list, str)
    # list of (identity, start, length) and the description of the edit
    swap_range = Signal(int, int, int, int)
    # identity a, identity b, first frame, last frame (included)
    merge_points = Signal(list, str)
    # list of (frame, Case, identity that stays) and the description of the edit
    give_identity = Signal(list, int, str)
    # list of (frame, position of the blob), identity, description of the edit
    show_frame = Signal(int)
    tools_changed = Signal(str)
    # type of error whose tools are shown, empty for none

    def __init__(self):
        super().__init__()
        self.table = CustomTableWidget(1, 5)
        horizontalHeader = self.table.horizontalHeader()
        horizontalHeader.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        horizontalHeader.setSectionResizeMode(
            0, QHeaderView.ResizeMode.ResizeToContents
        )
        horizontalHeader.setSectionResizeMode(
            FLAG_COLUMN, QHeaderView.ResizeMode.ResizeToContents
        )
        horizontalHeader.setMinimumSectionSize(10)
        verticalHeader = self.table.verticalHeader()
        verticalHeader.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        verticalHeader.setVisible(False)
        self.table.setAlternatingRowColors(True)
        self.table.setWordWrap(False)
        self.table.setSelectionBehavior(QTableWidget.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setHorizontalHeaderLabels(["Type", "Id", "Start", "Length", "Flag"])
        self.table.setSortingEnabled(True)
        self.table.currentCellChanged.connect(self.cell_clicked)
        self.table.cellDoubleClicked.connect(self.cell_clicked)
        self.table.currentCellChanged.connect(self.follow_selected_row)
        # Rows are hidden by position, and sorting moves the errors
        self.table.model().layoutChanged.connect(self.hide_other_types)

        self.min_duration = QSpinBox()
        self.min_duration.setValue(0)
        self.min_duration.setSuffix(" frames")
        self.min_duration.setSpecialValueText("all")
        self.min_duration.setToolTip(
            "Hide errors shorter than this. A one-frame gap in a long fragment"
            " is usually not worth a correction."
        )
        self.min_duration.valueChanged.connect(self.update_list_of_errors)

        self.jumps_th_label = QToggleSwitch("Threshold")
        self.jumps_th_label.setChecked(True)
        self.jumps_th = QSpinBox()
        self.jumps_th.setRange(0, 500)
        self.jumps_th.setSingleStep(5)
        self.jumps_th.setValue(JUMP_PERCENT)
        self.jumps_th.setSpecialValueText("disabled")
        self.jumps_th.setSuffix(" % of body length")
        self.jumps_th.valueChanged.connect(self.update_list_of_errors)
        self.reset_jumps = QToolButton()
        self.reset_jumps.setText("Reset")
        self.reset_jumps.clicked.connect(lambda: self.non_accepted_jumps.fill(True))
        self.reset_jumps.clicked.connect(self.update_list_of_errors)
        self.jumps_th_label.toggled.connect(self.update_list_of_errors)
        self.jumps_th_label.toggled.connect(self.jumps_th.setEnabled)
        self.jumps_th_label.toggled.connect(self.reset_jumps.setEnabled)

        self.filter_pair_btn = QCheckBox("Filter pair")
        self.filter_pair_btn.setToolTip(
            "Show only errors belonging to these two identities. Two animals"
            " that keep swapping with each other are worked on as a pair."
            "\n\nThis also hides every No-id error, which carries no identity."
        )
        self.filter_pair_btn.stateChanged.connect(self.update_list_of_errors)

        self.id_1 = QSpinBox()
        self.id_1.setPrefix("ID ")
        self.id_1.setMinimum(1)
        self.id_1.setValue(1)
        self.id_1.valueChanged.connect(self.update_list_of_errors)

        self.id_2 = QSpinBox()
        self.id_2.setPrefix("ID ")
        self.id_2.setMinimum(1)
        self.id_2.setValue(2)
        self.id_2.valueChanged.connect(self.update_list_of_errors)

        self.vicinity_threshold = QSpinBox()
        self.vicinity_threshold.setRange(1, 9999)
        self.vicinity_threshold.setValue(50)
        self.vicinity_threshold.setSuffix(" px")
        self.vicinity_threshold.setToolTip(
            "A gap counts as unambiguous when no other animal comes closer than"
            " this to the straight line across it, in any frame of the gap."
        )

        self.flag_unambiguous_btn = QPushButton("Flag unambiguous")
        self.flag_unambiguous_btn.setToolTip(
            'Check the "Flag" box of every Miss id gap that no other animal'
            " comes near. It only checks boxes, never clears them, and the"
            " flags are lost whenever the list of errors is rebuilt."
        )
        self.flag_unambiguous_btn.clicked.connect(self.flag_unambiguous_gaps)

        self.interpolate_flagged_btn = QPushButton("Interpolate all flagged")
        self.interpolate_flagged_btn.setToolTip(
            "Fill every flagged Miss id gap with a straight line between the"
            " last position before it and the first one after it. Ctrl+Z"
            " undoes all of them at once."
        )
        self.interpolate_flagged_btn.clicked.connect(self.interpolate_flagged)
        self.check_picture = QCheckBox("Check picture")
        self.check_picture.setChecked(True)
        self.check_picture.setToolTip(
            "Flag a gap only if the picture shows an animal on the straight"
            " line across it. The picture is compared with the background of"
            " the setup. It takes a few frames of video for each gap."
        )

        self.min_swap = QSpinBox()
        self.min_swap.setRange(0, 9999)
        self.min_swap.setValue(40)
        self.min_swap.setPrefix("over ")
        self.min_swap.setSuffix(" px")
        self.min_swap.setSpecialValueText("disabled")
        self.min_swap.setToolTip(
            "List as Swap? the places where exchanging two identities makes both"
            " paths much shorter, if together they move more than this distance."
            " Swaps of animals on top of each other cannot be seen this way."
        )
        self.min_swap.valueChanged.connect(self.update_list_of_errors)
        self.swap_btn = QPushButton("Swap IDs...")
        self.swap_btn.setToolTip(
            "Exchange the two identities of the selected Swap? row, from its"
            " start to a frame that you can change. Ctrl+Z undoes it."
        )
        self.swap_btn.clicked.connect(self.swap_selected)
        self.not_a_swap_btn = QPushButton("Not a swap")
        self.not_a_swap_btn.setToolTip(
            "Take the selected Swap? row off the list until the session is"
            " opened again."
        )
        self.not_a_swap_btn.clicked.connect(self.dismiss_selected_swap)

        self.flag_summary = SummaryLabel()

        self.jumps_to_missing_btn = QPushButton("Set jump to miss ID")
        self.jumps_to_missing_btn.setToolTip(
            "For every Jump in the list, remove the positions of that identity"
            " from the jump until it is back where it was. Positions where the"
            " picture shows an animal are kept, and so are jumps with no return."
            " Ctrl+Z undoes all of them at once."
        )
        self.jumps_to_missing_btn.clicked.connect(self.jumps_to_missing)

        self.duplicates_to_missing_btn = QPushButton("Set duplicates to miss ID")
        self.duplicates_to_missing_btn.setToolTip(
            "For every duplication in the list that is longer than this number"
            " of frames: if the picture shows an animal under only one of the"
            " positions, keep that one, otherwise remove both. Ctrl+Z undoes"
            " all of them at once."
        )
        self.duplicates_to_missing_btn.clicked.connect(self.duplicates_to_missing)
        self.max_duplication = QSpinBox()
        self.max_duplication.setRange(0, 99999)
        self.max_duplication.setValue(10)
        self.max_duplication.setPrefix("longer than ")
        self.max_duplication.setSuffix(" frames")
        self.max_duplication.setToolTip(self.duplicates_to_missing_btn.toolTip())

        self.pingpong_speed = QSpinBox()
        self.pingpong_speed.setRange(0, 9999)
        self.pingpong_speed.setPrefix("over ")
        self.pingpong_speed.setSuffix(" px per frame")
        self.pingpong_speed.setSpecialValueText("disabled")
        self.pingpong_speed.setToolTip(
            "List as Ping-pong the places where an identity makes three or"
            " more jumps faster than this, each within 50 frames of the next."
            " It starts at half a body length per frame."
        )
        self.pingpong_speed.valueChanged.connect(self.update_list_of_errors)
        self.pingpong_to_missing_btn = QPushButton("Set ping-pong to miss ID")
        self.pingpong_to_missing_btn.setToolTip(
            "For every Ping-pong in the list, remove the positions where the"
            " picture shows no animal. Every frame is looked at. Positions on"
            " an animal are kept: if the identity flips between two real"
            " animals, the row stays in the list for you. Ctrl+Z undoes all of"
            " them at once."
        )
        self.pingpong_to_missing_btn.clicked.connect(self.pingpong_to_missing)
        self.setup_background_btn = QPushButton("Setup background...")
        self.setup_background_btn.setToolTip(
            "Make the background of the setup from several videos recorded"
            " with the same camera and arena. An animal that does not move in"
            " one video is somewhere else in the others, so it does not end up"
            f" in the background. Saved as {TANK_BACKGROUND} in the session"
            " folder."
        )
        self.setup_background_btn.clicked.connect(self.make_setup_background)
        # "Check picture" compares with the same background
        self.gap_background_btn = QPushButton(self.setup_background_btn.text())
        self.gap_background_btn.setToolTip(self.setup_background_btn.toolTip())
        self.gap_background_btn.clicked.connect(self.make_setup_background)

        self.merge_flagged_btn = QPushButton("Merge all flagged")
        self.merge_flagged_btn.setToolTip(
            "Leave one point on every animal of this list that has its Flag"
            " checked. The flags that are already checked are the safe ones: every"
            " other identity is on its own animal, and the two pieces together"
            " are as big as that animal was when whole. Ctrl+Z undoes all of"
            " them at once."
        )
        self.merge_flagged_btn.clicked.connect(self.merge_flagged)
        self.merge_one_btn = QPushButton("Merge")
        self.merge_one_btn.setToolTip(
            "Leave one point on this animal, in all the frames of the row. If"
            " the pieces have two different IDs, it asks which one stays."
        )
        self.merge_one_btn.clicked.connect(self.merge_selected)
        self.two_animals_btn = QPushButton("Not one animal")
        self.two_animals_btn.setToolTip(
            "Take this row off the list until the session is opened again."
        )
        self.two_animals_btn.clicked.connect(self.dismiss_two_points)

        self.next_unlabelled_btn = QPushButton("Next with unlabelled animal")
        self.next_unlabelled_btn.setToolTip(
            "Go to the next gap where this is the only ID missing and only one"
            " animal has no ID, close enough to be it."
        )
        self.next_unlabelled_btn.clicked.connect(self.select_next_unlabelled)
        self.give_id_btn = QPushButton("Give it this ID")
        self.give_id_btn.setToolTip(
            "Give the missing ID to the animal without one, in the frames of the"
            " selected gap where there is one. Look at the video first. Ctrl+Z"
            " undoes it."
        )
        self.give_id_btn.clicked.connect(self.give_missing_identity)

        self.missing_summary = SummaryLabel()

        self.autoselect_errors = QCheckBox("Autoselect first error")
        self.hide_no_id = QCheckBox("Hide No id rows")
        self.hide_no_id.setToolTip(
            "Leave the No id rows out of the list. They are blobs that have no"
            " identity, and most of them need nothing done."
        )
        self.hide_no_id.toggled.connect(self.update_list_of_errors)

        self.shown_type = ALL
        self.tools_type = ""
        layout = QVBoxLayout()
        errors_header = QHBoxLayout()
        self.update_btn = QToolButton()
        self.update_btn.setIcon(get_icon("refresh"))
        self.update_btn.setShortcut(Qt.Key.Key_U)
        self.update_btn.clicked.connect(self.update_list_of_errors)

        self.next_error_btn = QToolButton()
        self.next_error_btn.setText("Next [N]")
        self.next_error_btn.setShortcut(Qt.Key.Key_N)
        self.next_error_btn.setToolTip("Select the next error in the list")
        self.next_error_btn.clicked.connect(self.select_next_error)

        self.left_label = QLabel()
        errors_header.addWidget(self.left_label)
        errors_header.addWidget(self.update_btn)
        errors_header.addWidget(self.next_error_btn)
        layout.addLayout(errors_header)
        layout.addLayout(self.make_type_buttons())
        errors_header.addWidget(self.filters_btn)
        layout.addWidget(self.make_filters())
        layout.addWidget(self.table, stretch=1)
        self.pick_a_row_hint = QLabel(
            "Select a row to see the tools for that type of error."
        )
        layout.addWidget(self.pick_a_row_hint)
        self.fix_boxes = self.make_fix_boxes()
        for box in self.fix_boxes.values():
            layout.addWidget(box)
            box.hide()
        layout.addWidget(self.flag_summary)
        layout.addWidget(self.missing_summary)
        self.setLayout(layout)
        layout.setContentsMargins(0, 0, 0, 0)

        self.trajectories: np.ndarray
        self.unidentified: np.ndarray
        self.duplicated: np.ndarray
        self.non_accepted_jumps: np.ndarray
        self.in_tracking_interval: np.ndarray
        self.session: Session | None = None
        self.dismissed_swaps: set[tuple[int, int, int]] = set()
        self.dismissed_two_points: set[tuple[str, int, int, int]] = set()
        self._two_points: TwoPoints | None = None
        self._picture: PictureCheck | None = None
        self._picture_ready = False

    def make_type_buttons(self) -> QGridLayout:
        """A button for each type of error, with how many there are."""
        grid = QGridLayout()
        grid.setSpacing(4)
        group = QButtonGroup(self)
        self.type_buttons: dict[str, QPushButton] = {}
        for index, kind in enumerate((ALL, *ERROR_TYPES)):
            button = QPushButton(kind)
            button.setCheckable(True)
            button.setChecked(kind == ALL)
            # All of the same width, and the keys stay with the list and the video
            button.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
            button.setMinimumWidth(80)
            button.setFocusPolicy(Qt.FocusPolicy.TabFocus)
            button.setToolTip(
                "Show every error"
                if kind == ALL
                else f"{ERROR_TYPES[kind][2]}\n\nShow only these errors and their tools."
            )
            if kind == TWO_POINTS:
                button.clicked.connect(self.find_two_points)
            button.clicked.connect(lambda _, kind=kind: self.show_type(kind))
            group.addButton(button)
            grid.addWidget(button, index // 4, index % 4)
            self.type_buttons[kind] = button

        self.filters_btn = QToolButton()
        self.filters_btn.setText("Filters")
        self.filters_btn.setCheckable(True)
        self.filters_btn.setArrowType(Qt.ArrowType.RightArrow)
        self.filters_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.filters_btn.setFocusPolicy(Qt.FocusPolicy.TabFocus)
        self.filters_btn.setToolTip("More ways to choose what is listed")
        self.filters_btn.toggled.connect(self.open_filters)
        for column in range(4):
            # The last one has the longest name
            grid.setColumnStretch(column, 6 if column == 3 else 5)
        return grid

    def make_filters(self) -> QWidget:
        self.filters_box = QWidget()
        self.filters_layout = QFormLayout(self.filters_box)
        self.filters_layout.setContentsMargins(8, 0, 0, 0)
        self.filters_layout.addRow("Min duration", row_of(self.min_duration))
        self.filters_layout.addRow(self.filter_pair_btn, row_of(self.id_1, self.id_2))
        self.filters_layout.addRow(self.hide_no_id)
        self.filters_layout.addRow(self.autoselect_errors)
        self.filters_box.hide()
        return self.filters_box

    def make_fix_boxes(self) -> dict[str, QWidget]:
        """The tools of each type: for all of its errors and for the selected one.

        The second part is missing for the Jump and Miss id errors, whose tool
        for the selected error is the interpolator.
        """
        tools_for_all = {
            "Dupl": [row_of(self.duplicates_to_missing_btn, self.max_duplication)],
            TWO_POINTS: [row_of(self.merge_flagged_btn)],
            "Ping-pong": [
                row_of(QLabel("List"), self.pingpong_speed),
                row_of(self.pingpong_to_missing_btn, self.setup_background_btn),
            ],
            "Jump": [
                row_of(self.jumps_th_label, self.jumps_th, self.reset_jumps),
                row_of(self.jumps_to_missing_btn),
            ],
            "Miss id": [
                row_of(QLabel("Vicinity"), self.vicinity_threshold),
                row_of(self.check_picture, self.gap_background_btn),
                row_of(self.flag_unambiguous_btn, self.interpolate_flagged_btn),
                row_of(self.next_unlabelled_btn, self.give_id_btn),
            ],
            "Swap?": [row_of(QLabel("List swaps"), self.min_swap)],
            "No id": [],
        }
        change_id = "Double-click the wrong animal to change its ID."
        tools_for_one = {
            "Dupl": row_of(QLabel(change_id)),
            TWO_POINTS: row_of(self.merge_one_btn, self.two_animals_btn),
            "Ping-pong": row_of(QLabel(change_id)),
            "Swap?": row_of(self.swap_btn, self.not_a_swap_btn),
            "No id": row_of(QLabel("Double-click the animal to give it an ID.")),
        }
        boxes = {}
        self.fix_all_boxes: dict[str, QGroupBox] = {}
        for kind, (_, singular, meaning) in ERROR_TYPES.items():
            box = QWidget()
            box_layout = QVBoxLayout(box)
            box_layout.setContentsMargins(0, 0, 0, 0)
            fix_all = QGroupBox()
            fix_all_layout = QVBoxLayout(fix_all)
            fix_all_layout.addWidget(QLabel(meaning))
            for row in tools_for_all[kind]:
                fix_all_layout.addLayout(row)
            box_layout.addWidget(fix_all)
            if kind in tools_for_one:
                fix_one = QGroupBox(f"This {singular}")
                fix_one.setLayout(tools_for_one[kind])
                box_layout.addWidget(fix_one)
            self.fix_all_boxes[kind] = fix_all
            boxes[kind] = box
        return boxes

    def open_filters(self, opened: bool) -> None:
        self.filters_box.setVisible(opened)
        self.filters_btn.setArrowType(
            Qt.ArrowType.DownArrow if opened else Qt.ArrowType.RightArrow
        )

    def show_type(self, kind: str) -> None:
        """Lists only the errors of one type, or all, and shows their tools.

        The rows are hidden and not removed: a rebuilt list loses its flags.
        """
        self.shown_type = kind
        self.type_buttons[kind].setChecked(True)
        self.hide_other_types()
        self.table.setColumnHidden(0, kind != ALL)
        self.table.setColumnHidden(
            FLAG_COLUMN, kind not in (ALL, "Miss id", TWO_POINTS)
        )
        row = self.table.currentRow()
        if row >= 0 and self.table.isRowHidden(row):
            self.table.setCurrentCell(-1, -1)
            row = -1
        if kind == ALL:
            kind = self.table.item(row, 0).text() if row >= 0 else ""
        self.show_tools(kind)

    def hide_other_types(self) -> None:
        for row in range(self.table.rowCount()):
            item = self.table.item(row, 0)
            self.table.setRowHidden(
                row,
                self.shown_type != ALL
                and item is not None
                and item.text() != self.shown_type,
            )

    def follow_selected_row(self, row: int) -> None:
        """With all the types listed, the tools are those of the selected error.

        They stay when the selection is lost, as it is each time that the list
        is rebuilt, because the same button is often wanted again.
        """
        item = self.table.item(row, 0) if row >= 0 else None
        if self.shown_type == ALL and item is not None:
            self.show_tools(item.text())

    def show_tools(self, kind: str) -> None:
        self.tools_type = kind
        self.pick_a_row_hint.setHidden(bool(kind))
        for box_kind, box in self.fix_boxes.items():
            box.setHidden(box_kind != kind)
        self.tools_changed.emit(kind)

    def update_counts(self) -> None:
        counts = dict.fromkeys(ERROR_TYPES, 0)
        for row in range(self.table.rowCount()):
            counts[self.table.item(row, 0).text()] += 1
        self.type_buttons[ALL].setText(f"{ALL}  {self.table.rowCount()}")
        for kind, count in counts.items():
            if kind == TWO_POINTS and not self.two_points_are_listed():
                self.type_buttons[kind].setText(f"{kind}  ?")
                self.fix_all_boxes[kind].setTitle(f"All {ERROR_TYPES[kind][0]}")
                continue
            self.type_buttons[kind].setText(f"{kind}  {count}")
            self.fix_all_boxes[kind].setTitle(f"All {ERROR_TYPES[kind][0]} ({count})")
        filtering = (
            self.min_duration.value() > 0
            or self.filter_pair_btn.isChecked()
            or self.hide_no_id.isChecked()
        )
        self.filters_btn.setText("Filters (on)" if filtering else "Filters")

    def cell_clicked(self, row: int, col: int):
        if row < 0 or col < 0:
            return

        kind = self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        identity = self.table.item(row, 1).data(Qt.ItemDataRole.UserRole)
        start: int = self.table.item(row, 2).data(Qt.ItemDataRole.UserRole)
        length = self.table.item(row, 3).data(Qt.ItemDataRole.UserRole)
        self.selected_error = kind, identity, start, length

        where = self.trajectories[start]
        if kind in ("Jump", "Miss id"):
            if start > 0:
                where = self.trajectories[start - 1 : start + length + 1, identity - 1]
            else:
                where = self.trajectories[start : start + length + 1, identity - 1]
        elif kind == "Ping-pong":
            where = self.trajectories[max(0, start - 1) : start + length, identity - 1]
            where = where[~np.isnan(where[:, 0])]
        elif kind == TWO_POINTS:
            run = self.table.item(row, 0).data(RUN_ROLE)
            case = self.two_points.case_of(run, start)
            if case is not None:
                blobs = self.list_of_blobs.blobs_in_video[start]
                where = np.array([blobs[index].centroid for index in case.blobs])
        elif kind == "Swap?":
            pair = [identity - 1, self.swap_partner(row) - 1]
            where = self.trajectories[max(0, start - 1) : start + 1, pair]
            where = where.reshape(-1, 2)
            where = where[~np.isnan(where[:, 0])]
        elif kind == "No id":
            for blob in self.list_of_blobs.blobs_in_video[start]:
                for blob_id, centroid in blob.final_ids_and_centroids:
                    if blob_id in (None, 0):
                        where = np.asarray(centroid)
                        break
        elif kind == "Dupl":
            duplicated_centroids = []
            for blob in self.list_of_blobs.blobs_in_video[start]:
                for blob_id, centroid in blob.final_ids_and_centroids:
                    if blob_id == identity:
                        duplicated_centroids.append(centroid)
            where = np.asarray(duplicated_centroids)
        else:
            raise ValueError(kind)
        logging.debug(f"Error selected {kind=}, {start=}, {length=}, {identity=}")
        self.go_to_error.emit(kind, start, length, where, identity)

    def set_references(
        self,
        traj: np.ndarray,
        unidentified: np.ndarray,
        duplicated: np.ndarray,
        blobs: ListOfBlobs,
        tracking_intervals: list[list[int]] | None,
        session: Session | None = None,
    ):
        if session is not self.session:
            self.forget_picture()
            body_length = getattr(session, "median_body_length", None)
            self.pingpong_speed.blockSignals(True)
            self.pingpong_speed.setValue(round(0.5 * body_length) if body_length else 0)
            self.pingpong_speed.blockSignals(False)
        self.session = session
        self.trajectories = traj
        self.unidentified = unidentified
        self.duplicated = duplicated
        self.list_of_blobs = blobs
        self.dismissed_swaps.clear()
        self.dismissed_two_points.clear()
        self._two_points = None
        self.non_accepted_jumps = np.ones((traj.shape[0] - 1, traj.shape[1]), bool)
        if tracking_intervals is None:
            self.in_tracking_interval = np.ones(len(traj), bool)
        else:
            self.in_tracking_interval = np.zeros(len(traj), bool)
            for start, end in tracking_intervals:
                self.in_tracking_interval[start:end] = True

        self.update_list_of_errors()

    def accepted_interpolation(self):
        "Connected from Interpolator.interpolation_accepted"
        if not hasattr(self, "selected_error"):
            return
        kind, identity, start, length = self.selected_error
        start -= 1
        if kind == "Jump":
            self.non_accepted_jumps[start : start + length, identity - 1] = False

    def getErrors(self) -> dict[str, list[tuple[int, np.ndarray, np.ndarray]]]:
        # TODO Add more errors (super-crossings)
        if np.isnan(self.trajectories).all():
            # not finished session
            return {}
        missing = (
            np.isnan(self.trajectories[..., 0]) & self.in_tracking_interval[:, None]
        )
        return {
            "Miss id": get_list_of_Trues_for_id(self.mask_absent_identities(missing)),
            "No id": [(-1,) + get_list_of_Trues(self.unidentified)],
            "Dupl": get_list_of_Trues_for_id(self.duplicated),
            "Jump": self.get_impossible_jumps(),
        }

    def mask_absent_identities(self, missing: np.ndarray) -> np.ndarray:
        """Clears "missing" frames in which an identity is not expected at all.

        An animal that enters the arena at frame 4000 has no trajectory before
        it, and flagging all 4000 of those frames as errors buries the real
        ones. The Validator lets the user declare the interval in which each
        identity is present, and those declarations are applied here.

        `missing` is `(n_frames, n_animals)`; it is modified in place and
        returned.
        """
        if self.session is None or not self.session.presence_intervals:
            return missing

        for identity_idx in range(missing.shape[1]):
            intervals = self.session.presence_intervals.get(str(identity_idx + 1))
            if not intervals:
                continue
            present = np.zeros(missing.shape[0], bool)
            for start, end in intervals:
                # Inclusive at both ends, as the user types them.
                present[start : end + 1] = True
            missing[:, identity_idx] &= present

        return missing

    def keep_error(self, identity: int, length: int) -> bool:
        """Whether an error survives the min-duration and pair filters."""
        if length < self.min_duration.value():
            return False
        if self.filter_pair_btn.isChecked():
            return identity in (self.id_1.value(), self.id_2.value())
        return True

    def select_next_error(self):
        """Selects the next row that is shown, wrapping round at the end of the table."""
        n_rows, current = self.table.rowCount(), self.table.currentRow()
        for step in range(1, n_rows + 1):
            next_row = (current + step) % n_rows
            if not self.table.isRowHidden(next_row):
                self.table.selectRow(next_row)
                self.cell_clicked(next_row, 0)
                return

    def update_list_of_errors(self):
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        self.list_swaps()
        self.list_pingpong()
        self.list_two_points()
        for error_kind, errors_for_id in self.getErrors().items():
            if error_kind == "No id" and self.hide_no_id.isChecked():
                continue
            for identity, starts, lengths in errors_for_id:
                for start, length in zip(starts, lengths):
                    if not self.keep_error(identity, length):
                        continue
                    self.table.insertRow(0)
                    self.table.setItem(0, 0, CustomTableWidgetItem(error_kind))
                    self.table.setItem(0, 1, CustomTableWidgetItem(identity))
                    self.table.setItem(0, 2, CustomTableWidgetItem(start))
                    self.table.setItem(0, 3, CustomTableWidgetItem(length))
                    self.table.setItem(0, FLAG_COLUMN, self.make_flag_item(error_kind))
        self.left_label.setText(f"List of errors ({self.table.rowCount()} errors)")
        self.flag_summary.setText("")
        self.missing_summary.setText("")
        self.table.setSortingEnabled(True)
        self.update_counts()
        self.type_buttons["No id"].setDisabled(self.hide_no_id.isChecked())
        if self.shown_type == "No id" and self.hide_no_id.isChecked():
            self.show_type(ALL)
        self.hide_other_types()
        if self.autoselect_errors.isChecked():
            for row in range(self.table.rowCount()):
                if not self.table.isRowHidden(row):
                    self.table.selectRow(row)
                    break

    def list_swaps(self) -> None:
        """Adds a row for each possible swap. The Length is the proposed range."""
        if self.min_swap.value() == 0:
            return
        for id_a, id_b, start, length in find_swaps(
            self.trajectories, self.duplicated, self.min_swap.value()
        ):
            if (id_a, id_b, start) in self.dismissed_swaps:
                continue
            if self.filter_pair_btn.isChecked() and {id_a, id_b} != {
                self.id_1.value(),
                self.id_2.value(),
            }:
                continue
            identities = CustomTableWidgetItem(id_a)
            identities.setText(f"{id_a} \u2194 {id_b}")
            identities.setData(PARTNER_ROLE, id_b)
            self.table.insertRow(0)
            self.table.setItem(0, 0, CustomTableWidgetItem("Swap?"))
            self.table.setItem(0, 1, identities)
            self.table.setItem(0, 2, CustomTableWidgetItem(start))
            self.table.setItem(0, 3, CustomTableWidgetItem(length))
            self.table.setItem(0, FLAG_COLUMN, self.make_flag_item("Swap?"))

    def list_pingpong(self) -> None:
        """Adds a row for each ping-pong episode, from its first jump to its last."""
        if self.pingpong_speed.value() == 0:
            return
        for episode in find_pingpong(self.trajectories, self.pingpong_speed.value()):
            if not self.keep_error(episode.identity, episode.length):
                continue
            self.table.insertRow(0)
            self.table.setItem(0, 0, CustomTableWidgetItem("Ping-pong"))
            self.table.setItem(0, 1, CustomTableWidgetItem(episode.identity))
            self.table.setItem(0, 2, CustomTableWidgetItem(episode.start))
            self.table.setItem(0, 3, CustomTableWidgetItem(episode.length))
            self.table.setItem(0, FLAG_COLUMN, self.make_flag_item("Ping-pong"))

    @property
    def two_points(self) -> TwoPoints:
        """Finds animals with two points. It is made when it is first needed."""
        if self._two_points is None:
            self._two_points = TwoPoints(
                self.list_of_blobs.blobs_in_video, self.trajectories.shape[1]
            )
        return self._two_points

    def frames_changed(self, start: int, finish: int) -> None:
        if self._two_points is not None:
            self._two_points.changed(start, finish)

    def two_points_are_listed(self) -> bool:
        return self._two_points is not None and self._two_points.complete

    def find_two_points(self) -> None:
        """Looks at the outlines of every frame, the first time that it is asked.

        It takes about 10 seconds for 15000 frames, too long to do for each
        session that is opened. After an edit only the edited frames are done.
        """
        if self.two_points_are_listed():
            return
        progress = self.progress_dialog(
            "Looking for animals with two points...", len(self.trajectories)
        )

        def cancelled(frame: int) -> bool:
            progress.setValue(frame)
            return progress.wasCanceled()

        try:
            self.two_points.update(cancelled)
        finally:
            progress.close()
        self.update_list_of_errors()
        if not self.two_points_are_listed():
            self.missing_summary.setText("Cancelled, the list is not complete")

    def list_two_points(self) -> None:
        """Adds a row for each animal with two points, the safe ones flagged."""
        if not self.two_points_are_listed():
            return
        self.two_points.update()
        for run in self.two_points.runs():
            if (run.kind, run.identity, run.other, run.start) in (
                self.dismissed_two_points
            ) or not self.keep_error(run.identity, run.length):
                continue
            kind = CustomTableWidgetItem(TWO_POINTS)
            kind.setData(RUN_ROLE, run)
            identities = CustomTableWidgetItem(run.identity)
            identities.setText(f"{run.identity} + {run.other or '?'}")
            identities.setData(PARTNER_ROLE, run.other)
            flag = self.make_flag_item(TWO_POINTS if run.kind != IDS else "")
            if run.safe:
                flag.setCheckState(Qt.CheckState.Checked)
            self.table.insertRow(0)
            self.table.setItem(0, 0, kind)
            self.table.setItem(0, 1, identities)
            self.table.setItem(0, 2, CustomTableWidgetItem(run.start))
            self.table.setItem(0, 3, CustomTableWidgetItem(run.length))
            self.table.setItem(0, FLAG_COLUMN, flag)

    def cases_of(self, run: Run) -> list[tuple[int, Case]]:
        return [
            (frame, case)
            for frame in run.frames
            if (case := self.two_points.case_of(run, frame)) is not None
        ]

    def merge_flagged(self) -> None:
        rows = [
            self.table.item(row, 0).data(RUN_ROLE)
            for row in range(self.table.rowCount())
            if self.table.item(row, 0).text() == TWO_POINTS
            and self.table.item(row, FLAG_COLUMN).checkState() == Qt.CheckState.Checked
        ]
        merges = [
            (frame, case, run.identity)
            for run in rows
            for frame, case in self.cases_of(run)
        ]
        if not merges:
            self.missing_summary.setText("No animal with two points is flagged")
            return
        self.merge_points.emit(merges, f"Merge {len(rows)} animals with two points")
        # The signal rebuilds the list, which clears the summary, so set it last.
        self.missing_summary.setText(
            f"Merged {len(rows)} rows ({len(merges)} frames). Ctrl+Z undoes them"
        )

    def selected_run(self) -> Run | None:
        row = self.table.currentRow()
        if row < 0 or self.table.item(row, 0).text() != TWO_POINTS:
            self.missing_summary.setText(f"Select a {TWO_POINTS} row first")
            return None
        return self.table.item(row, 0).data(RUN_ROLE)

    def merge_selected(self) -> None:
        run = self.selected_run()
        if run is None:
            return
        identity = run.identity
        if run.kind == IDS:
            choice, ok = QInputDialog.getItem(
                self,
                "Merge",
                f"This animal has IDs {run.identity} and {run.other} in"
                f" {len(run.frames)} frames.\nThe other one will be missing"
                " there. Which one stays?",
                [f"ID {run.identity}", f"ID {run.other}"],
                0,
                False,
            )
            if not ok:
                return
            identity = int(choice.removeprefix("ID "))
        merges = [(frame, case, identity) for frame, case in self.cases_of(run)]
        self.merge_points.emit(merges, f"Merge the two points of ID {identity}")
        self.missing_summary.setText(
            f"Merged ID {identity} in {len(merges)} frames. Ctrl+Z undoes it"
        )

    def dismiss_two_points(self) -> None:
        run = self.selected_run()
        if run is not None:
            self.dismissed_two_points.add(
                (run.kind, run.identity, run.other, run.start)
            )
            self.update_list_of_errors()

    def select_next_unlabelled(self) -> None:
        """Selects the next gap that an animal without identity can fill."""
        n_rows, current = self.table.rowCount(), self.table.currentRow()
        for step in range(1, n_rows + 1):
            row = (current + step) % n_rows
            gap = None if self.table.isRowHidden(row) else self.miss_id_gap(row)
            if gap is None:
                continue
            found = self.two_points.unlabelled_in_gap(self.trajectories, *gap)
            if found:
                self.table.selectRow(row)
                self.cell_clicked(row, 0)
                self.show_frame.emit(found[0][0])
                self.missing_summary.setText(
                    f"ID {gap[0]}: an animal without ID in {len(found)} of"
                    f" {gap[2]} frames, from frame {found[0][0]}"
                )
                return
        self.missing_summary.setText("No gap in the list has one")

    def give_missing_identity(self) -> None:
        row = self.table.currentRow()
        gap = None if row < 0 else self.miss_id_gap(row)
        if gap is None:
            self.missing_summary.setText("Select a Miss id row first")
            return
        found = self.two_points.unlabelled_in_gap(self.trajectories, *gap)
        if not found:
            self.missing_summary.setText("This gap has no single animal without ID")
            return
        self.give_identity.emit(
            found, gap[0], f"Give ID {gap[0]} to an animal without ID"
        )
        self.missing_summary.setText(
            f"Gave ID {gap[0]} in {len(found)} of {gap[2]} frames. Ctrl+Z undoes it"
        )

    def forget_picture(self) -> None:
        self._picture = None
        self._picture_ready = False

    def picture(self) -> PictureCheck | None:
        """What compares the video with a background. None if that cannot be done."""
        if self._picture_ready:
            return self._picture
        self._picture_ready = True
        session = self.session
        body_length = getattr(session, "median_body_length", None)
        if session is None or not body_length:
            return None
        background, source = background_of(session)
        if background is None:
            return None
        if background.shape != (session.height, session.width):
            logging.warning(f"The {source} does not have the size of the video")
            return None
        self._picture = PictureCheck(
            background,
            FrameReader(session.video_paths),
            RADIUS_IN_BODY_LENGTHS * body_length,
            session.ROI_mask,
            source=source,
        )
        self._picture.learn_side(self.steady_positions())
        logging.info(
            f"Comparing the picture with the {source}; animals are"
            f" {'darker' if self._picture.darker else 'lighter or both'}"
        )
        return self._picture

    def steady_positions(self, wanted: int = 12) -> list[tuple[int, float, float]]:
        """Positions `(frame, x, y)` of identities that are moving normally."""
        speed = self.pingpong_speed.value() or np.inf
        steps = np.linalg.norm(np.diff(self.trajectories, axis=0), axis=2)
        rng = np.random.default_rng(0)
        found: list[tuple[int, float, float]] = []
        n_frames, n_animals = steps.shape
        if n_frames <= 20:
            return found
        for _ in range(50 * wanted):
            frame = int(rng.integers(10, n_frames - 10))
            animal = int(rng.integers(n_animals))
            around = steps[frame - 10 : frame + 10, animal]
            if not np.isnan(around).any() and around.max() < speed / 2:
                found.append((frame, *self.trajectories[frame, animal]))
                if len(found) == wanted:
                    break
        return found

    def progress_dialog(self, text: str, steps: int) -> QProgressDialog:
        progress = QProgressDialog(text, "Cancel", 0, steps, self)
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(500)
        return progress

    def frames_off_animals(
        self, picture: PictureCheck, spans: list[tuple[int, int, int]], threshold: float
    ) -> tuple[list[tuple[int, int, int]], int] | None:
        """The part of the spans where the picture shows no animal.

        Returns `(spans, unreadable frames)`, or None if the user cancelled.
        """
        found: list[tuple[int, int, int]] = []
        n_unreadable = 0
        progress = self.progress_dialog("Looking at every frame...", len(spans))
        try:
            for count, (identity, start, length) in enumerate(spans):
                progress.setValue(count)
                if progress.wasCanceled():
                    return None
                path = self.trajectories[:, identity - 1]
                stays = split_into_stays(path, start, start + length - 1, threshold)
                empty, unreadable = picture.empty_frames(path, stays)
                found += as_spans(identity, empty)
                n_unreadable += unreadable
        finally:
            progress.close()
        return found, n_unreadable

    def pingpong_to_missing(self) -> None:
        """Removes the positions of every listed Ping-pong that are on no animal.

        While an identity is duplicated the trajectories hold whichever of its
        positions came last, so what looks like a ping-pong is a duplication:
        it is left alone until that has been solved.
        """
        rows = self.rows_of("Ping-pong")
        if not rows:
            self.missing_summary.setText("No ping-pong in the list")
            return
        picture = self.picture()
        if picture is None:
            self.missing_summary.setText(
                "Nothing was changed: there is no background to compare the"
                ' picture with. Make one with "Setup background..."'
            )
            return
        clean = [row for row in rows if not self.touches_duplicate(*row)]
        try:
            found = self.frames_off_animals(picture, clean, self.pingpong_speed.value())
        except (ValueError, OSError, cv2.error) as exc:
            self.missing_summary.setText(f"The video could not be read: {exc}")
            return
        if found is None:
            self.missing_summary.setText("Cancelled, nothing was changed")
            return
        spans, n_unreadable = found
        if spans:
            self.set_missing.emit(spans, f"Set {len(clean)} ping-pong to miss ID")
        # The signal rebuilds the list, which clears the summary, so set it last.
        n_left = len(self.rows_of("Ping-pong"))
        self.missing_summary.setText(
            f"{len(clean)} ping-pong looked at in every frame:"
            f" {sum(span[2] for span in spans)} positions on no animal set to"
            f" miss ID ({picture.source}). {n_left} rows are left for you."
            + self.left_out(len(rows) - len(clean), n_unreadable)
        )

    @staticmethod
    def left_out(n_duplicated: int, n_unreadable: int) -> str:
        text = ""
        if n_duplicated:
            text += f" {n_duplicated} touch a duplicate: solve that first."
        if n_unreadable:
            text += f" {n_unreadable} frames could not be read and were kept."
        return text

    def make_setup_background(self) -> None:
        """Builds the background of the setup from videos chosen by the user."""
        if self.session is None:
            return
        folder = self.session.video_paths[0].parent
        names, _ = QFileDialog.getOpenFileNames(
            self,
            "Videos of the same setup (camera and arena not moved)",
            str(folder),
            "Videos (*.mp4 *.avi *.mov *.mkv *.mpg *.mpeg);;All files (*)",
        )
        if not names:
            return
        progress = self.progress_dialog("Reading the videos...", len(names))
        progress.setValue(0)
        try:
            background = build_background(
                [Path(name) for name in names], progress=progress.setValue
            )
        except (OSError, ValueError, cv2.error) as exc:
            self.missing_summary.setText(f"No background was made: {exc}")
            return
        finally:
            progress.close()
        if background.shape != (self.session.height, self.session.width):
            self.missing_summary.setText(
                "No background was made: those videos do not have the size of this one"
            )
            return
        target = self.session.session_folder / TANK_BACKGROUND
        cv2.imencode(".png", background)[1].tofile(target)
        self.forget_picture()
        self.missing_summary.setText(
            f"Background of the setup made from {len(names)} videos: {target}"
        )
        logging.info(f"Background of the setup saved at {target}")

    def swap_partner(self, row: int) -> int:
        """The second identity of a Swap? row; the first is in the usual place."""
        return self.table.item(row, 1).data(PARTNER_ROLE)

    def selected_swap(self) -> tuple[int, int, int, int] | None:
        """`(identity_a, identity_b, start, length)` of the selected Swap? row."""
        row = self.table.currentRow()
        if row < 0 or self.table.item(row, 0).text() != "Swap?":
            self.missing_summary.setText("Select a Swap? row first")
            return None
        id_a, start, length = (
            self.table.item(row, column).data(Qt.ItemDataRole.UserRole)
            for column in (1, 2, 3)
        )
        return id_a, self.swap_partner(row), start, length

    def swap_selected(self) -> None:
        """Asks where the selected swap ends and exchanges the identities."""
        swap = self.selected_swap()
        if swap is None:
            return
        id_a, id_b, start, length = swap
        last_frame = len(self.trajectories) - 1
        proposed = start + length - 1
        reason = (
            "the end of the video"
            if proposed == last_frame
            else "the last frame before they seem to swap back"
        )
        end, ok = QInputDialog.getInt(
            self,
            "Swap identities",
            f"Exchange identities {id_a} and {id_b} from frame {start} to frame:"
            f"\n({proposed} is {reason})",
            proposed,
            start,
            last_frame,
        )
        if ok:
            self.swap_range.emit(id_a, id_b, start, end)
            self.missing_summary.setText(
                f"Exchanged identities {id_a} and {id_b} in frames {start}-{end}"
            )

    def dismiss_selected_swap(self) -> None:
        swap = self.selected_swap()
        if swap is not None:
            self.dismissed_swaps.add(swap[:3])
            self.update_list_of_errors()

    @staticmethod
    def make_flag_item(error_kind: str) -> QTableWidgetItem:
        """The "Flag" cell of a row: a checkbox for what can be done in bulk.

        That is filling a Miss id gap with a straight line, and merging the two
        points of one animal. It is empty for the rest.
        """
        item = QTableWidgetItem()
        flags = Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable
        if error_kind in ("Miss id", TWO_POINTS):
            flags |= Qt.ItemFlag.ItemIsUserCheckable
            item.setCheckState(Qt.CheckState.Unchecked)
        item.setFlags(flags)
        return item

    def miss_id_gap(self, row: int) -> tuple[int, int, int] | None:
        """`(identity, start, length)` of a row, or None if it is not a Miss id."""
        if self.table.item(row, 0).data(Qt.ItemDataRole.UserRole) != "Miss id":
            return None
        return (
            self.table.item(row, 1).data(Qt.ItemDataRole.UserRole),
            self.table.item(row, 2).data(Qt.ItemDataRole.UserRole),
            self.table.item(row, 3).data(Qt.ItemDataRole.UserRole),
        )

    def flag_unambiguous_gaps(self) -> None:
        """Checks the Flag box of every Miss id gap that no other animal comes near.

        Walking through hundreds of gaps one by one to confirm that nothing
        else was nearby is the slow part of closing them; this does that part.
        The judgment is made on the straight line across the gap, which is
        also what "Interpolate all flagged" will draw.
        """
        threshold = self.vicinity_threshold.value()
        picture = self.picture() if self.check_picture.isChecked() else None
        n_flagged = n_gaps = n_empty = 0
        progress = self.progress_dialog(
            "Looking at the picture...", self.table.rowCount()
        )
        if picture is None:
            progress.cancel()
        try:
            for row in range(self.table.rowCount()):
                gap = self.miss_id_gap(row)
                if gap is None:
                    continue
                n_gaps += 1
                identity, start, length = gap
                if not gap_is_unambiguous(
                    self.trajectories, identity - 1, start, length, threshold
                ):
                    continue
                if picture is not None:
                    progress.setValue(row)
                    if progress.wasCanceled():
                        break
                    line = interpolate_gap(
                        self.trajectories, identity - 1, start, length
                    )
                    if line is not None and not picture.line_is_on_animal(
                        range(start, start + length),
                        line,
                        np.delete(self.trajectories, identity - 1, axis=1),
                    ):
                        n_empty += 1
                        continue
                self.table.item(row, FLAG_COLUMN).setCheckState(Qt.CheckState.Checked)
                n_flagged += 1
        except (RuntimeError, ValueError, OSError, cv2.error) as exc:
            self.flag_summary.setText(f"The video could not be read: {exc}")
            return
        finally:
            progress.close()
        summary = (
            f"Flagged {n_flagged} of {n_gaps} Miss id gaps"
            f" (no other animal within {threshold} px)"
        )
        if picture is not None:
            summary += (
                f"; left {n_empty} where the picture shows no animal on the line"
                f" ({picture.source})"
            )
        elif self.check_picture.isChecked():
            summary += "; the picture was not checked: no background"
        self.flag_summary.setText(summary)
        logging.info(f"Flagged {n_flagged} unambiguous Miss id gaps ({threshold} px)")

    def flagged_gaps(self) -> list[tuple[int, int, int]]:
        """`(identity, start, length)` of every Miss id gap whose Flag is checked."""
        flagged = []
        for row in range(self.table.rowCount()):
            gap = self.miss_id_gap(row)
            if (
                gap is not None
                and self.table.item(row, FLAG_COLUMN).checkState()
                == Qt.CheckState.Checked
            ):
                flagged.append(gap)
        return flagged

    def interpolate_flagged(self) -> None:
        flagged = self.flagged_gaps()
        if not flagged:
            self.flag_summary.setText("No gap is flagged")
            return
        # A gap at the very start or end of the video has a position on one side
        # only, so there is no line to draw. That can only be flagged by hand.
        fillable = [
            gap
            for gap in flagged
            if find_gap_anchors(self.trajectories, gap[0] - 1, gap[1], gap[2])
        ]
        if not fillable:
            self.flag_summary.setText(
                "None of the flagged gaps has a position on both sides"
            )
            return
        self.interpolate_all_flagged.emit(fillable)
        # The signal rebuilds the list, which clears the summary, so set it last.
        summary = f"Interpolated {len(fillable)} flagged gaps (Ctrl+Z undoes them)"
        if len(fillable) < len(flagged):
            summary += (
                f"; skipped {len(flagged) - len(fillable)} with no position"
                " on both sides"
            )
        self.flag_summary.setText(summary)

    def rows_of(self, kind: str) -> list[tuple[int, int, int]]:
        """`(identity, start, length)` of the listed errors of a kind, sorted."""
        return sorted(
            tuple(
                self.table.item(row, column).data(Qt.ItemDataRole.UserRole)
                for column in (1, 2, 3)
            )
            for row in range(self.table.rowCount())
            if self.table.item(row, 0).data(Qt.ItemDataRole.UserRole) == kind
        )

    def jumps_to_missing(self) -> None:
        """Sets as missing every excursion that starts with a listed Jump.

        While an identity is duplicated the trajectories hold whichever of its
        positions came last, so it seems to jump between them. Blanking such a
        jump would take the good position away too: it is left alone until the
        duplication has been solved.
        """
        jumps = self.rows_of("Jump")
        threshold = self.jump_speed_threshold()
        if not jumps or threshold is None:
            self.missing_summary.setText("No jumps in the list")
            return
        clean = [jump for jump in jumps if not self.touches_duplicate(*jump)]
        spans, unresolved = away_spans(self.trajectories, clean, threshold)
        n_duplicated = len(jumps) - len(clean)
        for span in [span for span in spans if self.touches_duplicate(*span)]:
            spans.remove(span)
            n_duplicated += 1
        n_jumps, n_unreadable, checked = len(spans), 0, "the picture was not checked"
        picture = self.picture() if spans else None
        if picture is not None:
            checked = f"{picture.source}"
            n_before = sum(length for _, _, length in spans)
            try:
                found = self.frames_off_animals(picture, spans, threshold)
            except (ValueError, OSError, cv2.error) as exc:
                self.missing_summary.setText(f"The video could not be read: {exc}")
                return
            if found is None:
                self.missing_summary.setText("Cancelled, nothing was changed")
                return
            looked_at, (spans, n_unreadable) = spans, found
            n_jumps = sum(
                any(i == id_ and start <= s < start + length for i, s, _ in spans)
                for id_, start, length in looked_at
            )
            n_kept = n_before - sum(length for _, _, length in spans)
            checked += f"; {n_kept} frames were on an animal or already missing"
        if spans:
            self.set_missing.emit(spans, f"Set {n_jumps} jumps to miss ID")
        # The signal rebuilds the list, which clears the summary, so set it last.
        n_frames = sum(length for _, _, length in spans)
        self.missing_summary.setText(
            f"{n_jumps} jumps set to miss ID ({n_frames} frames; {checked}). {len(unresolved)} jumps with no clear return were"
            " left for you." + self.left_out(n_duplicated, n_unreadable)
        )

    def touches_duplicate(self, identity: int, start: int, length: int) -> bool:
        """Whether the identity is duplicated in the span or right before it."""
        frames = slice(max(0, start - 1), start + length)
        return bool(self.duplicated[frames, identity - 1].any())

    def duplicates_to_missing(self) -> None:
        """Sets as missing the listed duplications longer than the limit."""
        limit = self.max_duplication.value()
        listed = self.rows_of("Dupl")
        spans = [row for row in listed if row[2] > limit]
        picture = self.picture() if spans else None
        points: list[tuple[int, int, tuple[float, float]]] = []
        n_kept = n_unreadable = 0
        progress = self.progress_dialog("Looking at every frame...", len(spans))
        try:
            for count, (identity, start, length) in enumerate(spans):
                progress.setValue(count)
                if progress.wasCanceled():
                    self.missing_summary.setText("Cancelled, nothing was changed")
                    return
                for frame in range(start, start + length):
                    here = [
                        tuple(centroid)
                        for blob in self.list_of_blobs.blobs_in_video[frame]
                        for id_, centroid in blob.final_ids_and_centroids
                        if id_ == identity
                    ]
                    if picture is not None:
                        try:
                            empty = [p for p in here if picture.looks_empty(frame, *p)]
                        except RuntimeError:
                            n_unreadable += 1
                            continue
                        if len(empty) == len(here) - 1:
                            here = empty
                            n_kept += 1
                    points += [(frame, identity, point) for point in here]
        except (ValueError, OSError, cv2.error) as exc:
            self.missing_summary.setText(f"The video could not be read: {exc}")
            return
        finally:
            progress.close()
        if points:
            self.remove_points.emit(points, f"Set {len(spans)} duplicates to miss ID")
        n_frames = len({point[:2] for point in points}) - n_kept
        self.missing_summary.setText(
            f"{len(spans)} duplicates: {n_frames} frames set to miss ID, {n_kept}"
            " frames where only one position was on an animal, which was kept"
            f" ({picture.source if picture else 'the picture was not checked'})."
            f" {len(listed) - len(spans)} of {limit} frames or less were left."
            + self.left_out(0, n_unreadable)
        )

    def jump_speed_threshold(self) -> float | None:
        """Pixels a step can be longer than the swimming of the animal explains.

        None when disabled. It is a share of the body length, so it does not
        move while the errors are being corrected. Sessions that do not know
        the body length fall back on the spread of the speeds.
        """
        percent = self.jumps_th.value()
        if percent == 0 or not self.jumps_th_label.isChecked():
            return None
        body_length = getattr(self.session, "median_body_length", None)
        if body_length:
            return percent / 100 * float(body_length)
        speed = np.sqrt((np.diff(self.trajectories, axis=0) ** 2).sum(-1))
        if np.isnan(speed).all():
            return None
        spread = float(np.nanmean(speed) + 10 * np.nanstd(speed))
        return percent / JUMP_PERCENT * spread

    def get_impossible_jumps(self):
        threshold = self.jump_speed_threshold()
        if threshold is None:
            return []
        is_jump = find_jumps(self.trajectories, threshold) & self.non_accepted_jumps
        out = get_list_of_Trues_for_id(is_jump)
        for _id, start, _length in out:
            start += 1
        return out


def get_list_of_Trues(arr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Returns the start and the length of every True cluster in an array

    Input: [0,1,0,1,1,0]
    Output [1,3], [1,2] (one cluster at 1 of length 1 and another at 3 of length 2)
    """
    where = arr.nonzero()[0]
    is_edge = np.diff(where, prepend=-np.inf, append=np.inf) > 1
    starts = where[is_edge[:-1]]
    ends = where[is_edge[1:]]
    return starts, ends - starts + 1


def get_list_of_Trues_for_id(
    data: np.ndarray,
) -> list[tuple[int, np.ndarray, np.ndarray]]:
    return [
        (fish_id + 1,) + get_list_of_Trues(data[:, fish_id])
        for fish_id in range(data.shape[1])
    ]
