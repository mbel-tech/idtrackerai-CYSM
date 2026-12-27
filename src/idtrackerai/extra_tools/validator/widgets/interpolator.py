import logging

import numpy as np
from qtpy.QtCore import Signal  # type: ignore[reportPrivateImportUsage]
from qtpy.QtCore import QEvent, Qt
from qtpy.QtGui import QColorConstants, QIcon, QKeyEvent
from qtpy.QtWidgets import (
    QComboBox,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QRadioButton,
    QToolButton,
    QVBoxLayout,
)
from scipy.interpolate import BSpline, PchipInterpolator, make_interp_spline

from idtrackerai import ListOfBlobs
from idtrackerai.GUI_tools import (
    CanvasMouseEvent,
    CanvasPainter,
    LightPopUp,
    WrappedLabel,
    get_icon,
    key_event_modifier,
)

from .gaps import interpolate_gap


class CustomComboBox(QComboBox):
    def keyPressEvent(self, e: QKeyEvent | None) -> None:
        if e is None:
            return
        event = key_event_modifier(e)
        if event is not None:
            super().keyPressEvent(event)

    def keyReleaseEvent(self, e: QKeyEvent | None) -> None:
        if e is None:
            return
        event = key_event_modifier(e)
        if event is not None:
            super().keyReleaseEvent(event)


class Interpolator(QGroupBox):
    interpolation_kinds = {"Linear": 1, "Quadratic": 2, "Cubic": 3, "5th order": 5}
    """Spline orders passed to `make_interp_spline`, by display name."""
    PCHIP = "PCHIP"
    """A shape-preserving alternative to the splines above.

    A high-order spline through widely spaced fixed points overshoots between
    them, which for a fish means an interpolated path that leaves the tank and
    comes back. PCHIP is monotone between consecutive points, so it cannot.
    It has no order, which is why it is kept out of `interpolation_kinds`.
    """
    need_to_draw = Signal()
    update_trajectories = Signal(int, int, bool)  # start, end, update_errors
    remove_range = Signal(list, str)  # [(identity, start, length)], description
    go_to_frame = Signal(int)
    preload_frames = Signal(int, int)
    interpolation_accepted = Signal()
    enabled_changed = Signal(bool)
    interp_spline: BSpline
    interp_frames: np.ndarray
    interp_points: np.ndarray

    def __init__(self) -> None:
        self.popup = LightPopUp()
        super().__init__()
        self._current_frame = 0
        layout = QVBoxLayout()
        self.setLayout(layout)

        self.warning = WrappedLabel()
        self.warning.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(self.warning)
        self.warning.setVisible(False)

        self.goto_btn = QPushButton()
        layout.addWidget(self.goto_btn)
        self.goto_btn.setVisible(False)

        self.info_label = WrappedLabel()
        layout.addWidget(self.info_label)

        range_row = QHBoxLayout()
        range_row.setAlignment(Qt.AlignmentFlag.AlignLeft)
        self.start_btn = QToolButton()
        self.end_btn = QToolButton()
        self.start_btn.clicked.connect(lambda: self.go_to_frame.emit(self.start - 1))
        self.end_btn.clicked.connect(lambda: self.go_to_frame.emit(self.end))
        range_row.addWidget(QLabel("From"))
        range_row.addWidget(self.start_btn)
        range_row.addWidget(QLabel("to"))
        range_row.addWidget(self.end_btn)
        layout.addLayout(range_row)

        self.interpolation_order_box = CustomComboBox()
        self.interpolation_order_box.addItems(
            [*self.interpolation_kinds.keys(), self.PCHIP]
        )
        # Linear cannot invent motion that is not between the two fixed points,
        # which is the safer default when filling a short gap.
        self.interpolation_order_box.setCurrentText("Linear")
        self.interpolation_order_box.currentTextChanged.connect(self.new_interp_type)
        order_row = QHBoxLayout()
        self.interpolation_order_label = WrappedLabel("Spline order")
        order_row.addWidget(self.interpolation_order_label)
        order_row.addWidget(self.interpolation_order_box)
        layout.addLayout(order_row)

        self.input_size_row = QHBoxLayout()
        self.input_size_row.addWidget(WrappedLabel("Real values"))
        for value in (10, 100, 1000):
            btn = QRadioButton(str(value))
            if value == 10:
                btn.setChecked(True)
            btn.clicked.connect(self.new_input_size)
            self.input_size_row.addWidget(btn)
        layout.addLayout(self.input_size_row)
        self.input_size = 10

        # These two act on the current frame, so the Validator puts them under the
        # video. They work only while the interpolator does, see changeEvent().
        self.remove_centroid_btn = QPushButton("Remove centroid [R]")
        self.remove_centroid_btn.setIcon(QIcon.fromTheme("user-trash"))
        self.remove_centroid_btn.setShortcut(Qt.Key.Key_R)
        self.remove_centroid_btn.clicked.connect(self.remove_current_centroid)

        self.remove_to_here_btn = QPushButton()
        self.remove_to_here_btn.setIcon(QIcon.fromTheme("user-trash"))
        self.remove_to_here_btn.setToolTip(
            "Remove this identity from every frame between the gap and the"
            " current frame, the current frame included. One Ctrl+Z undoes it."
        )
        self.remove_to_here_btn.clicked.connect(self.remove_to_current_frame)
        self.update_remove_to_here_btn()

        apply_row = QHBoxLayout()

        self.abort_btn = QPushButton(get_icon("cancel"), "Abort [Esc]")
        self.abort_btn.setShortcut(Qt.Key.Key_Escape)
        self.abort_btn.clicked.connect(self.abort_interpolation)
        apply_row.addWidget(self.abort_btn)

        self.apply_btn = QPushButton(get_icon("ok"), "Apply [Ctrl+A / Enter]")
        self.apply_btn.setShortcut("Ctrl+A")
        self.apply_btn.clicked.connect(self.apply_interpolation)
        self.apply_btn.setDefault(True)
        apply_row.addWidget(self.apply_btn)

        layout.addLayout(apply_row)

        self.setActivated(False)
        self.animal_id: int = -1
        self.undo_manager = None
        """Set by ValidationGUI so an applied interpolation can be undone."""

    def trajectories_have_been_updated(self) -> None:
        if self.isEnabled():
            self.expand_start()
            self.expand_end()
            self.build_interpolator()

    def changeEvent(self, a0: QEvent | None) -> None:
        if a0 is None:
            return
        if a0.type() == QEvent.Type.EnabledChange:
            self.remove_centroid_btn.setEnabled(self.isEnabled())
            self.remove_to_here_btn.setEnabled(self.isEnabled())
            self.enabled_changed.emit(self.isEnabled())

    def build_spline(self, kind: str):
        """The callable that maps frame numbers to positions.

        `make_interp_spline` fits both coordinates at once; `PchipInterpolator`
        does not, so the PCHIP branch fits x and y separately and stacks them
        back into the `(n, 2)` shape the rest of the widget expects.
        """
        if kind == self.PCHIP:
            interp_x = PchipInterpolator(self.interp_frames, self.interp_points[:, 0])
            interp_y = PchipInterpolator(self.interp_frames, self.interp_points[:, 1])
            return lambda frames: np.stack(
                [interp_x(frames), interp_y(frames)], axis=-1
            )

        return make_interp_spline(
            self.interp_frames,
            self.interp_points,
            k=self.interpolation_kinds[kind],
            check_finite=False,
        )

    def new_interp_type(self, kind: str) -> None:
        self.interp_spline = self.build_spline(kind)
        self.need_to_draw.emit()

    def new_input_size(self) -> None:
        btn = self.sender()
        assert isinstance(btn, QRadioButton)
        self.input_size = int(btn.text())
        self.build_interpolator()

    def set_interpolation_params(self, animal_id: int, start: int, end: int) -> None:
        self.start = start
        self.end = end
        self.animal_id = animal_id - 1
        self.expand_start()
        self.expand_end()
        self.build_interpolator()
        self.preload_frames.emit(
            # this makes the video player to preload some frames that the user might want to see
            max(0, self.start - 5),
            min(self.end + 10, self.start + 20, self.n_frames),
        )

    def build_interpolator(self) -> None:
        self.interpolation_range = range(self.start, self.end)
        self.continuous_interpolation_range = np.arange(
            max(self.start - 1, 0), self.end + 0.1, 0.2
        )
        self.entire_range = range(
            max(0, self.start - self.input_size),
            min(self.n_frames, self.end + self.input_size),
        )

        # if there are not enough non-NaN values in self.entire_range,
        # the interpolator cannot be initialized so we expend the range
        finding_non_nans_iterations = 0
        while (
            np.isfinite(self.trajectories[self.entire_range, self.animal_id, 0]).sum()
            < 10
        ):
            self.entire_range = range(
                max(0, self.entire_range.start - 10),
                min(self.n_frames, self.entire_range.stop + 10),
            )

            finding_non_nans_iterations += 1
            if finding_non_nans_iterations > 10:
                break

        n_duplicated = np.count_nonzero(
            self.duplicated[self.entire_range, self.animal_id]
        )
        if n_duplicated:
            first_duplicated = (
                self.duplicated[self.entire_range, self.animal_id].argmax()
                + self.entire_range.start
            )
            self.warning.setText(
                f'<font color="red">There are {n_duplicated} frames where identity'
                f" {self.animal_id + 1} appears duplicated. It is highly recommended to"
                " solve this before proceeding. The first duplication appears at frame"
                f" {first_duplicated}"
            )
            self.goto_btn.setText(f"Go to {first_duplicated}")
            self.goto_btn.clicked.connect(
                lambda: self.go_to_frame.emit(first_duplicated)
            )
            self.warning.setVisible(True)
            self.goto_btn.setVisible(True)
        else:
            self.warning.setVisible(False)
            self.goto_btn.setVisible(False)

        self.interp_frames = np.asarray(self.entire_range)[
            np.isfinite(self.trajectories[self.entire_range, self.animal_id, 0])
        ]
        try:
            self.interp_points = self.trajectories[self.interp_frames, self.animal_id]
            self.interp_spline = self.build_spline(
                self.interpolation_order_box.currentText()
            )
        except ValueError as exc:
            self.setActivated(False)
            logging.error("Unexpected error", exc_info=exc)
            QMessageBox.warning(
                self,
                "Unexpected error",
                f"Unexpected error while initializing interpolation:\n{exc}",
            )
        else:
            self.setActivated(True)
            self.info_label.setText(
                "Interpolating identity <span"
                f' style="font-weight:600">{self.animal_id + 1}'
            )

    def remove_current_centroid(self) -> None:
        if self.current_frame not in self.entire_range:
            QMessageBox.warning(
                self,
                "Interpolator message",
                "Cannot remove current centroid outside interpolation "
                f"range ({self.entire_range.start} -> {self.entire_range.stop})",
            )
            return

        centroid_to_remove = self.trajectories[self.current_frame, self.animal_id]
        if np.isnan(centroid_to_remove[0]):
            self.popup.warning(
                "Interpolator message",
                "Cannot remove current centroid because it does not exist",
            )
            return

        self.list_of_blobs.remove_centroid(
            self.current_frame, centroid_to_remove, self.animal_id + 1
        )

        # This signal is connected to ValidationGUI.update_trajectories_range()
        # which calls self.trajectories_have_been_updated() to re-build the interpolator.
        # This is why we don't call self.build_interpolator() in here.
        self.update_trajectories.emit(self.current_frame, self.current_frame + 1, False)

    def frames_to_here(self) -> tuple[int, int] | None:
        """First and last frame from the gap to the current frame, both included.

        None when the current frame is inside the gap.
        """
        if self.current_frame >= self.end:
            return self.end, min(self.current_frame, self.n_frames - 1)
        if self.current_frame < self.start:
            return self.current_frame, self.start - 1
        return None

    def update_remove_to_here_btn(self) -> None:
        """Says in the button which frames it would remove."""
        text = "Remove from the gap to here [Shift+R]"
        if self.isEnabled() and hasattr(self, "_end"):
            frames = self.frames_to_here()
            if frames is not None:
                first, last = frames
                span = (
                    f"at frame {first}"
                    if first == last
                    else f"from frame {first} to {last}"
                )
                text = f"Remove ID {self.animal_id + 1} {span} [Shift+R]"
        if text != self.remove_to_here_btn.text():
            self.remove_to_here_btn.setText(text)
            # Qt clears the shortcut of a button when its text changes
            self.remove_to_here_btn.setShortcut("Shift+R")

    def remove_to_current_frame(self) -> None:
        """Removes the identity from the gap's edge to the current frame.

        The positions next to a gap are often the wrong ones that made it, and
        removing them with [R] takes one key press per frame. This removes them
        all, on whichever side of the gap the current frame is, as one edit.
        """
        frames = self.frames_to_here()
        if frames is None:
            self.popup.warning(
                "Interpolator message",
                "The current frame is inside the gap: go to the last frame to"
                " remove, before or after it",
            )
            return
        first, last = frames
        if np.isnan(self.trajectories[first : last + 1, self.animal_id, 0]).all():
            self.popup.warning(
                "Interpolator message", "There is nothing to remove up to this frame"
            )
            return
        identity = self.animal_id + 1
        # Connected to ValidationGUI.set_missing(), which updates the
        # trajectories and so rebuilds the interpolator around the wider gap.
        self.remove_range.emit(
            [(identity, first, last - first + 1)],
            f"Remove identity {identity} from frame {first} to {last}",
        )

    def expand_start(self) -> None:
        for frame in range(self.start - 1, -1, -1):
            if (
                not np.isnan(self.trajectories[frame, self.animal_id, 0])
                or not self.in_tracking_interval[frame]
            ):
                if frame + 1 != self.start:
                    self.start = frame + 1
                    self.go_to_frame.emit(frame)
                return

        # we haven't found any non nan value, interpolation starts at the beginning of the video
        if self.start != 0:  # we emit go_to_frame only if start value changed
            self.start = 0
            self.go_to_frame.emit(0)

    def expand_end(self) -> None:
        for frame in range(self.end, self.n_frames):
            if (
                not np.isnan(self.trajectories[frame, self.animal_id, 0])
                or not self.in_tracking_interval[frame]
            ):
                if frame != self.end:
                    self.end = frame
                    self.go_to_frame.emit(frame)
                return

        # we haven't found any non nan value, interpolation ends at the end of the video
        if self.end != self.n_frames:  # we emit go_to_frame only if end value changed
            self.end = self.n_frames
            self.go_to_frame.emit(self.n_frames)

    SELECT_POINT_DIST = 20
    """How near, in video pixels, a left click has to be to jump to a point."""

    def click_event(self, event: CanvasMouseEvent) -> None:
        if not self.isEnabled():
            return

        if event.button == Qt.MouseButton.LeftButton:
            self.go_to_clicked_point(event)
            return

        if (
            event.button != Qt.MouseButton.RightButton
            or self.current_frame not in self.interpolation_range
        ):
            return

        current_postion = self.trajectories[self.current_frame, self.animal_id]
        already_has_a_centroid = not np.isnan(current_postion[0])
        if already_has_a_centroid:
            # TODO do not use self.trajectories but always try to update the
            # centroid or add a new one if no centroid is found
            self.list_of_blobs.update_centroid(
                self.current_frame, self.animal_id + 1, current_postion, event.xy_data
            )
        else:
            self.list_of_blobs.add_centroid(
                self.current_frame, self.animal_id + 1, event.xy_data
            )
        self.update_trajectories.emit(self.current_frame, self.current_frame + 1, False)

    def go_to_clicked_point(self, event: CanvasMouseEvent) -> None:
        """Jumps to the frame of the interpolation point nearest the click.

        The fixed points are drawn on the canvas, so they are the natural thing
        to click when checking what the interpolation is anchored to. Without
        this, reaching one means reading its frame number off the drawing and
        typing it into the player.
        """
        if getattr(self, "interp_points", None) is None or len(self.interp_points) == 0:
            return

        # NaN distances compare False, so missing points never win.
        distances = np.linalg.norm(self.interp_points - np.array(event.xy_data), axis=1)
        nearest = int(np.argmin(distances))
        if not distances[nearest] < self.SELECT_POINT_DIST:
            return

        target_frame = int(self.interp_frames[nearest])
        if target_frame != self.current_frame:
            self.go_to_frame.emit(target_frame)

    def setActivated(self, activated: bool) -> None:
        self.setEnabled(activated)
        self.update_remove_to_here_btn()
        if not activated:
            self.warning.setVisible(False)
            self.goto_btn.setVisible(False)
            self.info_label.setText(
                'Select some errors of kind "Miss id" of '
                '"Jump" to start an interpolation process'
            )
        self.need_to_draw.emit()

    def abort_interpolation(self) -> None:
        logging.debug("Abort interpolation")
        self.update_trajectories.emit(self.start, self.end, True)
        self.setActivated(False)

    def apply_interpolation(self) -> None:
        logging.debug("Apply interpolation")

        if self.undo_manager is not None:
            self.undo_manager.push_frames(
                f"Interpolate identity {self.animal_id + 1} ({self.start}-{self.end})",
                self.interpolation_range,
            )

        for new_centroid, frame in zip(
            self.interp_spline(self.interpolation_range), self.interpolation_range
        ):
            if np.isnan(self.trajectories[frame, self.animal_id, 0]):
                self.list_of_blobs.add_centroid(frame, self.animal_id + 1, new_centroid)
        self.setActivated(False)
        self.interpolation_accepted.emit()
        self.update_trajectories.emit(self.start, self.end, True)
        # Land on the far side of the gap that was just filled, which is where
        # the next error usually is.
        self.go_to_frame.emit(self.end)

    def batch_interpolate(self, gaps: list[tuple[int, int, int]]) -> None:
        """Fills several Miss id gaps with straight lines, without the dialog.

        `gaps` are `(identity, start, length)` with the identity counted from 1,
        as the error list reports them. Linear regardless of the mode chosen in
        the dialog: these are the gaps already judged safe to cross in a
        straight line, and a spline through widely spaced points is the
        overshoot PCHIP exists to avoid.

        The whole batch is one undo step. `interpolation_accepted` is not
        emitted, because it is how the error list learns that a Jump was
        corrected, and none of these are Jumps.
        """
        fills = []
        for identity, start, length in dict.fromkeys(gaps):
            positions = interpolate_gap(self.trajectories, identity - 1, start, length)
            if positions is None:
                logging.warning(
                    f"Cannot interpolate the gap of identity {identity} at frame"
                    f" {start}: no position on both sides"
                )
                continue
            fills.append((identity, start, positions))
        if not fills:
            return

        frames = sorted(
            {
                frame
                for _, start, positions in fills
                for frame in range(start, start + len(positions))
            }
        )
        if self.undo_manager is not None:
            self.undo_manager.push_frames(
                f"Interpolate {len(fills)} flagged gaps", frames
            )

        for identity, start, positions in fills:
            for frame, centroid in enumerate(positions, start):
                if np.isnan(self.trajectories[frame, identity - 1, 0]):
                    self.list_of_blobs.add_centroid(frame, identity, centroid)

        self.update_trajectories.emit(frames[0], frames[-1] + 1, True)
        logging.info(f"Interpolated {len(fills)} flagged gaps")

    @property
    def current_frame(self) -> int:
        return self._current_frame

    @current_frame.setter
    def current_frame(self, value: int) -> None:
        self._current_frame = value
        self.update_remove_to_here_btn()

    @property
    def start(self) -> int:
        return self._start

    @start.setter
    def start(self, value: int) -> None:
        self._start = value
        self.start_btn.setText(f"frame {value - 1}")
        self.start_btn.setToolTip(f"Go to frame {value - 1}")

    @property
    def end(self) -> int:
        return self._end

    @end.setter
    def end(self, value: int) -> None:
        self._end = value
        self.end_btn.setText(f"frame {value}")
        self.end_btn.setToolTip(f"Go to frame {value}")

    def set_references(
        self,
        traj: np.ndarray,
        unidentified: np.ndarray,
        duplicated: np.ndarray,
        list_of_blobs: ListOfBlobs,
        tracking_intervals: list[list[int]] | None,
    ) -> None:
        self.list_of_blobs = list_of_blobs
        self.trajectories = traj
        self.unidentified = unidentified
        self.duplicated = duplicated
        self.n_frames = len(self.trajectories)
        if tracking_intervals is None:
            self.in_tracking_interval = np.ones(len(traj), bool)
        else:
            self.in_tracking_interval = np.zeros(len(traj), bool)
            for start, end in tracking_intervals:
                self.in_tracking_interval[start:end] = True
        self.setActivated(False)

    def paint_on_canvas(self, painter: CanvasPainter, frame: int) -> None:
        self.current_frame = frame

        # interpolated points
        painter.setPen(QColorConstants.White)
        painter.setBrush(QColorConstants.White)
        for point in self.interp_spline(self.interpolation_range):
            painter.drawBigPoint(*point)

        # continuum interpolated range
        painter.drawPolylineFromVertices(
            self.interp_spline(self.continuous_interpolation_range)
        )

        # interpolator input data
        painter.setPen(QColorConstants.Red)
        painter.setBrush(QColorConstants.Red)
        painter.drawPolylineFromVertices(
            self.interp_points[self.interp_frames < self.start]
        )
        painter.drawPolylineFromVertices(
            self.interp_points[self.interp_frames >= self.end]
        )
        for point in self.interp_points:
            painter.drawBigPoint(*point)

        # actual point
        if (
            self.current_frame in self.interp_frames
            or self.current_frame in self.interpolation_range
        ):
            painter.setPen(QColorConstants.White)
            painter.drawBigPoint(*self.interp_spline(frame))
