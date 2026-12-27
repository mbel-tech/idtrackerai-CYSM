"""Reading a frame again when the video capture has stopped answering."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from idtrackerai.GUI_tools.widgets_utils.video_paths_holder import VideoPathHolder

N_FRAMES = 60


@pytest.fixture
def video(tmp_path: Path) -> Path:
    path = tmp_path / "numbered.avi"
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 25, (64, 48), isColor=False
    )
    assert writer.isOpened()
    for frame in range(N_FRAMES):
        writer.write(np.full((48, 64), frame * 4, np.uint8))
    writer.release()
    return path


def level(image: np.ndarray) -> int:
    return round(float(image.mean()) / 4)


class Stalled:
    """A capture as a drive that dropped for a moment leaves it."""

    def get(self, _):
        return -1.0

    def set(self, *_):
        return False

    def read(self):
        return False, None

    def grab(self):
        return False


class NoJumps:
    """A capture that can only be read from the start, frame after frame."""

    def __init__(self, path: Path):
        self.cap = cv2.VideoCapture(str(path))
        self.position = 0

    def get(self, _):
        return float(self.position)

    def set(self, _, frame):
        if frame != 0:
            return False
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        self.position = 0
        return True

    def read(self):
        self.position += 1
        return self.cap.read()

    def grab(self):
        self.position += 1
        return self.cap.grab()


def test_frames_are_the_ones_asked_for(video):
    holder = VideoPathHolder([video])
    for frame in (0, 30, 7, 59, 8):
        assert level(holder.read_frame(frame, False)) == frame


def test_a_stalled_capture_is_opened_again(video):
    holder = VideoPathHolder([video])
    assert level(holder.read_frame(5, False)) == 5
    holder.cap = Stalled()
    assert level(holder.read_frame(40, False)) == 40
    assert level(holder.read_frame(12, False)) == 12


def test_a_frame_that_cannot_be_jumped_to_is_read_forward(video, monkeypatch):
    holder = VideoPathHolder([video])
    monkeypatch.setattr(
        holder, "open", lambda path: setattr(holder, "cap", NoJumps(path))
    )
    holder.cap = NoJumps(video)
    holder.current_captured_video_path = video
    assert level(holder.read_frame(9, False)) == 9
    assert level(holder.read_frame(33, False)) == 33


def test_a_frame_past_the_end_is_still_an_error(video):
    holder = VideoPathHolder([video])
    holder.interval_dict[video] = (0, N_FRAMES + 5)
    with pytest.raises(RuntimeError, match="could not"):
        holder.read_frame(N_FRAMES + 3, False)
    assert level(holder.read_frame(20, False)) == 20
