from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


class VideoPathHolder:
    cap: cv2.VideoCapture
    current_captured_video_path: Path | None
    _precomputed_frame: np.ndarray | None = None

    def __init__(self, video_paths: list[Path] | None = None) -> None:
        self.video_loaded = False
        self.reduced_cache = False
        if video_paths:
            self.load_paths(video_paths)

    def load_paths(self, video_paths: Sequence[Path]) -> None:
        assert video_paths
        self.single_file = len(video_paths) == 1
        self.interval_dict: dict[Path, tuple[int, int]] = {}
        i = 0

        for video_path in video_paths:
            n_frames = int(
                cv2.VideoCapture(str(video_path)).get(cv2.CAP_PROP_FRAME_COUNT)
            )
            self.interval_dict[video_path] = (i, i + n_frames)
            i += n_frames
        self.current_captured_video_path = None
        self.clear_cache()
        self.video_loaded = True

    def clear_cache(self) -> None:
        self.frame_large_cache.cache_clear()
        self.frame_small_cache.cache_clear()

    def set_cache_mode(self, reduced: bool) -> None:
        self.reduced_cache = reduced
        self.clear_cache()

    def frame(self, frame_number: int, color: bool) -> np.ndarray:
        if self.reduced_cache:
            return self.frame_small_cache(frame_number, color)
        return self.frame_large_cache(frame_number, color)

    # TODO check flake8 warnings
    @lru_cache(128)  # noqa: B019
    def frame_large_cache(self, frame_number: int, color: bool) -> np.ndarray:
        return self.read_frame(frame_number, color)

    @lru_cache(16)  # noqa: B019
    def frame_small_cache(self, frame_number: int, color: bool) -> np.ndarray:
        return self.read_frame(frame_number, color)

    def populate_cache(
        self, frame_number: int, color: bool, precomputed_frame: np.ndarray
    ) -> None:
        """Populates the cache with a precomputed frame"""
        self._precomputed_frame = precomputed_frame
        self.frame(frame_number, color)
        self._precomputed_frame = None

    READ_FORWARD = 300
    """Frames read one after another to reach a frame that cannot be jumped to."""

    def open(self, path: Path) -> None:
        self.cap = cv2.VideoCapture(str(path))
        self.cap.read()  # this somehow initializes the caption and makes following actions less prone to errors, magically
        self.current_captured_video_path = path

    def read_from_capture(self, frame_number_in_path: int):
        """`(frame, None)`, or `(None, what could not be done)`."""
        if frame_number_in_path != self.cap.get(cv2.CAP_PROP_POS_FRAMES):
            success = self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number_in_path)
            if (
                not success
                or self.cap.get(cv2.CAP_PROP_POS_FRAMES) != frame_number_in_path
            ):
                return None, "jump to"
        ret, img = self.cap.read()
        return (img, None) if ret else (None, "read")

    def read_forward(self, frame_number_in_path: int) -> np.ndarray | None:
        """Reaches a frame by reading from an earlier one that can be jumped to."""
        for back in (10, 50, self.READ_FORWARD):
            origin = max(0, frame_number_in_path - back)
            if (
                not self.cap.set(cv2.CAP_PROP_POS_FRAMES, origin)
                or self.cap.get(cv2.CAP_PROP_POS_FRAMES) != origin
            ):
                continue
            for _ in range(frame_number_in_path - origin):
                if not self.cap.grab():
                    break
            else:
                ret, img = self.cap.read()
                if ret:
                    return img
        return None

    def read_frame(self, frame_number: int, color: bool) -> np.ndarray:
        if self._precomputed_frame is not None:
            return self._precomputed_frame

        if not self.video_loaded:
            return np.array([[]])
        for path_i, (start, end) in self.interval_dict.items():
            if start <= frame_number < end:
                path = path_i
                break
        else:
            raise ValueError(
                f"Frame number {frame_number} not in intervals {self.interval_dict}"
            )

        frame_number_in_path = frame_number - start
        where = (
            f"frame {frame_number}"
            + (f", {frame_number_in_path}" if len(self.interval_dict) > 1 else "")
            + f" of {path}"
        )

        if path != self.current_captured_video_path:
            self.open(path)
        img, problem = self.read_from_capture(frame_number_in_path)
        if img is None:
            # A drive that stalled for a moment leaves the capture unusable for
            # good, and some videos refuse a jump that a fresh capture accepts.
            self.open(path)
            img, problem = self.read_from_capture(frame_number_in_path)
        if img is None:
            img = self.read_forward(frame_number_in_path)
        if img is None:
            self.current_captured_video_path = None  # a new capture next time
            raise RuntimeError(f"OpenCV could not {problem} {where}")

        if color:
            return img  # BGR
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
