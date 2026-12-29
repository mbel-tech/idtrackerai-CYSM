"""Does the picture show an animal where an identity is?

The picture is compared with a background, an image of the setup with no
animals in it. Two things can be told apart this way that positions alone
cannot: an animal that does not move, and a spot of the background that was
tracked as an animal.

The background of the video itself, the one the tracking used, is the median of
that video: an animal that stays in one place for most of it becomes part of
it. A background made from several videos of the same setup does not have that
problem, because the animals are somewhere else in each of them. Such a file,
`tank_background.png` in the session folder, is used when it exists.

NumPy and OpenCV, no Qt.
"""

from collections.abc import Callable, Iterable, Sequence
from pathlib import Path

import cv2
import numpy as np

TANK_BACKGROUND = "tank_background.png"
DIFFERENCE = 30
"Grey levels a pixel has to be away from the background to count."
TOLERANCE = 5
"Pixels. An edge of the setup that moved by less than this is not a difference."
MIN_FRACTION = 0.05
"Part of the disk around a position that has to differ for an animal to be there."
RADIUS_IN_BODY_LENGTHS = 0.25
OTHERS_IN_BODY_LENGTHS = 0.5
"What is closer than this to another identity is that animal, not a new one."
FRAMES_PER_STAY = 3
FAINT_DIFFERENCE = 20
FAINT_TOLERANCE = 3
"""Stricter limits, used before a position is removed: a faint animal in front
of a net is less than `DIFFERENCE` away from it."""
SEEN_TO_KEEP = 0.25
"A stay is kept whole when the animal is seen in this part of its frames."
SURROUNDINGS_IN_RADII = 1.4
"Half side, in radii of the disk, of the square whose light is matched."


def read_image(path: Path) -> np.ndarray | None:
    """A grey image, or None. Through a buffer, for paths that are not ASCII."""
    if not path.is_file():
        return None
    return cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)


def build_background(
    video_paths: Sequence[Path],
    frames_per_video: int = 41,
    progress: Callable[[int], None] | None = None,
) -> np.ndarray:
    """The median over videos of the median picture of each video.

    Taking the median twice keeps one long video from outweighing the others,
    and an animal that is still for a whole video is still outvoted.
    """
    medians = []
    for count, path in enumerate(video_paths):
        cap = cv2.VideoCapture(str(path))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        frames = []
        for frame in np.linspace(0, n_frames - 1, frames_per_video + 2)[1:-1]:
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame))
            success, image = cap.read()
            if success:
                frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY))
        cap.release()
        if len(frames) < frames_per_video // 2:
            raise OSError(f"Could not read enough frames of {path}")
        medians.append(np.median(np.stack(frames), axis=0))
        if progress is not None:
            progress(count + 1)
    if len({median.shape for median in medians}) != 1:
        raise ValueError("The videos do not all have the same size")
    return np.median(np.stack(medians), axis=0).astype(np.uint8)


class FrameReader:
    """Grey frames of a session's videos, by frame number.

    Searching a frame in a compressed video is slow. The frames looked at here
    are often a few frames after the previous one, so those are reached by
    reading on from where the video is.
    """

    def __init__(self, video_paths: Sequence[Path], max_read_on: int = 100) -> None:
        self.max_read_on = max_read_on
        self.videos: list[tuple[Path, int, int]] = []
        first = 0
        for path in video_paths:
            n_frames = int(cv2.VideoCapture(str(path)).get(cv2.CAP_PROP_FRAME_COUNT))
            self.videos.append((Path(path), first, first + n_frames))
            first += n_frames
        self.path: Path | None = None
        self.cap: cv2.VideoCapture | None = None
        self.position = 0
        "Number, within its video, of the frame that the next read gives"

    def __call__(self, frame_number: int) -> np.ndarray:
        for path, first, end in self.videos:
            if first <= frame_number < end:
                break
        else:
            raise ValueError(f"There is no frame {frame_number}")
        wanted = frame_number - first
        if path != self.path or self.cap is None:
            self.cap = cv2.VideoCapture(str(path))
            self.path, self.position = path, 0
        ahead = wanted - self.position
        if 0 <= ahead <= self.max_read_on:
            for _ in range(ahead):
                self.cap.grab()
        else:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, wanted)
        success, image = self.cap.read()
        if not success:
            self.cap = None
            raise RuntimeError(f"OpenCV could not read frame {wanted} of {path}")
        self.position = wanted + 1
        return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)


class PictureCheck:
    """Counts, around a position, the pixels that are not background.

    `read_frame(frame number)` gives the grey picture of a frame. `darker`
    says on which side of the background the animals are: True, False, or None
    for both.
    """

    def __init__(
        self,
        background: np.ndarray,
        read_frame: Callable[[int], np.ndarray],
        radius: float,
        roi: np.ndarray | None = None,
        darker: bool | None = None,
        source: str = "",
        others_radius: float | None = None,
    ) -> None:
        self.read_frame = read_frame
        self.source = source
        self.darker = darker
        kernel = np.ones((TOLERANCE, TOLERANCE), np.uint8)
        self.low = cv2.erode(background, kernel).astype(np.int16) - DIFFERENCE
        self.high = cv2.dilate(background, kernel).astype(np.int16) + DIFFERENCE
        if roi is not None and roi.shape != background.shape:
            # a mask saved at another resolution than the video
            height, width = background.shape
            roi = cv2.resize(
                roi.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
            )
        self.roi = None if roi is None else roi.astype(bool)
        self.level = self.brightness(background)
        self.background = background.astype(np.int16)
        kernel = np.ones((FAINT_TOLERANCE, FAINT_TOLERANCE), np.uint8)
        self.faint_low = cv2.erode(background, kernel).astype(np.int16)
        self.faint_high = cv2.dilate(background, kernel).astype(np.int16)
        self.radius = max(2, round(radius))
        self.others_radius = (
            radius * OTHERS_IN_BODY_LENGTHS / RADIUS_IN_BODY_LENGTHS
            if others_radius is None
            else others_radius
        )
        y, x = np.mgrid[-self.radius : self.radius + 1, -self.radius : self.radius + 1]
        self.disk = x**2 + y**2 <= self.radius**2
        self._cached: tuple[int, np.ndarray] | None = None
        self._frame: tuple[int, np.ndarray] | None = None

    def brightness(self, image: np.ndarray) -> int:
        return int(np.median(image if self.roi is None else image[self.roi]))

    def different(self, frame_number: int) -> np.ndarray:
        """The pixels of a frame that are not background."""
        if self._cached is not None and self._cached[0] == frame_number:
            return self._cached[1]
        frame = self.read_frame(frame_number).astype(np.int16)
        # the light of the room changes from one video to the next
        frame += self.level - self.brightness(frame)
        if self.darker is None:
            mask = (frame < self.low) | (frame > self.high)
        else:
            mask = frame < self.low if self.darker else frame > self.high
        if self.roi is not None:
            mask &= self.roi
        self._cached = frame_number, mask
        return mask

    def fraction(
        self, frame_number: int, x: float, y: float, others: np.ndarray | None = None
    ) -> float:
        """Part of the disk around `(x, y)` that is not background.

        `others` are positions of other identities in that frame, `(n, 2)`.
        What is next to them is their animal and does not count.
        """
        mask = self.different(frame_number)
        height, width = mask.shape
        x, y, radius = round(x), round(y), self.radius
        left, right = max(x - radius, 0), min(x + radius + 1, width)
        top, bottom = max(y - radius, 0), min(y + radius + 1, height)
        if left >= right or top >= bottom:
            return 0.0
        disk = self.disk[
            top - (y - radius) : bottom - (y - radius),
            left - (x - radius) : right - (x - radius),
        ]
        found = mask[top:bottom, left:right] & disk
        if others is not None and len(others):
            rows, columns = np.ogrid[top:bottom, left:right]
            for other_x, other_y in others:
                if not np.isnan(other_x):
                    found &= (columns - other_x) ** 2 + (
                        rows - other_y
                    ) ** 2 > self.others_radius**2
        # of the whole disk: an animal half out of the picture counts for half
        return float(found.sum() / self.disk.sum())

    def has_animal(
        self, frame_number: int, x: float, y: float, others: np.ndarray | None = None
    ) -> bool:
        return self.fraction(frame_number, x, y, others) >= MIN_FRACTION

    def looks_empty(self, frame_number: int, x: float, y: float) -> bool:
        """Whether there is clearly no animal at `(x, y)`, not even a faint one.

        Not the opposite of `has_animal`. This one is asked before a position is
        removed, so every doubt counts as an animal: the limits are lower, the
        light is matched both over the whole picture and around the position,
        and an animal next to another identity still counts, because the two may
        be swimming side by side.
        """
        if self._frame is None or self._frame[0] != frame_number:
            image = self.read_frame(frame_number).astype(np.int16)
            image += self.level - self.brightness(image)
            self._frame = frame_number, image
        image = self._frame[1]
        height, width = image.shape
        x, y = round(x), round(y)
        side = round(SURROUNDINGS_IN_RADII * self.radius)
        left, right = max(x - side, 0), min(x + side + 1, width)
        top, bottom = max(y - side, 0), min(y + side + 1, height)
        if left >= right or top >= bottom:
            return True
        around = np.s_[top:bottom, left:right]
        rows, columns = np.ogrid[top:bottom, left:right]
        disk = (columns - x) ** 2 + (rows - y) ** 2 <= self.radius**2
        patch = image[around]
        for light in (0, np.median(patch - self.background[around])):
            dark = patch - light < self.faint_low[around] - FAINT_DIFFERENCE
            bright = patch - light > self.faint_high[around] + FAINT_DIFFERENCE
            if self.darker is None:
                found = dark | bright
            else:
                found = dark if self.darker else bright
            if (found & disk).sum() / self.disk.sum() >= MIN_FRACTION:
                return False
        return True

    def empty_frames(
        self, path: np.ndarray, stays: Iterable[tuple[int, int]]
    ) -> tuple[list[int], int]:
        """The frames in which an identity is on no animal: `(frames, unreadable)`.

        `path` is the trajectory of the identity, `(frames, 2)`, and `stays` the
        `(first frame, last frame)` it spent at each place. Every frame is
        looked at. A faint animal is not seen in all of them, so a stay is kept
        whole when the animal is seen in `SEEN_TO_KEEP` of its frames or more. A
        frame that cannot be read counts as one with an animal.
        """
        empty: list[int] = []
        n_unreadable = 0
        for first, last in stays:
            frames = [f for f in range(first, last + 1) if not np.isnan(path[f, 0])]
            without = []
            for frame in frames:
                try:
                    if self.looks_empty(frame, *path[frame]):
                        without.append(frame)
                except RuntimeError:
                    n_unreadable += 1
            if len(frames) - len(without) < SEEN_TO_KEEP * len(frames):
                empty += without
        return empty, n_unreadable

    def learn_side(self, positions: Iterable[tuple[int, float, float]]) -> None:
        """Sets `darker` from positions `(frame, x, y)` known to hold animals."""
        votes = 0
        for frame_number, x, y in positions:
            self.darker = True
            dark = self.fraction(frame_number, x, y)
            self._cached = None
            self.darker = False
            votes += 1 if dark > self.fraction(frame_number, x, y) else -1
            self._cached = None
        self.darker = None if votes == 0 else votes > 0

    def line_is_on_animal(
        self, frames: Sequence[int], line: np.ndarray, others: np.ndarray | None = None
    ) -> bool:
        """Whether an animal is on a line of positions, one for each frame.

        `others` are the trajectories of the other identities, by frame number.
        """
        if len(frames) == 0:
            return True
        picked = sorted(
            {round(i) for i in np.linspace(0, len(frames) - 1, FRAMES_PER_STAY + 2)}
        )
        if len(picked) > 2:
            picked = picked[1:-1]  # the ends are next to positions that exist
        seen = [
            self.has_animal(
                frames[i], *line[i], None if others is None else others[frames[i]]
            )
            for i in picked
        ]
        return 2 * sum(seen) >= len(seen)


def background_of(session) -> tuple[np.ndarray | None, str]:
    """The background to compare a session's video with, and what it is."""
    folders = [session.session_folder, *{path.parent for path in session.video_paths}]
    for folder in folders:
        image = read_image(Path(folder) / TANK_BACKGROUND)
        if image is not None:
            return image, "background of the setup"
    image = session.bkg_model
    if image is not None:
        return image, "background of this video only"
    return None, "no background"
