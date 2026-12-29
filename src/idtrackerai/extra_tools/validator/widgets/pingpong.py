"""Ping-pong: an identity that jumps back and forth between places.

When the tracking cannot decide where an identity is, it gives it to one blob,
then to another, then back, a few frames each. Every flip is a jump no animal
can make, and they come in a row: that row is what is looked for here.

Pure NumPy, no Qt, like gaps.py and cleanup.py.
"""

from dataclasses import dataclass

import numpy as np

LINK_FRAMES = 50
"Two jumps further apart than this do not belong to the same episode."
MIN_JUMPS = 3
"There and back is an excursion (see cleanup.py). Ping-pong starts at three."
MAX_JUMP_GAP = 5
"Positions further apart in time than this are not compared: no jump is seen."


@dataclass(frozen=True)
class Episode:
    """A row of jumps of one identity.

    `stays` are the `(first frame, last frame)` the identity spent at each place
    between two jumps, in order.
    """

    identity: int
    "Counted from 1"
    stays: tuple[tuple[int, int], ...]

    @property
    def start(self) -> int:
        return self.stays[0][0]

    @property
    def length(self) -> int:
        return self.stays[-1][1] - self.start + 1

    @property
    def n_jumps(self) -> int:
        return len(self.stays) + 1


def find_pingpong(
    trajectories: np.ndarray,
    threshold: float,
    link: int = LINK_FRAMES,
    min_jumps: int = MIN_JUMPS,
) -> list[Episode]:
    """Episodes of `min_jumps` or more jumps, each within `link` frames of the next.

    A jump is a move of more than `threshold` pixels per frame between two
    positions at most `MAX_JUMP_GAP` frames apart.
    """
    episodes = []
    for animal in range(trajectories.shape[1]):
        path = trajectories[:, animal]
        frames = np.flatnonzero(~np.isnan(path[:, 0]))
        if len(frames) < 3:
            continue
        gaps = np.diff(frames)
        steps = np.linalg.norm(np.diff(path[frames], axis=0), axis=1)
        # jump k is between position k and position k + 1
        jumps = np.flatnonzero((steps > threshold * gaps) & (gaps <= MAX_JUMP_GAP))
        row: list[int] = []
        for jump in [*jumps, None]:
            if row and (jump is None or frames[jump + 1] - frames[row[-1] + 1] > link):
                if len(row) >= min_jumps:
                    episodes.append(
                        Episode(
                            animal + 1,
                            tuple(
                                (int(frames[a + 1]), int(frames[b]))
                                for a, b in zip(row, row[1:])
                            ),
                        )
                    )
                row = []
            if jump is not None:
                row.append(int(jump))
    return sorted(episodes, key=lambda episode: (episode.start, episode.identity))
