"""Which steps of a trajectory are too long to be swimming.

Pure NumPy, no Qt, like gaps.py.
"""

import numpy as np

SPEED_WINDOW = 5
"Positions before and after a step from which the speed of the animal is taken."

MAX_GAP_FRAMES = 25
"""Missing frames in which an animal is expected to keep its speed. Without a
limit a long gap would excuse any distance."""


def find_jumps(trajectories: np.ndarray, limit: float) -> np.ndarray:
    """Marks the steps that are longer than the animal can have moved.

    A step goes from one position of an animal to its next one, also when there
    are missing frames in between. It is a jump when it is longer than `limit`
    pixels plus the distance the animal covers at the speed it had just before
    or just after, whichever is higher.

    That speed is the distance between two positions `SPEED_WINDOW` positions
    apart, not the length of the steps: a fast swim makes progress, and an
    identity that flickers between two places does not.

    `trajectories` is `(n_frames, n_animals, 2)`. Returns `(n_frames - 1,
    n_animals)`, True at `frame - 1` for a jump that lands at `frame`.
    """
    is_jump = np.zeros((len(trajectories) - 1, trajectories.shape[1]), bool)
    for animal in range(trajectories.shape[1]):
        frames = np.flatnonzero(~np.isnan(trajectories[:, animal, 0]))
        if len(frames) < 2:
            continue
        path = trajectories[frames, animal]
        last = len(frames) - 1
        step = np.arange(last)

        def speed(first: np.ndarray, final: np.ndarray) -> np.ndarray:
            distance = np.linalg.norm(path[final] - path[first], axis=1)
            return distance / np.maximum(frames[final] - frames[first], 1)

        before = speed(np.maximum(step - SPEED_WINDOW, 0), step)
        after = speed(step + 1, np.minimum(step + 1 + SPEED_WINDOW, last))
        n_frames = np.minimum(np.diff(frames), MAX_GAP_FRAMES)
        reach = limit + n_frames * np.maximum(before, after)
        length = np.linalg.norm(np.diff(path, axis=0), axis=1)
        is_jump[frames[1:][length > reach] - 1, animal] = True
    return is_jump
