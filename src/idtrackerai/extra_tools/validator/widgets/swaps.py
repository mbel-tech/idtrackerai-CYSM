"""Places where two identities seem to have been exchanged.

Pure NumPy, no Qt, like gaps.py. Between two frames in which both identities
have a position, their paths are compared with the paths they would have if the
identities were exchanged there. When exchanging makes them much shorter, it is
a possible swap.

Positions are all it looks at. Two animals that are exchanged while they are on
top of each other, or while one of them has no position for longer than
`max_gap`, leave no trace here.
"""

from itertools import combinations

import numpy as np

MAX_GAP = 25
"Frames without both positions across which two identities are still compared."
MAX_ANIMALS = 30
"The number of pairs grows with the square, and the list is rebuilt on each edit."


def find_swaps(
    trajectories: np.ndarray,
    duplicated: np.ndarray,
    min_distance: float,
    max_gap: int = MAX_GAP,
) -> list[tuple[int, int, int, int]]:
    """`(identity_a, identity_b, start, length)`, identities counted from 1.

    `start` is the first frame with the identities exchanged, and `length`
    reaches to the next possible swap of the same pair, which would put them
    right again, or to the end of the video.

    `min_distance` is the total distance, in pixels, that both identities have
    to move at the swap. Duplicated positions are ignored: the trajectories only
    hold one of them, so they seem to jump.
    """
    n_frames, n_animals = trajectories.shape[:2]
    if n_animals > MAX_ANIMALS:
        return []
    valid = ~np.isnan(trajectories[..., 0]) & ~duplicated
    swaps = []
    for a, b in combinations(range(n_animals), 2):
        both = np.flatnonzero(valid[:, a] & valid[:, b])
        before, after = both[:-1], both[1:]
        close = after - before <= max_gap
        before, after = before[close], after[close]

        def path(from_animal: int, to_animal: int) -> np.ndarray:
            return np.linalg.norm(
                trajectories[after, to_animal] - trajectories[before, from_animal],
                axis=1,
            )

        as_they_are = path(a, a) + path(b, b)
        exchanged = path(a, b) + path(b, a)
        found = (as_they_are > min_distance) & (exchanged < as_they_are / 2)
        starts = after[found].tolist()
        for start, end in zip(starts, [*starts[1:], n_frames]):
            swaps.append((a + 1, b + 1, start, end - start))
    return swaps
