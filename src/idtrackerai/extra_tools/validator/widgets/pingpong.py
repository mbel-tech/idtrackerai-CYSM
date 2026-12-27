"""Ping-pong: an identity that jumps back and forth between places.

When the tracking cannot decide where an identity is, it gives it to one blob,
then to another, then back, a few frames each. Every flip is a jump no animal
can make, and they come in a row: that row is what is looked for here.

Pure NumPy, no Qt, like gaps.py and cleanup.py.
"""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

LINK_FRAMES = 50
"Two jumps further apart than this do not belong to the same episode."
MIN_JUMPS = 3
"There and back is an excursion (see cleanup.py). Ping-pong starts at three."
MAX_JUMP_GAP = 5
"Positions further apart in time than this are not compared: no jump is seen."
DRIFT = 0.3
"Allowance per missing frame, as a fraction of the jump threshold."


@dataclass(frozen=True)
class Episode:
    """A row of jumps of one identity.

    `stays` are the `(first frame, last frame)` the identity spent at each place
    between two jumps, in order. `before` and `after` are the frames of its last
    position before the first jump and of the first one after the last jump.
    """

    identity: int
    "Counted from 1"
    before: int
    after: int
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
                            int(frames[row[0]]),
                            int(frames[row[-1] + 1]),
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


def spans_to_blank(
    episode: Episode,
    trajectories: np.ndarray,
    threshold: float,
    has_animal: Callable[[int, int, int], bool] | None = None,
) -> tuple[list[tuple[int, int, int]], bool]:
    """What to set as missing in an episode: `(spans, decided by the picture)`.

    `has_animal(identity, first frame, last frame)` says whether the picture
    shows an animal where the identity is in those frames. With it, the stays
    on an empty spot go. The stays on an animal are joined into paths, each one
    a path an animal could have swum:

    - one path: it is kept;
    - several, and the identity is on the same one before the episode and after
      it: that one is kept, the others were visits to other animals;
    - otherwise the identity was flipping between real animals and nothing
      says which one it is: the whole episode goes, as it does without
      `has_animal`.

    Spans are `(identity, start, length)`.
    """
    whole = [(episode.identity, episode.start, episode.length)]
    if has_animal is None:
        return whole, False
    path = trajectories[:, episode.identity - 1]
    before = (episode.before, episode.before)
    after = (episode.after, episode.after)
    paths: list[list[tuple[int, int]]] = []
    for stay in (before, *episode.stays, after):
        if not has_animal(episode.identity, *stay):
            continue
        reachable = []
        for candidate in paths:
            last = candidate[-1][1]
            reach = threshold * (1 + DRIFT * (stay[0] - last - 1))
            distance = np.linalg.norm(path[stay[0]] - path[last])
            if distance <= reach:
                reachable.append((distance, candidate))
        if reachable:
            min(reachable, key=lambda pair: pair[0])[1].append(stay)
        else:
            paths.append([stay])
    if len(paths) <= 1:
        kept = paths[0] if paths else []
    else:
        anchored = [found for found in paths if before in found and after in found]
        if not anchored:
            return whole, False
        kept = anchored[0]
    return [
        (episode.identity, first, last - first + 1)
        for first, last in episode.stays
        if (first, last) not in kept
    ], True
