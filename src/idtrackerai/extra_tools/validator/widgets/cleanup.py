"""Which frames of an identity to set as missing, for jumps and duplications.

Pure NumPy, no Qt, like gaps.py. Spans are `(identity, start, length)` with the
identity counted from 1, the shape the rows of the error list have.
"""

from collections.abc import Iterable

import numpy as np

MAX_AWAY_FRAMES = 250
"An identity that has not come back after this many frames is not an excursion."


def away_spans(
    trajectories: np.ndarray,
    jumps: Iterable[tuple[int, int, int]],
    threshold: float,
    max_away: int = MAX_AWAY_FRAMES,
) -> tuple[list[tuple[int, int, int]], list[tuple[int, int, int]]]:
    """Splits jumps into excursions, which can be blanked, and all the others.

    An excursion is an identity that jumps away from where it was and comes back
    within `max_away` frames. Its span goes from the first frame away to the
    last one before the return. "Back" means closer to the starting point than
    half the jump, and never further than `threshold`, the jump threshold.

    Jumps are taken in order of time, on a copy in which the previous
    excursions are already missing. The jump back is therefore part of the
    excursion that it ends, and not the start of a new one, which would blank
    the good positions between two excursions.

    When the identity stayed longer at the second place than at the first,
    nothing says which of the two is wrong, so the jump is not an excursion.

    Returns `(spans, unresolved_jumps)`.
    """
    trajectories = trajectories.copy()
    spans: list[tuple[int, int, int]] = []
    unresolved: list[tuple[int, int, int]] = []
    stay_start: dict[int, int] = {}

    for identity, start, length in sorted(jumps, key=lambda jump: (jump[1], jump[0])):
        path = trajectories[:, identity - 1]
        present = ~np.isnan(path[:, 0])
        if start < 1 or not present[start]:
            continue  # inside an excursion that has just been blanked
        before = np.flatnonzero(present[:start])
        if len(before) == 0:
            unresolved.append((identity, start, length))
            continue
        origin = path[before[-1]]
        farthest = np.linalg.norm(path[start : start + length] - origin, axis=1)
        away_distance = np.nanmax(farthest)
        if away_distance <= threshold and before[-1] < start - 1:
            continue  # the jump back, seen across the excursion just blanked

        window = path[start : start + max_away + 1]
        radius = min(threshold, away_distance / 2)
        with np.errstate(invalid="ignore"):
            back = np.flatnonzero(np.linalg.norm(window - origin, axis=1) <= radius)
        stay = np.count_nonzero(present[stay_start.get(identity, 0) : start])
        if len(back) and np.count_nonzero(present[start : start + back[0]]) <= stay:
            spans.append((identity, start, int(back[0])))
            path[start : start + back[0]] = np.nan
        else:
            unresolved.append((identity, start, length))
            stay_start[identity] = start
    return spans, unresolved


def split_into_stays(
    path: np.ndarray, first: int, last: int, threshold: float
) -> list[tuple[int, int]]:
    """The `(first frame, last frame)` a path spent at each place.

    `path` is one trajectory, `(frames, 2)`. A new stay starts where it moved
    more than `threshold` pixels per frame since its previous position.
    """
    frames = first + np.flatnonzero(~np.isnan(path[first : last + 1, 0]))
    if len(frames) == 0:
        return []
    steps = np.linalg.norm(np.diff(path[frames], axis=0), axis=1)
    cuts = np.flatnonzero(steps > threshold * np.diff(frames))
    starts, ends = [0, *(cuts + 1)], [*cuts, len(frames) - 1]
    return [(int(frames[a]), int(frames[b])) for a, b in zip(starts, ends)]


def as_spans(identity: int, frames: Iterable[int]) -> list[tuple[int, int, int]]:
    """Frames, in order, as `(identity, start, length)` spans."""
    spans: list[tuple[int, int, int]] = []
    for frame in frames:
        if spans and frame == spans[-1][1] + spans[-1][2]:
            spans[-1] = (identity, spans[-1][1], spans[-1][2] + 1)
        else:
            spans.append((identity, frame, 1))
    return spans
