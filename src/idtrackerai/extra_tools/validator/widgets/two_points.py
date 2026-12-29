"""One animal with two points: finding it, and making it one.

Segmentation can cut an animal in two outlines, for example where it swims
over the edge of a net, and an interpolated identity can be left next to the
point that the outline already had. In both cases there are two points where
there is one animal.

The sizes are relative to the size of one animal in the same video. NumPy and
OpenCV, no Qt.
"""

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import NamedTuple

import cv2
import numpy as np

TOUCHING = 10
"Pixels between two outlines that can be two pieces of one animal."
MAX_LENGTH = 1.15
"Length of the pieces together, in animal lengths, for them to be one animal."
MAX_AREA = 1.3
MIN_AREA = 0.4
ON_OUTLINE = 4
"Pixels that a point can be out of an outline and still be on it."
MAX_OFF = 0.5
"Animal lengths from the outline to an identity that can safely be moved to it."
AREA_MATCH = 0.25
"How much the joined area can differ from the same animal when it is whole."
AROUND = 100
"Frames before and after in which that animal is measured."
MIN_WHOLE = 5
"Frames in which it has to be whole for the measurement to count."
MAX_STEP = 0.35
"Animal lengths that a safe merge can leave between two frames."
WORSE = 0.1
"Animal lengths that a safe merge can add to the step between two frames."
MAX_HOLE = 3
"Frames without the case that do not end a run."

POINT, SPLIT, SAME, IDS = "point", "split", "same", "ids"


class Size(NamedTuple):
    length: float
    area: float


class Case(NamedTuple):
    """Two points on one animal in one frame."""

    kind: str
    identity: int
    "The identity that stays"
    other: int
    "The identity of the second piece, 0 for none"
    blobs: tuple[int, ...]
    "Positions of the outlines in the list of the frame"
    safe: bool
    area: float
    "Area of all the pieces, in pixels"
    part: float
    "Area of the piece that has the identity"


@dataclass
class Run:
    """The same case in consecutive frames."""

    kind: str
    identity: int
    other: int
    safe: bool
    frames: list[int] = field(default_factory=list)

    @property
    def start(self) -> int:
        return self.frames[0]

    @property
    def length(self) -> int:
        return self.frames[-1] - self.frames[0] + 1


def points(contour: np.ndarray) -> np.ndarray:
    return np.asarray(contour, np.float32).reshape(-1, 2)


def longest_side(contour: np.ndarray) -> float:
    return max(cv2.minAreaRect(points(contour))[1])


def distance_to_outline(contour: np.ndarray, point: Sequence[float]) -> float:
    """Pixels from a point to an outline, 0 inside it."""
    x, y = float(point[0]), float(point[1])
    return max(0.0, -cv2.pointPolygonTest(points(contour), (x, y), True))


def distance_between(a: np.ndarray, b: np.ndarray, limit: float = np.inf) -> float:
    """Pixels between two outlines, or infinity when it is more than `limit`."""
    a, b = points(a), points(b)
    apart = np.maximum(a.min(0) - b.max(0), b.min(0) - a.max(0)).max()
    if apart > limit:
        return np.inf
    # Two outlines are closest at a corner of one of them, whichever it is
    distance = min(
        distance_to_outline(outline, point)
        for corners, outline in ((a, b), (b, a))
        for point in corners[:: max(1, len(corners) // 60)]
    )
    return distance if distance <= limit else np.inf


def fits_one_animal(blobs: Sequence, size: Size) -> bool:
    area = sum(blob.area for blob in blobs) / size.area
    if not MIN_AREA <= area <= MAX_AREA:
        return False
    together = np.vstack([points(blob.contour) for blob in blobs])
    return longest_side(together) <= MAX_LENGTH * size.length


def animal_size(blobs_in_video: Sequence[Sequence], sample: int = 2000) -> Size | None:
    """The size of one animal: the median outline with one identity."""
    lengths, areas = [], []
    for blobs in blobs_in_video[:: max(1, len(blobs_in_video) // sample)]:
        for blob in blobs:
            identities = list(blob.final_identities)
            if blob.is_an_individual and len(identities) == 1 and identities[0]:
                lengths.append(longest_side(blob.contour))
                areas.append(blob.area)
    if not areas:
        return None
    size = Size(float(np.median(lengths)), float(np.median(areas)))
    return size if size.length > 0 and size.area > 0 else None


def cases_in_frame(blobs: Sequence, size: Size, n_animals: int) -> list[Case]:
    """The cases of one frame. `safe` does not include the size over time yet."""
    held = [list(blob.final_ids_and_centroids) for blob in blobs]
    where: dict[int, list[tuple[int, float]]] = {}
    for index, marks in enumerate(held):
        for identity, centroid in marks:
            if identity:
                off = distance_to_outline(blobs[index].contour, centroid)
                where.setdefault(identity, []).append((index, off))

    def others_have_their_own(identity: int, used: Iterable[int]) -> bool:
        """Every other identity is on an outline that nobody else is on."""
        taken = set(used)
        for other in range(1, n_animals + 1):
            if other == identity:
                continue
            places = where.get(other, [])
            if len(places) != 1 or places[0][1] > ON_OUTLINE or places[0][0] in taken:
                return False
            taken.add(places[0][0])
        return True

    def is_a_piece_of_another(index: int, identity: int) -> bool:
        """The outline can be the other half of an animal with its own identity."""
        return any(
            index != other_index
            and any(other and other != identity for other, _ in marks)
            and fits_one_animal([blobs[index], blobs[other_index]], size)
            and distance_between(
                blobs[index].contour, blobs[other_index].contour, TOUCHING
            )
            <= TOUCHING
            for other_index, marks in enumerate(held)
        )

    cases = []
    single: list[tuple[int, int]] = []
    for index, marks in enumerate(held):
        identities = [identity or 0 for identity, _ in marks]
        named = {identity for identity in identities if identity}
        if len(identities) == 1:
            single.append((index, identities[0]))
        elif (
            len(named) == 1
            and 0 in identities
            and fits_one_animal([blobs[index]], size)
        ):
            identity = named.pop()
            safe = (
                len(where[identity]) == 1
                and where[identity][0][1] <= MAX_OFF * size.length
                and not is_a_piece_of_another(index, identity)
                and others_have_their_own(identity, [index])
            )
            area = float(blobs[index].area)
            cases.append(Case(POINT, identity, 0, (index,), safe, area, area))

    for position, (a, id_a) in enumerate(single):
        for b, id_b in single[position + 1 :]:
            if not (id_a or id_b):
                continue
            pair = [blobs[a], blobs[b]]
            if distance_between(*(blob.contour for blob in pair), TOUCHING) > TOUCHING:
                continue
            if not fits_one_animal(pair, size):
                continue
            area = float(pair[0].area + pair[1].area)
            if id_a and id_b and id_a != id_b:
                low, high = sorted((id_a, id_b))
                cases.append(Case(IDS, low, high, (a, b), False, area, 0.0))
                continue
            identity = id_a or id_b
            on_it = all(off <= ON_OUTLINE for _, off in where[identity])
            n_places = 2 if id_a == id_b else 1
            safe = (
                on_it
                and len(where[identity]) == n_places
                and others_have_their_own(identity, [a, b])
            )
            part = float(
                max(pair[0].area, pair[1].area)
                if id_a == id_b
                else pair[0 if id_a else 1].area
            )
            kind = SAME if id_a == id_b else SPLIT
            cases.append(
                Case(
                    kind,
                    identity,
                    0 if kind == SPLIT else identity,
                    (a, b),
                    safe,
                    area,
                    part,
                )
            )
    return cases


class TwoPoints:
    """The cases of a whole video. Only frames that changed are looked at again."""

    def __init__(self, blobs_in_video: list[list], n_animals: int) -> None:
        self.blobs_in_video = blobs_in_video
        self.n_animals = n_animals
        self.size = animal_size(blobs_in_video)
        self.seen: list[tuple | None] = [None] * len(blobs_in_video)
        self.stale = np.ones(len(blobs_in_video), bool)
        self.complete = False
        "Whether every frame has been looked at once"
        self.cases: list[list[Case]] = [[] for _ in blobs_in_video]
        self.whole = np.full((len(blobs_in_video), n_animals), np.nan)
        "Area of each identity where it is alone on one outline and not a case"

    def changed(self, start: int, finish: int) -> None:
        "The frames from `start` to `finish`, not included, were edited."
        self.stale[start:finish] = True

    def update(self, cancelled: Callable[[int], bool] | None = None) -> bool:
        """Looks at the frames that were edited, or at all of them the first time.

        `cancelled` is called now and then with the frame number and stops it
        by returning True. Returns whether it got to the end.
        """
        for count, frame in enumerate(np.flatnonzero(self.stale).tolist()):
            if cancelled is not None and count % 100 == 0 and cancelled(frame):
                return False
            blobs = self.blobs_in_video[frame]
            self.stale[frame] = False
            state = tuple((blob, tuple(blob.final_ids_and_centroids)) for blob in blobs)
            if self.size is None or state == self.seen[frame]:
                continue
            self.seen[frame] = state
            self.cases[frame] = cases_in_frame(blobs, self.size, self.n_animals)
            in_a_case = {index for case in self.cases[frame] for index in case.blobs}
            self.whole[frame] = np.nan
            for index, blob in enumerate(blobs):
                identities = [identity for identity, _ in state[index][1]]
                if index not in in_a_case and len(identities) == 1 and identities[0]:
                    if identities[0] <= self.n_animals:
                        self.whole[frame, identities[0] - 1] = blob.area
        self.complete = True
        return True

    def is_safe(self, frame: int, case: Case) -> bool:
        """Also asks that the pieces make up the animal as it is when whole.

        A splash or a piece of net next to a whole animal makes it too big, and
        that is how it is told apart from the missing half of a cut animal.
        """
        if not case.safe:
            return False
        if case.kind == POINT:
            return True
        around = self.whole[
            max(0, frame - AROUND) : frame + AROUND + 1, case.identity - 1
        ]
        around = around[~np.isnan(around)]
        if len(around) < MIN_WHOLE:
            return False
        whole = float(np.median(around))
        return (
            abs(case.area / whole - 1) <= AREA_MATCH
            and case.part < (1 - AREA_MATCH / 2) * whole
        )

    def runs(self) -> list[Run]:
        """Consecutive frames with the same case, sorted by their first frame."""
        runs = self.all_runs()
        for run in runs:
            run.safe = run.safe and self.is_smooth(run)
        return runs

    def position(
        self, frame: int, identity: int, merged: bool = True
    ) -> np.ndarray | None:
        """Where an identity is, or where it would be after a safe merge."""
        blobs = self.blobs_in_video[frame]
        for case in self.cases[frame] if merged else ():
            if case.identity == identity and self.is_safe(frame, case):
                return middle_of([blobs[index] for index in case.blobs])
        places = [
            centroid
            for blob in blobs
            for blob_identity, centroid in blob.final_ids_and_centroids
            if blob_identity == identity
        ]
        return np.asarray(places[0]) if len(places) == 1 else None

    def is_smooth(self, run: Run) -> bool:
        """Whether merging the run leaves no step at its ends.

        An interpolated position can be away from the animal on both sides of
        the run. Moving only the part in the middle would look like a jump.
        """
        assert self.size is not None
        for inside, outside in (
            (run.frames[0], run.frames[0] - 1),
            (run.frames[-1], run.frames[-1] + 1),
        ):
            if not 0 <= outside < len(self.blobs_in_video):
                continue
            here = self.position(inside, run.identity)
            there = self.position(outside, run.identity)
            if here is None or there is None:
                continue
            step = np.linalg.norm(here - there)
            if step > MAX_STEP * self.size.length:
                return False
            here = self.position(inside, run.identity, merged=False)
            there = self.position(outside, run.identity, merged=False)
            if here is None or there is None:
                continue
            if step > np.linalg.norm(here - there) + WORSE * self.size.length:
                return False
        return True

    def all_runs(self) -> list[Run]:
        open_runs: dict[tuple, Run] = {}
        found = []
        for frame, cases in enumerate(self.cases):
            for case in cases:
                key = (case.kind, case.identity, case.other, self.is_safe(frame, case))
                run = open_runs.get(key)
                if run is None or frame - run.frames[-1] > MAX_HOLE + 1:
                    run = open_runs[key] = Run(*key)
                    found.append(run)
                if not run.frames or run.frames[-1] != frame:
                    run.frames.append(frame)
        return found

    def case_of(self, run: Run, frame: int) -> Case | None:
        for case in self.cases[frame]:
            if case[:3] == (run.kind, run.identity, run.other):
                return case
        return None

    def unlabelled(self, frame: int, identity: int) -> int | None:
        """The outline without an identity that can only be `identity`.

        That is when it is the only identity missing in the frame, and the
        outline is the only one of the size of an animal that has none.
        """
        blobs = self.blobs_in_video[frame]
        present = {i for blob in blobs for i in blob.final_identities if i}
        if self.size is None or present != set(range(1, self.n_animals + 1)) - {
            identity
        }:
            return None
        candidates = [
            index
            for index, blob in enumerate(blobs)
            if not any(blob.final_identities)
            and 0.6 <= blob.area / self.size.area <= 1.5
            and 0.6 <= longest_side(blob.contour) / self.size.length <= 1.3
        ]
        return candidates[0] if len(candidates) == 1 else None

    def unlabelled_in_gap(
        self, trajectories: np.ndarray, identity: int, start: int, length: int
    ) -> list[tuple[int, int]]:
        """`(frame, outline)` for the frames of a gap with one possible animal.

        The outline has to be within reach of the positions before and after
        the gap, at half an animal length per frame.
        """
        if self.size is None:
            return []
        path = trajectories[:, identity - 1]
        anchors = [
            f
            for f in (start - 1, start + length)
            if 0 <= f < len(path) and not np.isnan(path[f, 0])
        ]
        found = []
        for frame in range(start, start + length):
            index = self.unlabelled(frame, identity)
            if index is None or not anchors:
                continue
            centroid = np.asarray(self.blobs_in_video[frame][index].centroid)
            if all(
                np.linalg.norm(centroid - path[f])
                <= self.size.length * (0.5 + 0.5 * abs(frame - f))
                for f in anchors
            ):
                found.append((frame, index))
        return found


def middle_of(blobs: Sequence) -> np.ndarray:
    """The middle of the pieces of an animal.

    The outline of the merged blob is their convex hull, whose middle is out of
    the body of an animal that is turning.
    """
    weights = np.array([blob.area for blob in blobs], float)
    if not weights.sum():
        return np.mean([blob.centroid for blob in blobs], axis=0)
    return np.average([blob.centroid for blob in blobs], axis=0, weights=weights)


def merge_case(list_of_blobs, frame: int, case: Case, identity: int | None) -> None:
    """Leaves one point, with `identity`, on the animal of a case."""
    blobs = [list_of_blobs.blobs_in_video[frame][index] for index in case.blobs]
    if len(blobs) == 1:
        keep_one_point(blobs[0], identity)
        return
    middle = middle_of(blobs)
    list_of_blobs.merge_blobs(frame, case.blobs, identity)
    merged = list_of_blobs.blobs_in_video[frame][-1]
    if identity is not None:
        merged.user_generated_centroids = [(float(middle[0]), float(middle[1]))]


def keep_one_point(blob, identity: int | None) -> None:
    """Removes every point of an outline and puts one in its middle."""
    n_points = len(blob.all_final_identities)
    blob.user_generated_identities = [-1] * n_points + [identity or 0]
    blob.user_generated_centroids = [(-1, -1)] * n_points + [tuple(blob.centroid)]


def touching(blobs: Sequence, index: int) -> list[int]:
    """The outlines that touch another one, the closest first."""
    distances = {
        other: distance_between(blobs[index].contour, blob.contour, TOUCHING)
        for other, blob in enumerate(blobs)
        if other != index
    }
    return sorted(
        (other for other, distance in distances.items() if distance <= TOUCHING),
        key=distances.__getitem__,
    )


def manual_case(blobs: Sequence, indices: Sequence[int]) -> Case:
    """The outlines that the user chose, whatever their size."""
    area = float(sum(blobs[index].area for index in indices))
    kind = POINT if len(indices) == 1 else SPLIT
    return Case(kind, 0, 0, tuple(indices), False, area, area)


def follow(
    blobs_in_video: Sequence[Sequence], frame: int, indices: Sequence[int], size: Size
) -> list[tuple[int, Case]]:
    """The same pieces of an animal in the frames after `frame`.

    It goes on while there are outlines with the same identities, touching each
    other, of the size of one animal, and close to where they were. The first
    frame without them is the end.
    """

    def marks(blobs: Sequence, chosen: Sequence[int]) -> list[tuple[int, ...]]:
        return sorted(
            tuple(sorted(identity or 0 for identity in blobs[index].final_identities))
            for index in chosen
        )

    def middle(blobs: Sequence, chosen: Sequence[int]) -> np.ndarray:
        return np.mean([blobs[index].centroid for index in chosen], axis=0)

    wanted = marks(blobs_in_video[frame], indices)
    place = middle(blobs_in_video[frame], indices)
    found = []
    for next_frame in range(frame + 1, len(blobs_in_video)):
        blobs = blobs_in_video[next_frame]
        groups = (
            [(index,) for index in range(len(blobs))]
            if len(indices) == 1
            else [
                (index, other)
                for index in range(len(blobs))
                for other in touching(blobs, index)
                if index < other
            ]
        )
        groups = [
            group
            for group in groups
            if marks(blobs, group) == wanted
            and np.linalg.norm(middle(blobs, group) - place) <= MAX_OFF * size.length
            and fits_one_animal([blobs[index] for index in group], size)
        ]
        if not groups:
            break
        best = min(
            groups, key=lambda group: np.linalg.norm(middle(blobs, group) - place)
        )
        place = middle(blobs, best)
        found.append((next_frame, manual_case(blobs, best)))
    return found
