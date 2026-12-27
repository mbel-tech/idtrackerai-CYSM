"""Telling an animal from an empty spot by comparing with a background."""

import importlib.util
import sys
from pathlib import Path

import numpy as np

# Loaded by path for the reason given in validator_flagged_gaps_test.py
_spec = importlib.util.spec_from_file_location(
    "validator_picture_check",
    Path(__file__).parent.parent
    / "src/idtrackerai/extra_tools/validator/widgets/picture_check.py",
)
picture_check = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = picture_check
_spec.loader.exec_module(picture_check)

HEIGHT, WIDTH, RADIUS = 300, 400, 20


def setup_picture() -> np.ndarray:
    """A light floor with a dark bar across it."""
    image = np.full((HEIGHT, WIDTH), 180, np.uint8)
    image[140:150, 100:300] = 60
    return image


def with_animal(image: np.ndarray, x: int, y: int, grey: int = 40) -> np.ndarray:
    image = image.copy()
    image[y - 8 : y + 9, x - 25 : x + 26] = grey
    return image


def check(frames: dict[int, np.ndarray], **kwargs) -> "picture_check.PictureCheck":
    return picture_check.PictureCheck(
        setup_picture(), lambda frame: frames[frame], RADIUS, **kwargs
    )


def test_animal_and_empty_spot():
    checker = check({0: with_animal(setup_picture(), 60, 60)})
    assert checker.has_animal(0, 60, 60)
    assert not checker.has_animal(0, 300, 250)
    assert checker.fraction(0, 300, 250) == 0


def test_the_bar_is_not_an_animal_even_when_it_moved_a_little():
    moved = np.full((HEIGHT, WIDTH), 180, np.uint8)
    moved[142:152, 102:302] = 60
    checker = check({0: moved})
    assert not checker.has_animal(0, 200, 146)


def test_a_change_of_light_is_not_an_animal():
    darker = (setup_picture() * 0.75).astype(np.uint8)
    checker = check({0: darker, 1: with_animal(darker, 60, 60, grey=30)})
    assert not checker.has_animal(0, 60, 60)
    assert checker.has_animal(1, 60, 60)


def test_outside_the_region_of_interest_nothing_counts():
    roi = np.zeros((HEIGHT, WIDTH), bool)
    roi[:, 200:] = True
    frames = {0: with_animal(with_animal(setup_picture(), 60, 60), 300, 60)}
    checker = check(frames, roi=roi)
    assert not checker.has_animal(0, 60, 60)
    assert checker.has_animal(0, 300, 60)


def test_position_at_the_edge_of_the_picture():
    checker = check({0: with_animal(setup_picture(), 30, 20)})
    assert checker.has_animal(0, 5, 20)
    assert not checker.has_animal(0, 5, 250)
    assert not checker.has_animal(0, -500, 20)


def test_side_of_the_animals():
    light = with_animal(setup_picture(), 60, 60, grey=250)
    dark = with_animal(setup_picture(), 60, 60, grey=40)
    assert not check({0: light}, darker=True).has_animal(0, 60, 60)
    assert check({0: light}, darker=False).has_animal(0, 60, 60)
    checker = check({0: dark})
    checker.learn_side([(0, 60, 60)])
    assert checker.darker is True
    checker = check({0: light})
    checker.learn_side([(0, 60, 60)])
    assert checker.darker is False


def test_identity_on_animal_takes_the_majority_of_a_few_frames():
    empty = setup_picture()
    animal = with_animal(empty, 60, 60)
    traj = np.full((10, 1, 2), 60.0)
    checker = check({frame: animal for frame in range(10)})
    assert checker.identity_is_on_animal(traj, 1, 0, 9)
    checker = check({frame: empty for frame in range(10)})
    assert not checker.identity_is_on_animal(traj, 1, 0, 9)
    # frames 0, 4 (rounded from 4.5) and 9 are looked at
    frames = {frame: empty for frame in range(10)} | {0: animal, 9: animal}
    assert check(frames).identity_is_on_animal(traj, 1, 0, 9)
    traj[:] = np.nan
    assert checker.identity_is_on_animal(traj, 1, 0, 9)


def test_line_on_animal():
    empty = setup_picture()
    line = np.column_stack([np.linspace(40, 80, 9), np.full(9, 60.0)])
    frames = list(range(20, 29))
    moving = {
        frame: with_animal(empty, int(x), 60) for frame, (x, _) in zip(frames, line)
    }
    assert check(moving).line_is_on_animal(frames, line)
    assert not check({frame: empty for frame in frames}).line_is_on_animal(frames, line)
    assert check({}).line_is_on_animal([], line[:0])


def test_build_background_outvotes_a_still_animal(tmp_path):
    import cv2

    paths = []
    for video in range(3):
        path = tmp_path / f"video_{video}.avi"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (WIDTH, HEIGHT), False
        )
        frame = with_animal(setup_picture(), 60 + 100 * video, 60)
        for _ in range(12):
            writer.write(frame)
        writer.release()
        paths.append(path)
    done = []
    background = picture_check.build_background(paths, 5, done.append)
    assert done == [1, 2, 3]
    assert np.abs(background.astype(int) - setup_picture()).max() < 15
    assert picture_check.read_image(tmp_path / "missing.png") is None


def test_frame_reader_gives_the_same_frame_whatever_the_order(tmp_path):
    import cv2

    paths = []
    for video in range(2):
        path = tmp_path / f"video_{video}.avi"
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48), False
        )
        for frame in range(30):
            writer.write(np.full((48, 64), 4 * (30 * video + frame), np.uint8))
        writer.release()
        paths.append(path)
    reader = picture_check.FrameReader(paths, max_read_on=5)
    for frame in (0, 1, 4, 20, 22, 21, 29, 30, 33, 59, 2):
        image = reader(frame)
        assert image.shape == (48, 64)
        assert abs(int(image.mean()) - 4 * frame) <= 2, frame
    for missing in (60, -1):
        try:
            reader(missing)
        except ValueError:
            continue
        raise AssertionError(missing)


def test_the_animal_of_another_identity_does_not_count():
    # one animal at (60, 60); the position asked about is 30 px to its right
    checker = check({0: with_animal(setup_picture(), 60, 60)}, others_radius=40)
    assert checker.has_animal(0, 90, 60)
    assert not checker.has_animal(0, 90, 60, np.array([[60.0, 60.0]]))
    assert checker.has_animal(0, 90, 60, np.array([[np.nan, np.nan]]))
    assert checker.has_animal(0, 90, 60, np.array([[300.0, 250.0]]))
    # a second animal right there is still seen
    two = with_animal(with_animal(setup_picture(), 60, 60), 150, 60)
    checker = check({0: two}, others_radius=40)
    assert checker.has_animal(0, 150, 60, np.array([[60.0, 60.0]]))
    traj = np.empty((1, 2, 2))
    traj[0] = [(90, 60), (60, 60)]
    checker = check({0: with_animal(setup_picture(), 60, 60)}, others_radius=40)
    assert not checker.identity_is_on_animal(traj, 1, 0, 0)
    assert checker.identity_is_on_animal(traj, 2, 0, 0)


def test_a_mask_of_another_size_is_stretched():
    roi = np.zeros((HEIGHT // 2, WIDTH // 2), np.uint8)
    roi[:, 100:] = 255
    frames = {0: with_animal(with_animal(setup_picture(), 60, 60), 300, 60)}
    checker = check(frames, roi=roi)
    assert not checker.has_animal(0, 60, 60)
    assert checker.has_animal(0, 300, 60)
