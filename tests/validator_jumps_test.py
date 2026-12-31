"""Which steps of a trajectory the Validator lists as jumps."""

import importlib.util
from pathlib import Path

import numpy as np

# Loaded by path for the reason given in validator_flagged_gaps_test.py
_spec = importlib.util.spec_from_file_location(
    "validator_jumps",
    Path(__file__).parent.parent
    / "src/idtrackerai/extra_tools/validator/widgets/jumps.py",
)
jumps = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jumps)

HOME, FAR = (100.0, 100.0), (900.0, 100.0)
LIMIT = 100.0


def still(n_frames: int = 200) -> np.ndarray:
    return np.tile(np.array(HOME), (n_frames, 1, 1))


def landings(traj: np.ndarray, limit: float = LIMIT) -> list[int]:
    """The frames at which animal 1 lands after a jump."""
    return (np.flatnonzero(jumps.find_jumps(traj, limit)[:, 0]) + 1).tolist()


def test_out_and_back():
    traj = still()
    traj[50:60, 0] = FAR
    assert landings(traj) == [50, 60]


def test_a_jump_across_missing_frames():
    traj = still()
    traj[50:53, 0] = np.nan
    traj[53:, 0] = FAR
    assert landings(traj) == [53]


def test_a_long_gap_that_the_animal_could_have_swum():
    traj = still()
    traj[:, 0, 0] = 100 + 20.0 * np.arange(200)
    traj[50:65, 0] = np.nan
    assert landings(traj) == []


def test_a_long_fast_swim_is_not_a_jump():
    traj = still()
    swim = np.r_[0, 60, 90, np.full(8, 120), 90, 60, 0]
    traj[50 : 50 + len(swim), 0, 0] += np.cumsum(swim)
    traj[50 + len(swim) :, 0, 0] += swim.sum()
    assert landings(traj) == []


def test_flicker_between_two_places_is_all_jumps():
    traj = still()
    traj[50:60:2, 0] = FAR
    assert landings(traj) == list(range(50, 60))


def test_the_limit_does_not_move_when_the_other_errors_are_corrected():
    dirty = still(2000)
    dirty[1000, 0] = (300.0, 100.0)
    clean = dirty.copy()
    dirty[100:900:2, 0] = (1900.0, 1000.0)
    assert 1000 in landings(dirty)
    assert landings(clean) == [1000, 1001]


def test_animals_without_positions():
    traj = np.full((50, 3, 2), np.nan)
    traj[10, 1] = HOME
    assert not jumps.find_jumps(traj, LIMIT).any()
    assert jumps.find_jumps(traj, LIMIT).shape == (49, 3)
