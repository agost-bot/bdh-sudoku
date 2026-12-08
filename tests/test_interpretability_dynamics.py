"""These tests cover the measurements of questions 1 and 2 with made-up answers."""

import numpy as np

from bdh_sudoku.interpretability import dynamics


def grids_of(ids, steps=64):
    """Return answers (steps, n, 81): each puzzle shows the grid with the number in `ids`."""
    ids = np.asarray(ids)
    answers = np.ones((steps, ids.shape[1], 81), dtype=np.uint8)
    answers[:, :, 0] = ids % 9 + 1
    answers[:, :, 1] = ids // 9 % 9 + 1
    return answers


def test_end_types():
    steps = np.arange(64)
    ids = np.stack(
        [
            np.zeros(64),  # Fixed.
            steps % 3,  # A cycle of period 3.
            np.where(steps < 40, steps, 5),  # Wander, then a final run of 24 steps.
            np.r_[steps[:30] % 2, steps[30:] % 4],  # Two periods: wander.
            steps % 33,  # Period 33: wander (larger than 32).
        ],
        axis=1,
    ).astype(int)
    kinds, final_run = dynamics.end_types(grids_of(ids))
    assert kinds.tolist() == [0, 1, 2, 2, 2]
    assert final_run.tolist() == [64, 1, 24, 1, 1]


def test_moves():
    clues = np.zeros((1, 81), dtype=np.uint8)
    clues[0, 2:] = 1
    solutions = np.ones((1, 81), dtype=np.uint8)
    answers = np.ones((4, 1, 81), dtype=np.uint8)
    answers[:, 0, 0] = [1, 2, 2, 1]  # Right, wrong, wrong, right.
    answers[:, 0, 1] = [3, 3, 4, 4]  # Wrong all the time.
    answers[:, 0, 5] = [5, 6, 7, 8]  # A clue cell: not counted.
    found = dynamics.moves(answers, clues, solutions)
    assert found["moves"].tolist() == [3]
    assert found["from_right"].tolist() == [1] and found["to_right"].tolist() == [1]
    assert found["net_gain_per_step"].tolist() == [0.0]


def test_regressions_and_blocks():
    correct = np.array([[80, 81, 81], [81, 80, 81], [81, 81, 80], [81, 81, 81]])
    assert dynamics.regressions(correct).tolist() == [False, True, True]
    blocks = dynamics.block_rates(correct, 2)
    assert blocks["start_steps"].tolist() == [0, 2]
    # Block 0: from the start to step 2. Block 1: from step 2 to step 4.
    assert blocks["gains"].tolist() == [[True, False, True], [False, True, False]]
    assert blocks["losses"].tolist() == [[False, False, False], [False, False, False]]
    assert blocks["unsolved_at_start"][1].tolist() == [False, True, False]


def test_solve_speed():
    # Two puzzles with 30 empty cells. Puzzle 0 has 12 wrong cells until step 5 and is solved at
    # step 8. Puzzle 1 is solved at step 2, before the start.
    correct_empty = np.full((10, 2), 30)
    correct_empty[:5, 0] = 18
    correct_empty[5:7, 0] = 25
    first = np.array([8, 2])
    d, late = dynamics.solve_speed(correct_empty, np.array([30, 30]), first, start_after=3)
    assert late.tolist() == [True, False]
    assert d[0] == 2 * (8 - 5) and np.isnan(d[1])


def test_answers_of_the_rules():
    assert dynamics.progress_answer(1.5, 3.0) == "progress"
    assert dynamics.progress_answer(-0.5, 0.8) == "no progress"
    assert dynamics.progress_answer(-3.0, -1.5) == "loss"
    assert dynamics.progress_answer(-0.5, 2.0) == "unclear"
    names = ("sudden", "gradual", "between", "unclear")
    assert dynamics.band_answer(10, 60, 64, 256, names) == "sudden"
    assert dynamics.band_answer(300, 500, 64, 256, names) == "gradual"
    assert dynamics.band_answer(80, 200, 64, 256, names) == "between"
    assert dynamics.band_answer(32, 320, 64, 256, names) == "unclear"


def test_causal_contrast():
    rng = np.random.default_rng(0)
    changed = rng.random(400) < 0.3
    null = rng.random(400) < 0.02
    found = dynamics.causal_contrast(changed, null, np.arange(400), tests=1, seed=1)
    assert found["contrast"]["low"] > 0.15
    same = dynamics.causal_contrast(null, null, np.arange(400), tests=1, seed=1)
    assert same["contrast"]["low"] == same["contrast"]["high"] == 0
