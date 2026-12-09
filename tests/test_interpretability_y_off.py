"""CPU tests of the exploratory test with the silent or rare y neurons off."""

import numpy as np
import pytest
import torch
from made_up import random_clues, random_solutions

from bdh_sudoku.interpretability import y_off
from bdh_sudoku.interpretability.reads import RARE
from bdh_sudoku.model import BDH, HEADS, NEURONS, layer_norm

PER_HEAD = NEURONS // HEADS


@pytest.fixture(scope="module")
def model():
    return BDH(2, torch.Generator().manual_seed(11)).requires_grad_(False)


@pytest.fixture(scope="module")
def first_state(model):
    clues = torch.from_numpy(random_clues(random_solutions(3, seed=12), seed=13))
    with torch.no_grad():
        return model.embed(clues)


def test_neuron_sets_use_the_rare_limit():
    cells = 30_000  # The rare limit is 3 cells.
    assert RARE * cells == pytest.approx(3)
    counts = np.array([[[0, 2, 3, 50]]])
    silent, rare = y_off.neuron_sets(counts, cells)
    assert silent.tolist() == [[[True, False, False, False]]]
    assert rare.tolist() == [[[True, True, False, False]]]


def test_keep_mask():
    silent = np.array([[[True, False, False]], [[False, False, True]]])
    rare = np.array([[[True, True, False]], [[False, True, True]]])
    assert y_off.keep_mask("base", silent, rare).shape == (2, 1, 1, 1, 3)
    assert np.all(y_off.keep_mask("base", silent, rare) == 1)
    assert y_off.keep_mask("silent_off", silent, rare)[:, 0, 0, 0].tolist() == [[0, 1, 1],
                                                                              [1, 1, 0]]
    assert y_off.keep_mask("rare_off", silent, rare)[:, 0, 0, 0].tolist() == [[0, 0, 1],
                                                                            [1, 0, 0]]


def test_step_with_all_neurons_is_the_model_step(model, first_state):
    keep = torch.ones(2, HEADS, 1, 1, PER_HEAD)
    with torch.no_grad():
        assert torch.equal(y_off.step(model, keep, first_state, first_state),
                           model.step(first_state, first_state))


def test_off_neurons_with_no_activity_change_nothing(first_state):
    model = BDH(2, torch.Generator().manual_seed(11)).requires_grad_(False)
    with torch.no_grad():
        model.D_y[1, :, :10] = 0  # These y neurons of head 1 cannot fire.
        keep = torch.ones(2, HEADS, 1, 1, PER_HEAD)
        keep[:, 1, :, :, :10] = 0
        expected = model.step(first_state, first_state)
        assert torch.equal(y_off.step(model, keep, first_state, first_state), expected)
        keep[0, 2, :, :, :10] = 0  # Neurons that fire: the step changes.
        assert not torch.allclose(y_off.step(model, keep, first_state, first_state), expected)


def test_each_layer_uses_its_own_mask(model, first_state):
    """y = 0 for a neuron is the same as a zero row of E for this neuron, only in this layer."""
    keep = torch.ones(2, HEADS, 1, 1, PER_HEAD)
    keep[0, 0, :, :, :300] = 0
    keep[1, 2, :, :, 100:500] = 0
    reference = []
    for position in range(2):
        copy = BDH(2, torch.Generator().manual_seed(11)).requires_grad_(False)
        with torch.no_grad():
            copy.E.view(HEADS, PER_HEAD, -1)[keep[position, :, 0, 0, :] == 0] = 0
        reference.append(copy)
    with torch.no_grad():
        expected = layer_norm(reference[1].layer(reference[0].layer(first_state)) + first_state)
        assert torch.allclose(y_off.step(model, keep, first_state, first_state), expected,
                              atol=1e-6)
        swapped = y_off.step(model, keep.flip(0), first_state, first_state)
        assert not torch.allclose(swapped, expected, atol=1e-6)


class FakeTraining:
    """40 training rows, 2 on each grid. Rows 0-19 are group 0, 20-29 group 1, 30-39 group 2."""

    rows = np.arange(40)
    grids = np.arange(40) // 2
    groups = np.repeat([0, 1, 2], [20, 10, 10]).astype(np.int8)

    def check(self, rows):
        assert np.isin(rows, self.rows).all()


def test_draw_new_uses_new_grids_and_the_group_counts():
    training = FakeTraining()
    rows = y_off.draw_new(training, used_rows=[0, 3, 20], seed=1, counts=(4, 2, 2))
    assert len(rows) == 8
    assert np.bincount(training.groups[rows]).tolist() == [4, 2, 2]
    assert len(set(training.grids[rows])) == 8
    assert not set(training.grids[rows]) & {0, 1, 10}
    assert np.array_equal(rows, y_off.draw_new(training, [0, 3, 20], seed=1, counts=(4, 2, 2)))
    with pytest.raises(ValueError):
        y_off.draw_new(training, [], seed=1, counts=(11, 2, 2))  # Group 0 has only 10 grids.


def test_compare_counts_the_changes():
    # Puzzle 0: solved at step 1 in the base run and at step 2 in the condition (later).
    # Puzzle 1: solved at step 3 in the base run, not in the condition (lost).
    # Puzzle 2: not solved in the base run, solved at step 3 in the condition (gained).
    # Puzzle 3: solved at step 2 in the base run and at step 1 in the condition (earlier).
    base = np.array([[81, 80, 70, 80], [81, 80, 70, 81], [81, 81, 70, 81]])
    changed = np.array([[80, 80, 70, 81], [81, 79, 75, 81], [81, 79, 81, 81]])
    base_answers = np.ones((4, 81), dtype=np.uint8)
    answers = base_answers.copy()
    answers[1, :3] = 2
    answers[2, 0] = 2
    found = y_off.compare(base, base_answers, changed, answers)
    assert found["puzzles"] == 4
    assert found["solved"] == 3
    assert found["solved_at_step"] == {}  # The check steps are after step 3.
    assert (found["lost"], found["gained"]) == (1, 1)
    assert (found["puzzles_with_other_answers"], found["cells_with_other_answers"]) == (2, 4)
    assert (found["first_solve_earlier"], found["first_solve_later"]) == (1, 1)
    same = y_off.compare(base, base_answers, base, base_answers)
    assert (same["lost"], same["gained"], same["puzzles_with_other_answers"]) == (0, 0, 0)
