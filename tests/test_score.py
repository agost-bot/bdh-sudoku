"""These tests cover the answers and the solved puzzles.

The number of puzzles in a batch does not include the empty puzzles that fill the last batch. A full
score has 37 saved points for each layer count. They include the calculation match.
"""

import math

import pytest
import torch
import torch.nn.functional as F
from made_up import random_solutions

from bdh_sudoku.model import BDH
from bdh_sudoku.score import (
    batch_answers,
    passes_to_steps,
    puzzle_batches,
    saved_passes,
    solved,
)


class ModelThatCounts:
    """This model answers with `(clue + number of steps) % 9 + 1` for each cell."""

    def embed(self, clues):
        return clues.long()

    def step(self, v, v0):
        return v + 1

    def logits(self, v):
        return F.one_hot(v % 9, 9)


def random_clues(n):
    return torch.randint(0, 10, (n, 81), dtype=torch.uint8, generator=torch.Generator())


def test_batches_keep_the_order_and_only_the_last_batch_has_empty_puzzles():
    clues = random_clues(5)
    batches = list(puzzle_batches(clues, batch_size=2))
    assert [(first, count) for first, count, _ in batches] == [(0, 2), (2, 2), (4, 1)]
    expected = torch.cat([clues, torch.zeros(1, 81, dtype=torch.uint8)])
    assert torch.equal(torch.cat([batch for _, _, batch in batches]), expected)
    assert all(batch.shape == (2, 81) and batch.dtype == clues.dtype for _, _, batch in batches)
    # If the number of puzzles is a multiple of the batch size, there are no empty puzzles.
    ((first, count, batch),) = puzzle_batches(clues[:4], batch_size=4)
    assert (first, count) == (0, 4) and torch.equal(batch, clues[:4])


def test_answers_are_in_the_order_of_the_steps():
    clues, steps = random_clues(3), [7, 1, 4]
    answers, _ = batch_answers(ModelThatCounts(), clues, steps)
    expected = torch.stack([(clues.long() + step) % 9 + 1 for step in steps])
    assert answers.dtype == torch.uint8
    assert torch.equal(answers, expected.to(torch.uint8))


def test_confidence_is_the_lowest_probability_in_the_empty_cells():
    # After k steps, the largest logit of a cell is k times its value in `sizes`. The others are 0.
    sizes = torch.ones(4, 81) * 3
    clues = torch.zeros(4, 81, dtype=torch.uint8)
    # Puzzle 0 has no clues. Puzzle 1 has a clue in the cell with the lowest probability.
    # Puzzle 2 has only one empty cell, and its probability is not the lowest. Puzzle 3 has none.
    sizes[0, 7], sizes[0, 60] = 1, 2
    sizes[1, 7], sizes[1, 60], clues[1, 7] = 1, 2, 5
    sizes[2, 7], sizes[2, 60], clues[2] = 1, 2, 4
    clues[2, 60], clues[3] = 0, 4

    class Model:
        def embed(self, clues):
            return torch.zeros(4, 81)

        def step(self, v, v0):
            return v + sizes

        def logits(self, v):
            return F.one_hot(torch.arange(81) % 9, 9) * v[:, :, None]

    answers, confidences = batch_answers(Model(), clues, [2, 1])

    def probability(size):
        return math.exp(size) / (math.exp(size) + 8)

    expected = [[probability(k * size) for size in (1, 2, 2)] + [1.0] for k in (2, 1)]
    torch.testing.assert_close(confidences, torch.tensor(expected), rtol=1e-6, atol=0)
    assert torch.equal(answers[0, 0], (torch.arange(81) % 9 + 1).to(torch.uint8))


def test_answers_are_the_digits_with_the_largest_logits():
    model = BDH(2, torch.Generator().manual_seed(90))
    clues = torch.from_numpy(random_solutions(2, seed=90))
    clues[:, ::2] = 0
    answers, confidences = batch_answers(model, clues, [1, 3])
    with torch.no_grad():
        v = v0 = model.embed(clues)
        for step in (1, 2, 3):
            v = model.step(v, v0)
            if step != 2:
                logits = model.logits(v)
                expected = logits.argmax(-1) + 1
                assert torch.equal(answers[step // 2], expected.to(torch.uint8))
                lowest = logits.softmax(-1)[:, ::2].amax(-1).amin(-1)
                torch.testing.assert_close(confidences[step // 2], lowest)
    assert set(answers.flatten().tolist()) <= set(range(1, 10))


def test_puzzle_is_solved_only_if_all_cells_are_correct():
    solutions = torch.from_numpy(random_solutions(2, seed=91))
    for cell in range(81):
        answers = solutions.clone()
        answers[1, cell] = answers[1, cell] % 9 + 1
        assert solved(answers, solutions).tolist() == [True, False]
    assert solved(solutions, solutions).all()


@pytest.mark.parametrize(
    "passes, layers, steps",
    [(512, 1, 512), (512, 2, 256), (512, 4, 128), (4096, 4, 1024), (672, 4, 168)]
    + [(359, 1, 359), (358, 2, 179), (356, 4, 89), (4, 4, 1)],
)
def test_passes_to_steps(passes, layers, steps):
    assert passes_to_steps(passes, layers) == steps


@pytest.mark.parametrize("passes, layers", [(0, 1), (-4, 4), (511, 2), (358, 4), (2, 4)])
def test_passes_must_be_complete_steps(passes, layers):
    with pytest.raises(ValueError, match=f"With {layers} layers, no number of steps does {passes}"):
        passes_to_steps(passes, layers)


@pytest.mark.parametrize("layers, match", [(1, 359), (2, 358), (4, 356)])
def test_saved_passes_are_the_37_points_of_a_full_score(layers, match):
    passes = saved_passes(layers)
    expected = {16, 32, 64, 672, match} | {128 * number for number in range(1, 33)}
    assert passes == sorted(expected) and len(passes) == 37 and passes[-1] == 4_096
    for count in passes:
        assert layers * passes_to_steps(count, layers) == count
