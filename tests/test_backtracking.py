"""Tests of the backtracking model.

The tests compare three forms of the round: with matrices, on lists of edges and in C. They also
compare the model with a normal program that does the same search.
"""

import json

import numpy as np
import pytest
import torch
from made_up import random_clues, random_solutions

from bdh_sudoku.backtracking import kernel
from bdh_sudoku.backtracking.circuit import build
from bdh_sudoku.backtracking.fast import (
    FastKernel,
    first_states,
    reference_checksums,
    solve,
)
from bdh_sudoku.backtracking.graph import Builder
from bdh_sudoku.backtracking.search import search
from bdh_sudoku.grid import clues_agree, is_valid_solution

LIMIT = 1_000_000

# Puzzles with boxes of 2 by 2 cells. The digits are 1 to 4.
SMALL_EMPTY = "0000000000000000"
SMALL_EASY = "1000003004000002"
SMALL_NO_SOLUTION = "1200000000300040"  # The cell 2 has no candidate.
SMALL_TWO_EQUAL = "1100000000000000"

# A puzzle that needs many guesses (Arto Inkala, 2012).
HARD = "800000000003600000070090200050007000000045700000100030001000068008500010090000400"


def grid(text):
    return np.array([int(character) for character in text], dtype=np.uint8)


@pytest.fixture(scope="module")
def small():
    return FastKernel(build(2))


@pytest.fixture(scope="module")
def normal():
    return FastKernel(build(3))


def small_puzzles(count, seed):
    """Return random puzzles (count, 16) with boxes of 2 by 2 cells. Some have no solution."""
    rng = np.random.default_rng(seed)
    puzzles = np.zeros((count, 16), dtype=np.uint8)
    for puzzle in puzzles:
        cells = rng.choice(16, size=rng.integers(0, 7), replace=False)
        puzzle[cells] = rng.integers(1, 5, size=len(cells))
    return puzzles


def test_builder_adds_the_weights_of_equal_edges():
    builder = Builder(2)
    a = builder.neurons("a", 2)
    b = builder.neurons("b")
    builder.excite(a, b, 2)
    builder.excite(a[0], b, 3)
    builder.excite(a[1], b, -2)
    builder.gate(b, a)
    builder.synapses(a, b)
    builder.synapses(a[0], b)
    model = builder.model(b)
    assert model.count == 3
    assert list(zip(model.gx_target, model.gx_source, model.gx_weight, strict=True)) == [(0, 2, 5)]
    assert list(zip(model.gy_target, model.gy_value, strict=True)) == [(2, 0), (2, 1)]
    assert list(zip(model.gs_value, model.gs_key, strict=True)) == [(0, 2), (1, 2)]
    assert model.drive.tolist() == [0, 0, 1]
    assert model.names().tolist() == ["a[0]", "a[1]", "b"]
    with pytest.raises(ValueError, match="already"):
        builder.neurons("a")


@pytest.mark.parametrize("puzzle", [SMALL_EMPTY, SMALL_EASY, SMALL_NO_SOLUTION])
def test_the_round_with_matrices_and_the_round_on_edges_agree(small, puzzle):
    model = small.model
    matrices = kernel.dense_matrices(model)
    state = kernel.sparse_start(model, grid(puzzle))
    y = torch.as_tensor(state.y)
    sigma = torch.zeros(model.count, model.count, dtype=torch.float64)
    rounds = 0
    while True:
        new = kernel.sparse_step(model, state)
        x, y, sigma = kernel.dense_step(matrices, y, sigma)
        rounds += 1
        assert np.array_equal(x.numpy(), new.x)
        assert np.array_equal(y.numpy(), new.y)
        assert np.array_equal(sigma[model.gs_value, model.gs_key].numpy(), new.sigma)
        # The Hebbian rule changes only the synapses of the graph gs.
        assert sigma.sum() == new.sigma.sum()
        if np.array_equal(new.y, state.y) and np.array_equal(new.sigma, state.sigma):
            break
        state = new
    assert rounds == small.run(first_states(model, grid(puzzle)), LIMIT).rounds[0]


def test_the_c_kernel_gives_the_numbers_of_the_reference(small, normal):
    puzzles = np.concatenate([small_puzzles(6, seed=1), [grid(SMALL_EMPTY)]])
    first = first_states(small.model, puzzles)
    for line, rounds in zip(first, small.run(first, LIMIT).rounds, strict=True):
        # The 5 more rounds test that the state does not change after the stop.
        sums = small.checksums(line, rounds + 5)
        assert np.array_equal(sums, reference_checksums(small, line, rounds + 5))
        assert (sums[rounds - 1 :] == sums[rounds - 1]).all()
        # The columns 1 and 2 are y and sigma. The round `rounds` is the first with no change.
        assert (sums[rounds - 2, 1:] == sums[rounds - 1, 1:]).all()
        assert (sums[rounds - 3, 1:] != sums[rounds - 2, 1:]).any()
    line = first_states(normal.model, grid(HARD))[0]
    assert np.array_equal(normal.checksums(line, 400), reference_checksums(normal, line, 400))


def test_the_model_does_the_search_of_the_program(small, normal):
    for fast, order, puzzles in (
        (small, 2, small_puzzles(200, seed=2)),
        (normal, 3, random_clues(random_solutions(12, seed=3), seed=4, smallest=20, largest=28)),
        (normal, 3, np.stack([grid(HARD), np.zeros(81, dtype=np.uint8)])),
    ):
        result = solve(fast, puzzles, LIMIT)
        assert (result.rounds > 0).all()
        for number, puzzle in enumerate(puzzles):
            solution, pushes, pops = search(puzzle, order)
            assert (result.pushes[number], result.pops[number]) == (pushes, pops)
            assert result.done[number] == (solution is not None)
            assert result.failed[number] == (solution is None)
            expected = np.zeros_like(puzzle) if solution is None else solution
            assert np.array_equal(result.digits[number], expected)
    # The last group has a puzzle with many guesses.
    assert result.pops[0] > 50


def test_each_answer_is_a_valid_solution_with_the_clues(normal):
    clues = random_clues(random_solutions(40, seed=5), seed=6, smallest=17, largest=40)
    result = solve(normal, clues, LIMIT)
    assert result.done.all() and not result.failed.any()
    assert is_valid_solution(result.digits).all()
    assert clues_agree(clues, result.digits).all()


def test_a_puzzle_with_no_solution_gives_no_answer(small, normal):
    result = solve(small, np.stack([grid(SMALL_NO_SOLUTION), grid(SMALL_TWO_EQUAL)]), LIMIT)
    assert result.failed.all() and not result.done.any()
    assert (result.digits == 0).all()
    assert (result.rounds > 0).all()
    # This puzzle has one solution, with the digit 1 in the cell 1. The digit 2 has no direct
    # conflict there. Thus the conflict shows only after some guesses.
    clues = grid(HARD)
    assert search(clues)[0][1] == 1
    clues[1] = 2
    solution, pushes, pops = search(clues)
    assert solution is None and pushes == pops > 0
    result = solve(normal, clues, LIMIT)
    assert result.failed.all() and (result.digits == 0).all()
    assert (result.pushes[0], result.pops[0]) == (pushes, pops)


def test_the_answer_neurons_are_silent_until_the_model_stops(small):
    model = small.model
    state = kernel.sparse_start(model, grid(SMALL_EMPTY))
    answers = []
    while True:
        new = kernel.sparse_step(model, state)
        same = np.array_equal(new.y, state.y) and np.array_equal(new.sigma, state.sigma)
        state = new
        if same:
            break
        answers.append(int((state.y[model.groups["answer"]] > 0).sum()))
    # The answer shows only in the last rounds, when the search is at rest with a full grid.
    assert answers[-1] == 16
    silent = sum(answer == 0 for answer in answers)
    assert silent > 50 and answers[silent:] == [16] * (len(answers) - silent)
    assert is_small_solution(kernel.decode(model, state.y))


def is_small_solution(digits):
    from bdh_sudoku.backtracking.circuit import units

    return all(sorted(digits[unit]) == [1, 2, 3, 4] for unit in units(2))


def test_a_run_that_is_too_long_gives_no_answer(normal):
    result = solve(normal, grid(HARD), 2000)
    assert result.rounds[0] == -1
    assert not result.done[0] and not result.failed[0]
    assert (result.digits == 0).all()


def test_the_model_has_the_properties_of_the_family(normal):
    model = normal.model
    # The weights are whole numbers on edges between two neurons. There is no other parameter.
    for weights in (model.gx_weight, model.gy_weight):
        assert weights.dtype == np.int64 and (weights != 0).all()
    assert len(np.unique(model.gs_value * model.count + model.gs_key)) == len(model.gs_value)
    assert model.drive.sum() == 1
    # The activations are sparse.
    clues = random_clues(random_solutions(8, seed=8), seed=9, smallest=20, largest=30)
    result = solve(normal, clues, LIMIT)
    assert result.x_active.max() < 0.15
    assert result.y_active.max() < 0.08


def test_the_summary_and_the_report_of_a_run(normal):
    from bdh_sudoku.backtracking import report
    from bdh_sudoku.backtracking.evaluate import evaluate, summarize

    clues = random_clues(random_solutions(6, seed=10), seed=11, smallest=30, largest=40)
    clues[0] = grid(HARD)
    # A made-up puzzle can have more than one solution. The file has the one of the search.
    solutions = np.stack([search(puzzle)[0] for puzzle in clues])
    solutions[1, 0] = solutions[1, 0] % 9 + 1  # A wrong solution in the file.
    messages = []
    arrays = evaluate(normal, clues, solutions, rounds=4000, part=4, report=messages.append)
    assert len(messages) == 2 and messages[-1].startswith("6 puzzles, 2 not solved")
    assert set(arrays) >= {"correct", "rounds", "pushes", "pops", "done", "failed"}
    # The hard puzzle does not stop in 4,000 rounds. The puzzle 1 has a different solution.
    assert arrays["correct"].tolist() == [False, False, True, True, True, True]
    assert arrays["rounds"][0] == -1 and (arrays["rounds"][1:] > 0).all()
    sources = np.array([0, 0, 1, 1, 1, 1])
    summary = summarize(normal.model, arrays, sources, ["a", "b"], 4000)
    assert summary == json.loads(json.dumps(summary))
    assert summary["all"]["puzzles"] == 6 and summary["all"]["solved"] == 4
    assert summary["all"]["no_stop"] == 1
    assert summary["sources"]["a"]["solved"] == 0 and summary["sources"]["b"]["solved"] == 4
    assert summary["model"]["neurons"] == normal.model.count
    assert sum(summary["rounds_histogram"]["counts"]) == 5
    summary["seconds"] = 60
    assert "solves 4 of 6 puzzles (66.6667%)" in report.results_text(summary)
    assert report.results_table(summary).count("\n") == 4
    assert "`cand`" in report.groups_table(normal.model)
    assert report.rounds_figure(summary)[0].get_label() == "backtracking_rounds"
    assert "% of the neurons have x > 0" in report.activity_text(summary)


def test_the_texts_of_the_notebook(small, normal):
    from bdh_sudoku.backtracking import report

    # The example of the memory: `write` fires in round 5 and `read` is active in rounds 7 to 11.
    lines = report.memory_demo().splitlines()[2:]
    table = np.array([[int(cell) for cell in line.strip("| ").split(" | ")] for line in lines])
    assert np.flatnonzero(table[:, 1]).tolist() == [4]
    assert np.flatnonzero(table[:, 2]).tolist() == [9]
    assert np.flatnonzero(table[:, 3]).tolist() == [6, 7, 8, 9, 10]
    assert table[-1, 4:].tolist() == [1, 1]
    easy = report.grid(report.EASY)
    run = report.trace(normal, easy)
    assert run["rounds"] == len(run["level"]) and (run["push"] == 0).all()
    assert run["answer"][-1] == 81 and run["cand"][-1] == 81
    assert "It makes 0 guesses" in report.search_text(normal, easy)
    assert report.stop_text(normal, run, easy).endswith("**yes**.")
    hard = report.trace(normal, grid(HARD))
    assert "`push[2]`" in report.push_table(hard) and "`pop[3]`" in report.pop_table(hard)
    assert report.search_figure(hard)[0].get_label() == "backtracking_search"
    text = report.checks_text(small, normal, np.stack([easy]), rounds=50)
    assert text.count("**yes**") == 3 and "**no**" not in text
