"""Tests of the backtracking model.

The tests compare three forms of the round: with matrices, on lists of edges and in C. They also
compare the model with a normal program that does the same search.
"""

import dataclasses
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

# A limit of rounds for the runs of the tests. With it, an error in the model that makes a run
# endless fails a test and does not block it.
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


def model_events(fast, clues, rounds):
    """Return the guesses of the model and the guesses that it takes back, in their order.

    The form is the form of the list `events` of `search`. A guess is a round in which a
    `decide` neuron fires. The model takes a guess back when an `undecide` neuron fires.
    """
    model = fast.model
    numbers = [model.groups[name].ravel() for name in ("decide", "undecide")]
    y, _ = fast.record(first_states(model, clues)[0], rounds, np.concatenate(numbers))
    events = []
    for _, neuron in zip(*np.nonzero(y), strict=True):
        kind = "guess" if neuron < len(numbers[0]) else "back"
        events.append((kind, *divmod(int(neuron) % len(numbers[0]), model.side)))
    return events


def reference_wiped(model, clues):
    """Run the reference round and set each y to 0 at each rest. Return the rounds and the y.

    This is the rule of the argument `wipe` of `FastKernel.run`: each time `quiet` starts to
    have an output, each y becomes 0, but not two times in a row.
    """
    state = kernel.sparse_start(model, clues)
    quiet = model.groups["quiet"]
    was_active, starts = False, 0
    for rounds in range(1, 20000):
        new = kernel.sparse_step(model, state)
        if np.array_equal(new.y, state.y) and np.array_equal(new.sigma, state.sigma):
            return rounds, new.y
        is_active = bool(new.y[quiet] > 0)
        if is_active and not was_active:
            starts += 1
            if starts % 2:
                new.y[:] = 0
                is_active = False
        was_active, state = is_active, new
    raise AssertionError("The run did not stop.")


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
    # A matrix gives edges only for its entries that are not 0.
    builder = Builder(2)
    a, b = builder.neurons("a", 2), builder.neurons("b", 3)
    builder.excite_matrix(a, b, [[0, 2, 0], [-1, 0, 0]])
    assert [len(part) for part in builder._gx[0]] == [2]
    model = builder.model(a[0])
    assert list(zip(model.gx_target, model.gx_source, model.gx_weight, strict=True)) == [
        (0, 3, 2),
        (1, 2, -1),
    ]
    with pytest.raises(ValueError, match="matrix"):
        builder.excite_matrix(a, b, np.ones((3, 2)))


@pytest.mark.parametrize("puzzle", [SMALL_EMPTY, SMALL_EASY, SMALL_NO_SOLUTION])
def test_the_round_with_matrices_and_the_round_on_edges_agree(small, puzzle):
    model = small.model
    matrices = kernel.dense_matrices(model)
    state = kernel.sparse_start(model, grid(puzzle))
    y = torch.as_tensor(state.y)
    sigma = torch.zeros(model.count, model.count, dtype=torch.float64)
    for rounds in range(1, 2001):
        new = kernel.sparse_step(model, state)
        x, y, sigma = kernel.dense_step(matrices, y, sigma)
        assert np.array_equal(x.numpy(), new.x)
        assert np.array_equal(y.numpy(), new.y)
        assert np.array_equal(sigma[model.gs_value, model.gs_key].numpy(), new.sigma)
        # The Hebbian rule changes only the synapses of the graph gs.
        assert sigma.sum() == new.sigma.sum()
        if np.array_equal(new.y, state.y) and np.array_equal(new.sigma, state.sigma):
            break
        state = new
    else:
        raise AssertionError("The run did not stop.")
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
    # A first y that is not 0 counts as 1, in C and in the reference.
    sums = normal.checksums(line * 2, 30)
    assert np.array_equal(sums, reference_checksums(normal, line * 2, 30))
    assert np.array_equal(sums, normal.checksums(line, 30))
    # A checksum can miss a difference. Thus one small run compares each y of each round.
    model = small.model
    state = kernel.sparse_start(model, grid(SMALL_EMPTY))
    rounds = int(small.run(first_states(model, grid(SMALL_EMPTY)), LIMIT).rounds[0])
    y, counts = small.record(state.y, rounds, np.arange(model.count), [model.groups["cand"]])
    for number in range(rounds):
        state = kernel.sparse_step(model, state)
        assert np.array_equal(y[number], state.y)
        assert counts[number, 0] == (state.y[model.groups["cand"]] > 0).sum()


def test_the_checksum_sees_two_outputs_that_change_places(small):
    # With the multipliers 1, 2, 3 and so on, a checksum would not change if two digits change
    # places between two cells: the sum of the numbers of the active neurons stays the same. The
    # multipliers of the checksum are mixed numbers, thus such a change gives a different sum.
    from bdh_sudoku.backtracking.fast import _mix

    mix = _mix(small.model.count)
    assert len(np.unique(mix)) == len(mix)
    cand = small.model.groups["cand"]
    with np.errstate(over="ignore"):
        assert mix[cand[0, 0]] + mix[cand[1, 1]] != mix[cand[0, 1]] + mix[cand[1, 0]]


def test_the_numbers_of_a_run_count_each_round(small):
    # The run of this puzzle stops in the round `rounds`. This round counts too.
    model = small.model
    first = first_states(model, grid(SMALL_EASY))
    done = model.groups["done"]
    runs = small.run(first, LIMIT, watch=[done])
    rounds = int(runs.rounds[0])
    y, counts = small.record(first[0], rounds, [done], [np.arange(model.count)])
    assert runs.watched[0, 0] == (y[:, 0] > 0).sum() > 0
    assert runs.y_active[0] == counts[:, 0].sum()
    assert runs.y_peak[0] == counts[:, 0].max()
    assert runs.x_peak[0] >= runs.y_peak[0] and runs.wipes[0] == 0


def test_the_c_kernel_refuses_wrong_inputs(small, normal):
    first = first_states(small.model, grid(SMALL_EASY))
    with pytest.raises(ValueError, match="first y"):
        small.run(first_states(normal.model, grid(HARD)), LIMIT)
    with pytest.raises(ValueError, match="first y"):
        small.checksums(first, 5)
    for bad in ([small.model.count], [-1]):
        with pytest.raises(ValueError, match="neuron number"):
            small.run(first, LIMIT, watch=bad)
        with pytest.raises(ValueError, match="neuron number"):
            small.record(first[0], 5, bad)
    with pytest.raises(ValueError, match="limit"):
        small.run(first, 0)
    for bad in (np.full(16, 5), np.full(16, -1), np.zeros(15, dtype=int)):
        with pytest.raises(ValueError, match="clue|cells"):
            solve(small, bad, LIMIT)
    with pytest.raises(ValueError, match="clue"):
        kernel.encode(small.model, np.full(16, -1))
    with pytest.raises(ValueError, match="clue"):
        search(np.full(16, -1), 2)
    # A run with no puzzle gives arrays with no line.
    result = solve(small, np.zeros((0, 16), dtype=np.uint8), LIMIT)
    assert result.digits.shape == (0, 16) and result.rounds.shape == (0,)


def tiny_model(weight=1, drive=None):
    """Return a model with a bias, a start neuron and one neuron that excites itself."""
    builder = Builder(1)
    bias, start, loop = (builder.neurons(name) for name in ("bias", "start", "loop"))
    builder.synapses(start, bias)
    builder.gate([bias, loop], start)
    builder.excite(loop, bias)
    builder.excite(loop, loop, weight)
    model = builder.model(bias)
    if drive is not None:
        model.drive[:] = drive
    return model


def test_the_c_kernel_refuses_a_model_that_it_cannot_run():
    with pytest.raises(ValueError, match="32 bits"):
        FastKernel(tiny_model(weight=2**31))
    for drive in ([-1, 0, 1], [1, 1, 0], [2, 0, 0], [0, 0, 0]):
        with pytest.raises(ValueError, match="constant input"):
            FastKernel(tiny_model(drive=drive))
    # A constant input with a wrong size could give C a bias neuron that is not in the model.
    model = tiny_model()
    for drive in ([0, 0, 0, 1], [1, 0], [[1, 0, 0]]):
        wrong = dataclasses.replace(model, drive=np.array(drive))
        with pytest.raises(ValueError, match="one number for each neuron"):
            FastKernel(wrong)
    # The weights must be whole numbers that fit into 32 bits. A weight with a fraction would
    # lose it in C, and the most negative 64-bit number would become 0.
    edges = len(model.gx_weight)
    for weight in (2.5, -(2**63), -(2**31) - 1, 2**31):
        wrong = dataclasses.replace(model, gx_weight=np.full(edges, weight))
        with pytest.raises(ValueError, match="whole numbers|32 bits"):
            FastKernel(wrong)
    for weight in (-(2**31), 2**31 - 1):
        FastKernel(dataclasses.replace(model, gx_weight=np.full(edges, weight)))
    with pytest.raises(ValueError, match="whole numbers"):
        FastKernel(dataclasses.replace(model, gx_source=model.gx_source.astype(float)))
    # The lists of the C kernel have counters with 32 bits.
    with pytest.raises(ValueError, match="neurons"):
        FastKernel(dataclasses.replace(model, count=2**30))


def test_the_c_kernel_reports_an_overflow():
    # The output of the neuron `loop` is 1 and two times its last output. After 63 rounds, it
    # does not fit into 64 bits.
    model = tiny_model(weight=2)
    fast = FastKernel(model)
    first = np.zeros((1, model.count), dtype=np.uint8)
    first[0, model.groups["start"]] = 1
    loop = model.groups["loop"]
    y, _ = fast.record(first[0], 20, [loop])
    assert y[-1, 0] == 2**18 - 1
    with pytest.raises(OverflowError):
        fast.run(first, 200)
    with pytest.raises(OverflowError):
        fast.checksums(first[0], 200)


def test_the_model_does_the_search_of_the_program(small, normal):
    for fast, order, puzzles in (
        (small, 2, small_puzzles(200, seed=2)),
        (normal, 3, random_clues(random_solutions(12, seed=3), seed=4, smallest=20, largest=28)),
        (normal, 3, np.stack([grid(HARD), np.zeros(81, dtype=np.uint8)])),
    ):
        result = solve(fast, puzzles, LIMIT)
        assert (result.rounds > 0).all()
        for number, puzzle in enumerate(puzzles):
            events = []
            solution, pushes, pops = search(puzzle, order, events)
            assert (result.pushes[number], result.pops[number]) == (pushes, pops)
            # The model guesses the same digits in the same cells, in the same order.
            assert model_events(fast, puzzle, int(result.rounds[number])) == events
            assert result.done[number] == (solution is not None)
            assert result.failed[number] == (solution is None)
            expected = np.zeros_like(puzzle) if solution is None else solution
            assert np.array_equal(result.digits[number], expected)
    # The last group has a puzzle with many guesses.
    assert result.pops[0] > 50


def test_the_synapses_alone_hold_the_state_of_the_search(small, normal):
    # With `wipe`, the run sets the y of all neurons to 0 at each rest of the search. Then only
    # the synapses are left. The model goes on and gives the same result.
    hard = grid(HARD)
    no_solution = hard.copy()
    no_solution[1] = 2
    for fast, puzzles in (
        (small, small_puzzles(200, seed=12)),
        (normal, np.stack([hard, no_solution, np.zeros(81, dtype=np.uint8)])),
    ):
        plain = solve(fast, puzzles, LIMIT)
        wiped = solve(fast, puzzles, LIMIT, wipe=True)
        assert (wiped.rounds > 0).all() and (plain.wipes == 0).all()
        for name in ("digits", "done", "failed", "pushes", "pops"):
            assert np.array_equal(getattr(plain, name), getattr(wiped, name))
        # There is one rest before each guess, before each guess taken back and at the end.
        assert np.array_equal(wiped.wipes, plain.pushes + plain.pops + 1)
        assert (wiped.rounds > plain.rounds).all()
    assert plain.pops[0] > 50 and plain.failed[1]
    # The C kernel sets the y to 0 in the same way as the reference round.
    for puzzle in small_puzzles(5, seed=13):
        rounds, y = reference_wiped(small.model, puzzle)
        result = solve(small, puzzle, LIMIT, wipe=True)
        assert result.rounds[0] == rounds
        assert np.array_equal(result.digits[0], kernel.decode(small.model, y))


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
    for _ in range(2000):
        new = kernel.sparse_step(model, state)
        same = np.array_equal(new.y, state.y) and np.array_equal(new.sigma, state.sigma)
        state = new
        if same:
            break
        answers.append(int((state.y[model.groups["answer"]] > 0).sum()))
    else:
        raise AssertionError("The run did not stop.")
    # The answer shows only in the last rounds, when the search is at rest with a full grid.
    assert answers[-1] == 16
    silent = sum(answer == 0 for answer in answers)
    assert silent > 50 and answers[silent:] == [16] * (len(answers) - silent)
    assert is_small_solution(kernel.decode(model, state.y))


def is_small_solution(digits):
    from bdh_sudoku.backtracking.circuit import units

    return all(sorted(digits[unit]) == [1, 2, 3, 4] for unit in units(2))


def test_a_run_that_the_limit_ends_is_not_solved(normal):
    from bdh_sudoku.backtracking.evaluate import evaluate

    result = solve(normal, grid(HARD), 2000)
    assert result.rounds[0] == -1
    assert not result.done[0] and not result.failed[0]
    assert (result.digits == 0).all()
    # With no limit, the run goes on until a round changes nothing.
    full = solve(normal, grid(HARD))
    stop = int(full.rounds[0])
    assert stop > 2000 and full.done[0]
    # One round before the stop, the answer is there already. But the run did not stop, thus
    # the puzzle does not count as solved.
    early = solve(normal, grid(HARD), stop - 1)
    assert early.rounds[0] == -1 and np.array_equal(early.digits, full.digits)
    for limit, correct in ((stop - 1, False), (stop, True)):
        arrays = evaluate(normal, grid(HARD)[None], full.digits, limit, report=lambda _: None)
        assert arrays["correct"].tolist() == [correct]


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
    # The largest shares in one round.
    assert result.x_active.max() < result.x_peak.max() < 0.3
    assert result.y_active.max() < result.y_peak.max() < 0.15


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
    # A source with no puzzle is not in the summary.
    summary = summarize(normal.model, arrays, sources, ["a", "b", "c"], 4000)
    assert list(summary["sources"]) == ["a", "b"]
    # If no run of a set stops before the limit, the set has no numbers of rounds.
    arrays = evaluate(normal, clues[:1], solutions[:1], rounds=4000, report=messages.append)
    summary = summarize(normal.model, arrays, sources[:1], ["a", "b"], 4000)
    assert summary["all"]["no_stop"] == 1 and summary["all"]["rounds"] is None
    assert summary["all"]["no_guess"] == 0 and sum(summary["rounds_histogram"]["counts"]) == 0
    summary["seconds"] = 60
    assert "1 runs did not stop" in report.results_text(summary)
    assert report.results_table(summary).splitlines()[-1].endswith("| - | - | - | - | - |")
    # A long run is in the histogram too.
    arrays = {name: values.copy() for name, values in arrays.items()}
    arrays["rounds"][0] = 30_000_000
    histogram = summarize(normal.model, arrays, sources[:1], ["a"], 10**8)["rounds_histogram"]
    assert sum(histogram["counts"]) == 1 and histogram["edges"][-1] >= 30_000_000
    # A run with no puzzle has a summary too.
    arrays = evaluate(normal, clues[:0], solutions[:0], rounds=4000, report=messages.append)
    summary = summarize(normal.model, arrays, sources[:0], ["a"], 4000)
    assert summary["all"]["puzzles"] == 0 and summary["sources"] == {}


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
    no_solution = grid(HARD)
    no_solution[1] = 2
    text = report.checks_text(small, normal, np.stack([easy, no_solution]), rounds=50)
    assert text.count("**yes**") == 3 and "**no**" not in text
    # The texts for a puzzle with no solution.
    assert "`failed` is active" in report.search_text(normal, no_solution)
    text = report.stop_text(normal, report.trace(normal, no_solution), no_solution)
    assert "`failed`" in text and "silent in each round" in text and text.endswith("**yes**.")
    text = report.resume_text(normal, easy)
    assert "to 0 at each rest: 1 times" in text and text.endswith("**yes**.")
    # A trace is not for a very long run.
    with pytest.raises(ValueError, match="trace"):
        report.trace(normal, report.grid(report.LONG))
