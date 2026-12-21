"""Tests of the model for formulas with a learned guess (`sat.build` with `guess`).

The tests compare the model with the plain search that has the same rule for its guess
(`sat_costed.search` with a `sat_marked.Marked`): the same guesses and the same guesses
taken back, in the same order. They also read the neurons of the guess at each rest of a
search and compare them with what the score says for the state.
"""

import numpy as np
import pytest
import torch
from test_sat import CHAIN, LIMIT, NO_SOLUTION, ONE_BACK, some_formulas

from bdh_sudoku.backtracking import kernel, sat, sat_costed, sat_marked
from bdh_sudoku.backtracking.fast import FastKernel, reference_checksums

# The groups of neurons that only a model with a learned guess has, and the group that
# only a model with none has.
NEW = ("seen_size", "size_key", "there", "short", "near", "mark", "above", "below")
NEW += ("absent", "best", "over", "guess")
OLD = ("pick",)


def made_up(seed=0, marks=4, levels=(-6, -2, 0, 3, 9)):
    """Return a score with random small whole numbers: no training made it."""
    rng = np.random.default_rng(seed)
    return sat_marked.Marked(
        rng.integers(-3, 4, size=(marks, 6)), rng.integers(-2, 6, size=marks),
        rng.integers(-5, 6, size=marks), np.array(levels),
    )


@pytest.fixture(scope="module")
def small():
    """A model for 6 variables and 30 clauses with a made-up score, and the score."""
    score = made_up()
    return FastKernel(sat.build(6, 30, guess=score)), score


def plain(formula, variables, score):
    """Return the run, the events and the states of the guesses of the plain search."""
    events, states = [], []
    table = sat_costed.table_of(formula, variables)
    run = sat_costed.search(table, score, None, 10**6, seen=states, events=events)
    return run, events, states


def test_the_model_makes_the_guesses_of_the_plain_search():
    solvable = unsolvable = other = 0
    most_backs = 0
    sizes = ((1, 3, 30, 0), (2, 8, 100, 1), (4, 20, 200, 2), (8, 40, 200, 3), (12, 60, 80, 4))
    for variables, clauses, count, seed in sizes:
        score = made_up(seed, marks=2 + seed, levels=np.arange(-8, 12, 2 + seed))
        fast = FastKernel(sat.build(variables, clauses, guess=score))
        formulas = some_formulas(variables, clauses, count, seed=variables)
        result = sat.solve(fast, formulas, LIMIT)
        wiped = sat.solve(fast, formulas, LIMIT, wipe=True)
        assert (result.rounds > 0).all() and (wiped.rounds > result.rounds).all()
        for number, formula in enumerate(formulas):
            run, events, _ = plain(formula, variables, score)
            rounds = int(result.rounds[number])
            # The same guesses, and the same guesses taken back, in the same order. The
            # number of an event is the literal of the guess.
            assert sat.model_events(fast, formula, rounds) == events
            assert result.guesses[number] == run.guesses == wiped.guesses[number]
            assert result.backs[number] == run.backs == wiped.backs[number]
            # The same answer, also if each rest sets the outputs of the neurons to 0.
            for mine in (result, wiped):
                if run.values is None:
                    assert sat.end_of(mine, number) == "no solution"
                    assert not mine.values[number].any()
                else:
                    assert sat.end_of(mine, number) == "solution"
                    assert tuple(mine.values[number].tolist()) == run.values
                    assert sat.satisfied(formula, mine.values[number].tolist())
            if number % 10 == 0:
                rounds = int(wiped.rounds[number])
                assert sat.model_events(fast, formula, rounds, wipe=True) == events
            # The guesses are not those of the model with no score: the first variable
            # with no value is true.
            first = []
            sat.dpll(formula, variables, first)
            other += [(kind, 2 * variable) for kind, variable in first] != events
            solvable += run.values is not None
            unsolvable += run.values is None
            most_backs = max(most_backs, run.backs)
    # The test is not empty: formulas with and with no solution, searches that take many
    # guesses back, and searches with other guesses than those of the first rule.
    assert solvable > 300 and unsolvable > 300 and most_backs > 10 and other > 300


def test_a_score_with_one_class_gives_the_search_of_the_model_with_no_score():
    """With no level, each literal is in one class: the guess is the first literal of the
    first variable with no value, which makes the variable true."""
    none = sat_marked.Marked(np.zeros((0, 6)), np.zeros(0), np.zeros(0), np.zeros(0))
    learned = FastKernel(sat.build(6, 30, guess=none))
    present = FastKernel(sat.build(6, 30))
    formulas = some_formulas(6, 30, 100, seed=7)
    mine, base = sat.solve(learned, formulas, LIMIT), sat.solve(present, formulas, LIMIT)
    for name in ("values", "done", "failed", "guesses", "backs"):
        assert np.array_equal(getattr(mine, name), getattr(base, name))
    assert base.guesses.sum() > 300 and base.backs.sum() > 100
    for number, formula in enumerate(formulas[::5]):
        events = []
        sat.dpll(formula, 6, events)
        rounds = int(mine.rounds[5 * number])
        literals = [(kind, 2 * variable) for kind, variable in events]
        assert sat.model_events(learned, formula, rounds) == literals
    # The search of the learned guess waits longer for a rest.
    assert (mine.rounds >= base.rounds).all() and mine.rounds.sum() > base.rounds.sum()


def test_the_neurons_of_the_guess_at_a_rest(small):
    """In each round of a rest, the neurons of the guess have what the score says for the
    state: the counts, the marks, the classes and the guess."""
    fast, score = small
    groups = fast.model.groups
    names = ("quiet", "alive", "near", "mark", "above", "below", "absent", "best", "over")
    names += ("guess", "can_branch", "sound")
    numbers = np.concatenate([np.ravel(groups[name]) for name in names])
    bounds = np.cumsum([0] + [groups[name].size for name in names])
    levels = score.levels
    rests = conflicts = large = ends = 0
    for formula in [CHAIN, ONE_BACK, NO_SOLUTION, *some_formulas(6, 30, 30, seed=43)]:
        rounds = int(sat.solve(fast, [formula], LIMIT).rounds[0])
        y, _ = fast.record(sat.tokens_of(formula, 6), rounds, numbers)
        part = {
            name: y[:, start:stop].reshape(rounds, *groups[name].shape)
            for name, start, stop in zip(names, bounds[:-1], bounds[1:], strict=True)
        }
        spread, chosen = part["above"] - part["below"], part["best"] - part["over"]
        # In each round, also in one with no rest, these numbers are 0 or 1, and one
        # literal at most is the guess: the control of the search adds them up.
        for table in (spread, chosen, part["absent"], part["guess"], part["can_branch"]):
            assert ((table == 0) | (table == 1)).all()
        assert (part["guess"].sum(axis=1) <= 1).all()
        # `best` alone is more than 1 in some rounds.
        large += int((part["best"] > 1).any())
        table = sat_costed.table_of(formula, 6)
        for number in np.flatnonzero(part["quiet"]):
            false = part["alive"][number] == 0
            free = np.repeat(sat_costed.free_of(false), 2)
            read = sat_costed.reads(false, table)
            # The three counts of a literal of a variable with no value.
            assert np.array_equal(part["near"][number], np.where(free, read[:, :3].T, 0))
            marks = np.maximum(score.marks @ read.T + score.bias[:, None], 0)
            assert np.array_equal(part["mark"][number], np.where(free, marks, 0))
            # The number of a literal against each level, and its class.
            under = (score.numbers(read)[None, :] <= levels[:, None]) & free
            assert np.array_equal(spread[number], under)
            assert np.array_equal(part["absent"][number], ~under.any(axis=1))
            classes = np.where(free, score.classes(read), len(levels) + 1)
            assert np.array_equal(chosen[number], free & (classes == classes.min()))
            # The guess is that of the score in a plain search.
            guess = np.zeros(12, dtype=np.int64)
            if free.any():
                guess[score(false, table, None)] = 1
            assert np.array_equal(part["guess"][number], guess)
            assert part["can_branch"][number] == free.any()
            rests += 1
            conflicts += int(not part["sound"][number])
            ends += int(not free.any())
    # The test is not empty: rests with a conflict, rests with a value for each variable,
    # and rounds in which `best` needs `over`.
    assert rests > 600 and conflicts > 100 and ends > 100 and large > 20, (
        rests, conflicts, ends, large
    )


def waits_of(fast, score, formulas):
    """Return five numbers of the runs of these formulas with 6 variables: the rests, the
    rests at which `can_branch` is not what the state says, the runs in which `done` is
    active before the last three rounds, the most rounds from a write or a pulse of the
    control (`begin`, `push[0]`, `pop[0]`) to the next write, and the fewest rounds from
    the last of them to a rest."""
    groups = fast.model.groups
    names = ("quiet", "can_branch", "alive", "false", "begin", "push", "pop", "done")
    numbers = np.concatenate([np.ravel(groups[name]) for name in names])
    bounds = np.cumsum([0] + [groups[name].size for name in names])
    rests = unsettled = early = longest = 0
    shortest = LIMIT
    for formula in formulas:
        rounds = int(sat.solve(fast, [formula], LIMIT).rounds[0])
        y, _ = fast.record(sat.tokens_of(formula, 6), rounds, numbers)
        part = {
            name: y[:, start:stop]
            for name, start, stop in zip(names, bounds[:-1], bounds[1:], strict=True)
        }
        wrote = (part["false"] > 0).any(axis=1)
        pulses = [part["begin"][:, 0], part["push"][:, 0], part["pop"][:, 0]]
        active = np.flatnonzero(wrote | (np.stack(pulses) > 0).any(axis=0))
        for number in np.flatnonzero(wrote):
            longest = max(longest, number - active[active < number][-1])
        for number in np.flatnonzero(part["quiet"][:, 0]):
            free = sat_costed.free_of(part["alive"][number] == 0)
            unsettled += int(part["can_branch"][number, 0] != free.any())
            shortest = min(shortest, number - active[active < number][-1])
            rests += 1
        early += int(part["done"][:-3].any())
    return rests, unsettled, early, int(longest), int(shortest)


def test_the_wait_for_a_guess(small, monkeypatch):
    """The parts of the argument for `sat.GUESS_WINDOW`, for the runs of this test: a
    write comes 5 rounds or fewer after a write or a pulse of the control, and a rest 10
    rounds or more after the last of them. With a window that is 1 shorter, the control
    reads a `can_branch` that is not settled at some rests, and `done` is active in the
    middle of a search."""
    fast, score = small
    formulas = [CHAIN, ONE_BACK, NO_SOLUTION]
    formulas += some_formulas(6, 30, 60, seed=5) + some_formulas(6, 30, 30, seed=43)
    # The text of `experiments/formula_marks` has this number.
    assert len(formulas) == 183
    rests, unsettled, early, longest, shortest = waits_of(fast, score, formulas)
    assert rests > 1300 and (unsettled, early) == (0, 0) and (longest, shortest) == (5, 10)
    monkeypatch.setattr(sat, "GUESS_WINDOW", 7)
    shorter = FastKernel(sat.build(6, 30, guess=score))
    assert shorter.model.groups["activity"].shape == (7,)
    rests, unsettled, early, longest, shortest = waits_of(shorter, score, formulas)
    assert rests > 1300 and unsettled > 3 and early > 0 and (longest, shortest) == (5, 9)
    # The runs of these formulas end as the plain searches all the same: the test shows a
    # number that the control reads too early, and no run that it makes wrong.
    pairs = [(formula, 6) for formula in formulas]
    counts = sat_marked.agreement(shorter, score, pairs, max_rounds=LIMIT)
    assert counts["same_guesses"] == counts["same_answer"] == counts["stopped"] == len(pairs)


def test_the_end_neurons_of_a_model_with_a_guess_are_silent_before_the_end(small):
    """`done`, `failed` and the answer have an output only at the end of a run, as in the
    model with no score: a guess that is not settled at a rest would end a run too early."""
    fast, score = small
    groups = fast.model.groups
    watched = np.concatenate([[groups["done"], groups["failed"]], groups["answer"]])
    formulas = [[], CHAIN, ONE_BACK, NO_SOLUTION, [[]], *some_formulas(6, 30, 60, seed=41)]
    failures = 0
    for formula in formulas:
        rounds = int(sat.solve(fast, [formula], LIMIT).rounds[0])
        y, _ = fast.record(sat.tokens_of(formula, 6), rounds, watched)
        end = 0 if plain(formula, 6, score)[0].values is not None else 1
        failures += end
        assert not y[:, 1 - end].any()
        assert np.flatnonzero(y[:, end]).tolist() == list(range(rounds - 3 + end, rounds))
        if end:
            assert not y[:, 2:].any()
        else:
            assert not y[: rounds - 2, 2:].any() and y[rounds - 2, 2:].sum() == 6
    assert 20 < failures < 100


def test_the_neurons_of_a_model_with_a_guess():
    score = made_up(1, marks=3, levels=(-4, 1, 5, 6))
    model = sat.build(5, 12, guess=score)
    groups = model.groups
    shapes = {
        "seen_size": (3, 10), "size_key": (3, 12), "there": (12,), "short": (2, 12),
        "near": (3, 10), "mark": (3, 10), "above": (4, 10), "below": (4, 10), "absent": (4,),
        "best": (10,), "over": (10,), "guess": (10,), "decide": (10,), "undecide": (10,),
        "free": (5,), "activity": (sat.GUESS_WINDOW,),
    }
    assert set(shapes) >= set(NEW) and not set(OLD) & set(groups)
    for name, shape in shapes.items():
        assert groups[name].shape == shape, name
    assert sat.sizes(model) == (5, 12)
    # The model with no score has none of these neurons, and its own window.
    present = sat.build(5, 12)
    assert not set(NEW) & set(present.groups) and set(OLD) <= set(present.groups)
    assert set(groups) - set(NEW) == set(present.groups) - set(OLD)
    assert present.groups["activity"].shape == (sat.WINDOW,) and sat.GUESS_WINDOW == 8
    assert present.groups["decide"].shape == (5,)
    # Each group of the two models has a role.
    assert set(groups) | set(present.groups) <= set(sat.ROLES)
    # The weights of the score are edges of gx: a mark reads the three counts of its
    # literal and the three of the opposite, and `free` of its variable gives its bias.
    gx = np.zeros((model.count, model.count), dtype=np.int64)
    gx[model.gx_target, model.gx_source] = model.gx_weight
    literals, opposite = np.arange(10), np.arange(10) ^ 1
    for number in range(3):
        mark = groups["mark"][number]
        for size in range(3):
            near = groups["near"][size]
            assert gx[mark, near[literals]].tolist() == [score.marks[number, size]] * 10
            assert gx[mark, near[opposite]].tolist() == [score.marks[number, 3 + size]] * 10
        assert gx[mark, groups["free"][literals // 2]].tolist() == [score.bias[number]] * 10
        # The number of a literal is a sum of its marks: `above` and `below` have it with
        # a minus, and the level from `free`.
        for level in range(4):
            for name, more in (("above", 1), ("below", 0)):
                neurons = groups[name][level]
                assert gx[neurons, mark].tolist() == [-score.out[number]] * 10
                wanted = [score.levels[level] + more] * 10
                assert gx[neurons, groups["free"][literals // 2]].tolist() == wanted
    edges = int((gx[groups["mark"].ravel()] != 0).sum())
    assert edges == 10 * int((score.marks != 0).sum() + (score.bias != 0).sum())
    # The guess is the first literal of `best` less `over`: with `best` alone, a sum of the
    # control of the search could be more than 1.
    first = np.eye(10, dtype=np.int64) - np.tri(10, k=-1, dtype=np.int64)
    assert np.array_equal(gx[np.ix_(groups["guess"], groups["best"])], first)
    assert np.array_equal(gx[np.ix_(groups["guess"], groups["over"])], -first)
    assert int((gx[groups["guess"]] != 0).sum()) == 2 * 55
    # `best` and `over` have the same inputs, and `over` has 1 less from the bias.
    same = gx[groups["best"]] == gx[groups["over"]]
    assert np.array_equal(np.flatnonzero(~same.all(axis=0)), [int(groups["bias"])])
    assert (gx[groups["best"], groups["bias"]] == -4).all()
    assert (gx[groups["over"], groups["bias"]] == -5).all()
    assert (gx[np.ix_(groups["best"], groups["absent"])] == 1).all()
    # The weights know no formula. A key of a size has the same edges for each clause, and
    # the formula is in the synapses: one for each pair of a literal and a clause, for
    # each of the three sizes, and none between two sizes.
    pairs = set(zip(model.gs_value.tolist(), model.gs_key.tolist(), strict=True))
    values, keys = groups["seen_size"], groups["size_key"]
    for size in range(3):
        for other in range(3):
            there = [(int(v), int(k)) in pairs for v in values[size] for k in keys[other]]
            assert all(there) if size == other else not any(there)
    by_clause = np.concatenate([np.ravel(groups[n]) for n in ("size_key", "there", "short")])
    by_literal = np.concatenate(
        [np.ravel(groups[n]) for n in NEW if n not in ("size_key", "there", "short", "absent")]
    )
    gy = np.zeros((model.count, model.count), dtype=np.int64)
    gy[model.gy_target, model.gy_value] = model.gy_weight
    for weights in (gx, gy):
        assert not weights[np.ix_(by_clause, by_literal)].any()
        assert not weights[np.ix_(by_literal, by_clause)].any()


def test_the_three_forms_of_the_round_agree_for_a_model_with_a_guess(small):
    """The C kernel, the round with a list of synapses, and the round with matrices of
    floats: the same numbers in each round."""
    fast, _ = small
    model = fast.model
    matrices = kernel.dense_matrices(model)
    for formula in (ONE_BACK, NO_SOLUTION, [[1, -2, 3], [], [4]], [[-2, -2], [2, 5, -6]]):
        tokens = sat.tokens_of(formula, 6)
        rounds = int(sat.solve(fast, [formula], LIMIT).rounds[0])
        assert rounds > 20
        assert np.array_equal(
            fast.checksums(tokens, rounds), reference_checksums(fast, tokens, rounds)
        )
        outputs, _ = fast.record(tokens, rounds, np.arange(model.count))
        state = kernel.sparse_start(model, tokens)
        y = torch.zeros(model.count, dtype=torch.float64)
        sigma = torch.zeros(model.count, model.count, dtype=torch.float64)
        for number in range(rounds):
            new = kernel.sparse_step(model, state)
            token = (tokens[number], 0) if number < len(tokens) else None
            x, y, sigma = kernel.dense_step(matrices, y, sigma, token)
            assert np.array_equal(x.numpy(), new.x) and np.array_equal(y.numpy(), new.y)
            assert np.array_equal(sigma.numpy()[model.gs_value, model.gs_key], new.sigma)
            assert np.array_equal(outputs[number], new.y)
            assert kernel.stopped(state, new) == (number == rounds - 1)
            state = new


def test_the_events_of_a_model_with_a_guess(small):
    """An event has the literal of a guess: the model has a `decide` neuron for each."""
    fast, score = small
    groups = fast.model.groups
    # A formula whose search guesses a variable and an opposite, and takes guesses back.
    formula = some_formulas(6, 30, 20, seed=9)[5]
    _, events, _ = plain(formula, 6, score)
    assert events[:4] == [("guess", 0), ("guess", 2), ("guess", 5), ("back", 5)]
    rounds = int(sat.solve(fast, [formula], LIMIT).rounds[0])
    numbers = np.concatenate([groups["decide"], groups["undecide"]])
    y, _ = fast.record(sat.tokens_of(formula, 6), rounds, numbers)
    assert y.shape == (rounds, 24) and len(events) > 4
    assert sat.read_events(fast.model, y) == events == sat.model_events(fast, formula, rounds)
    assert {literal % 2 for _, literal in events} == {0, 1}
    with pytest.raises(ValueError, match="The outputs must have 24 neurons in each round."):
        sat.read_events(fast.model, y[:, :12])


def test_the_comparison_of_the_model_with_the_plain_search(small):
    fast, score = small
    formulas = [(formula, 6) for formula in some_formulas(6, 30, 30, seed=5)]
    counts = sat_marked.agreement(fast, score, formulas, max_rounds=LIMIT)
    runs = sat_costed.searches(formulas, score)
    result = sat.solve(fast, [formula for formula, _ in formulas], LIMIT)
    solvable = sum(run.values is not None for run in runs)
    most = score.most(sat_marked.most_read(formulas), 12)
    assert counts == {
        "formulas": 60, "most": most, "solvable": solvable, "stopped": 60, "same_answer": 60,
        "satisfied": solvable, "same_counts": 60, "events": 60, "same_guesses": 60,
        "guesses": sum(run.guesses for run in runs), "backs": sum(run.backs for run in runs),
        "rounds": int(result.rounds.sum()), "rounds_max": int(result.rounds.max()),
        "max_sigma": int(result.max_sigma.max()),
        "x_active": round(float(result.x_active.mean()), 4),
        "y_active": round(float(result.y_active.mean()), 4),
    }
    assert (solvable, counts["backs"]) == (48, 50) and 1000 < most < 10**6
    # The runs of the plain search can come from the caller, and the guesses of the first
    # formulas only are compared one by one.
    again = sat_marked.agreement(fast, score, formulas, runs, 7, LIMIT, threads=2)
    assert again == counts | {"events": 7, "same_guesses": 7}
    # A run of the plain search with other values, with another number of guesses, or
    # with no answer where the model has one, is counted.
    yes = next(number for number, run in enumerate(runs) if run.values is not None)
    no = next(number for number, run in enumerate(runs) if run.values is None)
    run = runs[yes]
    for other, lost in (
        (sat_costed.Run(run.guesses, run.backs, (not run.values[0], *run.values[1:]), False),
         {"same_answer": 59}),
        (sat_costed.Run(run.guesses + 1, run.backs, run.values, False), {"same_counts": 59}),
        (sat_costed.Run(run.guesses, run.backs + 1, run.values, False), {"same_counts": 59}),
        (sat_costed.Run(run.guesses, run.backs, None, False),
         {"same_answer": 59, "solvable": solvable - 1}),
    ):
        changed = [*runs[:yes], other, *runs[yes + 1 :]]
        assert sat_marked.agreement(fast, score, formulas, changed, 0, LIMIT) == (
            counts | {"events": 0, "same_guesses": 0} | lost
        )
    # A plain search that its limit ended is half a search: it counts for no agreement,
    # also if it made as many guesses as the model.
    capped = sat_costed.Run(runs[no].guesses, runs[no].backs, None, True)
    changed = [*runs[:no], capped, *runs[no + 1 :]]
    assert sat_marked.agreement(fast, score, formulas, changed, None, LIMIT) == (
        counts | {"same_answer": 59, "same_counts": 59, "same_guesses": 59}
    )
    # A model with another score makes other guesses.
    other = made_up(5)
    different = sat_marked.agreement(fast, other, formulas, max_rounds=LIMIT)
    assert different["same_guesses"] < 50 and different["same_counts"] < 55
    assert different["stopped"] == 60 and different["satisfied"] == counts["satisfied"]
    # A run that the limit of rounds ends has no answer and no guesses to compare.
    short = sat_marked.agreement(fast, score, formulas, runs, None, 300)
    assert short["stopped"] < 60 and short["same_answer"] == short["stopped"]
    assert short["same_guesses"] == short["stopped"] and short["rounds_max"] == 300
    assert short["same_counts"] == short["stopped"]
    # A run that the limit ended one round before its end made each guess of the plain
    # search. It counts for no agreement, and with the rounds of the limit.
    rounds = int(result.rounds[yes])
    late = sat_marked.agreement(fast, score, formulas[yes : yes + 1], None, None, rounds - 1)
    assert (late["stopped"], late["same_counts"], late["same_guesses"]) == (0, 0, 0)
    assert (late["guesses"], late["backs"]) == (runs[yes].guesses, runs[yes].backs)
    assert late["rounds"] == rounds - 1 and runs[yes].guesses > 0
    assert late["most"] == score.most(sat_marked.most_read(formulas[yes : yes + 1]), 12)
    # A score whose sums can be too large for a kernel with floats is an error.
    wide = sat_marked.Marked(np.full((1, 6), 2**20), [0], [2**30], [0])
    with pytest.raises(ValueError, match="A sum of the score is too large for a kernel"):
        sat_marked.agreement(fast, wide, formulas, runs, 0, LIMIT)
    with pytest.raises(ValueError, match="A formula of the comparison has the variables"):
        sat_marked.agreement(fast, score, [(formulas[0][0], 5)])
    assert sat_marked.agreement(fast, score, [])["formulas"] == 0
