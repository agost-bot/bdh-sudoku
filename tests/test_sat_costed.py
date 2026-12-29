"""Tests of the plain searches of formulas with a rule for the guess, of the count of the
cost of a first guess, and of the score that is fitted to it (`sat_costed`)."""

import numpy as np
import pytest

from bdh_sudoku.backtracking import sat, sat_costed

# A small training: its numbers.
SHORT = {"searched": 300, "states": 800, "tried": 6, "steps": 1500, "turns": 1}


def state_of(variables, *false):
    """Return a state in which these literals are false."""
    state = np.zeros(2 * variables, dtype=bool)
    state[list(false)] = True
    return state


def test_a_formula_as_tables():
    table = sat_costed.table_of([[1, -2, 3], [], [-3, -3], [2]], 3)
    assert (table.variables, table.clauses) == (3, 4)
    # The literal 2 * v is the variable v + 1 of the formula, and 2 * v + 1 its opposite.
    assert table.flat.tolist() == [0, 3, 4, 5, 5, 2]
    assert table.owner.tolist() == [0, 0, 0, 2, 2, 3]
    empty = sat_costed.table_of([], 2)
    assert (empty.clauses, len(empty.flat), len(empty.owner)) == (0, 0, 0)
    with pytest.raises(ValueError, match="A literal must be from 1 to 3"):
        sat_costed.table_of([[4]], 3)


def test_the_rule_of_the_task_makes_literals_false():
    """`settle`: a clause with one alive literal makes it true, and a clause with none is
    a conflict."""
    # x1, and (not x1 or x2), and (not x2 or not x3): x1, then x2, then not x3.
    table = sat_costed.table_of([[1], [-1, 2], [-2, -3]], 3)
    false = state_of(3)
    assert sat_costed.settle(false, table) is True
    assert np.flatnonzero(false).tolist() == [1, 3, 4]
    assert not sat_costed.free_of(false).any()
    # No clause with one alive literal: nothing changes.
    table = sat_costed.table_of([[1, 2], [-1, -2, 3]], 3)
    false = state_of(3)
    assert sat_costed.settle(false, table) is True and not false.any()
    assert sat_costed.free_of(false).all()
    # x1 and not x1: the two clauses make both literals false, and that is a conflict.
    false = state_of(1)
    assert sat_costed.settle(false, sat_costed.table_of([[1], [-1]], 1)) is False
    # A clause with no literal is a conflict in each state.
    assert sat_costed.settle(state_of(2), sat_costed.table_of([[1, 2], []], 2)) is False
    # A literal that is in a clause twice counts twice: the clause forces nothing.
    table = sat_costed.table_of([[1, 1], [-1, 2]], 2)
    false = state_of(2)
    assert sat_costed.settle(false, table) is True and not false.any()
    # The alive literal of a clause is true already: its variable is not free, and the
    # clause forces nothing more.
    table = sat_costed.table_of([[1, 2]], 2)
    false = state_of(2, 1, 2)
    assert sat_costed.settle(false, table) is True
    assert np.flatnonzero(false).tolist() == [1, 2]
    # A state with a conflict: the clause has no alive literal.
    assert sat_costed.settle(state_of(2, 0, 2), table) is False


def test_what_a_literal_reads():
    """`reads`: the clauses with 2, with 3 and with 4 or more alive literals that have the
    literal, and those that have its opposite."""
    formula = [[1, 2], [1, -2, 3], [1, 2, 3, 4], [-1, 2, 3, 4, 4], [-4, -4]]
    table = sat_costed.table_of(formula, 4)
    read = sat_costed.reads(state_of(4), table)
    assert read.shape == (8, 6)
    # The variable 1: in a clause of 2, of 3 and of 4, and its opposite in one of 5.
    assert read[0].tolist() == [1, 1, 1, 0, 0, 1] and read[1].tolist() == [0, 0, 1, 1, 1, 1]
    # A literal that is in a clause twice counts twice, and the clause has 2 alive ones.
    assert read[7].tolist() == [2, 0, 0, 0, 0, 3] and read[6].tolist() == [0, 0, 3, 2, 0, 0]
    # The opposite of a literal has its numbers in the other half.
    assert np.array_equal(read[:, :3], read[np.arange(8) ^ 1][:, 3:])
    # With the variable 2 false: the first clause has 1 alive literal and counts for none,
    # the clause of 4 has 3, and the one of 5 has 4. A false literal reads none of its own.
    read = sat_costed.reads(state_of(4, 2), table)
    assert read[0].tolist() == [0, 2, 0, 0, 0, 1]
    assert read[2].tolist() == [0, 0, 0, 0, 1, 0] and read[3].tolist() == [0, 1, 0, 0, 0, 0]
    assert read[4].tolist() == [0, 2, 1, 0, 0, 0]
    # A formula with no clause: each number is 0.
    assert not sat_costed.reads(state_of(2), sat_costed.table_of([], 2)).any()
    # A clause that is already true counts as each other clause. With x1 true, the clause
    # (x1 or x2) has 2 alive literals, and x2 reads it. With `open_only` it counts for no
    # literal, and the clause (x3 or x4), which is not yet true, counts as before.
    table = sat_costed.table_of([[1], [1, 2], [3, 4]], 4)
    state = state_of(4)
    assert sat_costed.settle(state, table) and np.flatnonzero(state).tolist() == [1]
    read = sat_costed.reads(state, table)
    assert read[0].tolist() == [1, 0, 0, 0, 0, 0] and read[2].tolist() == [1, 0, 0, 0, 0, 0]
    assert read[4].tolist() == [1, 0, 0, 0, 0, 0] and read[5].tolist() == [0, 0, 0, 1, 0, 0]
    still = sat_costed.reads(state, table, open_only=True)
    assert not still[:4].any() and np.array_equal(still[4:], read[4:])
    # With no true literal, the two are the same. With x2 false, its opposite is true: the
    # clause (x1 or not x2 or x3) is true, and x1 reads one clause of 3 and not two.
    table = sat_costed.table_of(formula, 4)
    still = sat_costed.reads(state_of(4), table, open_only=True)
    assert np.array_equal(still, sat_costed.reads(state_of(4), table))
    still = sat_costed.reads(state_of(4, 2), table, open_only=True)
    assert still[0].tolist() == [0, 1, 0, 0, 0, 1] and not still[3].any()


def test_the_rules_of_a_guess():
    rng = np.random.default_rng(0)
    table = sat_costed.table_of([[1, 2, 3], [-2, -3], [-2, 3, 4], [2, -4]], 4)
    # The first free variable is true.
    assert sat_costed.first_rule(state_of(4), table, rng) == 0
    assert sat_costed.first_rule(state_of(4, 0, 3), table, rng) == 4
    # A random literal of a free variable: each of them comes, and no other.
    drawn = {sat_costed.random_rule(state_of(4, 0, 3), table, rng) for _ in range(200)}
    assert drawn == {4, 5, 6, 7}
    # The hand-written rule: a clause of 2 weighs 4 and one of 3 weighs 2. The literal of
    # not x2 is in one clause of 2 and one of 3: 6. That of x2 has 2 + 4 too, and it is
    # the first of the two.
    weights = sat_costed.reads(state_of(4), table)[:, :3] @ np.array([4, 2, 1])
    assert weights.tolist() == [2, 0, 6, 6, 4, 4, 2, 4]
    assert sat_costed.short_rule(state_of(4), table, rng) == 2
    # A literal of a variable with a value is no guess: with x2 false and x3 true the
    # free variables are 1 and 4, and the guess is the first of their literals with the
    # most weight.
    state = state_of(4, 2, 5)
    weights = sat_costed.reads(state, table)[:, :3] @ np.array([4, 2, 1])
    can = [0, 1, 6, 7]
    best = [literal for literal in can if weights[literal] == weights[can].max()][0]
    assert sat_costed.short_rule(state, table, rng) == best
    assert best == 0 and weights[2] == 0
    # The rule of Jeroslow and Wang leaves out a clause that is already true. With x1 true,
    # (x1 or x2) is true: the rule on what a score reads still guesses x2, the first literal
    # with a clause of 2, and the rule of Jeroslow and Wang guesses x3.
    table = sat_costed.table_of([[1], [1, 2], [3, 4]], 4)
    state = state_of(4, 1)
    assert sat_costed.short_rule(state, table, rng) == 2
    assert sat_costed.open_rule(state, table, rng) == 4
    # With no clause that is true, the two rules give the same guess, and a literal of a
    # variable with a value is no guess of the rule of Jeroslow and Wang either.
    table = sat_costed.table_of([[1, 2, 3], [-2, -3], [-2, 3, 4], [2, -4]], 4)
    assert sat_costed.open_rule(state_of(4), table, rng) == 2
    state = state_of(4, 2, 5)
    assert sat_costed.open_rule(state, table, rng) in (0, 1, 6, 7)


def test_a_score_guesses_the_literal_with_the_lowest_number():
    table = sat_costed.table_of([[1, 2], [1, 3], [-1, 2, 3], [2, 3, -1]], 3)
    # One layer: the number is the logarithm of 1 plus the clauses of 2 of the literal.
    layers = ((np.array([[1.0], [0.0], [0.0], [0.0], [0.0], [0.0]]), np.array([0.5])),)
    score = sat_costed.Score(layers)
    read = sat_costed.reads(state_of(3), table)
    assert np.allclose(score.costs(read), np.log1p(read[:, 0]) + 0.5)
    assert read[:, 0].tolist() == [2, 0, 1, 0, 1, 0]
    # The lowest number is that of the literals 1, 3 and 5: the first of them.
    assert score(state_of(3), table, None) == 1
    # With x1 true, its literals are no guess: the guess is the first literal of a free
    # variable with the lowest number.
    state = state_of(3, 1)
    numbers = score.costs(sat_costed.reads(state, table))
    can = [2, 3, 4, 5]
    best = [literal for literal in can if numbers[literal] == numbers[can].min()][0]
    assert score(state, table, None) == best == 3
    # The literal 1 has this number too and comes before, but its variable has a value.
    assert numbers[1] == numbers[can].min()
    # The kinds: a score of the kind `opposite` reads the other half of the numbers.
    other = sat_costed.Score(((layers[0][0][:3], layers[0][1]),), "opposite")
    assert np.allclose(other.costs(read), np.log1p(read[:, 3]) + 0.5)
    assert other(state_of(3), table, None) == 0
    own = sat_costed.Score(((layers[0][0][:3], layers[0][1]),), "own")
    assert np.allclose(own.costs(read), score.costs(read))
    # A score as lists, and back.
    again = sat_costed.Score.of(score.lists())
    assert again.kind == "both" and np.array_equal(again.costs(read), score.costs(read))
    assert sat_costed.Score.of(other.lists()).kind == "opposite"
    assert sat_costed.KINDS == {"both": (0, 1, 2, 3, 4, 5), "own": (0, 1, 2), "opposite": (3, 4, 5)}


@pytest.mark.parametrize("kind", ["3 literals", "mixed"])
def test_the_search_with_the_first_rule_is_the_search_program_of_the_model(kind):
    """`search` with `first_rule` makes the guesses of `sat.dpll` and takes the same ones
    back, in the same order, and it ends with the same values."""
    variables = 10
    if kind == "mixed":
        formulas = sat.mixed_formulas(150, variables, 0, 40, 3)
    else:
        formulas = sat.random_formulas(150, variables, 30, 55, 4)
    answers = 0
    for formula in formulas:
        events, mine = [], []
        values = sat.dpll(formula, variables, events)
        run = sat_costed.search(
            sat_costed.table_of(formula, variables), sat_costed.first_rule, None, 10**6,
            events=mine,
        )
        # A guess of the program makes the variable true: the literal 2 * v. It takes the
        # same literal back.
        assert mine == [(name, 2 * variable) for name, variable in events]
        assert run.guesses == sum(name == "guess" for name, _ in events)
        assert run.backs == sum(name == "back" for name, _ in events)
        assert not run.capped
        assert (None if run.values is None else list(run.values)) == values
        answers += values is not None
    assert 20 < answers < 140


def test_a_search_with_another_rule_finds_an_answer_if_there_is_one():
    variables, rng = 12, np.random.default_rng(5)
    formulas = sat.random_formulas(120, variables, 36, 66, 6)
    formulas += sat.mixed_formulas(120, variables, 0, 40, 7)
    fewer = 0
    for formula in formulas:
        table = sat_costed.table_of(formula, variables)
        values = sat.dpll(formula, variables)
        runs = {}
        for rule in (sat_costed.random_rule, sat_costed.short_rule):
            run = sat_costed.search(table, rule, rng, 10**6)
            assert (run.values is None) == (values is None)
            assert run.values is None or sat.satisfied(formula, list(run.values))
            assert run.backs <= run.guesses and not run.capped
            runs[rule] = run
        first = sat_costed.search(table, sat_costed.first_rule, rng, 10**6)
        fewer += runs[sat_costed.short_rule].guesses - first.guesses
    # The hand-written rule makes fewer guesses than the rule of the model, in the sum.
    assert fewer < 0


def test_the_first_state_the_first_guess_and_the_limit_of_a_search():
    # (x1 or x2) and (not x1 or x2) and (x1 or not x2) and (not x1 or not x2 or x3).
    formula = [[1, 2], [-1, 2], [1, -2], [-1, -2, 3]]
    table = sat_costed.table_of(formula, 3)
    seen, events = [], []
    run = sat_costed.search(table, sat_costed.first_rule, None, 100, seen=seen, events=events)
    # The guess x1 makes x2 true and then x3: an answer with one guess.
    assert (run.guesses, run.backs, run.values, run.capped) == (1, 0, (True, True, True), False)
    assert events == [("guess", 0)] and len(seen) == 1 and not seen[0].any()
    # The first guess `not x1` leads to a conflict: it comes back, x1 is true from then on,
    # and the search needs no guess more.
    events = []
    run = sat_costed.search(table, sat_costed.first_rule, None, 100, first=1, events=events)
    assert events == [("guess", 1), ("back", 1)]
    assert (run.guesses, run.backs, run.values) == (1, 1, (True, True, True))
    # A first state: with x1 false there is no answer, and no guess is needed to see it.
    run = sat_costed.search(table, sat_costed.first_rule, None, 100, start=state_of(3, 0))
    assert (run.guesses, run.backs, run.values, run.capped) == (0, 0, None, False)
    # The first state is not changed, and `first` is the first guess only.
    table = sat_costed.table_of([[1, 2, 3], [-1, -2, -3]], 4)
    start, seen, events = state_of(4, 6), [], []
    run = sat_costed.search(
        table, sat_costed.first_rule, None, 100, start=start, first=5, seen=seen, events=events
    )
    assert np.flatnonzero(start).tolist() == [6]
    assert events[0] == ("guess", 5) and events[1] == ("guess", 0) and run.values is not None
    assert all(literal != 5 for _, literal in events[1:])
    assert [np.flatnonzero(state).tolist() for state in seen[:2]] == [[6], [4, 6]]
    # Each kept state is a rest with a free variable and no conflict.
    for state in seen:
        again = state.copy()
        assert sat_costed.settle(again, table) and np.array_equal(again, state)
        assert sat_costed.free_of(state).any()
    # The limit: a search that would need a second guess stops, with no values.
    run = sat_costed.search(table, sat_costed.first_rule, None, 1)
    assert (run.guesses, run.values, run.capped) == (1, None, True)
    run = sat_costed.search(table, sat_costed.first_rule, None, 0)
    assert (run.guesses, run.values, run.capped) == (0, None, True)
    # A guess is a literal of a variable with no value: a first guess or a guess of a rule
    # that is none is an error. The clause (x1) gives x1 its value before the first guess.
    unit = sat_costed.table_of([[1]], 2)
    for first in (0, 1):
        with pytest.raises(ValueError, match=f"The guess {first} is no literal of a variable"):
            sat_costed.search(unit, sat_costed.first_rule, None, 100, first=first)
    for literal in (1, -1, 4):
        with pytest.raises(ValueError, match="is no literal of a variable with no value"):
            sat_costed.search(unit, lambda *_, literal=literal: literal, None, 100)
    run = sat_costed.search(unit, sat_costed.first_rule, None, 100, first=3)
    assert (run.guesses, run.values) == (1, (True, False))


def lesson(count=300, seed=11):
    formulas = [(formula, 14) for formula in sat.random_formulas(count, 14, 42, 77, [seed, 1])]
    return formulas + [(formula, 12) for formula in sat.mixed_formulas(count // 3, 12, 0, 40, seed)]


def test_the_count_of_the_costs_of_first_guesses():
    formulas = lesson(40)
    numbers = sat_costed.NUMBERS | {"states": 60, "tried": 5}
    (read, cost, there), facts = sat_costed.costs_of(formulas, None, 3, numbers)
    assert read.shape == (60, 5, 6) and cost.shape == there.shape == (60, 5)
    assert facts["formulas"] == len(formulas) and facts["states"] == 60
    assert facts["kept"] == facts["guesses"] > 60 and facts["backs"] <= facts["guesses"]
    assert facts["first_guesses"] == int(there.sum()) and facts["capped"] == 0
    assert set(facts) == {
        "formulas", "guesses", "backs", "kept", "states", "first_guesses", "capped"
    }
    # Each state has 2 tried literals or more: a free variable has two. A cost is 1 or more.
    assert (there.sum(axis=1) >= 2).all() and (cost >= 1).all()
    assert (cost[~there] == 1).all() and not read[~there].any()
    # The tried places are the first ones of a line.
    assert (there[:, :-1] >= there[:, 1:]).all()
    # The same numbers give the same tables, in one process and in more.
    again, facts_again = sat_costed.costs_of(formulas, None, 3, numbers, workers=3)
    assert facts_again == facts
    assert all(np.array_equal(mine, other) for mine, other in zip((read, cost, there), again))
    other, _ = sat_costed.costs_of(formulas, None, 4, numbers)
    assert not np.array_equal(other[1], cost)
    # The seed can be a list of numbers.
    listed, _ = sat_costed.costs_of(formulas, None, [3, 1], numbers)
    assert listed[0].shape == read.shape and not np.array_equal(listed[1], cost)
    # With a score, the searches after the first guess have its guesses: the cost of a
    # first guess is that of `search` from the state.
    layers = ((np.array([[-1.0], [0.0], [0.0], [1.0], [0.0], [0.0]]), np.array([0.0])),)
    score = sat_costed.Score(layers)
    # No formula here has more than 14 variables: 28 tried literals are each of them.
    numbers = sat_costed.NUMBERS | {"states": 10**6, "tried": 28}
    (read, cost, there), facts = sat_costed.costs_of(formulas[:6], score, 3, numbers)
    assert facts["states"] == facts["kept"] and there.sum() == facts["first_guesses"]
    line = 0
    for formula, variables in formulas[:6]:
        table, seen = sat_costed.table_of(formula, variables), []
        sat_costed.search(table, score, None, 10**6, seen=seen)
        for state in seen:
            can = np.flatnonzero(np.repeat(sat_costed.free_of(state), 2))
            # With no limit of the tried literals, each literal of a free variable is tried.
            assert there[line].sum() == len(can)
            for place, literal in enumerate(can):
                run = sat_costed.search(table, score, None, 10**6, start=state, first=literal)
                assert cost[line, place] == run.guesses
                assert np.array_equal(read[line, place], sat_costed.reads(state, table)[literal])
            line += 1
    assert line == len(read) > 6
    # A search of a cost that ends at its limit gives no cost. (not x1 or x2), limit 1: the
    # first guesses x1 and not x2 end the search, and after not x1 or x2 the other
    # variable has no value yet.
    one = [[-1, 2]]
    chosen, _, costs, stopped = sat_costed._costs((one, 2, state_of(2), None, 4, 1, 0))
    assert chosen.tolist() == [0, 1, 2, 3] and costs == [1, 1, 1, 1]
    assert stopped == [False, True, True, False]
    numbers = sat_costed.NUMBERS | {"states": 10, "tried": 4, "limit": 1}
    (read, cost, there), facts = sat_costed.costs_of([(one, 2)], None, 0, numbers)
    assert there.tolist() == [[True, False, False, True]]
    assert facts["first_guesses"] == 2 and facts["capped"] in (2, 3)


def test_the_loss_of_a_score():
    there = np.array([[True, True, True], [True, True, False]])
    target = np.array([[1.0, 2.0, 6.0], [3.0, 5.0, 0.0]])
    # The targets plus one number for each state: no loss.
    scores = target + np.array([[7.0], [-2.0]])
    assert sat_costed.loss_of(scores, target, there) == 0
    # The first state: the differences 1, 0, -1 have the mean 0, and the mean of their
    # squares is 2 / 3. The second: 1 and 3 have the mean 2: (1 + 1) / 2 = 1.
    scores = target + np.array([[1.0, 0.0, -1.0], [1.0, 3.0, 50.0]])
    assert sat_costed.loss_of(scores, target, there) == pytest.approx((2 / 3 + 1) / 2)
    # A place with no tried literal counts for nothing.
    scores[1, 2] = -400.0
    assert sat_costed.loss_of(scores, target, there) == pytest.approx((2 / 3 + 1) / 2)
    assert sat_costed.loss_of(np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0, 3), bool)) == 0


def test_a_fit_learns_a_cost_that_the_reads_give():
    """Costs that are made up from what a literal reads: the fit finds them, with the
    kind that has the numbers, and not with the kind that does not have them."""
    rng = np.random.default_rng(2)
    read = rng.integers(0, 6, size=(600, 5, 6))
    there = rng.random((600, 5)) < 0.9
    there[:, :2] = True
    # The cost falls with the clauses of 2 of the opposite, and rises with those of the
    # literal.
    cost = np.rint(np.exp(1.5 + 0.4 * np.log1p(read[:, :, 0]) - 0.5 * np.log1p(read[:, :, 3])) * 4)
    cost = np.maximum(cost, 1).astype(np.int64)
    numbers = sat_costed.NUMBERS | {"steps": 1500, "batch": 128}
    flat = sat_costed.loss_of(np.zeros(cost.shape), np.log(cost), there)
    score, loss = sat_costed.fit(read, cost, there, numbers, 0)
    assert flat > 0.05 and loss < flat / 20
    assert score.kind == "both"
    assert [weights.shape for weights, _ in score.layers] == [(6, 16), (16, 16), (16, 1)]
    # The loss is that of the score with its rounded weights.
    costs = score.costs(read.reshape(-1, 6)).reshape(cost.shape)
    assert sat_costed.loss_of(costs, np.log(cost), there) == pytest.approx(loss, rel=1e-9)
    for weights, bias in score.layers:
        assert np.array_equal(np.round(weights, sat_costed.DIGITS), weights)
        assert np.array_equal(np.round(bias, sat_costed.DIGITS), bias)
    # The same numbers give the same score, and another seed gives another one.
    again, _ = sat_costed.fit(read, cost, there, numbers, 0)
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(again.layers, score.layers))
    other, _ = sat_costed.fit(read, cost, there, numbers, 1)
    assert not np.array_equal(other.layers[0][0], score.layers[0][0])
    # A score that reads the numbers of the literal only has a part of the cost.
    own, own_loss = sat_costed.fit(read, cost, there, numbers, 0, "own")
    assert own.kind == "own" and own.layers[0][0].shape == (3, 16)
    assert loss * 5 < own_loss < flat
    # The fit compares the literals of one state only: costs that are some times as large
    # in each state, with another number for each state, give the same score. A fit of
    # the costs themselves, state by state, would give another one.
    times = rng.integers(1, 9, size=(len(cost), 1))
    scaled, scaled_loss = sat_costed.fit(read, cost * times, there, numbers, 0)
    lines = read.reshape(-1, 6)
    assert np.allclose(scaled.costs(lines), score.costs(lines), atol=1e-3)
    assert scaled_loss == pytest.approx(loss, abs=1e-6)
    # No state: no step, and a score all the same.
    none, loss = sat_costed.fit(read[:0], cost[:0], there[:0], numbers, 0)
    assert loss == 0 and none.costs(np.zeros((2, 6))).shape == (2,)


def test_a_score_is_learned_in_turns(monkeypatch):
    formulas = lesson(60)
    calls, real = [], sat_costed.costs_of

    def costs_of(given, score, seed, numbers, workers=1):
        calls.append((given, score, seed, numbers, workers))
        return real(given, score, seed, numbers, workers)

    monkeypatch.setattr(sat_costed, "costs_of", costs_of)
    numbers = {"searched": 50, "states": 120, "tried": 4, "steps": 200, "turns": 3}
    score, scores, facts = sat_costed.learned_score(formulas, 7, **numbers)
    assert len(scores) == len(facts) == 3 and score is scores[-1]
    assert [fact["turn"] for fact in facts] == [0, 1, 2]
    # The searches of the first turn have random guesses, and those of a later turn the
    # guesses of the score of the turn before.
    assert calls[0][1] is None and calls[1][1] is scores[0] and calls[2][1] is scores[1]
    assert [call[2] for call in calls] == [[7, 0], [7, 1], [7, 2]]
    for given, _, _, mine, workers in calls:
        assert len(given) == 50 and workers == 1 and all(one in formulas for one in given)
        assert mine == sat_costed.NUMBERS | numbers
    # The formulas of a turn are a draw of the turn.
    assert calls[0][0] != calls[1][0]
    for fact in facts:
        assert set(fact) == {
            "turn", "formulas", "guesses", "backs", "kept", "states", "first_guesses",
            "capped", "loss", "flat",
        }
        assert fact["formulas"] == 50 and fact["states"] == 120 and fact["loss"] <= fact["flat"]
    # The same numbers give the same scores.
    again, _, facts_again = sat_costed.learned_score(formulas, 7, **numbers)
    assert facts_again == facts
    assert all(np.array_equal(a[0], b[0]) for a, b in zip(again.layers, score.layers))
    with pytest.raises(ValueError, match="has no number `turn`"):
        sat_costed.learned_score(formulas, 7, turn=2)
    with pytest.raises(ValueError, match="A score has no kind `all`"):
        sat_costed.learned_score(formulas, 7, kind="all")
    kind, _, _ = sat_costed.learned_score(formulas, 7, kind="opposite", **numbers | {"turns": 1})
    assert kind.kind == "opposite" and kind.layers[0][0].shape == (3, 16)

    # A fit compares the costs of the first guesses of one state. A turn in which no state
    # has two of them teaches nothing: the loss of each score is 0 there. This is an
    # error, and no score with the random weights of the start.
    def one_cost(given, score, seed, numbers, workers=1):
        (read, cost, there), facts = real(given, score, seed, numbers, workers)
        there[:, 1:] = False
        assert there.any() and not sat_costed.usable(there)
        return (read, cost, there), facts

    assert sat_costed.usable(np.array([[True, False], [True, True]]))
    assert not sat_costed.usable(np.zeros((0, 4), dtype=bool))
    monkeypatch.setattr(sat_costed, "costs_of", one_cost)
    with pytest.raises(ValueError, match="No state of the turn has the costs of two first"):
        sat_costed.learned_score(formulas, 7, **numbers | {"turns": 1})


def test_a_learned_score_makes_fewer_guesses_than_the_rule_of_the_model():
    """A short training on small formulas, and searches of other and larger formulas."""
    score, _, facts = sat_costed.learned_score(lesson(), 0, **SHORT)
    assert facts[0]["loss"] < 0.9 * facts[0]["flat"]
    quiz = [(formula, 24) for formula in sat.random_formulas(150, 24, 80, 120, 99)]
    known = {str(formula) for formula, _ in lesson()}
    assert not any(str(formula) in known for formula, _ in quiz)
    first = sat_costed.facts_of(quiz, sat_costed.searches(quiz, None, rule=sat_costed.first_rule))
    mine = sat_costed.facts_of(quiz, sat_costed.searches(quiz, score))
    random = sat_costed.facts_of(quiz, sat_costed.searches(quiz, None, seed=1))
    assert first["answers"] == mine["answers"] == random["answers"]
    assert first["wrong"] == mine["wrong"] == random["wrong"] == 0
    assert first["capped"] == mine["capped"] == 0 and first["formulas"] == 150
    assert set(first) == {"formulas", "guesses", "backs", "answers", "capped", "wrong"}
    # The score makes under 60% of the guesses of the first rule, and takes fewer back.
    assert mine["guesses"] < 0.6 * first["guesses"] and mine["backs"] < 0.6 * first["backs"]
    assert random["guesses"] > 0.8 * first["guesses"]
    # More processes give the same searches.
    assert sat_costed.facts_of(quiz, sat_costed.searches(quiz, score, workers=2)) == mine
    assert sat_costed.facts_of(quiz, sat_costed.searches(quiz, None, seed=1, workers=2)) == random
    # A limit of the guesses: a search that is stopped has no values.
    capped = sat_costed.facts_of(quiz, sat_costed.searches(quiz, score, limit=2))
    assert 0 < capped["capped"] and capped["answers"] < mine["answers"]
    # Values that do not satisfy their formula are counted.
    runs = sat_costed.searches(quiz[:3], score)
    bad = [sat_costed.Run(1, 0, tuple([True] * 24), False)] * 3
    assert sat_costed.facts_of(quiz[:3], bad)["wrong"] >= 1 >= len(runs) - 3
