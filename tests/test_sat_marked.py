"""Tests of the learned guess for formulas with whole numbers (`sat_marked`): the score
with marks and classes, the fit, the step to whole numbers, and the turns."""

import numpy as np
import pytest
from test_sat_costed import lesson, state_of

from bdh_sudoku.backtracking import costed, sat, sat_costed, sat_marked

# A small training: its numbers.
SHORT = {"searched": 300, "states": 800, "tried": 6, "steps": 1500, "turns": 1}


def marked(marks, bias, out, levels=()):
    marks = np.array(marks).reshape(len(bias), -1) if len(marks) else np.zeros((0, 6))
    return sat_marked.Marked(marks, np.array(bias), np.array(out), np.array(levels))


def test_a_score_with_whole_numbers():
    """The marks, the number and the class of a literal, by hand."""
    # Two marks: the clauses of 2 of the literal less 1, and 3 less those of its opposite.
    score = marked([[1, 0, 0, 0, 0, 0], [0, 0, 0, -1, 0, 0]], [-1, 3], [-4, 2], [-3, 0, 5])
    read = np.array(
        [[0, 9, 9, 0, 9, 9], [1, 0, 0, 3, 0, 0], [3, 0, 0, 1, 0, 0], [5, 0, 0, 9, 0, 0]]
    )
    # The marks: (0, 3), (0, 0), (2, 2) and (4, 0). A sum below 0 is the mark 0.
    assert score.numbers(read).tolist() == [6, 0, -4, -16]
    # The class is the number of the levels that the number is above: -3, 0 and 5.
    assert score.classes(read).tolist() == [3, 1, 0, 0]
    assert score.numbers(read[:0]).shape == (0,) and score.classes(read[:0]).shape == (0,)
    # The lists of a score give the score again.
    lists = score.lists()
    assert lists == {
        "marks": [[1, 0, 0, 0, 0, 0], [0, 0, 0, -1, 0, 0]], "bias": [-1, 3], "out": [-4, 2],
        "levels": [-3, 0, 5],
    }
    again = sat_marked.Marked.of(lists)
    assert all(np.array_equal(getattr(again, name), getattr(score, name)) for name in lists)
    assert sat_marked.Marked.of(marked([], [], []).lists()).marks.shape == (0, 6)
    # The largest size of a sum, if a literal reads 10 at most in each number. The marks:
    # 1 * 10 + 1 and 1 * 10 + 3. The number: 4 * 11 + 2 * 13 = 70. The number next to a
    # level: 70 + 5 + 1. A model with 12 literals adds these up for a level, over its
    # literals: the bound is 12 * 76 and 2 for each of the 3 levels and 2.
    assert score.most(10, 12) == 12 * 76 + 8 and score.most(10) == 3 * 76 + 8
    assert marked([], [], [], [-99]).most(10) == 2 * 100 + 4
    # With no level there is no such sum, and with no mark the number is 0.
    assert marked([[1, 0, 0, 0, 0, 0]], [-1], [-4]).most(10) == 44
    assert marked([], [], []).most(10) == 0
    # The bound is a whole number of Python: a sum above 64 bits does not wrap.
    wide = marked([[2**40] * 6], [0], [2**40], [0])
    assert wide.most(2**20) > 2**100 and isinstance(wide.most(1), int)
    # A literal that reads more than the sums of a score allow is an error: the sums of
    # the plain program have 64 bits.
    assert wide.reads_most == 0 and score.reads_most == sat_marked.WIDEST
    assert wide.numbers(np.zeros((2, 6), dtype=np.int64)).tolist() == [0, 0]
    with pytest.raises(ValueError, match="A literal reads a number that is too large"):
        wide.numbers(np.array([[0, 0, 1, 0, 0, 0]]))
    with pytest.raises(ValueError, match="A literal reads a number that is too large"):
        wide.classes(np.array([[0, 0, 1, 0, 0, 0]]))
    with pytest.raises(ValueError, match="A literal reads a number that is too large"):
        score.numbers(np.array([[0, 0, -(2**63), 0, 0, 0]]))
    # A table with a number that is not whole, levels that do not rise, and other forms.
    with pytest.raises(ValueError, match="The table `out` of a score has whole numbers."):
        marked([[1, 0, 0, 0, 0, 0]], [0], [0.5])
    for levels in ([1, 1], [2, 1]):
        with pytest.raises(ValueError, match="The levels of a score rise."):
            marked([], [], [], levels)
    for wrong in (([[1, 0, 0]], [0], [1]), ([[1, 0, 0, 0, 0, 0]], [0, 0], [1, 1]),
                  ([[1, 0, 0, 0, 0, 0]], [0], [1, 1])):
        with pytest.raises(ValueError, match="The tables of the marks of a score have other"):
            marked(*wrong)
    # A number that is too large for sums of 64 bits, a number that is no number, and a
    # bias with two axes.
    for large in (2**41, -(2**41), -(2**63)):
        with pytest.raises(ValueError, match="A number of the table `marks` of a score is too"):
            marked([[large, 0, 0, 0, 0, 0]], [0], [1])
    with pytest.raises(ValueError, match="The table `levels` of a score has whole numbers."):
        marked([], [], [], [np.inf])
    tables = (np.zeros((2, 6)), np.zeros((2, 1)), np.zeros(2), np.zeros(0))
    failure = pytest.raises(Exception, sat_marked.Marked, *tables)
    assert failure.type is ValueError and "have other forms" in str(failure.value)
    # Lists with a number that is not whole, or of another form: no number is cut, and
    # no list gets another form.
    for wrong, text in (
        ([[0.5, 0, 0, 0, 0, 0]], "The table `marks` of a score has whole numbers."),
        ([[1, 0, 0, 0, 0]], "The tables of the marks of a score have other forms."),
        ([1, 0, 0, 0, 0, 0], "The tables of the marks of a score have other forms."),
    ):
        with pytest.raises(ValueError, match=text):
            sat_marked.Marked.of({"marks": wrong, "bias": [0], "out": [1], "levels": []})


def test_the_guess_of_a_score_with_whole_numbers():
    """The first literal of a free variable in the best class that such a literal has."""
    # (x1 or x2), (not x1 or x3), (not x2 or not x3 or x4), (x2 or x3 or x4 or not x1).
    table = sat_costed.table_of([[1, 2], [-1, 3], [-2, -3, 4], [2, 3, 4, -1]], 4)
    # The number of a literal: the clauses of 2 of its opposite, less 2 times its own.
    score = marked([[-2, 0, 0, 1, 0, 0]], [4], [1], [1, 2, 3])
    false = state_of(4)
    read = sat_costed.reads(false, table)
    assert read[:, 0].tolist() == [1, 1, 1, 0, 1, 0, 0, 0]
    assert read[:, 3].tolist() == [1, 1, 0, 1, 0, 1, 0, 0]
    assert score.numbers(read).tolist() == [3, 3, 2, 5, 2, 5, 4, 4]
    assert score.classes(read).tolist() == [2, 2, 1, 3, 1, 3, 3, 3]
    # The literals 2 and 4 are in the best class: the first one is the guess.
    assert score(false, table, None) == 2
    # x2 is true: its literal 2 is still in the best class, with the literal 6 of x4.
    # The guess is a literal of a free variable.
    false = state_of(4, 3)
    assert score.classes(sat_costed.reads(false, table)).tolist() == [2, 2, 1, 3, 2, 2, 1, 3]
    assert score(false, table, None) == 6
    # With one class, the guess is that of the present model: the first free variable.
    none = marked([], [], [])
    assert none(state_of(4), table, None) == 0 and none(state_of(4, 1, 3), table, None) == 4
    assert sat_costed.first_rule(state_of(4, 1, 3), table, None) == 4
    # A score whose best literals are all of variables with a value still guesses a
    # literal of a free variable.
    far = marked([[1, 0, 0, 0, 0, 0]], [0], [1], [0])
    false = state_of(4, 6)
    assert far.classes(sat_costed.reads(false, table)).tolist()[6:] == [0, 0]
    assert far(false, table, None) == 0


@pytest.mark.parametrize("kind", ["3 literals", "mixed"])
def test_a_score_with_no_level_searches_as_the_present_rule(kind):
    """The search with a score of one class is the search with the first rule, guess for
    guess, and the search with a score finds an answer if there is one."""
    make = sat.random_formulas if kind == "3 literals" else sat.mixed_formulas
    sizes = (12, 36, 60) if kind == "3 literals" else (10, 0, 30)
    none = marked([], [], [])
    score = marked([[-2, -1, 0, 1, 1, 0], [1, 0, 0, -3, 0, 1]], [3, -1], [5, -2], [-4, 0, 6, 20])
    for formula in make(60, *sizes, 5):
        table = sat_costed.table_of(formula, sizes[0])
        first, plain, mine = [], [], []
        base = sat_costed.search(table, sat_costed.first_rule, None, 10**6, events=first)
        same = sat_costed.search(table, none, None, 10**6, events=plain)
        assert plain == first and same == base
        run = sat_costed.search(table, score, None, 10**6, events=mine)
        assert (run.values is None) == (base.values is None) and not run.capped
        if run.values is not None:
            assert sat.satisfied(formula, list(run.values))


def test_the_rule_of_the_lists_of_a_score():
    """A process of a count gets a score as lists: lists with marks are a score with
    whole numbers, other lists a score with a net, and no lists the random guesses."""
    score = marked([[1, 0, 0, 0, 0, -2]], [1], [3], [2, 4])
    rule = sat_costed._rule_of(score.lists())
    assert isinstance(rule, sat_marked.Marked) and rule.lists() == score.lists()
    net = sat_costed.Score(((np.ones((6, 1)), np.zeros(1)),))
    assert isinstance(sat_costed._rule_of(net.lists()), sat_costed.Score)
    assert sat_costed._rule_of(None) is sat_costed.random_rule
    # The searches of a count with such a score, in one process and in more.
    formulas = lesson(30)
    numbers = sat_costed.NUMBERS | {"states": 40, "tried": 4}
    states, more = [], []
    tables, facts = sat_costed.costs_of(formulas, score, 3, numbers, states=states)
    again, facts_again = sat_costed.costs_of(formulas, score, 3, numbers, 3, states=more)
    assert facts_again == facts
    assert all(np.array_equal(mine, other) for mine, other in zip(tables, again, strict=True))
    # The list gets the states of the tables, in their order: the number of the formula
    # and the state, in which the tried literals read what the table has.
    assert len(states) == len(more) == len(tables[0]) == 40
    read, _, there = tables
    for line, ((number, state), (other, same)) in enumerate(zip(states, more, strict=True)):
        assert number == other and np.array_equal(state, same)
        table = sat_costed.table_of(*formulas[number])
        mine = sat_costed.reads(state, table)
        free = np.repeat(sat_costed.free_of(state), 2)
        for row in read[line][there[line]]:
            assert (mine[free] == row).all(axis=1).any()
    numbers_of = sat_marked.numbers_of(score, formulas, states)
    assert len(numbers_of) == 40
    for (number, state), mine in zip(states, numbers_of, strict=True):
        table = sat_costed.table_of(*formulas[number])
        free = np.repeat(sat_costed.free_of(state), 2)
        assert np.array_equal(mine, score.numbers(sat_costed.reads(state, table))[free])
        assert len(mine) == 2 * sat_costed.free_of(state).sum() >= 2
    assert sat_marked.numbers_of(score, formulas, []) == []
    # What the literals read, and the largest number that a literal can read: the most
    # places of one literal in one formula.
    reads = sat_marked.reads_of(formulas, states)
    for read, mine in zip(reads, numbers_of, strict=True):
        assert read.shape == (len(mine), 6) and np.array_equal(score.numbers(read), mine)
    most = sat_marked.most_read(formulas)
    assert 3 < max(int(read.max()) for read in reads) <= most < 30
    # The first formula has x1 at 4 places and its opposite at 1.
    twice = [([[1, 2], [1, -2], [1, 1, 3], [-1]], 3), ([[-2], [-2, 3]], 3)]
    assert sat_marked.most_read(twice) == 4 and sat_marked.most_read(twice[1:]) == 2
    assert sat_marked.most_read([]) == 0 and sat_marked.most_read([([[]], 2)]) == 0


def test_the_marks_of_a_net_as_whole_numbers():
    weights = {
        "marks": np.array(
            [[0.5, -0.25, 0, 0, 0.125, 0], [0, 0, 0, 0, 0, 0], [0, 0, -2.0, 1.0, 0, 0],
             [1e-9, 0, 0, 0, 0, 0.001]]
        ),
        "bias": np.array([0.26, 5.0, -1.0, 0.0005]),
        "out": np.array([-1.5, 9.0, 0.75, 1e-7]),
    }
    score, unit = sat_marked.whole(weights, 16, 64)
    assert unit == 64 and len(score.levels) == 0
    # The largest weight of a mark becomes 16: the marks are multiplied by 32 and by 8.
    # The mark with no weight is left out, and so is the one whose weight in the number
    # is rounded to 0.
    assert score.marks.tolist() == [[16, -8, 0, 0, 4, 0], [0, 0, -16, 8, 0, 0]]
    assert score.bias.tolist() == [8, -8]
    # The weight in the number: divided by the same number, and multiplied by 64.
    assert score.out.tolist() == [-3, 6]
    # The numbers of the score are about 64 times those of the net, less the mark that is
    # the same for each literal.
    rng = np.random.default_rng(0)
    read = rng.integers(0, 9, size=(200, 6))
    kept = {name: table[[0, 2]] for name, table in weights.items()}
    wanted = sat_marked.float_numbers(kept, read) * 64
    assert np.abs(score.numbers(read) - wanted).max() <= 64 * 0.02 * 1.5 + 1e-9
    assert np.abs(score.numbers(read)).max() > 100
    # A finer unit gives numbers that are nearer, in the unit.
    fine, unit = sat_marked.whole(weights, 1024, 2**20)
    wanted = sat_marked.float_numbers(kept, read)
    assert np.abs(fine.numbers(read) / unit - wanted).max() < 0.001
    flat = {"marks": np.zeros((2, 6)), "bias": np.ones(2), "out": np.ones(2)}
    none, _ = sat_marked.whole(flat, 4, 4)
    assert none.marks.shape == (0, 6) and none.numbers(read).tolist() == [0] * 200
    for name in ("marks", "bias", "out"):
        bad = {key: table.copy() for key, table in weights.items()}
        bad[name].flat[0] = np.nan
        with pytest.raises(ValueError, match="A weight of the net is no number."):
            sat_marked.whole(bad, 16, 64)
    for top, fine in ((0, 64), (16, 0)):
        with pytest.raises(ValueError, match="`top` and `fine` of a score are 1 or more."):
            sat_marked.whole(weights, top, fine)
    # A mark with small weights is a mark: only weights that are all 0 leave it out.
    small = {"marks": np.array([[1e-13, 0, 0, 0, 0, 0]]), "bias": np.zeros(1)}
    tiny, _ = sat_marked.whole(small | {"out": np.array([1e13])}, 16, 64)
    assert tiny.marks.tolist() == [[16, 0, 0, 0, 0, 0]] and tiny.out.tolist() == [4]
    # A whole number that is too large is an error, and no number of 64 bits that wraps.
    for name, number in (("bias", 1e30), ("marks", 1e20)):
        bad = {key: table.copy() for key, table in weights.items()}
        bad[name].flat[0] = number
        with pytest.raises(ValueError, match="A weight of the net is too large for a whole"):
            sat_marked.whole(bad, 16, 64)


def test_a_fit_of_marks_learns_a_cost_that_the_reads_give():
    """Costs that are made up from what a literal reads: the fit finds them."""
    rng = np.random.default_rng(2)
    read = rng.integers(0, 6, size=(600, 5, 6))
    there = rng.random((600, 5)) < 0.9
    there[:, :2] = True
    # The cost rises with the clauses of 2 of the literal, and falls with those of its
    # opposite, up to 3 of them.
    cost = np.exp(1.5 + 0.3 * read[:, :, 0] - 0.4 * np.minimum(read[:, :, 3], 3))
    cost = np.maximum(np.rint(cost * 4), 1).astype(np.int64)
    numbers = sat_marked.NUMBERS | {"steps": 1500, "batch": 128}
    flat = sat_costed.loss_of(np.zeros(cost.shape), np.log(cost), there)
    weights, loss = sat_marked.fit(read, cost, there, numbers, 0)
    assert flat > 0.05 and loss < flat / 20
    assert weights["marks"].shape == (8, 6)
    assert weights["bias"].shape == weights["out"].shape == (8,)
    # The loss is that of the numbers of the net.
    mine = sat_marked.float_numbers(weights, read)
    assert mine.shape == cost.shape
    assert sat_costed.loss_of(mine, np.log(cost), there) == pytest.approx(loss, rel=1e-9)
    # The score with whole numbers has nearly this loss, in its unit.
    score, unit = sat_marked.whole(weights, numbers["top"], numbers["fine"])
    rough = sat_costed.loss_of(score.numbers(read) / unit, np.log(cost), there)
    assert rough < flat / 10
    # The same numbers give the same weights, and another seed gives other ones.
    again, _ = sat_marked.fit(read, cost, there, numbers, 0)
    assert all(np.array_equal(again[name], weights[name]) for name in weights)
    other, _ = sat_marked.fit(read, cost, there, numbers, 1)
    assert not np.array_equal(other["marks"], weights["marks"])
    # The number of the marks is that of the numbers.
    few, _ = sat_marked.fit(read, cost, there, numbers | {"marks": 3}, 0)
    assert few["marks"].shape == (3, 6)
    # No state: no step.
    none, loss = sat_marked.fit(read[:0], cost[:0], there[:0], numbers, 0)
    assert loss == 0 and none["marks"].shape == (8, 6)


def test_a_score_with_whole_numbers_is_learned_in_turns(monkeypatch):
    formulas = lesson(60)
    calls, real, levels, real_levels = [], sat_costed.costs_of, [], costed.levels_of
    scored_largest = sat_marked.LARGEST

    def costs_of(given, score, seed, numbers, workers=1, states=None):
        calls.append((given, score, seed, numbers, workers))
        return real(given, score, seed, numbers, workers, states=states)

    def levels_of(numbers_of, classes, bins):
        found = real_levels(numbers_of, classes, bins)
        levels.append((numbers_of, classes, bins, found))
        return found

    monkeypatch.setattr(sat_costed, "costs_of", costs_of)
    monkeypatch.setattr(costed, "levels_of", levels_of)
    numbers = {"searched": 50, "states": 120, "tried": 4, "steps": 300, "turns": 3}
    numbers |= {"marks": 6, "classes": 5, "bins": 64}
    score, scores, facts = sat_marked.learned_marks(formulas, 7, **numbers)
    assert len(scores) == len(facts) == 3 and score is scores[-1]
    assert [fact["turn"] for fact in facts] == [0, 1, 2]
    # The searches of the first turn have random guesses, and those of a later turn the
    # guesses of the score of the turn before, with its whole numbers and its levels.
    assert calls[0][1] is None and calls[1][1] is scores[0] and calls[2][1] is scores[1]
    assert [call[2] for call in calls] == [[7, 0], [7, 1], [7, 2]]
    for given, _, _, mine, workers in calls:
        assert len(given) == 50 and workers == 1 and all(one in formulas for one in given)
        assert mine == sat_marked.NUMBERS | numbers
    assert calls[0][0] != calls[1][0]
    for fact, mine, (numbers_of, classes, bins, found) in zip(facts, scores, levels, strict=True):
        assert set(fact) == {
            "turn", "formulas", "guesses", "backs", "kept", "states", "first_guesses",
            "capped", "loss", "flat", "whole", "marks", "classes", "lost", "most",
        }
        assert fact["formulas"] == 50 and fact["states"] == 120
        assert fact["loss"] <= fact["flat"] and fact["whole"] <= fact["flat"]
        # The levels are those of the numbers of the free literals of the states.
        assert (classes, bins) == (5, 64) and len(numbers_of) == 120
        assert np.array_equal(mine.levels, found[0]) and 1 <= len(mine.levels) <= 4
        assert fact["classes"] == len(mine.levels) + 1
        assert fact["marks"] == len(mine.bias) <= 6
        assert np.abs(mine.marks).max() == sat_marked.NUMBERS["top"]
        # The bound of the sums: for the most places of a literal in a formula of the
        # lesson, and for the literals of its largest formula.
        literals = 2 * max(variables for _, variables in formulas)
        assert fact["most"] == mine.most(sat_marked.most_read(formulas), literals)
        assert fact["most"] > mine.most(sat_marked.most_read(formulas)) and literals > 20
        assert 0 < fact["most"] < 2**31 and fact["lost"] >= 0
        # A state has literals of more than one class, in most states.
        spread = [len(set(mine.classes_of(one).tolist())) for one in numbers_of]
        assert np.mean(spread) > 1.2
    # The same numbers give the same scores.
    again, _, facts_again = sat_marked.learned_marks(formulas, 7, **numbers)
    assert facts_again == facts and again.lists() == score.lists()
    with pytest.raises(ValueError, match="The learned guess has no number `turn`"):
        sat_marked.learned_marks(formulas, 7, turn=2)
    # A sum that is too large for a kernel with floats is an error before a number of
    # the score is used: the levels are not asked.
    monkeypatch.setattr(sat_marked, "LARGEST", 10)
    asked = len(levels)
    with pytest.raises(ValueError, match="A sum of the score is too large"):
        sat_marked.learned_marks(formulas, 7, **numbers | {"turns": 1})
    assert len(levels) == asked == 6

    # A turn in which no state has the costs of two first guesses teaches nothing: an
    # error, and no score from the random weights of the start.
    def one_cost(given, score, seed, numbers, workers=1, states=None):
        (read, cost, there), facts = real(given, score, seed, numbers, workers, states=states)
        there[:, 1:] = False
        return (read, cost, there), facts

    monkeypatch.setattr(sat_marked, "LARGEST", scored_largest)
    monkeypatch.setattr(sat_costed, "costs_of", one_cost)
    with pytest.raises(ValueError, match="No state of the turn has the costs of two first"):
        sat_marked.learned_marks(formulas, 7, **numbers | {"turns": 1})
    assert len(levels) == asked


def test_a_learned_score_with_whole_numbers_makes_fewer_guesses():
    """A short training on small formulas, and searches of other and larger formulas."""
    score, _, facts = sat_marked.learned_marks(lesson(), 0, **SHORT)
    assert facts[0]["loss"] < 0.9 * facts[0]["flat"]
    assert facts[0]["whole"] < 0.95 * facts[0]["flat"] and facts[0]["classes"] > 4
    quiz = [(formula, 24) for formula in sat.random_formulas(150, 24, 80, 120, 99)]
    known = {str(formula) for formula, _ in lesson()}
    assert not any(str(formula) in known for formula, _ in quiz)
    first = sat_costed.facts_of(quiz, sat_costed.searches(quiz, None, rule=sat_costed.first_rule))
    mine = sat_costed.facts_of(quiz, sat_costed.searches(quiz, score))
    assert first["answers"] == mine["answers"] and first["wrong"] == mine["wrong"] == 0
    assert first["capped"] == mine["capped"] == 0 and first["formulas"] == 150
    # The score makes under 60% of the guesses of the first rule, and takes fewer back.
    assert mine["guesses"] < 0.6 * first["guesses"] and mine["backs"] < 0.6 * first["backs"]
    # More processes give the same searches.
    assert sat_costed.facts_of(quiz, sat_costed.searches(quiz, score, workers=2)) == mine
