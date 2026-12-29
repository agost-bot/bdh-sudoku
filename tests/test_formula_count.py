"""Tests of the count of the removal of a literal with no sentence (`Problems.ruled` for the
formulas, `sat_answers.cause_roles` with `used`), and of the scripts of the experiment
`experiments/formula_count`."""

import dataclasses
import importlib.util
import json

import numpy as np
import pytest
from test_guess_turns import run
from test_search_sentences import FULL, SHORT, SIZE, made_up, old_falsify, script_of

from bdh_sudoku.backtracking import inner, sat_answers, sentences, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "formula_count"
NAMES = ("alive", "force", "decide", "undecide")


@pytest.fixture(scope="module")
def model():
    """The hand-written model of the small sizes, with the net of the module."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, inner.NET_FORM)


@pytest.fixture(scope="module")
def same():
    """The script `same.py` of the experiment as a module."""
    spec = importlib.util.spec_from_file_location("formula_count_same", FOLDER / "same.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pairs_of(found, literals):
    """The table of the pairs of the causes: True for two literals of one cause."""
    table = np.zeros((literals, literals), dtype=bool)
    for first, second in found:
        table[first, second] = table[second, first] = True
    return table


def test_a_cause_of_a_formula_rules_nothing_out_alone():
    """Two variables and their four answers, as states that a reader can check. The
    literal 0 is the first variable, 1 its opposite, 2 the second variable and 3 its
    opposite. No state of the literals of one variable rules a literal out, and a written
    literal rules out its opposite only. With the two answers in which the variables have
    the same value, a variable with a value rules out a literal of the other one: this
    is what a cause of Sudoku does, and what the answers of the formulas do not have."""
    values = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=bool)
    used = sat_answers.true_literals(values)
    assert used.astype(int).tolist() == [[0, 1, 0, 1], [0, 1, 1, 0], [1, 0, 0, 1], [1, 0, 1, 0]]
    causes = [[0, 1], [2, 3]]
    for left in ([1, 1], [1, 0], [0, 1], [0, 0]):
        state = np.array([left + [1, 1], [1, 1] + left], dtype=bool)
        assert not sentences.ruled_out(state, used).any()
        for each in (False, True):
            assert not sentences.ruled_times(state, causes, used, each=each).any()
    assert sat_answers.written_pairs(used).astype(int).tolist() == [
        [0, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 1], [0, 0, 1, 0],
    ]
    # The first variable is true, and nothing is written.
    state = np.array([[1, 0, 1, 1]], dtype=bool)
    alike = used[[0, 3]]
    assert sentences.ruled_out(state, alike).astype(int).tolist() == [[0, 0, 0, 1]]
    for each in (False, True):
        assert sentences.ruled_times(state, causes, alike, each=each).tolist() == [[0, 0, 0, 1]]
    nothing = np.zeros((1, 4)), np.zeros((1, 2)), np.zeros((1, 2))
    counted = sat_answers.cause_roles(state, *nothing, causes, used=alike)["falsify"]
    assert counted.tolist() == [[0, 0, 0, 1]]
    # The sentence with the table of the same answers needs a written literal.
    never = sat_answers.never_together(values[[0, 3]])
    assert never.astype(int).tolist() == [[0, 1, 0, 1], [1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 1, 0]]
    told = sat_answers.cause_roles(state, *nothing, causes, never=never)["falsify"]
    assert told.tolist() == [[0, 0, 0, 0]]
    assert sat_answers.cause_roles(state, *nothing, causes)["falsify"].tolist() == [[0, 0, 0, 0]]
    # With a guess of the first variable, the two remove the same.
    guess = np.zeros((1, 4)), np.array([[1, 0]]), np.zeros((1, 2))
    full = np.ones((1, 4), dtype=bool)
    for given in ({"never": never}, {"used": alike}):
        removed = sat_answers.cause_roles(full, *guess, causes, **given)["falsify"]
        assert removed.tolist() == [[0, 1, 0, 1]]
    assert sat_answers.cause_roles(full, *guess, causes)["falsify"].tolist() == [[0, 1, 0, 0]]


@pytest.mark.parametrize("size", [SIZE, FULL])
def test_the_count_of_the_removal_is_the_sum_of_the_formulas(size):
    """With answers enough, the count of the removal gives the hand-written sum in each
    state: no cause rules a literal out alone, and a written literal rules out the other
    literal of its variable only. A cause that counts once for each alive literal gives
    the same numbers."""
    quiz, values = sat_answers.planted(400, size, 3)
    found, _ = sat_answers.causes(values)
    assert sorted(found) == sat_answers.known_causes(size.variables)
    used = sat_answers.true_literals(values)
    literals = 2 * size.variables
    states, _ = sat_answers.states(quiz, values, size, 3000, 4, found)
    given = [np.asarray(states[name]) for name in NAMES]
    summed = sat_answers.cause_roles(*given, found)
    old = old_falsify(*given[1:], found, literals)
    assert (summed["falsify"] == old).all() and old.max() > 1
    for each in (False, True):
        counted = sat_answers.cause_roles(*given, found, used=used, each=each)
        assert sorted(summed) == sorted(counted)
        for name in summed:
            assert (summed[name] == counted[name]).all(), name
            assert counted[name].dtype == np.int64
        assert not sentences.ruled_times(given[0], found, used, each=each).any()
    pairs = pairs_of(found, literals)
    assert (sat_answers.written_pairs(used) == pairs).all()
    assert (sat_answers.never_together(values) == pairs).all()
    # A literal that no answer has rules nothing out when it is written: the count says
    # nothing with no answer inside. The table then has a pair in one order only.
    none = used.copy()
    none[:, [0, 1]] = [False, True]
    table = sat_answers.written_pairs(none)
    assert not table[0].any() and table[:, 0].sum() == literals - 1
    with pytest.raises(ValueError, match="The removal has one count"):
        sat_answers.cause_roles(*given, found, never=pairs, used=used)
    for wrong in (used[:, :-1], used[0]):
        with pytest.raises(ValueError, match="The table of the answers of the count has"):
            sat_answers.cause_roles(*given, found, used=wrong)


def test_the_count_removes_more_with_a_rule_between_two_variables():
    """Formulas whose answers have the same value for the first two variables. With a
    guess of the first variable, the count removes what the sentence removes with the
    table of these answers. With a value of the first variable and no written literal,
    the count removes a literal of the second variable, and the sentence removes none."""
    _, values = sat_answers.planted(900, SIZE, 5)
    alike = values[values[:, 0] == values[:, 1]]
    assert 300 < len(alike) < 600
    found = sat_answers.known_causes(SIZE.variables)
    used, never = sat_answers.true_literals(alike), sat_answers.never_together(alike)
    literals = 2 * SIZE.variables
    decide = np.zeros((1, SIZE.variables))
    decide[0, 0] = 1
    nothing = np.zeros((1, literals))
    guess = (np.ones((1, literals)), nothing, decide, np.zeros_like(decide), found)
    assert sat_answers.cause_roles(*guess)["falsify"][0].tolist() == [0, 1] + [0] * 8
    for given in ({"never": never}, {"used": used}, {"used": used, "each": True}):
        removed = sat_answers.cause_roles(*guess, **given)["falsify"][0].tolist()
        assert removed == [0, 1, 0, 1] + [0] * 6
    state = np.ones((1, literals))
    state[0, 1] = 0
    value = (state, nothing, np.zeros_like(decide), np.zeros_like(decide), found)
    assert not sat_answers.cause_roles(*value)["falsify"].any()
    assert not sat_answers.cause_roles(*value, never=never)["falsify"].any()
    for each in (False, True):
        removed = sat_answers.cause_roles(*value, used=used, each=each)["falsify"][0].tolist()
        assert removed == [0, 0, 0, 1] + [0] * 6
    # With each answer, the count removes nothing there.
    whole = sat_answers.true_literals(values)
    assert not sat_answers.cause_roles(*value, used=whole)["falsify"].any()


def falsify_of(roles, found, values):
    """The count of the removal in the states of a lesson, from the answers `values`
    (answers, variables), with the function of the sentences alone."""
    roles = {role: np.asarray(table, dtype=np.int64) for role, table in roles.items()}
    literals = roles["alive"].shape[1]
    written = roles["force"] + sat_answers.guess_marks(
        roles["decide"], roles["undecide"], found, literals
    ).astype(np.int64)
    used = sat_answers.true_literals(values)
    return sentences.ruled_times(roles["alive"], found, used, written, each=inner.RULED_EACH)


def test_a_lesson_of_the_formulas_with_the_count_of_the_removal():
    """The lesson with the count of the removal: the facts of the count, and the roles of
    the lesson with the hand-written sum if the answers are enough. With few answers, the
    targets are those of the count, in the training from its answers and in the test from
    the answers of the formulas of the test."""
    record = dataclasses.replace(inner.PROBLEMS["sat"], ruled=True)
    plain = inner._formula_lesson(SIZE, 300, 4000, 1000, 21)
    whole = inner._formula_lesson(SIZE, 300, 4000, 1000, 21, record)
    same = {"alone": 0, "pairs": 5, "outside": 0, "most": 4, "differ": 0}
    assert "ruled" in whole["facts"] and "ruled" in whole["facts"]["check"]
    assert whole["facts"]["ruled"] == {"answers": 32, "on": 6206} | same
    assert whole["facts"]["check"]["ruled"] == {"answers": 30, "on": 1207} | same
    assert list(whole["facts"]["ruled"]) == [
        "answers", "alone", "pairs", "outside", "on", "most", "differ",
    ]
    assert "ruled" not in plain["facts"] and "ruled" not in plain["facts"]["check"]
    assert "together" not in whole["facts"] and "together" not in whole["facts"]["check"]
    assert sorted(whole) == sorted(plain)
    for name in ("roles", "fresh"):
        assert sorted(whole[name]) == sorted(plain[name])
        for role, table in plain[name].items():
            mine = np.asarray(whole[name][role])
            assert mine.dtype == np.asarray(table).dtype, (name, role)
            assert (mine == np.asarray(table)).all(), (name, role)
    assert int((np.asarray(whole["roles"]["falsify"]) > 0).sum()) == 6206
    # A lesson of 10 formulas, with 9 different answers: its count has two pairs that are
    # no rule, and causes that rule a literal out alone. Its test has 2 formulas with the
    # same answer, and the count of this one answer.
    few = inner._formula_lesson(SIZE, 10, 400, 100, 0, record)
    assert few["facts"]["ruled"] == {
        "answers": 9, "alone": 623, "pairs": 7, "outside": 2, "on": 1293, "most": 7,
        "differ": 796,
    }
    assert few["facts"]["check"]["ruled"] == {
        "answers": 1, "alone": 491, "pairs": 25, "outside": 20, "on": 496, "most": 12,
        "differ": 544,
    }
    found = inner.formula_causes(SIZE, 10, 0)
    assert found["causes"] == few["causes"] == sat_answers.known_causes(SIZE.variables)
    assert len(found["values"]) == 10 and len(found["fresh_values"]) == 2
    summed = inner._formula_lesson(SIZE, 10, 400, 100, 0)
    for name, values in (("roles", found["values"]), ("fresh", found["fresh_values"])):
        mine = np.asarray(few[name]["falsify"])
        assert (mine == falsify_of(few[name], few["causes"], values)).all()
        differ = few["facts"]["ruled" if name == "roles" else "check"]
        differ = differ["ruled"]["differ"] if name == "fresh" else differ["differ"]
        assert int((mine != np.asarray(summed[name]["falsify"])).sum()) == differ
        for role, table in summed[name].items():
            assert role == "falsify" or (np.asarray(few[name][role]) == table).all()
    # The count of the lesson is not that of the test: a rule that 9 answers have by
    # chance is wrong for the test.
    other = falsify_of(few["fresh"], few["causes"], found["values"])
    assert (other != np.asarray(few["fresh"]["falsify"])).any()
    # With the answers of `together`, the count has them too: 500 more, and the targets
    # of the training are the hand-written sum. The table of the pairs has its facts and
    # its check, and no target reads it.
    drawn = []

    def counted(size, seed):
        drawn.append((size, seed))
        return sat_answers.planted(500, size, seed + 7)[1]

    both = dataclasses.replace(record, together=counted)
    enough = inner._formula_lesson(SIZE, 10, 400, 100, 0, both)
    assert drawn == [(SIZE, 0)]
    assert enough["facts"]["together"] == {"answers": 510, "pairs": 5, "outside": 0}
    assert enough["facts"]["check"]["together"] == 0
    on = int((np.asarray(summed["roles"]["falsify"]) > 0).sum())
    assert enough["facts"]["ruled"] == {"answers": 32, "on": on} | same and on == 628
    assert enough["facts"]["check"]["ruled"] == few["facts"]["check"]["ruled"]
    assert (np.asarray(enough["roles"]["falsify"]) == summed["roles"]["falsify"]).all()
    assert (np.asarray(enough["fresh"]["falsify"]) == few["fresh"]["falsify"]).all()
    # A lesson that fails before its states has no count.
    unfit = dataclasses.replace(both, misfits=lambda values, found, size: len(values) == 500)
    assert "do not fit" in inner._formula_lesson(SIZE, 10, 400, 100, 0, unfit)["failed"]


def test_the_chain_writes_of_the_formulas_learns_the_count_of_the_removal(
    model, same, monkeypatch, capsys
):
    """The chain `writes` of the formulas trained on the processor with the count of the
    removal. Its tables give each example, and each target of the teacher after it, and
    they are the hand-written ones. The script of the counts has the lesson of this
    training for the seed of the training."""
    record = dataclasses.replace(inner.PROBLEMS["sat"], ruled=True)
    chain = next(chain for chain in inner.ANSWER_FORMULAS if chain.name == "writes")
    numbers = SHORT | {"few": 5_000}
    learned, (fact,) = inner.train(
        SIZE, model, ("sat",), {"sat": (chain,)}, problems={"sat": record}, seed=1, **numbers
    )
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    for told in (fact["answers"]["ruled"], fact["answers"]["check"]["ruled"]):
        assert (told["alone"], told["pairs"], told["outside"], told["differ"]) == (0, 5, 0, 0)
        assert told["on"] > 1000 and told["most"] > 1
    assert fact["answers"]["ruled"]["answers"] == 32
    assert "together" not in fact["answers"]
    assert fact["teacher_examples"] > 20_000 and fact["teacher_wrong_examples"] == 0
    hand = trained.hand(model, "sat", trained.block_of("sat", "writes"))
    assert np.array_equal(np.asarray(learned["sat", "writes"]), hand)
    arguments = ("size=small", "seeds=1", "lesson=300", "random=20000", "few=5000")
    _, line = run(same, monkeypatch, capsys, *arguments)
    line, told = json.loads(line), fact["answers"]["ruled"]
    assert (line["states"], line["on"], line["most"]) == (25_000, told["on"], told["most"])
    assert (line["different"], line["pairs"], line["differ"]) == (32, 5, 0)


def test_the_argument_ruled_of_the_script_of_the_formulas(monkeypatch, capsys):
    """With `ruled=1`, the script gives a training the problems with the count of the
    removal, and with `together` its answers more too. Without it, the call is that of
    the earlier runs."""
    train = script_of("formula_answers", "formula_count_formulas")
    fact = {"chain": "writes", "method": "shared", "source": "answers", "exact": False}
    fact |= {"seconds": 1.5, "failed": "made up"}
    count = {"answers": 30, "alone": 0, "pairs": 5, "outside": 0, "on": 7, "most": 2, "differ": 0}
    told = {"causes": 5, "known": True, "ruled": count}
    told["check"] = {"ruled": count | {"answers": 6}}
    calls = []
    monkeypatch.setattr(inner, "train", made_up(calls, [fact | {"answers": told}]))
    arguments = ("seeds=4", "lesson=30", "random=7", "few=9", "chains=writes")
    head, line = run(train, monkeypatch, capsys, *arguments, "ruled=1")
    assert head.endswith("lesson 30, compare 0, chains writes, ruled 1")
    line = json.loads(line)
    assert line["ruled"] == count and line["check_ruled"] == count | {"answers": 6}
    assert "together" not in line and "check_together" not in line
    assert list(line)[:9] == [
        "seed", "chain", "method", "source", "causes", "known", "ruled", "check_ruled", "exact",
    ]
    ((size, tasks, chains, options),) = calls
    assert size == SIZE and tasks == ("sat",) and list(options["problems"]) == ["sat"]
    record = options.pop("problems")["sat"]
    assert options == {"searches": 30, "seed": 4, "device": "cpu", "random": 7, "few": 9}
    assert record.ruled is True and record.together is None
    assert dataclasses.replace(record, ruled=False) == inner.PROBLEMS["sat"]
    # With the answers of `together`: both in one record.
    calls.clear()
    head, _ = run(train, monkeypatch, capsys, *arguments, "ruled=1", "together=2000")
    assert head.endswith("chains writes, together 2000, ruled 1")
    record = calls[0][3]["problems"]["sat"]
    assert record.ruled is True and record.together is not None
    more = record.together(SIZE, 11)
    assert (more == sat_answers.planted(2000, SIZE, 18)[1]).all()
    assert dataclasses.replace(record, ruled=False, together=None) == inner.PROBLEMS["sat"]
    # Without the argument, and with 0: no problems, and a line with no count.
    plain = dict(fact, answers={"causes": 5, "known": True, "check": {}})
    for given in ((), ("ruled=0",)):
        calls.clear()
        monkeypatch.setattr(inner, "train", made_up(calls, [plain]))
        head, line = run(train, monkeypatch, capsys, *arguments, *given)
        assert head.endswith("lesson 30, compare 0, chains writes")
        assert "problems" not in calls[0][3] and "ruled" not in json.loads(line)
    calls.clear()
    for wrong in ("ruled=2", "ruled=yes", "ruled=-1", "ruled="):
        with pytest.raises(SystemExit, match="The argument `ruled` is 0 or 1."):
            run(train, monkeypatch, capsys, wrong)
    assert not calls


def test_the_script_that_counts_the_targets(same, monkeypatch, capsys):
    """`same.py` with a small lesson: with each answer of the lesson, no target of the
    count is another one than that of the sum. With 5 answers, the numbers of a line are
    those of the three forms of the removal in the states of the lesson. With one
    answer, the count has no answer with half of the literals, and it is below the sum
    where one of them is written."""
    arguments = ("size=small", "seeds=3", "lesson=300", "random=4000", "few=1000")
    head, *lines = run(same, monkeypatch, capsys, *arguments, "answers=300,5,1")
    assert head == "small size, 5 variables, {'random': 4000, 'few': 1000}, lesson 300"
    whole, few, one = (json.loads(line) for line in lines)
    assert list(whole) == [
        "seed", "answers", "different", "absent", "states", "targets", "on", "alone",
        "pairs", "outside", "most", "differ", "above", "below", "sentence", "apart",
        "seconds",
    ]
    assert (whole["absent"], one["absent"], one["different"], one["answers"]) == (0, 5, 1, 1)
    assert one["below"] > 0 and one["above"] > 0
    # The lesson of the seed 3 of a training: the formulas are the third task.
    assert same.LESSON_SEED == 20 and shared.TASKS[2] == "sat"
    found = inner.formula_causes(SIZE, 300, 23)
    causes = found["causes"]
    roles = inner._formula_roles(SIZE, found["quiz"], found["values"], causes, 4000, 1000, 23)
    given = [np.asarray(roles[name]) for name in NAMES]
    old = old_falsify(*(table.astype(np.int64) for table in given[1:]), causes, 10)
    fixed = {"seed": 3, "states": 5000, "targets": 50_000, "on": int((old > 0).sum())}
    zero = {"alone": 0, "outside": 0, "differ": 0, "above": 0, "below": 0, "sentence": 0}
    assert {key: whole[key] for key in fixed} == fixed and fixed["on"] > 5000
    assert {key: whole[key] for key in zero} == zero and whole["apart"] == 0
    assert (whole["answers"], whole["different"], whole["pairs"]) == (300, 32, 5)
    assert whole["most"] == old.max() == 5
    # The line of 5 answers, with the functions of the sentences alone.
    values = np.asarray(found["values"], dtype=bool)[:5]
    used = sat_answers.true_literals(values)
    count = falsify_of(roles, causes, values).astype(np.int64)
    never = sat_answers.never_together(values)
    written = given[1].astype(np.int64) + sat_answers.guess_marks(
        given[2], given[3], causes, 10
    ).astype(np.int64)
    sentence = written @ never.astype(np.int64)
    alone = sentences.ruled_times(given[0], causes, used, each=inner.RULED_EACH)
    pairs = sat_answers.written_pairs(used)
    pairs = pairs | pairs.T
    outside = pairs & ~pairs_of(causes, 10)
    expected = fixed | {"answers": 5, "different": len(np.unique(values, axis=0))}
    expected["absent"] = 10 - int(used.any(axis=0).sum())
    assert expected["absent"] in (0, 1, 2)
    expected |= {"alone": int((alone > 0).sum()), "pairs": int(pairs.sum()) // 2}
    expected |= {"outside": int(outside.sum()) // 2, "differ": int((count != old).sum())}
    expected["most"] = int(count.max())
    expected |= {"above": int((count > old).sum()), "below": int((count < old).sum())}
    expected |= {"sentence": int((sentence != old).sum())}
    expected |= {"apart": int((count != sentence).sum())}
    assert {key: few[key] for key in expected} == expected
    assert few["differ"] == few["above"] + few["below"] > 0
    assert min(few["alone"], few["outside"], few["sentence"], few["apart"]) > 0
    # A cause counts once for each of its literals that is alive, as in a lesson: with
    # one answer, the largest target is above that of a cause which counts once.
    each = falsify_of(roles, causes, values[:1]).astype(np.int64)
    first = sat_answers.true_literals(values[:1])
    once = sat_answers.cause_roles(*given, causes, used=first)["falsify"]
    assert one["most"] == each.max() > once.max() > old.max()
    assert (one["differ"], one["below"]) == (int((each != old).sum()), int((each < old).sum()))
    # Without `answers`: each answer of the lesson.
    _, line = run(same, monkeypatch, capsys, *arguments)
    line = json.loads(line)
    assert {key: line[key] for key in line if key != "seconds"} == {
        key: whole[key] for key in whole if key != "seconds"
    }
    # A lesson that fails has its reason, and no count.
    _, line = run(same, monkeypatch, capsys, "seeds=0", "lesson=1")
    assert sorted(json.loads(line)) == ["failed", "seed"]


@pytest.mark.parametrize(
    "arguments, reason",
    [
        (("size=large",), "The argument `size` is small or full."),
        (("size=small", "size=full"), "The argument `size` is there twice."),
        (("steps=3",), "The script has no argument `steps`."),
        (("seeds",), "An argument is key=value."),
        (("seeds=one",), "A number of an argument is a whole number."),
        (("answers=2.5",), "A number of an argument is a whole number."),
        (("seeds=0,-1",), "The argument `seeds` is 0 or more."),
        (("few=-1",), "The argument `few` is 0 or more."),
        (("lesson=0",), "The argument `lesson` is 1 or more."),
        (("random=0",), "The argument `random` is 1 or more."),
        (("answers=0",), "A number of the argument `answers` is from 1 to `lesson`."),
        (("lesson=20", "answers=10,21"), "A number of the argument `answers` is from 1 to"),
    ],
)
def test_a_wrong_argument_of_the_script_that_counts(same, monkeypatch, capsys, arguments, reason):
    """A wrong argument ends the script with its reason, before a lesson is made."""

    def no_lesson(*given, **named):
        raise AssertionError("The script made a lesson with a wrong argument.")

    monkeypatch.setattr(inner, "formula_causes", no_lesson)
    with pytest.raises(SystemExit) as error:
        run(same, monkeypatch, capsys, *arguments)
    assert str(error.value).startswith(reason)
