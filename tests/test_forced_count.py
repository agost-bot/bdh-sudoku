"""Tests of the count of the forced candidates (`sentences.forced`), of the states and the
sites that a lesson of Sudoku has for it (`inner.Problems.forced`, `inner.PLACE_NAKED`), and
of the script of the experiment `experiments/forced_count`."""

import dataclasses
import importlib.util
import itertools
import json

import numpy as np
import pytest
from test_guess_turns import run

from bdh_sudoku.backtracking import answers, inner, sentences, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "forced_count"
SIZE = inner.SMALL_SIZES
FULL = shared.Sizes(3, **shared.BASE)
RECORD = dataclasses.replace(inner.PROBLEMS["sudoku"], forced=True)


@pytest.fixture(scope="module")
def model():
    """The hand-written model of the small sizes, with the net of the module."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, inner.NET_FORM)


@pytest.fixture(scope="module")
def script():
    """The script `train.py` of the experiment as a module."""
    spec = importlib.util.spec_from_file_location("forced_count_train", FOLDER / "train.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def no_sentence(*given, **named):
    raise AssertionError("A lesson of the count read the first sentence.")


def table_of(grids, side):
    """Return answers of Sudoku as a table (answers, candidates) of True and False."""
    return answers.one_hot(np.asarray(grids), side).reshape(len(grids), -1).astype(bool)


def cells_of(found, side):
    """Return the causes that are a place of an answer, in the order of the places."""
    place = sentences.one_place(found, np.arange(side**3) // side)
    return sorted(sorted(cause) for cause, here in zip(found, place, strict=True) if here)


# The count.


def test_the_count_of_the_forced_candidates_in_states_that_a_person_can_read():
    """Four candidates in two causes: 0 and 1, and 2 and 3. An answer has one of each."""

    def table(*some):
        out = np.zeros((len(some), 4), dtype=bool)
        for number, answer in enumerate(some):
            out[number, list(answer)] = True
        return out

    def forced(state, used):
        return sentences.forced(np.array([state], dtype=bool), used)[0].astype(int).tolist()

    causes = sentences.members([[0, 1], [2, 3]], 4)

    def single(state):
        return (sentences.single(np.array([state]), causes)[0] > 0).astype(int).tolist()

    every = table((0, 2), (0, 3), (1, 2), (1, 3))
    # The candidate 1 is gone: each of the two answers inside has the candidate 0.
    assert forced((1, 0, 1, 1), every) == [1, 0, 0, 0]
    assert forced((1, 0, 0, 1), every) == [1, 0, 0, 1]
    assert forced((1, 1, 1, 1), every) == [0, 0, 0, 0]
    # With each answer that the two causes allow, the count is the sentence in each state
    # with an answer inside. With no answer inside, the count forces no candidate.
    dead = 0
    for state in itertools.product([0, 1], repeat=4):
        inside = bool(sentences.inside(np.array([state], dtype=bool), every)[0])
        assert forced(state, every) == (single(state) if inside else [0, 0, 0, 0])
        dead += not inside
    assert dead == 7
    assert forced((0, 0, 1, 0), every) == [0, 0, 0, 0] and single((0, 0, 1, 0)) == [0, 0, 1, 0]
    # Too few answers. Each answer with the candidate 1 has the candidate 2: the count
    # forces both, and the sentence only the one that is left of its cause.
    few = table((0, 2), (0, 3), (1, 2))
    assert forced((0, 1, 1, 1), few) == [0, 1, 1, 0] and single((0, 1, 1, 1)) == [0, 1, 0, 0]
    # No answer has the candidate 1: the count never forces it.
    less = table((0, 2), (0, 3))
    assert forced((0, 1, 1, 1), less) == [0, 0, 0, 0]
    assert all(forced(state, less)[1] == 0 for state in itertools.product([0, 1], repeat=4))
    # With one answer inside, each candidate of the answer is forced.
    assert forced((1, 1, 1, 1), table((0, 3))) == [1, 0, 0, 1]
    assert forced((0, 1, 1, 1), table((0, 3))) == [0, 0, 0, 0]
    # A number above 0 is a candidate that is alive, and no state gives no line.
    loose = sentences.forced(np.array([[2.0, 0.0, 0.5, 0.0]]), every)
    assert loose.tolist() == [[True, False, True, False]] and loose.dtype == bool
    assert sentences.forced(np.zeros((0, 4)), every).shape == (0, 4)


def slow_forced(alive, used):
    """The count of the forced candidates with loops over the states and the answers."""
    out = np.zeros(alive.shape, dtype=bool)
    inside = []
    for state, line in enumerate(alive):
        within = [answer for answer in used if not (answer & ~line).any()]
        inside.append(len(within))
        for candidate in range(alive.shape[1]):
            every = all(answer[candidate] for answer in within)
            out[state, candidate] = bool(line[candidate] and within and every)
    return out, inside


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_the_count_of_the_forced_candidates_is_its_loop(seed):
    rng = np.random.default_rng(seed)
    width = 12
    alive = rng.random((400, width)) < rng.uniform(0.4, 1.0, size=(400, 1))
    used = rng.random((7, width)) < 0.3
    # Each answer has a candidate: an answer with none would be inside each state.
    used[:, seed] = True
    slow, inside = slow_forced(alive, used)
    assert (sentences.forced(alive, used) == slow).all()
    # The size of a part changes no number.
    assert (sentences.forced(alive, used, part=7) == slow).all()
    assert (sentences.forced(alive, used, part=1) == slow).all()
    # States with no answer inside, with one, and with more.
    assert min(inside.count(0), inside.count(1), sum(count > 1 for count in inside)) > 20
    assert 0 < slow.sum() and not slow[np.array(inside) == 0].any()
    assert (sentences.inside(alive, used) == (np.array(inside) > 0)).all()


def test_the_states_with_a_part_of_a_cause():
    found = [[0, 3, 4], [1, 6, 2]]
    states = answers.subset_states(found, 8)
    assert states.shape == (16, 8) and states.dtype == bool
    slow = []
    for cause in found:
        for subset in itertools.product([False, True], repeat=3):
            line = [True] * 8
            for candidate, here in zip(cause, subset, strict=True):
                line[candidate] = here
            slow.append(line)
    assert states.tolist() == slow
    # The first state of a cause has none of its candidates, and the last one has each:
    # the state with each candidate is there once for each cause.
    assert states[0].tolist() == [False, True, True, False, False, True, True, True]
    assert states[7].all() and states[15].all()
    assert len({tuple(line) for line in states.tolist()}) == 15
    # The candidates that are not of the cause are alive in each state of it.
    assert states[:8][:, [1, 2, 5, 6, 7]].all() and states[8:][:, [0, 3, 4, 5, 7]].all()
    assert answers.subset_states(([5],), 6).tolist() == [[True] * 5 + [False], [True] * 6]
    for wrong, text in (
        ([], "need one cause or more"),
        ([[0, 1], [2]], "the same number of candidates in each"),
        ([list(range(13))], "A cause has 13 candidates"),
    ):
        with pytest.raises(ValueError, match=text):
            answers.subset_states(wrong, 20)
    assert answers.SUBSET_MOST == 12
    assert answers.subset_states([list(range(12))], 12).shape == (4096, 12)


def test_the_count_is_the_first_sentence_in_the_states_of_one_cause():
    """In the states with a part of one cause of Sudoku, the count of the answers of 300
    puzzles forces the candidates that the first sentence names, for the cells and for
    each other cause. With the answers of 30 puzzles it does not."""
    order, side = 2, 4
    found = answers.known_causes(order)
    table = sentences.members(found, side**3)
    cells = cells_of(found, side)
    assert cells == [[cell * side + digit for digit in range(side)] for cell in range(16)]
    used = table_of(answers.puzzles_of(order, 300, 0)[1], side)
    assert len(np.unique(used, axis=0)) == 92
    states = answers.subset_states(cells, side**3)
    counted = sentences.forced(states, used)
    assert (counted == (sentences.single(states, sentences.members(cells, side**3)) > 0)).all()
    assert (counted == (sentences.single(states, table) > 0)).all()
    assert (len(states), int(counted.sum())) == (256, 64)
    # One target of 1 for each neuron: the state with this candidate alone in its cell.
    assert counted.sum(axis=0).tolist() == [1] * 64
    alone = states.reshape(16, 16, 16, 4).sum(axis=3)[np.arange(16), :, np.arange(16)] == 1
    assert (counted.reshape(16, 16, 64).any(axis=2) == alone).all()
    every = answers.subset_states(found, side**3)
    wide = sentences.forced(every, used)
    assert (wide == (sentences.single(every, table) > 0)).all()
    assert (len(every), int(wide.sum())) == (1024, 256)
    few = table_of(answers.puzzles_of(order, 30, 0)[1], side)
    assert len(np.unique(few, axis=0)) == 25
    other = sentences.forced(states, few) != (sentences.single(states, table) > 0)
    assert int(other.sum()) == 5
    assert int((sentences.forced(every, few) != (sentences.single(every, table) > 0)).sum()) == 20


def but_check(facts):
    """The facts of a lesson without those of its test."""
    return {key: value for key, value in facts.items() if key != "check"}


def test_the_count_is_not_the_first_sentence_in_the_states_of_a_lesson():
    """In a random state with the answer of its puzzle inside, the count forces each
    candidate that the sentence names, and more. In an end that is not the answer, it
    forces none."""
    order, side = 2, 4
    quiz, grids = answers.puzzles_of(order, 300, 0)
    used = table_of(grids, side)
    table = sentences.members(answers.known_causes(order), side**3)
    alive, _ = answers.random_states(quiz, grids, order, 600, 1)
    flat = alive.reshape(len(alive), -1)
    kind = answers.kinds(len(flat))
    counted, said = sentences.forced(flat, used), sentences.single(flat, table) > 0
    sound, ends = kind == 0, kind == 2
    assert sentences.inside(flat[sound], used).all() and sound.sum() == ends.sum() == 200
    assert (counted[sound] >= said[sound]).all()
    assert counted[sound].sum() > said[sound].sum() > 0
    assert not sentences.inside(flat[ends], used).any() and not counted[ends].any()
    assert said[ends].sum() > 0
    # With one answer inside, each of its candidates is forced: one for each cell.
    inside = (~flat[sound]).astype(np.float32) @ np.unique(used, axis=0).T.astype(np.float32) == 0
    one = inside.sum(axis=1) == 1
    assert 0 < one.sum() < len(one)
    assert (counted[sound][one].sum(axis=1) == 16).all()
    assert (counted[sound][~one].sum(axis=1) < 16).all()
    # Some of these states have two digits or more in each cell: no candidate is alone in
    # its cell, and the count still names the 16 candidates of the one answer.
    more, _ = answers.random_states(quiz, grids, order, 6000, 1)
    more = more.reshape(len(more), -1)
    unique = np.unique(used, axis=0).astype(np.float32)
    within = ((~more).astype(np.float32) @ unique.T == 0).sum(axis=1)
    wide = more.reshape(-1, 16, 4).sum(axis=2).min(axis=1) >= 2
    some = more[(within == 1) & wide]
    assert 10 < len(some) < 100
    cells = sentences.members(cells_of(answers.known_causes(order), side), side**3)
    assert not (sentences.single(some, cells) > 0).any()
    assert (sentences.forced(some, used).sum(axis=1) == 16).all()
    # The lesson has a part of the answers of the small grid, which has 288 of them.
    every = table_of(answers.puzzles_of(order, 2000, 0)[1], side)
    assert len(unique) == 92 and len(np.unique(every, axis=0)) == 96


# The sites.


def test_the_places_of_an_answer_are_the_sites(model):
    """The causes that are a place of an answer give the sites "cells" of the order of the
    neurons, in each order of the causes and of their candidates."""
    assert inner.PLACE_NAKED == dataclasses.replace(inner.ANSWER_NAKED, sites="places")
    assert (inner.ANSWER_NAKED.sites, inner.ANSWER_NAKED.source) == ("one", "answers")
    sizes = inner.sizes_of(model, "sudoku")
    layout = inner.Layout("sudoku", inner.PLACE_NAKED, sizes, 1)
    inner._answer_form("sudoku", inner.PLACE_NAKED, sizes, 1)
    found = answers.known_causes(2)
    counted = inner._counted_sites(layout, 16, False)
    rng = np.random.default_rng(0)
    mixed = [[int(k) for k in rng.permutation(found[n])] for n in rng.permutation(len(found))]
    for causes in (found, mixed):
        sites, reason = inner._place_sites(layout, causes, 4)
        assert reason is None and sites.spots.tolist() == counted.spots.tolist()
        assert sorted(sites.site) == sorted(counted.site) == ["cand", "naked"]
        for name in ("cand", "naked"):
            assert sites.site[name].tolist() == counted.site[name].tolist()
            assert sites.kind[name].tolist() == counted.kind[name].tolist()
        assert sites.site["cand"].tolist() == [k // 4 for k in range(64)]
        assert sites.kind["naked"].tolist() == [k % 4 for k in range(64)]
    # With these sites, a neuron reads the candidates of its own cell only, and a cell has
    # the weights of each other cell: one weight for each pair of digits.
    for order, side in ((2, 4), (3, 9)):
        built = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, order,
                             inner.NET_FORM)
        wide = inner.Layout("sudoku", inner.PLACE_NAKED, inner.sizes_of(built, "sudoku"), 1)
        sites, _ = inner._place_sites(wide, answers.known_causes(order), side)
        ties, _, _ = inner._ties(wide, sites, "cpu")
        assert sorted(ties) == ["naked"] and ties["naked"].shape == (side**3, side**3)
        classes = ties["naked"].ids.reshape(side**3, side**3).numpy()
        cell = np.arange(side**3) // side
        own = cell[:, None] == cell[None, :]
        assert ties["naked"].classes == side * side
        assert ((classes < side * side) == own).all()
        digit = np.arange(side**3) % side
        pair = digit[:, None] * side + digit[None, :]
        assert len({(int(a), int(b)) for a, b in zip(classes[own], pair[own])}) == side * side
    # A group with another number of neurons than the candidates has no sites.
    guess = next(chain for chain in inner.ANSWER_CHAINS["sudoku"] if chain.name == "conflict")
    wide = inner.Layout("sudoku", dataclasses.replace(guess, sites="places"), sizes, 4)
    sites, _ = inner._place_sites(wide, found, 4)
    assert sorted(sites.site) == ["cand"] and wide.width["sound"] == 1
    # Causes that give no sites, and their reasons.
    cells = cells_of(found, 4)
    others = [cause for cause in found if cause not in cells]
    for causes, text in (
        (others, "No cause of the answers is a place of an answer."),
        (
            [*cells[1:], cells[0][:3]],
            "The causes that are a place do not have the same number of candidates.",
        ),
        (cells[1:], "A candidate is not in exactly one cause that is a place."),
        ([*cells, [0, 1, 2, 3]], "A candidate is not in exactly one cause that is a place."),
    ):
        try:
            made = inner._place_sites(layout, causes, 4)
        except ValueError as error:
            made = ("an error", str(error))
        assert made == (None, text)
    given = {"cand": np.ones((3, 64), dtype=np.int8)}
    targets = {"naked": np.zeros((3, 64), dtype=np.int8)}
    sites, more, goals, facts = inner.sites_of("sudoku", SIZE, layout, given, targets, causes=found)
    assert facts == {"sites": 16} and more is given and goals is targets
    assert sites.site["cand"].tolist() == counted.site["cand"].tolist()
    none = inner.sites_of("sudoku", SIZE, layout, given, targets, causes=others)
    assert none[0] is None
    assert none[3] == {"failed": "No cause of the answers is a place of an answer."}
    with pytest.raises(ValueError, match="come from the causes of the answers of a lesson"):
        inner.sites_of("sudoku", SIZE, layout, given, targets)
    # The maze and the formulas have no such sites.
    for task, chain in (("sat", inner.ANSWER_FORMULAS[2]), ("maze", inner.ANSWER_MAZE[1])):
        other = dataclasses.replace(chain, sites="places")
        with pytest.raises(ValueError):
            inner._answer_form(task, other, inner.sizes_of(model, task), 1)


# The lesson.


def test_the_states_and_the_targets_of_the_count(monkeypatch):
    """The lesson of the count: the states of each place, with the count of the answers of
    the lesson as the targets, and those of other answers for the test. No line of it
    reads the first sentence."""
    order, side = 2, 4
    _, grids = answers.puzzles_of(order, 300, 0)
    _, others = answers.puzzles_of(order, 60, 5)
    found = answers.known_causes(order)
    monkeypatch.setattr(sentences, "single", no_sentence)
    made = inner._forced_states(order, found, grids, others)
    with pytest.raises(AssertionError, match="read the first sentence"):
        answers.cause_roles(*(np.ones((1, 64), dtype=np.int8),) * 3, found, order)
    monkeypatch.undo()
    assert sorted(made) == ["facts", "fresh", "roles"]
    states = answers.subset_states(cells_of(found, side), side**3)
    for name, some in (("roles", grids), ("fresh", others)):
        assert sorted(made[name]) == ["cand", "naked"]
        assert (made[name]["cand"] == states).all()
        assert (made[name]["naked"] == sentences.forced(states, table_of(some, side))).all()
        assert made[name]["naked"].shape == (256, 64)
    first = {"places": 16, "states": 256, "on": 64}
    different = len(np.unique(table_of(others, side), axis=0))
    assert made["facts"] == [first | {"answers": 92}, first | {"answers": different}]
    # The count reads the answers: with one answer, each candidate of it is forced in
    # each state that has it, 8 of the 16 states of each cell.
    one = inner._forced_states(order, found, grids[:1], others)
    assert one["facts"][0] == {"places": 16, "states": 256, "on": 16 * 8 * 16, "answers": 1}
    assert one["facts"][1] == made["facts"][1]
    assert (one["roles"]["cand"] == states).all()
    # The causes give the places only, in each order.
    mixed = [found[number] for number in np.random.default_rng(1).permutation(len(found))]
    again = inner._forced_states(order, mixed, grids, others)
    assert (again["roles"]["naked"] == made["roles"]["naked"]).all()
    # Causes with no place, and places with too many candidates for the states.
    others_only = [cause for cause in found if cause not in cells_of(found, side)]
    reason = {"failed": "No cause of the answers is a place of an answer."}
    assert inner._forced_states(order, others_only, grids, others) == reason
    monkeypatch.setattr(answers, "SUBSET_MOST", 3)
    failed = inner._forced_states(order, found, grids, others)
    assert sorted(failed) == ["failed"] and failed["failed"].startswith("A cause has 4 candidates")


def test_a_lesson_of_sudoku_with_the_count(model):
    """The lesson with the count of the problems: a chain that learns `naked` gets the
    states of the places only, and each other chain the lesson of before."""
    plain = inner._answer_lesson(SIZE, 300, 900, 60, 2)
    whole = inner._answer_lesson(SIZE, 300, 900, 60, 2, problems=RECORD)
    assert "forced" not in plain and "forced" not in plain["facts"]
    assert sorted(whole) == sorted([*plain, "forced"])
    assert whole["facts"]["forced"] == {"places": 16, "states": 256, "on": 64, "answers": 93}
    assert whole["facts"]["check"]["forced"]["on"] == 64
    assert whole["facts"]["check"]["forced"]["answers"] == 45
    rest = {key: value for key, value in whole["facts"].items() if key != "forced"}
    assert but_check(rest) == but_check(plain["facts"])
    # The roles of the other states did not change.
    for name in ("roles", "fresh"):
        assert sorted(whole[name]) == sorted(plain[name]) == sorted(inner.ANSWER_ROLES)
        for role, values in plain[name].items():
            assert (whole[name][role] == values).all()
    sizes = inner.sizes_of(model, "sudoku")
    chains = {chain.name: chain for chain in inner.ANSWER_CHAINS["sudoku"]}
    for chain in (inner.PLACE_NAKED, inner.ANSWER_NAKED):
        layout = inner.Layout("sudoku", chain, sizes, 1)
        cut = inner._lesson_of(whole, layout)
        assert cut["roles"] is whole["forced"]["roles"]
        assert cut["fresh"] is whole["forced"]["fresh"]
        assert sorted(cut["roles"]) == ["cand", "naked"] and len(cut["roles"]["cand"]) == 256
        assert cut["causes"] == whole["causes"] and cut["facts"] == whole["facts"]
        given, targets = inner.examples(layout, cut["roles"])
        assert (given["cand"] == whole["forced"]["roles"]["cand"]).all()
        assert int(targets["naked"].sum()) == 64
        # Without the count, the chain has the states of the lesson of before.
        old = inner._lesson_of(plain, layout)
        assert len(old["roles"]["cand"]) == 960 and "sound" in old["roles"]
    for name in ("writes", "conflict"):
        layout = inner.Layout("sudoku", chains[name], sizes, 4)
        cut, old = inner._lesson_of(whole, layout), inner._lesson_of(plain, layout)
        assert len(cut["roles"]["cand"]) == 960
        assert all((cut["roles"][role] == old["roles"][role]).all() for role in old["roles"])
    # The chain `writes` reads `naked`: there it is an input, with the sentence as before.
    assert "naked" in inner._needed(inner.Layout("sudoku", chains["writes"], sizes, 4))
    # A chain that learns `naked` and another role has no states of the count.
    both = inner.Chain("both", (), ("naked", "sound"), method="shared", sites="one")
    both = dataclasses.replace(both, source="answers")
    with pytest.raises(ValueError, match="The chain both learns `naked` and has other roles"):
        inner._lesson_of(whole, inner.Layout("sudoku", both, sizes, 1))
    cut = inner._lesson_of(plain, inner.Layout("sudoku", both, sizes, 1))
    assert len(cut["roles"]["cand"]) == 960
    # A lesson whose count has no states: the reason is that of the chain.
    layout = inner.Layout("sudoku", inner.PLACE_NAKED, sizes, 1)
    failed = whole | {"forced": {"failed": "made up"}}
    assert inner._lesson_of(failed, layout) == {"failed": "made up", "facts": whole["facts"]}
    assert len(inner._lesson_of(failed, inner.Layout("sudoku", chains["conflict"], sizes, 4))) > 2
    # The record of a task: the field is the last one, and it is off.
    fields = [field.name for field in dataclasses.fields(inner.Problems)]
    assert fields[-3:] == ["marks", "alone", "forced"] and len(fields) == 13
    assert inner.PROBLEMS["sudoku"].forced is False
    assert all(not record.forced for record in inner.PROBLEMS.values())


@pytest.mark.parametrize("sites", ["places", "one"])
def test_the_chain_naked_of_sudoku_learns_from_the_count(sites, model, monkeypatch):
    """The chain `naked` trained on the processor with the count of the answers as its
    target, in the states of the places only. The learned table is the hand-written one,
    and it gives each `naked` of the teacher in states of searches: a check after."""
    chain = {"places": inner.PLACE_NAKED, "one": inner.ANSWER_NAKED}[sites]
    seen, real = [], inner.learn

    def learn(layout, given, targets, **named):
        seen.append((given, targets, named.get("sites")))
        return real(layout, given, targets, **named)

    monkeypatch.setattr(inner, "learn", learn)
    learned, (fact,) = inner.train(
        SIZE, model, ("sudoku",), {"sudoku": (chain,)}, problems={"sudoku": RECORD}, seed=0,
        searches=300, random=1000, few=1000, device="cpu",
    )
    monkeypatch.undo()
    given, targets, tied = seen[0]
    states = answers.subset_states(cells_of(answers.known_causes(2), 4), 64)
    used = table_of(answers.puzzles_of(2, 300, 0)[1], 4)
    assert (given["cand"] == states).all() and len(given["cand"]) == 256
    assert (targets["naked"] == sentences.forced(states, used)).all()
    assert fact["answers"]["forced"] == {"places": 16, "states": 256, "on": 64, "answers": 92}
    assert (fact["examples"], fact["test_examples"]) == (256, 256)
    assert fact["sites"] == (16 if sites == "places" else 1) == len(tied.spots)
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    hand = trained.hand(model, "sudoku", trained.block_of("sudoku", "naked"))
    assert np.array_equal(np.asarray(learned["sudoku", "naked"]), hand)
    # The check with the teacher: states of searches, random states, states with few
    # candidates. Nearly none of them is a state of the lesson.
    assert fact["teacher_examples"] > 4_000 and fact["teacher_wrong_examples"] == 0
    assert fact["teacher_test_examples"] > 800 and fact["teacher_test_wrong_examples"] == 0
    assert len(fact["tried"]) == (1 if sites == "places" else 2)


# The script.


def made_up(calls, facts):
    """A training that is made up: it keeps its arguments and returns no table."""

    def train(size, model, tasks, chains, **options):
        calls.append((size, tasks, chains, options))
        return {}, [dict(fact) for fact in facts]

    return train


def test_the_counts_of_the_script(script, monkeypatch):
    """The two counts of a line that no training reads: the targets of the count that are
    not those of the sentence, and the states of the teacher that are no state of the
    lesson."""
    assert script.cells_of(2) == [[cell * 4 + digit for digit in range(4)] for cell in range(16)]
    assert len(script.cells_of(3)) == 81 and script.cells_of(3)[80] == list(range(720, 729))
    assert script.other_targets(SIZE, 300, 0) == 0
    assert script.other_targets(SIZE, 30, 0) == 5
    states = {"random": 60, "few": 45}
    first, second = script.new_states(SIZE, 40, states, 3)
    lesson = set(inner._keys({"cand": answers.subset_states(script.cells_of(2), 64)}))
    for count, numbers in ((first, (40, 60, 45, 3)), (second, (8, 12, 9, 8))):
        roles = inner.states_of("sudoku", SIZE, *numbers)
        keys = inner._keys({"cand": np.asarray(roles["cand"]).reshape(len(roles["cand"]), -1)})
        assert count == sum(key not in lesson for key in keys)
        assert 0 < count < len(keys)
    # A state in which one cell lacks candidates is a state of the lesson, with a part of
    # its cell or with none of it. A state in which two cells lack one is not.
    made = np.ones((5, 16, 4), dtype=np.int8)
    made[1, 3, :2] = 0
    made[2, 5] = 0
    made[3, 0, 1] = made[3, 15, 2] = 0
    made[4, :, 0] = 0
    monkeypatch.setattr(inner, "states_of", lambda *given: {"cand": made.reshape(5, 64)})
    assert script.new_states(SIZE, 40, states, 3) == [2, 2]
    keys = inner._keys({"cand": made.reshape(5, 64)})
    assert [key in lesson for key in keys] == [True, True, True, False, False]


def test_the_script_of_the_count(script, monkeypatch, capsys):
    """The arguments of the script, the problems and the chain that it gives a training,
    and its line."""
    assert script.CHAINS == {"places": inner.PLACE_NAKED, "one": inner.ANSWER_NAKED}
    assert script.STATES == {"random": 300_000, "few": 600_000}
    fact = {"chain": "naked", "method": "shared", "source": "answers", "exact": False}
    fact |= {"seconds": 1.5, "failed": "made up", "sites": 16, "examples": 256}
    count = {"places": 16, "states": 256, "on": 64, "answers": 90}
    told = {"causes": 64, "known": True, "forced": count, "check": {"forced": count | {"on": 60}}}
    calls = []
    monkeypatch.setattr(inner, "train", made_up(calls, [fact | {"answers": told}]))
    arguments = ("seeds=3", "lesson=30", "random=21", "few=5")
    head, line = run(script, monkeypatch, capsys, *arguments)
    assert head == (
        "small size, {'random': 21, 'few': 5}, device cpu, lesson 30, forced 1, sites places"
    )
    line = json.loads(line)
    assert line["count"] == count | {"check": count | {"on": 60}, "other": 5}
    assert script.other_targets(SIZE, 30, 3) == 5
    assert (line["sites"], line["examples"], line["failed"]) == (16, 256, "made up")
    assert (line["hand"], line["weights"], line["trainings"]) == (None, None, 0)
    # No training gave weights: the teacher has no check, and its states have no count.
    assert "teacher_new" not in line
    ((size, tasks, chains, options),) = calls
    assert size == SIZE and tasks == ("sudoku",) and chains == {"sudoku": (inner.PLACE_NAKED,)}
    record = options.pop("problems")["sudoku"]
    assert record == RECORD and record.forced is True
    assert options == {"searches": 30, "seed": 3, "device": "cpu", "random": 21, "few": 5}
    # With the check of the teacher, a line has the number of its new states.
    checked = fact | {"answers": told, "teacher_examples": 9}
    monkeypatch.setattr(inner, "train", made_up(calls, [checked]))
    _, line = run(script, monkeypatch, capsys, *arguments)
    new = script.new_states(SIZE, 30, {"random": 21, "few": 5}, 3)
    assert json.loads(line)["teacher_new"] == new
    # One site, and the sentence of the earlier lessons.
    head, _ = run(script, monkeypatch, capsys, *arguments, "sites=one")
    assert head.endswith("forced 1, sites one")
    assert calls[2][2] == {"sudoku": (inner.ANSWER_NAKED,)} and calls[2][3]["problems"]
    plain = dict(fact, answers={"causes": 64, "known": True, "check": {}})
    monkeypatch.setattr(inner, "train", made_up(calls, [plain | {"teacher_examples": 9}]))
    head, line = run(script, monkeypatch, capsys, *arguments, "forced=0")
    assert head.endswith("forced 0, sites places") and calls[3][3]["problems"] is None
    assert calls[3][2] == {"sudoku": (inner.PLACE_NAKED,)}
    assert "count" not in json.loads(line) and "teacher_new" not in json.loads(line)
    # The sizes of the full model, and the numbers of the states without the arguments.
    head, _ = run(script, monkeypatch, capsys, "size=full", "forced=0")
    assert head.startswith("full size, {'random': 300000, 'few': 600000}, device cpu, lesson 2000")
    assert calls[4][0] == FULL and calls[4][3]["searches"] == 2000
    for arguments, text in (
        (("forced=2",), "The argument `forced` is 0 or 1."),
        (("sites=cells",), "The argument `sites` is places or one."),
        (("size=large",), "The argument `size` is small or full."),
        (("device=gpu",), "The argument `device` is cpu or cuda."),
        (("seeds=0", "seeds=1"), "The argument `seeds` is there twice."),
        (("steps=3",), "The script has no argument `steps`."),
        (("lesson=0",), "The argument `lesson` is 1 or more."),
        (("seeds=-1",), "The argument `seeds` is 0 or more."),
        (("random=-1",), "The argument `random` is 0 or more."),
        (("few=-2",), "The argument `few` is 0 or more."),
    ):
        try:
            run(script, monkeypatch, capsys, *arguments)
            reached = "no error"
        except (SystemExit, KeyError, ValueError) as error:
            reached = f"{type(error).__name__}: {error}"
        assert reached == f"SystemExit: {text}"
