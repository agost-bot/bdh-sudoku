"""Tests of the sentences of a search that know no task (`sentences.py`), of the targets
that the three tasks get from them and from counts of the answers, of the marks of a
lesson, and of the experiment `experiments/search_sentences`."""

import ast
import dataclasses
import importlib
import itertools
import json
import sys

import numpy as np
import pytest
from test_guess_turns import run

from bdh_sudoku.backtracking import answers, inner, maze_answers, sat_answers, sentences
from bdh_sudoku.backtracking import shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "search_sentences"
OTHER = REPO_DIR / "experiments" / "other_regions"
SIZE = inner.SMALL_SIZES
FULL = shared.Sizes(3, **shared.BASE)
SHORT = {"searches": 300, "random": 20_000, "few": 20_000, "steps": 3000, "calm": 500}
SHORT |= {"harden": 1500, "batch": 1024, "device": "cpu"}
SOURCE = REPO_DIR / "src" / "bdh_sudoku" / "backtracking"


@pytest.fixture(scope="module")
def model():
    """The hand-written model of the small sizes, with the net of the module."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2, inner.NET_FORM)


@pytest.fixture(scope="module")
def marks_script():
    """The script `marks.py` of the experiment as a module. It reads the script `train.py`
    of `experiments/other_regions` by its name, so that folder is on the path while the
    script loads. A module that another test loaded with one of the names is set aside,
    and it comes back at the end."""
    names = ("train", "regions", "layouts", "marks")
    kept = {name: sys.modules.pop(name) for name in names if name in sys.modules}
    sys.path[:0] = [str(FOLDER), str(OTHER)]
    try:
        yield importlib.import_module("marks")
    finally:
        for folder in (str(FOLDER), str(OTHER)):
            while folder in sys.path:
                sys.path.remove(folder)
        for name in names:
            sys.modules.pop(name, None)
        sys.modules.update(kept)


def script_of(folder, name):
    """Return the script `train.py` of a folder of the experiments as a module, under the
    name `name`."""
    path = REPO_DIR / "experiments" / folder / "train.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def no_sentence(*given, **named):
    raise AssertionError("A lesson with marks read the sentence of a dead state.")


# The sentences.


def test_the_module_of_the_sentences_knows_no_task():
    """The module imports numpy only, and no name of its code is a thing of a task."""
    tree = ast.parse((SOURCE / "sentences.py").read_text())
    imports = [node for node in ast.walk(tree) if isinstance(node, (ast.Import, ast.ImportFrom))]
    assert [[alias.name for alias in node.names] for node in imports] == [["numpy"]]
    assert all(isinstance(node, ast.Import) for node in imports)
    names = {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
    names |= {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
    names |= {node.arg for node in ast.walk(tree) if isinstance(node, ast.arg)}
    names |= {node.name for node in ast.walk(tree) if isinstance(node, ast.FunctionDef)}
    words = ("cell", "row", "column", "box", "digit", "grid", "clause", "variable", "literal")
    words += ("maze", "wall", "goal", "sudoku", "sat", "formula", "side", "order")
    assert not [name for name in names if any(word in name.lower().split("_") for word in words)]
    assert [node.name for node in tree.body if isinstance(node, ast.FunctionDef)] == [
        "_whole", "members", "never_together", "both", "inside", "forced", "ruled_out",
        "_add_written", "ruled_times", "single", "dead", "removed", "open_causes", "first",
        "one_place",
    ]


# Three causes of six candidates, and four states.
FOUND = [[0, 1, 2], [2, 3], [3, 4, 5]]
ALIVE = np.array(
    [
        [1, 0, 0, 1, 0, 1],
        [0, 0, 1, 0, 1, 0],
        [1, 1, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ]
)


def test_each_sentence_in_states_that_a_person_can_read():
    table = sentences.members(FOUND, 6)
    assert table.tolist() == [[1, 1, 1, 0, 0, 0], [0, 0, 1, 1, 0, 0], [0, 0, 0, 1, 1, 1]]
    # The candidate 0 is the one that is left of the first cause, and 3 of the second
    # one. In the second state, 2 is single in two causes.
    assert sentences.single(ALIVE, table).tolist() == [
        [1, 0, 0, 1, 0, 0],
        [0, 0, 2, 0, 1, 0],
        [0, 0, 0, 0, 0, 0],
        [0, 0, 0, 0, 0, 0],
    ]
    # In the third state the second cause has no candidate, and in the last one none has.
    assert sentences.dead(ALIVE, table).tolist() == [False, False, True, True]
    assert sentences.open_causes(ALIVE, table).tolist() == [
        [False, False, True],
        [False, False, False],
        [True, False, False],
        [False, False, False],
    ]
    assert sentences.first(ALIVE).tolist() == [
        [True, False, False, False, False, False],
        [False, False, True, False, False, False],
        [True, False, False, False, False, False],
        [False, False, False, False, False, False],
    ]
    # A number above 1 is alive too, and a number below 0 is not.
    assert (sentences.single(3 * ALIVE - 1, table) == sentences.single(ALIVE, table)).all()
    assert sentences.first([[0, 2, 5], [-1, 0, 0]]).tolist() == [[False, True, False], [False] * 3]
    assert sentences.dead(ALIVE, sentences.members([], 6)).tolist() == [False] * 4
    # The places of a text of three characters: the first cause has one place.
    place = [0, 0, 0, 1, 1, 2]
    assert sentences.one_place(FOUND, place).tolist() == [True, False, False]
    assert sentences.one_place([[3, 4], [5], [4, 5]], place).tolist() == [True, True, False]
    for wrong in (-1, 6, 1.0, True, "1"):
        with pytest.raises(ValueError, match="is no whole number from 0 to 5"):
            sentences.members([[0, wrong]], 6)


def test_the_counts_of_the_answers():
    """Three answers of six candidates: which two are never together, the answers that
    have two of them, and the states with an answer inside."""
    used = np.array([[1, 0, 0, 1, 0, 0], [0, 1, 0, 0, 1, 0], [1, 0, 0, 0, 1, 0]], dtype=bool)
    never = sentences.never_together(used)
    together = {(0, 3), (1, 4), (0, 4)}
    for one, two in itertools.product(range(6), repeat=2):
        assert never[one, two] == (one != two and tuple(sorted((one, two))) not in together)
    assert (never == never.T).all() and never[2].sum() == never[5].sum() == 5
    assert sentences.both(used, never) == 0
    # The first of these answers has 0 and 1, and the last one 3 and 4.
    more = np.array([[1, 1, 0, 0, 0, 0], [1, 0, 0, 1, 0, 0], [0, 0, 0, 1, 1, 0]], dtype=bool)
    assert sentences.both(more, never) == 2 and sentences.both(more, never, part=1) == 2
    # A written candidate removes what is never together with it, once for each time: 0
    # is together with 3 and 4, 3 with 0 only, and 4 with 0 and 1.
    written = np.array([[2, 0, 0, 0, 0, 0], [0, 0, 0, 1, 1, 0]])
    assert sentences.removed(written, never).tolist() == [
        [0, 2, 2, 0, 0, 2],
        [0, 1, 2, 1, 1, 2],
    ]
    with pytest.raises(ValueError, match=r"has the form \(6, 5\), and not \(6, 6\)"):
        sentences.removed(written, never[:, :5])
    states = np.array(
        [[1, 0, 0, 1, 0, 0], [1, 1, 1, 0, 1, 1], [0, 1, 1, 1, 0, 1], [1, 1, 1, 1, 1, 1]]
    )
    assert sentences.inside(states, used).tolist() == [True, True, False, True]
    assert sentences.inside(states, used[:0]).tolist() == [False] * 4


def slow_sentences(alive, found, never, written):
    """The sentences with loops over the states, the causes and the candidates."""
    single = np.zeros(alive.shape, dtype=np.int64)
    dead = np.zeros(len(alive), dtype=bool)
    opened = np.zeros((len(alive), len(found)), dtype=bool)
    removed = np.zeros(alive.shape, dtype=np.int64)
    for state, line in enumerate(alive):
        for number, cause in enumerate(found):
            left = [candidate for candidate in cause if line[candidate]]
            dead[state] |= not left
            opened[state, number] = len(left) > 1
            if len(left) == 1:
                single[state, left[0]] += 1
        for one, two in itertools.product(range(alive.shape[1]), repeat=2):
            removed[state, two] += written[state, one] * never[one, two]
    return single, dead, opened, removed


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_each_sentence_is_its_loop(seed, monkeypatch):
    rng = np.random.default_rng(seed)
    width = 14
    found = [sorted(rng.choice(width, size=rng.integers(1, 5), replace=False)) for _ in range(9)]
    found = [[int(candidate) for candidate in cause] for cause in found]
    alive = rng.random((300, width)) < rng.random((300, 1))
    used = rng.random((6, width)) < 0.3
    # Each answer has a candidate: an answer with none would be inside each state.
    used[:, seed] = True
    never = sentences.never_together(used)
    written = rng.integers(0, 3, size=alive.shape)
    table = sentences.members(found, width)
    single, dead, opened, removed = slow_sentences(alive, found, never, written)
    assert (sentences.single(alive, table) == single).all() and single.max() > 1
    assert (sentences.dead(alive, table) == dead).all() and 0 < dead.sum() < len(dead)
    assert (sentences.open_causes(alive, table) == opened).all() and opened.any()
    assert (sentences.removed(written, never) == removed).all() and removed.max() > 2
    inside = [any(not (answer & ~line).any() for answer in used) for line in alive]
    assert sentences.inside(alive, used).tolist() == inside and 0 < sum(inside) < len(inside)
    # The count runs in parts of the states: a part of one state, of two, and of each.
    assert sentences.INSIDE_CELLS == 2**26
    for cells in (1, 13, 6 * 300):
        monkeypatch.setattr(sentences, "INSIDE_CELLS", cells)
        assert sentences.inside(alive, used).tolist() == inside
    assert sentences.inside(alive, used[:0]).tolist() == [False] * 300
    assert sentences.inside(alive[:0], used).tolist() == []
    pairs = [
        sum(bool(answer[one] and answer[two] and never[one, two]) for one in range(width)
            for two in range(one)) > 0
        for answer in alive
    ]
    assert sentences.both(alive, never) == sum(pairs) > 0


# Sudoku.


def test_the_places_of_an_answer_of_sudoku_give_its_cells():
    """The causes of the rules of Sudoku that have one place of the answer in common are
    the causes of the cells, at both sizes and in each order of the causes."""
    for order in (2, 3):
        side = order * order
        found = answers.known_causes(order)
        place = np.arange(side**3) // side
        cells = [[cell * side + digit for digit in range(side)] for cell in range(side * side)]
        mine = sentences.one_place(found, place)
        assert [cause for cause, one in zip(found, mine, strict=True) if one] == cells
        mixed = [found[number] for number in np.random.default_rng(order).permutation(len(found))]
        kept = sentences.one_place(mixed, place)
        assert sorted(c for c, one in zip(mixed, kept, strict=True) if one) == cells


def old_sums(cand, recall, decide, found, order):
    """The roles of Sudoku as the hand-written sums, with the cells from the numbers of
    the candidates: a loop over the causes."""
    side = order * order
    cand = np.asarray(cand, dtype=np.int64)
    naked, hidden = np.zeros_like(cand), np.zeros_like(cand)
    sound = np.ones(len(cand), dtype=bool)
    causes = np.zeros_like(cand)
    marks = np.asarray(recall, dtype=np.int64) + np.asarray(decide, dtype=np.int64)
    for cause in found:
        cell = len({candidate // side for candidate in cause}) == 1
        left = cand[:, cause].sum(axis=1)
        sound &= left > 0
        for candidate in cause:
            single = (left == 1) & (cand[:, candidate] == 1)
            (naked if cell else hidden)[:, candidate] += single
    for cause in found:
        cell = len({candidate // side for candidate in cause}) == 1
        for one, two in itertools.permutations(cause, 2):
            if cell:
                causes[:, two] += hidden[:, one] + marks[:, one]
    near = np.zeros((side**3, side**3), dtype=np.int64)
    for cause in found:
        if len({candidate // side for candidate in cause}) > 1:
            near[np.ix_(cause, cause)] = 1
    np.fill_diagonal(near, 0)
    causes += (naked + hidden) @ near
    return {"naked": naked, "hidden": hidden, "sound": sound[:, None], "causes": causes}


def sudoku_states(order, count, seed):
    """Random candidates, clues and a guess for `count` states of Sudoku."""
    rng = np.random.default_rng(seed)
    width = order**6
    cand = rng.random((count, width)) < rng.random((count, 1))
    recall = rng.random((count, width)) < 0.03
    decide = np.zeros((count, width), dtype=bool)
    decide[np.arange(count), rng.integers(width, size=count)] = rng.random(count) < 0.3
    return cand, recall, decide


@pytest.mark.parametrize("order", [2, 3])
def test_the_sentences_give_the_sums_of_sudoku(order):
    """With the causes of the rules, each role of Sudoku from the sentences is the
    hand-written sum for it, and without `sound` the result has no such role."""
    found = answers.known_causes(order)
    states = sudoku_states(order, 400, order)
    mine = answers.cause_roles(*states, found, order)
    old = old_sums(*states, found, order)
    assert sorted(mine) == sorted(old)
    for name, table in old.items():
        assert (mine[name] == table).all(), name
        assert table.any() and (name != "causes" or table.max() > 2)
    less = answers.cause_roles(*states, found, order, sound=False)
    assert sorted(less) == ["causes", "hidden", "naked"]
    assert all((less[name] == mine[name]).all() for name in less)
    # With the table of the pairs of the causes, the removal is the sentence, and not
    # that sum: a candidate that is single in its cell also removes the other candidates
    # of the cell, and a clue or a guess also removes the candidates of its other causes.
    side = order * order
    never = np.zeros((side**3, side**3), dtype=np.int64)
    same = np.zeros_like(never)
    for cause in found:
        never[np.ix_(cause, cause)] = 1
        if len({candidate // side for candidate in cause}) == 1:
            same[np.ix_(cause, cause)] = 1
    np.fill_diagonal(never, 0)
    np.fill_diagonal(same, 0)
    counted = answers.cause_roles(*states, found, order, never=never.astype(bool))
    marks = states[1].astype(np.int64) + states[2].astype(np.int64)
    more = old["naked"] @ same + marks @ (never - same)
    assert (counted["causes"] == old["causes"] + more).all() and more.any()
    assert all((counted[name] == old[name]).all() for name in ("naked", "hidden", "sound"))


def test_the_kinds_of_the_random_states_are_marks():
    """A random state of the kind 0 has the answer of its puzzle inside, and a state of
    the kind 2 is an end inside the puzzle that is not the answer. The sentence of a dead
    state says the same of both kinds, and it has no such mark for the kind 1."""
    order, side = 2, 4
    quiz, grids = answers.puzzles_of(order, 300, 3)
    alive, owner = answers.random_states(quiz, grids, order, 6001, 4)
    kind = answers.kinds(len(alive))
    assert kind[:7].tolist() == [0, 1, 2, 0, 1, 2, 0] and len(kind) == 6001
    hot = answers.one_hot(grids[owner], side)
    has = (alive | ~hot).all(axis=(1, 2))
    assert has[kind == 0].all() and not has[kind != 0].any()
    ends, clue = alive[kind == 2], (quiz[owner] > 0)[kind == 2]
    assert ends.sum(axis=2).max() == 1
    assert (ends & hot[kind == 2]).any(axis=2)[clue].all()
    found, _ = answers.causes(grids, order)
    table = sentences.members(found, side**3)
    dead = sentences.dead(alive.reshape(len(alive), -1), table)
    assert not dead[kind == 0].any() and dead[kind == 2].all()
    assert 0 < dead[kind == 1].sum() < (kind == 1).sum()
    # The mark is also the count of the answers of the puzzles inside a state.
    used = answers.one_hot(grids, side).reshape(len(grids), -1)
    inside = sentences.inside(alive.reshape(len(alive), -1), used)
    assert inside[kind == 0].all() and not inside[kind == 2].any()
    # The generator makes the states in parts, and the kind of a state is its number in
    # the whole lesson: with parts of 50 states, which is no multiple of 3, the marks
    # still say what each state is.
    alive, owner = answers.random_states(quiz, grids, order, 601, 4, part=50)
    kind = answers.kinds(601)
    hot = answers.one_hot(grids[owner], side)
    has = (alive | ~hot).all(axis=(1, 2))
    assert has[kind == 0].all() and not has[kind != 0].any()
    ends, clue = alive[kind == 2], (quiz[owner] > 0)[kind == 2]
    assert ends.sum(axis=2).max() == 1 and (ends & hot[kind == 2]).any(axis=2)[clue].all()
    dead = sentences.dead(alive.reshape(601, -1), table)
    assert not dead[kind == 0].any() and dead[kind == 2].all()
    assert kind[48:53].tolist() == [0, 1, 2, 0, 1]


def test_the_roles_of_a_lesson_of_sudoku_with_marks(monkeypatch):
    """With marks, the random states of the kinds 0 and 2 come first, `sound` is their
    mark, and no sentence reads the causes for it. The marks are the numbers of the
    sentence in these states."""
    order = 2
    quiz, grids = answers.puzzles_of(order, 300, 0)
    found, _ = answers.causes(grids, order)
    plain = inner._answer_roles(order, quiz, grids, found, 901, 50, 7)
    with monkeypatch.context() as patch:
        patch.setattr(sentences, "dead", no_sentence)
        marked = inner._answer_roles(order, quiz, grids, found, 901, 50, 7, marks=True)
        with pytest.raises(AssertionError, match="read the sentence of a dead state"):
            inner._answer_roles(order, quiz, grids, found, 901, 50, 7)
    kind = answers.kinds(901)
    turn = np.concatenate([np.flatnonzero(kind != 1), np.flatnonzero(kind == 1)])
    turn = np.concatenate([turn, 901 + np.arange(50)])
    assert sorted(marked) == sorted(plain) == sorted(inner.ANSWER_ROLES)
    assert (marked["cand"] == plain["cand"][turn]).all()
    assert (marked["naked"] == plain["naked"][turn]).all()
    assert len(marked["sound"]) == 601 and len(marked["cand"]) == len(plain["sound"]) == 951
    assert marked["sound"][:, 0].tolist() == (kind[turn[:601]] == 0).tolist()
    assert (marked["sound"] == plain["sound"][turn][:601]).all()
    assert marked["sound"].sum() == 301 and marked["sound"].dtype == np.int8
    # The clues and the guess of a state are random, and they stay in their places.
    for name in ("recall", "decide"):
        assert (marked[name] == plain[name]).all()
    again = answers.cause_roles(*(marked[name] for name in inner.ANSWER_ROLES[:3]), found, order)
    assert (marked["causes"] == again["causes"]).all()


def test_a_lesson_of_sudoku_with_marks(model, monkeypatch):
    """The lesson with the marks of the problems: the facts have the number of the states
    with a mark, a chain that reads `sound` gets these states only, and the states of the
    sites get the count of the answers of the lesson as their target."""
    record = dataclasses.replace(inner.PROBLEMS["sudoku"], marks=True)
    plain = inner._answer_lesson(SIZE, 300, 900, 60, 2)
    with monkeypatch.context() as patch:
        patch.setattr(sentences, "dead", no_sentence)
        whole = inner._answer_lesson(SIZE, 300, 900, 60, 2, problems=record)
    assert "marked" not in plain["facts"] and "marks" not in plain
    assert whole["facts"]["marked"] == 600 and whole["facts"]["states"] == 960
    assert whole["facts"]["check"]["marked"] == 120 and whole["facts"]["check"]["states"] == 192
    assert whole["marks"]["alone"] is True and whole["marks"]["answers"].shape == (300, 64)
    assert (whole["marks"]["answers"].sum(axis=1) == 16).all()
    assert whole["causes"] == plain["causes"] and len(whole["causes"]) == 64
    chains = {chain.name: chain for chain in inner.ANSWER_CHAINS["sudoku"]}
    sizes = inner.sizes_of(model, "sudoku")
    conflict = inner.Layout("sudoku", chains["conflict"], sizes, 4)
    writes = inner.Layout("sudoku", chains["writes"], sizes, 4)
    cut = inner._lesson_of(whole, conflict)
    assert {name: len(table) for name, table in cut["roles"].items()} == dict.fromkeys(
        inner.ANSWER_ROLES, 600
    )
    assert {len(table) for table in cut["fresh"].values()} == {120}
    assert (cut["roles"]["cand"] == whole["roles"]["cand"][:600]).all()
    # A chain that does not read `sound` has each state.
    assert inner._lesson_of(whole, writes) is not None
    assert len(inner._lesson_of(whole, writes)["roles"]["cand"]) == 960
    assert len(inner._lesson_of(plain, conflict)["roles"]["sound"]) == 960
    with pytest.raises(ValueError, match="needs the roles of the guess and reads `sound`"):
        inner._lesson_of(whole, conflict, needs=True)
    # The states that the sites add, and their targets.
    given, targets = inner.examples(conflict, cut["roles"])
    places = ("sudoku", SIZE, conflict, given, targets, 0, None, whole["causes"], None)
    _, old_given, old_goals, old_facts = inner.sites_of(*places)
    with monkeypatch.context() as patch:
        patch.setattr(sentences, "dead", no_sentence)
        sites, more, goals, facts = inner.sites_of(*places, whole["marks"])
    assert facts == old_facts and facts["made"] == 64 * 5 and facts["sites"] == 64
    assert sites is not None and list(more) == list(old_given) == ["cand"]
    assert (more["cand"] == old_given["cand"]).all() and len(more["cand"]) == 600 + 320
    assert (goals["sound"] == old_goals["sound"]).all()
    assert goals["sound"][600:, 0].tolist() == [0, 1, 1, 1, 1] * 64
    # The count reads the answers: with one answer, a candidate of another answer alone in
    # its cause has no answer inside.
    one = whole["marks"] | {"answers": whole["marks"]["answers"][:1]}
    few = inner.sites_of(*places, one)[2]["sound"][600:, 0]
    assert few.sum() == 64 and few.reshape(64, 5)[:, 0].sum() == 0
    # Without the states of the sites, the lesson has those of the puzzles only.
    none = inner.sites_of(*places, whole["marks"] | {"alone": False})
    assert none[3]["made"] == 0 and none[3]["sites"] == 64
    assert len(none[1]["cand"]) == len(none[2]["sound"]) == 600
    assert (none[2]["sound"] == cut["roles"]["sound"]).all()


def test_the_numbers_of_a_lesson_of_sudoku_with_marks(model, monkeypatch):
    """A chain that reads `sound` needs three random states or more with marks: of three,
    the first one has the answer inside, the third one is an end, and the second one has
    no mark. The test of such a lesson has a state of each kind too."""
    record = {"sudoku": dataclasses.replace(inner.PROBLEMS["sudoku"], marks=True)}
    chains = {chain.name: chain for chain in inner.ANSWER_CHAINS["sudoku"]}
    numbers = {"searches": 30, "random": 1, "few": 40, "device": "cpu"}
    places = (SIZE, model, ("sudoku",), {"sudoku": (chains["conflict"],)})
    for random in (0, 1, 2):
        with pytest.raises(ValueError, match="its lesson needs three of them or more"):
            inner.train(*places, problems=record, **(numbers | {"random": random}))
    assert answers.kinds(2).tolist() == [0, 1] and answers.kinds(3).tolist() == [0, 1, 2]
    # A fifth of 3 random states is none: the test still has three, and two marks.
    whole = inner._answer_lesson(SIZE, 300, 3, 5, 2, problems=record["sudoku"])
    assert (whole["facts"]["marked"], whole["facts"]["check"]["marked"]) == (2, 2)
    assert whole["facts"]["check"]["states"] == 4
    assert whole["fresh"]["sound"][:, 0].tolist() == [1, 0]
    sizes = inner.sizes_of(model, "sudoku")
    cut = inner._lesson_of(whole, inner.Layout("sudoku", chains["conflict"], sizes, 4))
    assert len(cut["fresh"]["cand"]) == len(cut["fresh"]["sound"]) == 2
    assert inner._answer_lesson(SIZE, 300, 3, 5, 2)["facts"]["check"]["states"] == 1
    for random, marked in ((1, 1), (2, 1), (14, 2), (15, 2), (900, 120)):
        check = inner._answer_lesson(SIZE, 300, random, 0, 2, problems=record["sudoku"])
        assert check["facts"]["check"]["marked"] == marked
    # A chain that needs the roles of the guess and reads `sound` is an error before a
    # lesson is made: with marks, only a part of the states has `sound`.
    plain = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2)
    both = inner.Chain(
        "both", (*chains["guess"].inner, *chains["conflict"].inner), ("branch", "sound"),
        method="shared", sites="cells", source="answers",
    )
    assert inner._needs_guess("sudoku", both, inner.sizes_of(plain, "sudoku"), 4)

    def no_lesson(*given, **named):
        raise AssertionError("A lesson was made.")

    monkeypatch.setattr(inner, "_answer_lesson", no_lesson)
    more = numbers | {"random": 9}
    with pytest.raises(ValueError, match="needs the roles of the guess and reads `sound`"):
        inner.train(SIZE, plain, ("sudoku",), {"sudoku": (both,)}, problems=record, **more)
    with pytest.raises(AssertionError, match="A lesson was made."):
        inner.train(SIZE, plain, ("sudoku",), {"sudoku": (both,)}, **more)
    # The puzzles of 81 cells are those of the first half of the data: a record with the
    # draw of the module keeps this limit, and a training stops for it before a lesson is
    # made. A record with another draw has no such limit.
    most = answers.most_puzzles(3)
    large = shared.build(FULL.rows, FULL.columns, FULL.variables, FULL.clauses, 3)
    conflict = (FULL, large, ("sudoku",), {"sudoku": (chains["conflict"],)})
    with pytest.raises(ValueError, match="puzzles at most for this size"):
        inner.train(*conflict, problems=record, searches=most + 1, random=9, few=9)
    monkeypatch.undo()

    def no_puzzle(*given, **named):
        raise AssertionError("The lesson drew a puzzle of the data.")

    monkeypatch.setattr(answers, "puzzles_of", no_puzzle)
    with pytest.raises(ValueError, match="puzzles at most for this size"):
        inner._answer_lesson(FULL, most + 1, 5, 5, 0, problems=record["sudoku"])

    def other_draw(*given, **named):
        raise AssertionError("The other draw ran.")

    other = dataclasses.replace(record["sudoku"], draw=other_draw)
    try:
        inner._answer_lesson(FULL, most + 1, 5, 5, 0, problems=other)
        reached = "no error"
    except (AssertionError, ValueError) as error:
        reached = str(error)
    assert reached == "The other draw ran."


def test_the_chain_conflict_of_sudoku_learns_from_marks(model, monkeypatch):
    """The chain `conflict` trained on the processor with marks, with no line of the
    sentence of a dead state in its lesson. The learned blocks give each mark, and each
    `sound` of the teacher in states of searches, which is a check after the training."""
    record = {"sudoku": dataclasses.replace(inner.PROBLEMS["sudoku"], marks=True)}
    chain = next(chain for chain in inner.ANSWER_CHAINS["sudoku"] if chain.name == "conflict")
    seen, real = [], inner.learn

    def learn(layout, given, targets, **named):
        seen.append((given, targets))
        return real(layout, given, targets, **named)

    monkeypatch.setattr(inner, "learn", learn)
    monkeypatch.setattr(sentences, "dead", no_sentence)
    _, (fact,) = inner.train(
        SIZE, model, ("sudoku",), {"sudoku": (chain,)}, problems=record, spare=4, seed=0, **SHORT
    )
    monkeypatch.undo()
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    # Of 20,000 random states, 6,667 have the answer inside and 6,666 are ends.
    assert fact["answers"]["marked"] == 13_333 and fact["answers"]["check"]["marked"] == 2_667
    assert (fact["made"], fact["sites"]) == (320, 64)
    # The examples of the fact are those of the lesson, without the states of the sites.
    assert fact["examples"] == 13_333 and fact["test_examples"] == 2_667
    given, targets = seen[0]
    assert len(given["cand"]) == len(targets["sound"]) == 13_333 + 320
    assert targets["sound"][:13_333].sum() == 6_667
    # The check with the teacher: states of searches and states with few candidates.
    assert fact["teacher_examples"] > 30_000 and fact["teacher_wrong_examples"] == 0
    assert fact["teacher_test_wrong_examples"] == 0


# The formulas.


def old_falsify(force, decide, undecide, found, literals):
    """The removal of the formulas as the hand-written sum: a literal that is forced
    removes the other literal of its variable, a guess removes the second literal of its
    variable, and a guess that is taken back removes the first one."""
    falsify = np.zeros((len(force), literals), dtype=np.int64)
    for number, (first, second) in enumerate(sorted(sorted(cause) for cause in found)):
        falsify[:, first] += force[:, second] + undecide[:, number]
        falsify[:, second] += force[:, first] + decide[:, number]
    return falsify


@pytest.mark.parametrize("size", [SIZE, FULL])
def test_the_count_gives_the_removal_of_the_formulas(size):
    """With answers enough, the two literals of a variable are the only ones that are
    never together, and the removal of the count is the hand-written sum."""
    quiz, values = sat_answers.planted(400, size, 3)
    found, _ = sat_answers.causes(values)
    assert sorted(found) == sat_answers.known_causes(size.variables)
    never = sat_answers.never_together(values)
    pairs = np.zeros_like(never)
    for first, second in found:
        pairs[first, second] = pairs[second, first] = True
    assert (never == pairs).all() and sat_answers.both(values, never) == 0
    states, _ = sat_answers.states(quiz, values, size, 3000, 4, found)
    names = ("alive", "force", "decide", "undecide")
    given = [np.asarray(states[name]) for name in names]
    summed = sat_answers.cause_roles(*given, found)
    counted = sat_answers.cause_roles(*given, found, never=never)
    assert sorted(summed) == sorted(counted)
    for name in summed:
        assert (summed[name] == counted[name]).all(), name
    literals = 2 * size.variables
    old = old_falsify(*given[1:], found, literals)
    assert (counted["falsify"] == old).all() and old.max() > 1
    # A table with a pair more removes more.
    never[0, 2] = never[2, 0] = True
    more = sat_answers.cause_roles(*given, found, never=never)["falsify"]
    extra = more - old
    assert (extra[:, [0, 2]] >= 0).all() and extra[:, [0, 2]].sum() > 0
    assert not np.delete(extra, [0, 2], axis=1).any()
    with pytest.raises(ValueError, match="has the form"):
        sat_answers.cause_roles(*given, found, never=never[:-1])


def test_an_open_cause_of_the_formulas_has_more_than_one_literal():
    """For the two literals of a variable, "more than one literal is alive" is "each
    literal is alive", which the sums of the earlier runs had. For a wider cause, which no
    lesson has, the roles are not those of before."""
    rng = np.random.default_rng(0)
    found = sat_answers.known_causes(SIZE.variables)
    members = sentences.members(found, 2 * SIZE.variables)
    alive = rng.random((500, 2 * SIZE.variables)) < 0.6
    old = (alive.astype(np.float32) @ members.T) == members.sum(axis=1)
    assert (sentences.open_causes(alive, members) == old).all() and 0 < old.sum() < old.size
    wide = [[0, 1, 2, 3]]
    state = np.array([[1, 0, 1, 0]])
    table = sentences.members(wide, 4)
    assert sentences.open_causes(state, table).tolist() == [[True]]
    assert ((state @ table.T) == table.sum(axis=1)).tolist() == [[False]]
    nothing = np.zeros((1, 4))
    roles = sat_answers.cause_roles(state, nothing, np.zeros((1, 1)), np.zeros((1, 1)), wide)
    assert roles["force_input"].tolist() == [[1, 1, 1, 1]]
    assert roles["pick"].tolist() == roles["can_branch"].tolist() == [[1]]
    # With each literal or with one literal alive, the two say the same.
    for state, opened in (([[1, 1, 1, 1]], 1), ([[0, 0, 1, 0]], 0), ([[0, 0, 0, 0]], 0)):
        roles = sat_answers.cause_roles(
            np.array(state), nothing, np.zeros((1, 1)), np.zeros((1, 1)), wide
        )
        assert roles["can_branch"].tolist() == [[opened]]
        assert ((np.array(state) @ table.T) == table.sum(axis=1)).tolist() == [[bool(opened)]]


def slow_removal(force, decide, undecide, found, never):
    """The removal of the formulas with loops: a literal is written once for each clause
    that forces it, the first literal of a cause once more by its guess, and each other
    literal of the cause once more by its guess that is taken back. A written literal
    removes each literal that is never together with it."""
    found = sorted(sorted(cause) for cause in found)
    removed = np.zeros(force.shape, dtype=np.int64)
    for state in range(len(force)):
        written = [int(count) for count in force[state]]
        for number, cause in enumerate(found):
            written[cause[0]] += int(decide[state, number])
            for literal in cause[1:]:
                written[literal] += int(undecide[state, number])
        for one, count in enumerate(written):
            for two in range(force.shape[1]):
                removed[state, two] += count * bool(never[one, two])
    return removed


def test_the_removal_of_the_formulas_is_its_loop():
    """The removal with a table of the count, against loops, for causes that are no
    neighbors in the order of the literals, with pairs outside the causes, and with
    guesses and guesses that are taken back."""
    rng = np.random.default_rng(4)
    found = [[7, 8], [1, 4], [0, 5], [6, 9], [2, 3]]
    never = np.zeros((10, 10), dtype=bool)
    for one, two in (*found, (0, 4), (3, 9)):
        never[one, two] = never[two, one] = True
    alive = rng.random((200, 10)) < 0.7
    force = rng.integers(0, 3, size=(200, 10))
    decide, undecide = rng.random((2, 200, 5)) < 0.3
    roles = sat_answers.cause_roles(alive, force, decide, undecide, found, never=never)
    slow = slow_removal(force, decide, undecide, found, never)
    assert (roles["falsify"] == slow).all() and slow.max() > 3
    # The guess of the cause with the smallest literal is the first neuron of a guess.
    one = np.zeros((1, 5), dtype=bool)
    one[0, 0] = True
    nothing = np.zeros((1, 10), dtype=np.int64)
    places = (np.ones((1, 10)), nothing, one, np.zeros_like(one), found)
    assert sat_answers.cause_roles(*places, never=never)["falsify"][0].tolist() == (
        [0, 0, 0, 0, 1, 1, 0, 0, 0, 0]
    )
    back = (np.ones((1, 10)), nothing, np.zeros_like(one), one, found)
    assert sat_answers.cause_roles(*back, never=never)["falsify"][0].tolist() == (
        [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    )
    # Without the pairs outside the causes, the count gives the hand-written sum.
    inside = np.zeros((10, 10), dtype=bool)
    for one, two in found:
        inside[one, two] = inside[two, one] = True
    old = sat_answers.cause_roles(alive, force, decide, undecide, found)["falsify"]
    assert (slow_removal(force, decide, undecide, found, inside) == old).all()
    assert (slow >= old).all() and (slow > old).any()


def test_the_count_finds_a_rule_that_the_sum_does_not_have():
    """Formulas whose answers have the same value for the first two variables: the count
    finds that the first variable and the opposite of the second one are never together,
    and a guess for the first variable then removes that literal too. Other answers show
    that the pair is no rule of each formula."""
    quiz, values = sat_answers.planted(900, SIZE, 5)
    alike = values[:, 0] == values[:, 1]
    assert 300 < alike.sum() < 600
    never = sat_answers.never_together(values[alike])
    found = sat_answers.known_causes(SIZE.variables)
    outside = never.copy()
    for first, second in found:
        outside[first, second] = outside[second, first] = False
    assert sorted(zip(*np.nonzero(np.triu(outside)), strict=True)) == [(0, 3), (1, 2)]
    assert sat_answers.both(values[alike], never) == 0
    assert sat_answers.both(values[~alike], never) == (~alike).sum()
    decide = np.zeros((1, SIZE.variables))
    decide[0, 0] = 1
    nothing = np.zeros((1, 2 * SIZE.variables))
    alive = np.ones((1, 2 * SIZE.variables))
    places = (alive, nothing, decide, np.zeros_like(decide), found)
    assert sat_answers.cause_roles(*places)["falsify"][0].tolist() == [0, 1] + [0] * 8
    assert sat_answers.cause_roles(*places, never=never)["falsify"][0].tolist() == (
        [0, 1, 0, 1] + [0] * 6
    )


def test_a_lesson_of_the_formulas_with_the_count():
    """The lesson with answers for the count: the facts of the count, the same roles as
    the lesson with the hand-written sum, and the cases in which it fails."""
    drawn = []

    def counted(size, seed):
        drawn.append((size, seed))
        return sat_answers.planted(500, size, seed + 7)[1]

    record = dataclasses.replace(inner.PROBLEMS["sat"], together=counted)
    plain = inner._formula_lesson(SIZE, 300, 4000, 1000, 21)
    whole = inner._formula_lesson(SIZE, 300, 4000, 1000, 21, record)
    assert drawn == [(SIZE, 21)]
    assert whole["facts"]["together"] == {"answers": 800, "pairs": 5, "outside": 0}
    assert whole["facts"]["check"]["together"] == 0
    assert "together" not in plain["facts"] and "together" not in plain["facts"]["check"]
    for name in ("roles", "fresh"):
        assert sorted(whole[name]) == sorted(plain[name])
        for role, table in plain[name].items():
            assert (whole[name][role] == table).all(), (name, role)
    assert whole["roles"]["falsify"].max() > 1
    # A count of few answers: two literals of two variables are never together in them by
    # chance. The answers of the formulas of the test show it for one lesson, and the
    # lesson fails. For another one they do not, and the lesson has pairs that are no rule.
    def none(size, seed):
        return np.zeros((0, size.variables), dtype=bool)

    few = dataclasses.replace(inner.PROBLEMS["sat"], together=none)
    failed = inner._formula_lesson(SIZE, 10, 400, 100, 1, few)
    assert failed == {
        "failed": "2 answers of the formulas of the test have two literals that are never"
        " together in the answers of the count: the count needs more answers."
    }
    passed = inner._formula_lesson(SIZE, 10, 400, 100, 0, few)
    assert passed["facts"]["together"] == {"answers": 10, "pairs": 7, "outside": 2}
    assert passed["facts"]["check"]["together"] == 0 and passed["facts"]["known"] is True
    # The removal of this lesson is that of its table, in the training and in the test:
    # more than the hand-written sum, by the two pairs that are no rule.
    never = sat_answers.never_together(sat_answers.planted(10, SIZE, 0)[1])
    found = sat_answers.known_causes(SIZE.variables)
    for name in ("roles", "fresh"):
        roles = {role: np.asarray(table, dtype=np.int64) for role, table in passed[name].items()}
        old = old_falsify(roles["force"], roles["decide"], roles["undecide"], found, 10)
        written = roles["force"] + sat_answers.guess_marks(
            roles["decide"], roles["undecide"], found, 10
        )
        assert (roles["falsify"] == written @ never.astype(np.int64)).all()
        assert (roles["falsify"] >= old).all() and (roles["falsify"] > old).any()
    # The answers of `together` are counted: with 500 more, the two pairs that are no
    # rule are gone, and the removal is the hand-written sum in the training and the test.
    enough = inner._formula_lesson(SIZE, 10, 400, 100, 0, record)
    assert drawn[-1] == (SIZE, 0)
    assert enough["facts"]["together"] == {"answers": 510, "pairs": 5, "outside": 0}
    assert enough["facts"]["check"]["together"] == 0
    sum_of_a_person = inner._formula_lesson(SIZE, 10, 400, 100, 0)
    for name, other in (("roles", 236), ("fresh", 40)):
        mine = np.asarray(enough[name]["falsify"])
        assert (mine == np.asarray(sum_of_a_person[name]["falsify"])).all()
        assert int((mine != np.asarray(passed[name]["falsify"])).sum()) == other
        for role, table in passed[name].items():
            assert role == "falsify" or (np.asarray(enough[name][role]) == table).all()
    # An answer of the count that does not have one literal of each cause.
    unfit = dataclasses.replace(
        record, misfits=lambda values, found, size: 3 if len(values) == 500 else 0
    )
    failed = inner._formula_lesson(SIZE, 300, 4000, 1000, 21, unfit)
    assert failed == {
        "failed": "3 pairs of an answer of the count and a cause do not fit: the search for"
        " the causes needs more answers."
    }


def test_the_chain_writes_of_the_formulas_learns_the_removal_of_the_count(model):
    """The chain `writes` of the formulas trained on the processor with the removal of the
    count. Its tables give each example, and each target of the teacher after it."""
    record = dataclasses.replace(
        inner.PROBLEMS["sat"],
        together=lambda size, seed: sat_answers.planted(500, size, seed + 7)[1],
    )
    chain = next(chain for chain in inner.ANSWER_FORMULAS if chain.name == "writes")
    numbers = SHORT | {"few": 5_000}
    learned, (fact,) = inner.train(
        SIZE, model, ("sat",), {"sat": (chain,)}, problems={"sat": record}, seed=1, **numbers
    )
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["answers"]["together"] == {"answers": 800, "pairs": 5, "outside": 0}
    assert fact["answers"]["check"]["together"] == 0
    assert fact["teacher_examples"] > 20_000 and fact["teacher_wrong_examples"] == 0
    hand = trained.hand(model, "sat", trained.block_of("sat", "writes"))
    assert np.array_equal(np.asarray(learned["sat", "writes"]), hand)


# The maze.


def test_the_mark_of_the_end_of_a_way():
    """With marks, a state of a way has the mark of its end: the search is in the last
    cell of the way. The states are those without marks. In them the mark is what the
    neurons of the goal say, and the lesson does not read these for it."""
    mazes, ways = maze_answers.planted(200, SIZE, 3)
    plain = maze_answers.states(mazes, ways, 4)
    given, last = maze_answers.states(mazes, ways, 4, marks=True)
    assert sorted(given) == sorted(plain) == ["arrive", "free", "here"]
    assert all((given[name] == plain[name]).all() for name in plain)
    # Each way of the small grid has a state for each of its cells: one mark for each way.
    lengths = [len(way) for way in ways]
    assert max(lengths) <= maze_answers.KEEP and len(last) == sum(lengths)
    assert last.sum() == len(ways) and last.dtype == bool
    ends = np.cumsum(lengths) - 1
    assert np.flatnonzero(last).tolist() == ends.tolist()
    assert (given["here"][last].argmax(axis=1) == [way[-1] for way in ways]).all()
    assert (given["arrive"].any(axis=1) == last).all()
    # A way with more cells than states can have no state of its end.
    few, marks = maze_answers.states(mazes, ways, 4, keep=2, marks=True)
    assert len(marks) == len(few["here"]) == sum(min(length, 2) for length in lengths)
    assert 0 < marks.sum() < len(ways)
    assert (few["arrive"].any(axis=1) == marks).all()


def test_the_arrival_with_marks_reads_no_neuron_of_the_goal(monkeypatch):
    """With marks, no line of a lesson of the maze reads the neurons of the goal for the
    target `arrived`. Ways that are cut before the goal show which source a target has:
    the mark is the end of the way, and no neuron of the goal is on there."""
    record = dataclasses.replace(inner.PROBLEMS["maze"], marks=True)

    def no_goal(*given, **named):
        raise AssertionError("A lesson with marks read the neurons of the goal.")

    real = maze_answers.at_goal
    arrive = np.array([[0, 0, 1], [0, 0, 0], [2, 0, 0]])
    assert real(arrive).tolist() == [[1], [0], [1]] and real(arrive).dtype == np.int64
    plain = inner._maze_lesson(SIZE, 300, 4000, 0, 31)
    monkeypatch.setattr(maze_answers, "at_goal", no_goal)
    whole = inner._maze_lesson(SIZE, 300, 4000, 0, 31, record)
    with pytest.raises(AssertionError, match="read the neurons of the goal"):
        inner._maze_lesson(SIZE, 300, 4000, 0, 31)
    monkeypatch.undo()
    # Without `arrive`, the roles of the moves have no `arrived`, and the others stay.
    states = {name: np.asarray(plain["roles"][name]) for name in ("here", "free", "arrive")}
    with_goal = maze_answers.move_roles(*states.values(), plain["moves"])
    without = maze_answers.move_roles(states["here"], states["free"], None, plain["moves"])
    assert sorted(with_goal) == ["arrived", "can_move", "enters"]
    assert sorted(without) == ["can_move", "enters"]
    assert all((without[name] == with_goal[name]).all() for name in without)
    assert (with_goal["arrived"] == real(states["arrive"])).all()
    # Each way of more than two cells loses its last cell, the goal.
    mazes, ways = maze_answers.planted(200, SIZE, 3)
    cut = [way[:-1] if len(way) > 2 else way for way in ways]
    assert sum(len(way) > 2 for way in ways) == 144
    marked = inner._maze_roles(SIZE, mazes, cut, whole["moves"], 0, 3, marks=True)
    goal = inner._maze_roles(SIZE, mazes, cut, whole["moves"], 0, 3)
    assert len(marked["arrived"]) == len(goal["arrived"]) == 776
    assert int(np.asarray(marked["arrived"]).sum()) == 200
    assert int(np.asarray(goal["arrived"]).sum()) == 56
    assert int(np.asarray(marked["arrive"]).any(axis=1).sum()) == 56
    assert (np.asarray(marked["arrived"]) >= np.asarray(goal["arrived"])).all()


def test_a_lesson_of_the_maze_with_marks(model):
    """The lesson with the marks of the problems: `arrived` is the mark of the end of a
    way, for the states of the ways only, and a chain that learns it gets these states."""
    record = dataclasses.replace(inner.PROBLEMS["maze"], marks=True)
    plain = inner._maze_lesson(SIZE, 300, 4000, 0, 31)
    whole = inner._maze_lesson(SIZE, 300, 4000, 0, 31, record)
    marked = whole["facts"]["marked"]
    assert "marked" not in plain["facts"] and "marked" not in plain["facts"]["check"]
    assert whole["facts"]["states"] == plain["facts"]["states"] == marked + 4000
    assert whole["facts"]["check"]["states"] == whole["facts"]["check"]["marked"] + 800
    for name in ("roles", "fresh"):
        assert sorted(whole[name]) == sorted(plain[name]) == sorted(inner.MAZE_ANSWER_ROLES)
        count = whole["facts" if name == "roles" else "facts"]["marked"]
        count = count if name == "roles" else whole["facts"]["check"]["marked"]
        for role, table in plain[name].items():
            if role == "arrived":
                assert whole[name][role].shape == (count, 1)
                assert (whole[name][role] == table[:count]).all()
            else:
                assert (whole[name][role] == table).all(), (name, role)
    mazes, ways = maze_answers.planted(300, SIZE, 31)
    assert marked == sum(len(way) for way in ways) and whole["roles"]["arrived"].sum() == 300
    # A random state can be in the goal: such a state has no mark.
    assert plain["roles"]["arrived"][marked:].sum() > 0
    chains = {chain.name: chain for chain in inner.ANSWER_MAZE}
    sizes = inner.sizes_of(model, "maze")
    arrived = inner._lesson_of(whole, inner.Layout("maze", chains["arrived"], sizes, 4))
    assert {len(table) for table in arrived["roles"].values()} == {marked}
    assert {len(table) for table in arrived["fresh"].values()} == {
        whole["facts"]["check"]["marked"]
    }
    moves = inner._lesson_of(whole, inner.Layout("maze", chains["moves"], sizes, 4))
    assert len(moves["roles"]["here"]) == marked + 4000
    old = inner._lesson_of(plain, inner.Layout("maze", chains["arrived"], sizes, 4))
    assert len(old["roles"]["arrived"]) == marked + 4000


def test_a_cell_that_is_the_end_of_no_way_has_no_mark():
    """At the full size, 8 of the 256 cells are the end of no way among the states of the
    lesson of the seed 0, of 2,000 ways: 5 are the end of no way, and the end of a way
    with more cells than states is a state by chance only. A weight of its own for such a
    cell gets no example with the mark 1. The other seeds of the logs have 2 to 10 such
    cells: the numbers of the weights that the logs of `maze_one_full` lack."""
    start = 10 * trained.TASKS.index("maze")
    mazes, ways = maze_answers.planted(2000, FULL, start)
    given, last = maze_answers.states(mazes, ways, start + 1, marks=True)
    cells = FULL.rows * FULL.columns
    assert cells == 256 and last.sum() == 1938
    assert cells - len(set(given["here"][last].argmax(axis=1).tolist())) == 8
    assert cells - len({way[-1] for way in ways}) == 5
    assert sum(len(way) > maze_answers.KEEP for way in ways) == 249
    none = []
    for seed in range(6):
        mazes, ways = maze_answers.planted(2000, FULL, start + seed)
        given, last = maze_answers.states(mazes, ways, start + seed + 1, marks=True)
        none.append(cells - len(set(given["here"][last].argmax(axis=1).tolist())))
    assert none == [8, 7, 2, 6, 10, 8]
    # The chain reads the neurons `arrive` only, of which none or one is on in a state.
    model = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, 2)
    layout = inner.Layout("maze", inner.CELL_ARRIVED, inner.sizes_of(model, "maze"), 4)
    assert inner._needed(layout) == ["arrive", "arrived"]
    assert given["arrive"].sum(axis=1).max() == 1


def test_the_mazes_of_a_test_are_mazes_of_another_seed():
    """The mazes of the test of a seed are drawn with the seed 5 more, and a draw makes
    its mazes one after the other: the 400 mazes of the test of a seed are the first 400
    mazes of the lesson of the seed 5 more. The seeds of a log thus share mazes."""
    record = inner.PROBLEMS["maze"]
    for seed in (0, 100):
        fresh, fresh_ways = record.fresh(400, SIZE, seed)
        later, later_ways = record.draw(2000, SIZE, seed + 5)
        assert len(fresh) == 400 and len(later) == 2000
        for one, two in zip((*fresh, *fresh_ways), (*later[:400], *later_ways[:400]), strict=True):
            assert np.array_equal(np.asarray(one), np.asarray(two))
        own = record.draw(400, SIZE, seed)[0]
        assert not all(
            np.array_equal(np.asarray(one), np.asarray(two))
            for one, two in zip(fresh, own, strict=True)
        )
    # The made-up puzzles of the small Sudoku repeat in the same way. Those of 81 cells do
    # not: a lesson has puzzles of the first half of the data, and its test of the second.
    record = inner.PROBLEMS["sudoku"]
    for seed in (0, 100):
        fresh, later = record.fresh(400, SIZE, seed), record.draw(2000, SIZE, seed + 5)
        assert all(np.array_equal(one, two[:400]) for one, two in zip(fresh, later, strict=True))
        assert len(fresh[0]) == 400 and len(later[0]) == 2000
        assert not np.array_equal(fresh[1], record.draw(400, SIZE, seed)[1])


@pytest.mark.parametrize("sites", ["one", "links"])
def test_the_chain_arrived_of_the_maze_learns_from_the_marks(sites, model):
    """The chain `arrived` trained on the processor with the marks of the ends of the
    ways, with one site and with the cells as its sites. Its table gives each mark, and
    each target of the teacher after it: the states of searches and random states, which
    the lesson did not have."""
    record = {"maze": dataclasses.replace(inner.PROBLEMS["maze"], marks=True)}
    chain = inner.ANSWER_MAZE[1] if sites == "one" else inner.CELL_ARRIVED
    assert (chain.name, chain.sites) == ("arrived", sites)
    numbers = {"searches": 300, "random": 4_000, "few": 0, "device": "cpu"}
    learned, (fact,) = inner.train(
        SIZE, model, ("maze",), {"maze": (chain,)}, problems=record, seed=2, **numbers
    )
    marked = fact["answers"]["marked"]
    assert fact["exact"] and fact["examples"] == marked < 4_000
    assert fact["test_examples"] == fact["answers"]["check"]["marked"]
    assert fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["teacher_examples"] > 4_000 and fact["teacher_wrong_examples"] == 0
    hand = trained.hand(model, "maze", trained.block_of("maze", "arrived"))
    assert np.array_equal(np.asarray(learned["maze", "arrived"]), hand)


# The scripts.


def made_up(calls, facts):
    """A training that is made up: it keeps its arguments and returns no table."""

    def train(size, model, tasks, chains, **options):
        calls.append((size, tasks, chains, options))
        return {}, [dict(fact) for fact in facts]

    return train


def test_the_argument_together_of_the_script_of_the_formulas(monkeypatch, capsys):
    """With `together`, the script gives a training this number of answers of other
    made-up formulas for the count. Without it, the call is that of the earlier runs."""
    train = script_of("formula_answers", "search_sentences_formulas")
    fact = {"chain": "writes", "method": "shared", "source": "answers", "exact": False}
    fact |= {"seconds": 1.5, "failed": "made up"}
    told = {"causes": 5, "known": True, "check": {"together": 0}}
    told["together"] = {"answers": 2030, "pairs": 5, "outside": 0}
    calls = []
    monkeypatch.setattr(inner, "train", made_up(calls, [fact | {"answers": told}]))
    arguments = ("seeds=4", "lesson=30", "random=7", "few=9", "chains=writes")
    head, line = run(train, monkeypatch, capsys, *arguments, "together=2000")
    assert head.endswith("lesson 30, compare 0, chains writes, together 2000")
    line = json.loads(line)
    assert line["together"] == told["together"] and line["check_together"] == 0
    ((size, tasks, chains, options),) = calls
    assert size == SIZE and tasks == ("sat",) and list(options["problems"]) == ["sat"]
    record = options.pop("problems")["sat"]
    assert options == {"searches": 30, "seed": 4, "device": "cpu", "random": 7, "few": 9}
    assert dataclasses.replace(record, together=None) == inner.PROBLEMS["sat"]
    more = record.together(SIZE, 11)
    assert more.shape == (2000, SIZE.variables) and more.dtype == bool
    assert (more == sat_answers.planted(2000, SIZE, 18)[1]).all()
    # Without the argument: no problems, and a line with no count.
    calls.clear()
    plain = dict(fact, answers={"causes": 5, "known": True, "check": {}})
    monkeypatch.setattr(inner, "train", made_up(calls, [plain]))
    head, line = run(train, monkeypatch, capsys, *arguments)
    assert head.endswith("lesson 30, compare 0, chains writes")
    assert "problems" not in calls[0][3] and "together" not in json.loads(line)
    head, _ = run(train, monkeypatch, capsys, *arguments, "together=0")
    assert head.endswith("chains writes") and "problems" not in calls[1][3]
    with pytest.raises(SystemExit, match="The argument `together` is 0 or more."):
        run(train, monkeypatch, capsys, "together=-1")


def test_the_argument_marks_of_the_script_of_the_maze(monkeypatch, capsys):
    """With `marks=1`, the script gives a training the problems of the maze with the marks
    of the ends of the ways. Without it, the call is that of the earlier runs."""
    train = script_of("maze_ways", "search_sentences_maze")
    fact = {"chain": "arrived", "method": "shared", "source": "answers", "exact": False}
    fact |= {"seconds": 1.5, "failed": "made up", "inner": (), "taught": ("arrived",)}
    told = {"links": 34, "known": True, "marked": 77}
    calls = []
    monkeypatch.setattr(inner, "train", made_up(calls, [fact | {"answers": told}]))
    arguments = ("seeds=4", "lesson=30", "random=7")
    head, line = run(train, monkeypatch, capsys, *arguments, "marks=1")
    assert head == "small size, random 7, device cpu, lesson 30, compare 0, marks"
    assert json.loads(line)["marked"] == 77
    ((size, tasks, chains, options),) = calls
    record = options.pop("problems")
    assert list(record) == ["maze"] and record["maze"].marks is True
    assert dataclasses.replace(record["maze"], marks=False) == inner.PROBLEMS["maze"]
    assert options == {"searches": 30, "random": 7, "few": 0, "seed": 4, "device": "cpu"}
    calls.clear()
    plain = dict(fact, answers={"links": 34, "known": True})
    monkeypatch.setattr(inner, "train", made_up(calls, [plain]))
    for more in ((), ("marks=0",)):
        head, line = run(train, monkeypatch, capsys, *arguments, *more)
        assert head == "small size, random 7, device cpu, lesson 30, compare 0"
        assert "marked" not in json.loads(line)
    assert all("problems" not in call[3] for call in calls) and len(calls) == 2
    # The cells as the sites of `arrived`, with the marks and without them.
    calls.clear()
    head, _ = run(train, monkeypatch, capsys, *arguments, "marks=1", "cells=1")
    assert head == "small size, random 7, device cpu, lesson 30, compare 0, marks, cells"
    assert calls[0][2] == {"maze": (inner.ANSWER_MAZE[0], inner.CELL_ARRIVED)}
    assert calls[0][3]["problems"]["maze"].marks is True
    head, _ = run(train, monkeypatch, capsys, *arguments, "cells=1")
    assert head == "small size, random 7, device cpu, lesson 30, compare 0, cells"
    assert calls[1][2] == {"maze": (inner.ANSWER_MAZE[0], inner.CELL_ARRIVED)}
    assert "problems" not in calls[1][3]
    head, _ = run(train, monkeypatch, capsys, *arguments, "cells=0", "marks=1")
    assert head.endswith("compare 0, marks") and calls[2][2] == {"maze": inner.ANSWER_MAZE}
    assert inner.CELL_ARRIVED == dataclasses.replace(inner.ANSWER_MAZE[1], sites="links")
    assert inner.ANSWER_MAZE[1].sites == "one" and inner.ANSWER_MAZE[0].sites == "links"
    for given, text in (
        (("marks=2",), "The argument `marks` is 0 or 1."),
        (("cells=yes",), "The argument `cells` is 0 or 1."),
    ):
        with pytest.raises(SystemExit, match=text):
            run(train, monkeypatch, capsys, *given)


def slow_kinds(size, lesson, random, seed):
    """The count of `marks.alone_kinds` with the rows, the columns and the boxes of a grid:
    a loop over the dead states with a mark."""
    order = size.order
    side = order * order
    quiz, grids = answers.puzzles_of(order, lesson, seed)
    alive, _ = answers.random_states(quiz, grids, order, random, seed + 1)
    counts = {name: {"some": 0, "only": 0} for name in ("cell", "row", "column", "box")}
    ends = alive[answers.kinds(len(alive)) == 2].reshape(-1, side, side, side)
    for state in ends:
        boxes = state.reshape(order, order, order, order, side).swapaxes(1, 2)
        empty = {
            "cell": not state.any(axis=2).all(),
            "row": not state.any(axis=1).all(),
            "column": not state.any(axis=0).all(),
            "box": not boxes.reshape(side, side, side).any(axis=1).all(),
        }
        for name, one in empty.items():
            counts[name]["some"] += one
            counts[name]["only"] += one and sum(empty.values()) == 1
    return {"dead": len(ends)} | counts


def test_the_script_of_the_marks(marks_script, model, monkeypatch, capsys):
    """The arguments of `marks.py`, the problems that it gives a training, and its count
    of the dead states by the kinds of their causes."""
    marks = marks_script
    assert marks.CHAIN == next(
        chain for chain in inner.ANSWER_CHAINS["sudoku"] if chain.name == "conflict"
    )
    fact = {"chain": "conflict", "method": "shared", "source": "answers", "exact": False}
    fact |= {"seconds": 1.5, "failed": "made up", "inner": ("empty_cell", "no_place")}
    fact |= {"taught": ("sound",), "made": 320, "sites": 64}
    told = {"causes": 64, "known": True, "check": {"marked": 3}, "marked": 14}
    calls = []
    monkeypatch.setattr(inner, "train", made_up(calls, [fact | {"answers": told}]))
    arguments = ("seeds=3", "lesson=40", "random=21", "few=5")
    head, line = run(marks, monkeypatch, capsys, *arguments)
    assert head == (
        "small size, {'random': 21, 'few': 5}, device cpu, lesson 40, marks 1, alone 1"
    )
    line = json.loads(line)
    assert (line["made"], line["sites"], line["marked"]) == (320, 64, 14)
    assert line["alone_kinds"] == slow_kinds(SIZE, 40, 21, 3)
    assert line["alone_kinds"]["dead"] == 7 and "reference_rule" not in line
    ((size, tasks, chains, options),) = calls
    assert size == SIZE and tasks == ("sudoku",) and chains == {"sudoku": (marks.CHAIN,)}
    record = options.pop("problems")["sudoku"]
    assert (record.marks, record.alone, record.teacher) == (True, True, True)
    assert dataclasses.replace(record, marks=False) == inner.PROBLEMS["sudoku"]
    assert options == {"searches": 40, "seed": 3, "device": "cpu", "random": 21, "few": 5}
    # Without the states of the sites, and with the sentence of the earlier lessons.
    head, _ = run(marks, monkeypatch, capsys, *arguments, "alone=0")
    assert head.endswith("marks 1, alone 0")
    record = calls[1][3]["problems"]["sudoku"]
    assert (record.marks, record.alone) == (True, False)
    plain = dict(fact, answers={"causes": 64, "known": True, "check": {}})
    monkeypatch.setattr(inner, "train", made_up(calls, [plain]))
    head, line = run(marks, monkeypatch, capsys, *arguments, "marks=0")
    assert head.endswith("marks 0, alone 1") and calls[2][3]["problems"] is None
    assert "marked" not in json.loads(line) and "alone_kinds" not in json.loads(line)
    # The sizes of the module without the arguments.
    head, _ = run(marks, monkeypatch, capsys, "size=full")
    assert head.startswith("full size, {'random': 300000, 'few': 600000}, device cpu")
    assert calls[3][0] == FULL
    for arguments, text in (
        (("marks=0", "alone=0"), "The argument `alone=0` needs `marks=1`."),
        (("marks=2",), "The arguments `marks` and `alone` are 0 or 1."),
        (("alone=yes",), "The arguments `marks` and `alone` are 0 or 1."),
        (("size=large",), "The argument `size` is small or full."),
        (("device=gpu",), "The argument `device` is cpu or cuda."),
        (("seeds=0", "seeds=1"), "The argument `seeds` is there twice."),
        (("steps=3",), "The script has no argument `steps`."),
        (("lesson=0",), "`lesson` is 1 or more."),
        (("seeds=-1",), "A seed and a number of states are 0 or more"),
        (("random=-1",), "A seed and a number of states are 0 or more"),
    ):
        with pytest.raises(SystemExit, match=text):
            run(marks, monkeypatch, capsys, *arguments)


def test_the_count_of_the_dead_states_by_the_kinds_of_their_causes(marks_script):
    """In nearly each dead state with a mark, a row, a column and a box have no place for a
    digit at once: a cell that lacks the digit of the answer takes the place of this digit
    from its row, its column and its box. So the marks of the puzzles alone do not say
    which kind of cause makes a state dead: in no state it is the cells alone or the
    boxes alone."""
    counts = marks_script.alone_kinds(SIZE, 300, 3000, 5)
    assert counts == slow_kinds(SIZE, 300, 3000, 5)
    assert counts == {
        "dead": 1000,
        "cell": {"some": 679, "only": 0},
        "row": {"some": 998, "only": 1},
        "column": {"some": 999, "only": 1},
        "box": {"some": 998, "only": 0},
    }
    side = 4
    names = [marks_script.kind_of(cause, side) for cause in answers.known_causes(2)]
    assert {name: names.count(name) for name in marks_script.KINDS} == dict.fromkeys(
        marks_script.KINDS, 16
    )
    assert marks_script.kind_of([0, 1, 2, 3], side) == "cell"
    assert marks_script.kind_of([1, 5, 9, 13], side) == "row"
    assert marks_script.kind_of([1, 17, 33, 49], side) == "column"
    assert marks_script.kind_of([1, 5, 17, 21], side) == "box"
