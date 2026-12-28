"""Tests of the count of the candidates that are ruled out (`sentences.ruled_out`), of the
states that a lesson of Sudoku has for it (`inner.Problems.ruled`), and of the arguments
`ruled` and `pool` of the training script of `experiments/never_both`."""

import dataclasses
import itertools
import json

import numpy as np
import pytest
from test_forced_count import cells_of, error_of, table_of
from test_removal_rule import SIZE, run
from test_targets_at_once import scripts  # noqa: F401

from bdh_sudoku.backtracking import answers, inner, sentences, shared, trained

ORDER, SIDE, WIDTH = 2, 4, 64
RECORD = dataclasses.replace(inner.PROBLEMS["sudoku"], ruled=True)


@pytest.fixture(scope="module")
def model():
    """The small model with the hand-written weights."""
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, SIZE.order)


@pytest.fixture(scope="module")
def every():
    """Each answer of the Sudoku of 16 cells: the 288 grids."""
    rows = list(itertools.permutations(range(1, SIDE + 1)))

    def fits(grid):
        columns = all(len({line[column] for line in grid}) == SIDE for column in range(SIDE))
        boxes = all(
            len({grid[row][column] for row in (top, top + 1) for column in (left, left + 1)})
            == SIDE
            for top in (0, 2)
            for left in (0, 2)
        )
        return columns and boxes

    grids = [np.array(grid).reshape(-1) for grid in itertools.product(rows, repeat=SIDE)]
    grids = np.array([grid for grid in grids if fits(grid.reshape(SIDE, SIDE))])
    assert grids.shape == (288, 16)
    return grids


def number(row, column, digit):
    """Return the number of the candidate of a digit (1 to 4) in a cell."""
    return (row * SIDE + column) * SIDE + digit - 1


def no_sentence(*given, **named):
    raise AssertionError("A lesson of the count read a sentence.")


def said_of(states, recall, decide, grids):
    """Return the candidates that the two sentences remove in some states, and the largest
    number of times that they remove one (`answers.cause_roles` with the table)."""
    found = answers.known_causes(ORDER)
    never = answers.never_together(grids, ORDER)
    times = answers.cause_roles(states, recall, decide, found, ORDER, never=never, sound=False)
    return (times["causes"] > 0) & (np.asarray(states) > 0), int(times["causes"].max())


# The count.


def test_the_count_in_states_of_the_small_sudoku(every, monkeypatch):
    """The count rules out what no answer inside a state has. In a state with one place
    left for a digit in a row, it removes what the two sentences remove. With two places
    left in one box, the sentences remove nothing, and the count removes the digit from
    the two other cells of the box."""
    used = table_of(every, SIDE)
    full = np.ones(WIDTH, dtype=bool)
    none = np.zeros((1, WIDTH), dtype=bool)
    # The digit 1 has two places left in the first row, both in the first box.
    two = full.copy()
    two[[number(0, 2, 1), number(0, 3, 1)]] = False
    out = sentences.ruled_out(two[None], used)[0]
    assert np.flatnonzero(out).tolist() == [number(1, 0, 1), number(1, 1, 1)]
    said, _ = said_of(two[None], none, none, every)
    assert not said.any()
    inside = ~(used & ~two).any(axis=1)
    assert int(inside.sum()) == 144 and not used[inside][:, out].any()
    # One place left: the three other digits of the cell, and the digit in the three other
    # cells of the column and in the other cell of the box.
    one = two.copy()
    one[number(0, 1, 1)] = False
    out = sentences.ruled_out(one[None], used)[0]
    wanted = [number(0, 0, digit) for digit in (2, 3, 4)]
    wanted += [number(row, 0, 1) for row in (1, 2, 3)] + [number(1, 1, 1)]
    assert np.flatnonzero(out).tolist() == sorted(wanted)
    said, most = said_of(one[None], none, none, every)
    assert np.array_equal(said[0], out) and most == 1
    # No place left: no answer is inside, and the count says nothing. Each candidate
    # alive: each answer is inside, and each candidate is in one of them.
    dead = one.copy()
    dead[number(0, 0, 1)] = False
    assert not sentences.ruled_out(np.array([dead, full]), used).any()
    # A candidate that is not alive is not ruled out, and neither is one that each answer
    # inside has.
    assert not (sentences.ruled_out(one[None], used)[0] & ~one).any()
    assert not sentences.ruled_out(one[None], used)[0, number(0, 0, 1)]
    # A written candidate: an answer inside has it. So the count rules out the candidates
    # that are never together with it, as the second sentence does.
    never = answers.never_together(every, ORDER)
    written = np.zeros((1, WIDTH), dtype=bool)
    written[0, number(2, 1, 3)] = True
    out = sentences.ruled_out(full[None], used, written)[0]
    assert np.array_equal(out, never[number(2, 1, 3)]) and int(out.sum()) == 10
    said, most = said_of(full[None], written, none, every)
    assert np.array_equal(said[0], out) and most == 1
    assert np.array_equal(sentences.ruled_out(full[None], used, written.astype(np.int8))[0], out)
    # A written candidate that is not alive leaves no answer inside.
    gone = full.copy()
    gone[number(2, 1, 3)] = False
    assert not sentences.ruled_out(gone[None], used, written).any()
    # With a part of the answers, the count rules out more: a candidate of an answer that
    # the table does not have.
    few = sentences.ruled_out(two[None], used[:20])[0]
    whole = sentences.ruled_out(two[None], used)[0]
    assert (whole <= few).all() and int(few.sum()) > int(whole.sum())
    assert not sentences.ruled_out(two[None], used[:0]).any()
    # The states are counted a part at a time, which changes no number.
    states = np.array([two, one, dead, full])
    marks = np.zeros((4, WIDTH), dtype=bool)
    marks[3, number(2, 1, 3)] = True
    wanted = sentences.ruled_out(states, used, marks)
    for part in (1, 3, 100):
        assert np.array_equal(sentences.ruled_out(states, used, marks, part), wanted)
    # The errors.
    text = "ValueError: The table of the written candidates has the form (1, 3), and not"
    assert error_of(sentences.ruled_out, states, used, np.zeros((1, 3))) == f"{text} (4, 64)."
    for part in (0, -1, 2.0, True):
        reached = error_of(sentences.ruled_out, states, used, None, part)
        assert reached.startswith("ValueError: A part of the states is a whole number of 1")
    monkeypatch.setattr(sentences, "FORCED_MOST", 288)
    reached = error_of(sentences.ruled_out, states, used)
    text = "ValueError: The count of the candidates that are ruled out is exact for fewer than"
    assert reached == f"{text} 288 answers: the table has 288."


def slow_ruled(alive, used, written):
    """The count as a loop over the states and the answers."""
    out = np.zeros(alive.shape, dtype=bool)
    for state, (some, marks) in enumerate(zip(alive, written, strict=True)):
        inside = [one for one in used if not (one & ~some).any() and not (marks & ~one).any()]
        if inside:
            out[state] = some & ~np.any(inside, axis=0)
    return out


@pytest.mark.parametrize("seed", range(3))
def test_the_count_is_its_loop(seed, every):
    """The count of the tables is the count of a loop, in random states with and without
    written candidates, with a part of the answers."""
    rng = np.random.default_rng(seed)
    used = table_of(every, SIDE)[rng.choice(len(every), 40, replace=False)]
    alive = rng.random((300, WIDTH)) < 0.6
    written = np.zeros((300, WIDTH), dtype=bool)
    # Two states of three have an answer of the table inside, and one of three a written
    # candidate: of that answer, or any candidate.
    chosen = rng.integers(0, len(used), 300)
    alive[::3] |= used[chosen[::3]]
    alive[1::3] |= used[chosen[1::3]]
    for state in range(0, 300, 3):
        written[state, rng.choice(np.flatnonzero(used[chosen[state]]))] = True
    written[2::30, rng.integers(0, WIDTH)] = True
    wanted = slow_ruled(alive, used, written)
    assert np.array_equal(sentences.ruled_out(alive, used, written), wanted)
    assert np.array_equal(sentences.ruled_out(alive, used, written, 7), wanted)
    plain = slow_ruled(alive, used, np.zeros_like(written))
    assert np.array_equal(sentences.ruled_out(alive, used), plain)
    assert wanted.any() and plain.any() and not np.array_equal(wanted, plain)
    assert not wanted[2::3].all(axis=1).any() and (~wanted.any(axis=1)).sum() > 50


def test_the_count_with_no_written_candidate_is_the_count_of_the_earlier_script(
    scripts, every  # noqa: F811
):
    """`experiments/targets_at_once/removal_count.py` has the count with no written
    candidate: in the states of one cause, both give the same table."""
    used = table_of(every, SIDE)[::3]
    states = answers.subset_states(answers.known_causes(ORDER), WIDTH)
    old = scripts["removal_count"].ruled_out(states, used)
    assert np.array_equal(sentences.ruled_out(states, used), old) and old.any()


# The lesson.


def test_what_the_answers_force_from_a_place_alone(every):
    """The role `naked` of a state of the lesson is a count: what the answers force from
    the place of a candidate alone. It is the first sentence for the causes that are a
    place, with enough answers, and it reads no other candidate."""
    used = table_of(every, SIDE)
    found = answers.known_causes(ORDER)
    places = cells_of(found, SIDE)
    rng = np.random.default_rng(0)
    states = rng.random((400, WIDTH)) < 0.5
    mine = inner._place_singles(states, places, used)
    table = sentences.members(places, WIDTH)
    assert np.array_equal(mine, sentences.single(states, table) > 0) and mine.any()
    # One state at a time, with each other candidate alive: the same.
    for state in states[:40]:
        for place in places[:4]:
            alone = np.ones(WIDTH, dtype=bool)
            alone[place] = state[place]
            wanted = sentences.forced(alone[None], used)[0, place]
            mine_alone = inner._place_singles(state[None], [place], used)[0, place]
            assert np.array_equal(mine_alone, wanted)
    # A candidate of no place of the list is not forced.
    part = inner._place_singles(states, places[:3], used)
    assert not np.delete(part, np.concatenate(places[:3]), axis=1).any()
    assert np.array_equal(part[:, places[0]], mine[:, places[0]])
    # With one answer, the place forces the candidate of the answer if it is alive.
    one = inner._place_singles(states, places, used[:1])
    assert np.array_equal(one, states & used[:1])


def test_the_states_and_the_targets_of_the_lesson_of_the_count(every, monkeypatch):
    """The lesson of the count: the states of each cause and of each written candidate,
    with the count of the answers of the lesson as the targets, and those of other answers
    for the test. No line of it reads a sentence or the table of the candidates that are
    never together."""
    found = answers.known_causes(ORDER)
    others = every[::2]
    monkeypatch.setattr(sentences, "single", no_sentence)
    monkeypatch.setattr(sentences, "removed", no_sentence)
    monkeypatch.setattr(sentences, "never_together", no_sentence)
    monkeypatch.setattr(answers, "never_together", no_sentence)
    made = inner._ruled_states(ORDER, found, every, others)
    monkeypatch.undo()
    assert sorted(made) == ["facts", "fresh", "roles"]
    parts = answers.subset_states([sorted(cause) for cause in found], WIDTH)
    assert parts.shape == (64 * 16, WIDTH)
    for name, some in (("roles", every), ("fresh", others)):
        roles = made[name]
        assert sorted(roles) == sorted(inner.RULED_ROLES)
        assert all(table.shape == (1152, WIDTH) for table in roles.values())
        assert (roles["cand"][:1024] == parts).all() and roles["cand"][1024:].all()
        # No clue and no guess in the states of a cause. Then each candidate as a clue,
        # and then each candidate as the guess.
        assert not roles["recall"][:1024].any() and not roles["decide"][:1024].any()
        assert (roles["recall"][1024:1088] == np.eye(WIDTH)).all()
        assert (roles["decide"][1088:] == np.eye(WIDTH)).all()
        assert not roles["recall"][1088:].any() and not roles["decide"][1024:1088].any()
        used = table_of(some, SIDE)
        marks = (roles["recall"] + roles["decide"]) > 0
        assert (roles["causes"] == sentences.ruled_out(roles["cand"], used, marks)).all()
        assert set(np.unique(roles["causes"]).tolist()) == {0, 1}
    roles = made["roles"]
    # Against the two sentences, with each answer: the same candidates in 1,024 states,
    # and more in 128, the states with two places left in one box. The sentences remove a
    # candidate one time at most in these states.
    said, most = said_of(roles["cand"], roles["recall"], roles["decide"], every)
    target = roles["causes"] > 0
    more = (target & ~said).any(axis=1)
    assert not (said & ~target).any() and most == 1
    assert int(more.sum()) == 128 and not more[1024:].any()
    assert set((target & ~said).sum(axis=1)[more].tolist()) == {2}
    assert set((~parts[more[:1024]]).sum(axis=1).tolist()) == {2}
    # The role `naked`: the one candidate left of a cell, in the states of the cells.
    known = answers.cause_roles(roles["cand"], roles["recall"], roles["decide"], found, ORDER)
    assert (roles["naked"] == known["naked"]).all() and int(roles["naked"].sum()) == 64
    first = {"causes": 64, "states": 1152, "written": 128, "on": 3328, "naked": 64}
    assert made["facts"][0] == first | {"answers": 288}
    assert made["facts"][1]["answers"] == 144 and made["facts"][1]["on"] >= 3328
    # The targets of the lesson and of its test come from their own answers.
    two = inner._ruled_states(ORDER, found, every[:1], every[1:2])
    assert (two["roles"]["causes"] != two["fresh"]["causes"]).any()
    assert [facts["answers"] for facts in two["facts"]] == [1, 1]
    # The causes in each order give the same states of the same causes.
    mixed = [found[index] for index in np.random.default_rng(1).permutation(len(found))]
    again = inner._ruled_states(ORDER, mixed, every, others)
    assert int(again["roles"]["causes"].sum()) == 3328
    assert (again["roles"]["causes"][1024:] == roles["causes"][1024:]).all()
    # Causes with no place, and causes with too many candidates for the states.
    no_place = [cause for cause in found if sorted(cause) not in cells_of(found, SIDE)]
    reason = {"failed": "No cause of the answers is a place of an answer."}
    assert inner._ruled_states(ORDER, no_place, every, others) == reason
    monkeypatch.setattr(answers, "SUBSET_MOST", 3)
    failed = inner._ruled_states(ORDER, found, every, others)
    assert sorted(failed) == ["failed"] and failed["failed"].startswith("A cause has 4 candidates")


def test_a_lesson_of_sudoku_with_the_count_of_the_removal(model, monkeypatch):
    """The lesson with the count of the problems: a chain that learns the removal gets the
    states that are made for the count only, and each other chain the lesson of before."""
    plain = inner._answer_lesson(SIZE, 300, 900, 60, 2)
    whole = inner._answer_lesson(SIZE, 300, 900, 60, 2, problems=RECORD)
    assert "ruled" not in plain and "ruled" not in plain["facts"]
    assert sorted(whole) == sorted([*plain, "ruled"])
    told = whole["facts"]["ruled"]
    assert {key: told[key] for key in ("causes", "states", "written")} == {
        "causes": 64, "states": 1152, "written": 128,
    }
    assert told["answers"] == 93 and whole["facts"]["check"]["ruled"]["answers"] == 45
    # The roles of the other states did not change.
    for name in ("roles", "fresh"):
        for role, values in plain[name].items():
            assert (whole[name][role] == values).all()
    sizes = inner.sizes_of(model, "sudoku")
    chains = {chain.name: chain for chain in inner.ANSWER_CHAINS["sudoku"]}
    layout = inner.Layout("sudoku", chains["writes"], sizes, 4)
    cut = inner._lesson_of(whole, layout)
    assert cut["roles"] is whole["ruled"]["roles"] and cut["fresh"] is whole["ruled"]["fresh"]
    assert cut["causes"] == whole["causes"] and cut["facts"] == whole["facts"]
    given, targets = inner.examples(layout, cut["roles"])
    assert len(given["cand"]) == 1152 and sorted(given) == ["cand", "decide", "naked", "recall"]
    # The block `writes` has two groups with a target, and both have the count.
    assert sorted(targets) == ["writes"] and targets["writes"].shape == (1152, 2 * WIDTH)
    assert (np.asarray(targets["writes"][:, :WIDTH]) == cut["roles"]["causes"]).all()
    assert (np.asarray(targets["writes"][:, WIDTH:]) == cut["roles"]["causes"]).all()
    # Without the count, the chain has the states of the lesson of before, and so has
    # each other chain with it.
    assert len(inner._lesson_of(plain, layout)["roles"]["cand"]) == 960
    for chain in (chains["conflict"], inner.ANSWER_NAKED):
        other = inner.Layout("sudoku", chain, sizes, 4 if chain.inner else 1)
        cut, old = inner._lesson_of(whole, other), inner._lesson_of(plain, other)
        assert len(cut["roles"]["cand"]) == 960
        assert all((cut["roles"][role] == old["roles"][role]).all() for role in old["roles"])
    # A chain that learns the removal and reads another role has no states of the count.
    odd = dataclasses.replace(chains["writes"], name="odd", inner=(), sites="one", wide=())
    odd = dataclasses.replace(odd, taught=("writes", "sound"), options=())
    text = "ValueError: The chain odd learns `causes` and has other roles than cand, causes,"
    reached = error_of(inner._lesson_of, whole, inner.Layout("sudoku", odd, sizes, 1))
    text = f"{text} decide, naked, recall: the states of the count of the answers"
    assert reached == f"{text} have none."
    # A lesson whose count has no states: the reason is that of the chain.
    failed = whole | {"ruled": {"failed": "made up"}}
    assert inner._lesson_of(failed, layout) == {"failed": "made up", "facts": whole["facts"]}
    other = inner.Layout("sudoku", chains["conflict"], sizes, 4)
    assert len(inner._lesson_of(failed, other)) > 2
    # With the answers more of the table of the pairs, the count has them too.
    more = answers.puzzles_of(ORDER, 500, 9)[1]
    both = dataclasses.replace(RECORD, teacher=False, together=lambda size, seed: more)
    wide = inner._answer_lesson(SIZE, 300, 900, 60, 2, problems=both)
    grids = np.concatenate([inner.found_of(both, SIZE, 300, 2)["answers"], more])
    assert wide["facts"]["ruled"]["answers"] == len(np.unique(grids, axis=0)) > 93
    assert wide["facts"]["together"]["answers"] == 800
    # The record of a task: the field is the last one, and it is off.
    fields = [field.name for field in dataclasses.fields(inner.Problems)]
    assert fields[-4:] == ["marks", "alone", "forced", "ruled"] and len(fields) == 14
    assert all(not record.ruled for record in inner.PROBLEMS.values())


# The script.


def places_of(given):
    """Return the places of a model for the inner neurons of the chain `writes`."""
    chain = next(chain for chain in inner.ANSWER_CHAINS["sudoku"] if chain.name == "writes")
    layout = inner.Layout("sudoku", chain, inner.sizes_of(given, "sudoku"), 1)
    return sum(layout.places(pool) for pools in layout.pools.values() for pool in pools)


def test_the_arguments_ruled_and_pool_of_the_script(scripts, monkeypatch, capsys):  # noqa: F811
    """With `ruled`, the script gives a training a record with the count of the removal,
    and with `pool` a model with spare units. The line of the chain `writes` has the
    facts of the count."""
    learn = scripts["learn"]
    calls = []

    def made_up(size, given, tasks_of, chains, **options):
        record = options["problems"]["sudoku"]
        calls.append((record, given, chains["sudoku"]))
        learned, facts = {}, []
        for chain in chains["sudoku"]:
            for name in (*chain.inner, *chain.taught):
                table = trained.hand(given, "sudoku", trained.block_of("sudoku", name))
                learned["sudoku", name] = table
            fact = {"chain": chain.name, "method": "shared", "source": "answers"}
            fact |= {"inner": chain.inner, "taught": chain.taught, "seconds": 1.5, "exact": True}
            fact |= {"in_use": {"hidden": 100}, "places": {"hidden": 320}}
            told = {"causes": 64, "known": True, "check": {"answers": 6}}
            if record.ruled:
                told |= {"ruled": {"causes": 64, "states": 1152, "on": 3328, "answers": 30}}
                told["check"] |= {"ruled": {"causes": 64, "states": 1152, "on": 3400, "answers": 6}}
            facts.append(fact | {"answers": told})
        return learned, facts

    monkeypatch.setattr(inner, "train", made_up)
    arguments = ("size=small", "task=sudoku", "seeds=2", "lesson=30", "random=7", "few=5")
    arguments = (*arguments, "workers=1")
    text = "small size, task sudoku, {'random': 7, 'few': 5}, device cpu, lesson 30"
    text = f"{text}, compare 0, share 0.3, chains writes,conflict,naked"
    lines = run(learn, monkeypatch, capsys, *arguments, "ruled=1", "pool=8")
    assert lines[0] == f"{text}, ruled 1, pool 8"
    writes, conflict, naked = (json.loads(line) for line in lines[1:])
    ((record, given, _),) = calls
    assert record.ruled is True and record.marks is False and record.forced is False
    assert record.together is None and record.teacher is False
    count = {"causes": 64, "states": 1152, "on": 3328, "answers": 30}
    assert writes["ruled"] == count | {"check": count | {"on": 3400, "answers": 6}}
    assert "ruled" not in conflict and "ruled" not in naked
    assert writes["in_use"] == {"hidden": 100} and writes["places"] == {"hidden": 320}
    # The model of the training has the spare units: 16 places more for each unit.
    plain = shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, SIZE.order)
    assert (places_of(plain), places_of(given)) == (192, 192 + 8 * 16)
    # With the three other arguments, the head has the four, and the pool comes last.
    calls.clear()
    given = ("ruled=1", "forced=1", "together=9", "marks=1")
    head = run(learn, monkeypatch, capsys, *arguments, *given)[0]
    assert head == f"{text}, together 9, marks 1, forced 1, ruled 1"
    ((record, given, _),) = calls
    assert record.marks and record.forced and record.ruled
    assert record.together(SIZE, 2).shape == (9, 16)
    assert places_of(given) == 192
    # Without the arguments, the record, the model, the head and the lines are as before.
    calls.clear()
    lines = run(learn, monkeypatch, capsys, *arguments)
    assert lines[0] == text
    ((record, given, _),) = calls
    assert record.ruled is False and places_of(given) == 192
    for line in map(json.loads, lines[1:]):
        assert not {"ruled", "in_use", "places"} & set(line)
    assert run(learn, monkeypatch, capsys, *arguments, "ruled=0", "pool=0") == lines
    # The errors of the arguments, before any training.
    calls.clear()
    for given, reason in (
        (("ruled=2",), "The argument `ruled` is 0 or 1."),
        (("pool=-1",), "The argument `pool` is 0 or more."),
        (("ruled=1", "chains=conflict,naked"), "The argument `ruled` needs the chain `writes`"),
    ):
        with pytest.raises(SystemExit) as error:
            run(learn, monkeypatch, capsys, *arguments, *given)
        assert reason in str(error.value)
    assert calls == []
    # `problems_of` gives the setting to the record, and nothing else changes with it.
    boxes = scripts["regions"].boxes(4)
    old, new = learn.problems_of("sudoku", boxes), learn.problems_of("sudoku", boxes, ruled=True)
    assert (old.ruled, new.ruled) == (False, True)
    same = dataclasses.replace(new, ruled=False, draw=old.draw, fresh=old.fresh, known=old.known)
    assert same == old
