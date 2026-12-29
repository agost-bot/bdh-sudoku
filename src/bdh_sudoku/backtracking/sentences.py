"""The sentences of a search: what follows from a state, for each task.

A lesson with no teacher makes the target of a neuron from the state of a search and from
tables that a count fills from the answers of its problems. The functions here are the steps
from the tables to a target. Each one is a sentence about a search, and none names a task:
this module has no cell, no row, no variable, no clause and no maze, and it imports no
module of a task. The lessons of Sudoku (`answers.cause_roles`), of the formulas
(`sat_answers.cause_roles`) and of the maze (`maze_answers.move_roles`) call them.

The words. A state is a set of **candidates** that are alive: a digit in a cell, a literal
of a formula. An **answer** has some of the candidates. A candidate is a whole number, the
column of a table (answers, candidates) that is True for a candidate of the answer. The
counts give two tables:

- A **cause** is a set of candidates of which each answer has exactly one
  (`answers.causes_of` is the search for the causes). `members` has the causes as a table.
- Two candidates are **never together** if no answer has both (`never_together`).

The sentences:

1. `single`: a candidate is the one that is left of a cause. Each answer has one candidate
   of the cause, so each answer in the state has this one.
2. `dead`: a cause has no candidate left. No answer is in the state.
3. `removed`: a candidate that is **written** removes each candidate that is never together
   with it. Written means: the search takes it as a part of the answer. What writes a
   candidate is the affair of the lesson: a single one, a clue, a guess.
4. `open_causes`: a cause has more than one candidate left. The search can choose there.
5. `first`: of the things that the search can choose, it takes the first one in their order.

The sentences 1 to 3 hold for each task whose answers have the tables: they are steps of
logic from "exactly one" and "never both", and no choice by hand for a task. The
sentences 4 and 5 are the order of the tries of the hand-written search. All five were
written by hand. They say what the hand-written search needs from the neurons that it reads, and a
lesson with these targets still tells such a neuron its role.

`one_place` reads no rule, but it finds no place: its caller says which place of an
answer each candidate has. For Sudoku this is the cell of a candidate, which the number of
the candidate gives. This number was written by hand, as before this module.

`inside` is no sentence of the search. It is a count for a **mark**: a state with an answer
of a table inside is sound, whatever the neurons of the state say. A lesson with marks has
such targets in the place of the second sentence (`inner.Problems.marks`).

`forced` is no sentence of the search either. It is a count for the first sentence: a
candidate that each answer inside a state has. No cause goes into it. In a state that is
made for one cause, it says what `single` says (`inner.Problems.forced`).

`ruled_out` is no sentence of the search either. It is a count for the removal of
candidates: a candidate that no answer inside a state has. No cause, no written candidate
and no table of the candidates that are never together goes into it. In a state that is
made for one cause, it removes what the sentences 1 and 3 remove, and in some of these
states more (`experiments/targets_at_once/removal_count.py`). `ruled_times` is the sum of
this count over the causes and the written candidates of a state, one at a time: the
number of times that a candidate is removed (`inner.Problems.ruled`). The lessons of
Sudoku have it for the removal of candidates, and those of the formulas for the removal
of a literal (`sat_answers.cause_roles` with `used`).
"""

import numpy as np


def _whole(cause, width):
    """Raise a `ValueError` if a candidate of a cause is no whole number from 0 to
    `width` - 1: a table would take -1 as the last candidate, with no error."""
    for candidate in cause:
        whole = isinstance(candidate, (int, np.integer)) and not isinstance(candidate, bool)
        if not whole or not 0 <= candidate < width:
            text = f"The candidate {candidate!r} of a cause is no whole number"
            raise ValueError(f"{text} from 0 to {width - 1}.")


def members(found, width):
    """Return the causes as a table (causes, candidates) of 0 and 1: 1 for a candidate of
    the cause. `found` is a list of causes, and a cause is a list of the numbers of its
    candidates. A number that is no whole number from 0 to `width` - 1 is a `ValueError`: a
    table would take -1 as the last candidate, with no error."""
    table = np.zeros((len(found), width), dtype=np.float32)
    for number, cause in enumerate(found):
        _whole(cause, width)
        table[number, list(cause)] = 1
    return table


def never_together(used):
    """Return for each two candidates if no answer has both: a table of True and False
    (candidates, candidates), with False for a candidate and itself. `used` (answers,
    candidates) is True for a candidate that the answer has. This is a count, with no cause
    and no rule. A candidate that no answer has is never together with any candidate."""
    hot = np.asarray(used, dtype=bool).astype(np.float32)
    never = (hot.T @ hot) == 0
    np.fill_diagonal(never, False)
    return never


def both(used, never, part=20_000):
    """Return the number of the answers of `used` (answers, candidates) that have two
    candidates which the table `never` keeps apart (`never_together`). With answers that the
    count did not get, this is a check of the table: it must be 0."""
    used = np.asarray(used, dtype=bool)
    table = np.asarray(never, dtype=np.float32)
    total = 0
    for begin in range(0, len(used), part):
        hot = used[begin : begin + part].astype(np.float32)
        total += int((((hot @ table) * hot).sum(axis=1) > 0).sum())
    return total


# The most numbers of a table (states, answers) that a count of the answers inside a
# state makes at a time (`inside`).
INSIDE_CELLS = 2**26


def inside(alive, used):
    """Return the states (states,) in which an answer of the table `used` (answers,
    candidates) is inside: each candidate of the answer is alive. This is a count of
    answers, and no sentence of the search: such a state is sound for sure, and a state
    with no answer of the table inside is dead only if the table has each answer that the
    state can have. The states are counted in parts, so that a table (states, answers) of
    a part has `INSIDE_CELLS` numbers at most: this changes no number."""
    used = np.asarray(used, dtype=np.float32)
    gone = ~(np.asarray(alive) > 0)
    part = max(1, INSIDE_CELLS // max(1, len(used)))
    out = np.zeros(len(gone), dtype=bool)
    for begin in range(0, len(gone), part):
        some = gone[begin : begin + part].astype(np.float32)
        out[begin : begin + part] = ((some @ used.T) == 0).any(axis=1)
    return out


# The most answers of the count of the forced candidates, and one more: a number of 32
# bits counts the answers inside a state, and it is exact below 2**24.
FORCED_MOST = 2**24


def forced(alive, used, part=None):
    """Return for each candidate of each state if the answers of the table `used` (answers,
    candidates) force it (states, candidates): the candidate is alive, an answer of the
    table is inside the state, and each answer inside has the candidate. This is a count
    of answers, and no sentence of the search: no cause goes into it. The first of the
    three follows from the other two: each candidate of an answer inside is alive.

    It is not the sentence `single`. In a state with one answer of the table inside, each
    candidate of that answer is forced, and `single` can say this of none. In a state with
    no answer of the table inside, no candidate is forced, and `single` can still say it
    of some. In a state that is made for one cause, with a part of the candidates of the
    cause and each candidate of each other cause, it says what `single` says for that
    cause if the table has enough answers. With too few, it differs: a candidate that no
    answer has is never forced, and a candidate that each answer with another one has is
    forced with it.

    The states are counted `part` at a time, which changes no number. With no `part`, a
    table (states, answers) of a part has `INSIDE_CELLS` numbers at most. A `part` that is
    no whole number of 1 or more is a `ValueError`. So is a table with `FORCED_MOST`
    answers or more: the count of the answers inside a state is a number of 32 bits, which
    is exact below that."""
    used = np.asarray(used, dtype=np.float32)
    alive = np.asarray(alive) > 0
    out = np.zeros(alive.shape, dtype=bool)
    if len(used) >= FORCED_MOST:
        text = f"The count of the forced candidates is exact for fewer than {FORCED_MOST:,}"
        raise ValueError(f"{text} answers: the table has {len(used):,}.")
    if part is None:
        part = max(1, INSIDE_CELLS // max(1, len(used)))
    if not isinstance(part, (int, np.integer)) or isinstance(part, bool) or part < 1:
        raise ValueError(f"A part of the states is a whole number of 1 or more, not {part!r}.")
    # A whole number of NumPy with few bits would leave its range at `begin + part`.
    part = int(part)
    for begin in range(0, len(alive), part):
        some = alive[begin : begin + part]
        within = (((~some).astype(np.float32) @ used.T) == 0).astype(np.float32)
        count = within.sum(axis=1, keepdims=True)
        out[begin : begin + part] = some & (count > 0) & ((within @ used) == count)
    return out


def ruled_out(alive, used, written=None, part=None):
    """Return for each candidate of each state if the answers of the table `used` (answers,
    candidates) rule it out (states, candidates): the candidate is alive, an answer of the
    table is inside the state, and no answer inside has the candidate. This is a count of
    answers, and no sentence of the search: no cause goes into it.

    With `written` (states, candidates), above 0 for a candidate that the search took as a
    part of the answer (a clue, a guess), an answer is inside a state only if it also has
    each written candidate of the state. A written candidate that is not alive leaves no
    answer inside. In a state with no answer of the table inside, no candidate is ruled
    out: the count says nothing there.

    It is not the sentences `single` and `removed`. They remove a candidate only if a
    candidate that is never together with it is written or single in a cause. The count
    also rules out a candidate if each answer inside has one of two or more candidates
    that are never together with it. With too few answers, it rules out too much: a
    candidate that an answer outside the table has.

    The states are counted `part` at a time, which changes no number, and the limits of
    `part` and of the number of the answers are those of `forced`."""
    used = np.asarray(used, dtype=np.float32)
    alive = np.asarray(alive) > 0
    out = np.zeros(alive.shape, dtype=bool)
    if len(used) >= FORCED_MOST:
        text = "The count of the candidates that are ruled out is exact for fewer than"
        raise ValueError(f"{text} {FORCED_MOST:,} answers: the table has {len(used):,}.")
    if written is not None and np.shape(written) != alive.shape:
        text = f"The table of the written candidates has the form {np.shape(written)}"
        raise ValueError(f"{text}, and not {alive.shape}.")
    if part is None:
        part = max(1, INSIDE_CELLS // max(1, len(used)))
    if not isinstance(part, (int, np.integer)) or isinstance(part, bool) or part < 1:
        raise ValueError(f"A part of the states is a whole number of 1 or more, not {part!r}.")
    # A whole number of NumPy with few bits would leave its range at `begin + part`.
    part = int(part)
    for begin in range(0, len(alive), part):
        some = alive[begin : begin + part]
        # For each answer: its candidates that are not alive in the state.
        missed = (~some).astype(np.float32) @ used.T
        if written is not None:
            marks = (np.asarray(written[begin : begin + part]) > 0).astype(np.float32)
            # And the written candidates of the state that the answer does not have.
            missed = missed + marks @ (1 - used).T
        within = (missed == 0).astype(np.float32)
        count = within.sum(axis=1, keepdims=True)
        out[begin : begin + part] = some & (count > 0) & ((within @ used) == 0)
    return out


RULED_MOST = 12
# The largest number of a table of `ruled_times` with whole numbers of 16 bits.
RULED_TOP = int(np.iinfo(np.int16).max)
# Real numbers of 64 bits have each whole number below this one: a sum of the written
# candidates of a state (`_add_written`) is below it.
EXACT = 2**53


def _add_written(out, marks, table, most):
    """Add to `out` (states, candidates) the product of the table of the written
    candidates `marks` (states, candidates) and `table` (candidates, candidates) of 0
    and 1: for each state, the sum of the lines of the table of its written candidates.
    `most` is a number that no sum is above. The product is one of real numbers, and it
    is exact: real numbers of 32 bits are exact below `FORCED_MOST`, and those of 64 bits
    take their place from there, up to `EXACT`: the caller refuses larger sums. A product
    of whole numbers of 16 bits gives the same numbers, and it took about 30 times as long
    for states of 729 candidates with one thread. The states go in parts, so that a table
    of real numbers has a quarter of `INSIDE_CELLS` numbers at most: this changes no
    number."""
    real = np.float32 if most < FORCED_MOST else np.float64
    lines = np.asarray(table).astype(real)
    part = max(1, INSIDE_CELLS // (4 * max(1, marks.shape[1])))
    for begin in range(0, len(marks), part):
        some = marks[begin : begin + part].astype(real)
        out[begin : begin + part] += (some @ lines).astype(out.dtype)


def ruled_times(alive, causes, used, written=None, part=None, each=False):
    """Return for each candidate of each state the number of times that the answers of the
    table `used` rule it out (states, candidates), as whole numbers: once for each cause
    that rules it out alone, and once for each written candidate that does.

    A cause rules a candidate out alone if the count `ruled_out` rules it out in the
    state that has the candidates of the cause as the given state has them, and each
    other candidate alive. `causes` is a list of causes, each a list of candidates. A
    written candidate rules a candidate out alone if the count rules it out in the state
    with each candidate alive and this one written. `written` (states, candidates) is
    the number of times that a candidate is written in a state: a clue, a guess.

    So the number is a sum of counts that each read the candidates of one cause, or one
    written candidate. No sentence of the search goes into it, and no table of the
    candidates that are never together. It is not `ruled_out` of the whole state: a
    candidate that two causes rule out has 2, one that only two causes together rule
    out has 0, and a state with no answer inside has numbers too. A candidate that is
    not alive in the given state can have a number: a cause other than its own reads it
    as alive. In a state with one candidate left of a cause, the cause rules out what
    the sentences 1 and 3 remove from the candidates that are alive. With two or more
    left, it can rule out more: the candidates that are never together with any of them.

    With `each`, a cause counts once for each of its candidates that is alive in the
    state, and not once: a cause with two candidates left that rules a candidate out
    adds 2. The candidates with a number above 0 are the same.

    The numbers are whole numbers of 16 bits. If a number can be above `RULED_TOP`, the
    sum is one of whole numbers of 64 bits, and the result has that type if a number is
    above `RULED_TOP`: no number wraps around.

    A cause with more than `RULED_MOST` candidates is a `ValueError`: a cause has a count
    for each subset of its candidates. So is a cause with no candidate, a cause with a
    candidate twice, and a candidate that is no whole number from 0 to the number of the
    candidates - 1 (`members`): a table would take -1 as the last candidate and 1.9 as 1,
    and a candidate that is there twice would count twice. A number of `written` that is
    no whole number of 0 or more is a `ValueError` too, and so is a table of `written`
    with a number so large that the sum of a state can be `EXACT` or more. `part` is that
    of `ruled_out`."""
    alive = np.asarray(alive) > 0
    width = alive.shape[1]
    out = np.zeros(alive.shape, dtype=np.int16)
    # No number of the sum is above `most`: while it is `RULED_TOP` at most, 16 bits do.
    most = 0
    for cause in causes:
        cause = list(cause)
        _whole(cause, width)
        cause = [int(candidate) for candidate in cause]
        if len(set(cause)) < len(cause) or not cause:
            text = "has a candidate twice" if cause else "has no candidate"
            raise ValueError(f"A cause {text}: {cause}.")
        if len(cause) > RULED_MOST:
            text = f"A cause has {len(cause)} candidates: the counts of the subsets of a cause"
            raise ValueError(f"{text} are for {RULED_MOST} at most.")
        cause = np.asarray(sorted(cause), dtype=np.intp)
        bits = 1 << np.arange(len(cause))
        states = np.ones((2 ** len(cause), width), dtype=bool)
        states[:, cause] = (np.arange(len(states))[:, None] & bits) > 0
        table = ruled_out(states, used, part=part).astype(np.int16)
        if each:
            table = table * states[:, cause].sum(axis=1, keepdims=True).astype(np.int16)
        most += int(table.max())
        if most > RULED_TOP and out.dtype == np.int16:
            out = out.astype(np.int64)
        out += table[alive[:, cause] @ bits]
    if written is not None:
        if np.shape(written) != alive.shape:
            text = f"The table of the written candidates has the form {np.shape(written)}"
            raise ValueError(f"{text}, and not {alive.shape}.")
        marks = np.asarray(written)
        whole = marks.dtype.kind in "biu"
        if marks.dtype.kind == "f":
            whole = bool(np.isfinite(marks).all() and (marks == np.floor(marks)).all())
        if not whole or (marks.size and marks.min() < 0):
            text = "A number of the table of the written candidates is no whole number"
            raise ValueError(f"{text} of 0 or more.")
        full = np.ones((width, width), dtype=bool)
        table = ruled_out(full, used, np.eye(width, dtype=bool), part)
        # The sums of the states are sums of whole numbers: a sum of real numbers of 16
        # bits rounds 32,752 + 7 to 32,752, and the bound would be too low.
        if marks.size and int(marks.max()) * width >= EXACT:
            text = "A number of the table of the written candidates is too large"
            raise ValueError(f"{text}: the sum of a state can be 2^53 or more.")
        most += int(marks.astype(np.int64).sum(axis=1).max()) if marks.size else 0
        if most > RULED_TOP and out.dtype == np.int16:
            out = out.astype(np.int64)
        _add_written(out, marks, table, most)
    if out.dtype != np.int16 and (not out.size or out.max() <= RULED_TOP):
        out = out.astype(np.int16)
    return out


def single(alive, table):
    """Return for each candidate of each state the number of the causes in which it is
    single: it is alive, and no other candidate of the cause is. `alive` (states,
    candidates) is above 0 for a candidate that is alive, and `table` is `members` of the
    causes. The result has the form of `alive`."""
    alive = (np.asarray(alive) > 0).astype(np.float32)
    alone = ((alive @ table.T) == 1).astype(np.float32)
    return alive * (alone @ table)


def dead(alive, table):
    """Return for each state if a cause has no alive candidate (states,): the state has no
    answer then. With no cause, no state is dead."""
    alive = (np.asarray(alive) > 0).astype(np.float32)
    return ((alive @ table.T) == 0).any(axis=1)


def removed(written, never):
    """Return for each candidate of each state the number of times that it is removed: the
    number of times that the candidates which are never together with it are written.
    `written` (states, candidates) has the number of times that a candidate is written,
    and `never` is the table of `never_together`. A table of another form than
    (candidates, candidates) is a `ValueError`."""
    written = np.asarray(written, dtype=np.float32)
    never = np.asarray(never, dtype=np.float32)
    if never.shape != (written.shape[1], written.shape[1]):
        text = f"The table of the candidates that are never together has the form {never.shape}"
        raise ValueError(f"{text}, and not ({written.shape[1]}, {written.shape[1]}).")
    return written @ never


def open_causes(alive, table):
    """Return for each cause of each state if it is open (states, causes): more than one of
    its candidates is alive. For a cause of two candidates: both are. The sums of the
    formulas of the earlier runs had "each candidate of the cause is alive" here, which is
    the same for a cause of two candidates and another thing for a wider one."""
    alive = (np.asarray(alive) > 0).astype(np.float32)
    return (alive @ table.T) > 1


def first(option):
    """Return True for the first thing of each line that is above 0 (states, things), in the
    order of the things, and False for each other one. A line with none has no True."""
    option = np.asarray(option) > 0
    return option & (np.cumsum(option, axis=1) == 1)


def one_place(found, place_of):
    """Return for each cause if its candidates have one place of the answer in common
    (causes,). `place_of` has the place of each candidate: an answer is a text, and a
    candidate is one character in one place of it. The caller gives the places, and the
    function finds none. The neurons that give the answer read the candidates of a place,
    so a candidate that is single in such a cause is the character of its place. A
    candidate that is no whole number from 0 to the last candidate of `place_of` is a
    `ValueError`, as in `members`."""
    place_of = np.asarray(place_of)
    members(found, len(place_of))
    return np.array([len({int(place_of[k]) for k in cause}) == 1 for cause in found], dtype=bool)
