"""Tests of the sites "units" of the chain `writes` of Sudoku (`inner._unit_sites`): each
inner neuron of a training reads the candidates of one unit. And tests of the experiment
`experiments/shared_cells`."""

import collections
import dataclasses
import importlib
import itertools
import json
import sys

import numpy as np
import pytest

from test_spare_places import ALONE, CARD, SET_NAMES, as_the_best, close_pairs, read_notes
from test_spare_places import read_run as read_pool_run
from test_spare_places import read_fit, solved, units_of_log

from bdh_sudoku.backtracking import inner, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "shared_cells"
POOL = REPO_DIR / "experiments" / "spare_places"
OTHER = REPO_DIR / "experiments" / "other_regions"
SIZE = inner.SMALL_SIZES
SCRIPTS = ("regions", "layouts", "train", "pool", "fit", "cells")
# Two rows and two boxes as the regions of the small grid: the answers give 2 units more
# than the rules name, the halves of the two other rows together.
TWO_ROWS = ((0, 1, 2, 3), (4, 5, 8, 9), (6, 7, 10, 11), (12, 13, 14, 15))
MORE = ((0, 1, 12, 13), (2, 3, 14, 15))
# The numbers of a short training on the processor.
SHORT = {"searches": 300, "random": 20_000, "few": 20_000, "steps": 3000, "calm": 500}
SHORT |= {"harden": 1500, "batch": 1024, "device": "cpu"}


@pytest.fixture(scope="module")
def scripts():
    """The scripts of the experiment, and those of `experiments/spare_places` and of
    `experiments/other_regions`, which they read, as modules. They import each other by
    their names, so the three folders are on the path while the tests of this file run. A
    module that another test loaded with one of these names is set aside, and it comes
    back at the end."""
    kept = {name: sys.modules.pop(name) for name in SCRIPTS if name in sys.modules}
    folders = [str(FOLDER), str(POOL), str(OTHER)]
    sys.path[:0] = folders
    try:
        yield {name: importlib.import_module(name) for name in SCRIPTS}
    finally:
        for folder in folders:
            while folder in sys.path:
                sys.path.remove(folder)
        for name in SCRIPTS:
            sys.modules.pop(name, None)
        sys.modules.update(kept)


def build(**more):
    return shared.build(SIZE.rows, SIZE.columns, SIZE.variables, SIZE.clauses, SIZE.order, **more)


@pytest.fixture(scope="module")
def pooled():
    """The small model with a pool of 4 spare units."""
    return build(pool=4)


def chain_of(scripts, sites="units"):
    return dataclasses.replace(scripts["train"].CHAINS["writes"], sites=sites)


def allowed(tie):
    """Return which weights of a table have a class (lines, columns)."""
    return (tie.ids.cpu().numpy() < tie.classes).reshape(tie.shape)


def test_each_inner_neuron_reads_one_unit(scripts, pooled):
    """The sites "units" are the digits, and an inner neuron of `writes` has weights for the
    candidates of the cells of one unit only. The units come from the causes: the kinds of
    the inner groups get them in turn."""
    pool = scripts["pool"]
    chain = chain_of(scripts)
    assert chain.sites == "units" and inner.UNIT_SITES == {"writes": "units"}
    assert scripts["train"].CHAINS["writes"].sites == "digits"
    layout = inner.Layout("sudoku", chain, inner.sizes_of(pooled, "sudoku"), 4)
    # The chain has the form of a chain with these sites: its block of `wide` is the block
    # with the target, and no inner block.
    assert refused(layout) is None
    causes = pool.causes_of(TWO_ROWS, MORE)
    units = sorted(pool.units_of(TWO_ROWS, MORE))
    # 4 rows and 4 columns, the 2 boxes of the regions (the 2 other regions are rows), and
    # the 2 units that the answers give more.
    assert len(causes) == 16 + 12 * 4 and len(units) == 12
    sites, reason = inner._unit_sites(layout, 4, causes)
    assert reason is None
    plain = inner._counted_sites(layout, 4, True)
    assert np.array_equal(sites.spots, plain.spots) and sites.spots.tolist() == [[0], [1], [2], [3]]
    for name in plain.site:
        assert np.array_equal(sites.site[name], plain.site[name])
        assert np.array_equal(sites.kind[name], plain.kind[name])
    assert plain.reads is None and not sites.rest
    # A training has 4 times the neurons of the model: 256, 256 and 512 in the three
    # groups of the block, which is 64, 64 and 128 kinds for each digit.
    widths = [layout.width[name] for name in ("hidden_row", "hidden_column", "hidden_box")]
    assert widths == [256, 256, 512]
    (name,) = sites.reads
    reads = sites.reads[name]
    assert name == "hidden" and reads.shape == (1024, 64) and reads.dtype == bool
    first = {0: 0, 1: 64, 2: 128}
    kinds = np.concatenate(
        [first[group] + np.arange(width) // 4 for group, width in enumerate(widths)]
    )
    for line in (0, 3, 4, 255, 256, 511, 512, 700, 1023):
        unit = units[kinds[line] % 12]
        wanted = np.zeros(64, dtype=bool)
        wanted[[cell * 4 + digit for cell in unit for digit in range(4)]] = True
        assert np.array_equal(reads[line], wanted)
    # Each line has the 16 candidates of the 4 cells of its unit, and each unit has 21 or
    # 22 kinds: 256 kinds for 12 units.
    assert (reads.sum(axis=1) == 16).all()
    counts = np.bincount(kinds[::4] % 12, minlength=12)
    assert sorted(set(counts.tolist())) == [21, 22] and counts.sum() == 256
    # The classes of the weights: a neuron reads the candidates of its own digit in the
    # cells of its unit. With the sites "digits" it reads its digit in each cell.
    ties, _, _ = inner._ties(layout, sites, "cpu")
    wide, _, _ = inner._ties(layout, plain, "cpu")
    line, column = np.arange(1024)[:, None], np.arange(64)[None, :]
    same_digit = line % 4 == column % 4
    assert np.array_equal(allowed(wide["hidden"]), same_digit)
    assert np.array_equal(allowed(ties["hidden"]), same_digit & reads)
    assert allowed(ties["hidden"]).sum() == 1024 * 4 < allowed(wide["hidden"]).sum() == 1024 * 16
    # The block with the target has the classes of the sites "digits": nothing is new.
    assert np.array_equal(allowed(ties["writes"]), allowed(wide["writes"]))
    assert ties["writes"].classes == wide["writes"].classes
    # Two neurons of one kind have the same weights in two sites: the classes of a kind do
    # not depend on its digit.
    ids = ties["hidden"].ids.cpu().numpy().reshape(1024, 64)
    for kind in (0, 5, 63):
        lines = [kind * 4 + digit for digit in range(4)]
        rows = [ids[one].reshape(16, 4)[:, digit] for digit, one in enumerate(lines)]
        assert all(np.array_equal(rows[0], row) for row in rows[1:])
    # The hand-written rule of the model with these units is inside: each of its neurons
    # reads one unit.
    reference = pool.reference(SIZE, TWO_ROWS, 4, MORE)
    table = trained.hand(reference, "sudoku", trained.block_of("sudoku", "hidden"))
    used = table[np.any(table != 0, axis=1)]
    assert len(used) == 12 * 16
    cells = [set((np.flatnonzero(row) // 4).tolist()) for row in used]
    assert {tuple(sorted(one)) for one in cells} == set(units)


def test_causes_that_give_no_units(scripts, pooled):
    """The causes give no sites "units" if a cause that is no cell has two digits, if a set
    of cells is a cause for some digits only, if there is no unit, or if a block has fewer
    kinds for a unit than the unit has cells."""
    pool = scripts["pool"]
    chain = chain_of(scripts)
    layout = inner.Layout("sudoku", chain, inner.sizes_of(pooled, "sudoku"), 4)
    causes = pool.causes_of(TWO_ROWS, MORE)
    cells = [cause for cause in causes if len({candidate // 4 for candidate in cause}) == 1]
    rest = [cause for cause in causes if cause not in cells]
    assert len(cells) == 16 and len(rest) == 48
    mixed = [[0, 5, 10, 15]]
    assert inner._unit_sites(layout, 4, causes + mixed) == (
        None,
        "A cause that is no cell has more than one digit.",
    )
    assert inner._unit_sites(layout, 4, cells + rest[1:]) == (
        None,
        "A set of cells is a cause for some digits only.",
    )
    assert inner._unit_sites(layout, 4, cells) == (None, "The causes have no unit.")
    # The causes of the cells alone change nothing, and neither does their order.
    whole, _ = inner._unit_sites(layout, 4, causes)
    again, _ = inner._unit_sites(layout, 4, rest[::-1])
    assert np.array_equal(whole.reads["hidden"], again.reads["hidden"])
    # The model with no pool and no spare neurons has 48 kinds for each digit: 4 for each
    # of the 12 units, and 3 for each of 13.
    plain = build()
    tight = inner.Layout("sudoku", chain, inner.sizes_of(plain, "sudoku"), 1)
    sites, reason = inner._unit_sites(tight, 4, causes)
    assert reason is None and sites.reads["hidden"].shape == (192, 64)
    more = [[cell * 4 + digit for cell in (0, 5, 10, 15)] for digit in range(4)]
    sites, reason = inner._unit_sites(tight, 4, causes + more)
    assert sites is None
    assert reason == (
        "The block hidden has 48 kinds of neurons for 13 units: "
        "fewer for a unit than the unit has cells."
    )
    # A group with a number of neurons that is no whole number for each digit.
    odd = inner.Layout("sudoku", chain, inner.sizes_of(plain, "sudoku"), 1)
    odd.width = odd.width | {"hidden_row": 66}
    with pytest.raises(ValueError, match="The group hidden_row has 66 neurons"):
        inner._unit_sites(odd, 4, causes)


def refused(layout):
    """Return why a chain cannot have the sites "units" (`inner._unit_form`), or None."""
    try:
        inner._unit_form(layout)
    except ValueError as error:
        return str(error)
    return None


def test_the_sites_of_a_chain_with_units(scripts, pooled):
    """`sites_of` makes the sites "units" from the causes of the answers: none without
    them, and no sites with the reason if the causes have no units. A chain from answers
    can have these sites, and a table of `reads` of another form is an error."""
    pool = scripts["pool"]
    chain = chain_of(scripts)
    sizes = inner.sizes_of(pooled, "sudoku")
    layout = inner.Layout("sudoku", chain, sizes, 4)
    causes = pool.causes_of(TWO_ROWS, MORE)
    given, targets = {"cand": np.zeros((1, 64))}, {"writes": np.zeros((1, 128))}
    with pytest.raises(ValueError, match="The sites `units` of Sudoku come from the causes"):
        inner.sites_of("sudoku", SIZE, layout, given, targets)
    sites, same, goals, facts = inner.sites_of(
        "sudoku", SIZE, layout, given, targets, causes=causes
    )
    assert same is given and goals is targets and facts == {"sites": 4}
    wanted, _ = inner._unit_sites(layout, 4, causes)
    assert np.array_equal(sites.reads["hidden"], wanted.reads["hidden"])
    sites, same, goals, facts = inner.sites_of(
        "sudoku", SIZE, layout, given, targets, causes=causes + [[0, 5, 10, 15]]
    )
    assert sites is None and same is given and goals is targets
    assert facts == {"failed": "A cause that is no cell has more than one digit."}
    # The form of a chain from answers: the sites "units" are there, and another name is
    # not.
    inner._answer_form("sudoku", chain, sizes, 4)
    with pytest.raises(ValueError, match="The task sudoku has no sites `rows`"):
        inner._answer_form("sudoku", dataclasses.replace(chain, sites="rows"), sizes, 4)
    # A chain of another form has no such sites. An inner block of `wide` or of `plain`
    # would read each digit in the cells of its unit, and the spare kinds of a block of
    # `tight` have no weight, so the units would not get as many neurons each. The error
    # comes before a lesson is made, and from the sites themselves. The block with the
    # target is a block of `wide` in the chain of the module, and stays one.
    assert chain.wide == ("writes",) and not chain.plain and not chain.tight and not chain.late
    assert refused(layout) is None and refused(inner.Layout("sudoku", chain, sizes, 1)) is None
    for key in ("wide", "plain", "tight"):
        odd = dataclasses.replace(chain, **{key: (*getattr(chain, key), "hidden")})
        text = "The chain writes has the sites `units`: its inner block hidden is a block"
        text = f"{text} of `{key}`"
        for spare in (1, 4):
            with pytest.raises(ValueError, match=text):
                inner._answer_form("sudoku", odd, sizes, spare)
        with pytest.raises(ValueError, match=text):
            inner._unit_sites(inner.Layout("sudoku", odd, sizes, 4), 4, causes)
    # A chain with a block of `late` gets its sites again after the search for them
    # (`late_sites`), without the table of what a neuron reads.
    guess = next(one for one in inner.ANSWER_CHAINS["sudoku"] if one.name == "guess")
    assert guess.late == ("branch",) and guess.sites == "cells"
    inner._answer_form("sudoku", guess, sizes, 4)
    late = dataclasses.replace(guess, sites="units")
    text = "The chain guess has the sites `units`: a chain with blocks of `late` has no such"
    with pytest.raises(ValueError, match=text):
        inner._answer_form("sudoku", late, sizes, 4)
    with pytest.raises(ValueError, match=text):
        inner._unit_sites(inner.Layout("sudoku", late, sizes, 4), 4, causes)
    # The sites of another task have no such name: an error before a lesson is made, and
    # an error of `sites_of`.
    for task in ("sat", "maze"):
        for mine in inner.ANSWER_CHAINS[task]:
            inner._answer_form(task, mine, inner.sizes_of(pooled, task), 4)
            with_units = dataclasses.replace(mine, sites="units")
            with pytest.raises(ValueError, match=f"The task {task} has no sites `units`"):
                inner._answer_form(task, with_units, inner.sizes_of(pooled, task), 4)
    with pytest.raises(ValueError, match="The task sat has no sites `units`"):
        inner.sites_of("sat", SIZE, layout, given, targets, causes=causes)
    # A table of another form than the weights of its block.
    short = dataclasses.replace(wanted, reads={"hidden": wanted.reads["hidden"][:, :60]})
    with pytest.raises(ValueError, match=r"The table `reads` of the block hidden has the form"):
        inner._ties(layout, short, "cpu")
    # A table for a block that the layout does not have changes nothing.
    other = dataclasses.replace(wanted, reads=wanted.reads | {"no_block": np.ones((2, 2))})
    ties, _, _ = inner._ties(layout, other, "cpu")
    mine, _, _ = inner._ties(layout, wanted, "cpu")
    assert np.array_equal(ties["hidden"].ids.cpu().numpy(), mine["hidden"].ids.cpu().numpy())


def no_teacher(*given, **named):
    raise AssertionError("The teacher got a question.")


def test_the_chain_writes_learns_with_one_unit_for_each_inner_neuron(
    scripts, pooled, monkeypatch
):
    """The chain `writes` trained on the processor with the sites "units", with no teacher,
    for regions whose answers give 2 units more than the rules name. A weight outside the
    unit of its neuron is 0 from the first step on, the training has each rule neuron
    before whole numbers come of it, and the learned rule is that of the hand-written
    model with the units of the answers."""
    train, pool = scripts["train"], scripts["pool"]
    chain = chain_of(scripts)
    for name in ("teacher", "_cause_sites", "states_of"):
        monkeypatch.setattr(inner, name, no_teacher)
    for name in ("sudoku_roles", "sudoku_steps", "search_states", "roles_of"):
        monkeypatch.setattr(trained, name, no_teacher)
    asked, real = [], inner.learn

    def learn(layout, given, targets, **named):
        asked.append((layout, named["sites"]))
        return real(layout, given, targets, **named)

    monkeypatch.setattr(inner, "learn", learn)
    kept = []

    def keep(names, tables):
        kept.append((names, {name: table.copy() for name, table in tables.items()}))

    given = {"sudoku": pool.problems_of(TWO_ROWS, MORE)}
    learned, (fact,) = inner.train(
        SIZE, pooled, ("sudoku",), {"sudoku": (chain,)}, problems=given, spare=4, seed=4,
        keep=keep, **SHORT,
    )
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["answers"]["causes"] == 64 and fact["answers"]["known"] is True
    assert fact["tried"] == [{"seed": 4, "fits": True, "wrong": 0}]
    assert not [name for name in fact if name.startswith("teacher")]
    (mine, sites), units = asked[0], sorted(pool.units_of(TWO_ROWS, MORE))
    wanted, _ = inner._unit_sites(mine, 4, pool.causes_of(TWO_ROWS, MORE))
    assert np.array_equal(sites.reads["hidden"], wanted.reads["hidden"])
    # The two stages: the inner neurons, and the block with the target. Before the pull
    # of the first one, each weight of an inner neuron outside its unit and outside its
    # digit is 0, and the weights are no whole numbers yet.
    assert [names for names, _ in kept] == [["hidden"], ["writes"]]
    before, after = kept[0][1]["hidden"], kept[1][1]["hidden"]
    line, column = np.arange(1024)[:, None], np.arange(64)[None, :]
    inside = sites.reads["hidden"] & (line % 4 == column % 4)
    assert before.shape == (1024, 64) and not before[~inside].any() and not after[~inside].any()
    assert np.abs(before - before.round()).max() > 0.001
    assert np.array_equal(after, after.round())
    # The training has each rule neuron of the 12 units before the pull: one for each
    # cell and each digit of a unit.
    kinds = pool.kinds_of(before, units, 4)
    assert kinds["of"] == kinds["found"] == 12 * 16 and kinds["missing"] == []
    # 192 neurons in use go to the 256 places of the model with its pool.
    assert fact["in_use"] == {"hidden_row+hidden_column+hidden_box": 192}
    assert fact["places"] == {"hidden_row+hidden_column+hidden_box": 256}
    wired = inner.wire(pooled, learned, SIZE)
    reference = pool.reference(SIZE, TWO_ROWS, 4, MORE)
    assert train.rule_of(wired, chain) == train.rule_of(reference, chain)
    assert train.rule_of(wired, chain) != train.rule_of(pool.reference(SIZE, TWO_ROWS, 4), chain)


def run(script, monkeypatch, capsys, *arguments):
    """Run a script with arguments and return the lines of its output."""
    monkeypatch.setattr(sys, "argv", [f"{script.__name__}.py", *arguments])
    script.main()
    return capsys.readouterr().out.splitlines()


def test_the_argument_sites_of_the_script_of_the_pool(scripts, monkeypatch, capsys):
    """With `sites=units`, the script of the pool trains the chain `writes` with the sites
    "units", and each other chain as before. The first line says so."""
    train, pool = scripts["train"], scripts["pool"]
    calls = []

    class Stop(Exception):
        pass

    def made_up(size, given, tasks, chains, **options):
        calls.append(chains)
        raise Stop

    monkeypatch.setattr(inner, "train", made_up)
    arguments = ("layout=9", "seeds=0", "lesson=30", "random=7", "few=5", "workers=1")
    with pytest.raises(Stop):
        run(pool, monkeypatch, capsys, *arguments, "sites=units")
    head = capsys.readouterr().out.splitlines()[0]
    text = "small size, layout 9, pool 4, spare 4, {'random': 7, 'few': 5}, device cpu"
    assert head == f"{text}, lesson 30, compare 0, chains writes,conflict,naked, sites units"
    with pytest.raises(Stop):
        run(pool, monkeypatch, capsys, *arguments, "sites=units", "tries=2")
    assert capsys.readouterr().out.splitlines()[0].endswith("naked, tries 2, sites units")
    with pytest.raises(Stop):
        run(pool, monkeypatch, capsys, *arguments, "sites=digits")
    assert capsys.readouterr().out.splitlines()[0].endswith("chains writes,conflict,naked")
    with pytest.raises(Stop):
        run(pool, monkeypatch, capsys, *arguments)
    known = tuple(train.CHAINS.values())
    with_units = tuple(
        dataclasses.replace(chain, sites="units") if chain.name == "writes" else chain
        for chain in known
    )
    assert [chain.name for chain in known] == ["writes", "conflict", "naked"]
    assert [chain.sites for chain in with_units] == ["units", "causes", "one"]
    two = tuple(dataclasses.replace(chain, tries=2) for chain in with_units)
    assert calls == [{"sudoku": with_units}, {"sudoku": two}, {"sudoku": known}, {"sudoku": known}]
    with pytest.raises(SystemExit, match="The argument `sites` is digits or units."):
        run(pool, monkeypatch, capsys, *arguments, "sites=rows")
    assert len(calls) == 4


def rule(unit, cell, digit, side=4):
    """Return the weights of the rule neuron of a unit, a cell and a digit."""
    line = np.zeros(side**3)
    line[[one * side + digit for one in unit]] = -1
    line[cell * side + digit] = 1
    return line


def test_the_neurons_between_two_rules(scripts):
    """`shared_of` counts, for each pair of units with common cells, the rule neurons of
    both units that a table has, and the neurons that do the common part of the two rules
    and are no rule neuron: each of them for the pairs with the most common cells."""
    pool, cells = scripts["pool"], scripts["cells"]
    units = [(0, 1, 2, 3), (0, 1, 2, 7), (0, 4, 8, 12), (1, 2, 5, 6)]
    # A pair with 1 common cell is none: the two rule neurons read no other common cell.
    assert cells.pairs_of(units) == [(0, 1, [0, 1, 2]), (0, 3, [1, 2]), (1, 3, [1, 2])]
    assert cells.pairs_of(units[2:]) == [] and (cells.HALF, cells.TENTH) == (0.5, 0.1)
    places = [
        (number, cell, digit) for number in range(4) for cell in units[number] for digit in range(4)
    ]
    whole = np.stack([rule(units[number], cell, digit) for number, cell, digit in places])
    used, forms = pool.rules_of(2.5 * whole, units, 4)
    assert used.tolist() == list(range(64)) and [tuple(form) for form in forms] == places
    keys = ("pairs", "places", "both", "one", "none", "between", "none_between", "neurons")
    empty = dict.fromkeys((*keys, "two_units"), 0)
    assert cells.shared_of(whole, units, 4) == {
        "3": empty | {"pairs": 1, "places": 12, "both": 12},
        "2": empty | {"pairs": 2, "places": 16, "both": 16},
    }
    # The two rule neurons of the cell 1 and the digit 2 leave, and one neuron does the
    # common part of the two rules: it reads the cells 0 and 2 as they do, and the cells 3
    # and 7, which one unit has each, with a half.
    between = np.zeros(64)
    between[[1 * 4 + 2, 0 * 4 + 2, 2 * 4 + 2, 3 * 4 + 2, 7 * 4 + 2]] = [2, -2, -2, -1, -1]
    gone = [places.index((0, 1, 2)), places.index((1, 1, 2))]
    table = np.concatenate([np.delete(whole, gone, axis=0), between[None, :], np.zeros((2, 64))])
    used, forms = pool.rules_of(table, units, 4)
    assert used.tolist() == list(range(63)) and forms[-1] is None and None not in forms[:-1]
    kinds = pool.kinds_of(table, units, 4)
    assert kinds["missing"] == [[0, 1, 2], [1, 1, 2]] and kinds["other"] == 1
    assert (kinds["in_use"], kinds["of"], kinds["found"], kinds["twice"]) == (63, 64, 62, 0)
    # The neuron counts for the pair with 3 common cells, and not again for the two pairs
    # with the cells 1 and 2, whose common cell 2 it reads too. The rule neuron that left
    # counts in each pair of its unit with the cell.
    # The neuron reads a cell that only the first unit has, and one that only the second
    # unit has: it reads both units.
    with_one = {"between": 1, "none_between": 1, "neurons": 1, "two_units": 1}
    assert cells.shared_of(table, units, 4) == {
        "3": empty | {"pairs": 1, "places": 12, "both": 11, "none": 1} | with_one,
        "2": empty | {"pairs": 2, "places": 16, "both": 14, "one": 2},
    }
    # A second neuron of this form for the place is one more neuron, and no more place.
    twice = np.concatenate([table, 3 * between[None, :]])
    assert cells.shared_of(twice, units, 4)["3"] == empty | {
        "pairs": 1, "places": 12, "both": 11, "none": 1, "between": 1, "none_between": 1,
        "neurons": 2, "two_units": 2,
    }
    # With the two rule neurons in the table too, the place has such a neuron, and it is
    # none of the places with the rule neuron of neither unit.
    lines = cells.shared_of(np.concatenate([whole, between[None, :]]), units, 4)
    assert lines["3"] == empty | {
        "pairs": 1, "places": 12, "both": 12, "between": 1, "neurons": 1, "two_units": 1,
    }
    # The same neuron for another digit, with the two rule neurons of the digit 2 gone: a
    # place with the rule neuron of neither unit, a place with a neuron between the two
    # rules, and they are two places.
    moved = np.roll(between, 1)
    assert moved.argmax() == 1 * 4 + 3 and moved[[0 * 4 + 3, 7 * 4 + 3]].tolist() == [-2, -1]
    lines = cells.shared_of(np.concatenate([table[:62], moved[None, :]]), units, 4)
    assert lines["3"] == empty | {
        "pairs": 1, "places": 12, "both": 11, "none": 1, "between": 1, "neurons": 1,
        "two_units": 1,
    }
    # A neuron with no weight above 0 is between no rules. One weight below 0 alone has
    # its largest weight, 0, at the first candidate, which is a place of the first pair.
    for never in (-np.eye(64)[2 * 4 + 0], -np.ones(64), -np.abs(between)):
        assert pool.rules_of(np.stack([never]), units, 4)[1] == [None]
        lines = cells.shared_of(np.concatenate([table[:62], never[None, :]]), units, 4)
        assert lines["3"] == empty | {"pairs": 1, "places": 12, "both": 11, "none": 1}
        assert lines["2"] == empty | {"pairs": 2, "places": 16, "both": 14, "one": 2}
    # What "reads both units" asks: a weight of a tenth of the largest weight or more, in
    # size, for a cell that only the one unit has and for a cell that only the other has.
    top = 1 * 4 + 2
    assert cells.reads_both(between, top, units[0], units[1], 4)
    assert cells.reads_both(between, top, units[1], units[0], 4)
    for weight, wanted in ((-0.19, False), (-0.2, True), (0.2, True), (0.0, False)):
        one_side = between.copy()
        one_side[7 * 4 + 2] = weight
        assert cells.reads_both(one_side, top, units[0], units[1], 4) is wanted
        assert cells.reads_both(one_side, top, units[1], units[0], 4) is wanted
        lines = cells.shared_of(np.concatenate([table[:62], one_side[None, :]]), units, 4)
        assert (lines["3"]["neurons"], lines["3"]["two_units"]) == (1, int(wanted))
    # A weight for another digit in such a cell is no weight of the rule.
    one_side[7 * 4 + 3] = -2
    assert not cells.reads_both(one_side, top, units[0], units[1], 4)
    # The count does not ask what a neuron reads outside the common cells. A neuron that
    # reads the 3 common cells only reads cells of one unit, does a part of its rule, and
    # counts as the neuron above does.
    part = np.zeros(64)
    part[[1 * 4 + 2, 0 * 4 + 2, 2 * 4 + 2]] = [2, -2, -2]
    assert pool.rules_of(np.stack([part]), units, 4)[1] == [None]
    lines = cells.shared_of(np.concatenate([whole, part[None, :]]), units, 4)
    assert lines["3"] == empty | {"pairs": 1, "places": 12, "both": 12, "between": 1, "neurons": 1}
    assert lines["2"] == empty | {"pairs": 2, "places": 16, "both": 16}
    assert not cells.reads_both(part, top, units[0], units[1], 4)
    # A weight in a common cell under a half of the largest weight: no such neuron of the
    # pair with 3 common cells. With the cell 2 weak, it reads the one other common cell of
    # no pair with the cells 1 and 2 either.
    weak = between.copy()
    weak[2 * 4 + 2] = -0.9
    lines = cells.shared_of(np.concatenate([table[:62], weak[None, :]]), units, 4)
    assert lines["3"] == empty | {"pairs": 1, "places": 12, "both": 11, "none": 1}
    assert lines["2"] == empty | {"pairs": 2, "places": 16, "both": 14, "one": 2}
    # With the cell 0 weak in its place, it is between the rules of the two pairs with the
    # cells 1 and 2: two places, and one neuron. Each of them has one of its two rule
    # neurons.
    weak = between.copy()
    weak[0 * 4 + 2] = -0.9
    lines = cells.shared_of(np.concatenate([table[:62], weak[None, :]]), units, 4)
    assert lines["3"] == empty | {"pairs": 1, "places": 12, "both": 11, "none": 1}
    assert lines["2"] == empty | {
        "pairs": 2, "places": 16, "both": 14, "one": 2, "between": 2, "neurons": 1,
    }
    # A weight of just a half counts, and the sign of the weights matters.
    weak[0 * 4 + 2] = -1.0
    lines = cells.shared_of(np.concatenate([table[:62], weak[None, :]]), units, 4)
    assert lines["3"]["neurons"] == 1 and lines["2"]["neurons"] == 0
    weak[0 * 4 + 2] = 1.0
    lines = cells.shared_of(np.concatenate([table[:62], weak[None, :]]), units, 4)
    assert lines["3"]["neurons"] == 0 and lines["2"]["neurons"] == 1
    # A rule neuron is never between two rules: the table with each rule neuron and the
    # rule neurons of a fifth unit with the same 3 common cells has none.
    more = [*units, (0, 1, 2, 11)]
    extra = np.stack([rule(more[4], cell, digit) for cell in more[4] for digit in range(4)])
    lines = cells.shared_of(np.concatenate([whole, extra]), more, 4)
    assert all(line["neurons"] == 0 and line["none"] == 0 for line in lines.values())
    assert lines["3"]["pairs"] == 3 and lines["3"]["places"] == 36
    # A neuron between the rules of this fifth unit and of the first two counts in each of
    # the three pairs with the 3 common cells: three places, and one neuron.
    lines = cells.shared_of(np.concatenate([whole, extra, between[None, :]]), more, 4)
    assert (lines["3"]["between"], lines["3"]["neurons"]) == (3, 1)
    assert lines["3"]["none_between"] == 0 and lines["2"]["between"] == 0
    # It reads both units of the first pair, and counts once.
    assert lines["3"]["two_units"] == 1 and lines["2"]["two_units"] == 0
    # A neuron that reads both units of the last of the three pairs only is such a neuron
    # too: each pair of its places is asked. One that reads the cell 3 only, which the
    # first unit alone has, reads both units of no pair.
    for cells_of, wanted in (((7, 11), 1), ((3,), 0), ((3, 11), 1), ((), 0)):
        last = np.zeros(64)
        last[[1 * 4 + 2, 0 * 4 + 2, 2 * 4 + 2]] = [2, -2, -2]
        last[[cell * 4 + 2 for cell in cells_of]] = -1
        lines = cells.shared_of(np.concatenate([whole, extra, last[None, :]]), more, 4)
        assert (lines["3"]["between"], lines["3"]["neurons"]) == (3, 1)
        assert lines["3"]["two_units"] == wanted and lines["2"]["two_units"] == 0


def test_the_lines_of_the_script_of_the_cells(scripts, monkeypatch, capsys, tmp_path):
    """The script is that of the pool with one more line in the notes of a training of
    `writes`: the line `shared`, after the line `kinds`. The training is made up."""
    pool, cells = scripts["pool"], scripts["cells"]
    model = pool.reference(SIZE, TWO_ROWS, 4, MORE)
    hidden = trained.hand(model, "sudoku", trained.block_of("sudoku", "hidden"))
    units = pool.units_of(TWO_ROWS, MORE)

    class Stop(Exception):
        pass

    def made_up(size, given, tasks, chains, **options):
        options["progress"]({"step": 3})
        options["keep"](["writes"], {"hidden": hidden + 1})
        options["keep"](["hidden"], {"hidden": hidden})
        raise Stop

    monkeypatch.setattr(inner, "train", made_up)
    monkeypatch.setattr(pool, "LOOKS", {})
    arguments = ("layout=9", "seeds=0", "lesson=30", "random=7", "few=5", "workers=1")
    first, second = tmp_path / "first.txt", tmp_path / "second.txt"
    with pytest.raises(Stop):
        run(cells, monkeypatch, capsys, *arguments, f"notes={first}", "sites=units")
    head = capsys.readouterr().out.splitlines()[0]
    assert head.startswith("small size, layout 9, pool 4") and head.endswith("sites units")
    lines = [json.loads(line) for line in first.read_text().splitlines()]
    assert [sorted(set(line) - {"seed", "time"}) for line in lines] == [
        ["state"], ["kinds"], ["shared"],
    ]
    assert lines[1]["kinds"] == pool.kinds_of(hidden, units, 4)
    assert lines[1]["kinds"]["found"] == 12 * 16 and lines[1]["kinds"]["missing"] == []
    assert lines[2]["shared"] == cells.shared_of(hidden, units, 4)
    counted = lines[2]["shared"]
    assert sum(line["places"] for line in counted.values()) > 0
    assert all(line["both"] == line["places"] for line in counted.values())
    assert all(line["neurons"] == 0 for line in counted.values())
    # The line is there for the run of this script only: the script of the pool, run
    # after it, has the line `kinds` alone.
    assert pool.LOOKS == {}
    with pytest.raises(Stop):
        run(pool, monkeypatch, capsys, *arguments, f"notes={second}")
    lines = [json.loads(line) for line in second.read_text().splitlines()]
    assert [sorted(set(line) - {"seed", "time"}) for line in lines] == [["state"], ["kinds"]]
    # A line that was there before the run is there after it, and the run has both.
    mine = {"mine": lambda table, some, side: len(some)}
    monkeypatch.setattr(pool, "LOOKS", dict(mine))
    third = tmp_path / "third.txt"
    with pytest.raises(Stop):
        run(cells, monkeypatch, capsys, *arguments, f"notes={third}")
    assert pool.LOOKS == mine
    lines = [json.loads(line) for line in third.read_text().splitlines()]
    assert [sorted(set(line) - {"seed", "time"}) for line in lines] == [
        ["state"], ["kinds"], ["mine"], ["shared"],
    ]
    assert lines[2]["mine"] == 12
    monkeypatch.setattr(pool, "LOOKS", {})
    # A pool with no place for the 2 units more: no hand-written model has them, and the
    # notes still count with each unit of the answers.
    small = tmp_path / "small.txt"
    capsys.readouterr()
    with pytest.raises(Stop):
        run(cells, monkeypatch, capsys, *arguments, f"notes={small}", "pool=0")
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith("small size, layout 9, pool 0")
    assert json.loads(out[2])["check"]["more"] == [list(unit) for unit in sorted(MORE)]
    lines = [json.loads(line) for line in small.read_text().splitlines()]
    assert lines[1]["kinds"] == pool.kinds_of(hidden, units, 4)
    assert lines[2]["shared"] == cells.shared_of(hidden, units, 4)
    # Answers that give sets which are no whole units: the units of the notes are those
    # that the rules name, and the count of the pairs of units has no line of numbers.
    real = pool.more_units
    monkeypatch.setattr(pool, "more_units", lambda *given: (None, real(*given)[1]))
    unknown = tmp_path / "unknown.txt"
    with pytest.raises(Stop):
        run(cells, monkeypatch, capsys, *arguments, f"notes={unknown}")
    lines = [json.loads(line) for line in unknown.read_text().splitlines()]
    named = pool.units_of(TWO_ROWS)
    assert len(named) == 10 and lines[1]["kinds"] == pool.kinds_of(hidden, named, 4)
    assert lines[1]["kinds"]["other"] == 2 * 16 and lines[2]["shared"] is None
    assert [sorted(set(line) - {"seed", "time"}) for line in lines] == [
        ["state"], ["kinds"], ["shared"],
    ]
    # An argument that the script of the pool does not have.
    with pytest.raises(SystemExit):
        run(cells, monkeypatch, capsys, *arguments, "shared=7")


WRITES_GROUP = "hidden_row+hidden_column+hidden_box"
# The arguments of the run of each log, in the order of `runs.sh`.
RUNS = {
    f"full_{name}_digits": (
        f"size=full layout={layout} seeds=0,1 chains=writes tries=1 "
        f"notes=notes/full_{name}_digits.txt"
    )
    for name, layout in (("2_30", "2:30"), ("4_4", "4:4"))
} | {
    f"full_{name}_units": (
        f"size=full layout={layout} seeds=0,1 compare=2000 tries=writes:1 "
        f"notes=notes/full_{name}_units.txt sites=units"
    )
    for name, layout in (("2_30", "2:30"), ("4_4", "4:4"))
}
DIGITS = ("full_2_30_digits", "full_4_4_digits")
UNITS = ("full_2_30_units", "full_4_4_units")
# The units more of the answers of the two layouts.
MORE_UNITS = {"2:30": 5, "4:4": 4}
# For each training with the sites "digits": the rule neurons before the pull to whole
# numbers, and the places of the 4 pairs of units with 7 common cells that have both rule
# neurons, one, and none.
BEFORE = {
    ("full_2_30_digits", 0): (2475, 180, 27, 45),
    ("full_2_30_digits", 1): (2520, 216, 0, 36),
    ("full_4_4_digits", 0): (2430, 198, 27, 27),
    ("full_4_4_digits", 1): (2403, 198, 0, 54),
}


# The same for the trainings with the sites `units`: for each number of common cells of a
# pair of units, the places with a neuron that the count takes for a neuron between two
# rules, and these neurons. Each of them reads one unit.
AFTER = {
    ("full_2_30_units", 0): {},
    ("full_2_30_units", 1): {},
    ("full_4_4_units", 0): {"4": (9, 9)},
    ("full_4_4_units", 1): {"3": (27, 18), "7": (9, 9)},
}


def read_run(name):
    return read_pool_run(name, FOLDER, RUNS, "cells.py")


def lines_of_the_runs():
    """Return the text of `runs.sh`, its lines with one command on a line, and the number
    of the line of the draw: the runs of the two layouts of the repair come before it,
    and the runs of the layouts of the draw after it (`test_drawn_layouts.py`)."""
    text = (FOLDER / "runs.sh").read_text()
    lines = [" ".join(line.split()) for line in text.replace("\\\n", " ").splitlines()]
    assert "*" not in text and lines[0] == "#!/usr/bin/env bash"
    # The draw has one run, with no argument.
    assert lines.count("./run.sh draw draw.py") == 1
    assert len([line for line in lines if line.startswith("./run.sh draw ")]) == 1
    return text, lines, lines.index("./run.sh draw draw.py")


def test_the_logs_are_the_runs_of_the_script():
    """The logs of the two layouts of the repair are the first runs of `runs.sh`, each with
    its whole command and in the order of the script, and each run has its notes. The
    script takes away the four files of notes of these runs before them, and no other
    file. Each other log of the folder is a run of the draw."""
    _, lines, draw = lines_of_the_runs()
    lines = lines[:draw]
    # The arguments of the graphics card are those of the first line of each log.
    assert [line for line in lines if line.startswith("card=")] == [f'card="{CARD}"']
    commands = [line for line in lines if line.startswith("./run.sh ")]
    assert commands == [f"./run.sh {name} cells.py {given} $card" for name, given in RUNS.items()]
    rest = [line for line in lines if line and not line.startswith(("#", "./run.sh ", "card="))]
    assert rest == [
        "set -eu", 'cd "$(dirname "$0")"', "mkdir -p notes",
        "rm -f notes/full_2_30_digits.txt notes/full_4_4_digits.txt",
        "rm -f notes/full_2_30_units.txt notes/full_4_4_units.txt",
    ]
    logs = {path.stem for path in (FOLDER / "logs").glob("*.log")}
    notes = {path.stem for path in (FOLDER / "notes").glob("*.txt")}
    assert {name for name in logs if not name.startswith("draw")} == set(RUNS)
    assert {name for name in notes if not name.startswith("draw")} == set(RUNS)
    # The two runs of a layout, and its run of `../spare_places`, have the same regions
    # and the same count of the answers of the check.
    for digits, units, earlier in zip(DIGITS, UNITS, ALONE, strict=True):
        first, second, before = read_run(digits), read_run(units), read_pool_run(earlier)
        assert first["layout"] == second["layout"] == before["layout"]
        assert first["regions"] == second["regions"] == before["regions"]
        assert first["check"] == second["check"] == before["check"]


def looks_of(scripts, name, read=None, more=None, seeds=(0, 1)):
    """Return the log of a run, the units of its layout, and for each of its two seeds
    the training of the chain `writes` of its notes, with the lines `kinds` and `shared`.
    `read`, `more` and `seeds` are those of other runs of the folder: the function that
    reads a log, the units more of each layout, and the seeds of a run.
    The regions of the log are those of the layout of its name. The notes have a training
    for each training of each chain of the log, under its seed and in the order of the
    log, and the facts of a chain in the notes are those of its line of the log. The
    numbers of a line `kinds` add up."""
    log = (read or read_run)(name)
    drawn = scripts["pool"].layout_of("full", log["layout"])
    assert log["regions"] == [list(region) for region in drawn]
    units = units_of_log(scripts, log)
    assert len(units) == 27 + (MORE_UNITS if more is None else more)[log["layout"]]
    wanted = [
        (seed, chain, number, lines[place])
        for place, seed in enumerate(log["seeds"])
        for chain, lines in log["chains"].items()
        for number in range(lines[place]["trainings"])
    ]
    trainings = read_notes(name, FOLDER, tuple(seeds))
    assert [(one["seed"], one["chain"]) for one in trainings] == [one[:2] for one in wanted]
    found = {}
    for one, (seed, chain, number, line) in zip(trainings, wanted, strict=True):
        steps = [state["step"] for state in one["states"]]
        assert steps == sorted(steps) and steps[0] == 250
        last = number == line["trainings"] - 1
        assert ("fact" in one) is last
        if last:
            fact = one["fact"]
            assert (fact["chain"], fact["exact"]) == (chain, line["exact"])
            assert fact["seconds"] == line["seconds"]
            both = sorted((set(fact) & set(line)) - {"tried"})
            assert {"examples", "in_use", "places"} <= set(both)
            # A solved chain has the numbers of its check in both.
            assert line["exact"] is ({"test_seen", "test_examples", "wrong_examples"} <= set(both))
            assert [fact[key] for key in both] == [line[key] for key in both], (name, seed, chain)
            # A line of the log has the trainings of the facts, without their seeds.
            tries = [{key: tried[key] for key in tried if key != "seed"} for tried in fact["tried"]]
            assert tries == line["tried"]
            assert [tried["seed"] for tried in fact["tried"]] == [
                seed + 1000 * attempt for attempt in range(len(tries))
            ]
        if chain == "writes":
            assert seed not in found and last
            found[seed] = one
            kinds = one["kinds"]
            assert kinds["of"] == 81 * len(units) == kinds["found"] + len(kinds["missing"])
            assert kinds["in_use"] == kinds["found"] + kinds["twice"] + kinds["other"]
            assert "shared" in one
        else:
            assert "kinds" not in one and "shared" not in one
    assert sorted(found) == list(seeds)
    return log, units, found


def recount(units, missing):
    """Count again, from the rule neurons that a line `kinds` misses, the places of the
    pairs of units for which a table has both rule neurons, one, and none: a dictionary
    as that of `cells.shared_of`, for each number of common cells from 2 on."""
    missing = {tuple(place) for place in missing}
    found = {}
    for (one, two), cells in close_pairs(units, 2).items():
        mine = found.setdefault(str(len(cells)), dict.fromkeys(("pairs", "places"), 0))
        mine["pairs"] += 1
        for cell in cells:
            for digit in range(9):
                lacks = ((one, cell, digit) in missing) + ((two, cell, digit) in missing)
                key = ("both", "one", "none")[lacks]
                mine[key] = mine.get(key, 0) + 1
                mine["places"] += 1
    return found


def test_the_trainings_with_the_sites_digits(scripts):
    """The four trainings of the chain `writes` as `experiments/spare_places` has it: none
    is solved, each rule neuron that a training misses is that of a cell which two units
    with 7 common cells share, and each place of such a pair with no rule neuron has a
    neuron between the two rules."""
    between = set()
    for name in DIGITS:
        log, units, trainings = looks_of(scripts, name)
        assert log["seeds"] == [0, 1] and list(log["chains"]) == ["writes"]
        pairs = close_pairs(units, 7)
        assert len(pairs) == 4 and not close_pairs(units, 8)
        for seed, line in zip(log["seeds"], log["chains"]["writes"], strict=True):
            assert line["exact"] is False and line["trainings"] == 1 and line["known"] is True
            assert line["tried"] == [{"stopped": "the stage of writes", "fits": False}]
            assert line["causes"] == 324 + 9 * MORE_UNITS[log["layout"]]
            training = trainings[seed]
            assert training["fact"]["seconds"] == line["seconds"]
            kinds, counted = training["kinds"], training["shared"]
            # The count of the places is that of the missing rule neurons, made again.
            again = recount(units, kinds["missing"])
            assert set(again) == set(counted)
            for number, mine in again.items():
                for key in ("pairs", "places", "both", "one", "none"):
                    assert counted[number][key] == mine.get(key, 0), (name, seed, number, key)
            seven = counted["7"]
            wanted = BEFORE[name, seed]
            assert (kinds["found"], seven["both"], seven["one"], seven["none"]) == wanted
            assert (seven["pairs"], seven["places"]) == (4, 252)
            # Each missing rule neuron is that of a unit of such a pair and a common cell.
            for unit, cell, _ in kinds["missing"]:
                assert any(unit in pair and cell in cells for pair, cells in pairs.items())
            assert len(kinds["missing"]) == seven["one"] + 2 * seven["none"] > 0
            # Each place with no rule neuron has a neuron between the two rules, and no
            # pair with fewer common cells has such a place.
            assert seven["none_between"] == seven["none"] > 0
            for number, mine in counted.items():
                assert 0 <= mine["none_between"] <= min(mine["none"], mine["between"])
                assert mine["between"] <= mine["places"]
                assert (mine["neurons"] == 0) == (mine["between"] == 0)
                if number != "7":
                    assert mine["none"] == 0
                if mine["between"]:
                    between.add(number)
    assert between == {"2", "3", "4", "6", "7"}


def test_the_trainings_with_the_sites_units(scripts):
    """The four trainings with one unit for each inner neuron: each chain is solved, the
    chain `writes` with its one training. Before the pull to whole numbers the weights
    have each rule neuron of each unit, so both at each place of two units. The learned
    models run as the model of the check does."""
    for name in UNITS:
        log, units, trainings = looks_of(scripts, name)
        assert log["seeds"] == [0, 1] and list(log["chains"]) == ["writes", "conflict", "naked"]
        assert log["best"] == "reference" and log["count"] == 2000
        causes = 324 + 9 * MORE_UNITS[log["layout"]]
        for lines in log["chains"].values():
            for line in lines:
                solved(line, causes)
                assert line["known"] is True and line["reference_rule"] is True
        for seed, line in zip(log["seeds"], log["chains"]["writes"], strict=True):
            assert line["trainings"] == 1
            assert line["rules_rule"] is False and line["boxes_rule"] is False
            assert line["in_use"] == {WRITES_GROUP: 81 * len(units)}
            assert line["places"] == {WRITES_GROUP: 2592}
            training = trainings[seed]
            assert training["fact"]["seconds"] == line["seconds"]
            kinds, counted = training["kinds"], training["shared"]
            assert kinds["missing"] == [] and kinds["found"] == kinds["of"]
            again = recount(units, [])
            assert set(again) == set(counted) and counted["7"]["places"] == 252
            for number, mine in counted.items():
                assert (mine["pairs"], mine["places"]) == (
                    again[number]["pairs"], again[number]["places"],
                )
                assert mine["both"] == mine["places"]
                assert mine["one"] == mine["none"] == mine["none_between"] == 0
                assert (mine["neurons"] == 0) == (mine["between"] == 0)
            partial = {
                number: (mine["between"], mine["neurons"])
                for number, mine in counted.items() if mine["between"]
            }
            assert partial == AFTER[name, seed]
            rounds = [state for state in training["states"] if state["part"] == "round"]
            assert [state["weights"] for state in rounds] == [["hidden"], ["writes"]]
            assert all(state["mistakes"] == 0 for state in rounds)
        # The run of each puzzle is the run of the model of the check: 2,000 of 2,000 in
        # both sets, for both seeds. Each puzzle is another one, and none is of a lesson.
        as_the_best(log)
        assert len(log["models"]["learned"]) == len(log["repeats"]) == 2
        for repeats in log["repeats"]:
            # Both sets of puzzles have their count.
            assert [one["kind"] for one in repeats["quiz"]] == list(SET_NAMES)
            for one in repeats["quiz"]:
                assert one["puzzles"] == one["different"] == one["new"] == 2000
            told = repeats["lesson"]
            assert told["test"] == told["test_new"] == told["test_answers_new"] == 400


def test_the_numbers_of_the_text(scripts):
    """Each number of the two tables and of the sentences of the text of the folder is a
    number of the logs and of the notes."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    # The shares of the weights of the two forms of a neuron, as the code has them.
    assert (scripts["pool"].SHARE, scripts["cells"].HALF, scripts["cells"].TENTH) == (0.3, 0.5, 0.1)
    text_of = f"each weight below 0 has {1 - scripts['pool'].SHARE:g} of the size of the weight"
    assert f"{text_of} above 0 or more, and each other weight is under 0.3 of it)" in flat
    text_of = "its weight of the digit in each other common cell of the two units is below 0"
    assert f"{text_of} and half as large or more, and if it is the rule neuron of no unit." in flat
    text_of = "a weight of a tenth of its largest weight or more in size for a cell that only"
    assert flat.count(f"{text_of} the first unit has, and one for a cell that only the second") == 2
    none, sums, seconds, between, neurons, wide = [], [], {}, [], [], []
    places_of_seven, fewer, common = set(), set(), set()
    for name in DIGITS:
        log, units, trainings = looks_of(scripts, name)
        for seed, line in zip(log["seeds"], log["chains"]["writes"], strict=True):
            kinds, seven = trainings[seed]["kinds"], trainings[seed]["shared"]["7"]
            assert seven["pairs"] == 4
            places_of_seven.add(seven["places"])
            for cells, counted in trainings[seed]["shared"].items():
                common.add(int(cells))
                if cells != "7":
                    # No place of a pair with fewer common cells lacks both rule neurons.
                    assert counted["none"] == 0
                    fewer |= {int(cells)} if counted["between"] else set()
            between.append(seven["between"])
            neurons.append(seven["neurons"])
            wide.append(f"{seven['two_units']} of {seven['neurons']}")
            assert seven["none_between"] == seven["none"] <= seven["between"] <= seven["neurons"]
            # A training runs to its end: both blocks get whole numbers, and the whole
            # numbers do not give each example.
            rounds = [state for state in trainings[seed]["states"] if state["part"] == "round"]
            assert [(state["step"], state["weights"]) for state in rounds] == [
                (37000, ["hidden"]), (47000, ["writes"]),
            ]
            assert rounds[-1]["mistakes"] > 0 and trainings[seed]["states"][-1] == rounds[-1]
            assert line["tried"] == [{"stopped": "the stage of writes", "fits": False}]
            missing = len(kinds["missing"])
            row = f"| {log['layout']}, {seed} | no | {kinds['found']:,} of {kinds['of']:,} |"
            row = f"{row} {missing} | {seven['both']} | {seven['one']} | {seven['none']} |"
            assert f"{row} {seven['none_between']} |\n" in text
            none.append(seven["none"])
            one = f"{seven['one']} + " if seven["one"] else ""
            sums.append(f"{one}2 × {seven['none']} = {missing}")
            seconds.setdefault("digits", []).append(line["seconds"])
    assert f"There are {none[0]}, {none[1]}, {none[2]} and {none[3]} such places." in flat
    (places_of_seven,) = places_of_seven
    assert places_of_seven == 4 * 7 * 9
    text_of = "Both layouts have 4 pairs of units with 7 cells in common:"
    assert f"{text_of} {places_of_seven} places." in flat
    assert sorted(common) == [2, 3, 4, 5, 6, 7]
    assert "The layouts have pairs of units with 2 to 6 cells in common too." in flat
    assert "For none of their places both rule neurons are missing." in flat
    fewer = [str(cells) for cells in sorted(fewer)]
    text_of = f"for some places of pairs with {', '.join(fewer[:-1])} or {fewer[-1]} common cells"
    assert f"too, {text_of}, next to the rule neurons." in flat

    def listed(numbers):
        return f"{numbers[0]}, {numbers[1]}, {numbers[2]} and {numbers[3]}"

    text_of = f"The 4 pairs with 7 common cells have {listed(between)} places with one such"
    assert f"{text_of} neuron or more, and {listed(neurons)} such neurons, in the 4" in flat
    assert f"Of these neurons, {listed(wide)} read both units of their pair: such a" in flat
    # Most of the neurons between the two rules of these pairs read both units, and not
    # each: the others are of one training.
    reads = [int(one.split(" of ")[0]) for one in wide]
    others = [count - read for count, read in zip(neurons, reads, strict=True)]
    assert others == [0, 0, sum(others), 0] and 0 < sum(others) < 0.1 * sum(neurons)
    assert "- **Most of them read both units.** Of these neurons," in flat
    text_of = f"unit has. The {sum(others)} others, of the layout 4:4 with the seed 0, have no"
    assert f"{text_of} such weight for one of the two units, or for both." in flat
    text_of = "the inner neurons at the step 37,000 and the block `writes` at the step 47,000"
    assert f"{text_of}, and it stops there because the whole numbers do not give each" in flat
    assert f"{sums[0]}, {sums[1]}, {sums[2]} and {sums[3]}." in flat
    assert "none of the 4 trainings is solved." in flat
    runs, right, before, places, seen, partial, both = 0, 0, [], {}, [], {}, {}
    used, dealt, cases, example = {}, {}, {}, None
    # A training of the runs has 4 neurons for each place of a rule neuron of the model with
    # its pool of 5 (`spare` in the head of each log). A kind of neurons has a neuron for
    # each digit, and the sites deal the kinds to the units in turn.
    size = shared.Sizes(3, **shared.BASE)
    large = shared.build(
        size.rows, size.columns, size.variables, size.clauses, size.order,
        pool=scripts["pool"].POOL["full"],
    )
    spare = scripts["pool"].SPARE["full"]
    wide = inner.Layout("sudoku", chain_of(scripts), inner.sizes_of(large, "sudoku"), spare)
    of_a_digit = sum(wide.width[name] for name in WRITES_GROUP.split("+")) // 9
    assert (spare, of_a_digit) == (4, 4 * 9 * (27 + 5))
    for name in UNITS:
        log, units, trainings = looks_of(scripts, name)
        layout = log["layout"]
        causes = scripts["pool"].causes_of(
            [tuple(region) for region in log["regions"]],
            [tuple(unit) for unit in log["check"]["more"]],
        )
        sites, reason = inner._unit_sites(wide, 9, causes)
        assert reason is None
        (table,) = sites.reads.values()
        table = np.asarray(table)
        assert table.shape == (9 * of_a_digit, 729)
        mine = collections.Counter(
            tuple(sorted(set((np.flatnonzero(line) // 9).tolist()))) for line in table
        )
        assert sorted(mine) == sorted(tuple(sorted(unit)) for unit in units)
        # The neurons of a unit for each digit, and how many units have so many.
        dealt[layout] = dict(collections.Counter(count // 9 for count in mine.values()))
        assert all(count % 9 == 0 for count in mine.values())
        # A unit with a common cell of two other units and a cell more of each of the two.
        whole = [set(unit) for unit in units]
        cases[layout] = [
            (third, one, two)
            for (one, two), cells in close_pairs(units, 2).items()
            for third, unit in enumerate(whole)
            if third not in (one, two) and unit & cells
            and unit & (whole[one] - whole[two]) and unit & (whole[two] - whole[one])
        ]
        if layout == "4:4":
            # The third region, the third row, and a unit that the answers give.
            (pair,) = [
                (one, two) for third, one, two in cases[layout]
                if (third, one) == (20, 2) and whole[20] & whole[one] & whole[two] == {23, 24}
            ]
            assert pair[1] >= 27 and whole[2] == set(range(18, 27))
            assert whole[20] == set(log["regions"][2])
            example = (
                sorted(whole[20] & whole[2] & whole[pair[1]]),
                sorted(whole[20] & (whole[2] - whole[pair[1]])),
                sorted(whole[20] & (whole[pair[1]] - whole[2])),
            )
        # No third unit has the 7 common cells of a pair of units.
        sets = [set(unit) for unit in units]
        close = [
            (one, two) for one, two in itertools.combinations(range(len(sets)), 2)
            if len(sets[one] & sets[two]) == 7
        ]
        assert len(close) == 4
        for one, two in close:
            others = [unit for number, unit in enumerate(sets) if number not in (one, two)]
            assert not any(sets[one] & sets[two] <= unit for unit in others)
        for place, seed in enumerate(log["seeds"]):
            line = log["chains"]["writes"][place]
            kinds, counted = trainings[seed]["kinds"], trainings[seed]["shared"]
            seven = counted["7"]
            learned = log["models"]["learned"][place]
            same = sum(one["same_run"] for one in learned["sets"])
            puzzles = sum(one["puzzles"] for one in learned["sets"])
            row = f"| {layout}, {seed} | yes | {line['trainings']} |"
            row = f"{row} {kinds['found']:,} of {kinds['of']:,} |"
            row = f"{row} {seven['both']} of {seven['places']} |"
            row = f"{row} {log['chains']['conflict'][place]['trainings']} |"
            row = f"{row} {log['chains']['naked'][place]['trainings']} |"
            assert f"{row} {same:,} of {puzzles:,} |\n" in text
            assert (line["examples"], line["test_examples"]) == (900_000, 180_000)
            assert line["in_use"] == {WRITES_GROUP: kinds["of"]}
            assert used.setdefault(layout, kinds["of"]) == kinds["of"]
            runs += same
            right += learned["sets"][0]["right"]
            before.append(log["models"]["boxes"][place]["sets"][0]["right"])
            seconds.setdefault("units", []).append(line["seconds"])
            seen.append(f"{line['test_seen']:,}")
            partial[layout, seed] = sum(one["neurons"] for one in counted.values())
            both[layout, seed] = sum(one["two_units"] for one in counted.values())
            # A neuron between the two rules of a pair with 7 common cells reads one unit.
            assert seven["two_units"] == 0
            check = line["check"]
            assert (check["answers"], check["states"], check["misfits"]) == (400, 180_000, 0)
            mine = (sum(one["places"] for one in counted.values()),
                    sum(one["pairs"] for one in counted.values()))
            assert places.setdefault(layout, mine) == mine
        more = MORE_UNITS[layout]
        assert f"layout {layout} has {more}" in flat
    text_of = f"{places['2:30'][0]:,} places of {places['2:30'][1]} pairs for the layout 2:30,"
    text_of = f"{text_of} and {places['4:4'][0]:,} places of {places['4:4'][1]} pairs for the"
    assert f"{text_of} layout 4:4, in both seeds." in flat
    text_of = f"Each of the {runs:,} runs ends as the run of the model of the check, and each"
    assert f"{text_of} of the {right:,} puzzles with one answer ends with its answer." in flat
    text_of = f"gives a right grid for {before[0]}, {before[1]}, {before[2]} and {before[3]} of"
    assert f"{text_of} the 2,000 puzzles with one answer." in flat
    assert f"ends each of {runs:,} runs on other puzzles as the hand-written model" in flat
    text_of = "The check has 60,000 states made from 400 other puzzles and their answers, and"
    assert f"{text_of} 120,000 states with few candidates, which are made from no puzzle." in flat
    assert inner.TRAINING["random"] // 5 == 60_000 and inner.TRAINING["few"] // 5 == 120_000
    text_of = f"Of the 180,000 examples of a training, {listed(seen)} have the same given"
    assert f"{text_of} values as an example of its lesson, in the order of the table." in flat
    assert (partial["2:30", 0], partial["2:30", 1]) == (0, 0)
    text_of = "Section 4 has them: none for the layout 2:30, and"
    text_of = f"{text_of} {partial['4:4', 0]} and {partial['4:4', 1]} neurons for the layout 4:4"
    assert f"{text_of} with the seeds 0 and 1." in flat

    def some(count):
        return "none" if count == 0 else str(count)

    text_of = f"Of the {partial['4:4', 0]} of the seed 0, {some(both['4:4', 0])} read both units"
    text_of = f"{text_of} of their pair, and of the {partial['4:4', 1]} of the seed 1,"
    assert f"{text_of} {some(both['4:4', 1])}: a neuron of a third unit can." in flat
    text_of = "The count agrees for the neurons that it finds for such pairs, 9 for the layout"
    assert f"{text_of} 4:4 with the seed 1 and 9 for the layout 133:20 of the draw: none of" in flat
    # The inner neurons of a training for a digit, and the units that get them in turn.
    assert dealt == {"2:30": {36: 32}, "4:4": {37: 26, 38: 5}}
    text_of = f"A training has {of_a_digit:,} inner neurons of the chain for each digit: 36 for"
    text_of = f"{text_of} each of the 32 units of the layout 2:30, and for the 31 units of the"
    assert f"{text_of} layout 4:4, 37 for each of 26 and 38 for each of 5." in flat
    text_of = f"With {spare} neurons for each place of the model, a unit of the layout 2:30 has"
    assert f"{text_of} 36 neurons for each digit, and it needs 9." in flat
    assert example == ([23, 24], [25], [15, 33])
    text_of = "In the layout 4:4, the third region has the cells 23 and 24, which the third row"
    text_of = f"{text_of} and a unit that the answers give share, the cell 25, which only that"
    assert f"{text_of} row has of the two, and the cells 15 and 33, which only that unit" in flat
    assert {layout: len(found) for layout, found in cases.items()} == {"2:30": 17, "4:4": 17}
    text_of = "Each of the two layouts of sections 2 to 4 has 17 such cases of a unit and a"
    assert f"{text_of} pair of other units." in flat
    text_of = "has as many inner neurons in use as its layout has rule neurons,"
    assert f"{text_of} {used['2:30']:,} and {used['4:4']:,}." in flat
    assert used == {"2:30": 81 * 32, "4:4": 81 * 31}
    # The count of the layouts of `../spare_places`, as the text has it.
    totals = read_fit("fit_full")[2]
    shares = (totals["layouts"], totals["units"], totals["mixed"], totals["over"])
    assert shares == (1050, 213, 699, 135)
    assert "for 213 of the 1,050 random layouts of `experiments/spare_places`." in flat
    text_of = f"`../spare_places` counted {totals['fits_by_shared']['7']} layouts with two units"
    text_of = f"{text_of} that share 7 cells among the {totals['fits']} that its pool adds. The"
    assert f"{text_of} runs of sections 2 to 4 have 2 of them" in flat
    assert (totals["fits_by_shared"]["7"], totals["fits"], len(UNITS)) == (72, 99, 2)
    # The neurons of one unit that the count takes for neurons between two rules.
    assert AFTER["full_4_4_units", 0] == {"4": (9, 9)}
    assert "The seed 0 has 9 of them, for 9 places of pairs with 4 common cells." in flat
    assert AFTER["full_4_4_units", 1] == {"3": (27, 18), "7": (9, 9)}
    text_of = "The seed 1 has 18 for 27 places of pairs with 3 common cells, and 9 for 9 places"
    assert f"{text_of} of pairs with 7 common cells." in flat
    assert "are still there for the layout 4:4, and none for the layout 2:30." in flat
    text_of = "`naked` takes 3 trainings for the layout 2:30 with the seed 0 and 2 for the"
    assert f"{text_of} layout 4:4 with the seed 1" in flat
    low, high = (
        f"{min(seconds[key]):,.0f} to {max(seconds[key]):,.0f}" for key in ("units", "digits")
    )
    text_of = f"takes {low} seconds with the sites `units`, and {high} seconds with the sites"
    assert f"{text_of} `digits`" in flat
    assert "@@" not in text
    assert not [line for line in text.splitlines() if len(line) > 100 and not line.startswith("|")]


def test_the_part_of_the_main_text(scripts):
    flat = " ".join((REPO_DIR / "README.md").read_text().split())
    none, runs = [], 0
    for name in DIGITS:
        log, units, trainings = looks_of(scripts, name)
        assert not any(line["exact"] for line in log["chains"]["writes"])
        none += [trainings[seed]["shared"]["7"]["none"] for seed in log["seeds"]]
        # The cells that a unit has in common with a unit that it shares 7 cells with.
        close = {}
        for (one, two), cells in close_pairs(units, 7).items():
            assert len(cells) == 7
            close.setdefault(one, set()).update(cells)
            close.setdefault(two, set()).update(cells)
        for seed in log["seeds"]:
            missing = trainings[seed]["kinds"]["missing"]
            assert missing and all(cell in close.get(unit, ()) for unit, cell, _ in missing)
    text_of = "Each rule neuron that a training does not have is that of a cell which two units"
    assert f"{text_of} with 7 common cells share." in flat
    for name in UNITS:
        log, _, _ = looks_of(scripts, name)
        assert all(line["exact"] and line["trainings"] == 1 for line in log["chains"]["writes"])
        runs += sum(one["same_run"] for line in log["models"]["learned"] for one in line["sets"])
    text_of = "has one neuron or more with the weights of the common part of both rules, which"
    text_of = f"{text_of} is the rule neuron of neither:"
    assert f"{text_of} {none[0]}, {none[1]}, {none[2]} and {none[3]} places." in flat
    text_of = "This is a count of weights, and no run of such a neuron says what it does in a"
    assert f"{text_of} state. Why a training makes these neurons is a guess that no run" in flat
    text_of = "I wrote it with sight of the 2 first layouts, so they are no fair measure of"
    assert f"{text_of} it. The draw is a measure of 12 layouts with one seed each" in flat
    assert "none of the 4 trainings is solved. Each rule neuron that a training does" in flat
    assert "With it, each of the 4 trainings is solved with its one training" in flat
    assert f"the model ends each of {runs:,} runs on other puzzles as the hand-written" in flat
    text_of = "The next part trains `writes` for the 2 layouts again, with a change of the"
    assert f"{text_of} training." in flat
    text_of = "Ten tests read the logs, the notes or the text of `experiments/shared_cells/`,"
    text_of = f"{text_of} and two more read a log of `experiments/spare_places/` for the script"
    assert f"{text_of} of the draw." in flat

