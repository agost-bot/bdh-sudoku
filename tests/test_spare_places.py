"""Tests of the pool of spare rule neurons of the Sudoku of a model (`circuit.rules` with
`pool`), and of the experiment `experiments/spare_places`."""

import collections
import dataclasses
import importlib
import json
import sys

import numpy as np
import pytest

from bdh_sudoku.backtracking import answers, circuit, inner, shared, trained
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "spare_places"
OTHER = REPO_DIR / "experiments" / "other_regions"
SIZE = inner.SMALL_SIZES
SCRIPTS = ("regions", "layouts", "train", "pool", "fit")
# Two rows and two boxes as the regions of the small grid: the answers give 2 units more
# than the rules name, the halves of the two other rows together.
TWO_ROWS = ((0, 1, 2, 3), (4, 5, 8, 9), (6, 7, 10, 11), (12, 13, 14, 15))
MORE = ((0, 1, 12, 13), (2, 3, 14, 15))


@pytest.fixture(scope="module")
def scripts():
    """The scripts of the experiment and those of `experiments/other_regions`, which they
    read, as modules. They import each other by their names, so the two folders are on the
    path while the tests of this file run. A module that another test loaded with one of
    these names is set aside, and it comes back at the end."""
    kept = {name: sys.modules.pop(name) for name in SCRIPTS if name in sys.modules}
    folders = [str(FOLDER), str(OTHER)]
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
def model():
    """The small model with the hand-written weights, with no pool."""
    return build()


@pytest.fixture(scope="module")
def pooled():
    """The small model with a pool of 4 spare units."""
    return build(pool=4)


def edges(one):
    """Return the edges of gx of a model in one order."""
    order = np.lexsort((one.gx_weight, one.gx_source, one.gx_target))
    return np.stack([one.gx_target, one.gx_source, one.gx_weight])[:, order]


def tables_of(one, names):
    return {
        ("sudoku", name): trained.hand(one, "sudoku", trained.block_of("sudoku", name))
        for name in names
    }


def test_a_model_with_a_pool_has_more_places_and_the_same_rules(scripts, model, pooled):
    """A pool of 0 places is the model with no pool. A pool of 4 units has their neurons
    at the end of `no_place` and of `hidden_box`: no weight goes to one of them, the model
    has the tables of the model with no pool in its other places, and it runs as that
    model does."""
    regions, train = scripts["regions"], scripts["train"]
    edges = ("gx_target", "gx_source", "gx_weight", "gy_target", "gy_value", "gy_weight")
    for name in (*edges, "gs_value", "gs_key", "drive"):
        assert np.array_equal(getattr(build(pool=0), name), getattr(model, name))
    assert build(pool=0).count == model.count
    side, cells = 4, 16
    shapes = {name: group.shape for name, group in pooled.groups.items()}
    assert shapes["sudoku.no_place"] == (3 * side + 4, side)
    assert shapes["sudoku.hidden_box"] == (cells + 4 * side, side)
    assert shapes["sudoku.hidden_row"] == shapes["sudoku.hidden_column"] == (cells, side)
    assert pooled.count == model.count + 4 * side + 4 * side * side
    for name, group in model.groups.items():
        if name not in ("sudoku.no_place", "sudoku.hidden_box"):
            assert shapes[name] == group.shape, name
    assert shared.sizes(pooled) == shared.sizes(model) == SIZE
    spare = np.concatenate(
        [pooled.groups["sudoku.no_place"][3 * side :], pooled.groups["sudoku.hidden_box"][cells:]]
    ).ravel()
    assert len(spare) == 80
    # No weight goes to a neuron of the pool, and none comes from one: no such neuron
    # fires, and no neuron reads one.
    assert not np.isin(pooled.gx_target, spare).any()
    assert not np.isin(pooled.gx_source, spare).any()
    assert not np.isin(pooled.gs_value, spare).any() and not np.isin(pooled.gs_key, spare).any()
    # A neuron of the pool has the one gate of each plain neuron of Sudoku, from the start
    # neuron of the task, and it is the value of no gate.
    gates = np.isin(pooled.gy_target, spare)
    assert sorted(pooled.gy_target[gates]) == sorted(spare)
    assert set(pooled.gy_value[gates]) == {int(pooled.groups["sudoku.start"])}
    assert set(pooled.gy_weight[gates]) == {1} and not np.isin(pooled.gy_value, spare).any()
    # The tables: those of the model with no pool, and 0 in the lines and the columns of
    # the pool.
    for block in trained.BLOCKS["sudoku"]:
        mine, plain = (trained.hand(one, "sudoku", block) for one in (pooled, model))
        targets, sources = trained.neurons(pooled, "sudoku", block)
        lines, columns = ~np.isin(targets, spare), ~np.isin(sources, spare)
        assert np.array_equal(mine[lines][:, columns], plain), block.name
        assert np.count_nonzero(mine) == np.count_nonzero(plain), block.name
    # The model runs as the model with no pool does.
    layout = regions.boxes(side)
    clues, grids = regions.puzzles(layout, 40, 0, "comparison", least=0.0, most=0.0)
    line, result = train.runs(model, clues, layout, 2)
    assert line["right"] == 40 and (result.digits == grids).all()
    assert train.runs(pooled, clues, layout, 2, result)[0]["same_run"] == 40


def test_a_pool_that_does_not_fit():
    with pytest.raises(ValueError, match="A pool has 0 places or more"):
        build(pool=-1)
    # A unit of `more` needs a place of the pool.
    with pytest.raises(ValueError, match="and a place for each unit of `more`"):
        build(pool=1, more=MORE)
    with pytest.raises(ValueError, match="and a place for each unit of `more`"):
        build(more=MORE[:1])
    for unit in ((0, 1, 12), (0, 1, 12, 12), (0, 1, 12, 16), (-1, 0, 1, 12), (0, 1, 2, 3, 4)):
        with pytest.raises(ValueError, match="A unit of `more` has 4 different cells"):
            build(pool=2, more=[unit])
    # A cell is a whole number: 13.9 is not the cell 13.
    with pytest.raises(ValueError, match="A unit of `more` has 4 different cells"):
        build(pool=2, more=[(0, 1, 12, 13.9)])
    assert len(build(pool=2, more=[(0.0, 1.0, 12.0, 13.0)]).gx_weight) == len(
        build(pool=2, more=MORE[:1]).gx_weight
    )
    # A unit of `more` is no row, no column and no box, and it is there once.
    for units in ([(0, 1, 2, 3)], [(12, 8, 4, 0)], [(0, 1, 4, 5)], [MORE[0], MORE[0][::-1]]):
        with pytest.raises(ValueError, match="is there once, and it is no unit of `units`"):
            build(pool=2, more=units)


def test_the_hand_written_rules_of_more_units(scripts, model):
    """With units in the pool, the hand-written rules have them too: the tables of the
    model give the targets that a lesson makes from the causes of the answers, which are
    the sets of the rules and of these units. Without them, they do not."""
    regions, train, pool = scripts["regions"], scripts["train"], scripts["pool"]
    side, cells = 4, 16
    more = pool.reference(SIZE, TWO_ROWS, 4, MORE)
    less = pool.reference(SIZE, TWO_ROWS, 4)
    kept = circuit.units(2).tolist()
    assert more.count == less.count and circuit.units(2).tolist() == kept
    # The first places of the pool have the two units, in the order of their cells.
    no_place = trained.hand(more, "sudoku", trained.block_of("sudoku", "no_place"))
    assert no_place.shape == ((3 * side + 4) * side, cells * side + 1)
    for number, unit in enumerate(MORE):
        for digit in range(side):
            line = no_place[(3 * side + number) * side + digit]
            assert np.flatnonzero(line[:-1]).tolist() == [cell * side + digit for cell in unit]
            assert (line[np.flatnonzero(line[:-1])] == -1).all() and line[-1] == 1
    assert not no_place[(3 * side + 2) * side :].any()
    hidden = trained.hand(more, "sudoku", trained.block_of("sudoku", "hidden"))
    assert hidden.shape == ((3 * cells + 4 * side) * side, cells * side)
    first = 3 * cells * side
    for number, unit in enumerate(MORE):
        for place, cell in enumerate(unit):
            for digit in range(side):
                line = hidden[first + (number * side + place) * side + digit]
                others = [other * side + digit for other in unit if other != cell]
                assert line[cell * side + digit] == 1 and (line[others] == -1).all()
                assert np.count_nonzero(line) == side
    assert not hidden[first + 2 * side * side :].any()
    # A hidden neuron of the pool writes as the neurons of the row of its cell do. The
    # cells of these units are in the two regions that are rows: the neurons of these
    # regions have no rule, and they write nothing.
    writes = trained.hand(more, "sudoku", trained.block_of("sudoku", "writes"))
    _, sources = trained.neurons(more, "sudoku", trained.block_of("sudoku", "writes"))
    column = {int(neuron): place for place, neuron in enumerate(sources)}
    box, row = more.groups["sudoku.hidden_box"], more.groups["sudoku.hidden_row"]
    for number, unit in enumerate(MORE):
        for place, cell in enumerate(unit):
            mine = [column[int(neuron)] for neuron in box[cells + number * side + place]]
            home = [column[int(neuron)] for neuron in row[cell]]
            assert np.array_equal(writes[:, mine], writes[:, home]) and writes[:, mine].any()
            assert not writes[:, [column[int(neuron)] for neuron in box[cell]]].any()
    idle = [column[int(neuron)] for neuron in box[cells + 2 * side :].ravel()]
    assert not writes[:, idle].any()
    # The cells of a unit of the pool are peers: a naked single of one writes to the other.
    # The cells 0 and 13 share no row, no column and no region.
    naked = more.groups["sudoku.naked"]
    elim = more.groups["sudoku.elim"]
    targets, _ = trained.neurons(more, "sudoku", trained.block_of("sudoku", "writes"))
    line = {int(neuron): place for place, neuron in enumerate(targets)}
    assert writes[line[int(elim[13, 0])], column[int(naked[0, 0])]] == 1
    plain = trained.hand(less, "sudoku", trained.block_of("sudoku", "writes"))
    assert plain[line[int(elim[13, 0])], column[int(naked[0, 0])]] == 0
    assert plain[line[int(elim[12, 0])], column[int(naked[0, 0])]] == 1
    # The targets of a lesson with the causes of the answers: the sets of the rules and of
    # the two units. The tables of the model with the units give each of them.
    grids = pool.check_grids(TWO_ROWS, 0, 0)
    assert len(grids) == 288
    found, _ = answers.causes(grids, 2)
    assert found == pool.causes_of(TWO_ROWS, MORE) and len(found) == 64
    assert len(pool.causes_of(TWO_ROWS, ())) == 56
    clues, solved = regions.puzzles(TWO_ROWS, 200, 0)
    roles = inner._answer_roles(2, clues, solved, found, 3000, 3000, 0)
    wrong = {}
    for name, one in (("more", more), ("less", less)):
        sizes = inner.sizes_of(one, "sudoku")
        for chain in train.CHAINS.values():
            layout = inner.Layout("sudoku", chain, sizes)
            given, targets = inner.examples(layout, roles)
            tables = {
                block.name: trained.hand(one, "sudoku", trained.block_of("sudoku", block.name))
                for part in layout.blocks
                for block in layout.parts.get(part.name, [part])
            }
            count = inner.wrong(layout, layout.join(tables), given, targets, device="cpu")
            wrong[name, chain.name] = int(count)
    assert wrong["more", "writes"] == wrong["more", "conflict"] == wrong["more", "naked"] == 0
    assert wrong["less", "writes"] > 0 and wrong["less", "conflict"] > 0
    assert wrong["less", "naked"] == 0
    # Two regions of this layout are rows. A unit that is there twice has its rule neurons
    # once: the model with the rules only gives the targets of the 56 sets of the rules.
    # With a hidden neuron in each of the two places, a hidden single of such a row would
    # count twice.
    named = pool.causes_of(TWO_ROWS, ())
    roles = inner._answer_roles(2, clues, solved, named, 3000, 3000, 0)
    sizes = inner.sizes_of(less, "sudoku")
    for chain in train.CHAINS.values():
        layout = inner.Layout("sudoku", chain, sizes)
        given, targets = inner.examples(layout, roles)
        tables = {
            block.name: trained.hand(less, "sudoku", trained.block_of("sudoku", block.name))
            for part in layout.blocks
            for block in layout.parts.get(part.name, [part])
        }
        assert not inner.wrong(layout, layout.join(tables), given, targets, device="cpu")
    box = trained.hand(less, "sudoku", trained.block_of("sudoku", "hidden"))[2 * cells * side :]
    rows = [cell * side + digit for cell in (*TWO_ROWS[0], *TWO_ROWS[3]) for digit in range(side)]
    assert not box[rows].any() and box[[4 * side, 5 * side, 8 * side]].any(axis=1).all()
    no_place = trained.hand(less, "sudoku", trained.block_of("sudoku", "no_place"))
    regions_first = 2 * side * side
    twice = [regions_first + region * side + digit for region in (0, 3) for digit in range(side)]
    assert not no_place[twice].any() and no_place[regions_first + side].any()
    # A neuron with no rule writes nothing: the rule of each chain is that of the model
    # with the same units in other places. With the 2 more units, the rules of a layout of
    # two columns and two boxes are the rules of the boxes of Sudoku.
    writes = trained.hand(less, "sudoku", trained.block_of("sudoku", "writes"))
    _, sources = trained.neurons(less, "sudoku", trained.block_of("sudoku", "writes"))
    dead = np.isin(sources, np.asarray(less.groups["sudoku.hidden_box"]).ravel()[rows])
    assert dead.sum() == len(rows) and not writes[:, dead].any()
    columns = ((0, 4, 8, 12), (1, 5, 9, 13), (2, 3, 6, 7), (10, 11, 14, 15))
    halves = ((0, 1, 4, 5), (8, 9, 12, 13))
    assert pool.more_units(columns, pool.check_grids(columns, 0, 0))[0] == sorted(halves)
    boxes, same = build(pool=4), pool.reference(SIZE, columns, 4, halves)
    for chain in train.CHAINS.values():
        assert train.rule_of(same, chain) == train.rule_of(boxes, chain), chain.name
        assert train.rule_of(more, chain) != train.rule_of(boxes, chain) or chain.name == "naked"
    # The model with the units solves the puzzles of the regions, as the model with the
    # rules only does: it has no more guesses and no more rounds.
    quiz, grids = regions.puzzles(TWO_ROWS, 60, 0, "comparison", least=0.0, most=0.0)
    line, result = train.runs(more, quiz, TWO_ROWS, 2)
    assert line["right"] == 60 and (result.digits == grids).all()
    other, plain_runs = train.runs(less, quiz, TWO_ROWS, 2)
    assert other["right"] == 60 and (plain_runs.digits == grids).all()
    assert (result.pushes <= plain_runs.pushes).all() and (result.rounds <= plain_runs.rounds).all()


def no_teacher(*given, **named):
    raise AssertionError("The teacher got a question.")


# The four rows as the regions: the rule of a region is the rule of a row, and the answers
# give 48 sets.
FOUR_ROWS = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11), (12, 13, 14, 15))
# The numbers of a short training on the processor.
SHORT = {"searches": 300, "random": 20_000, "few": 20_000, "steps": 3000, "calm": 500}
SHORT |= {"harden": 1500, "batch": 1024, "device": "cpu"}


@pytest.mark.parametrize(
    ("layout", "units", "causes", "kinds", "seed"),
    [(FOUR_ROWS, (), 48, (1, 5), 2), (TWO_ROWS, MORE, 64, (1, 4), 2)],
    ids=["four rows", "two rows"],
)
def test_the_chain_of_the_conflict_learns_with_spare_places(
    layout, units, causes, kinds, seed, scripts, pooled, monkeypatch
):
    """The chain `conflict` trained on the processor for regions whose answers give fewer
    causes than the model with a pool has places, with no teacher. Each cause gets as many
    neurons of a training as each group has for it, the neurons in use go to the places of
    the model, and the learned rule is that of the hand-written model with the units that
    the answers give."""
    train, pool = scripts["train"], scripts["pool"]
    chain = train.CHAINS["conflict"]
    for name in ("teacher", "_cause_sites", "states_of"):
        monkeypatch.setattr(inner, name, no_teacher)
    for name in ("sudoku_roles", "sudoku_steps", "search_states", "roles_of"):
        monkeypatch.setattr(trained, name, no_teacher)
    asked, real = [], inner.learn

    def learn(layout, given, targets, **named):
        asked.append((layout, named["sites"]))
        return real(layout, given, targets, **named)

    monkeypatch.setattr(inner, "learn", learn)
    given = {"sudoku": pool.problems_of(layout, units)}
    kept = []

    def keep(names, tables):
        kept.append((names, {name: table.copy() for name, table in tables.items()}))
        # The tables are copies: a change of them changes no weight of the training.
        for table in tables.values():
            table.fill(7)

    learned, (fact,) = inner.train(
        SIZE, pooled, ("sudoku",), {"sudoku": (chain,)}, problems=given, spare=4, seed=seed,
        keep=keep, **SHORT,
    )
    # `keep` gets the names of the tables of each stage, and each table of the weights
    # before the pull of the stage to whole numbers. The stages of this chain: the weights
    # of `sound` with a limit, the inner neurons (320 in a training, each with a weight
    # for each of the 64 candidates and a threshold), and the rest of `sound`.
    group = "empty_cell+no_place"
    assert [names for names, _ in kept] == [["sound"], [group], ["sound"]]
    for _, tables in kept:
        shapes = {name: table.shape for name, table in tables.items()}
        assert shapes == {group: (320, 65), "sound": (1, 321)}
    # The weights of the inner neurons are no whole numbers before their stage, and they
    # are whole numbers after it.
    before, after = kept[1][1][group], kept[2][1][group]
    assert np.abs(before - before.round()).max() > 0.001
    assert np.array_equal(after, after.round()) and np.abs(after).max() < 7
    assert fact["exact"] and fact["wrong_examples"] == fact["test_wrong_examples"] == 0
    assert fact["answers"]["causes"] == causes and fact["answers"]["known"] is True
    assert not [name for name in fact if name.startswith("teacher")]
    # The model has 16 places of `empty_cell` and 64 of `no_place`, with its pool. A
    # training has 4 times as many neurons: 64 and 256.
    mine, sites = asked[0]
    assert (mine.width["empty_cell"], mine.width["no_place"]) == (64, 256)
    assert sites.rest and len(sites.spots) == causes
    _, apart, _ = inner._ties(mine, sites, "cpu")
    (site,) = (table.numpy().astype(int) for table in apart.values())
    counts = np.bincount(site[site >= 0], minlength=causes)
    assert (counts == sum(kinds)).all()
    assert (site[:64] >= 0).sum() == kinds[0] * causes
    assert (site[64:] >= 0).sum() == kinds[1] * causes
    assert (site < 0).sum() == 320 - sum(kinds) * causes
    # One neuron in use for each cause, in the 80 places of the model.
    assert fact["in_use"] == {"empty_cell+no_place": causes}
    assert fact["places"] == {"empty_cell+no_place": 80}
    tables = [np.asarray(learned["sudoku", name]) for name in ("empty_cell", "no_place")]
    used = sum(int(np.any(table != 0, axis=1).sum()) for table in tables)
    assert used == causes and [len(table) for table in tables] == [16, 64]
    # The rule is that of the hand-written model with the units of the answers, in any
    # places, and not that of the model of Sudoku.
    wired = inner.wire(pooled, learned, SIZE)
    reference = pool.reference(SIZE, layout, 4, units)
    assert train.rule_of(wired, chain) == train.rule_of(reference, chain)
    assert train.rule_of(wired, chain) != train.rule_of(pooled, chain)
    if units:
        assert train.rule_of(wired, chain) != train.rule_of(pool.reference(SIZE, layout, 4), chain)


def test_the_rule_neurons_that_a_table_of_weights_has(scripts):
    """`kinds_of` counts the rule neurons of the units of a layout in the input weights of
    the inner neurons of `writes`: a neuron with the largest weight above 0 for a digit in
    a cell, a weight below 0 that is as large for the digit in each other cell of a unit,
    and small weights else."""
    pool, side = scripts["pool"], 4
    rows = [tuple(range(row * 4, row * 4 + 4)) for row in range(4)]
    columns = [tuple(range(column, 16, 4)) for column in range(4)]
    # A region that is a row is one unit, and a unit keeps its place in the order: the
    # rows, the columns, the regions that are neither, the units more.
    assert pool.units_of(FOUR_ROWS) == rows + columns
    units = pool.units_of(TWO_ROWS, MORE)
    assert units == rows + columns + [(4, 5, 8, 9), (6, 7, 10, 11), *MORE]
    assert pool.units_of(TWO_ROWS, [MORE[0][::-1], (3, 2, 1, 0)]) == units[:11]

    def neuron(unit, cell, digit, size=1.0, others=None):
        line = np.zeros(64)
        for other in unit:
            line[other * side + digit] = size if other == cell else -(others or size)
        return line

    table = np.zeros((14, 64))
    table[0] = neuron(units[0], 1, 2)
    # The same neuron with another size: a second one.
    table[1] = neuron(units[0], 1, 2, 2.5)
    # Weights below 0 that are larger, or a little over 0.7 of the size, are as large, and
    # a weight under 0.3 of the size is small, above 0 or below 0.
    table[2] = neuron(MORE[0], 12, 0, 3.0, 4.0)
    table[2, [1 * side + 0, 7, 9]] = -2.13, 0.89, -0.89
    # A weight below 0 that is not as large: the neuron does not give 0 with that place.
    table[3] = neuron(units[5], 5, 3)
    table[3, 9 * side + 3] = -0.69
    # A weight that is not small in a place of no cell of the unit, above 0 or below 0.
    table[4] = neuron(units[5], 5, 3)
    table[4, 0] = 0.3
    table[5] = neuron(units[5], 5, 3)
    table[5, 0] = -0.3
    # No weight above 0, and the cells of no unit.
    table[6] = -np.abs(neuron(units[5], 5, 3))
    table[7] = neuron((0, 5, 10, 15), 5, 3)
    # The digit of the weight above 0 is not the digit of the others.
    table[8] = neuron(units[2], 9, 1)
    table[8, [9 * side + 1, 9 * side + 2]] = 0, 1
    # Two weights above 0 that are as large: a neuron for two cells.
    table[9] = neuron(units[2], 9, 1)
    table[9, 8 * side + 1] = 1
    # A unit with a cell too few.
    table[10] = neuron(units[2], 9, 1)
    table[10, 11 * side + 1] = 0
    # The last lines have no weight: they are not in use.
    table[11] = neuron(units[11], 15, 3, 0.01)
    facts = pool.kinds_of(table, units, side)
    missing = facts.pop("missing")
    assert facts == {"in_use": 12, "of": 12 * 16, "found": 3, "twice": 1, "other": 8}
    found = [[0, 1, 2], [10, 12, 0], [11, 15, 3]]
    assert len(missing) == 12 * 16 - 3 and not [place for place in found if place in missing]
    assert missing == sorted(missing) and [0, 1, 1] in missing and [5, 5, 3] in missing
    # With the units of the rules only, the neuron of a unit more is of another form.
    facts = pool.kinds_of(table, units[:10], side)
    assert (facts["of"], facts["found"], facts["other"]) == (160, 1, 10)
    # The weights of the hand-written models: with the two units more, each rule neuron of
    # the 12 units; with the rules only, those of 10 units, and none of the other 2.
    block = trained.block_of("sudoku", "hidden")
    more = trained.hand(pool.reference(SIZE, TWO_ROWS, 4, MORE), "sudoku", block)
    less = trained.hand(pool.reference(SIZE, TWO_ROWS, 4), "sudoku", block)
    whole = {"in_use": 192, "of": 192, "found": 192, "twice": 0, "other": 0, "missing": []}
    assert pool.kinds_of(more, units, side) == whole
    facts = pool.kinds_of(less, units, side)
    assert (facts["in_use"], facts["found"], facts["other"]) == (160, 160, 0)
    assert facts["missing"] == [[u, c, d] for u in (10, 11) for c in units[u] for d in range(4)]
    assert pool.SHARE == 0.3


# Two rows and two regions that are no boxes: two cells have the same digit in each answer,
# and the answers give 14 sets of more than one digit.
MIXED = ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 12), (11, 13, 14, 15))


def test_the_layouts_and_the_answers_of_a_check(scripts, monkeypatch):
    regions, layouts, pool = scripts["regions"], scripts["layouts"], scripts["pool"]
    assert pool.POOL == {"small": 4, "full": 5} and pool.SPARE == {"small": 4, "full": 4}
    # The factor of the neurons of a training is that of each other training.
    assert pool.SPARE["full"] == inner.TRAINING["spare"]
    assert pool.SPARE["small"] == inner.SMALL_TRAINING["spare"]
    # A pool of 9 with the factor 3 has as many inner neurons of `hidden` and of
    # `no_place` in a training of the full size as the model with no pool and the factor
    # 4. It is not the pool of the runs.
    assert 3 * (3 * 81 + 9 * 9) * 9 == 4 * 3 * 81 * 9 and 3 * (27 + 9) * 9 == 4 * 27 * 9
    cuts = list(layouts.cuts(4))
    assert len(cuts) == 117
    assert pool.layout_of("small", "0") == cuts[0] == FOUR_ROWS
    assert pool.layout_of("small", "9") == cuts[9] == TWO_ROWS
    assert pool.layout_of("small", "1") == cuts[1] == MIXED
    assert pool.layout_of("small", "116") == cuts[116]
    assert pool.layout_of("small", "task") == regions.SMALL
    assert pool.layout_of("full", "task") == regions.FULL
    assert pool.layout_of("small", "boxes") == regions.boxes(4)
    assert pool.layout_of("full", "boxes") == regions.boxes(9)
    assert pool.layout_of("full", "11:6") == regions.layout(9, 11, 6) == regions.FULL
    for name in ("117", "-1", "x", "1:2", ""):
        with pytest.raises(SystemExit, match="A layout of the small size is a number under 117"):
            pool.layout_of("small", name)
    for name in ("3", "3:", ":4", "3:0", "a:4", "3:4:5", "-3:4"):
        with pytest.raises(SystemExit, match="A layout of the full size is seed:trades"):
            pool.layout_of("full", name)
    # The answers of a check: each answer of a small grid.
    grids = pool.check_grids(TWO_ROWS, 5, 3)
    assert len(grids) == 288 and regions.fits(grids, TWO_ROWS).all()
    assert len({tuple(grid) for grid in grids.tolist()}) == 288
    assert len(pool.check_grids(FOUR_ROWS, 0, 0)) == 576
    # A small layout with no answer has no count of its answers: the script says so.
    none = pool.layout_of("small", "29")
    assert len(pool.check_grids(none, 0, 0)) == 0
    try:
        pool.more_units(none, pool.check_grids(none, 0, 0))
        reason = "no end"
    except SystemExit as error:
        reason = str(error)
    except ValueError as error:
        reason = f"an error of the count: {error}"
    assert reason == "The layout has no answer: there is no count and no lesson for it."
    # Those of the full grid have the random numbers of no lesson and of no comparison.
    calls = []

    def puzzles(layout, count, seed, kind="training", **more):
        calls.append((layout, count, seed, kind, more))
        return "clues", "grids"

    monkeypatch.setattr(regions, "puzzles", puzzles)
    assert pool.check_grids(regions.FULL, 70, 4, workers=3) == "grids"
    assert calls == [
        (regions.FULL, 70, 2004, "comparison", {"least": 1.0, "most": 1.0, "workers": 3})
    ]


def test_the_units_that_the_answers_give(scripts, monkeypatch):
    """`more_units`: the units that the answers of a layout give and its rules do not
    name, and the cases with no such model."""
    regions, pool = scripts["regions"], scripts["pool"]
    units, facts = pool.more_units(TWO_ROWS, pool.check_grids(TWO_ROWS, 0, 0))
    assert units == sorted(MORE)
    assert facts == {
        "answers": 288, "sets": 64, "named": 56, "more": [list(unit) for unit in MORE], "mixed": 0
    }
    # The sets of the rules and of these units: each of them once.
    found = pool.causes_of(TWO_ROWS, units)
    assert len(found) == 64 == len({tuple(cause) for cause in found}) and found == sorted(found)
    named = pool.causes_of(TWO_ROWS, ())
    assert len(named) == 56 and {tuple(c) for c in named} == {
        tuple(c) for c in regions.rules(TWO_ROWS)
    }
    assert len(regions.rules(TWO_ROWS)) == 64
    extra = [cause for cause in found if cause not in named]
    units = [[cell * 4 + digit for cell in unit] for unit in MORE for digit in range(4)]
    assert extra == sorted(units)
    # The four rows: no unit more, and 48 sets. The boxes: none, and 64.
    units, facts = pool.more_units(FOUR_ROWS, pool.check_grids(FOUR_ROWS, 0, 0))
    assert units == [] and facts["sets"] == facts["named"] == 48 and facts["more"] == []
    boxes = regions.boxes(4)
    units, facts = pool.more_units(boxes, pool.check_grids(boxes, 0, 0))
    assert units == [] and facts["sets"] == facts["named"] == 64
    # A set of more than one digit: no hand-written model has it.
    grids = pool.check_grids(MIXED, 0, 0)
    units, facts = pool.more_units(MIXED, grids)
    assert units is None and facts == {
        "answers": 192, "sets": 78, "named": 56, "more": None, "mixed": 14
    }
    # More sets than the limit of the search.
    units, facts = pool.more_units(MIXED, grids, limit=70)
    assert units is None and facts["sets"] is None and facts["more"] is None
    # With few answers, a set has one candidate in each of them by chance.
    units, facts = pool.more_units(TWO_ROWS, pool.check_grids(TWO_ROWS, 0, 0)[:12])
    assert units is None and (facts["sets"] is None or facts["sets"] > 64)
    # Answers that do not give each set of the rules: those of the four rows know no box.
    units, facts = pool.more_units(TWO_ROWS, pool.check_grids(FOUR_ROWS, 0, 0))
    assert units is None and (facts["sets"], facts["named"], facts["mixed"]) == (48, 56, 0)
    # A set of one digit that does not come with each digit is no unit: the digit 1 in the
    # cells 0 and 5.
    rules = sorted({tuple(rule) for rule in regions.rules(TWO_ROWS)})
    with monkeypatch.context() as patch:
        patch.setattr(pool.answers, "causes", lambda *_, **__: ([*rules, (1, 21)], {}))
        units, facts = pool.more_units(TWO_ROWS, grids)
    assert units is None and (facts["sets"], facts["mixed"], facts["more"]) == (57, 0, None)
    # `known` of the problems of a lesson: the sets of the rules and of the units.
    problems = pool.problems_of(TWO_ROWS, MORE)
    assert problems.teacher is False
    assert problems.known(found, SIZE) and problems.known(found[::-1], SIZE)
    assert not problems.known(named, SIZE) and not problems.known(found[:-1], SIZE)
    assert pool.problems_of(TWO_ROWS, None).known(named, SIZE)
    assert not pool.problems_of(TWO_ROWS, None).known(found, SIZE)


def run(script, monkeypatch, capsys, *arguments):
    """Run a script with arguments and return the lines of its output."""
    monkeypatch.setattr(sys, "argv", [f"{script.__name__}.py", *arguments])
    script.main()
    return capsys.readouterr().out.splitlines()


def test_the_lines_of_the_script_of_the_pool(scripts, pooled, monkeypatch, capsys, tmp_path):
    """Trainings that are made up: the tables of the hand-written model with the units of
    the answers, and those of the model with the rules only. Then a layout whose answers
    give a set of more than one digit, and the arguments."""
    train, pool = scripts["train"], scripts["pool"]
    names = {chain.name: (*chain.inner, *chain.taught) for chain in train.CHAINS.values()}
    models = {0: pool.reference(SIZE, TWO_ROWS, 4, MORE), 1: pool.reference(SIZE, TWO_ROWS, 4)}
    hidden = trained.hand(models[0], "sudoku", trained.block_of("sudoku", "hidden"))
    calls = []

    def made_up(size, given, tasks, chains, **options):
        calls.append((size, given, tasks, chains, options))
        seed, record = options["seed"], options["problems"]["sudoku"]
        if "progress" in options:
            # The three functions of the notes come together.
            assert {"report", "progress", "keep"} <= set(options)
            options["progress"]({"step": 3, "mistakes": np.int64(2)})
            # The stage of the inner neurons of `writes`, and another stage.
            options["keep"](["hidden"], {"hidden": hidden, "writes": np.ones((2, 2))})
            options["keep"](["writes"], {"hidden": hidden, "writes": np.ones((2, 2))})
            options["report"]({"chain": "writes", "exact": True})
        record.draw(options["searches"], size, seed + 7)
        learned, facts = {}, []
        for chain in chains["sudoku"]:
            learned |= tables_of(models.get(seed, given), names[chain.name])
            fact = {"chain": chain.name, "method": "shared", "source": "answers"}
            fact |= {"inner": chain.inner, "taught": chain.taught, "seconds": 1.5, "exact": True}
            check = {"answers": 6, "misfits": 0, "states": 9}
            causes = pool.causes_of(TWO_ROWS, MORE if seed == 0 else ())
            known = record.known(causes, size)
            fact["answers"] = {"causes": len(causes), "known": known, "check": check}
            fact |= {"examples": 7, "wrong_examples": 0}
            fact |= {"test_examples": 3, "test_wrong_examples": 0, "test_seen": 2}
            if chain.name == "conflict":
                fact |= {"in_use": {"empty_cell+no_place": 9}}
                fact |= {"places": {"empty_cell+no_place": 80}}
            facts.append(fact)
        return learned, facts

    monkeypatch.setattr(inner, "train", made_up)
    arguments = ("layout=9", "seeds=0,1", "lesson=30", "random=7", "few=5", "compare=40")
    lines = run(pool, monkeypatch, capsys, *arguments, "workers=1", "threads=2")
    head, where, check, *lines = lines
    text = "small size, layout 9, pool 4, spare 4, {'random': 7, 'few': 5}, device cpu"
    assert head == f"{text}, lesson 30, compare 40, chains writes,conflict,naked"
    assert json.loads(where) == {"regions": [list(region) for region in TWO_ROWS]}
    assert json.loads(check) == {
        "check": {
            "answers": 288, "sets": 64, "named": 56, "more": [list(unit) for unit in MORE],
            "mixed": 0,
        }
    }
    # Each training has the model with the pool, the three chains and the factor.
    for (size, given, tasks, chains, options), seed in zip(calls, (0, 1), strict=True):
        assert size == SIZE and tasks == ("sudoku",)
        assert chains == {"sudoku": tuple(train.CHAINS.values())}
        assert np.array_equal(edges(given), edges(pooled))
        ((task, problems),) = options.pop("problems").items()
        assert task == "sudoku" and problems.teacher is False
        assert problems.known(pool.causes_of(TWO_ROWS, MORE), SIZE)
        assert options == {
            "searches": 30, "random": 7, "few": 5, "seed": seed, "device": "cpu", "spare": 4,
        }
    lines = [json.loads(line) for line in lines]
    assert [line["seed"] for line in lines] == [0] * 8 + [1] * 8
    first, second = lines[:8], lines[8:]
    for mine, seed in ((first, 0), (second, 1)):
        assert [line.get("chain") for line in mine[:3]] == ["writes", "conflict", "naked"]
        assert list(mine[3]) == ["seed", "lesson", "quiz"]
        kinds = ["reference", "rules", "boxes", "learned"]
        assert [line.get("model") for line in mine[4:]] == kinds
        assert mine[7]["compared"] == "reference" and mine[7]["solved"] == 3
        # The neurons in use and the places are in the line of the chain that has them.
        assert "in_use" not in mine[0] and "in_use" not in mine[2]
        assert mine[1]["in_use"] == {"empty_cell+no_place": 9}
        assert mine[1]["places"] == {"empty_cell+no_place": 80}
        assert all(line["known"] is (seed == 0) for line in mine[:3])
        assert all(line["causes"] == (64 if seed == 0 else 56) for line in mine[:3])
    # The seed 0 has the tables of the model with the units of the answers: its rules and
    # its runs. The model with the rules only has other rules of two chains.
    for line in first[:3]:
        assert all(line["reference"].values()) and line["reference_rule"] is True
        assert line["rules_rule"] is (line["chain"] == "naked")
        assert line["boxes_rule"] is (line["chain"] == "naked")
    hand, less, boxed, learned = first[4:]
    for mine, other in zip(learned["sets"], hand["sets"], strict=True):
        assert mine == other | {"same_run": 40}
    assert [one["kind"] for one in hand["sets"]] == ["one answer", "few clues"]
    assert [one["right"] for one in hand["sets"]] == [one["right"] for one in less["sets"]]
    assert [one["right"] for one in hand["sets"]] == [40, 40]
    assert any(one["right"] < 40 for one in boxed["sets"])
    assert hand["sets"] != less["sets"]
    # The seed 1 has the tables of the model with the rules only.
    for line in second[:3]:
        assert all(line["rules"].values()) and line["rules_rule"] is True
        assert line["reference_rule"] is (line["chain"] == "naked")
    assert any(one["same_run"] < 40 for one in second[7]["sets"])
    assert [one["right"] for one in second[7]["sets"]] == [40, 40]

    # A layout whose answers give a set of more than one digit: no hand-written model has
    # the sets of the answers, and the runs are compared with those of the rules.
    calls.clear()
    models.clear()
    lines = run(pool, monkeypatch, capsys, "layout=1", "seeds=4", "compare=10", "workers=1")
    assert lines[0].startswith("small size, layout 1, pool 4, spare 4, ")
    assert json.loads(lines[2])["check"] == {
        "answers": 192, "sets": 78, "named": 56, "more": None, "mixed": 14
    }
    lines = [json.loads(line) for line in lines[3:]]
    assert [line.get("model") for line in lines[4:]] == ["rules", "boxes", "learned"]
    assert lines[6]["compared"] == "rules"
    assert all("reference" not in line and "reference_rule" not in line for line in lines[:3])
    assert not calls[0][4]["problems"]["sudoku"].known(pool.causes_of(MIXED, ()) + [[0]], SIZE)
    assert calls[0][4]["problems"]["sudoku"].known(pool.causes_of(MIXED, ()), SIZE)

    # A pool with as many places as the answers give units: the model with the units.
    lines = run(pool, monkeypatch, capsys, "layout=9", "pool=2", "chains=naked")
    assert lines[0].startswith("small size, layout 9, pool 2, ")
    assert "reference" in json.loads(lines[3])
    # A pool with fewer places than the answers give units: no model has the units.
    calls.clear()
    lines = run(pool, monkeypatch, capsys, "layout=9", "pool=1", "spare=2", "chains=naked")
    assert lines[0].startswith("small size, layout 9, pool 1, spare 2, ")
    assert lines[0].endswith(", device cpu, lesson 2000, compare 0, chains naked")
    assert json.loads(lines[2])["check"]["more"] == [list(unit) for unit in MORE]
    line = json.loads(lines[3])
    assert line["chain"] == "naked" and "reference" not in line and "rules" in line
    ((_, given, _, chains, options),) = calls
    assert chains == {"sudoku": (train.CHAINS["naked"],)} and options["spare"] == 2
    assert np.array_equal(edges(given), edges(build(pool=1)))
    assert not options["problems"]["sudoku"].known(pool.causes_of(TWO_ROWS, MORE), SIZE)
    assert not {"report", "progress", "keep"} & set(options)
    # A layout with no answer ends the script with the reason, before a training.
    calls.clear()
    with pytest.raises(SystemExit, match="The layout has no answer"):
        run(pool, monkeypatch, capsys, "layout=29")
    assert not calls and capsys.readouterr().out.startswith("small size, layout 29, pool 4, ")

    # The largest number of trainings of a chain.
    calls.clear()
    lines = run(pool, monkeypatch, capsys, "layout=9", "chains=naked,conflict", "tries=2")
    assert lines[0].endswith(", compare 0, chains naked,conflict, tries 2")
    ((_, _, _, chains, _),) = calls
    assert chains == {
        "sudoku": tuple(
            dataclasses.replace(train.CHAINS[name], tries=2) for name in ("naked", "conflict")
        )
    }
    assert train.CHAINS["conflict"].tries is None
    # The number for some chains only: each other chain keeps its own.
    calls.clear()
    lines = run(pool, monkeypatch, capsys, "layout=9", "tries=writes:1,naked:4")
    assert lines[0].endswith(", chains writes,conflict,naked, tries writes:1,naked:4")
    ((_, _, _, chains, _),) = calls
    wanted = {"writes": 1, "conflict": None, "naked": 4}
    assert chains == {
        "sudoku": tuple(
            dataclasses.replace(train.CHAINS[name], tries=number)
            for name, number in wanted.items()
        )
    }
    assert pool.tries_of("3", ["writes", "naked"]) == {"writes": 3, "naked": 3}
    assert pool.tries_of("naked:2", ["writes", "naked"]) == {"naked": 2}

    # A file for the notes of a training: a line when a training says its state, a line
    # for the stage of the inner neurons of `writes`, and a line when a chain is ready,
    # each with the seed. The line of the stage has the rule neurons of the units of the
    # layout that the weights have: here the weights of the hand-written model with the 2
    # units more, so each of the 16 rule neurons of each of the 12 units.
    calls.clear()
    notes = tmp_path / "notes.log"
    run(pool, monkeypatch, capsys, "layout=9", "seeds=3,5", "chains=naked", f"notes={notes}")
    written = [json.loads(line) for line in notes.read_text().splitlines()]
    assert [line["seed"] for line in written] == [3, 3, 3, 5, 5, 5]
    assert [sorted(line) for line in written[:3]] == [
        ["seed", "state", "time"], ["kinds", "seed", "time"], ["fact", "seed", "time"]
    ]
    assert written[0]["state"] == {"step": 3, "mistakes": "2"}
    kinds = {"in_use": 192, "of": 192, "found": 192, "twice": 0, "other": 0, "missing": []}
    assert written[1]["kinds"] == written[4]["kinds"] == kinds
    assert written[5]["fact"] == {"chain": "writes", "exact": True}
    # A layout whose answers give no whole units: the units of its rules.
    other = tmp_path / "other.log"
    run(pool, monkeypatch, capsys, "layout=1", "seeds=3", "chains=naked", f"notes={other}")
    kinds = json.loads(other.read_text().splitlines()[1])["kinds"]
    assert kinds["of"] == 16 * len(pool.units_of(MIXED)) == 16 * 10

    # The arguments.
    wrong = {
        "size=tiny": "The argument `size` is small or full.",
        "device=gpu": "The argument `device` is cpu or cuda.",
        "pool=-1": "The argument `pool` is 0 or more.",
        "compare=-1": "The argument `compare` is 0 or more.",
        "seeds=-1": "The argument `seeds` is 0 or more.",
        "seeds=1000": "The argument `seeds` has numbers under 1000.",
        "spare=0": "The argument `spare` is 1 or more.",
        "tries=0": "The argument `tries` is 1 or more.",
        "tries=writes:0": "The argument `tries` is 1 or more.",
        "tries=many": "The argument `tries` is 1 or more.",
        "tries=guess:1": "The argument `tries` has the chain `guess`: the run has none.",
        "tries=writes:1,writes:2": "The argument `tries` has the chain `writes` twice.",
        "tries=writes:1,2": "The argument `tries` is a number, or pairs as writes:1,naked:4.",
        "answers=0": "The argument `answers` is 1 or more.",
        "lesson=0": "The argument `lesson` is 1 or more.",
        "seeds=1,1": "A seed or a chain is there twice.",
        "chains=guess": "There is no chain `guess`.",
        "layouts=3": "The script has no argument `layouts`.",
        "layout=200": "A layout of the small size is a number under 117.",
    }
    for argument, text in wrong.items():
        with pytest.raises(SystemExit) as failure:
            run(pool, monkeypatch, capsys, argument)
        assert str(failure.value) == text, argument
    assert len(calls) == 3


def test_the_count_of_the_layouts_that_fit_a_pool(scripts, monkeypatch, capsys):
    """`fit.py` at the small size: the class of each of the 117 layouts, and the totals.
    The arguments, and a made-up count of the full size."""
    regions, fit, pool = scripts["regions"], scripts["fit"], scripts["pool"]
    # `class_of`.
    grids = pool.check_grids(TWO_ROWS, 0, 0)
    kind, facts = fit.class_of(TWO_ROWS, grids, 2000)
    assert kind == "units" and facts["more"] == [list(unit) for unit in MORE]
    # A unit more of these regions has 2 cells of a row, and 2 of a column.
    assert facts["shared"] == 2
    kind, facts = fit.class_of(FOUR_ROWS, pool.check_grids(FOUR_ROWS, 0, 0), 2000)
    assert kind == "rules" and facts["shared"] == 0
    assert "shared" not in fit.class_of(MIXED, pool.check_grids(MIXED, 0, 0), 2000)[1]
    # `shared`: the most cells that a unit more has in common with another unit. A row, a
    # column, a region and another unit more count, and the unit itself does not.
    assert fit.shared(TWO_ROWS, ()) == 0
    assert fit.shared(TWO_ROWS, [(0, 1, 12, 13)]) == 2
    assert fit.shared(TWO_ROWS, [(0, 1, 2, 7)]) == 3
    assert fit.shared(TWO_ROWS, [(1, 5, 9, 12)]) == 3
    assert fit.shared(TWO_ROWS, [(4, 5, 6, 11)]) == 3
    assert fit.shared(TWO_ROWS, [(4, 5, 8, 10)]) == 3
    assert fit.shared(TWO_ROWS, [(0, 5, 10, 15), (0, 5, 10, 14)]) == 3
    assert fit.shared(TWO_ROWS, [(0, 5, 10, 15)]) == 1
    # A region that is a row is the same unit as the row.
    assert fit.shared(TWO_ROWS, [(0, 1, 2, 3)]) == 1
    assert fit.class_of(MIXED, pool.check_grids(MIXED, 0, 0), 2000)[0] == "mixed"
    assert fit.class_of(MIXED, pool.check_grids(MIXED, 0, 0), 70)[0] == "over"
    # Sets of one digit that are no whole units are a class of their own, and a set of
    # more than one digit comes first.
    for mixed, kind in ((0, "partial"), (3, "mixed")):
        with monkeypatch.context() as patch:
            facts = {"sets": 70, "mixed": mixed, "more": None}
            patch.setattr(fit.pooled, "more_units", lambda *_, facts=facts: (None, facts))
            assert fit.class_of(TWO_ROWS, grids, 2000) == (kind, facts)

    head, *lines, totals = run(fit, monkeypatch, capsys)
    assert head == "small size: each layout of 4 regions, with each of its answers, pool 4"
    lines = [json.loads(line) for line in lines]
    assert totals.startswith("totals ")
    totals = json.loads(totals[len("totals ") :])
    by_sets = totals.pop("mixed_by_sets")
    assert totals == {
        "layouts": 117, "no_answer": 8, "rules": 3, "units": 6, "mixed": 72, "over": 28,
        "fits": 6, "units_by_number": {"0": 0, "2": 6}, "fits_by_shared": {"2": 6},
    }
    assert by_sets == {"78": 12, "124": 40, "200": 2, "228": 18} and sum(by_sets.values()) == 72
    assert 8 + 3 + 6 + 72 + 28 == 117
    assert [line["layout"] for line in lines if line["class"] == "rules"] == [0, 49, 116]
    assert [line["sets"] for line in lines if line["class"] == "rules"] == [48, 64, 48]
    more = [line for line in lines if line["class"] == "units"]
    assert [line["layout"] for line in more] == [2, 9, 47, 55, 105, 113]
    assert all(line["sets"] == 64 and line["units"] == 2 for line in more)
    assert more[0] == {"layout": 2, "class": "units", "sets": 64, "units": 2, "shared": 2}
    assert all(line["shared"] == 2 for line in more)
    assert all(line["shared"] == 0 for line in lines if line["class"] == "rules")
    assert pool.layout_of("small", "49") == regions.boxes(4)
    # A pool with 1 place has no room for 2 units, and a lower limit moves layouts to `over`.
    *_, totals = run(fit, monkeypatch, capsys, "pool=1")
    totals = json.loads(totals[len("totals ") :])
    assert totals["fits"] == 0 and totals["fits_by_shared"] == {}
    *_, totals = run(fit, monkeypatch, capsys, "pool=2")
    assert json.loads(totals[len("totals ") :])["fits"] == 6
    *_, totals = run(fit, monkeypatch, capsys, "limit=100")
    totals = json.loads(totals[len("totals ") :])
    assert (totals["mixed"], totals["over"]) == (12, 88) and totals["mixed_by_sets"] == {"78": 12}
    # The full size, with a count that is made up: the layouts and the answers are those
    # of `../other_regions/layouts.py`, and more answers come once if a candidate is in none.
    asked = []

    def grids_of(layout, count, seed):
        asked.append((layout, count, seed))
        grid = np.arange(81) % 9 + 1
        if count == 5:
            return np.stack([grid] * 2)
        return np.stack([np.roll(grid, k) for k in range(9)])

    def classes(layout, grids, limit):
        trades = [number for number in (4, 6) if layout == regions.layout(9, 3, number)]
        kind = "units" if trades == [4] else "rules" if trades == [6] else "mixed"
        more = [[0]] * (11 if trades == [4] else 0)
        return kind, {"sets": 7 + len(grids), "more": more, "shared": 7 if more else 0}

    monkeypatch.setattr(regions, "grids", grids_of)
    monkeypatch.setattr(fit, "class_of", classes)
    arguments = ("size=full", "seeds=5", "trades=4,6", "answers=5", "workers=1", "limit=9")
    head, *lines, totals = run(fit, monkeypatch, capsys, *arguments)
    assert head == "full size: 5 seeds, trades 4,6, 5 answers, limit 9, pool 5"
    assert [json.loads(line) for line in lines] == [
        {"seed": 3, "trades": 4, "class": "units", "sets": 16, "units": 11, "shared": 7},
        {"seed": 3, "trades": 6, "class": "rules", "sets": 16, "units": 0, "shared": 0},
    ]
    assert json.loads(totals[len("totals ") :]) == {
        "layouts": 10, "mixed": 8, "units": 1, "fits": 0, "rules": 1,
        "units_by_number": {"0": 0, "11": 1}, "mixed_by_sets": {"16": 8}, "fits_by_shared": {},
    }
    # With a pool of 11 units the layout fits, and the totals have it by `shared`.
    *_, totals = run(fit, monkeypatch, capsys, *arguments, "pool=11")
    totals = json.loads(totals[len("totals ") :])
    assert totals["fits"] == 1 and totals["fits_by_shared"] == {"7": 1}
    del asked[20:]
    assert [(count, seed) for _, count, seed in asked] == [(5, 0), (20, 0)] * 10
    assert asked[0][0] == regions.layout(9, 0, 4) and asked[-1][0] == regions.layout(9, 4, 6)
    wrong = {
        "size=tiny": "The argument `size` is small or full.",
        "seeds=3": "The size small has no argument `seeds`.",
        "pool=-1": "The argument `pool` is 0 or more.",
        "limit=0": "The argument `limit` is 1 or more.",
    }
    for argument, text in wrong.items():
        with pytest.raises(SystemExit) as failure:
            run(fit, monkeypatch, capsys, argument)
        assert str(failure.value) == text, argument
    for arguments in (("size=full", "trades=4,4"), ("size=full", "trades=0"), ("pool=1", "pool=2")):
        with pytest.raises(SystemExit):
            run(fit, monkeypatch, capsys, *arguments)


CHAIN_NAMES = ("writes", "conflict", "naked")
SET_NAMES = ("one answer", "few clues")
START = "$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python "
CARD = "device=cuda workers=12 threads=12"
SIX = (9, 2, 47, 55, 105, 113)
WRITES_GROUP = "hidden_row+hidden_column+hidden_box"
# The arguments of the run of each log of `pool.py`, in the order of `runs.sh`.
RUNS = {
    "full_3_30": "size=full layout=3:30 seeds=0 compare=2000 tries=2 notes=notes/full_3_30.txt",
    **{
        f"small_{layout}": f"layout={layout} seeds=0,1 compare=2000"
        for layout in (*SIX, 0, 116, "task", "boxes", 1)
    },
    "small_9_spare2": "layout=9 seeds=0,1 spare=2 compare=2000",
    "small_9_pool0": "layout=9 seeds=0,1 pool=0 compare=2000",
    "small_0_pool0": "layout=0 seeds=0,1 pool=0 compare=2000",
    "full_2_30_pool0": "size=full layout=2:30 seeds=0 pool=0 chains=conflict",
    "full_2_30_conflict": "size=full layout=2:30 seeds=0 chains=conflict,naked",
    "full_4_4_conflict": "size=full layout=4:4 seeds=0 chains=conflict,naked",
    "full_5_30_conflict": "size=full layout=5:30 seeds=0 chains=conflict,naked",
    "full_2_30_writes": (
        "size=full layout=2:30 seeds=0 chains=writes tries=1 notes=notes/full_2_30_writes.txt"
    ),
    "full_5_30": "size=full layout=5:30 seeds=0 compare=2000 tries=2 notes=notes/full_5_30.txt",
    "full_4_4_writes": (
        "size=full layout=4:4 seeds=0 chains=writes tries=1 notes=notes/full_4_4_writes.txt"
    ),
}
COUNTS = {"fit_small": "size=small", "fit_full": "size=full workers=12"}
# The runs of the full size that train the chain `writes`, with their layouts: those with
# each chain, and those with this chain alone.
BOTH = {"full_3_30": "3:30", "full_5_30": "5:30"}
ALONE = {"full_2_30_writes": "2:30", "full_4_4_writes": "4:4"}
BRIEF = {"full_2_30_conflict": "2:30", "full_4_4_conflict": "4:4", "full_5_30_conflict": "5:30"}


def read_run(name, folder=FOLDER, runs=None, script="pool.py"):
    """Return the facts of a log of `pool.py`: its regions, the count of its check, and the
    lines of each chain, of the repeated puzzles and of each model, for its seeds. The
    lines of a log are those that its arguments ask for, in their order. `folder`, `runs`
    and `script` are those of another experiment whose script has the lines of `pool.py`."""
    runs = RUNS if runs is None else runs
    command, head, where, check, *lines = (folder / "logs" / f"{name}.log").read_text().splitlines()
    assert command == f"{START}{script} {runs[name]} {CARD}"
    given = dict(part.split("=") for part in runs[name].split())
    size = given.get("size", "small")
    numbers = inner.SMALL_TRAINING if size == "small" else inner.TRAINING
    states = {key: numbers[key] for key in ("random", "few")}
    pool, spare = int(given.get("pool", 4 if size == "small" else 5)), int(given.get("spare", 4))
    chains = given.get("chains", ",".join(CHAIN_NAMES)).split(",")
    count = int(given.get("compare", 0))
    text = (
        f"{size} size, layout {given['layout']}, pool {pool}, spare {spare}, {states}, "
        f"device cuda, lesson 2000, compare {count}, chains {','.join(chains)}"
    )
    text += f", tries {given['tries']}" if "tries" in given else ""
    assert head == text + (", sites units" if given.get("sites") == "units" else "")
    check = json.loads(check)["check"]
    # The model of the check is there if the answers give whole units that the pool holds.
    best = "reference" if check["more"] is not None and len(check["more"]) <= pool else "rules"
    models = [*(["reference"] if best == "reference" else []), "rules", "boxes", "learned"]
    lines = [json.loads(line) for line in lines]
    seeds = [int(seed) for seed in given["seeds"].split(",")]
    width = len(chains) + (1 + len(models) if count else 0)
    assert len(lines) == len(seeds) * width
    for number, seed in enumerate(seeds):
        own = lines[width * number : width * (number + 1)]
        assert [line["seed"] for line in own] == [seed] * width
        assert [line.get("chain") for line in own[: len(chains)]] == chains
        if count:
            assert own[len(chains)]["lesson"]["seeds"] == [seed]
            assert [line.get("model") for line in own[len(chains) + 1 :]] == models
            assert own[-1]["compared"] == best
    return {
        "size": size, "layout": given["layout"], "pool": pool, "states": states, "best": best,
        "seeds": seeds, "count": count, "check": check,
        "regions": json.loads(where)["regions"],
        "chains": {name: [line for line in lines if line.get("chain") == name]
                   for name in chains},
        "models": {name: [line for line in lines if line.get("model") == name]
                   for name in (models if count else [])},
        "repeats": [line for line in lines if "lesson" in line],
    }


def read_fit(name):
    """Return the head of a log of the count, the lines of its layouts and its totals."""
    command, head, *lines, totals = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    assert command == f"{START}fit.py {COUNTS[name]}" and totals.startswith("totals ")
    return head, [json.loads(line) for line in lines], json.loads(totals[len("totals ") :])


def read_notes(name, folder=FOLDER, seeds=(0,)):
    """Return the trainings of the notes of a run, in their order: for each one its seed,
    its chain, its states, and its lines `kinds` and `shared` if it has them. The steps of
    a training grow, and the line of the facts of a chain comes after its last training,
    under the seed of that training. The trainings of a seed come before those of the
    next seed."""
    found, now, since = [], None, 0
    for line in map(json.loads, (folder / "notes" / f"{name}.txt").read_text().splitlines()):
        assert line["seed"] in seeds
        if "fact" in line:
            for training in found[since:]:
                training["chain"] = line["fact"]["chain"]
            assert since < len(found) and line["seed"] == found[-1]["seed"]
            found[-1]["fact"] = line["fact"]
            now, since = None, len(found)
        elif "kinds" in line or "shared" in line:
            (key,) = set(line) - {"seed", "time"}
            assert key not in now and line["seed"] == now["seed"]
            now[key] = line[key]
        else:
            state = line["state"]
            if now is None or state["step"] < now["states"][-1]["step"]:
                now = {"states": [], "seed": line["seed"]}
                found.append(now)
            assert line["seed"] == now["seed"]
            now["states"].append(state)
    assert since == len(found)
    places = [seeds.index(one["seed"]) for one in found]
    assert places == sorted(places)
    return found


def units_of_log(scripts, log):
    """The units of the layout of a log, with the units more of its check."""
    layout = [tuple(region) for region in log["regions"]]
    return scripts["pool"].units_of(layout, [tuple(unit) for unit in log["check"]["more"] or ()])


def close_pairs(units, least):
    """The cells that two units have in common, for each pair with `least` of them or more."""
    return {
        (one, two): set(units[one]) & set(units[two])
        for one in range(len(units))
        for two in range(one + 1, len(units))
        if len(set(units[one]) & set(units[two])) >= least
    }


def in_use(lines, chain):
    """The places that the trainings of a chain use, and the places of the model, as text."""
    used = {sum(line["in_use"].values()) for line in lines}
    (places,) = {sum(line["places"].values()) for line in lines}
    return f"{span(used)} of {places:,}"


def span(values):
    values = list(values)
    low, high = min(values), max(values)
    return f"{low:,}" if low == high else f"{low:,} to {high:,}"


def table_after(rows, start):
    """Return the lines of the first table after the line that starts with `start`,
    without its two lines of heads. There is one such line."""
    (place,) = [number for number, row in enumerate(rows) if row.startswith(start)]
    first = next(number for number in range(place, len(rows)) if rows[number].startswith("|"))
    assert not [row for row in rows[place + 1 : first] if row.startswith("#")]
    last = first
    while last < len(rows) and rows[last].startswith("|"):
        last += 1
    return rows[first + 2 : last]


def cells_of(row):
    return [cell.strip() for cell in row.strip("|").split("|")]


def solved(line, causes):
    """Check the line of a chain that is solved: no wrong example, in a lesson or its
    check, with the causes of the answers, and with no fact of the teacher."""
    assert line["method"] == "shared" and line["source"] == "answers"
    assert line["exact"] is True and line["causes"] == causes
    assert line["wrong_examples"] == line["test_wrong_examples"] == 0
    assert line["test_examples"] == line["examples"] // 5 == line["check"]["states"]
    assert line["check"]["misfits"] == 0 and line["check"]["answers"] == 400
    assert not [key for key in line if key.startswith("teacher")]
    assert line["trainings"] == len(line["tried"]) >= 1
    assert line["tried"][-1] == {"fits": True, "wrong": 0}


def as_the_best(log):
    """Check that each run of the learned models of a log ends as the run of the model
    that they are compared with, and that no run reached the limit of the rounds."""
    best = log["models"][log["best"]]
    for mine, hand in zip(log["models"]["learned"], best, strict=True):
        assert mine["seed"] == hand["seed"] and mine["solved"] == len(log["chains"])
        assert [one["kind"] for one in mine["sets"]] == list(SET_NAMES)
        for one, other in zip(mine["sets"], hand["sets"], strict=True):
            assert one == other | {"same_run": 2000}
            assert one["puzzles"] == one["stopped"] == one["right"] == 2000
    for lines in log["models"].values():
        assert all(one["stopped"] == one["puzzles"] for line in lines for one in line["sets"])


def test_the_logs_are_the_runs_of_the_script():
    """The logs of the folder are the runs of `runs.sh`, each with its command and in the
    order of the script, and the notes are those of the runs that ask for them."""
    runs_text = " ".join((FOLDER / "runs.sh").read_text().replace("\\\n", " ").split())
    runs_text = runs_text.replace("$card", CARD)
    commands = [f"./run.sh {name} fit.py {given}" for name, given in COUNTS.items()]
    commands += [f"./run.sh {name} pool.py {given} {CARD}" for name, given in RUNS.items()]
    places = [runs_text.find(command + " ./run.sh") for command in commands[:-1]]
    assert -1 not in places and places == sorted(places)
    assert runs_text.endswith(commands[-1])
    assert runs_text.count("./run.sh ") == len(commands)
    assert {path.stem for path in (FOLDER / "logs").glob("*.log")} == set(RUNS) | set(COUNTS)
    notes = {name for name, given in RUNS.items() if "notes=" in given}
    assert {path.stem for path in (FOLDER / "notes").glob("*.txt")} == notes
    assert notes == set(BOTH) | set(ALONE)
    for name in (*COUNTS, *RUNS):
        (read_fit if name in COUNTS else read_run)(name)


def test_the_logs_of_the_small_size(scripts):
    """The runs of the small size: the 6 layouts with 2 units more and the 4 with the sets
    of their rules, where each chain is solved with the rule of the model of the check;
    the runs with fewer neurons and with no pool; and the layout with sets of more than
    one digit."""
    pool = scripts["pool"]
    places = {"conflict": ("empty_cell+no_place", 80), "writes": (WRITES_GROUP, 256)}
    for layout in (*SIX, 0, 116, "task", "boxes"):
        log = read_run(f"small_{layout}")
        cut = pool.layout_of("small", str(layout))
        assert log["regions"] == [list(region) for region in cut]
        units, causes = (2, 64) if layout in SIX else (0, 48 if layout in (0, 116) else 64)
        check = log["check"]
        assert (check["sets"], len(check["more"]), check["mixed"]) == (causes, units, 0)
        assert check["named"] == causes - 4 * units and log["best"] == "reference"
        # The units of the 6 layouts are the rows, the columns, 2 regions and the 2 more.
        assert len(units_of_log(scripts, log)) == (10 + units if units else causes // 4 - 4)
        for chain, lines in log["chains"].items():
            for line in lines:
                solved(line, causes)
                assert line["known"] is True and line["reference_rule"] is True
                # The model with the rules of the layout alone does not have the 2 units.
                assert line["rules_rule"] is (chain == "naked" or not units)
                if chain in places:
                    group, count = places[chain]
                    used = causes if chain == "conflict" else 16 * len(units_of_log(scripts, log))
                    assert line["in_use"] == {group: used} and line["places"] == {group: count}
        as_the_best(log)
    # For four of the six, the units are the rows, the columns and the boxes of Sudoku: the
    # model before a training has the rule of each chain. For two they are not.
    boxes = {frozenset(region) for region in scripts["regions"].boxes(4)}
    for layout in SIX:
        log = read_run(f"small_{layout}")
        units = {frozenset(unit) for unit in units_of_log(scripts, log)}
        same = boxes <= units
        assert same is (layout in (2, 47, 55, 113))
        for chain, lines in log["chains"].items():
            assert all(line["boxes_rule"] is (same or chain == "naked") for line in lines)
        right = sum(one["right"] for line in log["models"]["boxes"] for one in line["sets"])
        assert (right == 8000) is same
    # Half of the neurons of a training, and no pool: solved as well. With no pool, the
    # model has no place for the 2 units of layout 9, so there is no model of the check.
    half = read_run("small_9_spare2")
    for lines in half["chains"].values():
        for line in lines:
            solved(line, 64)
            assert line["reference_rule"] is True
    as_the_best(half)
    for name, causes, best in (("small_9_pool0", 64, "rules"), ("small_0_pool0", 48, "reference")):
        log = read_run(name)
        assert log["pool"] == 0 and log["best"] == best
        for chain, lines in log["chains"].items():
            for line in lines:
                solved(line, causes)
                # With no pool, the script drops the 2 units that the answers of layout 9
                # give before it says if the causes are known: `known` is false there,
                # with the 64 sets of the check.
                assert line["known"] is (name == "small_0_pool0")
                if chain == "conflict":
                    assert line["in_use"] == {"empty_cell+no_place": causes}
                    assert line["places"] == {"empty_cell+no_place": 64}
    as_the_best(read_run("small_0_pool0"))
    # The learned models of layout 9 with no pool run as those with the pool: each line of
    # a model has the numbers of the line of the same seed there.
    with_pool, none = read_run("small_9"), read_run("small_9_pool0")
    for mine, other in zip(none["models"]["learned"], with_pool["models"]["learned"], strict=True):
        assert mine["seed"] == other["seed"] and mine["solved"] == 3
        for one, two in zip(mine["sets"], other["sets"], strict=True):
            assert {key: one[key] for key in one if key != "same_run"} == {
                key: two[key] for key in two if key != "same_run"
            }
    # The layout with sets of more than one digit: `conflict` holds its 78 sets in the 80
    # places, and no training of `writes` gets through its first part.
    mixed = read_run("small_1")
    assert mixed["check"] == {"answers": 192, "sets": 78, "named": 56, "more": None, "mixed": 14}
    assert mixed["best"] == "rules"
    for chain in ("conflict", "naked"):
        for line in mixed["chains"][chain]:
            solved(line, 78)
            assert line["trainings"] == 1 and line["known"] is False
    for line in mixed["chains"]["conflict"]:
        assert line["in_use"] == {"empty_cell+no_place": 78}
        assert line["places"] == {"empty_cell+no_place": 80}
        # The rule of a chain is compared for a seed with each chain solved only.
        assert "rules_rule" not in line and line["rules"]["no_place"] is False
    for line in mixed["chains"]["writes"]:
        assert line["exact"] is False and line["trainings"] == 8
        assert line["tried"] == [{"stopped": "the search", "fits": False}] * 8
    assert all(line["solved"] == 2 and "sets" not in line for line in mixed["models"]["learned"])


def test_the_logs_of_the_full_size(scripts):
    """The runs of the full size. The layouts are those of the count, and their lines
    there have the units and the shared cells of the check of each run. With no pool
    there is no training. With the pool, `conflict` and `naked` are solved for each
    layout, and `writes` for the layouts whose units share 6 cells at most."""
    _, rows, _ = read_fit("fit_full")
    by_name = {f"{row['seed']}:{row['trades']}": row for row in rows}
    checks = {}
    for name in (*BRIEF, *BOTH, *ALONE, "full_2_30_pool0"):
        log = read_run(name)
        seed, trades = (int(part) for part in log["layout"].split(":"))
        layout = scripts["regions"].layout(9, seed, trades)
        assert log["regions"] == [list(region) for region in layout]
        line, check = by_name[log["layout"]], log["check"]
        assert check["answers"] == 1000 and check["mixed"] == 0 and check["named"] == 324
        assert check["sets"] == line["sets"] == 324 + 9 * line["units"]
        assert len(check["more"]) == line["units"] <= 5
        more = [tuple(unit) for unit in check["more"]]
        assert all(len(set(unit)) == 9 and set(unit) <= set(range(81)) for unit in more)
        assert len(set(more)) == len(more) and checks.setdefault(log["layout"], check) == check
        assert scripts["fit"].shared(layout, more) == line["shared"]
        # No two units of a layout share more cells than a unit more does with another.
        units = units_of_log(scripts, log)
        assert len(units) == 27 + line["units"]
        assert max(len(cells) for cells in close_pairs(units, 1).values()) == line["shared"]
    assert {by_name[layout]["shared"] for layout in BOTH.values()} == {6}
    assert {by_name[layout]["shared"] for layout in ALONE.values()} == {7}
    # With no pool the lesson of the chain `conflict` has more causes than places.
    none = read_run("full_2_30_pool0")
    (line,) = none["chains"]["conflict"]
    assert none["pool"] == 0 and none["check"]["sets"] == 369
    assert line["exact"] is False and line["trainings"] == 0 and line["tried"] == []
    assert line["failed"] == "There are more causes than places for inner neurons."
    assert line["places"] == {"empty_cell+no_place": 324}
    # `conflict` and `naked` are solved in each run that trains them, with their first
    # training but for one chain: two trainings of it stop in their first part.
    stop = {"stopped": "the search", "fits": False}
    for name, layout in (BRIEF | BOTH).items():
        log = read_run(name)
        causes = 324 + 9 * by_name[layout]["units"]
        for chain in ("conflict", "naked"):
            (line,) = log["chains"][chain]
            solved(line, causes)
            assert line["reference_rule"] is True and line["known"] is True
            first = (name, chain) != ("full_2_30_conflict", "naked")
            assert line["tried"][:-1] == ([] if first else [stop, stop])
        (line,) = log["chains"]["conflict"]
        assert line["in_use"] == {"empty_cell+no_place": causes}
        assert line["places"] == {"empty_cell+no_place": 369}
    # `writes` is solved for the layouts with 6 shared cells, with one training, and the
    # learned models run as the model of the check. It is not solved for those with 7.
    for name, layout in BOTH.items():
        log = read_run(name)
        (line,) = log["chains"]["writes"]
        solved(line, 324 + 9 * by_name[layout]["units"])
        assert line["trainings"] == 1 and line["reference_rule"] is True
        assert line["known"] is True
        assert line["rules_rule"] is False and line["boxes_rule"] is False
        assert line["in_use"] == {WRITES_GROUP: 81 * (27 + by_name[layout]["units"])}
        assert line["places"] == {WRITES_GROUP: 2592}
        as_the_best(log)
        # The model before a training solves no puzzle with one answer, and the model with
        # the rules of the layout alone solves each with more guesses.
        models = log["models"]
        (boxes,), (rules,), (best,) = (models[key] for key in ("boxes", "rules", "reference"))
        for model in (boxes, rules, best):
            assert [one["kind"] for one in model["sets"]] == list(SET_NAMES)
        assert boxes["sets"][0]["right"] == 0
        assert [one["right"] for one in rules["sets"]] == [2000, 2000]
        assert rules["sets"][0]["guesses"] > 2 * best["sets"][0]["guesses"]
        # Each puzzle of the runs is another puzzle, and none is a puzzle of the lesson.
        (repeats,) = log["repeats"]
        assert [one["kind"] for one in repeats["quiz"]] == list(SET_NAMES)
        for one in repeats["quiz"]:
            assert one["puzzles"] == one["different"] == one["new"] == 2000
        told = repeats["lesson"]
        assert told["test"] == told["test_new"] == told["test_answers_new"] == 400
    for name in ALONE:
        (line,) = read_run(name)["chains"]["writes"]
        assert line["exact"] is False and line["trainings"] == 1 and line["known"] is True
        assert len(line["tried"]) == 1 and line["tried"][0]["fits"] is False


def looked(scripts, name):
    """Return what the notes of a run of the full size say about its training of the chain
    `writes`: the training, its line `kinds`, the units of the layout, the pairs of units
    with 7 common cells, and the rule neurons that are missing for each of these pairs."""
    log = read_run(name)
    units = units_of_log(scripts, log)
    (training,) = [one for one in read_notes(name) if one["chain"] == "writes"]
    kinds = training["kinds"]
    assert kinds["of"] == 81 * len(units) == kinds["found"] + len(kinds["missing"])
    assert kinds["in_use"] == kinds["found"] + kinds["twice"] + kinds["other"]
    pairs = close_pairs(units, 7)
    by_pair = {
        pair: [place for place in kinds["missing"] if place[0] in pair and place[1] in cells]
        for pair, cells in pairs.items()
    }
    return {"log": log, "training": training, "kinds": kinds, "units": units, "pairs": pairs,
            "by_pair": by_pair}


def first_at(training, part, step):
    """Return the wrong examples of the first line of a part of a training, which has the
    step `step`. A line counts the weights before the step of its number: the first line
    of the calm part counts the weights at the end of the growth, and the first line of
    the pull to whole numbers those at its start, which `kinds_of` reads."""
    first = [state for state in training["states"] if state["part"] == part][0]
    assert first["step"] == step
    return first["mistakes"]


def missing_of(seen):
    """Return the pairs of a unit and a cell with a missing rule neuron, after a check that
    each of them misses the rule neuron of each of the 9 digits, once."""
    missing = sorted(tuple(place) for place in seen["kinds"]["missing"])
    places = sorted({(unit, cell) for unit, cell, _ in missing})
    assert missing == [(unit, cell, digit) for unit, cell in places for digit in range(9)]
    return places


def test_the_notes_of_the_trainings_of_the_full_size(scripts):
    """The notes of the four runs of the full size that train `writes`: the lines of a
    training, the rule neurons before the whole numbers, and where they are missing."""
    for name in (*BOTH, *ALONE):
        trainings = read_notes(name)
        log = read_run(name)
        # A training of each chain of the run, in its order, and the facts of the log.
        assert [one["chain"] for one in trainings] == list(log["chains"])
        for one in trainings:
            (line,) = log["chains"][one["chain"]]
            fact = one["fact"]
            assert (fact["exact"], fact["seconds"]) == (line["exact"], line["seconds"])
            # A line of the log has the trainings of the facts, without their seeds.
            tries = [{key: tried[key] for key in tried if key != "seed"} for tried in fact["tried"]]
            assert tries == line["tried"]
            assert [tried["seed"] for tried in fact["tried"]] == [
                1000 * number for number in range(len(tries))
            ]
            steps = [state["step"] for state in one["states"]]
            assert steps == sorted(steps) and steps[0] == 250
            assert ("kinds" in one) is (one["chain"] == "writes")
    for name in BOTH:
        seen = looked(scripts, name)
        kinds, training = seen["kinds"], seen["training"]
        # Each rule neuron of each unit is there before the pull, and no pair of units
        # shares 7 cells. The whole numbers of each table give each example.
        assert kinds["missing"] == [] and kinds["twice"] == 0 and not seen["pairs"]
        (line,) = seen["log"]["chains"]["writes"]
        assert kinds["found"] == kinds["of"] == sum(line["in_use"].values())
        rounds = [state for state in training["states"] if state["part"] == "round"]
        assert [state["weights"] for state in rounds] == [["hidden"], ["writes"]]
        assert all(state["mistakes"] == 0 for state in rounds)
        assert first_at(training, "calm", 30_000) == first_at(training, "harden", 32_000) == 0
    for name in ALONE:
        seen = looked(scripts, name)
        kinds, training = seen["kinds"], seen["training"]
        # Rule neurons are missing, and each one is that of a cell that its unit shares
        # with the other unit of a pair with 7 common cells.
        assert kinds["missing"] and seen["pairs"]
        inside = sorted(tuple(place) for found in seen["by_pair"].values() for place in found)
        assert inside == sorted(tuple(place) for place in kinds["missing"])
        assert len(missing_of(seen)) * 9 == len(inside)
        (first,) = [state for state in training["states"] if state["part"] == "round"][:1]
        assert first["weights"] == ["hidden"] and first["mistakes"] > 50_000
        # At the start of the pull the chain is right for all but a few examples.
        assert first_at(training, "harden", 32_000) < 1000


def test_the_text_of_the_pool_and_the_logs(scripts):
    """Each number of the text of the experiment that comes from a log or from the notes,
    and each line of its tables."""
    text = (FOLDER / "README.md").read_text()
    rows, flat = text.splitlines(), " ".join(text.split())
    main = " ".join((REPO_DIR / "README.md").read_text().split())

    def said(sentence, where=flat):
        assert " ".join(sentence.split()) in where, sentence

    # Section 5, the count: the lines of its table, and the classes of the lines of a log.
    head, small_rows, small = read_fit("fit_small")
    assert head == "small size: each layout of 4 regions, with each of its answers, pool 4"
    head, full_rows, full = read_fit("fit_full")
    assert head == "full size: 150 seeds, trades 4,6,8,10,14,20,30, 120 answers, limit 2000, pool 5"
    assert [cells_of(row) for row in table_after(rows, "## 5. How many layouts fit")] == [
        ["No answer", str(small["no_answer"]), "0"],
        ["The sets of the rules and no more", str(small["rules"]), str(full["rules"])],
        ["More units, no more than the pool has (4, 5)", str(small["fits"]), str(full["fits"])],
        [
            "More units than the pool has",
            str(small["units"] - small["fits"]),
            str(full["units"] - full["fits"]),
        ],
        ["A set of more than one digit", str(small["mixed"]), str(full["mixed"])],
        ["More sets than the limit of the search (2,000)", str(small["over"]), str(full["over"])],
    ]
    names = ("no_answer", "rules", "units", "mixed", "over")
    assert sum(small[name] for name in names) == small["layouts"] == 117
    assert sum(full[name] for name in names[1:]) == full["layouts"] == 1050
    assert "no_answer" not in full and "partial" not in small | full
    # A log has a line for each layout with the sets of its rules or with whole units.
    for lines, totals, pool in ((small_rows, small, 4), (full_rows, full, 5)):
        units = [line for line in lines if line["class"] == "units"]
        assert len(units) == totals["units"]
        assert len(lines) - len(units) == totals["rules"]
        assert all(line["units"] == 0 for line in lines if line["class"] == "rules")
        fits = [line for line in units if line["units"] <= pool]
        assert len(fits) == totals["fits"]
        count = collections.Counter(line["units"] for line in units)
        assert totals["units_by_number"] == {"0": 0} | {
            str(number): count[number] for number in sorted(count)
        }
        count = collections.Counter(line["shared"] for line in fits)
        assert totals["fits_by_shared"] == {str(number): count[number] for number in sorted(count)}
    # Each line of the count of the full size is another layout of the 150 walks, a line has
    # 9 sets for each unit more, and the layouts with a set of more than one digit are as
    # many as the totals say.
    names = [(line["seed"], line["trades"]) for line in full_rows]
    assert len(set(names)) == len(names) == full["rules"] + full["units"]
    assert {seed for seed, _ in names} <= set(range(150))
    assert {trades for _, trades in names} <= {4, 6, 8, 10, 14, 20, 30}
    assert all(line["sets"] == 324 + 9 * line["units"] for line in full_rows)
    assert len({line["layout"] for line in small_rows}) == len(small_rows)
    assert sum(full["mixed_by_sets"].values()) == full["mixed"]
    assert sum(small["mixed_by_sets"].values()) == small["mixed"]
    # The count of the fourth task has the same draws: as many layouts for each number of
    # sets, and the number of the layouts that got 480 answers.
    lines = (FOLDER.parent / "other_regions" / "logs" / "layouts_full.log").read_text()
    (other,) = [line for line in lines.splitlines() if line.startswith("totals ")]
    other = json.loads(other[len("totals ") :])
    by_sets = collections.Counter(line["sets"] for line in full_rows if line["class"] == "units")
    by_sets.update({int(key): value for key, value in full["mixed_by_sets"].items()})
    assert {key: value for key, value in other["other"].items() if key != "over"} == {
        str(key): by_sets[key] for key in sorted(by_sets)
    }
    assert other["other"]["over"] == full["over"]
    assert (other["layouts"], other["rules"]) == (full["layouts"], full["rules"])
    # That log names the layouts with the sets of their rules and no more: the same ones.
    named = [json.loads(line) for line in lines.splitlines() if line.startswith("{")]
    assert sorted((line["seed"], line["trades"]) for line in named) == sorted(
        (line["seed"], line["trades"]) for line in full_rows if line["class"] == "rules"
    )
    assert all(line["sets"] == 324 and line["answers"] == 120 for line in named)
    said(
        "If the 120 answers leave a candidate out, the count draws 480: the log of the same "
        f"draws in `experiments/other_regions` says that this is so for {other['again']} "
        "layouts (`again`)."
    )
    assert other["again"] == 2
    assert [line["layout"] for line in small_rows if line["class"] == "rules"] == [0, 49, 116]
    assert [line["layout"] for line in small_rows if line["class"] == "units"] == sorted(SIX)
    assert small["mixed_by_sets"] == {"78": 12, "124": 40, "200": 2, "228": 18}
    with_pool = full["rules"] + full["fits"]
    by_number = {int(key): value for key, value in full["units_by_number"].items() if value}
    with_nine = sum(value for key, value in by_number.items() if key <= 9)
    assert (full["rules"], full["fits"], with_pool) == (3, 99, 102)
    assert min(by_number) == 1 and max(by_number) == 24
    said(
        f"With the pool of 5 units, {with_pool} fit: these {full['rules']} and {full['fits']} "
        "whose answers give 1 to 5 units more."
    )
    said(
        f"{full['units'] - full['fits']} give 6 to 24 units more: a larger pool would have "
        f"places for them, and a pool of 9 for {with_nine - full['fits']} of them."
    )
    said(
        f"The number of the units more is, for the {full['units']} layouts: "
        + ", ".join(f"{key}: {value}" for key, value in sorted(by_number.items()))
        + "."
    )
    sets = sorted(int(key) for key in full["mixed_by_sets"])
    assert sets[:2] == [376, 888] and full["mixed_by_sets"]["376"] == 1
    said(
        f"At the full size, {full['mixed'] - 1} of the {full['mixed']} layouts of the count with "
        "such sets gave 888 sets or more, against the 324 of the rules, and 1 gave 376."
    )
    # The layout with 376 sets has no two cells with the same digit in each answer: they
    # would give 510 sets. So it has 5 units more at most.
    assert 376 < 324 + 2**9 - 2 <= 888 and (376 - 324) // 9 == 5
    said(
        "Two such cells give 510 sets, one for each way to split the 9 digits between them. "
        "The layout with 376 sets has fewer than the 324 of its rules and 510 more."
    )
    said(f"The other {full['mixed'] - 1} have 888 sets or more, which says nothing either way.")
    said(
        f"So the {with_pool} layouts that fit are a floor, and each other class is what 120 "
        "answers show."
    )
    said(f"{full['mixed']} layouts of the full size, two of three, give a set of more than one")
    assert 0.66 < full["mixed"] / full["layouts"] < 0.67
    said(
        f"but {full['mixed'] - 1} of these layouts give 888 sets or more, and its places with "
        "the pool are 369."
    )
    said(f"{full['over']} layouts more gave over 2,000 sets, which is where the search stops")
    said(
        "3 layouts give the sets of their rules: the boxes of Sudoku, the four rows and the "
        f"four columns. {small['fits']} give 2 units more, as the example of section 2."
    )
    by_shared = {int(key): value for key, value in full["fits_by_shared"].items()}
    assert sorted(by_shared) == [5, 6, 7]
    said(
        f"Of the {full['fits']} layouts of the full size that the pool of 5 adds, {by_shared[7]} "
        f"have a unit more that shares 7 cells with another unit. For {by_shared[6]} the "
        f"largest such number is 6, and for {by_shared[5]} it is 5."
    )
    # The layouts of the runs: the first lines of the count that fit the pool with units
    # more. Two of them are among the layouts with 7 shared cells.
    chosen = [
        f"{line['seed']}:{line['trades']}"
        for line in full_rows
        if line["class"] == "units" and line["units"] <= 5
    ][:4]
    assert sorted(chosen) == sorted({*BOTH.values(), *ALONE.values()})
    said(
        f"**The 4 layouts of the runs** are {', '.join(chosen[:-1])} and {chosen[-1]}: the "
        "first 4 lines of the count whose answers give 1 to 5 units more."
    )
    said("The 4 layouts are the first of the count that fit the pool with units more.")
    said(
        f"The runs do not say how many of the {by_shared[7]} a training solves: {len(ALONE)} "
        "of them have a run, with one training each, and neither is solved."
    )

    # The four rows as regions have the most answers: each way to fill the grid with each
    # digit once in each row and column. No layout of the 10 has more sets than the model with
    # no pool has places, and the layout with sets of more than one digit has.
    assert read_run("small_0")["check"]["answers"] == 576
    said("A layout of 4 by 4 cells has 576 answers at most.")
    assert all(
        read_run(f"small_{layout}")["check"]["sets"] <= 64
        for layout in (*SIX, 0, 116, "task", "boxes")
    )
    assert read_run("small_1")["chains"]["conflict"][0]["in_use"] == {"empty_cell+no_place": 78}
    used = [line["in_use"] for line in read_run("small_1")["chains"]["conflict"]]
    assert used == [{"empty_cell+no_place": 78}] * 2
    said("None of these 10 layouts needs a place of the pool")
    said(
        "None of the 10 layouts whose chains are all solved needs a place of the pool: the "
        "trainings there that use places of the pool are the two of `conflict`, one for each "
        "seed, for the layout with sets of more than one digit."
    )
    # The puzzles of the runs and the answers of the checks of the small size that are new.
    repeats = [
        one
        for layout in (*SIX, 0, 116, "task", "boxes")
        for one in read_run(f"small_{layout}")["repeats"]
    ]
    quizzes = [quiz for one in repeats for quiz in one["quiz"]]
    assert len(repeats) == 20 and all(quiz["puzzles"] == 2000 for quiz in quizzes)
    new, apart = ([quiz[key] for quiz in quizzes] for key in ("new", "different"))
    said(
        f"Of the 2,000 puzzles of a set, {min(new):,} to {max(new):,} are no puzzles of the "
        f"lesson (`new` in a log), and {min(apart):,} to {max(apart):,} are different puzzles "
        "(`different`)."
    )
    fresh = [one["lesson"]["test_answers_new"] for one in repeats]
    said(
        "so the answers of its check are answers of its lesson, but for "
        f"{min(fresh)} to {max(fresh)} of them (`test_answers_new`)."
    )
    # Section 6, the small size: a line of the table for each of 10 logs.
    labels = {
        **{layout: f"layout {layout}" for layout in SIX},
        0: "the four rows", 116: "the four columns",
        "task": "the fourth task", "boxes": "the boxes of Sudoku",
    }
    table = [cells_of(row) for row in table_after(rows, "## 6. The trainings of the small size")]
    assert len(table) == len(labels)
    totals = collections.Counter()
    for cells, (layout, label) in zip(table, labels.items(), strict=True):
        log = read_run(f"small_{layout}")
        check, chains = log["check"], [line for lines in log["chains"].values() for line in lines]
        gives = f"{check['sets']} sets, {check['named']} of the rules"
        gives += f", {len(check['more'])} units more" if check["more"] else ""
        runs = [one for line in log["models"]["learned"] for one in line["sets"]]
        assert cells == [
            f"`small_{layout}`", label, gives, str(check["sets"]),
            f"{sum(line['exact'] for line in chains)} of {len(chains)}",
            str(sum(line["trainings"] for line in chains)),
            in_use(log["chains"]["conflict"], "conflict"),
            in_use(log["chains"]["writes"], "writes"),
            f"{sum(line['reference_rule'] for line in chains)} of {len(chains)}",
            f"{sum(one['same_run'] for one in runs):,} of {sum(one['puzzles'] for one in runs):,}",
        ]
        assert len(chains) == 6 and {line["causes"] for line in chains} == {check["sets"]}
        kind = "six" if layout in SIX else "four"
        totals[kind, "chains"] += len(chains)
        totals[kind, "trainings"] += sum(line["trainings"] for line in chains)
        totals[kind, "runs"] += sum(one["same_run"] for one in runs)
    assert (totals["six", "chains"], totals["four", "chains"]) == (36, 24)
    assert (totals["six", "runs"], totals["four", "runs"]) == (48_000, 32_000)
    said(f"Each of the 36 chains is solved, with {totals['six', 'trainings']} trainings.")
    said(
        "A training of `conflict` uses 64 of the 80 places and a training of `writes` 192 of "
        "the 256."
    )
    said("Each of the 48,000 runs of the learned models ends as the run of the model of the check.")
    before = [
        sum(one["right"] for line in read_run(f"small_{layout}")["models"]["boxes"]
            for one in line["sets"])
        for layout in (9, 105)
    ]
    said(
        f"the model before a training gives a right grid for {before[0]:,} and {before[1]:,} of "
        "their 8,000 puzzles, and the learned models for 8,000 each."
    )
    said(
        "a training of `conflict` uses 48 of the 80 places, and one of `writes` 128 of 256. "
        "Each of the 16,000 runs ends as the run of the model of the check."
    )
    said(
        "and 16 of the 80 places of `conflict` and 64 of the 256 of `writes` stay with no weight."
    )
    chains = sum(totals[kind, "chains"] for kind in ("six", "four"))
    runs = sum(totals[kind, "runs"] for kind in ("six", "four"))
    said(
        f"**The small size, 4 by 4 cells: {chains} of {chains} chains are solved** for 10 layouts "
        f"and 2 seeds, and each of {runs:,} runs ends as the run of the model of the check."
    )
    # The three more runs of layout 9 and of the four rows, and the mixed layout.
    half = [line for lines in read_run("small_9_spare2")["chains"].values() for line in lines]
    said(
        "With 2 (`small_9_spare2`), each of the 6 chains of layout 9 is solved, with "
        f"{sum(line['trainings'] for line in half)} trainings, and each has the rule of the "
        "model of the check."
    )
    none = [
        line
        for name in ("small_9_pool0", "small_0_pool0")
        for lines in read_run(name)["chains"].values()
        for line in lines
    ]
    assert len(none) == 12 == sum(line["exact"] for line in none)
    said(
        f"12 of 12 chains are solved, with {sum(line['trainings'] for line in none)} trainings, "
        "and `conflict` uses 64 of 64 places and 48 of 64."
    )
    # What the script does not handle, and the run of the logs that meets it.
    missed = [line for line in none if not line["known"]]
    assert len(missed) == 6 and {line["causes"] for line in missed} == {64}
    assert read_run("small_9_pool0")["check"]["sets"] == 64
    said(
        "The run `small_9_pool0` meets this: each of its 6 lines says `known: false` for the "
        "64 sets of the check."
    )
    said("with 78 sets). The chain `conflict` is solved for both seeds, with one training each")
    said("and uses 78 of the 80 places")
    said("each of its 8 trainings for a seed stops in its first part")

    # Section 7, the full size: a line of the table for each run with the pool.
    by_name = {f"{row['seed']}:{row['trades']}": row for row in full_rows}
    table = [cells_of(row) for row in table_after(rows, "## 7. The trainings of the full size")]
    order = {**BRIEF, **BOTH, **ALONE}
    assert len(table) == len(order) == 7
    for cells, (name, layout) in zip(table, order.items(), strict=True):
        log = read_run(name)
        chains = [line for lines in log["chains"].values() for line in lines]
        runs = [one for line in log["models"].get("learned", []) for one in line["sets"]]
        ran = f"{sum(one['same_run'] for one in runs):,} of {sum(one['puzzles'] for one in runs):,}"
        assert cells == [
            f"`{name}`", layout, str(by_name[layout]["units"]), str(by_name[layout]["shared"]),
            ", ".join(f"`{chain}`" for chain in log["chains"]),
            f"{sum(line['exact'] for line in chains)} of {len(chains)}",
            str(sum(line["trainings"] for line in chains)),
            in_use(log["chains"]["conflict"], "conflict") if "conflict" in log["chains"] else "",
            in_use(log["chains"]["writes"], "writes") if name in BOTH else "",
            f"{sum(bool(line.get('reference_rule')) for line in chains)} of {len(chains)}",
            ran if runs else "no run",
        ]
    with_both = set(BRIEF.values()) | set(BOTH.values())
    assert with_both == set(BOTH.values()) | set(ALONE.values()) and len(with_both) == 4
    said(
        f"With the pool, both chains are solved in each of the {len(BRIEF) + len(BOTH)} runs "
        f"that train them, for {len(with_both)} layouts"
    )
    full_use = [
        layout
        for name, layout in (BRIEF | BOTH).items()
        if read_run(name)["chains"]["conflict"][0]["in_use"] == {"empty_cell+no_place": 369}
    ]
    said(f"each of the 369 places for {' and '.join(sorted(set(full_use)))}.")
    said(
        "Each chain is solved with its first training, but for `naked` of 2:30: two trainings "
        "stop in their first part"
    )
    said(
        "The chains `conflict` and `naked` are solved for each of the "
        f"{len(with_both)} layouts."
    )
    layouts = " and ".join(BOTH.values()), " and ".join(ALONE.values())
    said(f"**`writes`.** Solved for {layouts[0]}, with one training each")
    said(f"Not solved for {layouts[1]}, with one training each")
    said(f"That is {len(BOTH)} and {len(ALONE)} layouts with one seed each, and no more.")
    said(
        f"**The trainings of the full size: all three chains for {len(BOTH)} of "
        f"{len(BOTH) + len(ALONE)} layouts,** with one seed each."
    )
    said(
        f"all three chains are solved for {len(BOTH)} of the {len(BOTH) + len(ALONE)} layouts "
        f"of the full size that have a run of `writes`. {by_shared[7]} of the {full['fits']} "
        f"layouts that the pool adds have a pair of units as the {len(ALONE)} that are not "
        "solved."
    )
    said(
        f"by the count, {with_pool} or more of the {full['layouts']:,} have the places. The "
        "layouts of the runs are the first 4 of these with units more"
    )
    # The guesses of the model of the check and of the model with the rules alone, for a
    # puzzle with one answer.
    guesses = []
    for name, layout in BOTH.items():
        models = read_run(name)["models"]
        (best,), (rules,), (boxes,) = (models[key] for key in ("reference", "rules", "boxes"))
        assert [one["kind"] for one in best["sets"]] == list(SET_NAMES)
        guesses.append((best["sets"][0]["guesses"], rules["sets"][0]["guesses"], layout))
        assert boxes["sets"][0]["right"] == 0
    said(
        "As a mean of the 2,000 puzzles with one answer, the model of the check makes "
        + ", and ".join(
            f"{mine:,.2f} against {other:,.2f} guesses for {layout}"
            for mine, other, layout in guesses
        )
        + "."
    )
    said(
        "gives a right grid for none of the 2,000 puzzles with one answer of "
        + " and of ".join(layout for _, _, layout in guesses)
        + "."
    )
    said(
        f"For the 2,000 puzzles of {guesses[0][2]} with one answer it makes a mean of "
        f"{guesses[0][0]:,.2f} guesses, and the hand-written model with the rules of the layout "
        f"alone a mean of {guesses[0][1]:,.2f}."
    )

    # Section 8, the notes: a line of the table for each training of `writes`.
    title = "## 8. Why the chain `writes` is not solved for " + layouts[1]
    table = [cells_of(row) for row in table_after(rows, title)]
    assert len(table) == 4
    for cells, (name, layout) in zip(table, {**BOTH, **ALONE}.items(), strict=True):
        seen = looked(scripts, name)
        kinds, training = seen["kinds"], seen["training"]
        hidden = [state for state in training["states"] if state["part"] == "round"][0]
        assert hidden["weights"] == ["hidden"]
        assert cells == [
            f"`{name}`", layout, str(len(seen["units"])), str(by_name[layout]["shared"]),
            f"{first_at(training, 'calm', 30_000):,}",
            f"{first_at(training, 'harden', 32_000):,}",
            f"{kinds['found']:,} of {kinds['of']:,}", f"{kinds['other']:,}",
            f"{hidden['mistakes']:,}",
        ]
    for name, layout in ALONE.items():
        seen = looked(scripts, name)
        missing, places = seen["kinds"]["missing"], missing_of(seen)
        with_missing = sum(bool(found) for found in seen["by_pair"].values())
        said(
            f"**{layout}.** {len(missing):,} of the {seen['kinds']['of']:,} rule neurons are "
            f"missing: those of {len(places)} pairs of a unit and a cell, for each of the 9 "
            "digits."
        )
        said(
            f"The layout has {len(seen['pairs'])} pairs of units that share 7 cells, and each "
            "missing rule neuron is that of a cell that its unit shares with the other unit of "
            f"such a pair. Rule neurons are missing for {with_missing} of the "
            f"{len(seen['pairs'])} pairs."
        )
        # The wrong examples before and after the whole numbers.
        training = seen["training"]
        rounds = [state for state in training["states"] if state["part"] == "round"]
        assert [state["weights"] for state in rounds] == [["hidden"], ["writes"]]
        start = first_at(training, "harden", 32_000)
        assert start > 0
        said(
            f"At the start of the pull, the chain gets {start:,} of the 900,000 examples "
            f"wrong. With the whole numbers of `hidden` it gets {rounds[0]['mistakes']:,} "
            f"wrong, and with those of `writes` {rounds[1]['mistakes']:,}: the training ends "
            "there."
        )
        # A shared cell of a pair misses its rule neuron for both units or for one of them.
        sides = collections.defaultdict(set)
        for pair, found in seen["by_pair"].items():
            for unit, cell, _ in found:
                sides[pair, cell].add(unit)
        both = sum(len(units) == 2 for units in sides.values())
        assert both + len(sides) == len(places) and 0 < both < len(sides)
        said(
            f"Of the {len(sides)} shared cells with a missing rule neuron, {both} miss it for "
            f"both units of the pair and {len(sides) - both} for one unit only."
        )
    # Two other readings: the number of the units more, and a pool with no place left.
    assert by_name["5:30"]["units"] == by_name["2:30"]["units"] == 5
    assert read_run("full_5_30")["chains"]["writes"][0]["in_use"] == {WRITES_GROUP: 2592}
    assert by_name["4:4"]["units"] == 4 and 2592 - 81 * (27 + 4) == 81
    said(
        "5:30 has 5 units more, as 2:30 has, and its training has a rule neuron in each of the "
        "2,592 places: it is solved. 4:4 has 4 units more, so its rules leave 81 places of the "
        "pool with no work: it is not solved."
    )
    said(
        f"the evidence is {len(BOTH)} layouts on the one side and {len(ALONE)} on the other, "
        "with one training each."
    )
    said(
        "That the shared cells are the reason is a guess: no change of the training tested it. "
        f"{by_shared[7]} of the {full['fits']} layouts that the pool adds have such a pair."
    )
    # The other neurons in use: more for the trainings that are not solved.
    others = {name: looked(scripts, name)["kinds"]["other"] for name in (*BOTH, *ALONE)}
    assert max(others[name] for name in BOTH) < min(others[name] for name in ALONE)
    said("These trainings have more other neurons in use than the two that are solved.")
    said(
        f"**{len(BOTH) + len(ALONE)} layouts of {full['fits']}.** The other "
        f"{full['fits'] - len(BOTH) - len(ALONE)} layouts that the pool adds have no training."
    )
    said(
        f"{full['units'] - full['fits']} give more units than the pool has, and {full['over']} "
        "more sets than the search counts."
    )
    # The list of the runs of the text is that of the script.
    script = (FOLDER / "runs.sh").read_text()
    assert "```bash\n" + script[script.index("# The runs.\n") + 12 :] + "```" in text

    # The part of the main text.
    said(
        f"Of the {full['layouts']:,} random layouts of the count of the fourth task, "
        f"{full['rules']} have the places in the model with no pool, and {with_pool} in the "
        f"model with the pool. {full['mixed']} give a set of more than one digit",
        main,
    )
    said(
        "the chains `conflict` and `naked` are solved for each of the "
        f"{len(with_both)} layouts that have a run, and the chain `writes` for "
        f"{len(BOTH)} of {len(BOTH) + len(ALONE)}.",
        main,
    )
    said(
        f"the learned model makes a mean of {guesses[0][0]:,.2f} guesses, and the hand-written "
        f"model with the rules of the layout alone {guesses[0][1]:,.2f}",
        main,
    )
    said(f"it can leave out a layout that fits: {with_pool} is a floor.", main)
    said(
        f"{by_shared[7]} of the {full['fits']} layouts that the pool adds have such a pair.",
        main,
    )
    said("`experiments/spare_places/README.md` has the runs.", main)
    said("Six tests read the logs, the notes or the text of `experiments/spare_places/`.", main)


def test_what_the_text_of_the_pool_says_about_the_code(scripts, model, pooled):
    """The numbers of the text that come from the code: the places of the models, the
    sizes of the pool, the neurons of a training, and the shares of the look at the
    weights."""
    pool = scripts["pool"]
    text = (FOLDER / "README.md").read_text()
    rows, flat = text.splitlines(), " ".join(text.split())
    assert pool.POOL == {"small": 4, "full": 5} and pool.SPARE == {"small": 4, "full": 4}
    full = shared.Sizes(3, **shared.BASE)
    models = [model, pooled]
    models += [
        shared.build(full.rows, full.columns, full.variables, full.clauses, full.order, pool=count)
        for count in (0, pool.POOL["full"])
    ]

    def places(one, names):
        return sum(one.groups[f"sudoku.{name}"].size for name in names)

    hidden = ("hidden_row", "hidden_column", "hidden_box")
    table = [cells_of(row) for row in table_after(rows, "## 3. The pool in the model")]
    assert table == [
        ["`empty_cell` and `no_place`", "`conflict`"]
        + [f"{places(one, ('empty_cell', 'no_place')):,}" for one in models],
        ["`hidden_row`, `hidden_column`, `hidden_box`", "`writes`"]
        + [f"{places(one, hidden):,}" for one in models],
    ]
    assert table[0][2:] == ["64", "80", "324", "369"]
    assert table[1][2:] == ["192", "256", "2,187", "2,592"]
    # The neurons of the pool of the full size, and the inner neurons of a training.
    more = models[3].count - models[2].count
    assert more == 5 * 9 + 5 * 81 == 450
    assert f"{more} neurons more at the full size with a pool of 5" in flat
    assert (
        f"{more} neurons at the full size of 9 by 9 cells, which read no neuron and which no "
        "neuron reads" in flat
    )
    assert "has the gate that each neuron of Sudoku has, from the start neuron of the task" in flat
    start = pool.SPARE["full"] * places(models[3], hidden)
    assert f"starts with {start:,} inner neurons, 4 for each of the 2,592 places" in flat
    # The lessons: the states of a size, the puzzles, the check, and the tries.
    small, large = inner.SMALL_TRAINING, inner.TRAINING
    assert small["random"] + small["few"] == 300_000 and large["random"] + large["few"] == 900_000
    assert "and 300,000 states with the targets that the causes give" in flat
    assert "A lesson of the full size has 900,000 examples." in flat
    assert {chain.tries for chain in scripts["train"].CHAINS.values()} == {None}
    assert inner.SHARED["tries"] == 8
    assert "runs again with another seed, up to 8 times" in flat
    # A wrong example of the notes, and the answers of the count: the first answers of a
    # lesson of the seed 0.
    assert inner.FAR == 0.3 and "a sum that is more than 0.3 away from its target" in flat
    regions = scripts["regions"]
    assert np.array_equal(regions.grids(TWO_ROWS, 6, 0), regions.puzzles(TWO_ROWS, 12, 0)[1][:6])
    assert "reads the first 120 answers of the lesson of the seed 0" in flat
    # The look at the weights.
    assert pool.SHARE == 0.3
    assert (
        "if each weight below 0 has 0.7 of the size of the weight above 0 or more, and each "
        "other weight is under 0.3 of it" in flat
    )
    # The limit of the search of the count.
    assert pool.LIMIT == 2000
    # The examples of section 2 are the layouts 9 and 1 of the small size, with their units.
    assert pool.layout_of("small", "9") == TWO_ROWS and pool.layout_of("small", "1") == MIXED
    assert "(0, 1, 12, 13), hold each digit once" in flat and "The cells (2, 3, 14, 15)" in flat
