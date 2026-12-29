"""Tests of the draw of layouts of `experiments/shared_cells` (`draw.py`): layouts of the
full size for trainings whose layout was not chosen by hand, and the runs of the draw of 12
layouts with the repair of the chain `writes` and without it."""

import collections
import importlib
import json
import math
import sys

import numpy as np
import pytest
from test_shared_cells import WRITES_GROUP, chain_of, lines_of_the_runs, looks_of, recount, run
from test_spare_places import CARD, SET_NAMES, START, as_the_best, close_pairs, read_fit, solved
from test_spare_places import read_run as read_pool_run

from bdh_sudoku.backtracking import inner, shared
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "shared_cells"
POOL = REPO_DIR / "experiments" / "spare_places"
OTHER = REPO_DIR / "experiments" / "other_regions"
SCRIPTS = ("regions", "layouts", "train", "pool", "fit", "cells", "draw")
# The 12 layouts of the draw with the seed 0, in its order: the name, the number of the
# units that the answers give more, and the largest number of cells that one of these
# units has in common with another unit.
DRAWN = (
    ("57:8", 4, 7), ("133:20", 5, 7), ("14:6", 4, 7), ("29:8", 5, 7), ("75:30", 5, 6),
    ("38:10", 2, 7), ("146:20", 2, 6), ("57:4", 4, 7), ("73:30", 4, 6), ("48:20", 3, 6),
    ("30:30", 4, 6), ("146:30", 5, 7),
)  # fmt: skip
MORE_UNITS = {name: units for name, units, _ in DRAWN}
FILES = {name: f"draw_{name.replace(':', '_')}" for name, _, _ in DRAWN}
# The arguments of the two runs of each layout of the draw, in the order of `runs.sh`:
# first each run with the sites "units", then each run with the sites "digits".
UNITS = {
    f"{file}_units": (
        f"size=full layout={name} seeds=0 compare=2000 tries=writes:1 "
        f"notes=notes/{file}_units.txt sites=units"
    )
    for name, file in FILES.items()
}
DIGITS = {
    f"{file}_digits": (
        f"size=full layout={name} seeds=0 chains=writes tries=1 notes=notes/{file}_digits.txt"
    )
    for name, file in FILES.items()
}
RUNS = UNITS | DIGITS
# For each layout of the draw, its run with the sites "units": the trainings of the chains
# `conflict` and `naked`, and for each number of common cells of two units, the places
# with a neuron that the count takes for a neuron between two rules, and these neurons;
# and the wrong examples after the pull of the inner block of `writes` to whole numbers.
SOLVED = {
    "57:8": ((1, 1), {4: (9, 9)}, 0),
    "133:20": ((1, 2), {2: (9, 9), 3: (18, 9), 7: (9, 9)}, 0),
    "14:6": ((1, 1), {}, 0),
    "29:8": ((1, 3), {4: (9, 9)}, 0),
    "75:30": ((1, 1), {}, 0),
    "38:10": ((1, 1), {3: (18, 18)}, 0),
    "146:20": ((1, 1), {3: (9, 9)}, 0),
    "57:4": ((1, 2), {3: (18, 18)}, 0),
    "73:30": ((1, 1), {2: (9, 9)}, 0),
    "48:20": ((1, 1), {3: (18, 18), 4: (9, 9)}, 0),
    "30:30": ((1, 1), {}, 916),
    "146:30": ((1, 1), {3: (9, 9)}, 0),
}
# For each layout of the draw, its run with the sites "digits": if its training of `writes`
# is solved; for a solved one, if its rule is the rule of the model of the check, and for
# another, the block after whose whole numbers it stops; the rule neurons at the start of
# the pull; for each number of common cells of two units, the places with the rule neuron
# of one unit only, those with none, and those of the last with a neuron between the two
# rules; the examples that are wrong after the whole numbers of the inner block; and for a
# training that is not solved, the examples that are wrong where it stops.
WITHOUT = {
    "57:8": (True, False, 2493, {3: (18, 0, 0), 7: (0, 9, 9)}, 0, None),
    "133:20": (
        False, "writes", 2430,
        {2: (81, 0, 0), 3: (180, 0, 0), 4: (9, 0, 0), 5: (36, 0, 0), 6: (0, 9, 9), 7: (18, 63, 63)},
        473326, 689295,
    ),
    "14:6": (False, "writes", 2457, {2: (9, 0, 0), 3: (45, 0, 0), 7: (18, 18, 18)}, 67826, 608540),
    "29:8": (False, "writes", 2502, {2: (18, 0, 0), 3: (72, 0, 0), 7: (0, 45, 45)}, 2245, 499691),
    "75:30": (True, True, 2592, {}, 6558, None),
    "38:10": (
        False, "writes", 2286, {2: (36, 0, 0), 3: (27, 0, 0), 4: (9, 0, 0), 7: (9, 27, 27)},
        48274, 472241,
    ),
    "146:20": (True, True, 2349, {}, 0, None),
    "57:4": (
        False, "hidden", 2430, {2: (18, 0, 0), 3: (63, 0, 0), 7: (9, 36, 36)}, 220060, 112484,
    ),
    "73:30": (True, True, 2511, {}, 0, None),
    "48:20": (True, True, 2430, {}, 0, None),
    "30:30": (
        False, "hidden", 2475, {2: (18, 0, 0), 4: (9, 0, 0), 5: (9, 9, 9), 6: (9, 0, 0)},
        300273, 162869,
    ),
    "146:30": (
        False, "writes", 2520, {2: (36, 0, 0), 5: (54, 0, 0), 7: (0, 36, 36)}, 153346, 473210,
    ),
}  # fmt: skip
# What the two trainings of `writes` of a layout have in common in their notes: the lesson
# with its check, and the settings of the training.
PAIRED = (
    "task", "chain", "inner", "taught", "spare", "method", "source", "answers", "cost", "steps",
    "examples", "sites", "places",
)  # fmt: skip
# The steps of the notes of the part more of a training, after a pull that leaves wrong
# examples: 5,000 steps, with a line of notes each 250 steps.
MORE_STEPS = list(range(37_000, 42_000, 250))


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


def name_of(one):
    return f"{one['seed']}:{one['trades']}"


def cut_of(regions):
    """The regions of a layout in an order of their own: two layouts with the same 9
    regions give the same, in whatever order their regions and their cells are."""
    return tuple(sorted(tuple(sorted(region)) for region in regions))


def test_the_layouts_that_fit_the_pool(scripts):
    """A layout fits the pool if each set that its answers give more is a unit (the class
    `units` of the count), and if these units are no more than the pool has places. A
    layout with no unit more has another class: it needs no pool."""
    draw = scripts["draw"]

    def line(seed, kind, units):
        fact = {"seed": seed, "trades": 4, "class": kind, "sets": 324 + 9 * units}
        return json.dumps(fact | {"units": units, "shared": 7 if units else 0})

    lines = [
        "$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python fit.py size=full workers=12",
        "full size: 150 seeds, trades 4, 120 answers, limit 2000, pool 5",
        line(1, "units", 1), line(2, "mixed", 0), line(3, "units", 6), line(4, "units", 5),
        line(5, "rules", 0), line(6, "over", 0), line(7, "units", 3),
        'totals {"layouts": 7}',
    ]  # fmt: skip
    assert [one["seed"] for one in draw.fitting(lines, 5)] == [1, 4, 7]
    assert [one["seed"] for one in draw.fitting(lines, 6)] == [1, 3, 4, 7]
    assert [one["seed"] for one in draw.fitting(lines, 2)] == [1]
    assert draw.fitting(lines, 0) == [] and draw.fitting(lines[:2], 5) == []
    assert draw.fitting(lines, 5)[0] == json.loads(lines[2])
    # The count of `../spare_places`: 99 of its 1,050 layouts fit the pool of 5 places, and
    # the trainings of that experiment had the first 4 in the order of the log.
    assert draw.LOG == POOL / "logs" / "fit_full.log"
    log = draw.LOG.read_text().splitlines()
    found = draw.fitting(log, scripts["pool"].POOL["full"])
    totals = json.loads(log[-1].removeprefix("totals "))
    assert len(found) == totals["fits"] == 99 and totals["layouts"] == 1050
    assert all(one["class"] == "units" and 1 <= one["units"] <= 5 for one in found)
    # 3 more layouts have no unit more: they need no pool, and the draw leaves them out.
    # The log has a line for these two classes. The count gives no place in the model to
    # each other layout: one with more units than the pool has places, with a set of more
    # than one digit, or with more sets than the limit of the search.
    classes = collections.Counter(
        json.loads(line)["class"] for line in log if line.startswith('{"seed"')
    )
    assert classes == {"units": 213, "rules": 3}
    assert {key: totals[key] for key in ("mixed", "over", "units", "rules")} == {
        "mixed": 699, "over": 135, "units": 213, "rules": 3,
    }  # fmt: skip
    assert 699 + 135 + 213 + 3 == 1050 and 1050 - 99 - 3 == 948 == 699 + 135 + (213 - 99)
    assert [name_of(one) for one in found[:4]] == draw.SKIP.split(",")
    assert draw.SKIP == "2:30,3:30,4:4,5:30"
    assert len({name_of(one) for one in found}) == 99


def test_a_draw_has_no_layout_twice(scripts):
    """A draw takes its layouts in the order of its random numbers, each layout once at
    most, none of the layouts that it leaves out, and each with the same chance."""
    draw = scripts["draw"]
    layouts = [{"seed": seed, "trades": 4, "units": 1, "shared": 2} for seed in range(20)]
    first = draw.drawn(layouts, 12, 0)
    seeds = [one["seed"] for one in first]
    assert len(seeds) == 12 == len(set(seeds)) and all(one in layouts for one in first)
    assert first == draw.drawn(layouts, 12, 0)
    assert seeds != sorted(seeds) and seeds != [one["seed"] for one in draw.drawn(layouts, 12, 1)]
    # A shorter draw is the start of a longer one, and a draw of each layout has each.
    assert draw.drawn(layouts, 5, 0) == first[:5]
    assert sorted(one["seed"] for one in draw.drawn(layouts, 20, 3)) == list(range(20))
    # The layouts that the draw leaves out.
    skip = [name_of(one) for one in first[:3]]
    rest = draw.drawn(layouts, 17, 0, skip)
    assert sorted(one["seed"] for one in rest) == sorted(set(range(20)) - set(seeds[:3]))
    with pytest.raises(ValueError, match="The draw has 17 layouts to choose from, and not 18"):
        draw.drawn(layouts, 18, 0, skip)
    with pytest.raises(ValueError, match="The draw has 20 layouts to choose from, and not 21"):
        draw.drawn(layouts, 21, 0)
    # A name that is no layout of the list leaves nothing out.
    assert draw.drawn(layouts, 12, 0, ["99:4", "0:6"]) == first
    # The same chance: 400 draws of 5 of the 20 have each layout about 100 times, and
    # each layout is the first of a draw about 20 times.
    draws = [draw.drawn(layouts, 5, seed) for seed in range(400)]
    counts = collections.Counter(one["seed"] for found in draws for one in found)
    assert sorted(counts) == list(range(20))
    assert 75 <= min(counts.values()) and max(counts.values()) <= 125
    firsts = collections.Counter(found[0]["seed"] for found in draws)
    assert sorted(firsts) == list(range(20))
    assert 8 <= min(firsts.values()) and max(firsts.values()) <= 35


def test_the_lines_of_the_script_of_the_draw(scripts, monkeypatch, capsys):
    """The script with no argument gives the 12 layouts of the runs: none is a layout of
    the trainings of `../spare_places`. Its first line has the numbers of the draw."""
    draw, pool = scripts["draw"], scripts["pool"]
    capsys.readouterr()
    # With no layout left out, the draw has each layout that fits the pool of the full size.
    other = run(draw, monkeypatch, capsys, "count=3", "seed=1", "skip=")
    lines = [json.loads(line) for line in other]
    assert lines[0] == {"fit": 99, "skipped": 0, "from": 99, "count": 3, "seed": 1}
    assert [line["layout"] for line in lines[1:]] == ["75:30", "12:30", "29:4"]
    lines = [json.loads(line) for line in run(draw, monkeypatch, capsys)]
    assert lines[0] == {"fit": 99, "skipped": 4, "from": 95, "count": 12, "seed": 0}
    assert lines[1:] == [
        {"layout": name, "units": units, "shared": shared} for name, units, shared in DRAWN
    ]
    assert all(list(line) == ["layout", "units", "shared"] for line in lines[1:])
    names = [name for name, _, _ in DRAWN]
    assert len(set(names)) == 12 and not set(names) & set(draw.SKIP.split(","))
    again = run(draw, monkeypatch, capsys, "count=12", "seed=0")
    assert lines == [json.loads(line) for line in again]
    # A layout of the draw is one of the count: the walk of its name gives 9 regions of
    # 9 cells.
    for name in names:
        regions = pool.layout_of("full", name)
        assert sorted(cell for region in regions for cell in region) == list(range(81))
        assert {len(region) for region in regions} == {9}
    # 7 of the 12 have two units with 7 common cells, as the two layouts that the repair
    # was written for, and 5 have 6 at most.
    assert collections.Counter(shared for _, _, shared in DRAWN) == {7: 7, 6: 5}
    # Other arguments.
    lines = run(draw, monkeypatch, capsys, "count=95", "skip=2:30,3:30,4:4,5:30")
    assert len(lines) == 96 and len(set(lines)) == 96
    for given, text in (
        (("nothing=1",), "The script has no argument `nothing`."),
        (("count=0",), "The argument `count` is 1 or more, and `seed` is 0 or more."),
        (("seed=-1",), "The argument `count` is 1 or more, and `seed` is 0 or more."),
        (("skip=1:1",), "The layout 1:1 is no layout that the pool adds."),
        (("count=96",), "The draw has 95 layouts to choose from, and not 96."),
        (("count=100", "skip="), "The draw has 99 layouts to choose from, and not 100."),
        # An argument of another form, a number that is none, and a layout that is twice
        # among those that the draw leaves out: the head of the draw would count it twice.
        (("count",), "The argument `count` is not of the form key=value."),
        (("count=3", "12"), "The argument `12` is not of the form key=value."),
        (("count=abc",), "The arguments `count` and `seed` are whole numbers."),
        (("seed=",), "The arguments `count` and `seed` are whole numbers."),
        (("count=1.5",), "The arguments `count` and `seed` are whole numbers."),
        (("count=--5",), "The arguments `count` and `seed` are whole numbers."),
        (("seed=+3",), "The arguments `count` and `seed` are whole numbers."),
        (("count=3", "count=4"), "The argument `count` is there twice."),
        (("skip=2:30,2:30",), "The layout 2:30 is twice in the argument `skip`."),
        (("count=98", "skip=2:30,2:30"), "The layout 2:30 is twice in the argument `skip`."),
    ):
        with pytest.raises(SystemExit) as stop:
            run(draw, monkeypatch, capsys, *given)
        assert str(stop.value) == text


def read_run(name):
    return read_pool_run(name, FOLDER, RUNS, "cells.py")


def test_the_logs_of_the_draw_are_the_runs_of_the_script(scripts):
    """The log of the draw and the logs of its 24 runs are the last runs of `runs.sh`, each
    with its whole command and in the order of the script, and each run has its notes.
    The layouts of the script are those of the log of the draw, in its order. The script
    takes away the file of notes of a run before the run, and no other file."""
    _, lines, draw = lines_of_the_runs()
    body = [line for line in lines[draw:] if line and not line.startswith("#")]
    names = " ".join(FILES)

    def loop(kind, given):
        command = f"./run.sh ${{name}}_{kind} cells.py size=full layout=$layout {given}"
        return [
            "for layout in $layouts; do", "name=draw_${layout/:/_}",
            f"rm -f notes/${{name}}_{kind}.txt", f"{command} $card", "done",
        ]

    units = "seeds=0 compare=2000 tries=writes:1 notes=notes/${name}_units.txt sites=units"
    digits = "seeds=0 chains=writes tries=1 notes=notes/${name}_digits.txt"
    assert body == [
        "./run.sh draw draw.py", f'layouts="{names}"', *loop("units", units),
        *loop("digits", digits),
    ]
    # The runs that the two loops make are the runs of the logs.
    made = [
        (f"{file}_{kind}", f"layout={name} {given}".replace("${name}", file))
        for kind, given in (("units", units), ("digits", digits))
        for name, file in FILES.items()
    ]
    assert made == [(name, given.removeprefix("size=full ")) for name, given in RUNS.items()]
    logs = {path.stem for path in (FOLDER / "logs").glob("draw*.log")}
    notes = {path.stem for path in (FOLDER / "notes").glob("draw*.txt")}
    assert logs == {"draw"} | set(RUNS) and notes == set(RUNS)
    # The log of the draw: the lines of the script with no argument.
    command, head, *drawn = (FOLDER / "logs" / "draw.log").read_text().splitlines()
    assert command == f"{START}draw.py "
    assert json.loads(head) == {"fit": 99, "skipped": 4, "from": 95, "count": 12, "seed": 0}
    assert [json.loads(line) for line in drawn] == [
        {"layout": name, "units": units, "shared": shared} for name, units, shared in DRAWN
    ]
    # The two runs of a layout have the same regions and the same count of 1,000 answers
    # for the model of the check (the line `check` of a log), and the units more of that
    # count are those of the line of the draw. `lesson_of` has the lessons of the two.
    for name, units, most in DRAWN:
        first, second = read_run(f"{FILES[name]}_units"), read_run(f"{FILES[name]}_digits")
        assert first["layout"] == second["layout"] == name
        assert first["regions"] == second["regions"] and first["check"] == second["check"]
        assert first["best"] == "reference" and len(first["check"]["more"]) == units
        every = scripts["pool"].units_of(
            [tuple(region) for region in first["regions"]],
            [tuple(unit) for unit in first["check"]["more"]],
        )
        assert len(every) == 27 + units
        close = close_pairs(every, 1)
        shared = max(
            len(cells) for (one, two), cells in close.items() if one >= 27 or two >= 27
        )
        assert shared == most


def test_two_lines_of_the_count_have_the_same_regions(scripts):
    """The draw is one of lines of the count, and it does not read the regions. Two of the
    99 lines that the pool adds have the same 9 regions, so the 95 lines of the draw are
    94 layouts. The 12 lines of the draw are 12 layouts, and none has the regions of a
    layout that the draw leaves out."""
    draw, pool = scripts["draw"], scripts["pool"]
    found = draw.fitting(draw.LOG.read_text().splitlines(), pool.POOL["full"])
    names = [name_of(one) for one in found]
    cuts = collections.defaultdict(list)
    for name in names:
        cuts[cut_of(pool.layout_of("full", name))].append(name)
    assert (len(names), len(cuts)) == (99, 98)
    assert [same for same in cuts.values() if len(same) > 1] == [["57:6", "57:8"]]
    skip = draw.SKIP.split(",")
    left = [name for name in names if name not in skip]
    assert len(left) == 95 and sum(not set(same) & set(skip) for same in cuts.values()) == 94
    assert all(len(same) == 1 for same in cuts.values() if set(same) & set(skip))
    mine = [name for name, _, _ in DRAWN]
    assert "57:8" in mine and "57:6" not in mine
    assert len({cut_of(pool.layout_of("full", name)) for name in mine}) == 12
    # A draw can have both lines: the draw of 12 with the seed 12 has.
    both = [name_of(one) for one in draw.drawn(found, 12, 12, skip)]
    assert {"57:6", "57:8"} <= set(both) and len(set(both)) == 12
    flat = " ".join((FOLDER / "README.md").read_text().split())
    text_of = "**Lines, and not layouts.** Two lines can have the same 9 regions. Of the 99"
    text_of = f"{text_of} lines, 57:6 and 57:8 do, and no other two: the 95 lines are 94 different"
    text_of = f"{text_of} layouts. The draw does not read the regions, so these regions had two"
    text_of = f"{text_of} chances to be drawn where each other layout had one. The draw has the"
    assert f"{text_of} line 57:8 and not the line 57:6, and its 12 lines are 12 different" in flat
    text_of = "Two lines can have the same 9 regions: of the 99 lines that the pool adds, 57:6"
    assert f"{text_of} and 57:8 do, and no other two." in " ".join(draw.__doc__.split())


def lesson_of(scripts, name, kind):
    """Check what the notes and the log of a run of the draw say of the lesson of its chain
    `writes` and of the settings of its training, and return the facts of the notes that
    the two runs of a layout have in common (`PAIRED`). `kind` is units or digits."""
    log, _, trainings = looks_of(scripts, f"{FILES[name]}_{kind}", read_run, MORE_UNITS, (0,))
    (line,) = log["chains"]["writes"]
    fact, causes = trainings[0]["fact"], 324 + 9 * MORE_UNITS[name]
    told = fact["answers"]
    assert told["check"] == line["check"] == {"answers": 400, "misfits": 0, "states": 180_000}
    assert (told["causes"], told["known"], told["states"]) == (causes, True, 900_000)
    assert (line["causes"], line["known"], line["examples"]) == (causes, True, 900_000)
    assert (told["answers"], told["distinct"], told["sizes"]) == (2000, 2000, [9])
    assert (fact["examples"], fact["cost"], fact["steps"]) == (900_000, 0.0001, 30_000)
    assert (fact["method"], fact["source"]) == (line["method"], line["source"])
    assert (fact["method"], fact["source"], fact["task"]) == ("shared", "answers", "sudoku")
    assert (fact["inner"], fact["taught"], fact["sites"]) == (["hidden"], ["writes"], 9)
    assert fact["spare"] == scripts["pool"].SPARE["full"] == 4
    assert fact["places"] == line["places"] == {WRITES_GROUP: 2592}
    return {key: fact[key] for key in PAIRED}


def units_run(scripts, name):
    """Check the run of a layout of the draw with the sites "units", whose three chains
    are solved, and return what differs from layout to layout: the trainings of the
    chains `conflict` and `naked`; for each number of common cells of two units, the
    places with a neuron that the count takes for a neuron between two rules, and these
    neurons; and the wrong examples after the pull of the inner block to whole numbers,
    with the step of the pull of the next block. The whole numbers of the next block
    give each example."""
    log, units, trainings = looks_of(scripts, f"{FILES[name]}_units", read_run, MORE_UNITS, (0,))
    assert log["seeds"] == [0] and list(log["chains"]) == ["writes", "conflict", "naked"]
    assert log["best"] == "reference" and log["count"] == 2000
    causes = 324 + 9 * MORE_UNITS[name]
    for (line,) in log["chains"].values():
        solved(line, causes)
        assert line["known"] is True and line["reference_rule"] is True
    (line,) = log["chains"]["writes"]
    assert line["trainings"] == 1 and line["rules_rule"] is False and line["boxes_rule"] is False
    assert line["in_use"] == {WRITES_GROUP: 81 * len(units)}
    assert line["places"] == {WRITES_GROUP: 2592}
    training = trainings[0]
    kinds, counted = training["kinds"], training["shared"]
    assert kinds["missing"] == [] and kinds["found"] == kinds["of"]
    again = recount(units, [])
    assert set(again) == set(counted)
    for number, mine in counted.items():
        assert (mine["pairs"], mine["places"]) == (again[number]["pairs"], again[number]["places"])
        assert mine["both"] == mine["places"]
        assert mine["one"] == mine["none"] == mine["none_between"] == 0
        assert (mine["neurons"] == 0) == (mine["between"] == 0)
        # No neuron between two rules reads both units of its pair.
        assert mine["two_units"] == 0
    rounds = [state for state in training["states"] if state["part"] == "round"]
    assert [state["weights"] for state in rounds] == [["hidden"], ["writes"]]
    assert rounds[0]["step"] == 37_000 and rounds[1]["mistakes"] == 0
    # A pull of the inner block with wrong examples has a part more after it, in which
    # the next block learns with the whole numbers of the inner block.
    parts = [state["part"] for state in training["states"]]
    assert ("adapt" in parts) is (rounds[0]["mistakes"] > 0)
    assert rounds[1]["step"] == (47_000 if rounds[0]["mistakes"] else 42_000)
    more = [state["step"] for state in training["states"] if state["part"] == "adapt"]
    assert more == (MORE_STEPS if rounds[0]["mistakes"] else [])
    assert "stopped" not in training["fact"] and "mistakes" not in training["fact"]
    # The run of each puzzle is the run of the model of the check: 2,000 of 2,000 in both
    # sets. Each puzzle is another one, and none is a puzzle of the lesson. The learned
    # model has the 6 blocks of the three chains, and each model runs 2,000 puzzles of
    # each set.
    as_the_best(log)
    (repeats,) = log["repeats"]
    assert sorted(log["models"]) == ["boxes", "learned", "reference", "rules"]
    for lines in log["models"].values():
        (one,) = lines
        assert [(told["kind"], told["puzzles"]) for told in one["sets"]] == [
            (kind, 2000) for kind in SET_NAMES
        ]
    (learned,) = log["models"]["learned"]
    assert (learned["compared"], learned["solved"], learned["blocks"]) == ("reference", 3, 6)
    chains = scripts["train"].CHAINS.values()
    assert sum(len(chain.inner) + len(chain.taught) for chain in chains) == 6
    assert [one["kind"] for one in repeats["quiz"]] == list(SET_NAMES)
    for one in repeats["quiz"]:
        assert one["puzzles"] == one["different"] == one["new"] == 2000
    told = repeats["lesson"]
    assert told["test"] == told["test_new"] == told["test_answers_new"] == 400
    partial = {
        int(number): (mine["between"], mine["neurons"])
        for number, mine in sorted(counted.items(), key=lambda item: int(item[0]))
        if mine["between"]
    }
    tries = tuple(log["chains"][chain][0]["trainings"] for chain in ("conflict", "naked"))
    return tries, partial, rounds[0]["mistakes"]


def test_the_runs_of_the_draw_with_the_sites_units(scripts):
    """Each of the 12 layouts of the draw with one unit for each inner neuron: each chain
    is solved, the chain `writes` with its one training, and the learned model runs each
    puzzle as the model of the check does."""
    assert list(SOLVED) == [name for name, _, _ in DRAWN]
    for name, wanted in SOLVED.items():
        assert units_run(scripts, name) == wanted, name


def digits_run(scripts, name):
    """Check the run of a layout of the draw with the sites "digits", and return what
    differs from layout to layout: if its one training of the chain `writes` is solved;
    for a solved one, if its rule is that of the model of the check, and for another, the
    block after whose whole numbers it stops; the rule neurons that the weights have at
    the start of the pull to whole numbers; for each number of common cells of two units,
    the places that have the rule neuron of one unit only, the places that have none, and
    those of the last with a neuron between the two rules; and the examples of the lesson
    that are wrong after the whole numbers of the inner block."""
    log, units, trainings = looks_of(scripts, f"{FILES[name]}_digits", read_run, MORE_UNITS, (0,))
    assert log["seeds"] == [0] and list(log["chains"]) == ["writes"] and log["count"] == 0
    (line,) = log["chains"]["writes"]
    assert line["trainings"] == 1 and line["known"] is True
    assert line["causes"] == 324 + 9 * MORE_UNITS[name]
    if line["exact"]:
        solved(line, line["causes"])
        # The rule of the rules that the task names, and that of Sudoku, are other rules.
        assert line["rules_rule"] is False and line["boxes_rule"] is False
        told = line["reference_rule"]
    else:
        # A training that is not solved stops after the whole numbers of a block: too
        # many examples are wrong then, or the last whole numbers do not give each.
        (tried,) = line["tried"]
        assert tried.keys() == {"stopped", "fits"} and tried["fits"] is False
        told = tried["stopped"].removeprefix("the stage of ")
        assert told in ("hidden", "writes")
        assert not [key for key in line if key.endswith("_rule")]
    training = trainings[0]
    kinds, counted = training["kinds"], training["shared"]
    # The count of the places is that of the missing rule neurons, made again.
    again = recount(units, kinds["missing"])
    assert set(again) == set(counted)
    for number, mine in again.items():
        for key in ("pairs", "places", "both", "one", "none"):
            assert counted[number][key] == mine.get(key, 0), (name, number, key)
    assert len(kinds["missing"]) == kinds["of"] - kinds["found"]
    assert kinds["of"] == 81 * len(units) and len(units) == 27 + MORE_UNITS[name]
    for mine in counted.values():
        assert 0 <= mine["none_between"] <= min(mine["none"], mine["between"])
        assert mine["between"] <= mine["places"]
        assert (mine["neurons"] == 0) == (mine["between"] == 0)
    # The whole numbers of the training: of both blocks for a solved one and for one that
    # stops after the block `writes`, and of the inner block only for one that stops there.
    rounds = [state for state in training["states"] if state["part"] == "round"]
    parts = [state["part"] for state in training["states"]]
    first = rounds[0]["mistakes"]
    assert rounds[0]["step"] == 37_000 and rounds[0]["weights"] == ["hidden"]
    # A pull of the inner block with wrong examples has the part more after it, and no
    # other training has it.
    more = [state["step"] for state in training["states"] if state["part"] == "adapt"]
    assert more == (MORE_STEPS if first else [])
    # A training gives up after the whole numbers of a block, and after the part more if
    # there is one, if more than a tenth of its examples is wrong (`give_up`). The facts
    # of the notes have the block and these wrong examples, and none for a solved one.
    fact = training["fact"]
    limit = inner.SHARED["give_up"] * line["examples"]
    assert limit == 90_000
    if line["exact"]:
        assert "stopped" not in fact and "mistakes" not in fact
        wrong = None
    else:
        wrong = fact["mistakes"]
        assert fact["stopped"] == f"the stage of {told}" and wrong > limit
    if told == "hidden":
        assert len(rounds) == 1 and parts[-1] == "adapt" and first > limit
    else:
        assert [state["weights"] for state in rounds] == [["hidden"], ["writes"]]
        assert rounds[1]["step"] == (47_000 if first else 42_000)
        assert (rounds[1]["mistakes"] == 0) is line["exact"] and parts[-1] == "round"
        assert line["exact"] or rounds[1]["mistakes"] == wrong
    lacking = {
        int(number): (mine["one"], mine["none"], mine["none_between"])
        for number, mine in sorted(counted.items(), key=lambda item: int(item[0]))
        if mine["one"] or mine["none"]
    }
    return line["exact"], told, kinds["found"], lacking, first, wrong


def test_the_runs_of_the_draw_with_the_sites_digits(scripts):
    """Each of the 12 layouts of the draw with the training before the repair: 5 are solved
    and 7 are not. Each layout that is solved without the repair is solved with it."""
    assert list(WITHOUT) == [name for name, _, _ in DRAWN]
    found = {name: digits_run(scripts, name) for name in WITHOUT}
    for name, wanted in WITHOUT.items():
        assert found[name] == wanted, (name, found[name])
    solved = [name for name, told in WITHOUT.items() if told[0]]
    assert solved == ["57:8", "75:30", "146:20", "73:30", "48:20"]
    assert set(solved) <= set(SOLVED)
    # The two trainings of `writes` of a layout have the same lesson, the same check and
    # the same settings: what differs is the sites.
    for name in WITHOUT:
        assert lesson_of(scripts, name, "units") == lesson_of(scripts, name, "digits"), name


def listed(names):
    names = [str(name) for name in names]
    return f"{', '.join(names[:-1])} and {names[-1]}" if len(names) > 1 else names[0]


def shared_cells(units, least):
    """For each unit, the cells that it has in common with a unit that it shares `least`
    cells or more with."""
    close = {}
    for (one, two), cells in close_pairs(units, least).items():
        close.setdefault(one, set()).update(cells)
        close.setdefault(two, set()).update(cells)
    return close


def third_units(units):
    """Return the pairs of units with 7 common cells, and those of them whose 7 common
    cells are all cells of a third unit."""
    whole = [set(unit) for unit in units]
    pairs = close_pairs(units, 7)
    assert all(len(cells) == 7 for cells in pairs.values())
    third = [
        pair for pair, cells in pairs.items()
        if any(set(cells) <= unit for number, unit in enumerate(whole) if number not in pair)
    ]  # fmt: skip
    return len(pairs), len(third)


def first_weights(scripts, regions, more):
    """Return how many times a base value the first weights of an inner neuron of the
    chain `writes` are, in a training of the full size with the sites "units" and with
    the sites "digits" (`inner._Tie.fan`), and how many candidates such a neuron reads."""
    pool = scripts["pool"]
    size = shared.Sizes(3, **shared.BASE)
    large = shared.build(
        size.rows, size.columns, size.variables, size.clauses, size.order, pool=pool.POOL["full"]
    )
    wide = inner.Layout("sudoku", chain_of(scripts), inner.sizes_of(large, "sudoku"), 4)
    units, reason = inner._unit_sites(wide, 9, pool.causes_of(regions, more))
    assert reason is None
    found = {}
    for kind, sites in (("units", units), ("digits", inner._counted_sites(wide, 9, True))):
        ties, _, _ = inner._ties(wide, sites, "cpu")
        tie = ties["hidden"]
        assert tie.shape == (10_368, 729)
        ids = tie.ids.cpu().numpy().reshape(tie.shape)
        (read,) = set((ids < tie.classes).sum(axis=1).tolist())
        (fan,) = set(np.round(tie.fan.cpu().numpy(), 6).tolist())
        assert fan == (729 / read) ** 0.5
        # The block with the target reads each of its neurons with both kinds of sites.
        assert set(ties["writes"].fan.cpu().numpy().tolist()) == {1.0}
        found[kind] = (fan, read)
    return found


def facts_of_the_draw(scripts):
    """Return the numbers of the 24 runs of the draw that the texts name, by layout."""
    facts = {}
    for name, more, most in DRAWN:
        log, units, trainings = looks_of(
            scripts, f"{FILES[name]}_units", read_run, MORE_UNITS, (0,)
        )
        (line,) = log["chains"]["writes"]
        seven = trainings[0]["shared"].get("7", {"neurons": 0, "two_units": 0})
        with_seven = (seven["neurons"], seven["two_units"])
        pairs = third_units(units)
        assert (line["examples"], line["test_examples"]) == (900_000, 180_000)
        (learned,), (boxes,) = log["models"]["learned"], log["models"]["boxes"]
        assert [one["kind"] for one in boxes["sets"]] == list(SET_NAMES)
        spent = sum(one["seconds"] for (one,) in log["chains"].values())
        mine = {
            "more": more, "most": most, "seen": line["test_seen"], "with": line["seconds"],
            "same": sum(one["same_run"] for one in learned["sets"]),
            "answers": learned["sets"][0]["right"], "boxes": boxes["sets"][0]["right"],
        }  # fmt: skip
        log, units, trainings = looks_of(
            scripts, f"{FILES[name]}_digits", read_run, MORE_UNITS, (0,)
        )
        (line,) = log["chains"]["writes"]
        kinds, counted = trainings[0]["kinds"], trainings[0]["shared"]
        # The largest number of common cells of two units of the layout, of whatever kind.
        assert max(int(number) for number in counted) == most
        mine |= {"solved": line["exact"], "without": line["seconds"], "of": kinds["of"]}
        mine["spent"] = spent + line["seconds"]
        # The neurons between the two rules of the pairs with 7 common cells, and those
        # of them that read both units, without the repair and with it; and the pairs
        # with 7 common cells, with those whose common cells a third unit has.
        seven = counted.get("7", {"neurons": 0, "two_units": 0})
        mine |= {"seven": (seven["neurons"], seven["two_units"]), "with_seven": with_seven}
        mine["pairs"] = pairs
        assert third_units(units) == pairs
        mine |= {"found": kinds["found"], "missing": len(kinds["missing"])}
        mine["none"] = {
            int(number): one["none"]
            for number, one in sorted(counted.items(), key=lambda item: -int(item[0]))
            if one["none"]
        }
        # A place with the rule neuron of neither unit has a neuron between the two rules.
        assert all(one["none"] == one["none_between"] for one in counted.values())
        # The missing rule neurons whose unit has the cell in common with a unit that it
        # shares 7 cells with, 6 or more, and 5 or more.
        close = {least: shared_cells(units, least) for least in (7, 6, 5)}
        mine["where"] = [
            sum(cell in close[least].get(unit, ()) for unit, cell, _ in kinds["missing"])
            for least in (7, 6, 5)
        ]
        facts[name] = mine
    return facts


def test_the_numbers_of_the_text_of_the_draw(scripts):
    """Each number of the table and of the sentences of the section of the draw is a number
    of the logs and of the notes."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    facts = facts_of_the_draw(scripts)
    for name, mine in facts.items():
        none = [f"{places} (pairs with {cells})" for cells, places in mine["none"].items()]
        row = f"| {name} | {mine['more']} | {mine['most']} | yes | {mine['same']:,} of 4,000 |"
        row = f"{row} {'yes' if mine['solved'] else 'no'} | {mine['found']:,} of {mine['of']:,} |"
        assert f"{row} {mine['missing']} | {', '.join(none) or 'none'} |\n" in text
        assert mine["solved"] is WITHOUT[name][0] and mine["found"] == WITHOUT[name][2]
    # The draw: the count of `../spare_places`, and what the draw leaves out.
    head, _, totals = read_fit("fit_full")
    assert (totals["layouts"], totals["fits"], totals["rules"]) == (1050, 99, 3)
    text_of = "`../spare_places` counted 1,050 random layouts of the full size. A layout has a"
    text_of = f"{text_of} name: the seed of a random walk and its number of trades. For 99 of"
    text_of = f"{text_of} them the pool of spare places adds the layout to the model: each set"
    text_of = f"{text_of} that the answers give more than the rules name is a unit, and there are"
    text_of = f"{text_of} 1 to 5 such units. Each of the 99 has a line in the log of the count. 3"
    text_of = f"{text_of} more layouts have no unit more and need no pool, and the draw leaves"
    assert f"{text_of} them out," in flat
    skip = scripts["draw"].SKIP.split(",")
    assert len(skip) == 4 and {"2:30", "4:4"} < set(skip) and 99 - len(skip) == 95
    text_of = "Those trainings had the first 4 of the 99, and 2 of these 4 are the layouts of"
    text_of = f"{text_of} sections 2 to 4. `draw.py` draws 12 of the other 95 lines with the random"
    assert f"{text_of} numbers of the seed 0, each line with the same chance." in flat
    most = collections.Counter(mine["most"] for mine in facts.values())
    assert most == {7: 7, 6: 5}
    text_of = "7 of the 12 have two units with 7 common cells, as the two layouts of the repair."
    assert f"{text_of} In the 5 others, no two units have more than 6." in flat
    # The count that makes the set of the draw reads answers of the lesson of each layout.
    assert "120 answers" in head and "The argument" not in head
    text_of = "The count that gives a line its class reads 120 answers of the layout, and they"
    text_of = f"{text_of} are the first 120 answers of the lesson of the seed 0 (`../spare_places`,"
    assert f"{text_of} section 7)." in flat
    other = (POOL / "README.md").read_text()
    part = " ".join(other[other.index("## 7. ") : other.index("## 8. ")].split())
    assert "reads the first 120 answers of the lesson of the seed 0" in part
    # What I knew of the 12: the values of the script with no argument are in the text.
    text_of = "I wrote the script before the repair, with the count 12 and the seed 0 as its"
    text_of = f"{text_of} values with no argument, and its first run gave the 12 lines of the"
    assert f"{text_of} log." in flat
    assert "This is my report, and no file of the repository shows it." in flat
    # No other log of an experiment has a training of a layout of the draw: none names one
    # in its command or in its head, by its name or by the other name of its regions, and
    # none has its regions.
    pool = scripts["pool"]
    cuts = {cut_of(pool.layout_of("full", name)): name for name in FILES}
    assert cuts[cut_of(pool.layout_of("full", "57:6"))] == "57:8" and len(cuts) == 12
    logs = [
        path for path in (REPO_DIR / "experiments").glob("*/logs/*.log")
        if not (path.parent.parent == FOLDER and path.name.startswith("draw"))
    ]
    assert len(logs) > 50
    with_regions = collections.Counter()
    for path in logs:
        lines = path.read_text().splitlines()
        head = "\n".join(lines[:2])
        named = [
            name for name in (*FILES, "57:6")
            if f"layout={name} " in head or f"layout {name}," in head
        ]
        assert not named, path
        for line in lines:
            if '"regions"' not in line:
                continue
            regions = json.loads(line[line.index("{") :])["regions"]
            if len(regions) == 9:
                with_regions[path.parent.parent.name] += 1
                assert cut_of(regions) not in cuts, path
    # The logs with the 9 regions of a layout of the full size: the 4 of this experiment
    # for the two first layouts, and those of the two experiments before it.
    assert with_regions == {"other_regions": 5, "shared_cells": 4, "spare_places": 8}
    text_of = "No other log of `experiments/` has a training of one of the 12, by its name or"
    assert f"{text_of} by its regions." in flat
    # The runs: the same lesson (the test of the runs without the repair), and the first
    # weights of an inner neuron.
    log = read_run("draw_57_8_units")
    weights = first_weights(
        scripts,
        [tuple(region) for region in log["regions"]],
        [tuple(unit) for unit in log["check"]["more"]],
    )
    assert weights == {"units": (9.0, 9), "digits": (3.0, 81)}
    text_of = "the first weights of an inner neuron are 3 times as large with the sites `units`."
    text_of = f"{text_of} The code makes the first weights of a neuron larger if it reads fewer"
    text_of = f"{text_of} neurons (`inner._Tie`): 9 times a base value for 9 of the 729"
    text_of = f"{text_of} candidates, and 3 times for 81. No run has the one without the other, so"
    assert f"{text_of} the table measures both together." in flat
    text_of = "The two trainings of `writes` of a layout have the same regions and the same seed,"
    text_of = f"{text_of} and the notes of both have the same numbers of the lesson and of its"
    assert f"{text_of} check:" in flat
    # With the repair (the test of these runs has that each chain is solved).
    seen = sorted({mine["seen"] for mine in facts.values()})
    assert len(seen) == 2
    text_of = "**With the repair, each of the 12 layouts is solved.** The one training of `writes`"
    text_of = f"{text_of} gives whole numbers that give the target of each of the 900,000"
    text_of = f"{text_of} examples of its lesson and of each of the 180,000 examples of its check,"
    assert f"{text_of} and its rule is the rule of the model of the check." in flat
    text_of = f"Of the 180,000 examples of a check, {seen[0]:,} or {seen[1]:,} have the same given"
    assert f"{text_of} values as an example of its lesson." in flat
    naked = collections.defaultdict(list)
    for name, (tries, _, _) in SOLVED.items():
        assert tries[0] == 1
        naked[tries[1]].append(name)
    assert sorted(naked) == [1, 2, 3]
    text_of = f"`naked` takes 2 trainings for the layouts {listed(naked[2])}, 3 for the layout"
    assert f"{text_of} {listed(naked[3])}, and 1 for the {len(naked[1])} others." in flat
    runs = sum(mine["same"] for mine in facts.values())
    answers = sum(mine["answers"] for mine in facts.values())
    assert (runs, answers) == (48_000, 24_000)
    # The test of the runs with the repair has the puzzles of the two sets of each layout.
    text_of = "the model with the three learned chains runs 2,000 puzzles with one answer and"
    text_of = f"{text_of} 2,000 puzzles with few clues. The 2,000 puzzles of a set are 2,000"
    assert f"{text_of} different puzzles, and none is a puzzle of the lesson." in flat
    text_of = f"Each of the {runs:,} runs ends as the run of the model of the check, and each of"
    assert f"{text_of} the {answers:,} puzzles with one answer ends with its answer." in flat
    assert sum(mine["boxes"] for mine in facts.values()) == 0
    text_of = "The model before a training, with the boxes of Sudoku, gives a right grid for none"
    assert f"{text_of} of the {answers:,} puzzles with one answer." in flat
    # Without the repair.
    solved_ones = [name for name, mine in facts.items() if mine["solved"]]
    others = [name for name in facts if name not in solved_ones]
    seven = [name for name in solved_ones if facts[name]["most"] == 7]
    text_of = f"**Without the repair, {len(solved_ones)} of the 12 trainings are solved:** those"
    text_of = f"{text_of} of the layouts {listed(solved_ones)}. That is {len(seven)} of the"
    text_of = f"{text_of} {most[7]} layouts with two units that have 7 common cells, and"
    assert f"{text_of} {len(solved_ones) - len(seven)} of the {most[6]} others." in flat
    assert (len(solved_ones), len(others), len(seven)) == (5, 7, 1)
    # Where the rule neurons are missing.
    assert facts["30:30"]["most"] == 6 and not facts["30:30"]["solved"]
    assert facts["30:30"]["where"] == [0, 9, 36] and facts["30:30"]["missing"] == 36
    assert facts["133:20"]["where"] == [144, 162, 162] and facts["133:20"]["missing"] == 162
    for name, mine in facts.items():
        if name not in ("30:30", "133:20"):
            assert mine["where"][0] == mine["missing"], name
    text_of = "For 9 of the 36 of the layout 30:30, the unit has the cell in common with a unit"
    text_of = f"{text_of} that it shares 6 cells with, and for the 27 others, with a unit that it"
    assert f"{text_of} shares 5 cells with." in flat
    text_of = "For 18 of the 162 of the layout 133:20, the unit has the cell in common with a unit"
    assert f"{text_of} that it shares 6 cells with and with none that it shares 7 with." in flat
    text_of = "For each other missing rule neuron of the draw, the unit has the cell in common"
    assert f"{text_of} with a unit that it shares 7 cells with." in flat
    fewer = {
        name: {cells: places for cells, places in mine["none"].items() if cells < 7}
        for name, mine in facts.items()
    }
    assert {name: mine for name, mine in fewer.items() if mine} == {
        "133:20": {6: 9}, "30:30": {5: 9},
    }  # fmt: skip
    text_of = "The draw has 9 such places of pairs with 6 common cells, in the layout 133:20, and"
    assert f"{text_of} 9 of pairs with 5, in the layout 30:30." in flat
    with_none = [name for name, mine in facts.items() if mine["none"]]
    text_of = "**Each place with the rule neuron of neither unit has one neuron or more between"
    text_of = f"{text_of} the two rules,** in each of the {len(with_none)} trainings without the"
    assert f"{text_of} repair that have such a place, as in section 2." in flat
    assert len(with_none) == 8 and set(others) < set(with_none)
    # The trainings that are not solved, and the solved one that lacks rule neurons.
    lack = sorted(facts[name]["missing"] for name in others)
    early = [name for name in others if WITHOUT[name][1] == "hidden"]
    late = sorted(WITHOUT[name][5] for name in others if name not in early)
    assert len(late) == 5 and early == ["57:4", "30:30"]
    text_of = f"**The {len(others)} trainings that are not solved** lack {lack[0]} to {lack[-1]}"
    text_of = f"{text_of} rule neurons. A training gives up after the whole numbers of a block if"
    text_of = f"{text_of} more than a tenth of its 900,000 examples is wrong. {len(late)} of the"
    text_of = f"{text_of} {len(others)} get the whole numbers of both blocks, as those of section"
    assert f"{text_of} 2, and {late[0]:,} to {late[-1]:,} examples are wrong then." in flat
    text_of = f"Those of the layouts {listed(early)} stop before, after the whole numbers of the"
    text_of = f"{text_of} inner neurons and the part more of a training (below), with"
    stops = [f"{WITHOUT[name][5]:,}" for name in early]
    assert f"{text_of} {listed(stops)} wrong examples." in flat
    odd = [name for name in solved_ones if WITHOUT[name][1] is not True]
    assert odd == ["57:8"] and facts["57:8"]["missing"] == 18 and facts["57:8"]["none"] == {7: 9}
    text_of = "Before the pull its weights lack 18 rule neurons, and 9 places of pairs with 7"
    text_of = f"{text_of} common cells have the rule neuron of neither unit. Its whole numbers are"
    text_of = f"{text_of} not the weights of the model of the check (`reference_rule` of the log:"
    text_of = f"{text_of} a comparison of the weights, which takes no account of the places of the"
    text_of = f"{text_of} inner neurons). Other weights can give the same result in each state, so"
    text_of = f"{text_of} the log does not say that this rule ever gives another result than the"
    text_of = f"{text_of} rule of the model of the check. No model with these weights ran, so no"
    assert f"{text_of} run says it either." in flat
    assert all(facts[name]["missing"] == 0 for name in solved_ones if name not in odd)
    text_of = f"The {len(solved_ones) - 1} other solved trainings without the repair have each"
    text_of = f"{text_of} rule neuron before the pull, and the weights of the model of the"
    assert f"{text_of} check." in flat
    text_of = "**No solved training of the draw is lost with the repair.** Each of the"
    text_of = f"{text_of} {len(solved_ones)} layouts whose training of `writes` is solved without"
    text_of = f"{text_of} the repair has a solved one with it. This compares the trainings of"
    text_of = f"{text_of} `writes`, with one seed. The runs without the repair train this chain"
    assert f"{text_of} alone: no model of them ran," in flat
    # The neurons that the count still finds with the repair.
    still = [sum(neurons for _, neurons in found.values()) for _, found, _ in SOLVED.values()]
    still = [count for count in still if count]
    text_of = f"are still there with the repair, in {len(still)} of the 12 trainings: {min(still)}"
    assert f"{text_of} to {max(still)} of them." in flat
    assert (len(still), min(still), max(still)) == (9, 9, 27)
    # The helper of these runs has that each place has both rule neurons, and that no such
    # neuron reads both units.
    text_of = "Each is next to the two rule neurons of its place, and none reads both units of"
    assert f"{text_of} its pair." in flat
    # A pull that leaves wrong examples. The two helpers of the runs have the steps.
    assert scripts["pool"].inner.FAR == 0.3
    text_of = "After the whole numbers of the inner neurons, at the step 37,000, a training counts"
    text_of = f"{text_of} the examples of its lesson with a sum that is more than 0.3 from its"
    assert f"{text_of} target." in flat
    assert MORE_STEPS[-1] + 250 - MORE_STEPS[0] == 5000
    text_of = "A training with such examples has a part more of 5,000 steps, in which the block"
    text_of = f"{text_of} `writes` learns with the whole numbers of the inner neurons. After this"
    text_of = f"{text_of} part the training counts again, and it stops if more than a tenth of the"
    text_of = f"{text_of} examples is wrong: the trainings of the layouts {listed(early)} without"
    text_of = f"{text_of} the repair do. A training that goes on gives the block `writes` its"
    text_of = f"{text_of} whole numbers at the step 47,000, and not at the step 42,000. For the"
    assert f"{text_of} layout 30:30 with the repair they give each example." in flat
    late = {name: wrong for name, (_, _, wrong) in SOLVED.items() if wrong}
    assert late == {"30:30": 916}
    text_of = f"With the repair this count is 0 for 11 layouts and {late['30:30']} for the layout"
    assert f"{text_of} 30:30." in flat
    late = {name: told[4] for name, told in WITHOUT.items() if told[0] and told[4]}
    assert late == {"75:30": 6558}
    text_of = "Without the repair, the solved training of the layout 75:30 has"
    assert f"{text_of} {late['75:30']:,} such examples and the same part more." in flat
    # What 12 solved layouts of 12 say about the 95.
    chance = {count: math.comb(95 - count, 12) / math.comb(95, 12) for count in (19, 20)}
    assert chance[20] < 0.05 < chance[19]
    text_of = "**What 12 of 12 says about the 95 lines.** Each line ran with one seed. If 20 of"
    text_of = f"{text_of} the 95 lines or more were not solved in a run of this form, a draw of 12"
    text_of = f"{text_of} would have 12 solved lines with a chance of {chance[20]:.1%} at most."
    text_of = f"{text_of} With 19 it is {chance[19]:.1%}. So the draw speaks against 20 such lines"
    text_of = f"{text_of} or more, and it does not show that each of the 95 is solved. The sum"
    text_of = f"{text_of} takes three things for granted. The result of a line is fixed: it is"
    text_of = f"{text_of} that of the seed 0 on this machine, and the sum says nothing of another"
    text_of = f"{text_of} seed. It counts lines, and the 95 lines are 94 layouts. And the draw is"
    text_of = f"{text_of} the one draw of the script with no argument, which I did not choose"
    assert f"{text_of} among draws (my report, above)." in flat
    # The seconds of a training.
    low, high = (
        f"{min(times):,.0f} to {max(times):,.0f}"
        for times in (
            [mine["with"] for mine in facts.values()],
            [mine["without"] for mine in facts.values() if mine["solved"]],
        )
    )
    text_of = f"**A training of `writes`** takes {low} seconds with the repair. Without it, a"
    text_of = f"{text_of} solved one takes {high} seconds, and one that is not solved"
    times = [mine["without"] for mine in facts.values() if not mine["solved"]]
    assert f"{text_of} {min(times):,.0f} to {max(times):,.0f}." in flat
    # The short result, the limits and what is not shown.
    text_of = "A script drew 12 layouts at random from the 95 others of a count that the model"
    text_of = f"{text_of} holds with its spare places, and each ran once with the repair and once"
    text_of = f"{text_of} without it. With the repair each of the 12 is solved, and the learned"
    text_of = f"{text_of} model ends each of {runs:,} runs on other puzzles as the hand-written"
    text_of = f"{text_of} model with the units of the answers does. Without the repair"
    text_of = f"{text_of} {len(solved_ones)} of the 12 trainings of `writes` are solved. One of the"
    text_of = f"{text_of} {len(others)} others is of a layout whose units have 6 common cells at"
    text_of = f"{text_of} most: the failure is not one of 7 common cells only. With the repair the"
    text_of = f"{text_of} code also gives an inner neuron first weights 3 times as large, so the"
    assert f"{text_of} two runs of a layout differ in both." in flat
    # The neurons between the two rules of the pairs with 7 common cells (section 6):
    # which read both units without the repair, and that none does with it.
    seven = {name: mine["seven"] for name, mine in facts.items() if mine["seven"][0]}
    part = {name: mine for name, mine in seven.items() if mine[0] != mine[1]}
    assert part == {"14:6": (63, 54), "146:30": (81, 72)} and len(seven) - len(part) == 5
    text_of = "a neuron has 9 weights to learn for the candidates in the place of 81, and its"
    assert f"{text_of} first weights are 3 times as large (section 5). - **Do the" in flat
    text_of = "In the draw it is 54 of 63 for the layout 14:6, 72 of 81 for the layout 146:30,"
    assert f"{text_of} and each of them in the 5 other trainings with such neurons." in flat
    still = {name: mine["with_seven"] for name, mine in facts.items() if mine["with_seven"][0]}
    assert still == {"133:20": (9, 0)}
    pairs = {name: mine["pairs"] for name, mine in facts.items() if mine["pairs"][0]}
    assert len(pairs) == most[7] == 7 and all(third == 0 for _, third in pairs.values())
    earlier = {}
    for name in ("full_2_30_units", "full_4_4_units"):
        _, units, _ = looks_of(scripts, name)
        earlier[name] = third_units(units)
    assert earlier == {"full_2_30_units": (4, 0), "full_4_4_units": (4, 0)}
    text_of = "in the two layouts of sections 2 to 4 and in the 7 of the draw with such pairs,"
    assert f"{text_of} no third unit has the 7 common cells of a pair," in flat
    text_of = "The count agrees for the neurons that it finds for such pairs, 9 for the layout"
    text_of = f"{text_of} 4:4 with the seed 1 and 9 for the layout 133:20 of the draw: none of"
    assert f"{text_of} them reads both units." in flat
    text_of = "of its 12 layouts, the training of `writes` without the repair is solved for"
    text_of = f"{text_of} {len(solved_ones)}, and with the repair for {len(SOLVED)}, each with"
    assert f"{text_of} one seed." in flat
    by_shared = totals["fits_by_shared"]["7"]
    text_of = f"`../spare_places` counted {by_shared} layouts with two units that share 7 cells"
    text_of = f"{text_of} among the {totals['fits']} that its pool adds. The runs of sections 2 to"
    assert f"{text_of} 4 have 2 of them, and the draw has {most[7]} others." in flat
    rest = totals["layouts"] - totals["fits"]
    text_of = f"Of the {rest} other layouts of the count, {totals['rules']} have no unit more"
    text_of = f"{text_of} and need no pool, and the count gives the {rest - totals['rules']}"
    assert f"{text_of} others no place in the model. None of the {rest} had a run here." in flat
    assert (rest, rest - totals["rules"]) == (951, 948)
    text_of = f"In the draw, each of the {len(solved_ones)} layouts whose training of `writes` is"
    text_of = f"{text_of} solved with the sites `digits` has a solved one with the sites `units`."
    assert f"{text_of} 5 layouts with one seed each do not show it for each layout, and no" in flat
    text_of = "**Which part of the repair does the work.** With the sites `units` a neuron reads"
    text_of = f"{text_of} one unit, and its first weights are 3 times as large (section 5). No run"
    assert f"{text_of} has the one without the other." in flat
    text_of = "Its whole numbers give each example, and they are not the weights of the model of"
    assert f"{text_of} the check. No model with its weights ran," in flat
    hours = sum(mine["spent"] for mine in facts.values()) / 3600
    text_of = f"The 24 runs of the draw have one seed each. Their trainings take {hours:.1f} hours"
    assert f"{text_of} together, by the seconds of the logs" in flat
    assert "@@" not in text
    assert not [line for line in text.splitlines() if len(line) > 100 and not line.startswith("|")]


def test_the_part_of_the_main_text_on_the_draw(scripts):
    flat = " ".join((REPO_DIR / "README.md").read_text().split())
    facts = facts_of_the_draw(scripts)
    runs = sum(mine["same"] for mine in facts.values())
    solved_ones = [name for name, mine in facts.items() if mine["solved"]]
    others = [name for name in facts if name not in solved_ones]
    assert len(SOLVED) == 12 and runs == 48_000
    text_of = "A script drew 12 layouts at random from the 95 others of the count that the pool"
    text_of = f"{text_of} adds to the model, and each ran once with the repair and once without"
    text_of = f"{text_of} it, with one seed. With the repair each of the 12 is solved, and the"
    text_of = f"{text_of} learned model ends each of {runs:,} runs on other puzzles as the"
    text_of = f"{text_of} hand-written model with the units of the answers does. Without the"
    text_of = f"{text_of} repair {len(solved_ones)} of the 12 trainings are solved. One of the"
    text_of = f"{text_of} {len(others)} others is of a layout whose units share 6 cells at most:"
    assert f"{text_of} the failure is not one of 7 common cells only." in flat
    assert [name for name in others if facts[name]["most"] == 6] == ["30:30"]
    text_of = f"Each of the {len(solved_ones)} layouts whose training of `writes` is solved"
    assert f"{text_of} without the repair has a solved one with it." in flat
    text_of = "12 solved layouts of 12 do not show that each of the 95 is solved, and"
    text_of = f"{text_of} {len(solved_ones)} layouts do not show that the repair harms no"
    text_of = f"{text_of} layout. Three more limits of the draw: 2 of the 95 names are the same"
    text_of = f"{text_of} layout, so the 95 are 94 layouts. The count that made the set of the"
    text_of = f"{text_of} draw read 120 answers of the lesson of each layout. And with the repair"
    text_of = f"{text_of} the code gives an inner neuron first weights 3 times as large, so the"
    text_of = f"{text_of} two runs of a layout differ in this too, and no run has the one without"
    assert f"{text_of} the other." in flat
    assert "Then it runs the training with the change and without it for 12 layouts that a" in flat
