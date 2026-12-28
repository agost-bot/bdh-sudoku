"""Tests of the logs and of the text of the experiment `experiments/targets_at_once`: the
runs with the three new targets of Sudoku at once, for the plain Sudoku and for the task
`king`."""

import json
import re

from test_forced_count_logs import flat_of, number, part_of, span, table_under
from test_never_both import START, read_learn
from test_removal_rule import check_notes

from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "targets_at_once"
LEARN = "../never_both/learn.py"
OVERLAP = "../never_both/overlap.py"
REMOVAL = "removal_count.py"
STOP = "stop_count.py"
SEEDS = (200, 201, 202, 203, 204, 205)
FULL = "size=full compare=500 share=0.0 device=cuda workers=24 threads=12 marks=1 forced=1"
SMALL = "size=small compare=2000 share=0.0 device=cpu workers=4 threads=4 marks=1 forced=1"
COUNT = "compare=500 share=0.0 workers=8"
# The arguments of the run of each log, in the order of `runs.sh`.
PLAIN = {
    f"sudoku_{seed}": f"{FULL} task=sudoku seeds={seed} together=6000 notes=notes/sudoku_{seed}.txt"
    for seed in SEEDS
}
KING = {
    f"king_{seed}": (
        f"{FULL} task=king seeds={seed} together=16000 spread=1 notes=notes/king_{seed}.txt"
    )
    for seed in SEEDS
}
LITTLE = {
    f"small_sudoku_{seed}": (
        f"{SMALL} task=sudoku seeds={seed} together=2000 notes=notes/small_sudoku_{seed}.txt"
    )
    for seed in SEEDS
}
CORNERS = {
    f"small_corners_{seed}": (
        f"{SMALL} task=corners seeds={seed} together=2000 notes=notes/small_corners_{seed}.txt"
    )
    for seed in SEEDS
}
RUNS = PLAIN | KING | LITTLE | CORNERS
OVERLAPS = {
    f"overlap_sudoku_{seed}": f"task=sudoku seed={seed} {COUNT} together=6000" for seed in SEEDS
} | {f"overlap_king_{seed}": f"task=king seed={seed} {COUNT} together=16000" for seed in SEEDS}
# The check of the task `king` with seeds of its own, and its counts of the overlap: the
# last lines of `runs.sh`. No other run has one of these seeds, and they are 10 apart.
OWN_SEEDS = (300, 310, 320, 330, 340, 350)
OWN = {
    f"king_{seed}": (
        f"{FULL} task=king seeds={seed} together=16000 spread=1 notes=notes/king_{seed}.txt"
    )
    for seed in OWN_SEEDS
}
OWN_OVERLAPS = {
    f"overlap_king_{seed}": f"task=king seed={seed} {COUNT} together=16000" for seed in OWN_SEEDS
}
REMOVALS = {
    "removal_small": "size=small task=sudoku seed=200 together=2000 workers=8",
    "removal_sudoku": "size=full task=sudoku seed=200 together=6000 workers=8",
    "removal_king": "size=full task=king seed=200 together=16000 workers=8",
}
ORDERS = "orders=100 workers=24"
STOPS = {
    "stop_corners": f"size=small task=corners seed=200 answers=8000 step=10 {ORDERS}",
    "stop_sudoku": f"size=full task=sudoku seed=200 answers=40000 {ORDERS}",
    "stop_knight": f"size=full task=knight seed=0 answers=20000 {ORDERS}",
} | {
    f"stop_king_{seed}": f"size=full task=king seed={seed} answers=40000 {ORDERS}"
    for seed in SEEDS
}
# The 17 counts of the check of the rule, in the order of `runs.sh`: seeds that no count
# of the script read before.
CHECK_SEEDS = {
    "corners": (201, 202, 203, 204, 205), "sudoku": (201, 202, 203, 204, 205),
    "king": (206, 207, 208, 209, 210, 211), "knight": (1,),
}
CHECK_GIVEN = {
    "corners": "size=small task=corners seed={} answers=8000 step=10",
    "sudoku": "size=full task=sudoku seed={} answers=40000",
    "king": "size=full task=king seed={} answers=40000",
    "knight": "size=full task=knight seed={} answers=20000",
}
CHECKS = {
    f"stop_check_{task}_{seed}": f"{CHECK_GIVEN[task].format(seed)} {ORDERS}"
    for task, seeds in CHECK_SEEDS.items()
    for seed in seeds
}
# The facts that a line of a chain has with the arguments `marks` and `forced`.
MORE = ("made", "sites")


def read_run(name):
    """Return the lines of the three chains of a log, by their names, and its line of the
    runs of the two models. A log has one seed: that of its name."""
    ((seed, found),) = read_learn(FOLDER, name, (RUNS | OWN)[name], LEARN).items()
    assert seed == int(name[-3:]) and seed in SEEDS + OWN_SEEDS
    return found


def commands_of(text):
    """Return what the script of the runs does, in its order: the values of its names,
    and its other lines. A line `for seed in ...; do` repeats its lines up to `done` for
    each of its seeds, with the seed in the place of `$seed`. Each other name of a line
    has its value, and no line has a quote left."""
    lines = [" ".join(line.split()) for line in text.replace("\\\n", " ").splitlines()]
    names, found, loop = {}, [], None
    for line in lines:
        if not line or line.startswith("#"):
            continue
        if line.startswith("for seed in "):
            assert loop is None and line.endswith("; do")
            loop = (line.removeprefix("for seed in ").removesuffix("; do").split(), [])
        elif line == "done":
            seeds, body = loop
            found += [one.replace("$seed", seed) for seed in seeds for one in body]
            loop = None
        elif loop is not None:
            loop[1].append(line)
        elif line.split("=")[0].isidentifier() and not line.startswith("CUDA"):
            key, value = line.split("=", 1)
            assert key not in names
            names[key] = value.strip('"')
        else:
            found.append(line)
    assert loop is None
    for key in sorted(names, key=len, reverse=True):
        found = [line.replace(f"${key}", names[key]) for line in found]
    assert not [line for line in found if "$" in line.replace('"$(dirname "$0")"', "")]
    return names, [line if line.startswith("cd ") else line.replace('"', "") for line in found]


def test_the_logs_are_the_runs_of_the_script():
    """The logs of the folder are the runs of `runs.sh`, each with its whole command and in
    the order of the script, and each training has its notes. The script takes away the
    file of notes of a training before it, and no other file. A run with no need of the
    graphics card does not see it."""
    text = (FOLDER / "runs.sh").read_text()
    names, lines = commands_of(text)
    assert names == {
        "learn": LEARN, "full": FULL, "small": SMALL, "overlap": OVERLAP, "count": COUNT,
        "stop": ORDERS,
    }
    hidden = "CUDA_VISIBLE_DEVICES= "
    wanted = ["set -eu", 'cd "$(dirname "$0")"', "mkdir -p notes"]
    for name, given in (PLAIN | KING).items():
        wanted += [f"rm -f notes/{name}.txt", f"./run.sh {name} {LEARN} {given}"]
    for name, given in (LITTLE | CORNERS).items():
        wanted += [f"rm -f notes/{name}.txt", f"{hidden}./run.sh {name} {LEARN} {given}"]
    wanted += [f"{hidden}./run.sh {name} {OVERLAP} {given}" for name, given in OVERLAPS.items()]
    wanted += [f"{hidden}./run.sh {name} {REMOVAL} {given}" for name, given in REMOVALS.items()]
    wanted += [f"{hidden}./run.sh {name} {STOP} {given}" for name, given in STOPS.items()]
    wanted += [f"{hidden}./run.sh {name} {STOP} {given}" for name, given in CHECKS.items()]
    for name, given in OWN.items():
        wanted += [f"rm -f notes/{name}.txt", f"./run.sh {name} {LEARN} {given}"]
    wanted += [
        f"{hidden}./run.sh {name} {OVERLAP} {given}" for name, given in OWN_OVERLAPS.items()
    ]
    assert lines == wanted
    assert "*" not in text and text.splitlines()[0] == "#!/usr/bin/env bash"
    assert "export" not in text and "unset" not in text
    every = set(RUNS) | set(OVERLAPS) | set(REMOVALS) | set(STOPS) | set(CHECKS)
    every |= set(OWN) | set(OWN_OVERLAPS)
    assert {path.stem for path in (FOLDER / "logs").glob("*.log")} == every
    assert len(every) == 24 + 12 + 3 + 9 + 17 + 6 + 6
    assert {path.stem for path in (FOLDER / "notes").glob("*.txt")} == set(RUNS) | set(OWN)
    for name, given in (OVERLAPS | OWN_OVERLAPS).items():
        first = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()[0]
        assert first == f"{START}{OVERLAP} {given}"
    for script, logs in ((REMOVAL, REMOVALS), (STOP, STOPS | CHECKS)):
        for name, given in logs.items():
            first = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()[0]
            assert first == f"{START}{script} {given}"
    # The notes of a run have the facts of its three chains, and each fact that a line of
    # the log has too is the same.
    for name, given in (RUNS | OWN).items():
        check_notes(FOLDER, name, given, read_run(name)[0], MORE)
    # The counts of the marks and of the cells of a lesson and of its test are in the
    # notes of each chain too, and they are those of the log.
    for name in RUNS | OWN:
        chains = read_run(name)[0]
        cells = dict(chains["naked"]["count"])
        tested = cells.pop("check")
        for fact in facts_of_notes(name).values():
            counted = fact["answers"]
            assert [counted["marked"], counted["check"]["marked"]] == chains["conflict"]["marked"]
            assert (counted["forced"], counted["check"]["forced"]) == (cells, tested)


def solved(line, states, test, sites):
    """Check the line of a chain that is solved: whole numbers that are right in each
    state of the lesson and of its test, from the causes of the answers, with no fact of
    a teacher. The last training of the chain is the one that fits."""
    assert line["method"] == "shared" and line["source"] == "answers"
    assert line["exact"] is True and line["known"] is True
    assert (line["examples"], line["test_examples"]) == (states, test)
    assert line["wrong_examples"] == line["test_wrong_examples"] == 0
    assert line["trainings"] == len(line["tried"]) >= 1
    assert line["tried"][-1] == {"fits": True, "wrong": 0}
    assert all(one["fits"] is False for one in line["tried"][:-1])
    assert not [key for key in line if key.startswith("teacher")]
    assert line["sites"] == sites


def read_lines(name, script, given):
    """Return the head and the lines of a log of a count."""
    command, head, *lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    assert command == f"{START}{script} {given}"
    return head, [json.loads(line) for line in lines]


# The examples of a solved chain, those of its test, and its sites, at each size. The
# chain `conflict` has the random states with a mark, two of three, and the chain `naked`
# each part of the candidates of each cell.
STATES = {
    "full": {
        "writes": (900_000, 180_000, 9),
        "conflict": (200_000, 40_000, 324),
        "naked": (81 * 512, 81 * 512, 81),
    },
    "small": {
        "writes": (300_000, 60_000, 4),
        "conflict": (133_333, 26_667, 64),
        "naked": (16 * 16, 16 * 16, 16),
    },
}
# The chains that take more than one training, and the number of their trainings. The
# module stopped the first training of each of the two at the stage of its block `writes`.
# The two runs have one seed, and so the same first weights of this chain.
TRAININGS = {("sudoku_204", "writes"): 2, ("king_204", "writes"): 2}
# The pairs of candidates of the Sudoku of 81 cells that share a cause: the 36 pairs of
# each of 324 causes, less the pairs of a digit in a row or a column of a box, which two
# causes have. And the pairs of the task `king` that share no cause.
SHARED = 324 * 36 - 2 * 9 * 9 * 3 * 3
KING_PAIRS = (2 * 8 * 8 - 9 * 8) * 9


def check_chains(name, size, causes, together, different):
    """Check the first bar for a run: each of its three chains is solved. Check the facts
    of its three counts too: the table of the pairs `together`, the states with a mark
    and the states of the cells. `different` is the number of the different answers of the
    lesson, which the count of the cells reads. Return the lines of the chains."""
    chains, _ = read_run(name)
    cells = STATES[size]["naked"][2]
    parts = STATES[size]["naked"][0]
    side = {81: 9, 16: 4}[cells]
    count = {"places": cells, "states": parts, "on": cells * side}
    marked = [STATES[size]["conflict"][0], STATES[size]["conflict"][1]]
    for chain, line in chains.items():
        solved(line, *STATES[size][chain])
        assert line["trainings"] == TRAININGS.get((name, chain), 1), (name, chain)
        assert line["causes"] == causes and line["together"] == together
        check = dict(line["check"])
        tested = check.pop("forced")
        assert check == {
            "answers": 400, "misfits": 0, "together": 0, "marked": marked[1],
            "states": STATES[size]["writes"][1],
        }
        assert {key: tested[key] for key in count} == count and 0 < tested["answers"] <= 400
        # With the count of the pairs, the chain `writes` learns another rule than that
        # of the hand-written model. The two other chains learn its rule.
        assert line["reference_rule"] is (chain != "writes")
        assert ("marked" in line, "made" in line) == (chain == "conflict",) * 2
        assert ("count" in line) is (chain == "naked")
    # The states with a mark of the lesson and of its test, and the states of one cause
    # alone: the state with no candidate of the cause, and one for each of its candidates.
    assert chains["conflict"]["marked"] == marked
    assert chains["conflict"]["made"] == causes * (side + 1)
    tested = chains["naked"]["check"]["forced"]
    assert chains["naked"]["count"] == count | {"answers": different, "check": tested}
    # The learned table of `naked` is that of the hand-written model, and the two tables
    # of the inner neurons of `conflict` are not.
    assert chains["naked"]["reference"] == {"naked": True}
    assert chains["conflict"]["reference"] == {
        "empty_cell": False, "no_place": False, "sound": True,
    }
    assert chains["writes"]["reference"] == {"hidden": False, "writes": False}
    return chains


def test_the_runs_of_the_plain_sudoku_of_the_full_size():
    """The two bars for the plain Sudoku: each of the 18 chains is solved, and each of
    the 6 learned models gives the answer of each of its 500 puzzles. The mean number of
    guesses of a learned model is that of the hand-written model."""
    together = {"answers": 8000, "pairs": SHARED, "outside": 0}
    for name in PLAIN:
        check_chains(name, "full", 324, together, 2000)
        _, runs = read_run(name)
        assert (runs["puzzles"], runs["share"]) == (500, 0.0)
        both = {"stopped": 500, "grid": 500, "answer": 500, "wrong": 0}
        hand, learned = runs["sudoku"], runs["learned"]
        assert {key: hand[key] for key in both} == both
        assert {key: learned[key] for key in both} == both
        assert hand["guesses"] == learned["guesses"] > 1 and 24.3 < runs["clues"] < 24.5
        # The learned rule of `writes` removes more in one step: few runs or none have
        # the rounds of the run of the hand-written model.
        assert 0 <= learned["same_run"] <= 5
    chains = read_run("sudoku_204")[0]
    assert chains["writes"]["tried"][0] == {"stopped": "the stage of writes", "fits": False}


# The runs of the models on the 500 puzzles of a run of the task `king`: the mean number
# of guesses of the hand-written model of Sudoku and of the learned model, and how the
# guesses of the learned model spread: half of the runs, 9 of 10 and each run take this
# number or fewer.
KING_RUNS = {
    "king_200": (15.56, 42.4, (19, 93, 1133)),
    "king_201": (15.42, 39.55, (20, 90, 655)),
    "king_202": (18.87, 52.07, (20, 104, 2621)),
    "king_203": (16.47, 38.55, (21, 90, 433)),
    "king_204": (15.51, 44.48, (22, 101, 627)),
    "king_205": (15.63, 38.28, (20, 90, 564)),
}


def test_the_runs_of_the_task_king():
    """The two bars for the task `king`: each of the 18 chains is solved, and each of the
    6 learned models gives the answer of each of its 500 puzzles. The table of the count
    has the pairs of the causes and those of the rule of the task, and no other pair. The
    hand-written model of Sudoku gives a wrong grid for each puzzle."""
    assert list(KING_RUNS) == list(KING)
    check_king(KING_RUNS)
    chains = read_run("king_204")[0]
    assert chains["writes"]["tried"][0] == {"stopped": "the stage of writes", "fits": False}


def check_king(told):
    """Check the two bars for some runs of the task `king`, and the numbers of the runs of
    the two models on their puzzles."""
    together = {"answers": 18_000, "pairs": SHARED + KING_PAIRS, "outside": KING_PAIRS}
    for name, (before, after, places) in told.items():
        check_chains(name, "full", 324, together, 2000)
        _, runs = read_run(name)
        assert (runs["puzzles"], runs["share"]) == (500, 0.0) and 19.2 < runs["clues"] < 19.5
        hand, learned = dict(runs["sudoku"]), dict(runs["learned"])
        spread = learned.pop("spread")
        assert hand.pop("spread")["not_stopped"] == []
        # A puzzle of the task has about 19 clues. By the rules of Sudoku alone it has
        # many answers, and the hand-written model of Sudoku ends at one with a pair.
        every = {"stopped": 500, "grid": 500}
        assert hand == every | {"answer": 0, "wrong": 500, "guesses": before}
        right = {"answer": 500, "wrong": 0, "guesses": after, "same_run": 0}
        assert learned == every | right
        half, nine, most = places
        assert spread == {"half": half, "nine_of_ten": nine, "most": most, "not_stopped": []}
        # The mean of the learned model is above its middle run, and below the number
        # that 9 of 10 runs stay under.
        assert before < after and half < after < nine < most


def test_the_puzzles_of_the_runs_of_the_full_size_are_new():
    """The 500 puzzles of a run of the full size are new for its training: none of their
    answers is an answer of the lesson, of its test or of the count. The puzzles of the
    task `king` have fewer clues than each puzzle of a lesson."""
    sets = (
        ("sudoku", 6000, PLAIN, SEEDS), ("king", 16_000, KING, SEEDS),
        ("king", 16_000, OWN, OWN_SEEDS),
    )
    given = OVERLAPS | OWN_OVERLAPS
    assert len(given) == 18
    for task, more, runs, seeds in sets:
        for seed in seeds:
            name = f"overlap_{task}_{seed}"
            head, (line,) = read_lines(name, OVERLAP, given[name])
            text = f"full size, task {task}, seed {seed}, lesson 2000, compare 500, share 0.0"
            assert head == f"{text}, together {more}"
            mine = dict(part.split("=") for part in given[name].split())
            training = dict(part.split("=") for part in runs[f"{task}_{seed}"].split())
            assert mine.pop("seed") == training["seeds"] == str(seed)
            assert mine.pop("workers") == "8"
            assert mine == {key: training[key] for key in ("task", "compare", "share", "together")}
            chains, told = read_run(f"{task}_{seed}")
            assert (line["puzzles"], line["clues"]) == (told["puzzles"], told["clues"])
            assert line["answers_seen"] == 0 and line["check_seen"] == 0
            assert line["different"] == [500, 2000, 400, more]
            counted = chains["writes"]["together"]["answers"]
            assert (line["lesson"], line["together"]) == (2000, more) and counted == 2000 + more
            assert line["check"] == chains["writes"]["check"]["answers"] == 400
            assert line["fewest"] <= line["clues"] <= line["most"] and line["least"] == 24
            assert (line["fewer"] == 500) is (task == "king")


# The lines of the counts of `removal_count.py`: for each number of candidates of the part
# of a cause, the states, those in which the count rules out more than the sentence
# removes, and the candidates more.
REMOVED = {
    "removal_small": (
        "small size, task sudoku, seed 200, lesson 2000, together 2000",
        [(64, 0, 0), (256, 0, 0), (384, 128, 256), (256, 0, 0), (64, 0, 0)],
        (64, 288),
    ),
    "removal_sudoku": (
        "full size, task sudoku, seed 200, lesson 2000, together 6000",
        [
            (324, 0, 0), (2916, 0, 0), (11_664, 2916, 17_496), (27_216, 972, 5832),
            (40_824, 0, 0), (40_824, 0, 0), (27_216, 0, 0), (11_664, 0, 0), (2916, 0, 0),
            (324, 0, 0),
        ],
        (324, 8000),
    ),
    "removal_king": (
        "full size, task king, seed 200, lesson 2000, together 16000",
        [
            (324, 0, 0), (2916, 0, 0), (11_664, 5760, 24_552), (27_216, 5796, 12_168),
            (40_824, 2160, 2376), (40_824, 216, 216), (27_216, 0, 0), (11_664, 0, 0),
            (2916, 0, 0), (324, 0, 0),
        ],
        (324, 18_000),
    ),
}


def test_the_count_against_the_sentence_of_the_removal():
    """The counts of `removal_count.py`: in no state the sentence removes a candidate
    that the count keeps, and in some states of a row, a column or a box of a digit the
    count rules out more. For the plain Sudoku these are the states in which the places
    that are left are in one box, or in one row or column of a box."""
    for name, (head, parts, (causes, different)) in REMOVED.items():
        told, lines = read_lines(name, REMOVAL, REMOVALS[name])
        assert told == head and len(lines) == len(parts) + 1
        for number, (line, (states, more, candidates)) in enumerate(
            zip(lines[:-1], parts, strict=True)
        ):
            assert line == {
                "part": number, "states": states, "same": states - more, "more": more,
                "candidates_more": candidates, "other": 0,
            }
        last = dict(lines[-1])
        assert last.pop("seconds") > 0
        every = [sum(part[place] for part in parts) for place in range(3)]
        assert last == {
            "part": "all", "states": every[0], "same": every[0] - every[1], "more": every[1],
            "candidates_more": every[2], "other": 0, "causes": causes, "answers": different,
            "kinds": {"place": 0, "other": every[1]},
        }
        # Each part of each cause is a state.
        assert every[0] == causes * 2 ** (len(parts) - 1)
    # The plain Sudoku of the full size, from its rules: a digit has 9 rows, 9 columns
    # and 9 boxes. A row or a column crosses 3 boxes, with 3 places in each: 3 pairs and
    # 1 set of 3. A box has 3 rows and 3 columns. Each such state has 6 candidates more:
    # the digit in the other cells of the box, or of the line.
    lines_of = 2 * 81 * 3
    boxes = 81 * 6
    pairs, threes = REMOVED["removal_sudoku"][1][2], REMOVED["removal_sudoku"][1][3]
    assert (pairs[1], threes[1]) == (3 * (lines_of + boxes), lines_of + boxes) == (2916, 972)
    assert (pairs[2], threes[2]) == (6 * pairs[1], 6 * threes[1])
    # The numbers of the log are these numbers by the rules: its lines with 2 and with 3
    # places left, and the line of all its states.
    lines = read_lines("removal_sudoku", REMOVAL, REMOVALS["removal_sudoku"])[1]
    assert (lines[2]["more"], lines[3]["more"]) == (3 * (lines_of + boxes), lines_of + boxes)
    assert lines[-1]["more"] == 4 * (lines_of + boxes)
    assert lines[-1]["candidates_more"] == 6 * lines[-1]["more"]
    # The pair rule of the task `king` adds states, also with 4 and 5 places left.
    king = REMOVED["removal_king"][1]
    assert sum(part[1] for part in king) == 13_932 and king[4][1] > 0 and king[5][1] > 0


# The runs of the models on the 2,000 puzzles of a run of the small size: for the task
# `corners`, the answers and the wrong grids of the hand-written model of Sudoku, which
# does not have the pair rule, the mean number of its guesses, and that of the learned model.
CORNER_RUNS = {
    "small_corners_200": (1610, 390, 0.43, 0.0), "small_corners_201": (1594, 406, 0.47, 0.01),
    "small_corners_202": (1604, 396, 0.43, 0.0), "small_corners_203": (1575, 425, 0.45, 0.0),
    "small_corners_204": (1602, 398, 0.46, 0.01), "small_corners_205": (1614, 386, 0.44, 0.01),
}
# The different answers of the 2,000 puzzles of the lesson of each run of the small size:
# the count of the cells reads them. The size has 288 answers, and the task `corners` 216.
DIFFERENT = {
    "small_sudoku_200": 286, "small_sudoku_201": 288, "small_sudoku_202": 284,
    "small_sudoku_203": 287, "small_sudoku_204": 285, "small_sudoku_205": 288,
    "small_corners_200": 216, "small_corners_201": 216, "small_corners_202": 216,
    "small_corners_203": 215, "small_corners_204": 216, "small_corners_205": 215,
}


def test_the_runs_of_the_small_size():
    """The two bars at the small size, for the plain Sudoku and for the task `corners`:
    each of the 36 chains is solved, and each of the 12 learned models gives the answer
    of each of its 2,000 puzzles. A lesson has nearly each answer of the size."""
    for task, runs in (("sudoku", LITTLE), ("corners", CORNERS)):
        # The 4 pairs of the rule of the corners and the 4 that follow from it share no
        # cause. The answers of the task are 216 of the 288.
        pairs, outside, most = (320, 0, 288) if task == "sudoku" else (328, 8, 216)
        together = {"answers": 4000, "pairs": pairs, "outside": outside}
        for name in runs:
            # A lesson has nearly each answer of its task: `count.answers` of the log.
            lesson = read_run(name)[0]["naked"]["count"]["answers"]
            assert most - 5 <= lesson <= most and DIFFERENT[name] == lesson
            check_chains(name, "small", 64, together, lesson)
            _, told = read_run(name)
            assert (told["puzzles"], told["share"]) == (2000, 0.0)
            every = {"stopped": 2000, "grid": 2000}
            learned = dict(told["learned"])
            # Fewer than 1 of 20 runs end as the run of the hand-written model.
            assert 0 < learned.pop("same_run") < 100
            right = every | {"answer": 2000, "wrong": 0}
            if task == "sudoku":
                # The mean number of guesses is 0.00 with the two decimals of a log:
                # fewer than 10 guesses in 2,000 runs.
                assert learned == right | {"guesses": 0.0}
                assert told["sudoku"] == learned and 4.3 <= told["clues"] <= 4.34
            else:
                # The hand-written model of Sudoku does not have the pair rule: it guesses,
                # and a fifth of its grids are wrong. The learned model nearly never guesses.
                answer, wrong, guesses, mine = CORNER_RUNS[name]
                assert learned == right | {"guesses": mine} and mine <= 0.01
                hand = {"answer": answer, "wrong": wrong, "guesses": guesses}
                assert told["sudoku"] == every | hand and 4.07 <= told["clues"] <= 4.09
                assert answer + wrong == 2000 and 380 < wrong < 430 and guesses > 0.4


HEADING = "## 3. The results"
TABLE = (
    "| Logs | Task | Size | Chains solved | Trainings of a chain | Puzzles | Answers of the "
    "learned models | Wrong grids | Runs that do not stop | Mean guesses of a learned model | "
    "Wrong grids of the hand-written model of Sudoku | Its mean guesses |"
)
# The four sets of six runs, in the order of the script: the name of their logs in the
# text, the task, the size, and their runs.
SETS = (
    ("`sudoku_200` to `sudoku_205`", "plain Sudoku", "full", PLAIN),
    ("`king_200` to `king_205`", "`king`", "full", KING),
    ("`small_sudoku_200` to `small_sudoku_205`", "plain Sudoku", "small", LITTLE),
    ("`small_corners_200` to `small_corners_205`", "`corners`", "small", CORNERS),
    ("`king_300` to `king_350`", "`king`, the check", "full", OWN),
)


def means(models):
    """The smallest and the largest mean number of guesses of some models, as the text
    writes them."""
    low, high = min(one["guesses"] for one in models), max(one["guesses"] for one in models)
    return f"{low:.2f}" if low == high else f"{low:.2f} to {high:.2f}"


def facts_of(runs):
    """What the six runs of a set say: the lines of their chains, the runs of their
    learned models and of the hand-written model of Sudoku, and the number of the puzzles
    of the learned models."""
    found = [read_run(name) for name in runs]
    chains = [line for lines, _ in found for line in lines.values()]
    learned = [told["learned"] for _, told in found if "learned" in told]
    hand = [told["sudoku"] for _, told in found]
    puzzles = sum(told["puzzles"] for _, told in found if "learned" in told)
    return chains, learned, hand, puzzles


def rows():
    """The rows of the table of the text: one for each set of six runs."""
    made = []
    for logs, task, size, runs in SETS:
        chains, learned, hand, puzzles = facts_of(runs)
        cells = [
            logs, task, size,
            f"{sum(line.get('exact') is True for line in chains)} of {len(chains)}",
            span([line["trainings"] for line in chains]),
            number(puzzles),
            number(sum(one["answer"] for one in learned)),
            number(sum(one["wrong"] for one in learned)),
            number(puzzles - sum(one["stopped"] for one in learned)),
            means(learned),
            number(sum(one["wrong"] for one in hand)),
            means(hand),
        ]
        made.append("| " + " | ".join(cells) + " |")
    return made


# The logs of `stop_count.py`: the answers of each count, the step of its looks at the
# table, and for the four values of `times` the random orders that stop with a pair by
# chance and the orders that stop before the last answer.
# The answers that a lesson of each task counts: its 2,000 and those of `together`. The
# test of the counts of the rule reads them in the logs of the runs, and for `knight` in
# the log of `experiments/never_both_learned`.
COUNTED = {"corners": 4000, "sudoku": 8000, "knight": 18_000, "king": 18_000}
STOPPED = {
    "stop_corners": (8000, 10, [(6, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_sudoku": (40_000, 50, [(0, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_knight": (20_000, 50, [(8, 100), (1, 99), (0, 89), (0, 17)]),
    "stop_king_200": (40_000, 50, [(0, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_king_201": (40_000, 50, [(2, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_king_202": (40_000, 50, [(2, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_king_203": (40_000, 50, [(0, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_king_204": (40_000, 50, [(0, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_king_205": (40_000, 50, [(1, 100), (0, 100), (0, 100), (0, 100)]),
}
PLACES = "least", "median", "most"
PAST = REPO_DIR / "experiments" / "never_both_learned"


def read_stop(name):
    """Return the task of a log of `stop_count.py`, the line of its table and its four
    lines of the rule."""
    command = (STOPS | CHECKS)[name]
    given = dict(part.split("=") for part in command.split())
    count, step, _ = (STOPPED | CHECKED)[name]
    head, (table, *lines) = read_lines(name, STOP, command)
    text = f"{given['size']} size, task {given['task']}, seed {given['seed']}"
    assert head == f"{text}, answers {count}, orders 100, step {step}"
    assert given.get("step", "50") == str(step) and given["answers"] == str(count)
    assert table.pop("draw_seconds") > 0 and lines[-1].pop("seconds") > 0
    assert (table["answers"], table["orders"]) == (count, 100)
    return given["task"], table, lines


def test_the_counts_of_the_rule_that_stops_the_draw():
    """The logs of `stop_count.py`. The table of all the answers of a count is the table
    of the runs of its task. It changes last at far fewer answers than the number set by hand
    for the count of a lesson, in the order of the draw and in each of 100 random orders. The
    rule stops some orders with a pair by chance for `times` 2 or 3, and none for 4 or 8."""
    assert list(STOPPED) == list(STOPS)
    given = COUNTED
    for name, (count, step, wrong) in STOPPED.items():
        task, table, lines = read_stop(name)
        # The pairs of the table of the runs of the task, and of them those in no cause.
        if task == "knight":
            past = (PAST / "logs" / "knight_count_0.log").read_text().splitlines()
            assert "task=knight" in past[0] and "seeds=0 together=16000" in past[0]
            run = json.loads(past[2])["together"]
        else:
            logs = {"corners": "small_corners_200", "sudoku": "sudoku_200", "king": "king_200"}
            run = read_run(logs[task])[0]["writes"]["together"]
        assert run["answers"] == given[task]
        assert (table["pairs"], table["outside"]) == (run["pairs"], run["outside"])
        # But for `corners`, the pairs in no cause are those of the rule of the task: the
        # table has the pairs of the rules and no other one. `corners` has 4 pairs more
        # that follow from its rule, and its count has each of the 216 answers of the task.
        assert table["outside"] == table["task"] + (4 if task == "corners" else 0)
        assert table["different"] == (216 if task == "corners" else count)
        # The last change of the table, in the order of the draw and in the random orders.
        least, middle, most = table["last_orders"]
        assert 0 < least <= middle <= most and least <= table["last"] <= most
        assert table["last"] % step == 0 and most % step == 0
        assert 2 * most < given[task]
        assert [line["times"] for line in lines] == [2, 3, 4, 8]
        for line, (bad, ended) in zip(lines, wrong, strict=True):
            # In the order of the draw the rule stops at `times` times the last change,
            # with no pair by chance.
            assert (line["stop"], line["left"]) == (line["times"] * table["last"], 0)
            assert (line["wrong"], line["stops"]) == (bad, ended)
            assert (line["most_left"] > 0) is (bad > 0)
            assert step * line["times"] <= line["least"] <= line["median"] <= line["most"]
            assert line["most"] < count and (ended == 100 or task == "knight")
            assert set(line) == {"times", "stop", "left", "stops", "wrong", "most_left", *PLACES}
        assert [bad for bad, _ in wrong[2:]] == [0, 0]
    # The task `king`: 600 orders of the answers of six seeds. The table changes last at
    # 3,150 answers or fewer, and a lesson of the runs counts 18,000.
    kings = [read_stop(f"stop_king_{seed}")[1] for seed in SEEDS]
    assert {(one["pairs"], one["outside"]) for one in kings} == {(SHARED + KING_PAIRS, 504)}
    assert max(one["last_orders"][2] for one in kings) == 3150
    assert min(one["last_orders"][0] for one in kings) == 1050
    assert sorted(one["last"] for one in kings) == [1250, 1350, 1350, 1500, 1500, 1950]
    knight = read_stop("stop_knight")[1]
    assert (knight["last"], knight["last_orders"]) == (2450, [1750, 3250, 7050])
    plain_one = read_stop("stop_sudoku")[1]
    assert (plain_one["last"], plain_one["last_orders"]) == (950, [900, 1050, 1350])
    small = read_stop("stop_corners")[1]
    assert (small["last"], small["last_orders"]) == (360, [90, 190, 490])


# The 17 counts of the check: the answers of each count, the step of its looks at the
# table, and for the four values of `times` the random orders that stop with a pair by
# chance and the orders that stop before the last answer.
CHECKED = {
    "stop_check_corners_201": (8000, 10, [(5, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_corners_202": (8000, 10, [(6, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_corners_203": (8000, 10, [(2, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_corners_204": (8000, 10, [(8, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_corners_205": (8000, 10, [(4, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_sudoku_201": (40_000, 50, [(0, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_sudoku_202": (40_000, 50, [(0, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_sudoku_203": (40_000, 50, [(0, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_sudoku_204": (40_000, 50, [(0, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_sudoku_205": (40_000, 50, [(0, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_king_206": (40_000, 50, [(3, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_king_207": (40_000, 50, [(0, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_king_208": (40_000, 50, [(2, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_king_209": (40_000, 50, [(1, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_king_210": (40_000, 50, [(0, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_king_211": (40_000, 50, [(2, 100), (0, 100), (0, 100), (0, 100)]),
    "stop_check_knight_1": (20_000, 50, [(4, 100), (0, 98), (0, 95), (0, 24)]),
}
# The first count of each task.
FIRST = {
    "corners": "stop_corners", "sudoku": "stop_sudoku", "king": "stop_king_200",
    "knight": "stop_knight",
}


def test_the_check_of_the_rule_with_other_seeds():
    """Each of the 17 counts of the check has a task and a seed that no count of the script
    had together before, and each other argument of the first count of its task. A seed
    alone is not new: the first counts of `king` had the seeds of the check of the plain
    Sudoku, with as many answers, and so with the same random orders. The table of each
    count is the table of its task. With `times` 4, the value that was fixed before them,
    and with 8, no order stops with a pair by chance."""
    assert list(CHECKED) == list(CHECKS) and not set(CHECKS) & set(STOPS)
    seen = {tuple(given.split()[1:3]) for given in STOPS.values()}
    assert len(seen) == len(STOPS) and ("task=king", "seed=205") in seen
    # The random orders of a count come from its seed and its number of answers alone.
    for seed in CHECK_SEEDS["sudoku"]:
        first = STOPS[f"stop_king_{seed}"].split()
        check = CHECKS[f"stop_check_sudoku_{seed}"].split()
        assert first[2:] == check[2:] and first[2] == f"seed={seed}"
        assert (first[1], check[1]) == ("task=king", "task=sudoku")
    totals = {times: [0, 0] for times in (2, 3, 4, 8)}
    for name, (count, step, wrong) in CHECKED.items():
        task, table, lines = read_stop(name)
        given = CHECKS[name].split()
        assert tuple(given[1:3]) not in seen
        # But for the seed, the arguments of the first count of the task.
        first = STOPS[FIRST[task]].split()
        assert [*given[:2], *given[3:]] == [*first[:2], *first[3:]]
        # The table of the task: its pairs, those in no cause, and those of its rule.
        true = read_stop(FIRST[task])[1]
        for key in ("answers", "pairs", "outside", "task", "orders"):
            assert table[key] == true[key], (name, key)
        assert table["different"] == (216 if task == "corners" else count)
        least, middle, most = table["last_orders"]
        assert 0 < least <= middle <= most and least <= table["last"] <= most
        assert table["last"] % step == 0 and most < COUNTED[task]
        # But for `knight`, the table is complete at less than half of the answers that
        # a lesson counts. One order of `knight` needs 9,650 answers, and a lesson has
        # 18,000.
        assert (2 * most < COUNTED[task]) is (task != "knight")
        assert [line["times"] for line in lines] == [2, 3, 4, 8]
        for line, (bad, ended) in zip(lines, wrong, strict=True):
            # In the order of the draw the rule stops at `times` times the last change,
            # if the script has that many answers, and with no pair by chance.
            stop = line["times"] * table["last"]
            assert (line["stop"], line["left"]) == ((stop, 0) if stop < count else (None, None))
            assert (line["wrong"], line["stops"]) == (bad, ended)
            assert (line["most_left"] > 0) is (bad > 0)
            assert line["most"] < count and (ended == 100 or task == "knight")
            totals[line["times"]][0] += bad
            totals[line["times"]][1] += ended
    # No wrong stop with 3, 4 or 8, and each order of a task but `knight` stops.
    assert [totals[times][0] for times in (3, 4, 8)] == [0, 0, 0] and totals[2][0] > 0
    assert totals[2][1] == 1700 and totals[4][1] >= 1600
    knight = read_stop("stop_check_knight_1")[1]
    assert (knight["last"], knight["last_orders"]) == (5150, [1800, 2950, 9650])


def check_rows():
    """The rows of the table of the text on the check of the rule: one for a task."""
    made = []
    for task, seeds in CHECK_SEEDS.items():
        found = [read_stop(f"stop_check_{task}_{seed}") for seed in seeds]
        tables = [table for _, table, _ in found]
        ends = [end for table in tables for end in table["last_orders"][::2]]
        cells = [
            f"`stop_check_{task}_*`", TASKS[task], span(seeds), number(100 * len(seeds)),
            span([table["last"] for table in tables]), span(ends),
        ]
        for place in range(4):
            bad = sum(lines[place]["wrong"] for _, _, lines in found)
            ended = sum(lines[place]["stops"] for _, _, lines in found)
            cells.append(f"{bad} of {ended}")
        made.append("| " + " | ".join(cells) + " |")
    return made


CHECK_TABLE = (
    "| Logs | Task | Seeds | Random orders | Last change of the table, order of the draw | "
    "Last change, random orders | Wrong stops with `times` 2 | 3 | 4 | 8 |"
)
STOP_HEADING = "## 6. The number of answers of the count of the pairs"
STOP_TABLE = (
    "| Log | Task | Answers of the script | Answers that a lesson counts | "
    "Last change of the table, order of the draw | Last change, 100 orders | "
    "Wrong stops with `times` 2 | 3 | 4 | 8 |"
)
# The task of each log of `stop_count.py` as the text writes it.
TASKS = {
    "corners": "`corners`, small size", "sudoku": "plain Sudoku", "knight": "`knight`",
    "king": "`king`",
}


def stop_rows():
    """The rows of the table of the text on the rule that stops a draw: one for a log."""
    made = []
    for name in STOPS:
        task, table, lines = read_stop(name)
        cells = [
            f"`{name}`", TASKS[task], number(table["answers"]), number(COUNTED[task]),
            number(table["last"]), span(table["last_orders"]),
            *(f"{line['wrong']} of {line['stops']}" for line in lines),
        ]
        made.append("| " + " | ".join(cells) + " |")
    return made


# The parts of the text of the experiment.
SHORT = "**Short result**"
WORDS = "## 1. The words"
COUNTS_ARE = "### What these counts are, and what they are not"
RESULTS, SHOWN, LEFT, LIMITS = (
    HEADING, "## 4. What the runs show, and what they do not",
    "## 5. The sentences that are left, and what a count gives in their place",
    "## 7. Against the two limits",
)
REMOVAL_TABLE = (
    "| Log | Task | Size | States | The same candidates | The count rules out more | "
    "Candidates more |"
)


def minutes(runs):
    """The smallest and the largest time of the three chains of some runs, in whole
    minutes, as the text writes them."""
    spent = [
        round(sum(line["seconds"] for line in read_run(name)[0].values()) / 60) for name in runs
    ]
    return span(spent)


def sentences_of_the_runs():
    """The sentences of the text that have numbers of the logs of the runs of the plain
    Sudoku and of the small size, each with the part of the text that has it."""
    said = []
    chains, learned, hand, puzzles = facts_of(PLAIN)
    first = sum(line["trainings"] == 1 for line in chains)
    assert [key for key in TRAININGS if key[0] in PLAIN] == [("sudoku_204", "writes")]
    text_of = f"Each of the {len(chains)} chains is solved: {first} in the first training, and"
    said.append((RESULTS, f"{text_of} the chain `writes` of the seed 204 in its second one."))
    assert sum(one["answer"] for one in learned) == puzzles == 3000
    solved_chains = sum(line["exact"] is True for line in chains)
    text_of = f"meet both bars.** {solved_chains} of {len(chains)} chains are solved, {first}"
    said.append((SHORT, f"{text_of} in the first training and one in its second."))
    text_of = f"The 6 learned models give {number(puzzles)} of {number(puzzles)} answers."
    said.append((SHORT, text_of))
    clues = [read_run(name)[1]["clues"] for name in PLAIN]
    said.append((RESULTS, f"has {sum(clues) / 6:.1f} clues as a mean."))
    small = [facts_of(runs) for runs in (LITTLE, CORNERS)]
    solved_first = sum(line["exact"] and line["trainings"] == 1 for one in small for line in one[0])
    answered = sum(model["answer"] for one in small for model in one[1])
    asked = sum(one[3] for one in small)
    text_of = f"{solved_first} of 36 chains are solved in the first training, and the 12 learned"
    said.append((RESULTS, f"{text_of} models give {number(answered)} of {number(asked)} answers."))
    said.append((SHORT, f"`corners`: {number(answered)} of {number(asked)} answers."))
    wrong = sum(model["wrong"] for model in small[1][2])
    text_of = f"model of Sudoku gives {number(wrong)} wrong grids for the {number(small[1][3])}"
    said.append((RESULTS, f"{text_of} puzzles"))
    said.append((RESULTS, f"each of these {number(wrong)} puzzles has more than one answer."))
    # The plain Sudoku of the small size: the means of both models are 0.00 in each log.
    plain = [model["guesses"] for model in small[0][1] + small[0][2]]
    assert len(plain) == 12 and set(plain) == {0.0}
    text_of = "the mean number of guesses of each model is 0.00, with the two decimals of a log."
    said.append((RESULTS, text_of))
    # The chain `naked` of the full size: 81 sites with the same 81 weights.
    for name in PLAIN:
        line = read_run(name)[0]["naked"]
        assert (line["sites"], line["weights"]) == (81, {"naked": 81 * 81})
    said.append((RESULTS, "and a training has 81 weights at the full size."))
    same = span([read_run(name)[1]["learned"]["same_run"] for name in PLAIN])
    said.append((RESULTS, f"puzzle: {same} of the 500 runs of a seed of the plain Sudoku"))
    one = [name for name in PLAIN if name != "sudoku_204"]
    text_of = f"The three chains of a run of the plain Sudoku of the full size take {minutes(one)}"
    said.append((RESULTS, f"{text_of} minutes on the graphics card (`seconds` of a log)"))
    writes = span([round(read_run(name)[0]["writes"]["seconds"] / 60) for name in one])
    said.append((RESULTS, f"`writes` takes {writes} of them."))
    said.append((RESULTS, f"Those of the seed 204 take {minutes(['sudoku_204'])} minutes."))
    text_of = f"the small size take {minutes([*LITTLE, *CORNERS])} minutes on 4 processors."
    said.append((RESULTS, text_of))
    # `exact` of a log does not read the test of a lesson: the bar reads both.
    every = [line for name in RUNS | OWN for line in read_run(name)[0].values()]
    clean = sum(line["exact"] is True and line["test_wrong_examples"] == 0 for line in every)
    assert clean == len(every) == 3 * (len(RUNS) + len(OWN))
    text_of = f"Each of the {clean} chains of these runs has no wrong state in its test."
    said.append((WORDS, text_of))
    alone = {
        size: {read_run(name)[0]["conflict"]["made"] for name in runs}
        for size, runs in (("full", PLAIN | KING | OWN), ("small", LITTLE | CORNERS))
    }
    assert alone == {"full": {324 * 10}, "small": {64 * 5}}
    text_of = "and it has the 3,240 states of one cause alone (320 at the small size, `made` of"
    said.append((SHOWN, f"{text_of} a log),"))
    # What the runs show, and what they do not.
    lessons = [
        [read_run(name)[0]["naked"]["count"]["answers"] for name in runs]
        for runs in (LITTLE, CORNERS)
    ]
    assert span(lessons[1]) == "215 to 216"
    text_of = f"A lesson has {span(lessons[0])} of them for the plain Sudoku and 215 or 216 for"
    said.append((SHOWN, f"{text_of} `corners`."))
    # The count of the test of the chain `naked` at the small size: the different answers
    # of its 400 puzzles.
    tested = [
        read_run(name)[0]["naked"]["check"]["forced"]["answers"] for name in [*LITTLE, *CORNERS]
    ]
    said.append((SHOWN, f"At the small size they are {span(tested)} different answers, and"))
    full = {read_run(name)[0]["naked"]["check"]["forced"]["answers"] for name in PLAIN}
    assert full == {400}
    seen = {
        chain: span([read_run(name)[0][chain]["test_seen"] for name in PLAIN])
        for chain in ("writes", "conflict")
    }
    text_of = f"For the chain `writes`, {seen['writes']} of the 180,000 states of a test of the"
    said.append((SHOWN, f"{text_of} plain Sudoku of the full size are states of the lesson"))
    said.append((SHOWN, f"the chain `conflict` {seen['conflict']} of 40,000."))
    return said


def sentences_of_the_counts():
    """The sentences of the text that have numbers of the logs of the two counts."""
    said = []
    full = read_lines("removal_sudoku", REMOVAL, REMOVALS["removal_sudoku"])[1]
    states, more = full[-1]["states"], full[-1]["more"]
    text_of = f"count asks for a stronger rule than the sentences in {100 * more / states:.1f}% of"
    said.append((LEFT, f"{text_of} these states of the plain Sudoku"))
    said.append((LEFT, f"of the full size ({number(more)} of {number(states)})."))
    said.append((SHORT, f"compared with them in {number(states)} states of the plain Sudoku at"))
    text_of = f"removes the same candidates in {number(states - more)} of these states and more"
    said.append((SHORT, f"{text_of} in the other {number(more)}:"))
    king = read_lines("removal_king", REMOVAL, REMOVALS["removal_king"])[1][-1]
    assert king["same"] + king["more"] == king["states"] == states and king["other"] == 0
    text_of = f"For the task `king` the numbers are {number(king['same'])} and"
    said.append((SHORT, f"{text_of} {number(king['more'])}."))
    assert full[-1]["same"] == states - more and full[-1]["other"] == 0
    assert [line["part"] for line in full[2:4]] == [2, 3]
    text_of = f"the numbers of these states by the rules: {number(full[2]['more'])} with 2 places"
    said.append((LEFT, f"{text_of} and {number(full[3]['more'])} with 3,"))
    # A state with 3 places left has 3 states with 2 of these places.
    assert full[2]["more"] == 3 * full[3]["more"] and more == 4 * full[3]["more"]
    text_of = f"the {number(more)} states are {full[3]['more']} groups of 4: a state with 3 places"
    said.append((LEFT, text_of))
    # The rule that stops a draw.
    tables = {name: read_stop(name) for name in STOPS}
    kings = [tables[f"stop_king_{seed}"][1] for seed in SEEDS]

    def last_of(some):
        return span([end for one in some for end in (one["last_orders"][0], one["last_orders"][2])])

    plain_one, knight = tables["stop_sudoku"][1], tables["stop_knight"][1]
    assert plain_one["last_orders"][0] <= plain_one["last"] <= plain_one["last_orders"][2]
    text_of = f"table changes last at {last_of([plain_one])} answers, and a lesson counts"
    said.append((STOP_HEADING, f"For the plain Sudoku the {text_of} {number(COUNTED['sudoku'])}."))
    text_of = f"For `king` the table changes last at {last_of(kings)} answers,"
    said.append((STOP_HEADING, text_of))
    text_of = f"In {100 * len(kings)} random orders of answers of the task, its table is"
    said.append((SHORT, f"{text_of} complete after {last_of(kings)}."))
    said.append((STOP_HEADING, f"{last_of([knight])} answers, in the orders of one seed,"))
    most = max(one["last_orders"][2] for one in kings)
    assert 5 < COUNTED["king"] / most < 6
    text_of = "So a lesson of `king` counts more than 5 times the answers that its table needs"
    said.append((STOP_HEADING, f"{text_of} in these orders."))
    wrong, ended = {}, {}
    for _, _, lines in tables.values():
        for line in lines:
            wrong[line["times"]] = wrong.get(line["times"], 0) + line["wrong"]
            ended[line["times"]] = ended.get(line["times"], 0) + line["stops"]
    assert ended[2] == 900
    least = min(times for times, bad in wrong.items() if not bad)
    assert least == 4 and sorted(wrong) == [2, 3, 4, 8] and wrong[8] == 0
    text_of = f"So {least} is the smallest of the four values with no wrong stop here."
    said.append((STOP_HEADING, text_of))
    text_of = f"With `times` 2, {wrong[2]} of the 900 random orders stop with a pair by chance."
    said.append((STOP_HEADING, text_of))
    said.append((STOP_HEADING, f"With 3, {wrong[3]} of the {ended[3]} orders that stop does."))
    text_of = f"With 4 and with 8, no order stops wrong: {ended[4]} and {ended[8]} orders stop."
    said.append((STOP_HEADING, text_of))
    open_orders = 100 - STOPPED["stop_knight"][2][2][1]
    assert open_orders == 100 * len(STOPPED) - ended[4] > 0
    text_of = f"With this number at 4, {ended[4]} of the 900 orders stop before the last answer"
    text_of = f"{text_of} of the script, each with the right table, and {open_orders} orders of"
    said.append((SHORT, f"{text_of} `knight` do not stop before the last answer."))
    fours = [lines[2] for name, (task, _, lines) in tables.items() if task in ("sudoku", "king")]
    stops = span([end for line in fours for end in (line["least"], line["most"])])
    # Each stop is below the number of answers that a lesson of its own task counts.
    for task, _, lines in tables.values():
        if task in ("sudoku", "king"):
            assert lines[2]["times"] == 4 and lines[2]["most"] < COUNTED[task]
    said.append((STOP_HEADING, f"Sudoku and of `king` are at {stops} answers, fewer than"))
    late = [100 - line["stops"] for line in tables["stop_knight"][2]]
    text_of = f"For `knight`, {late[2]} of 100 orders do not stop before the last of the 20,000"
    said.append((STOP_HEADING, f"{text_of} answers of the script with 4, and {late[3]} with 8."))
    # The answers of the 2,000 puzzles of a lesson give the table of its count alone.
    alone = 0
    for name in RUNS | OWN:
        for fact in facts_of_notes(name).values():
            counted = fact["answers"]
            assert counted["answers"] == 2000 < counted["together"]["answers"]
            assert counted["pairs_apart"] >= counted["together"]["pairs"]
            alone += counted["pairs_apart"] == counted["together"]["pairs"]
    runs = len(RUNS) + len(OWN)
    assert alone == 3 * runs
    text_of = f"In each of the {runs} runs, the 2,000 answers of the lesson give the table alone:"
    said.append((SHORT, text_of))
    text_of = f"In each of the {runs} runs, the answers of the 2,000 puzzles give the table alone:"
    said.append((COUNTS_ARE, text_of))
    counts = len(STOPS) + len(CHECKS)
    text_of = f"The script was corrected, and the {counts} counts ran again with it."
    said.append((COUNTS_ARE, text_of))
    return said


def facts_of_notes(name):
    """The last line of the notes of each chain of a run: the facts of its training."""
    found = {}
    for line in (FOLDER / "notes" / f"{name}.txt").read_text().splitlines():
        fact = json.loads(line).get("fact", {})
        if "chain" in fact:
            found[fact["chain"]] = fact
    assert list(found) == ["writes", "conflict", "naked"], name
    return found


# The times of seven commits of this branch, by the clock of the commits, as the text has
# them. They are copies: no file has them, `git log` of the branch does, and a test has no
# history of the branch. So a test can say that the text and the notes fit these times,
# and not that a commit has its time.
COMMITS = {
    "plan": "19:29:16", "small": "19:32:09", "corners": "20:04:13", "stop": "22:03:18",
    "counts": "23:28:13", "check": "00:05:30", "own": "03:01:11",
}
PLAN = "## 2. The plan and its bars"


def notes_of(name):
    """The times of day of the first and of the last line of the notes of a run, by the
    clock of the commits: the clock of the notes is one hour behind."""
    lines = (FOLDER / "notes" / f"{name}.txt").read_text().splitlines()
    found = []
    for line in (lines[0], lines[-1]):
        hour, rest = json.loads(line)["time"].split(":", 1)
        found.append(f"{int(hour) + 1:02d}:{rest}")
    return found


def seconds_of(time):
    """A time of day in seconds."""
    hours, minutes, seconds = (int(part) for part in time.split(":"))
    return 3600 * hours + 60 * minutes + seconds


def test_the_order_in_time_of_the_plan_and_the_runs():
    """The text says when the plan and its changes were committed, and when the runs
    started. The notes of the runs have the times of the runs: the plan was there before
    the first note of the first run, the runs of `corners` were in the plan before they
    started, and the small runs of the plain Sudoku started 21 seconds before their commit
    and long before a run had a result. The times of the commits are constants here: a
    test has no history of the branch. The logs of the counts have no time, so the test
    has nothing for the order of a count and its commit."""
    part = part_of(FOLDER / "README.md", PLAN)
    first, result = notes_of("sudoku_200")
    assert COMMITS["plan"] < first < result
    small = min(notes_of(name)[0] for name in LITTLE)
    early = seconds_of(COMMITS["small"]) - seconds_of(small)
    wait = (seconds_of(result) - seconds_of(COMMITS["small"])) // 60
    assert 0 < early < 60 and first < small and wait > 20
    corners = min(notes_of(name)[0] for name in CORNERS)
    assert result < COMMITS["corners"] < corners
    between = seconds_of(notes_of("sudoku_201")[0]) - seconds_of(result)
    assert 0 < between < 60 and seconds_of(first) - seconds_of(COMMITS["plan"]) > between
    said = [
        f"{between} seconds lie between the last note of the first run of the full size and "
        "the first note of the second one, with the 500 puzzles of the first run",
        f"the plan was committed at {COMMITS['plan']}, and the first note of the first run of "
        f"the full size is from {first}.",
        f"came into the plan at {COMMITS['small']}, {early} seconds after the first note of the "
        f"first of them, and {wait} minutes before the last note of the first run of the full "
        f"size ({result}), which comes before its result:",
        f"came into the plan at {COMMITS['corners']}, and their first note is from {corners}.",
        f"`stop_count.py` was committed at {COMMITS['stop']}, and the check of its rule came "
        f"into the plan at {COMMITS['check']} of the next day.",
        "The logs of the counts have no time: that a count ran after its commit is in no file.",
    ]
    # The check of `king`: its plan was committed before the first note of its first run,
    # and after the last note of the 24 runs.
    own = notes_of("king_300")[0]
    assert notes_of("king_205")[1] < COMMITS["own"] < own
    assert 0 < seconds_of(own) - seconds_of(COMMITS["own"]) < 240
    text_of = f"The check of `king` with seeds of its own came into the plan at {COMMITS['own']},"
    said.append(f"{text_of} and the first note of its first run is from {own}.")
    for sentence in said:
        assert part.count(sentence) == 1, sentence
    # The first counts of `king` were committed after the first note of its first run: what
    # ran before is the account of the author, and the text says so.
    began = notes_of("king_200")[0]
    assert COMMITS["stop"] < began < COMMITS["counts"]
    text_of = f"their commit ({COMMITS['counts']}) is from after the first note of the first"
    sentence = f"{text_of} run of the task ({began})."
    assert part_of(FOLDER / "README.md", SHOWN).count(sentence) == 1, sentence


def trainings_of(name):
    """The notes of the trainings of each chain of a run: the lines `state` up to the line
    `fact` of the chain, with no time of day."""
    found, states = {}, []
    for line in (FOLDER / "notes" / f"{name}.txt").read_text().splitlines():
        note = json.loads(line)
        if "state" in note:
            states.append(json.dumps(note["state"], sort_keys=True))
        elif "chain" in note.get("fact", {}):
            found[note["fact"]["chain"]], states = tuple(states), []
    assert list(found) == ["writes", "conflict", "naked"] and not states, name
    return found


def test_the_runs_of_one_seed_share_the_training_of_naked():
    """The text says that two runs with one seed are not two trainings apart. The progress
    lines of the notes of the chain `naked` (`trainings_of`) are the same in the runs of
    the two tasks of a size with one seed: its lesson with `forced` reads neither the seed
    nor the task, its weights start at 0, and the seed gives the draws of the examples.
    The lines of the two other chains are not the same. Those of `naked` of two seeds
    differ at the full size, and in one line or in none at the small size. The first
    training of `writes` fails for one seed, in both tasks of the full size, with other
    numbers of wrong states."""
    notes = {name: trainings_of(name) for name in RUNS | OWN}
    for line in notes["sudoku_200"]["naked"]:
        assert {"step", "loss", "mistakes"} <= set(json.loads(line)) and "time" not in line
    for first, second in ((PLAIN, KING), (LITTLE, CORNERS)):
        for one, other in zip(first, second, strict=True):
            assert one.rsplit("_", 1)[1] == other.rsplit("_", 1)[1]
            assert notes[one]["naked"] == notes[other]["naked"], (one, other)
            assert len(notes[one]["naked"]) > 50
            for chain in ("writes", "conflict"):
                assert notes[one][chain] != notes[other][chain], (one, other, chain)
    # At the full size the notes tell the seeds apart. At the small size they do not
    # tell each seed from each other one: a loss has four decimals.
    assert len({notes[name]["naked"] for name in PLAIN}) == len(PLAIN)
    alike = {}
    for name in LITTLE:
        alike.setdefault(notes[name]["naked"], []).append(int(name[-3:]))
    alike = [seeds for seeds in alike.values() if len(seeds) > 1]
    assert alike == [[201, 202], [203, 205]]
    apart = {}
    for size, runs in (("small", LITTLE), ("full", [*PLAIN, *OWN])):
        mine = [notes[name]["naked"] for name in runs]
        assert {len(one) for one in mine} == {68}
        apart[size] = [
            sum(one != other for one, other in zip(first, second, strict=True))
            for number, first in enumerate(mine) for second in mine[number + 1 :]
        ]
    seeds = len(PLAIN) + len(OWN)
    assert set(apart["small"]) == {0, 1} and len(apart["full"]) == seeds * (seeds - 1) // 2
    assert 0 < min(apart["full"]) < 17 and seeds == 12
    trainings = len(PLAIN) + len(LITTLE)
    assert trainings == len(RUNS) // 2 == 12
    # The last line of the notes of a chain has more than the progress: its time, for one.
    one, other = facts_of_notes("sudoku_200")["naked"], facts_of_notes("king_200")["naked"]
    assert one != other and one["answers"]["forced"] == other["answers"]["forced"]
    # The first training of `writes` of the seed 204 ends when the weights of the block
    # `writes` are whole numbers: its last progress line, before the steps start again.
    wrong = []
    for name in again_names():
        states = [json.loads(line) for line in notes[name]["writes"]]
        ends = [
            one for one, other in zip(states, states[1:], strict=False)
            if other["step"] < one["step"]
        ]
        assert len(ends) == 1 and ends[0]["part"] == "round" and ends[0]["weights"] == ["writes"]
        wrong.append(ends[0]["mistakes"])
    assert wrong[0] != wrong[1]
    pairs = [read_run(name)[0]["writes"]["together"]["pairs"] for name in again_names()]
    assert pairs[0] != pairs[1]
    for chain in ("writes", "conflict"):
        assert len({notes[name][chain] for name in RUNS}) == len(RUNS)
    again = [name for name in RUNS if read_run(name)[0]["writes"]["trainings"] > 1]
    for name in RUNS:
        assert {read_run(name)[0][chain]["trainings"] for chain in ("conflict", "naked")} == {1}
    assert again == ["sudoku_204", "king_204"]
    part = part_of(FOLDER / "README.md", SHOWN)
    said = [
        "The 68 progress lines of this chain in the notes (a step, a loss and a number of "
        "mistakes, with no time of day) are the same in the runs of the two tasks of a size "
        "with one seed.",
        f"So the {len(RUNS)} runs with the seeds 200 to 205 have {trainings} trainings of "
        f"`naked`, one for each seed and size, and the {len(RUNS) + len(OWN)} runs have "
        f"{trainings + len(OWN)}.",
        "their progress lines differ in one line of 68 or in none:",
        f"At the full size the progress lines of two of the {seeds} seeds differ in "
        f"{min(apart['full'])} lines or more.",
        "those of the seeds 201 and 202 are the same too, and those of 203 and 205.",
        "The first training of the chain `writes` fails for the seed 204 in both tasks,",
        f"{number(wrong[0])} states are wrong at that stage for the plain Sudoku and "
        f"{number(wrong[1])} for `king`,",
    ]
    for sentence in said:
        assert part.count(sentence) == 1, sentence
    part = part_of(FOLDER / "README.md", RESULTS)
    half = len(LITTLE)
    sentence = f"{half} of the {2 * half} trainings of `naked` are repeats of the other {half}"
    assert part.count(sentence) == 1, sentence
    runs = len(RUNS) + len(OWN)
    text_of = f"In each of the {runs} runs, the learned table of `naked` is the hand-written"
    sentence = f"{text_of} table ({trainings + len(OWN)} trainings, not {runs}: section 4)"
    assert part.count(sentence) == 1, sentence
    for name in RUNS | OWN:
        assert read_run(name)[0]["naked"]["reference"] == {"naked": True}


def again_names():
    """The runs whose chain `writes` takes a second training."""
    return [name for name, chain in TRAININGS if chain == "writes"]


def sentences_of_the_king():
    """The sentences of the text that have numbers of the logs of the runs of the task
    `king`, each with the part of the text that has it."""
    said = []
    chains, learned, hand, puzzles = facts_of(KING)
    first = sum(line["trainings"] == 1 for line in chains)
    assert [key for key in TRAININGS if key[0] in KING] == [("king_204", "writes")]
    assert len(chains) == 18 and sum(line["exact"] is True for line in chains) == 18
    text_of = f"Each of the {len(chains)} chains is solved: {first} in the first training, and"
    said.append((RESULTS, f"{text_of} the chain `writes` of the seed 204 in its second one,"))
    text_of = f"at a corner. {len(chains)} of {len(chains)} chains are solved, {first} in the"
    said.append((SHORT, f"{text_of} first training and one in its second."))
    tables = {tuple(line["together"].values()) for line in chains}
    assert tables == {(18_000, SHARED + KING_PAIRS, KING_PAIRS)}
    text_of = f"the count has {number(SHARED + KING_PAIRS)} pairs: the {number(SHARED)} pairs of"
    said.append((RESULTS, f"{text_of} the causes and the {KING_PAIRS} pairs of the rule of the"))
    answers = sum(one["answer"] for one in learned)
    bad = sum(one["wrong"] for one in learned) + puzzles - sum(one["stopped"] for one in learned)
    assert (answers, bad) == (puzzles, 0)
    text_of = f"{number(answers)} answers, no wrong grid, and no run that does not stop."
    said.append((RESULTS, text_of))
    clues = [read_run(name)[1]["clues"] for name in KING]
    said.append((RESULTS, f"A puzzle of the task has {sum(clues) / 6:.1f} clues as a mean."))
    assert sum(one["wrong"] for one in hand) == puzzles and not sum(one["answer"] for one in hand)
    said.append((RESULTS, f"gives a wrong grid for each of the {number(puzzles)} puzzles"))
    text_of = f"{means(learned)} guesses for a puzzle as a mean, against {means(hand)}."
    said.append((RESULTS, text_of))
    spreads = [one["spread"] for one in learned]
    half, nine = (span([one[key] for one in spreads]) for key in ("half", "nine_of_ten"))
    most = max(one["most"] for one in spreads)
    text_of = f"half of the 500 runs of a seed take {half} guesses or fewer, 9 of 10 take {nine}"
    said.append((RESULTS, f"{text_of} or fewer, and the longest run of the six seeds takes"))
    said.append((RESULTS, f"takes {number(most)} guesses (`spread` of a log)."))
    one = [name for name in KING if name != "king_204"]
    text_of = f"Those of a run of the task `king` take {minutes(one)} minutes, and those of its"
    said.append((RESULTS, f"{text_of} seed 204 take {minutes(['king_204'])}."))
    text_of = f"The 6 learned models give {number(answers)} of {number(puzzles)} answers, where"
    said.append((SHORT, f"{text_of} the hand-written model of Sudoku gives none."))
    return said


# The runs of the models on the puzzles of the six runs of the check, as `KING_RUNS`.
OWN_RUNS = {
    "king_300": (15.67, 42.85, (22, 96, 629)),
    "king_310": (15.48, 42.96, (21, 96, 741)),
    "king_320": (15.46, 41.77, (20, 89, 689)),
    "king_330": (15.36, 45.28, (19, 96, 1129)),
    "king_340": (15.51, 39.16, (20, 85, 657)),
    "king_350": (15.62, 41.11, (19, 103, 622)),
}


def test_the_check_of_the_task_king_with_seeds_of_its_own():
    """The six runs of the check meet the two bars, with seeds that no earlier run of the
    project has. The seeds are 10 apart: a test draws its states with the seed 5 more and
    the states with few candidates with 3 more, so no run of the check repeats a draw of
    another run. Two draws can still have a state in common. No training of the check is
    a training of another run: the progress lines of each chain are other lines than
    those of each other run of the full size. The lesson of `naked` and the states of one
    cause alone are those of each run of the full size."""
    assert list(OWN_RUNS) == list(OWN)
    check_king(OWN_RUNS)
    assert not set(OWN_SEEDS) & set(SEEDS)
    every = sorted(SEEDS + OWN_SEEDS)
    near = [(one, other) for one in OWN_SEEDS for other in every if 0 < abs(one - other) < 10]
    assert not near
    # No log of another experiment has a command with one of these seeds. A log starts
    # with its command, so this reads what ran, also from a loop of a script of runs.
    commands = 0
    for path in sorted((FOLDER.parent).glob("*/logs/*.log")):
        if path.parent.parent != FOLDER:
            with path.open() as lines:
                first = lines.readline()
            commands += first.startswith("$ ")
            found = re.findall(r"\bseeds?=([0-9,]+)", first)
            used = {int(seed) for one in found for seed in one.split(",") if seed}
            assert not used & set(OWN_SEEDS), path
    assert commands > 100
    # What each run of the full size has again: the lesson of `naked`, and the states of
    # one cause alone of `conflict`.
    lessons = {
        json.dumps(read_run(name)[0]["naked"]["count"], sort_keys=True) for name in PLAIN | OWN
    }
    assert len(lessons) == 1
    assert {read_run(name)[0]["conflict"]["made"] for name in PLAIN | KING | OWN} == {3240}
    notes = {name: trainings_of(name) for name in PLAIN | KING | OWN}
    for chain in ("writes", "conflict", "naked"):
        for name in OWN:
            others = [notes[other][chain] for other in notes if other != name]
            assert notes[name][chain] not in others, (name, chain)
    later = [
        (name, chain) for name in OWN for chain, line in read_run(name)[0].items()
        if line["trainings"] > 1
    ]
    assert later == OWN_LATER == [key for key in TRAININGS if key[0] in OWN]


# The chains of the check that take more than one training.
OWN_LATER = []


def sentences_of_the_own():
    """The sentences of the text that have numbers of the logs of the check of the task
    `king`, each with the part of the text that has it."""
    said = []
    chains, learned, hand, puzzles = facts_of(OWN)
    solved_chains = sum(line["exact"] is True for line in chains)
    first = sum(line["trainings"] == 1 for line in chains)
    assert solved_chains == len(chains) == first == 18
    said.append((RESULTS, f"Each of their {len(chains)} chains is solved in its first training."))
    answers = sum(one["answer"] for one in learned)
    bad = sum(one["wrong"] for one in learned) + puzzles - sum(one["stopped"] for one in learned)
    assert (answers, bad) == (puzzles, 0) and puzzles == 3000
    text_of = f"The 6 learned models of the check give {number(answers)} of their"
    said.append((RESULTS, f"{text_of} {number(puzzles)} answers,"))
    assert sum(one["wrong"] for one in hand) == puzzles and not sum(one["answer"] for one in hand)
    text_of = f"A learned model of the check takes {means(learned)} guesses for a puzzle as a"
    said.append((RESULTS, f"{text_of} mean, against {means(hand)}."))
    seen = [
        read_lines(name, OVERLAP, given)[1][0] for name, given in OWN_OVERLAPS.items()
    ]
    assert {(line["answers_seen"], line["check_seen"]) for line in seen} == {(0, 0)}
    # A count of the overlap reads the lesson, the test and the count of its own run.
    assert {line["different"][0] for line in seen} == {500} and len(seen) == 6
    text_of = "None of the 500 answers of a run is an answer of the lesson of that run, of its"
    said.append((RESULTS, f"{text_of} test or of its count"))
    spent = minutes(OWN)
    said.append((RESULTS, f"The chains of a run of the check take {spent} minutes."))
    met = sum(
        all(line["exact"] is True for line in read_run(name)[0].values())
        and read_run(name)[1]["learned"]["answer"] == 500
        for name in OWN
    )
    text_of = f"A check with six seeds of its own came after a review: {met} of 6 runs meet"
    said.append((SHORT, f"{text_of} both bars (section 3)."))
    return said


MAIN = "### The three new targets of Sudoku in one model, and a new task of a known form"


def test_the_part_of_the_main_text():
    """The part of the main text on this experiment has the numbers of the logs, and the
    list of the tests of the main text has the number of the tests of this file."""
    path = FOLDER.parents[1] / "README.md"
    part = part_of(path, MAIN)
    said = []
    for runs in (PLAIN, KING):
        chains, learned, _, puzzles = facts_of(runs)
        assert sum(line["exact"] is True for line in chains) == len(chains) == 18
        assert sum(one["answer"] for one in learned) == puzzles == 3000
        # The size of a run: the cells of the count of its chain `naked`.
        assert {read_run(name)[0]["naked"]["count"]["places"] for name in runs} == {81}
    later = [key for key, count in TRAININGS.items() if count == 2]
    assert later == [("sudoku_204", "writes"), ("king_204", "writes")] and len(TRAININGS) == 2
    text_of = "6 of 6 runs at 81 cells meet both bars. 18 of 18 chains are solved, one"
    text_of = f"{text_of} of them in its second training, and the 6 learned models give 3,000 of"
    said.append(f"{text_of} 3,000 answers.")
    text_of = "For each seed, the mean number of guesses is that of the hand-written model, with"
    said.append(f"{text_of} the two decimals of a log.")
    for name in PLAIN:
        told = read_run(name)[1]
        assert told["learned"]["guesses"] == told["sudoku"]["guesses"]
    small = [facts_of(runs) for runs in (LITTLE, CORNERS)]
    assert all(line["exact"] is True for one in small for line in one[0])
    answered = sum(model["answer"] for one in small for model in one[1])
    assert answered == sum(one[3] for one in small)
    text_of = "12 of 12 runs at 16 cells meet both bars too, 6 of them for a task with a pair"
    said.append(f"{text_of} rule: {number(answered)} of {number(answered)} answers.")
    _, learned, hand, puzzles = facts_of(KING)
    assert sum(one["wrong"] for one in hand) == puzzles
    text_of = "6 of 6 runs meet both bars: 18 of 18 chains are solved, one of them in its second"
    text_of = f"{text_of} training, and the 6 learned"
    text_of = f"{text_of} models give {number(sum(one['answer'] for one in learned))}"
    said.append(f"{text_of} of {number(puzzles)} answers with no wrong grid.")
    last = read_lines("removal_sudoku", REMOVAL, REMOVALS["removal_sudoku"])[1][-1]
    assert last["same"] + last["more"] == last["states"] and last["other"] == 0
    text_of = f"removes the same candidates in {number(last['same'])} of"
    text_of = f"{text_of} {number(last['states'])} states of one cause of the plain Sudoku, and"
    said.append(f"{text_of} more in the other {number(last['more'])}:")
    stops = {name: read_stop(name) for name in STOPS}
    kings = [stops[f"stop_king_{seed}"][1]["last_orders"] for seed in SEEDS]
    ends = span([end for one in kings for end in (one[0], one[2])])
    text_of = f"is complete after {ends} answers, in {100 * len(kings)} random orders of the"
    said.append(f"{text_of} answers of six seeds.")
    # The rule with `times` 4, which is the third value of a log: the orders that stop,
    # the wrong stops among them, and the orders of `knight` that do not stop.
    fours = {name: lines[2] for name, (_, _, lines) in stops.items()}
    assert {line["times"] for line in fours.values()} == {4}
    assert sum(line["wrong"] for line in fours.values()) == 0
    ended = sum(line["stops"] for line in fours.values())
    orders = 100 * len(fours)
    text_of = f"{ended} of {orders} orders stop before the last answer of their count, none"
    said.append(f"{text_of} with a wrong table.")
    checks = {name: read_stop(name)[2][2] for name in CHECKS}
    assert {line["times"] for line in checks.values()} == {4}
    assert sum(line["wrong"] for line in checks.values()) == 0
    ended = sum(line["stops"] for line in checks.values())
    said.append(f"none of its {number(ended)} stops is wrong.")
    late = 200 - fours["stop_knight"]["stops"] - checks["stop_check_knight_1"]["stops"]
    assert stops["stop_knight"][1]["answers"] == 20_000
    text_of = f"For the earlier task `knight`, {late} of 200 orders do not stop before the last"
    said.append(f"{text_of} of 20,000 answers.")
    chains, learned, _, puzzles = facts_of(OWN)
    first = sum(line["exact"] is True and line["trainings"] == 1 for line in chains)
    text_of = "Six more runs of `king`, with seeds that no other run has, meet both bars too:"
    text_of = f"{text_of} {first} of {len(chains)} chains in the first training, and"
    answered = number(sum(one["answer"] for one in learned))
    said.append(f"{text_of} {answered} of {number(puzzles)} answers.")
    said.append("`experiments/targets_at_once/README.md` has the runs.")
    for sentence in said:
        assert part.count(sentence) == 1, sentence
    names = [name for name in globals() if name.startswith("test_")]
    assert len(names) == 13
    flat = flat_of(path)
    text_of = "Thirteen tests read the logs, the notes or the text of"
    text_of = f"{text_of} `experiments/targets_at_once/`."
    assert flat.count(text_of) == 1
    lines = path.read_text().splitlines()
    first = lines.index(MAIN)
    last = lines.index("## Tests")
    assert first < last and not [line for line in lines[first:last] if len(line) > 100]


CHECK_HEADING = "### The check of the rule with other seeds"


def sentences_of_the_check():
    """The sentences of the text that have numbers of the 17 counts of the check of the
    rule, each with the part of the text that has it."""
    said = []
    found = {name: read_stop(name) for name in CHECKS}
    wrong, ended = {}, {}
    for _, _, lines in found.values():
        for line in lines:
            wrong[line["times"]] = wrong.get(line["times"], 0) + line["wrong"]
            ended[line["times"]] = ended.get(line["times"], 0) + line["stops"]
    orders = 100 * len(found)
    assert (wrong[3], wrong[4], wrong[8]) == (0, 0, 0)
    text_of = f"{number(ended[4])} of the {number(orders)} orders stop before the last answer,"
    said.append(f"{text_of} and each stop has the table of the task.")
    text_of = f"The same holds with 3 ({number(ended[3])} orders stop) and with 8"
    said.append(f"{text_of} ({number(ended[8])}).")
    said.append(f"With 2, {wrong[2]} of {number(ended[2])} stops are wrong.")
    sets = [len(seeds) for seeds in CHECK_SEEDS.values()]
    assert sets == [5, 5, 6, 1]
    said.append(f"has {sum(sets)} sets: 5, 5, 6 and 1.")

    def most_of(names):
        return max(read_stop(name)[1]["last_orders"][2] for name in names)

    # The largest last change of a random order: the check, and the first counts.
    most = {
        task: (
            most_of([f"stop_check_{task}_{seed}" for seed in seeds]),
            most_of([name for name, given in STOPS.items() if f"task={task} " in given]),
        )
        for task, seeds in CHECK_SEEDS.items()
    }
    later = [task for task, (check, first) in most.items() if check > first]
    assert later == ["corners", "sudoku", "knight"]
    both = {task: f"{number(check)} ({number(first)})" for task, (check, first) in most.items()}
    text_of = f"at up to {number(most['corners'][0])} answers (first counts:"
    text_of = f"{text_of} {number(most['corners'][1])}), for the plain Sudoku at up to"
    said.append(f"{text_of} {both['sudoku']}, and for `knight` at up to {both['knight']}.")
    said.append(f"For `king` the largest number is {both['king']}.")
    assert most["knight"][0] < COUNTED["knight"] < 2 * most["knight"][0]
    text_of = f"A lesson of `knight` counts {number(COUNTED['knight'])} answers, which is less"
    said.append(f"{text_of} than 2 times {number(most['knight'][0])}.")
    four = found["stop_check_knight_1"][2][2]
    assert four["times"] == 4 and four["stop"] is None
    text_of = f"With 4, {100 - four['stops']} of the 100 orders of `knight` do not stop before"
    said.append(f"{text_of} the last of the 20,000 answers of the script,")
    last = found["stop_check_knight_1"][1]["last"]
    assert 4 * last > 20_000 > COUNTED["knight"]
    said.append(f"4 times its last change is {number(4 * last)} answers.")
    # Each order that does not stop with 4 is an order of `knight`.
    for name, (_, _, lines) in found.items():
        assert lines[2]["times"] == 4 and (lines[2]["stops"] == 100 or "knight" in name)
    corners = [f"stop_check_corners_{seed}" for seed in CHECK_SEEDS["corners"]]
    different = {found[name][1]["different"] for name in corners}
    assert different == {read_stop("stop_corners")[1]["different"]} == {216}
    said.append("The five sets of `corners` have the same 216 different answers each,")
    more = [number(COUNTED[task] - 2000) for task in ("sudoku", "corners")]
    assert set(CHECK_SEEDS["sudoku"]) | set(CHECK_SEEDS["corners"]) <= set(SEEDS)
    assert not (set(CHECK_SEEDS["king"]) | set(CHECK_SEEDS["knight"])) & set(SEEDS)
    said.append(f"their first {more[0]} and {more[1]} answers are the answers")
    text_of = f"{number(ended[4])} of its {number(orders)} orders stop, none with a wrong table,"
    text_of = f"{text_of} and {orders - ended[4]} orders of `knight` do not stop before the last"
    short = (SHORT, f"{text_of} answer.")
    return [*((CHECK_HEADING, sentence) for sentence in said), short]


def removal_rows():
    """The rows of the table of the text on the count against the sentence: one for a log."""
    names = {
        "removal_small": ("plain Sudoku", "small"), "removal_sudoku": ("plain Sudoku", "full"),
        "removal_king": ("`king`", "full"),
    }
    made = []
    for name, (task, size) in names.items():
        last = read_lines(name, REMOVAL, REMOVALS[name])[1][-1]
        cells = [f"`{name}`", task, size]
        cells += [number(last[key]) for key in ("states", "same", "more", "candidates_more")]
        made.append("| " + " | ".join(cells) + " |")
    return made


def test_the_numbers_of_the_text():
    """The text of the experiment has the numbers of the logs: its three tables, each
    under its heading and with its rows in the order of the script, and the numbers of
    its sentences. Each sentence is in its part of the text, and there once."""
    path = FOLDER / "README.md"
    text, flat = path.read_text(), flat_of(path)
    assert table_under(text, HEADING) == [TABLE, "|" + "---|" * 12, *rows()]
    assert table_under(text, LEFT) == [REMOVAL_TABLE, "|" + "---|" * 7, *removal_rows()]
    assert table_under(text, STOP_HEADING) == [STOP_TABLE, "|" + "---|" * 10, *stop_rows()]
    assert table_under(text, CHECK_HEADING) == [CHECK_TABLE, "|" + "---|" * 10, *check_rows()]
    said = sentences_of_the_runs() + sentences_of_the_counts() + sentences_of_the_king()
    said += sentences_of_the_check() + sentences_of_the_own()
    for begin, sentence in said:
        assert flat.count(sentence) == 1, sentence
        assert part_of(path, begin).count(sentence) == 1, (begin, sentence)
    assert not [line for line in text.splitlines() if len(line) > 100 and line[0] != "|"]
