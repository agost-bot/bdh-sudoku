"""Tests of the logs and of the text of the experiment `experiments/targets_at_once`: the
runs with the three new targets of Sudoku at once, for the plain Sudoku and for the task
`king`."""

import json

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
# The facts that a line of a chain has with the arguments `marks` and `forced`.
MORE = ("made", "sites")


def read_run(name):
    """Return the lines of the three chains of a log, by their names, and its line of the
    runs of the two models. A log has one seed: that of its name."""
    ((seed, found),) = read_learn(FOLDER, name, RUNS[name], LEARN).items()
    assert seed == int(name[-3:]) and seed in SEEDS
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
    assert lines == wanted
    assert "*" not in text and text.splitlines()[0] == "#!/usr/bin/env bash"
    assert "export" not in text and "unset" not in text
    every = set(RUNS) | set(OVERLAPS) | set(REMOVALS) | set(STOPS)
    assert {path.stem for path in (FOLDER / "logs").glob("*.log")} == every
    assert len(every) == 24 + 12 + 3 + 9
    assert {path.stem for path in (FOLDER / "notes").glob("*.txt")} == set(RUNS)
    for name, given in OVERLAPS.items():
        first = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()[0]
        assert first == f"{START}{OVERLAP} {given}"
    for script, logs in ((REMOVAL, REMOVALS), (STOP, STOPS)):
        for name, given in logs.items():
            first = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()[0]
            assert first == f"{START}{script} {given}"
    # The notes of a run have the facts of its three chains, and each fact that a line of
    # the log has too is the same.
    for name, given in RUNS.items():
        check_notes(FOLDER, name, given, read_run(name)[0], MORE)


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
# module stopped the first training of this one at the stage of its block `writes`.
TRAININGS = {("sudoku_204", "writes"): 2}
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
    assert SHARED == 10_206
    guesses = []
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
        guesses.append(learned["guesses"])
    assert len(guesses) == 6
    chains = read_run("sudoku_204")[0]
    assert chains["writes"]["tried"][0] == {"stopped": "the stage of writes", "fits": False}


# The runs of the models on the 500 puzzles of a run of the task `king`: the mean number
# of guesses of the hand-written model of Sudoku and of the learned model, and how the
# guesses of the learned model spread: half of the runs, 9 of 10 and each run take this
# number or fewer.
KING_RUNS = {
    "king_200": (15.56, 42.4, (19, 93, 1133)),
}


def test_the_runs_of_the_task_king():
    """The two bars for the task `king`: each of the 18 chains is solved, and each of the
    6 learned models gives the answer of each of its 500 puzzles. The table of the count
    has the pairs of the causes and those of the rule of the task, and no other pair. The
    hand-written model of Sudoku gives a wrong grid for each puzzle."""
    assert KING_PAIRS == 504 and list(KING_RUNS) == list(KING)
    together = {"answers": 18_000, "pairs": SHARED + KING_PAIRS, "outside": KING_PAIRS}
    for name, (before, after, places) in KING_RUNS.items():
        check_chains(name, "full", 324, together, 2000)
        _, runs = read_run(name)
        assert (runs["puzzles"], runs["share"]) == (500, 0.0) and 19.2 < runs["clues"] < 19.4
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
        # A few long runs carry the mean of the learned model: it is above the middle run.
        assert before < after and half < after < nine < most


def test_the_puzzles_of_the_runs_of_the_full_size_are_new():
    """The 500 puzzles of a run of the full size are new for its training: none of their
    answers is an answer of the lesson, of its test or of the count. The puzzles of the
    task `king` have fewer clues than each puzzle of a lesson."""
    for task, more, runs in (("sudoku", 6000, PLAIN), ("king", 16_000, KING)):
        for seed in SEEDS:
            name = f"overlap_{task}_{seed}"
            head, (line,) = read_lines(name, OVERLAP, OVERLAPS[name])
            text = f"full size, task {task}, seed {seed}, lesson 2000, compare 500, share 0.0"
            assert head == f"{text}, together {more}"
            mine = dict(part.split("=") for part in OVERLAPS[name].split())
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
    assert pairs[1] + threes[1] == 3888 and pairs[2] + threes[2] == 23_328
    # One neuron for each state with 3 places left would hold the rule: it is on in that
    # state and in the 3 states with 2 of the 3 places.
    assert pairs[1] + threes[1] == 4 * threes[1] == 4 * 972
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
            assert most - 5 <= DIFFERENT[name] <= most
            check_chains(name, "small", 64, together, DIFFERENT[name])
            _, told = read_run(name)
            assert (told["puzzles"], told["share"]) == (2000, 0.0)
            every = {"stopped": 2000, "grid": 2000}
            learned = dict(told["learned"])
            assert 0 <= learned.pop("same_run") <= 2000
            right = every | {"answer": 2000, "wrong": 0}
            if task == "sudoku":
                # A puzzle of the plain Sudoku of this size needs no guess.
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
    given = dict(part.split("=") for part in STOPS[name].split())
    count, step, _ = STOPPED[name]
    head, (table, *lines) = read_lines(name, STOP, STOPS[name])
    text = f"{given['size']} size, task {given['task']}, seed {given['seed']}"
    assert head == f"{text}, answers {count}, orders 100, step {step}"
    assert given.get("step", "50") == str(step) and given["answers"] == str(count)
    assert table.pop("draw_seconds") > 0 and lines[-1].pop("seconds") > 0
    assert (table["answers"], table["orders"]) == (count, 100)
    return given["task"], table, lines


def test_the_counts_of_the_rule_that_stops_the_draw():
    """The logs of `stop_count.py`. The table of all the answers of a count is the table
    of the runs of its task. It changes last at far fewer answers than a person gave the
    count of a lesson, in the order of the draw and in each of 100 random orders. The
    rule stops some orders with a pair by chance for `times` 2 or 3, and none for 4 or 8."""
    assert list(STOPPED) == list(STOPS)
    # The answers of the count of a lesson of each task: its 2,000 and those of `together`.
    given = {"corners": 4000, "sudoku": 8000, "knight": 18_000, "king": 18_000}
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


STOP_HEADING = "## 6. The number of answers of the count of the pairs"
STOP_TABLE = (
    "| Log | Task | Answers of the script | Answers that a lesson counts | "
    "Last change of the table, order of the draw | Last change, 100 orders | "
    "Wrong stops with `times` 2 | 3 | 4 | 8 |"
)
# The task of each log of `stop_count.py` as the text writes it, and the answers that a
# lesson of the task counts: the lesson of the runs, and for `knight` the lesson of
# `experiments/never_both_learned`.
TASKS = {
    "corners": ("`corners`, small size", 4000), "sudoku": ("plain Sudoku", 8000),
    "knight": ("`knight`", 18_000), "king": ("`king`", 18_000),
}


def stop_rows():
    """The rows of the table of the text on the rule that stops a draw: one for a log."""
    made = []
    for name in STOPS:
        task, table, lines = read_stop(name)
        cells = [
            f"`{name}`", TASKS[task][0], number(table["answers"]), number(TASKS[task][1]),
            number(table["last"]), span(table["last_orders"]),
            *(f"{line['wrong']} of {line['stops']}" for line in lines),
        ]
        made.append("| " + " | ".join(cells) + " |")
    return made


# The parts of the text of the experiment.
RESULTS, SHOWN, LEFT, LIMITS = (
    HEADING, "## 4. What the runs show, and what they do not",
    "## 5. The sentence that is left, and what a count gives in its place",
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
    clues = [read_run(name)[1]["clues"] for name in PLAIN]
    said.append((RESULTS, f"has {sum(clues) / 6:.1f} clues as a mean."))
    small = [facts_of(runs) for runs in (LITTLE, CORNERS)]
    solved_first = sum(line["exact"] and line["trainings"] == 1 for one in small for line in one[0])
    answered = sum(model["answer"] for one in small for model in one[1])
    asked = sum(one[3] for one in small)
    text_of = f"{solved_first} of 36 chains are solved in the first training, and the 12 learned"
    said.append((RESULTS, f"{text_of} models give {number(answered)} of {number(asked)} answers."))
    wrong = sum(model["wrong"] for model in small[1][2])
    text_of = f"the hand-written model of Sudoku gives {number(wrong)} wrong grids for the"
    said.append((RESULTS, f"{text_of} {number(small[1][3])} puzzles"))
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
    # What the runs show, and what they do not.
    different = [span([DIFFERENT[name] for name in runs]) for runs in (LITTLE, CORNERS)]
    assert different[1] == "215 to 216"
    text_of = f"A lesson has {different[0]} of them for the plain Sudoku and 215 or 216 for"
    said.append((SHOWN, f"{text_of} `corners`."))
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
    full = REMOVED["removal_sudoku"][1]
    states = sum(part[0] for part in full)
    more = sum(part[1] for part in full)
    text_of = f"count asks for a stronger rule than the sentence in {100 * more / states:.1f}% of"
    said.append((LEFT, f"{text_of} these states of the plain Sudoku"))
    said.append((LEFT, f"of the full size ({number(more)} of {number(states)})."))
    text_of = f"the numbers of these states by the rules: {number(full[2][1])} with 2 places and"
    said.append((LEFT, f"{text_of} {number(full[3][1])} with 3,"))
    # The rule that stops a draw.
    tables = {name: read_stop(name) for name in STOPS}
    kings = [tables[f"stop_king_{seed}"][1] for seed in SEEDS]

    def last_of(some):
        return span([end for one in some for end in (one["last_orders"][0], one["last_orders"][2])])

    plain_one, knight = tables["stop_sudoku"][1], tables["stop_knight"][1]
    assert plain_one["last_orders"][0] <= plain_one["last"] <= plain_one["last_orders"][2]
    text_of = f"table changes last at {last_of([plain_one])} answers."
    said.append((STOP_HEADING, f"For the plain Sudoku the {text_of}"))
    text_of = f"For `king` the table changes last at {last_of(kings)} answers,"
    said.append((STOP_HEADING, text_of))
    said.append((STOP_HEADING, f"{last_of([knight])} answers, in the orders of one seed,"))
    most = max(one["last_orders"][2] for one in kings)
    assert 5 < 18_000 / most < 6
    said.append((STOP_HEADING, "is more than 5 times what `king` needs in these orders."))
    wrong, ended = {}, {}
    for _, _, lines in tables.values():
        for line in lines:
            wrong[line["times"]] = wrong.get(line["times"], 0) + line["wrong"]
            ended[line["times"]] = ended.get(line["times"], 0) + line["stops"]
    assert (wrong[4], wrong[8]) == (0, 0) and ended[2] == 900
    text_of = f"With `times` 2, {wrong[2]} of the 900 random orders stop with a pair by chance."
    said.append((STOP_HEADING, text_of))
    said.append((STOP_HEADING, f"With 3, {wrong[3]} of the {ended[3]} orders that stop does."))
    text_of = f"With 4 and with 8, no order stops wrong: {ended[4]} and {ended[8]} orders stop."
    said.append((STOP_HEADING, text_of))
    fours = [lines[2] for name, (task, _, lines) in tables.items() if task in ("sudoku", "king")]
    stops = span([end for line in fours for end in (line["least"], line["most"])])
    assert max(line["most"] for line in fours) < 18_000
    said.append((STOP_HEADING, f"Sudoku and of `king` are at {stops} answers, fewer than"))
    late = [100 - line["stops"] for line in tables["stop_knight"][2]]
    text_of = f"For `knight`, {late[2]} of 100 orders do not stop within the 20,000 answers of the"
    said.append((STOP_HEADING, f"{text_of} script with 4, and {late[3]} with 8."))
    return said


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
    said = sentences_of_the_runs() + sentences_of_the_counts() + sentences_of_the_king()
    for begin, sentence in said:
        assert flat.count(sentence) == 1, sentence
        assert part_of(path, begin).count(sentence) == 1, (begin, sentence)
    assert not [line for line in text.splitlines() if len(line) > 100 and line[0] != "|"]
