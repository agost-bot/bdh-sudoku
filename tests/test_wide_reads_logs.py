"""Tests of the logs and of the texts of the experiment `experiments/wide_reads`: the
numbers of its `README.md`, and of the part of the main README, are those of the logs."""

import json

import pytest

from bdh_sudoku.backtracking import inner, shared
from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "wide_reads"
SEEDS = [30, 31, 32, 33, 34, 35]
# The chains of each task, the name of its comparison in a line, and the count of the same
# guesses or moves.
TASKS = {
    "sat": (("values", "conflict", "writes", "can_branch"), "formulas", "same_guesses"),
    "maze": (("moves", "arrived"), "mazes", "same_moves"),
}
LOGS = [f"{task}_{size}_{reads}" for reads in ("wide", "own") for task in TASKS
        for size in ("small", "full")]
CHECKS = ("examples", "test_examples", "teacher_examples", "teacher_test_examples")
# The groups more of each block by the rule, as the text has them.
MORE = {
    "sat": {
        "free": ["tight", "decide", "undecide"],
        "force": ["alive", "tight", "decide", "undecide"],
        "pick": ["alive", "tight", "decide", "undecide"],
        "empty": ["alive", "force", "decide", "undecide", "pick"],
        "sound": ["alive", "tight", "force", "decide", "undecide", "pick"],
        "writes": ["alive", "tight", "pick"],
        "can_branch": ["alive", "tight", "force", "decide", "undecide"],
    },
    "maze": {
        "option": ["arrive"],
        "move": ["here", "free", "arrive"],
        "can_move": ["here", "free", "arrive"],
        "enters": ["here", "free", "arrive"],
        "arrived": ["here", "free"],
    },
}


def read(name):
    """Return the parts of a log: its command, its head, what each block reads, the line
    of the comparison of the hand-written model, and the trainings of each seed. A
    training is the lines of its chains and the line of its model."""
    return read_from(name)


def read_from(name):
    """Return the parts of `read` for a log of the folder of the logs, or of a folder in it."""
    command, head, reads, hand, *lines = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
    rows = [json.loads(line) for line in lines]
    seeds, chains = {}, []
    for row in rows:
        one = seeds.setdefault(row["seed"], {"trainings": []})
        if "chain" in row:
            chains.append(row)
        elif row.get("model") == "hand":
            one["hand"] = row
        elif row.get("model") == "learned":
            one["trainings"].append((chains, row))
            chains = []
        else:
            assert set(row) == {"seed", "accepted"} and "accepted" not in one
            one["accepted"] = row["accepted"]
    assert not chains
    return command, head, json.loads(reads)["reads"], json.loads(hand), seeds


def number(count):
    """A whole number as the texts have it."""
    return f"{count:,}"


@pytest.fixture(scope="module")
def logs():
    """Each log of the folder, by its name."""
    return {name: read(name) for name in LOGS}


@pytest.mark.parametrize("name", LOGS)
def test_the_lines_of_a_log(name, logs):
    """A log is a run of `runs.sh` with six seeds. Each seed has trainings until one is
    accepted: a training is accepted if each chain is solved and each run is good."""
    task, size, reads = name.split("_")
    chains, key, same = TASKS[task]
    command, head, told, hand, seeds = logs[name]
    start = "$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python "
    assert command == (
        f"{start}train.py task={task} size={size} reads={reads} seeds=30,31,32,33,34,35 "
        "device=cuda compare=2000 threads=4"
    )
    runs_text = " ".join((FOLDER / "runs.sh").read_text().replace("\\\n", " ").split())
    assert f"./run.sh {name} {command[len(start):]}" in runs_text
    assert runs_text.count("./run.sh ") == len(LOGS)
    assert head == (
        f"task {task}, {size} size, reads {reads}, tries 8, runs 200, device cuda, "
        "lesson 2000, compare 2000"
    )
    assert {block: one["more"] for block, one in told.items()} == {
        block: groups if reads == "wide" else [] for block, groups in MORE[task].items()
    }
    # The hand-written model gives the answer of the program for each problem.
    assert hand["model"] == "hand" and "seed" not in hand
    for one in hand[key]:
        assert one["stopped"] == one["same_answer"] == one[same] == one[key] == 2000
    assert list(seeds) == SEEDS
    for seed, one in seeds.items():
        assert one["hand"] == {"seed": seed, "model": "hand", "runs": 200, "good": 200}
        trainings = one["trainings"]
        assert 1 <= len(trainings) <= 8
        for place, (lines, model) in enumerate(trainings, start=1):
            assert [line["chain"] for line in lines] == list(chains)
            assert all(line["seed"] == seed and line["training"] == place for line in lines)
            assert (model["seed"], model["training"]) == (seed, place)
            solved = sum(line["exact"] for line in lines)
            assert model["solved"] == solved
            good = solved == len(chains) and model["good"] == model["runs"] == 200
            assert model["accepted"] == good
            # Only the last training of a seed is accepted.
            assert model["accepted"] == (place == one["accepted"])
            assert place == len(trainings) or not model["accepted"]
            if reads == "own":
                assert model.get("more", {}) == {}
        assert one["accepted"] in (None, len(trainings))


def facts_of(log):
    """Return the counts of a log for the texts."""
    task = "sat" if "formulas" in log[3] else "maze"
    chains, key, same = TASKS[task]
    out = {"first": [], "trainings": 0, "accepted": 0, "rejected": [], "examples": 0, "wrong": 0}
    out |= {"problems": 0, "same_answer": 0, "same": 0, "more": [], "descents": 0}
    for seed, one in log[4].items():
        out["first"].append(one["accepted"])
        for lines, model in one["trainings"]:
            out["trainings"] += 1
            assert model["solved"] == len(chains)
            examples = sum(line[check] for line in lines for check in CHECKS)
            wrong = sum(
                line[check.replace("examples", "wrong_examples")]
                for line in lines
                for check in CHECKS
            )
            out["examples"] += examples
            out["wrong"] += wrong
            out["descents"] += sum(line["trainings"] for line in lines)
            compared = model[key]
            counts = [sum(part[field] for part in compared) for field in (key, "same_answer", same)]
            if model["accepted"]:
                out["accepted"] += 1
                out["problems"] += counts[0]
                out["same_answer"] += counts[1]
                out["same"] += counts[2]
                out["more"].append(model["more"])
            else:
                rejected = (seed, model["training"], examples, wrong, model["good"])
                out["rejected"].append((*rejected, counts[1], counts[0], model["more"]))
    return out


def test_the_texts_of_the_experiment_and_the_logs(logs):
    """The numbers of `README.md` of the experiment are those of the logs."""
    text = (FOLDER / "README.md").read_text()
    flat = " ".join(text.split())
    rows = text.splitlines()
    facts = {name: facts_of(log) for name, log in logs.items()}
    wide = [name for name in LOGS if name.endswith("wide")]
    own = [name for name in LOGS if name.endswith("own")]
    for name in LOGS:
        assert f"`logs/{name}.log`" in flat
    # The short result.
    firsts = [first for name in wide for first in facts[name]["first"]]
    assert len(firsts) == 24 and None not in firsts
    assert [firsts.count(place) for place in (1, 2, 3)] == [20, 3, 1]
    trainings = sum(facts[name]["trainings"] for name in wide)
    accepted = sum(facts[name]["accepted"] for name in wide)
    assert (trainings, accepted) == (29, 24)
    assert (
        "20 of the 24 are accepted at their first training, 3 at their second and 1 at its "
        "third: 29 trainings, of which 24 are accepted. Each of the 29 solves each chain."
    ) in flat
    compared = {
        task: [
            sum(facts[name][field] for name in wide if name.startswith(task))
            for field in ("problems", "same_answer", "same")
        ]
        for task in TASKS
    }
    assert compared == {"sat": [72_000] * 3, "maze": [48_000] * 3}
    assert "72,000 of 72,000 formulas and 48,000 of 48,000 mazes, counted for each model" in flat
    rejected = [(name, *one) for name in wide for one in facts[name]["rejected"]]
    assert len(rejected) == trainings - accepted == 5
    examples = sum(one[3] for one in rejected)
    assert sum(one[4] for one in rejected) == 0
    assert f"0 of their {number(examples)} examples are wrong" in flat
    assert sorted((one[5] for one in rejected), reverse=True) == [181, 172, 115, 43, 3]
    assert "181, 172, 115, 43 and 3 of 200 runs are good" in flat
    assert all(one[6] < one[7] for one in rejected)
    # The weights from a group more: none in an accepted training of the formulas, and the
    # block `move` of the maze in each training.
    sat_more = [more for name in wide if name.startswith("sat") for more in facts[name]["more"]]
    assert sat_more == [{}] * 12
    assert "each of the 12 accepted trainings of the formulas have no weight from a group" in flat
    for name, *one in rejected:
        if name.startswith("sat"):
            assert sorted(one[7]) == ["force", "pick"]
            assert all(list(groups) == ["alive"] for groups in one[7].values())
    assert sum(name.startswith("sat") for name, *_ in rejected) == 3
    assert "The 3 rejected ones have such weights: the blocks `force` and `pick` read" in flat
    maze = [more for name in wide if name.startswith("maze") for more in facts[name]["more"]]
    maze += [one[7] for name, *one in rejected if name.startswith("maze")]
    assert len(maze) == 14
    assert all(list(more) == ["move"] and sorted(more["move"]) == ["free", "here"] for more in maze)
    assert "In each of the 14 trainings of the maze, the block `move`" in flat
    assert "12 of these trainings are accepted and 2 are rejected" in flat
    assert f"with each of its trainings: there are {len(firsts)} (sections 4 and 5)" in flat
    assert f"The model of each of the {accepted} accepted trainings gives the answer" in flat
    assert f"The {len(rejected)} other trainings solve each chain too" in flat
    assert f"Each of the {trainings} trainings solves each chain of its task" in flat
    # The seeds, the runs of the acceptance and the trainings of a seed, from the logs.
    heads = {log[1].split(", ", 3)[3] for log in logs.values()}
    assert heads == {"tries 8, runs 200, device cuda, lesson 2000, compare 2000"}
    assert all(list(log[4]) == SEEDS for log in logs.values())
    for sentence in (
        "with the seeds 30 to 35 at two sizes of the model",
        "The four logs have the seeds 30 to 35, with the rule (`reads=wide`)",
        "solves each of 200 made-up problems that have an answer",
        "A seed has trainings until one is accepted, 8 at most (`train.py`)",
        "runs on 200 made-up problems that have an answer each",
        "is **accepted** if each of the 200 runs is good",
        "The hand-written model has 200 good runs of 200 for each seed of each log",
        "The hand-written model has 200 good runs of 200 on the problems of the acceptance",
        "so its 200 problems are no test of the result",
        "of the training script of the task, 2,000 of each set",
        "The table has the problems of the 6 accepted models of each log together",
        "starts again with other first weights, 8 times at most",
        "The third training of the seed has no weight from a group more and 200 good runs",
        "the first two trainings of the seed 34 solve each of the four chains",
        "The seed 35 of `logs/sat_full_wide.log` is the same case at the full size",
        "Each one solves each chain, and 0 of its examples are wrong",
        "| Log | Seed | Training | Examples, 0 wrong | Good runs of 200 | Same answer |",
        "and the 5 rejected trainings of section 4 come with the rule",
        "Now one rule gives the groups of the 12 blocks",
    ):
        assert sentence in flat, sentence
    third = logs["sat_small_wide"][4][34]["trainings"][2][1]
    assert (third["more"], third["good"], third["accepted"]) == ({}, 200, True)
    for log in logs.values():
        for part in log[3]["formulas" if "formulas" in log[3] else "mazes"]:
            assert part.get("formulas", part.get("mazes")) == 2000
    assert sum(len(blocks) for blocks in MORE.values()) == 12
    # The trainings of the maze: 7 at each size, and the rejected one of the seed 34.
    maze_rejected = [(name, one[0], one[1]) for name, *one in rejected if name.startswith("maze")]
    assert maze_rejected == [("maze_small_wide", 34, 1), ("maze_full_wide", 34, 1)]
    assert [facts[name]["trainings"] for name in wide if name.startswith("maze")] == [7, 7]
    assert (
        "So the 7 trainings of the maze at the full size are those of the small size again, and "
        "the rejected training of the seed 34 is one training at two sizes"
    ) in flat
    # The sizes of the two models.
    small, large = inner.SMALL_SIZES, shared.BASE
    assert (small.variables, small.clauses, small.rows, small.columns) == (5, 8, 3, 4)
    assert large == {"rows": 16, "columns": 16, "variables": 50, "clauses": 240}
    assert (
        "The **small** model has formulas with up to 5 variables and 8 clauses, and mazes of 3 "
        "by 4 cells. The **full** model has up to 50 variables and 240 clauses, and mazes of 16 "
        "by 16 cells."
    ) in flat
    assert flat.count("with a grid of 3 by 4 cells") == 2
    # The lists of the module.
    for name in own:
        assert facts[name]["first"] == [1] * 6 and facts[name]["rejected"] == []
    assert "each of the 24 runs of a seed is accepted at its first training" in flat
    # The rule: the groups more of each block, and their numbers.
    for task, blocks in MORE.items():
        told = logs[f"{task}_small_wide"][2]
        for block, groups in blocks.items():
            listed = ", ".join(f"`{group}`" for group in told[block]["own"])
            more = ", ".join(f"`{group}`" for group in groups)
            assert sum(row.startswith(f"| `{block}`") and row.endswith(f"| {listed} | {more} |")
                       for row in rows) == 1, block
    counts = {task: sum(len(groups) for groups in blocks.values()) for task, blocks in MORE.items()}
    assert counts == {"sat": 30, "maze": 12}
    assert (
        "The rule gives the 7 blocks of the formulas 30 groups more, and the 5 blocks of the "
        "maze 12."
    ) in flat
    # Section 2: the two cases of the formulas.
    small, full = facts["sat_small_wide"]["rejected"], facts["sat_full_wide"]["rejected"]
    assert [one[:2] for one in small] == [(34, 1), (34, 2)]
    assert [one[:2] for one in full] == [(35, 1)]
    assert [one[7] for one in small] == [{"force": {"alive": 10}, "pick": {"alive": 15}}] * 2
    assert full[0][7] == {"force": {"alive": 100}, "pick": {"alive": 1275}}
    assert [one[4] for one in small] == [181, 172] and full[0][4] == 115
    assert facts["sat_small_wide"]["first"][4] == 3
    weights = {
        place: {
            block: count
            for line in logs["sat_small_wide"][4][34]["trainings"][place][0]
            for block, count in line["weights"].items()
        }
        for place in (0, 1, 2)
    }
    hands = logs["sat_small_wide"][4][34]["trainings"][2][0]
    assert all(all(line["hand"].values()) for line in hands)
    for place, counts in ((0, [10, 20, 30]), (1, [10, 20, 30]), (2, [15, 10, 15])):
        assert [weights[place][block] for block in ("free", "force", "pick")] == counts
    assert (
        "The block `force` has 10 weights from `alive` and `pick` has 15, and the tables of "
        "`free`, `force` and `pick` have 10, 20 and 30 weights where the hand-written ones have "
        "15, 10 and 15. Of 200 runs, 181 and 172 are good."
    ) in flat
    assert "100 and 1,275 weights from `alive`, and 115 good runs of 200" in flat
    # Section 4: the table of the seeds.
    every = sum(facts[name]["examples"] for name in wide)
    assert sum(facts[name]["wrong"] for name in wide) == 0
    assert f"with 0 wrong examples of {number(every)}" in flat
    for name in wide:
        one = facts[name]
        first = ", ".join(str(place) for place in one["first"])
        count = len(one["rejected"])
        assert f"| `logs/{name}.log` | 6 of 6 | {first} | {one['trainings']} | {count} |" in rows
        totals = " | ".join(number(one[field]) for field in ("problems", "same_answer", "same"))
        assert sum(row.startswith(f"| `logs/{name}.log` | {totals} | ") for row in rows) == 1
        for seed, place, examples, wrong, good, same, problems, more in one["rejected"]:
            start = f"| `logs/{name}.log` | {seed} | {place} | {number(examples)} | {good} | "
            row = [row for row in rows if row.startswith(start)]
            assert len(row) == 1 and wrong == 0
            assert f"| {number(same)} of {number(problems)} |" in row[0]
            for block, groups in more.items():
                for group, weights_of in groups.items():
                    assert f"{number(weights_of)} from `{group}`" in row[0].split(f"`{block}`")[1]
    # The weights of the block `move` of the accepted trainings of the maze.
    for name, cells in (("maze_small_wide", 12), ("maze_full_wide", 256)):
        row = [row for row in rows if row.startswith(f"| `logs/{name}.log` | ")][1]
        told = f"| `move`: {cells} or {2 * cells} from `here`, {cells} from `free` |"
        assert row.endswith(told)
        moves = [more["move"] for more in facts[name]["more"]]
        assert [one["free"] for one in moves] == [cells] * 6
        assert [one["here"] // cells for one in moves] == [1, 1, 1, 1, 2, 1]
        assert [one["here"] % cells for one in moves] == [0] * 6
        assert facts[name]["first"][4] == 2
    assert (
        "has two weights from `here` for each cell, 24 at the small size and 512 at the full "
        "size: the second one of the seed 34. Each other one has one weight for each cell, 12 "
        "and 256."
    ) in flat
    # The trainings of the maze at two sizes: the descents of the chain `moves`.
    descents = {
        size: [
            lines[0]["trainings"]
            for one in logs[f"maze_{size}_wide"][4].values()
            for lines, _ in one["trainings"]
        ]
        for size in ("small", "full")
    }
    assert descents == {"small": [4, 2, 2, 6, 3, 5, 1], "full": [4, 2, 2, 6, 3, 5, 1]}
    assert "In each of the 7 pairs, the chain `moves` has the same number of descents" in flat
    assert "at both sizes: 4, 2, 2, 6, 3, 5 and 1" in flat
    assert "has 7 different trainings of this chain, not 14" in flat
    for size in ("small", "full"):
        lessons = [
            lines[0]["small_examples" if size == "full" else "examples"]
            for one in logs[f"maze_{size}_wide"][4].values()
            for lines, _ in one["trainings"]
        ]
        assert size == "small" or lessons == kept
        kept = lessons
    # The cost: the descents with the rule and with the lists, at the small size.

    def descents_of(name, chain=None):
        return sum(
            line["trainings"]
            for one in logs[name][4].values()
            for lines, _ in one["trainings"]
            for line in lines
            if chain in (None, line["chain"])
        )

    assert descents_of("maze_small_wide", "moves") == 23
    assert descents_of("maze_small_own", "moves") == 8
    assert (descents_of("sat_small_wide"), descents_of("sat_small_own")) == (36, 27)
    assert (
        "23 in the 7 trainings of the small size, where the lists need 8 in 6 trainings"
    ) in flat
    assert "need 36 descents in 8 trainings at the small size, where the lists need 27 in 6" in flat
    # Section 5: the table of the lists.
    for name in own:
        one = facts[name]
        total = number(one["problems"])
        assert one["problems"] == one["same_answer"] == one["same"]
        row = f"| `logs/{name}.log` | 6 of 6 | 1, 1, 1, 1, 1, 1 | {total} of {total} | {total} |"
        assert row in rows
        # A training of the lists has the examples of the training of the rule of its seed.
        other = logs[name.replace("own", "wide")][4]
        for seed, mine in logs[name][4].items():
            for theirs, ours in zip(other[seed]["trainings"][0][0], mine["trainings"][0][0]):
                assert [theirs[check] for check in CHECKS] == [ours[check] for check in CHECKS]


def test_the_first_run_of_the_logs(logs):
    """`logs/first/` has the first run of the four commands with the rule. Each line is
    the line of the log of the folder but for the seconds, but two lines of one training
    of the maze."""

    def plain(value):
        if isinstance(value, dict):
            return {key: plain(one) for key, one in value.items() if key != "seconds"}
        return [plain(one) for one in value] if isinstance(value, list) else value

    flat = " ".join((FOLDER / "README.md").read_text().split())
    count, other = 0, []
    for name in LOGS[:4]:
        first = (FOLDER / "logs" / "first" / f"{name}.log").read_text().splitlines()
        again = (FOLDER / "logs" / f"{name}.log").read_text().splitlines()
        assert len(first) == len(again) and first[:2] == again[:2]
        count += len(first)
        for place, (one, two) in enumerate(zip(first[2:], again[2:], strict=True), start=3):
            one, two = json.loads(one), json.loads(two)
            if plain(one) != plain(two):
                keys = sorted(key for key in one if one[key] != two[key] and key != "seconds")
                other.append((name, place, one["seed"], one["training"], keys))
                assert all(one[key] == two[key] for key in one if key not in (*keys, "seconds"))
    assert count == 181
    assert other == [
        ("maze_small_wide", 29, 34, 2, ["trainings", "tried", "weights"]),
        ("maze_small_wide", 31, 34, 2, ["more"]),
    ]
    assert sorted(path.name for path in (FOLDER / "logs" / "first").iterdir()) == sorted(
        f"{name}.log" for name in LOGS[:4]
    )
    first = read_from("first/maze_small_wide")[4][34]["trainings"][1]
    again = logs["maze_small_wide"][4][34]["trainings"][1]
    assert (first[0][0]["trainings"], again[0][0]["trainings"]) == (7, 5)
    assert "the script then took the value 50 of the argument `tries`, which it now" in flat
    assert first[1]["more"] == {"move": {"here": 12, "free": 12}} and first[1]["accepted"]
    assert again[1]["more"] == {"move": {"here": 24, "free": 12}} and again[1]["accepted"]
    assert (
        "Each of their 181 lines is the line of the log here but for the seconds, but two lines "
        "of `maze_small_wide.log`: those of the second training of the seed 34. Its chain "
        "`moves` took 7 descents in the first run and 5 here, and its block `move` had 12 "
        "weights from `here` and has 24 here. Both were accepted."
    ) in flat


def test_the_part_of_the_main_text(logs):
    """The part of the main README about the experiment has the numbers of the logs."""
    main = " ".join((REPO_DIR / "README.md").read_text().split())
    facts = {name: facts_of(log) for name, log in logs.items() if name.endswith("wide")}
    assert sum(one["trainings"] for one in facts.values()) == 29
    assert sum(one["accepted"] for one in facts.values()) == 24
    rejected = [one for fact in facts.values() for one in fact["rejected"]]
    assert len(rejected) == 5 and sum(one[3] for one in rejected) == 0
    examples, goods = sum(one[2] for one in rejected), [one[4] for one in rejected]
    problems = sum(one["problems"] for one in facts.values())
    blocks = sum(len(log[2]) for name, log in logs.items() if name.endswith("small_wide"))
    assert blocks == 12 and all(log[1].count("runs 200, ") == 1 for log in logs.values())
    assert problems == sum(one["same_answer"] for one in facts.values()) == 120_000
    assert problems == sum(one["same"] for one in facts.values())
    assert [fact["first"].count(1) for fact in facts.values()] == [5, 5, 5, 5]
    for sentence in (
        "`experiments/wide_reads` gives what a block reads by one rule",
        f"for the {len(MORE['sat'])} blocks of the formulas and the {len(MORE['maze'])} blocks "
        "of the maze that train from answers",
        "must solve each of 200 made-up problems that have an answer",
        f"the choice of the groups of each of these {blocks} blocks is gone",
        "Each of the 24 runs of a seed ends with an accepted training, 20 of them at the first",
        "six seeds for each of the two tasks at each of two sizes, 29 trainings",
        f"for each of {number(problems)} compared problems",
        f"The 5 rejected trainings have 0 wrong examples of {number(examples)} in",
        f"and from {min(goods)} to {max(goods)} good runs of 200",
        "`experiments/wide_reads/README.md` has the runs.",
        "The maze has 7 different trainings of its larger chain at the two sizes, not 14.",
        "Four tests read the logs or the text of `experiments/wide_reads/`.",
    ):
        assert sentence in main, sentence
