"""Tests of the logs and of the texts of the experiment `experiments/formula_count`: the
logs are the runs of its script, and the texts have the numbers of the logs."""

import pytest
from test_search_sentences_logs import but, flat_of, lines_of, number, table_under

from bdh_sudoku.paths import REPO_DIR

FOLDER = REPO_DIR / "experiments" / "formula_count"
BEFORE = REPO_DIR / "experiments" / "formula_answers"
ANSWERS = (2000, 10, 20, 40, 80)
COUNTS = "same.py seeds=0,1,2,3,4,5,6,7,8,9,10,11 answers=2000,10,20,40,80"
FORMULAS = "../formula_answers/train.py seeds=0,1,2,3,4,5 device=cuda compare=200 threads=16"
FEW = "../formula_answers/train.py seeds=0,1,2,3,4,5 size=small chains=writes random=20000"
# The formulas of a lesson of the short trainings with too few answers.
SHORT = (10, 20, 40)
# The runs of `runs.sh` in their order: the name of the log and the arguments of `run.sh`.
RUNS = {
    "same_small": f"{COUNTS} size=small",
    "same_full": f"{COUNTS} size=full",
    "ruled_small": f"{FORMULAS} ruled=1 size=small",
    "ruled_full": f"{FORMULAS} ruled=1 size=full",
    **{f"few_{count}": f"{FEW} few=5000 ruled=1 lesson={count}" for count in SHORT},
}
VARIABLES = {"small": 5, "full": 50}
STATES = "{'random': 300000, 'few': 600000}"
# The states of a lesson, and the formulas of a lesson and of its test.
LESSON, FORMULAS_OF = 900_000, (2000, 400)
MAIN = "### The count of the removal for the formulas"


def head_of(name):
    """The second line of a log, from the arguments of its run."""
    kind, size = name.split("_")
    if kind == "same":
        return f"{size} size, {VARIABLES[size]} variables, {STATES}, lesson 2000"
    if kind == "few":
        text = f"small size, {{'random': 20000, 'few': 5000}}, device cpu, lesson {size}"
        return f"{text}, compare 0, chains writes, ruled 1"
    return f"{size} size, {STATES}, device cuda, lesson 2000, compare 200, ruled 1"


def read(name):
    """The lines of a log of the experiment. Its first two lines are checked here."""
    command, head, lines = lines_of(FOLDER / "logs" / f"{name}.log")
    assert command == f"$ OMP_NUM_THREADS=1 PYTHONPATH=../../src python {RUNS[name]}"
    assert head == head_of(name)
    return lines


def counts_of(size):
    """The lines of the log of the counts of a size, by the number of the answers of the
    count: one line for each of the 12 seeds, in their order."""
    lines = read(f"same_{size}")
    order = [(seed, answers) for seed in range(12) for answers in ANSWERS]
    assert [(line["seed"], line["answers"]) for line in lines] == order
    return {answers: [line for line in lines if line["answers"] == answers] for answers in ANSWERS}


def span(counts):
    """The smallest and the largest of some numbers, as the texts write them: one number
    if they are the same."""
    low, high = min(counts), max(counts)
    return number(low) if low == high else f"{number(low)} to {number(high)}"


def rows():
    """The rows of the table of the text, from the two logs of the counts."""
    made = []
    for size, variables in VARIABLES.items():
        for answers, lines in counts_of(size).items():
            same = sum(line["differ"] == 0 for line in lines)
            row = f"| {variables} variables | {number(answers)} | {same} of {len(lines)} |"
            for key in ("differ", "outside", "sentence"):
                row += f" {span([line[key] for line in lines])} |"
            made.append(row)
    return made


def test_the_logs_are_the_runs_of_the_script():
    """The logs of the folder are the runs of `runs.sh`, each with its whole command and in
    the order of the script. The two counts and the three short trainings run with no
    graphics card. The script that writes a log is that of `experiments/search_sentences`,
    which has its test there."""
    text = (FOLDER / "runs.sh").read_text()
    lines = [" ".join(line.split()) for line in text.replace("\\\n", " ").splitlines()]
    names = {"counts": COUNTS, "formulas": FORMULAS, "few": FEW}
    told = [f'{name}="{value}"' for name, value in names.items()]
    assert [line for line in lines if line.split("=")[0] in names] == told
    commands = []
    for line in lines:
        if "./run.sh " in line and not line.startswith("#"):
            for name, value in names.items():
                line = line.replace(f"${name}", value)
            commands.append(line)
    hidden = "CUDA_VISIBLE_DEVICES= "
    assert commands == [
        f"{'' if name.startswith('ruled') else hidden}./run.sh {name} {given}"
        for name, given in RUNS.items()
    ]
    rest = [line for line in lines if line and not line.startswith("#") and "./run.sh " not in line]
    assert [line for line in rest if line.split("=")[0] not in names] == [
        "set -eu", 'cd "$(dirname "$0")"',
    ]
    assert lines[0] == "#!/usr/bin/env bash" and "*" not in text and "export" not in text
    for name, value in zip(names, told, strict=True):
        reads = [place for place, line in enumerate(lines) if f"${name}" in line]
        assert reads and lines.index(value) < min(reads)
    assert sorted(path.name for path in (FOLDER / "logs").iterdir()) == sorted(
        f"{name}.log" for name in RUNS
    )
    for name in RUNS:
        assert read(name)
    assert len(RUNS) == 7
    flat = flat_of(FOLDER / "README.md")
    for sentence in (
        "`runs.sh` has the seven runs, and `logs/` their logs.",
        "`logs/`: the seven logs. The first line of a log is its command.",
    ):
        assert sentence in flat, sentence
    other = REPO_DIR / "experiments" / "search_sentences" / "run.sh"
    assert (FOLDER / "run.sh").read_bytes() == other.read_bytes()


@pytest.mark.parametrize("size, different", [("small", 32), ("full", 2000)])
def test_the_count_is_the_sum_with_the_answers_of_a_lesson(size, different):
    """With the 2,000 answers of a lesson, no target of the count is another one than that
    of the hand-written sum, for each of 12 seeds: no cause rules a literal out alone, and
    the pairs of the count are the two literals of each variable."""
    variables = VARIABLES[size]
    found = counts_of(size)
    assert [len(lines) for lines in found.values()] == [12] * 5
    for line in found[2000]:
        assert line["different"] == different and line["pairs"] == variables
        for key in ("alone", "outside", "differ", "above", "below", "sentence", "apart"):
            assert line[key] == 0, key
    for seed in range(12):
        mine = [lines[seed] for lines in found.values()]
        assert {line["states"] for line in mine} == {LESSON}
        assert {line["targets"] for line in mine} == {LESSON * 2 * variables}
        assert len({line["on"] for line in mine}) == 1 and mine[0]["on"] > LESSON
    for lines in found.values():
        for line in lines:
            assert line["differ"] == line["above"] + line["below"]
            assert line["different"] <= min(line["answers"], different)
            assert line["pairs"] - line["outside"] <= variables
            # A count with no pair outside the causes and no cause alone is the sum.
            plain = line["outside"] == 0 and line["alone"] == 0
            assert plain == (line["differ"] == 0) == (line["apart"] == 0)
            assert plain == (line["sentence"] == 0)


def test_the_count_with_few_answers():
    """With 40 or 80 answers, the count is the sum in each lesson. With 10 or 20 it has
    pairs outside the causes in some lessons, and it then removes more than the sum and
    more than the sentence. It removes less than the sum in one lesson only, at 50
    variables with 10 answers."""
    same = {
        size: {
            answers: sum(line["differ"] == 0 for line in lines)
            for answers, lines in counts_of(size).items()
        }
        for size in VARIABLES
    }
    assert same["small"] == {2000: 12, 10: 2, 20: 11, 40: 12, 80: 12}
    assert same["full"] == {2000: 12, 10: 0, 20: 0, 40: 12, 80: 12}
    lines = [line for size in VARIABLES for some in counts_of(size).values() for line in some]
    differ = [line for line in lines if line["differ"]]
    assert len(lines) == 120 and len(differ) == 10 + 1 + 12 + 12
    assert all(line["outside"] > 0 for line in differ)
    assert all(line["above"] > 0 and line["alone"] > 0 for line in differ)
    assert all(line["differ"] > line["sentence"] > 0 for line in differ)
    below = [line for line in lines if line["below"]]
    assert [(line["seed"], line["answers"], line["below"]) for line in below] == [
        (3, 10, 317_708),
    ]
    assert all(line["targets"] == 90_000_000 for line in below)
    # It is the one line in which no answer of the count has some literal.
    assert [line["absent"] for line in below] == [2]
    assert all((line["absent"] > 0) == (line["below"] > 0) for line in lines)
    # But for this lesson, the count is not the sentence in the targets to which a cause
    # adds alone, and only there.
    assert all(line["apart"] == line["alone"] for line in differ if not line["below"])
    assert all(line["apart"] > line["alone"] for line in below)


@pytest.mark.parametrize("size, variables", [("small", 5), ("full", 50)])
def test_the_trainings_with_the_count_are_the_trainings_of_before(size, variables):
    """A line of a log of the trainings with the count is the line of the log of
    `experiments/formula_answers` with the same seed, but for its seconds and for the
    facts of the count. The count of a lesson and that of its test have no target of a
    cause alone, the two literals of each variable as their pairs, and no target that is
    not that of the hand-written sum."""
    lines, old = read(f"ruled_{size}"), lines_of(BEFORE / "logs" / f"train_{size}.log")[2]
    assert len(lines) == len(old) == 31
    whole = counts_of(size)[2000]
    on, largest = ([line[key] for line in whole] for key in ("on", "most"))
    most = 2**variables
    chains = []
    for mine, other in zip(lines, old, strict=True):
        assert "ruled" not in other and "check_ruled" not in other and "together" not in mine
        if "chain" in mine:
            chains.append((mine["seed"], mine["chain"]))
            same = {"alone": 0, "pairs": variables, "outside": 0, "differ": 0}
            for key, formulas in zip(("ruled", "check_ruled"), FORMULAS_OF, strict=True):
                count = mine[key]
                assert sorted(count) == sorted(("answers", "on", "most", *same))
                assert {name: count[name] for name in same} == same
                assert count["answers"] == min(formulas, most)
            # The targets above 0 are those of the sum: the log of the counts has them.
            assert mine["ruled"]["on"] == on[mine["seed"]] > mine["check_ruled"]["on"] > 0
            assert mine["ruled"]["most"] == largest[mine["seed"]] > 1
            assert mine["exact"] and mine["trainings"] == other["trainings"]
            assert mine["wrong_examples"] == mine["teacher_wrong_examples"] == 0
            assert mine["test_wrong_examples"] == mine["teacher_test_wrong_examples"] == 0
            mine = but(mine, "ruled", "check_ruled")
        assert but(mine, "seconds") == but(other, "seconds")
    names = ("values", "conflict", "writes", "can_branch")
    assert chains == [(seed, name) for seed in range(6) for name in names]
    models = [line for line in lines if line.get("model") == "learned"]
    assert [line["seed"] for line in models] == list(range(6))
    assert all(line["solved"] == 4 for line in models)


def few_lines():
    """The lines of the three short trainings by the formulas of their lessons, with the
    checks of each line: a lesson whose count is the sum has a solved chain with the
    hand-written table and no wrong state of the teacher, and each other lesson has no
    training with right whole numbers."""
    found = {}
    for count in SHORT:
        found[count] = lines = read(f"few_{count}")
        assert [(line["seed"], line["chain"]) for line in lines] == [
            (seed, "writes") for seed in range(6)
        ]
        for line in lines:
            lesson, test = line["ruled"], line["check_ruled"]
            assert lesson["answers"] <= count and test["answers"] <= count // 5
            assert line["examples"] == 25_000
            for told in (lesson, test):
                plain = told["outside"] == 0 and told["alone"] == 0
                assert plain == (told["differ"] == 0) and told["pairs"] - told["outside"] == 5
            assert line["exact"] == (lesson["differ"] == 0)
            if line["exact"]:
                assert line["trainings"] == 1 and line["tried"] == [{"fits": True, "wrong": 0}]
                assert line["hand"] == {"writes": True} and line["wrong_examples"] == 0
                assert line["teacher_examples"] > 25_000 and line["teacher_test_examples"] > 5000
                assert line["teacher_wrong_examples"] == line["teacher_test_wrong_examples"] == 0
                assert line["test_examples"] == 5000
                assert (line["test_wrong_examples"] == 0) == (test["differ"] == 0)
            else:
                assert line["trainings"] == 8 and line["hand"] is None
                assert line["tried"] == 8 * [{"stopped": "the search", "fits": False}]
                assert line["failed"].startswith("None of 8 trainings gave whole numbers")
                assert not [key for key in line if key.startswith(("test_", "teacher_"))]
    return found


def few_rows():
    """The rows of the table of the short trainings, from their logs."""
    rows = []
    for count, lines in few_lines().items():
        solved = [line for line in lines if line["exact"]]
        plain = sum(line["ruled"]["differ"] == 0 for line in lines)
        right = sum(line["check_ruled"]["differ"] == 0 for line in solved)
        wrong = [line["test_wrong_examples"] for line in solved if line["test_wrong_examples"]]
        rows.append(
            f"| {count} | {plain} of {len(lines)} | {len(solved)} of {len(lines)} "
            f"| {right} of {len(solved)} | {span(wrong)} of 5,000 |"
        )
    return rows


def test_a_training_with_too_few_answers():
    """The three short trainings with lessons of 10, 20 and 40 formulas: the table of the
    text and its sentences. No training fits a rule that the formulas do not have."""
    text = (FOLDER / "README.md").read_text()
    flat = flat_of(FOLDER / "README.md")
    head = "| Formulas of a lesson | Lessons with the sum as their count | Solved chains |"
    head += " Tests with the sum as their count | Wrong examples of the other tests |"
    table = table_under(text, "## 6. A training with too few answers")
    assert table == [head, "|" + "---|" * 5, *few_rows()]
    lines = [line for some in few_lines().values() for line in some]
    solved = [line for line in lines if line["exact"]]
    short = [line for line in solved if line["check_ruled"]["differ"]]
    wrong = [line["test_wrong_examples"] for line in short]
    others = [line for line in lines if not line["exact"]]
    assert (len(lines), len(solved), len(short), len(others)) == (18, 13, 12, 5)
    assert all(line in few_lines()[10] for line in others) and min(wrong) > 0
    different = [line["ruled"]["answers"] for line in few_lines()[20]]
    for sentence in (
        f"{len(lines)} short trainings have lessons of 10, 20 and 40 formulas. In"
        f" {len(solved)} of them the count of the lesson is the sum, and the chain is solved"
        f" with the hand-written table. In the {len(others)} others the count is not the sum,"
        " and no training gave right whole numbers (section 6).",
        "lessons of 10, 20 and 40 formulas, 25,000 states, and the seeds 0 to 5",
        "The test of a lesson has a fifth as many formulas: 2, 4 and 8.",
        f"**The count of the lesson is the sum** in {len(solved)} of the {len(lines)} lessons."
        f" Each of these {len(solved)} chains is solved by its first training. Its table is"
        " the hand-written one, and the teacher has no wrong state.",
        f"**The count of the test is not the sum** in {len(short)} of these {len(solved)}"
        f" runs: the test has too few answers. {number(min(wrong))} to {number(max(wrong))}"
        " of the 5,000 examples of such a test are wrong.",
        "In the one run in which the count of the test is the sum, no example of the test is"
        " wrong.",
        f"**The count of the lesson is not the sum** in the {len(others)} other lessons, each"
        " of 10 formulas. None of the 8 trainings of such a chain gave whole numbers that are"
        " right in each example. Such a run has no test and no check with the teacher.",
        f"a lesson of 20 formulas has {min(different)} to {max(different)} different answers,"
        " and they were enough for the count of each of these 6 lessons.",
    ):
        assert sentence in flat, sentence


def test_the_numbers_of_the_text():
    """The text of the experiment has the numbers of the logs: its table, with its rows
    in the order of the logs, and the numbers of its sentences."""
    text = (FOLDER / "README.md").read_text()
    flat = flat_of(FOLDER / "README.md")
    head = "| Size | Answers of the count | Lessons in which the count is the sum |"
    head += " Targets of the count that differ | Pairs outside the causes |"
    head += " Targets of the sentence that differ |"
    table = table_under(text, "## 3. The count and the sum, target for target")
    assert table == [head, "|" + "---|" * 6, *rows()] and len(rows()) == 10
    found = {size: counts_of(size) for size in VARIABLES}
    whole = [line for size in VARIABLES for line in found[size][2000]]
    targets = sum(line["targets"] for line in whole)
    assert sum(line["differ"] for line in whole) == 0 and len(whole) == 24
    text_of = "In each of 24 lessons, 12 seeds at each of two sizes, the count over the answers"
    text_of = f"{text_of} of the lesson gives the number of the hand-written sum for each"
    assert f"{text_of} literal of each state: 0 of {number(targets)} targets differ" in flat
    assert "A lesson has 2,000 made-up formulas with an answer each, and 900,000 states." in flat
    small, full = (found[size][2000][0]["targets"] for size in VARIABLES)
    text_of = f"A lesson has {number(small)} targets at 5 variables and {number(full)} at 50"
    assert f"{text_of} variables." in flat
    assert "the 2,000 answers of a lesson are the 32 different answers that 5 variables" in flat
    # The answers that the count needs.
    same = {
        answers: [
            sum(line["differ"] == 0 for line in found[size][answers]) for size in VARIABLES
        ]
        for answers in ANSWERS
    }
    assert same == {2000: [12, 12], 10: [2, 0], 20: [11, 0], 40: [12, 12], 80: [12, 12]}
    text_of = "With the first 40 or the first 80 answers of a lesson, the count gives the sum"
    text_of = f"{text_of} in 24 of 24 lessons. With 20 answers it does in 11 of 12 lessons at"
    text_of = f"{text_of} 5 variables and in 0 of 12 at 50 variables. With 10 answers it does"
    assert f"{text_of} in 2 of 12 and in 0 of 12." in flat
    lines = [line for size in VARIABLES for some in found[size].values() for line in some]
    few = [line for line in lines if line["answers"] in (10, 20)]
    outside = [line for line in few if line["outside"]]
    assert [line for line in lines if line["differ"]] == outside
    alone = [line["alone"] for line in outside]
    text_of = f"In {len(outside)} of these {len(few)} counts, the answers have pairs outside"
    assert f"{text_of} the causes." in flat and (len(outside), len(few)) == (35, 48)
    text_of = f"a cause also rules a literal out alone, in {number(min(alone))} to"
    assert f"{text_of} {number(max(alone))} targets of a lesson." in flat
    below = [line["below"] for line in lines if line["below"]]
    absent = [line["absent"] for line in lines if line["absent"]]
    text_of = "In one of the 12 lessons at 50 variables, no answer of the first 10 has two of"
    text_of = f"{text_of} the literals (`absent` of the logs)."
    assert text_of in flat and len(below) == 1 and absent == [2]
    text_of = f"The count is then below the sum in {number(below[0])} targets of this"
    text_of = f"{text_of} lesson. In each other line of the two logs, no target of the count"
    assert f"{text_of} is below the sum." in flat
    # The trainings.
    trained = [line for size in VARIABLES for line in read(f"ruled_{size}")]
    chains = [line for line in trained if "chain" in line]
    models = [line for line in trained if line.get("model") == "learned"]
    assert (len(trained), len(chains), len(models)) == (62, 48, 12)
    text_of = f"Each of the {len(trained)} lines of the two logs is the line of the earlier log"
    text_of = f"{text_of} `../formula_answers/logs/train_<size>.log` but for its seconds and"
    text_of = f"{text_of} for the two facts of the count (`ruled` and `check_ruled`), which the"
    assert f"{text_of} {len(chains)} lines of the chains have." in flat
    assert all(line["exact"] for line in chains) and all(line["solved"] == 4 for line in models)
    kinds = [kind for line in models for kind in line["formulas"]]
    assert len(kinds) == 6 * (1 + 5) and all(
        kind["stopped"] == kind["same_answer"] == kind["same_guesses"] == kind["formulas"] == 200
        for kind in kinds
    )
    text_of = f"The {len(chains)} chains are solved as before, and the {len(models)} learned"
    assert f"{text_of} models make the guesses of the normal program as before." in flat
    assert {line["check_ruled"]["answers"] for line in read("ruled_full") if "chain" in line} == {
        400
    }
    assert "The test has the answers of 400 other formulas." in flat
    text_of = f"With the count, each of the {len(trained)} lines of the two logs of the"
    text_of = f"{text_of} trainings is the line of the earlier log but for its seconds and"
    assert f"{text_of} for the two facts of the count." in flat
    assert not [line for line in text.splitlines() if len(line) > 100 and "|" not in line]


def test_the_part_of_the_main_text():
    """The part of the main text on this experiment has the numbers of the logs, the list
    of the tests of the main text has the tests of this file, and a line of the part has
    100 characters at most."""
    path = REPO_DIR / "README.md"
    lines = path.read_text().splitlines()
    first, last = lines.index(MAIN), lines.index("## Tests")
    assert first < last and not [line for line in lines[first:last] if len(line) > 100]
    part = " ".join(" ".join(lines[first:last]).split())
    found = {size: counts_of(size) for size in VARIABLES}
    whole = [line for size in VARIABLES for line in found[size][2000]]
    targets = sum(line["targets"] for line in whole)
    assert sum(line["differ"] for line in whole) == 0
    trained = [line for size in VARIABLES for line in read(f"ruled_{size}")]
    same = {
        answers: sum(line["differ"] == 0 for size in VARIABLES for line in found[size][answers])
        for answers in ANSWERS
    }
    assert (same[40], same[10]) == (24, 2)
    for sentence in (
        f"In each of {len(whole)} lessons, 12 seeds at each of two sizes, the count over the"
        f" 2,000 answers of the lesson gives the number of the hand-written sum for each"
        f" literal of each of the {number(LESSON)} states: 0 of {number(targets)} targets"
        " differ.",
        f"Each of the {len(trained)} lines of the two logs of the trainings with the count is"
        " the line of `experiments/formula_answers` but for its seconds and for the two"
        " facts of the count: the same trainings, and no new evidence that the chains learn.",
        f"With the first 40 answers of a lesson, the count gives the sum in {same[40]} of 24"
        f" lessons. With 10 answers it does in {same[10]} of 24:",
        "`experiments/formula_count/README.md` has the runs.",
    ):
        assert part.count(sentence) == 1, sentence
    few = [line for some in few_lines().values() for line in some]
    solved = sum(line["exact"] for line in few)
    told = f"No training learned such a rule: of {len(few)} short trainings with lessons of"
    told = f"{told} 10, 20 and 40 formulas, {solved} are solved with the hand-written table,"
    assert part.count(f"{told} and {len(few) - solved} gave no right whole numbers.") == 1
    names = [name for name in globals() if name.startswith("test_")]
    assert len(names) == 7
    told = "Seven tests read the logs or the text of `experiments/formula_count/`."
    assert flat_of(path).count(told) == 1
