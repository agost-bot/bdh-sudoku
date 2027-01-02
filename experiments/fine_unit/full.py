"""Count the runs of the full size from their logs: the maze of 16 by 16 cells
(`full_maze.sh`) and the Sudoku of 81 cells (`full_sudoku.sh`).

    python full.py
    python full.py <folder of other logs>

Without an argument, the folder is `logs/full` next to this file. A folder has a folder
for each set of runs. A set with no folder is left out.

- `maze`: the 12 seeds of the maze of the comparison, with the share 0.02 of resting.
- `sudoku_stop_0.02` and `sudoku_stop_0.00155`: the Sudoku with the stop check of a
  training, with the share of resting of the name.
- `sudoku_0.00155` and `sudoku_0.02`: the Sudoku with no stop check.
- `again`: runs of these sets a second time, each in a folder with the name of its set.
  And `sudoku_0.02_trained`, a second run of seeds of the set `sudoku_0.02` with a new
  training, and the folder `after_review` with second runs of `maze` and of `sudoku_0.02`
  with later code. The script prints for each log of `again` if its lines are those of
  the first run (`same`), and for each file of notes of `again` how many of its checks
  are those of the first run.

The script also counts the checks of four earlier trainings with no resting and with
the stop check, from their notes in `experiments/removal_at_81/notes`.

**The rules** (the texts at the heads of the two launch scripts have them too). A seed has
one job: one run of `trainings.py`. A seed of the Sudoku is **passed** if its job ends
with the exit status 0, its log has exactly one line of a training, and `export.passes`
of this line is the value true. A seed of the maze also needs that `export.passes` is
true in the line of the same seed in the log of the comparison at the small size
(`logs/comparison/maze_0.02_c.log`). A seed is not passed if the file of the ends has no
status or more than one for it, if it has no log, if the head of its log names another
task, share or size, if its log is of the other kind for the stop check or of no kind
(the paragraph "A log with no stop check"), or if its log has a line of another seed. A
log of the maze must have the stop check. The
share **serves** the maze with 9 or more of its 12 seeds passed. A set of the Sudoku serves
with 3 or more of the 4 seeds 400 to 403 passed. `full_sudoku.sh` stops after the second
seed that is not passed: a seed that did not run is not passed.

**The stop check.** A training of the chain `writes` of the Sudoku of 81 cells counts the
examples of its lesson that are wrong each 250 steps, and writes the count to the notes
of its seed (`notes_<seed>.txt`). With the stop check, it stops at the step 72,000 if
more than one tenth of the examples is wrong there (`give_up` of `inner.learn`). The
count of that step is in the facts of a training that stopped, and in the notes of a
training with no stop check. For each seed the script prints this count, if it is above
the limit, and the counts of the checks before that step: how many are above the limit,
and how many have no wrong example. The limit is one tenth of the examples, as a whole
number: a count above it stops a training. The notes of a job that was stopped can end
in the middle of a line. The script reads the notes to the first line that is no JSON,
and it says so for a seed whose notes have no facts of a training.

**Two trainings of one seed.** A training with no stop check has the seed, the lesson
and the settings of the training of the same share that stopped. The script compares the
checks of their notes before the step of the stop check: the step, the part, the loss
and the wrong examples of each. For a folder of `again` with notes, it compares each
check of the notes of the two runs of a seed.

**A log with no stop check** says so in one of two ways. The head of `trainings.py` has
`give_up 0.0`. Or the log has a first line `no stop check: options (...)` with the option
`('give_up', 0.0)` of the chain: the first runs with no stop check were made before the
script had the argument `give_up`, with a wrapper of a few lines that gave the chain this
option and printed this line. The wrapper is not in the repository. A log with none of
the two has the stop check of the method. A log is of no kind if its head has another
share of `give_up` than 0.0, if a line `no stop check` does not have the share 0.0, or if
it has a share in its head and such a line.

**The same lines.** Two logs of a seed have the same lines if their JSON lines are the
same, with these parts left out: each number of seconds, the line `kept` of a training
that was read from a file, and a part of `LATER` that the line of the first run does not
have. The code of the first runs with the stop check did not print these parts. For two
logs with the same number of lines that are not the same, the script prints the parts
that differ, such as `fine.lesson.largest`.
"""

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The parts of a line of a training with the field `passes`: the model that the training
# gives, the same with fine steps only, and each model alone.
PARTS = ("export", "fine_only", "whole", "fine", "simple", "rounded")
# The log of the comparison at the small size with the seeds of the maze.
SMALL = HERE / "logs" / "comparison" / "maze_0.02_c.log"
MAZE_SEEDS = tuple(range(1200, 1440, 20))
SUDOKU_SEEDS = (400, 401, 402, 403)
# The passed seeds that a rule asks for.
NEED = {"maze": 9, "sudoku": 3}
# The sets of the Sudoku: the share of resting, and if the chain has its stop check.
SETS = {
    "sudoku_stop_0.02": ("0.02", True),
    "sudoku_stop_0.00155": ("0.00155", True),
    "sudoku_0.00155": ("0.00155", False),
    "sudoku_0.02": ("0.02", False),
}
# The sets with no stop check, each with the set of the same share that has it.
TWINS = {"sudoku_0.00155": "sudoku_stop_0.00155", "sudoku_0.02": "sudoku_stop_0.02"}
# The folders of `again`, each with the set of the first run that has its seeds. The
# folders of `after_review` have the runs with the code after the first review.
AGAIN = {"maze": "maze"} | {name: name for name in SETS} | {
    "sudoku_0.02_trained": "sudoku_0.02",
    "after_review/maze": "maze",
    "after_review/sudoku_0.02": "sudoku_0.02",
}
# The step of the stop check of `writes` at 81 cells, and the share of the examples above
# which a training stops.
STOP, GIVE_UP = 72_000, 0.1
# The notes of the earlier trainings of `writes` at 81 cells with no resting and with the
# stop check, one for each seed.
EARLIER = HERE.parent / "removal_at_81" / "notes"
# The parts of a line that the code of the first runs with the stop check did not print:
# the rounds of the hand-written model, in its line.
LATER = {"hand": ("longest", "limit")}
# The text for a seed whose notes have no facts of a training.
NO_NOTES = "        its notes have no facts of a training: the counts of its checks are not here"


def read(path):
    """Return the lines of a log: its texts that are no JSON, and its JSON lines. A job
    that was stopped can leave a part of a JSON line: such a part is a text."""
    path = Path(path)
    plain, lines = [], []
    for text in path.read_text().splitlines() if path.is_file() else ():
        try:
            line = json.loads(text) if text.startswith("{") else None
        except json.JSONDecodeError:
            line = None
        if isinstance(line, dict):
            lines.append(line)
        else:
            plain.append(text)
    return plain, lines


def ends(path):
    """Return the exit statuses of the seeds of a file of the ends of a launch script: a
    list for each seed. A line of a seed is `seed <seed>: exit <status>, ...`."""
    found = {}
    path = Path(path)
    for text in path.read_text().splitlines() if path.is_file() else ():
        words = text.replace(":", " ").replace(",", " ").split()
        if len(words) >= 4 and words[0] == "seed" and words[2] == "exit" and words[1].isdigit():
            found.setdefault(int(words[1]), []).append(words[3])
    return found


def job(statuses, path, seed, head):
    """Return the line of the training of a seed and None, or None and the reason if the
    seed has no such line by the rule. `head` has the parts that the head of the log must
    have, and says if the log must have a stop check (True) or none (False)."""
    status = statuses.get(seed, [])
    if status != ["0"]:
        return None, f"its statuses are {status}"
    if not Path(path).is_file():
        return None, "it has no log"
    texts, lines = read(path)
    first = next((text for text in texts if text.startswith("task ")), "")
    parts, stop = head
    if not all(part in first for part in parts):
        return None, f"the head of its log is: {first[:90]}"
    # The stop check of the log: the share in the head of `trainings.py`, or the line of
    # the wrapper (the text at the head of the file).
    shares = [part for part in first.split(", ") if part.startswith("give_up ")]
    marks = [text for text in texts if text.startswith("no stop check: ")]
    clear = shares in ([], ["give_up 0.0"]) and not (shares and marks)
    if not clear or not all("('give_up', 0.0)" in text for text in marks):
        return None, "its log does not say what its stop check is"
    off = bool(shares or marks)
    if stop == off:
        return None, f"its log has {'no' if off else 'a'} stop check"
    if any(line.get("seed") != seed for line in lines):
        return None, "its log has a line of another seed"
    mine = [line for line in lines if "training" in line]
    if len(mine) != 1:
        return None, "its log has not exactly one line of a training"
    return mine[0], None


def passes(line):
    return line is not None and line["export"]["passes"] is True


def part_passes(line, part):
    return line is not None and (line[part] or {}).get("passes") is True


def maze(folder, small=SMALL):
    """Return the count of the maze of 16 by 16 cells (the text at the head of the file):
    for each seed if it is `passed`, its line, its `model`, if the model passes at 16 by
    16 cells (`large`) and at the small size (`small`), the line of the small size
    (`before`), and the reason of a seed with no line. And the number of the passed seeds,
    if the share serves, and for each part of `PARTS` the seeds whose model passes at 16
    by 16 cells (`parts`) and at the small size (`small_parts`)."""
    folder = Path(folder)
    statuses = ends(folder / "maze.end")
    found = read(small)[1]
    seeds = {}
    for seed in MAZE_SEEDS:
        # The maze has the stop check of the method.
        head = (("task maze, chain moves, ", ", rest 0.02, ", ", size full, "), True)
        line, reason = job(statuses, folder / f"maze_full_0.02_{seed}.log", seed, head)
        before = [one for one in found if "training" in one and one.get("seed") == seed]
        before = before[0] if len(before) == 1 else None
        one = {"line": line, "reason": reason, "large": passes(line), "before": before}
        one |= {"small": passes(before)}
        one |= {"model": None if line is None else line["export"]["model"]}
        seeds[seed] = one | {"passed": one["large"] and one["small"]}
    count = sum(one["passed"] for one in seeds.values())
    result = {"seeds": seeds, "passed": count, "serves": count >= NEED["maze"]}
    for name, key in (("parts", "line"), ("small_parts", "before")):
        result[name] = {
            part: [seed for seed, one in seeds.items() if part_passes(one[key], part)]
            for part in PARTS
        }
    return result


def checks(path):
    """Return the counts of the training of the first chain of the notes of a seed, which
    is `writes`: the step, the part, the wrong examples and the loss of each check, and
    the facts of the training (None if the notes have no line `fact`). A job that was
    stopped can leave a part of a line: the notes end at the first line that is no JSON."""
    rows = []
    path = Path(path)
    for text in path.read_text().splitlines() if path.is_file() else ():
        try:
            note = json.loads(text)
        except json.JSONDecodeError:
            break
        if not isinstance(note, dict):
            break
        if "fact" in note:
            return rows, note["fact"]
        state = note.get("state", {})
        if "mistakes" in state:
            rows.append((state["step"], state["part"], state["mistakes"], state.get("loss")))
    return rows, None


def twins(first, second, below=STOP):
    """Return the number of the checks of the notes of a training before the step `below`
    (each check with None), that of a second training, and how many checks are the same
    in both, one after the other (the text at the head of the file)."""
    rows = [
        [row for row in checks(path)[0] if below is None or row[0] < below]
        for path in (first, second)
    ]
    return len(rows[0]), len(rows[1]), sum(one == two for one, two in zip(*rows))


def series(path):
    """Return what the notes of a seed say of the stop check (the text at the head of the
    file), or an empty dictionary with no notes of a training:

    - `examples`, `limit`: the examples of the lesson, and the largest count that does
      not stop a training.
    - `at_check`: the wrong examples at the step of the stop check, or None if the notes
      do not have it. `would_stop`: if this count is above the limit.
    - `before`: the number of the checks before that step; `above` and `right`: how many
      of them are above the limit, and how many have no wrong example; `lowest` and
      `highest`: the smallest and the largest count of them.
    - `grow`, `grow_right`, `grow_lowest`: the number of the checks of the first part of
      the training, how many of them have no wrong example, and their smallest count.
    - `last`: the last checks, three at most, each with its step, part and count.
    """
    rows, fact = checks(path)
    rows = [row[:3] for row in rows]
    if fact is None or "examples" not in fact:
        return {}
    limit = int(GIVE_UP * fact["examples"])
    at_check = fact.get("mistakes") if fact.get("stopped") == "the search" else None
    if at_check is None:
        at_check = next((wrong for step, _, wrong in rows if step == STOP), None)
    early = [wrong for step, part, wrong in rows if part == "grow" and step < STOP]
    grow = [wrong for _, part, wrong in rows if part == "grow"]
    result = {"examples": fact["examples"], "limit": limit, "at_check": at_check}
    result |= {"would_stop": None if at_check is None else at_check > limit}
    result |= {"before": len(early), "above": sum(wrong > limit for wrong in early)}
    result |= {"right": sum(wrong == 0 for wrong in early)}
    result |= {"lowest": min(early, default=None), "highest": max(early, default=None)}
    result |= {"grow": len(grow), "grow_right": sum(wrong == 0 for wrong in grow)}
    return result | {"grow_lowest": min(grow, default=None), "last": rows[-3:]}


def sudoku(folder, name):
    """Return the count of a set of the Sudoku of 81 cells (the text at the head of the
    file): its share `rest`, if it has the stop check (`stop`), and for each seed of the
    file of the ends if it is `passed`, its line, the reason of a seed with no line, the
    `model` of the rule, where the training `stopped`, and the numbers of `series`. And
    the seeds that `ran`, the number of the passed seeds, and if the set serves. `name`
    is the name of the set: it gives the share and the stop check."""
    rest, stop = SETS[name]
    folder = Path(folder)
    statuses = ends(folder / "sudoku.end")
    head = (("task sudoku, chain writes, ", f", rest {rest}, ", ", size full, "), stop)
    seeds = {}
    for seed in SUDOKU_SEEDS:
        if seed not in statuses:
            continue
        line, reason = job(statuses, folder / f"sudoku_full_{rest}_{seed}.log", seed, head)
        one = {"line": line, "reason": reason, "passed": passes(line)}
        one |= {"model": None if line is None else line["export"]["model"]}
        one |= {"stopped": None if line is None else line["fine"].get("stopped")}
        seeds[seed] = one | series(folder / f"notes_{seed}.txt")
    count = sum(one["passed"] for one in seeds.values())
    result = {"rest": rest, "stop": stop, "seeds": seeds, "ran": len(seeds), "passed": count}
    return result | {"serves": count >= NEED["sudoku"]}


def earlier(folder=EARLIER):
    """Return the numbers of `series` for the earlier trainings with no resting, for each
    seed that has notes."""
    found = {seed: series(Path(folder) / f"plain_{seed}.txt") for seed in SUDOKU_SEEDS}
    return {seed: one for seed, one in found.items() if one}


def plain(value, drop=()):
    """Return a JSON value without its numbers of seconds, which two runs of the same
    training have with other values, and without the parts `drop` of its first level."""
    if isinstance(value, dict):
        return {
            key: plain(one) for key, one in value.items() if key not in ("seconds", *drop)
        }
    if isinstance(value, list):
        return [plain(one) for one in value]
    return value


def places(one, two, head=""):
    """Return the parts in which two values of a JSON line differ, each as the names on
    the way to it with points between them. Two values of other types differ: true is
    not 1, and 1 is not 1.0."""
    if isinstance(one, dict) and isinstance(two, dict):
        found = []
        for key in sorted(set(one) | set(two)):
            if key in one and key in two:
                found += places(one[key], two[key], f"{head}{key}.")
            else:
                found.append(f"{head}{key}")
        return found
    if isinstance(one, list) and isinstance(two, list) and len(one) == len(two):
        pairs = enumerate(zip(one, two))
        return [place for count, (a, b) in pairs for place in places(a, b, f"{head}{count}.")]
    return [] if type(one) is type(two) and one == two else [head.rstrip(".")]


def differ(first, second):
    """Return the parts in which the lines of two logs of a seed differ, with the parts
    of `same` left out: `first` is the log of the first run. None if the logs do not have
    the same number of JSON lines, or if they have none."""
    lines = [[line for line in read(path)[1] if "kept" not in line] for path in (first, second)]
    if not lines[0] or len(lines[0]) != len(lines[1]):
        return None
    found = []
    for one, two in zip(*lines):
        # A part of `LATER` that the first run did not print is left out of both lines.
        drop = [part for part in LATER.get(one.get("model"), ()) if part not in one]
        found += places(plain(one, drop), plain(two, drop))
    return found


def same(first, second):
    """Return if two logs of a seed have the same lines (the text at the head of the
    file): `first` is the log of the first run. Two logs with no JSON line are not the
    same."""
    return differ(first, second) == []


def again(folder, name):
    """Return for each log of a folder of `again` if the set of its first run (`AGAIN`)
    has a log with this name with the same lines, or None if one of the two folders is
    not there."""
    first, second = Path(folder) / AGAIN[name], Path(folder) / "again" / name
    if not first.is_dir() or not second.is_dir():
        return None
    return {path.name: same(first / path.name, path) for path in sorted(second.glob("*.log"))}


def share_of(count, examples):
    return f"{count} of {examples} examples wrong ({100 * count / examples:.1f}%)"


def series_rows(one):
    """Return the texts of the numbers of `series` of a seed."""
    texts = []
    if one.get("at_check") is not None:
        text = f"        the stop check at the step {STOP}: "
        text += share_of(one["at_check"], one["examples"])
        text += f", the limit is {one['limit']}: "
        texts.append(text + ("above" if one["would_stop"] else "not above"))
    if one.get("before"):
        text = f"        the {one['before']} checks before it: {one['above']} above the limit"
        text += f", {one['right']} with no wrong example, lowest {one['lowest']}"
        text += f", highest {one['highest']} ({100 * one['highest'] / one['examples']:.1f}%)"
        texts.append(text)
        text = f"        the {one['grow']} checks of the first part: {one['grow_right']} with"
        text += f" no wrong example, lowest {one['grow_lowest']}; the last checks: "
        last = ", ".join(f"{step} {part} {wrong}" for step, part, wrong in one["last"])
        texts.append(text + last)
    return texts


def sudoku_row(seed, one):
    """Return the texts of a seed of the Sudoku for the list of the seeds."""
    if one["line"] is None:
        text = f"    {seed}: not passed: {one['reason']}"
        return [text, *(series_rows(one) if "examples" in one else [NO_NOTES])]
    line = one["line"]
    text = f"    {seed}: {'passed' if one['passed'] else 'not passed'}; gives {one['model']}"
    whole, fine, rounded = line["whole"], line["fine"], line["rounded"]
    text += f"; whole numbers exact: {whole.get('exact')}"
    if "wrong_examples" in whole:
        text += f", wrong in the lesson {whole['wrong_examples']}"
        text += f", in the test {whole.get('test_wrong_examples')}"
    # A model whose checks failed with an error has no numbers of its examples.
    for name, model in (("fine", fine), ("rounded", rounded)):
        if "fits" not in model and "failed" not in model:
            continue
        text += f"; {name}: fits {model.get('fits')}, passes {model.get('passes')}"
        if "lesson" in model and "test" in model:
            if name == "fine":
                largest = (model["lesson"].get("largest"), model["test"].get("largest"))
                text += f", largest error {largest[0]} and {largest[1]}"
            else:
                text += f", wrong in the lesson {model['lesson'].get('wrong')}"
        if "failed" in model:
            text += f", its checks failed: {model['failed']}"
    if one["stopped"]:
        text += f"; the training stopped in {one['stopped']}"
    return [text, *(series_rows(one) if "examples" in one else [NO_NOTES])]


def main():
    if len(sys.argv) > 2:
        raise SystemExit("The argument: a folder of logs, or none.")
    folder = Path(sys.argv[1]) if len(sys.argv) == 2 else HERE / "logs" / "full"
    if not folder.is_dir():
        raise SystemExit(f"The folder {folder} is not there.")
    if (folder / "maze").is_dir():
        result = maze(folder / "maze")
        text = f"maze, share 0.02: {result['passed']} of {len(MAZE_SEEDS)} seeds passed"
        text += f" (the rule asks for {NEED['maze']}): the share "
        print(text + ("serves" if result["serves"] else "does not serve"))
        for seed, one in result["seeds"].items():
            if one["line"] is None:
                print(f"    {seed}: not passed: {one['reason']}")
                continue
            text = f"    {seed}: {'passed' if one['passed'] else 'not passed'}"
            text += f"; at 16 by 16 cells: gives {one['model']}, passes {one['large']}"
            print(text + f"; at the small size: passes {one['small']}")
        for name, size in (("parts", "at 16 by 16 cells"), ("small_parts", "at the small size")):
            counts = ", ".join(f"{part} {len(result[name][part])}" for part in PARTS)
            print(f"  the seeds whose model passes {size}: {counts}")
    for name, (rest, stop) in SETS.items():
        if not (folder / name).is_dir():
            continue
        result = sudoku(folder / name, name)
        text = f"{name}, share {rest}, {'with the' if stop else 'no'} stop check: "
        text += f"{result['passed']} of {result['ran']} seeds passed"
        text += f", {len(SUDOKU_SEEDS) - result['ran']} seeds did not run"
        text += f" (the rule asks for {NEED['sudoku']} of {len(SUDOKU_SEEDS)}): the set "
        print(text + ("serves" if result["serves"] else "does not serve"))
        for seed, one in result["seeds"].items():
            print("\n".join(sudoku_row(seed, one)))
            other = folder / TWINS.get(name, "") / f"notes_{seed}.txt"
            if name in TWINS and other.is_file():
                first, second, both = twins(other, folder / name / f"notes_{seed}.txt")
                text = f"        the training of the seed that stopped has {first} checks"
                print(text + f" before the stop check, this one {second}: {both} the same")
    found = earlier()
    if found:
        print("earlier trainings, no resting, with the stop check (`removal_at_81`):")
        for seed, one in found.items():
            print("\n".join([f"    {seed}:", *series_rows(one)]))
    for name in AGAIN:
        logs = again(folder, name)
        if logs is not None:
            count = sum(logs.values())
            print(f"again, {name}: {count} of {len(logs)} logs have the lines of the first run")
            for log, good in logs.items():
                if not good:
                    other = differ(folder / AGAIN[name] / log, folder / "again" / name / log)
                    print(f"    {log}: other lines" + (f": {', '.join(other)}" if other else ""))
            for notes in sorted((folder / "again" / name).glob("notes_*.txt")):
                first, second, both = twins(folder / AGAIN[name] / notes.name, notes, None)
                text = f"    {notes.name}: the training of the first run has {first} checks"
                print(text + f", this one {second}: {both} the same")


if __name__ == "__main__":
    main()
