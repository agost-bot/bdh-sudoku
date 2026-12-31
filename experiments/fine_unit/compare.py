"""Count the trainings of `compare.sh` or of `earlier.sh` that give a model that passes,
from their logs.

    python compare.py comparison
    python compare.py earlier
    python compare.py comparison <folder of other logs>

The first argument is the name of a set of runs (`PLANS`): `comparison` for the logs of
`compare.sh`, and `earlier` for the logs of `earlier.sh`. The second one is the folder of
the logs: without it, `logs/comparison` or `logs/earlier` next to this file, which have the
runs of 2026-12-31. The script prints the counts of each share of resting and each task, a
line for each seed, and for the comparison its result.

**The rule of the comparison** (the text at the head of `compare.sh` has it too). A
**job** is one run of `trainings.py`: one task, one share, some seeds. A seed is
**passed** if its job ends with the exit status 0, the log of the job has exactly one line
of a training for the seed, and `export.passes` of this line is the value true. A job is
a failed job, and none of its seeds is passed, if the file of the statuses has no status
or more than one for it, if it has no log, if the first line of its log names another
task or another share, or if its log has a line of a seed that is not its own. A share
**serves** a task if as many seeds are passed as `need` has for the task. The result is
the first share of the list that serves each task, or none.
"""

import json
import sys
from pathlib import Path

# The parts of a line of a training that are counted: the model that the training gives,
# the same with fine steps only, and each model alone.
PARTS = ("export", "fine_only", "whole", "fine", "simple", "rounded")
PLANS = {
    "comparison": {
        "end": "compare.end",
        "rests": ("0.0", "0.02"),
        "need": {"sudoku": 10, "maze": 9},
        "jobs": {
            "sudoku": {"a": list(range(600, 720, 20)), "b": list(range(720, 840, 20))},
            "maze": {"c": list(range(1200, 1440, 20))},
        },
    },
    "earlier": {
        "end": "earlier.end",
        "rests": ("0.0", "0.02", "0.05", "0.1"),
        "need": None,
        "jobs": {
            "sudoku": {"a": [400, 401, 402], "b": [403, 404, 405]},
            "maze": {"c": [30, 31, 32, 33]},
        },
    },
}


def statuses(path):
    """Return the statuses of the jobs of a file of statuses: a list for each job, by its
    name. A line of a job is `<task> <share> <name>: exit <status>`."""
    found = {}
    for text in Path(path).read_text().splitlines() if Path(path).is_file() else ():
        if ": " in text:
            name, status = text.split(": ", 1)
            found.setdefault(name, []).append(status)
    return found


def job(folder, ends, task, rest, name, seeds):
    """Return the lines of the trainings of a job, a list for each of its seeds, and the
    reason if the job is a failed job (or None)."""
    found = {seed: [] for seed in seeds}
    status = ends.get(f"{task} {rest} {name}", [])
    if status != ["exit 0"]:
        return found, f"its statuses are {status}"
    path = Path(folder) / f"{task}_{rest}_{name}.log"
    if not path.is_file():
        return found, "it has no log"
    texts = path.read_text().splitlines()
    head = texts[0] if texts else ""
    if not head.startswith(f"task {task}, ") or f", rest {rest}, " not in head:
        return found, f"the first line of its log is: {head[:80]}"
    lines = [json.loads(text) for text in texts if text.startswith("{")]
    for line in lines:
        if line.get("seed") not in found:
            return {seed: [] for seed in seeds}, f"its log has the seed {line.get('seed')}"
        if "whole" in line:
            found[line["seed"]].append(line)
    return found, None


def counted(folder, plan):
    """Return the counts of a set of runs (the text at the head of the file).

    The result has `cells`: for each share and each task the number of its `seeds`, the
    passed seeds for each part of `PARTS` (`export` is the count of the rule), the
    `models` that the trainings give with the number of the seeds of each, the reasons
    of the `failed` jobs, and `lines`, the line of the training of each seed that has
    exactly one. With `need` in the plan it also has `serves`, for each share, and
    `result`, the share of the result or None.
    """
    ends = statuses(Path(folder) / plan["end"])
    cells = {}
    for rest in plan["rests"]:
        cells[rest] = {}
        for task, jobs in plan["jobs"].items():
            cell = {"seeds": 0, "models": {}, "failed": [], "lines": {}}
            cell |= dict.fromkeys(PARTS, 0)
            for name, seeds in jobs.items():
                cell["seeds"] += len(seeds)
                found, failed = job(folder, ends, task, rest, name, seeds)
                if failed is not None:
                    cell["failed"].append(f"the job {name}: {failed}")
                for seed, lines in found.items():
                    if len(lines) != 1:
                        continue
                    line = cell["lines"][seed] = lines[0]
                    for part in PARTS:
                        cell[part] += (line[part] or {}).get("passes") is True
                    model = str(line["export"]["model"])
                    cell["models"][model] = cell["models"].get(model, 0) + 1
            cells[rest][task] = cell
    result = {"cells": cells}
    if plan["need"] is not None:
        result["serves"] = {
            rest: all(cells[rest][task]["export"] >= count for task, count in plan["need"].items())
            for rest in plan["rests"]
        }
        result["result"] = next((rest for rest in plan["rests"] if result["serves"][rest]), None)
    return result


def row(seed, line):
    """Return the text of the line of a training for the list of the seeds."""
    if line is None:
        return f"    {seed}: not exactly one line of a training"
    fine, simple = line["fine"], line["simple"]
    text = f"    {seed}: gives {line['export']['model']}, passes {line['export']['passes']}"
    text += f"; fine steps only: {line['fine_only']['model']}, {line['fine_only']['passes']}"
    text += f"; whole numbers: {line['whole'].get('exact')}"
    text += f"; fine fits: {fine.get('fits')}"
    if simple is not None:
        pools = simple.get("simpler", {}).get("pools", {})
        left = {name: (pool["in_use"], pool["left"]) for name, pool in pools.items()}
        text += f"; simple fits: {simple.get('fits')} {left}"
    stopped = fine.get("stopped")
    return text + (f"; the training stopped in {stopped}" if stopped else "")


def main():
    if len(sys.argv) not in (2, 3) or sys.argv[1] not in PLANS:
        raise SystemExit(f"The arguments: one of {', '.join(PLANS)}, and a folder of logs or none.")
    plan = PLANS[sys.argv[1]]
    folder = Path(__file__).parent / "logs" / sys.argv[1]
    if len(sys.argv) == 3:
        folder = Path(sys.argv[2])
        if not (folder / plan["end"]).is_file():
            raise SystemExit(f"The folder {folder} has no file {plan['end']}.")
    result = counted(folder, plan)
    for rest, tasks in result["cells"].items():
        for task, cell in tasks.items():
            need = "" if plan["need"] is None else f" (the rule asks for {plan['need'][task]})"
            print(f"share {rest}, {task}: {cell['export']} of {cell['seeds']} seeds passed{need}")
            alone = ", ".join(f"{part} {cell[part]}" for part in PARTS[1:])
            print(f"  {alone}; models {cell['models']}")
            for text in cell["failed"]:
                print(f"  failed: {text}")
            for seeds in plan["jobs"][task].values():
                for seed in seeds:
                    print(row(seed, cell["lines"].get(seed)))
        if "serves" in result:
            print(f"the share {rest} serves each task: {result['serves'][rest]}")
    if "result" in result:
        share = result["result"]
        print("result: no share" if share is None else f"result: the share {share}")


if __name__ == "__main__":
    main()
