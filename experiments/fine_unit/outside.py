"""Count the inputs of the maze for which a simple model of a training differs from its
model in fine steps, and how many of them have no position of the search.

    python outside.py share=0.0
    python outside.py share=0.02 seeds=1200,1260 device=cpu

`compare.sh` keeps the copy of the last stage of each training of the maze in the folder
`copies_maze_<share>` next to its logs. For each seed, this script makes the lesson of the
training again, and three sets of tables from the copy:

- `fine`: the weights of the last stage in fine steps (`fine.stepped`).
- `silent`: `fine` with input weights of 0 for each inner neuron that gives 0 in each
  example of the lesson (`silent_of`). This is the first change of `fine.simpler` alone.
- `simple`: the tables of `fine.simpler`, as `trainings.py` calls it.

The script stops if what `fine.simpler` says of the pools is not what the log of the
training has: then the lesson or the copy is not that of the training. It stops too if
its own count of the silent neurons in use is not that of `fine.simpler`. It runs the three
sets of tables on each input of the chain (`trainings.maze_inputs`: the search in no cell or
in one cell, with each set of free cells), and prints a line of JSON for each seed:

- `lesson`: the number of its `examples`, how many of them have no position
  (`no_position`), and how many `different` inputs they are.
- `silent` and `simple`: the `inputs` for which a pair of `move` gives another output than
  with `fine`, and how many of these have no position (`no_position`).

The arguments are key=value: `share` (0.0), `seeds` (each seed of the log of the share
whose simple model fits), `device` (cpu, or cuda) and `logs` (the folder of the logs and of
the copies: `logs/comparison` next to this file). The copies of the comparison are not in
the repository: `compare.sh` with a new folder makes logs and copies again.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

from bdh_sudoku.backtracking import fine, inner, shared, trained

HERE = Path(__file__).resolve().parent
PAIRS, UNIT = ("move",), 65536
# The numbers of a lesson of `../maze_ways/train.py` at the small sizes: its mazes and its
# random states. The seed of the lesson is the seed of the run plus this number.
MAZES, RANDOM, PLUS = 2000, 300_000, 10
# The examples of one piece of a lesson.
PIECE = 65_536


def silent_of(layout, tables, given, device):
    """Return the inner neurons of a chain that give 0 in each of some examples: for each
    inner block, true for such a neuron. `tables` are those of `fine.stepped` with the
    pairs of `PAIRS`."""
    import torch

    device = trained._device(device)
    used = {
        name: torch.as_tensor(table, dtype=torch.float64, device=device)
        for name, table in tables.items()
    }
    cut, fires = fine.cut_of(UNIT), {}
    count = len(next(iter(given.values())))
    with torch.no_grad():
        for begin in range(0, count, PIECE):
            values = {
                name: torch.as_tensor(
                    value[begin : begin + PIECE], dtype=torch.float64, device=device
                )
                for name, value in given.items()
            }
            for block, total in fine._sums(layout, used, values, cut, PAIRS):
                if block.name in layout.inner:
                    some = ((total >= cut) if block.name in PAIRS else (total > 0)).any(dim=0)
                    fires[block.name] = some | fires.get(block.name, False)
    return {name: ~some.cpu().numpy() for name, some in fires.items()}


def moves_of(layout, tables, given, device):
    """Return the outputs of the pairs of `move` for some inputs (inputs, neurons)."""
    import torch

    device = trained._device(device)
    used = {
        name: torch.as_tensor(table, dtype=torch.float64, device=device)
        for name, table in tables.items()
    }
    values = {
        name: torch.as_tensor(value, dtype=torch.float64, device=device)
        for name, value in given.items()
    }
    cut = fine.cut_of(UNIT)
    with torch.no_grad():
        for block, total in fine._sums(layout, used, values, cut, PAIRS):
            if block.name == "move":
                return (total >= cut).cpu().numpy()
    raise ValueError("The chain has no block `move`.")


def logged(path):
    """Return the part `simpler` of the line of each training of a log whose simple model
    fits, by its seed."""
    found = {}
    for text in Path(path).read_text().splitlines():
        if text.startswith("{"):
            line = json.loads(text)
            if (line.get("simple") or {}).get("fits"):
                found[line["seed"]] = line["simple"]["simpler"]
    return found


def script():
    """Return the script of the trainings as a module."""
    spec = importlib.util.spec_from_file_location("fine_unit_trainings", HERE / "trainings.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def outside(layout, size, copy, seed, device, said):
    """Return the line of a seed (the text at the head of the file). `copy` has the tables
    of the kept copy, and `said` the part `simpler` of the log."""
    trainings = script()
    wide = fine.stepped(layout, copy, UNIT, PAIRS)
    roles = inner._maze_lesson(size, MAZES, RANDOM, 0, seed + PLUS)["roles"]
    lesson = inner.examples(layout, roles)
    simple, facts = fine.simpler(layout, wide, UNIT, lesson[0], PAIRS, device, trainings.NEAR)
    if facts != said:
        raise SystemExit(f"The seed {seed}: the log has other numbers of `fine.simpler`.")
    silent, quiet = {name: table.copy() for name, table in wide.items()}, {}
    in_use = inner._in_use(layout, wide)
    # The first change of `fine.simpler`. The table of its result does not say which
    # neurons it is: the second change can make each input weight of a neuron 0 too.
    masks = silent_of(layout, wide, lesson[0], device)
    for block in layout.blocks:
        if block.name not in layout.inner:
            continue
        mask = masks[block.name]
        silent[block.name][mask] = 0
        for pool in layout.pools[block.name]:
            quiet["+".join(pool)] = int((in_use[pool] & mask[layout.lines_of(block, pool)]).sum())
    if quiet != {name: pool["silent"] for name, pool in facts["pools"].items()}:
        raise SystemExit(f"The seed {seed}: `fine.simpler` has other silent neurons.")
    every = inner.examples(layout, trainings.maze_inputs(size))[0]
    none = ~np.asarray(every["here"]).astype(bool).any(axis=1)
    first = moves_of(layout, wide, every, device)
    here, free = (np.asarray(lesson[0][name]).astype(bool) for name in ("here", "free"))
    line = {"seed": seed, "pools": facts["pools"], "inputs": len(none)}
    line["lesson"] = {
        "examples": len(here),
        "no_position": int((~here.any(axis=1)).sum()),
        "different": len(np.unique(np.concatenate([here, free], axis=1), axis=0)),
    }
    for name, tables in (("silent", silent), ("simple", simple)):
        differ = (moves_of(layout, tables, every, device) != first).any(axis=1)
        line[name] = {"inputs": int(differ.sum()), "no_position": int((differ & none).sum())}
    return line


def main():
    # The name of a folder can have the sign `=`.
    options = dict(item.split("=", 1) for item in sys.argv[1:])
    share, device = options.pop("share", "0.0"), options.pop("device", "cpu")
    seeds = options.pop("seeds", None)
    logs = Path(options.pop("logs", HERE / "logs" / "comparison"))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    said = logged(logs / f"maze_{share}_c.log")
    seeds = sorted(said) if seeds is None else [int(seed) for seed in seeds.split(",")]
    if set(seeds) - set(said):
        raise SystemExit("The log has no simple model that fits for a seed of the argument.")
    size = inner.SMALL_SIZES
    model = shared.build(
        size.rows, size.columns, size.variables, size.clauses, size.order, inner.NET_FORM
    )
    spare = inner.SMALL_TRAINING["spare"]
    layout = inner.Layout("maze", inner.ANSWER_MAZE[0], inner.sizes_of(model, "maze"), spare)
    print(f"share {share}, seeds {seeds}, unit {UNIT}, device {device}", flush=True)
    for seed in seeds:
        copy = dict(np.load(logs / f"copies_maze_{share}" / f"maze_{seed}_{seed}.npz"))
        print(json.dumps(outside(layout, size, copy, seed, device, said[seed])), flush=True)


if __name__ == "__main__":
    main()
