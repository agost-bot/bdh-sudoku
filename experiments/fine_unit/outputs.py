"""The list of the learned outputs of the three tasks, and what the readers of each need.

For each group of neurons that a block of `trained.BLOCKS` learns, the script says:

- the largest output of a neuron of the group in the runs of the hand-written model,
- which groups read it by an edge of gx, which gates read its attention value, the keys of
  its synapses, its gate, and the program outside the model that reads it, if there is one,
- whether the runs are the same if the group is pairs with the unit 1 (`fine.paired`). The
  input `x` of each of its neurons is then 1 where it was 1 or more. The model with the pairs
  and the hand-written model run the same problems, and `fine.compare` compares each run. A
  line of the result also has the largest output of the group with the pairs, and the groups
  that have another number in a run that is the same.

Then the script makes more than one group pairs at once: the groups of a block with more than
one group, each group but the two counts of the Sudoku, and each group with the two counts
in the model of `fine.open_from_one_count`.

Run it from the root of the repository, with the size "small" or "full" and the number of
problems of each task:

    python experiments/fine_unit/outputs.py size=small problems=300

`tasks=sudoku,maze` runs a part of the tasks. Each comparison runs two times: as it is, and
with the test of the memory of `shared.run`, which sets each output to 0 at each rest of the
search.

The problems are made up (`fine.texts`).
"""

import sys

import numpy as np

from bdh_sudoku.backtracking import fast, fine, trained


def group_names(model):
    """Return the name of the group of each neuron of a model."""
    names = np.full(model.count, "", dtype=object)
    for name, numbers in model.groups.items():
        names[np.ravel(numbers)] = name
    return names


def readers(model, task, neurons, names):
    """Return how the model reads some neurons of a task, as a text: the groups with an edge
    of gx from them, the groups whose gate reads their attention value, and the groups of
    the keys of their synapses. Then the gate of the neurons: "plain" if it reads the neuron
    `start` of the task only, as the gate of each plain neuron does. And True if one of the
    neurons is the key of a synapse."""
    mine = np.zeros(model.count, dtype=bool)
    mine[neurons] = True

    def short(found):
        return ", ".join(sorted({name.removeprefix(f"{task}.") for name in found})) or "-"

    by_edge = short(names[model.gx_target[mine[model.gx_source]]])
    by_gate = short(names[model.gy_target[mine[model.gy_value]]])
    keys = short(names[model.gs_key[mine[model.gs_value]]])
    gates = set(names[model.gy_value[mine[model.gy_target]]])
    gate = "plain" if gates == {f"{task}.start"} else f"reads {short(gates)}"
    text = f"edges to: {by_edge} | gates of: {by_gate} | keys of its synapses: {keys}"
    return f"{text} | its gate: {gate}", bool(mine[model.gs_key].any())


def main():
    options = dict(word.split("=") for word in sys.argv[1:])
    name, count = options.get("size", "small"), int(options.get("problems", 300))
    tasks = options.get("tasks", ",".join(trained.TASKS)).split(",")
    known = {"size", "problems", "tasks"}
    wrong = set(options) - known or set(tasks) - set(trained.TASKS)
    if wrong or name not in fine.SIZES or count < 1:
        raise SystemExit("usage: outputs.py size=small|full problems=<1 or more> [tasks=a,b]")
    size, pool = fine.SIZES[name]
    model = fine.hand_model(name)
    first = fast.FastKernel(model)
    names = group_names(model)
    print(f"size {name}: {size}, pool {pool}, {model.count} neurons")
    for task in tasks:
        texts = fine.texts(task, size, count, fine.SEED + 10 * trained.TASKS.index(task))
        read = model.groups[fine.READ[task]]
        on = model.groups[f"{task}.on"]
        for wipe in (False, True):
            base = fine.trace(first, texts, read, fine.ROUNDS[name], wipe)
            how = ", with each output set to 0 at each rest" if wipe else ""
            print(f"\n{task}{how}: {fine.summary(texts, base.runs)}")

            def as_pairs(groups, changed=model, base=base, wipe=wipe):
                neurons = fine.group_neurons(model, task, groups)
                second = fine.Kernel(fine.paired(changed, neurons, on))
                result = fine.compare(base, second, texts, read, wipe)
                text = f"    as pairs: {fine.verdict(result)}"
                if result["same"]:
                    largest = int(result["largest"][neurons].max(initial=0))
                    other = ", ".join(result["changed"]) or "-"
                    text += f" | largest output {largest} | other numbers in: {other}"
                return text

            for block in trained.BLOCKS[task]:
                kind = "a sum with other inputs" if block.linear else "relu of its sum"
                for group in block.targets:
                    neurons = model.groups[f"{task}.{group}"].ravel()
                    text, is_key = readers(model, task, neurons, names)
                    largest = int(base.largest[neurons].max(initial=0))
                    print(f"  {group} (block {block.name}, {kind}): largest output {largest}")
                    if not wipe:
                        outside = fine.READ_OUTSIDE.get(f"{task}.{group}", "-")
                        text += f" | read outside the model by: {outside}"
                        print(f"    {text}{' | IT IS THE KEY OF A SYNAPSE' if is_key else ''}")
                    print(as_pairs([group]))
                if len(block.targets) > 1:
                    print(f"  {' and '.join(block.targets)} together")
                    print(as_pairs(block.targets))
            counts = fine.AMOUNTS[task]
            print(f"  each group{' but the two counts' if counts else ''} at once")
            print(as_pairs(fine.learned_groups(task)))
            if counts:
                print("  three_up and open together")
                print(as_pairs(["three_up", "open"]))
                print("  each group at once, with open from one count")
                every = fine.learned_groups(task, counts=True)
                print(as_pairs(every, fine.open_from_one_count(model)))


if __name__ == "__main__":
    main()
