"""List the neurons that read each group of neurons with a target, in the model with the
net, and count the groups that a longer chain could leave with no target.

    python readers.py size=small

The argument is key=value: `size` (small or full: small). An argument that is there twice
is an error.

A chain is a set of blocks that one training solves together (`inner.Chain`). Its inner
neurons have no target: the training finds what they say from the targets at the end of
the chain. A group of neurons with a target can be a group of inner neurons of a longer
chain only if each neuron that reads it learns in that chain too. A hand-written neuron
that reads the group needs what the group says today, and only a target keeps that.

A neuron reads a group in one of three ways (`graph.Model`):

- `input`: it has an input weight from a neuron of the group (gx).
- `gate`: the attention value of a neuron of the group opens or closes its gate (gy).
- `memory`: a neuron of the group is the key or the value of a synapse that the Hebbian
  rule writes (gs). The hand-written attention reads this memory.

A reader is **learned** if the weight is a weight of a table of a chain: an input weight
of a block of a chain of `inner.COST_CHAINS`, from a group that the block reads. Each
other reader is hand-written: a gate and a synapse always are.

A line has one group with a target: `task`, `chain`, `block`, `group`, its number of
`neurons`, the groups of its hand-written readers (`hand`, with the way of each) and of
its learned readers (`learned`), and `inner`: no hand-written neuron reads the group.
The last line has the counts.
"""

import json
import sys

import numpy as np

from bdh_sudoku.backtracking import inner, shared, trained


def owners(model):
    """Return the name of the group of each neuron: the first group of the model that has
    it, or None."""
    owner = np.full(model.count, None, dtype=object)
    for name, numbers in model.groups.items():
        numbers = np.asarray(numbers).ravel()
        fresh = numbers[[owner[number] is None for number in numbers]]
        owner[fresh] = name
    return owner


def learned_edges(model):
    """Return which edges of gx are weights of a table of a chain of `inner.COST_CHAINS`."""
    learned = np.zeros(len(model.gx_target), dtype=bool)
    for task, chains in inner.COST_CHAINS.items():
        for chain in chains:
            for name in (*chain.inner, *chain.taught):
                targets, sources = trained.neurons(model, task, trained.block_of(task, name))
                is_target = np.zeros(model.count, dtype=bool)
                is_target[targets] = True
                is_source = np.zeros(model.count, dtype=bool)
                is_source[sources] = True
                learned |= is_target[model.gx_target] & is_source[model.gx_source]
    return learned


def readers(model):
    """Return the lines of the groups with a target of the chains of `inner.COST_CHAINS`."""
    owner, learned = owners(model), learned_edges(model)
    lines = []
    for task, chains in inner.COST_CHAINS.items():
        for chain in chains:
            for name in chain.taught:
                for target in trained.block_of(task, name).targets:
                    group = np.asarray(model.groups[f"{task}.{target}"]).ravel()
                    inside = np.zeros(model.count, dtype=bool)
                    inside[group] = True
                    by_hand, by_table = set(), set()
                    from_group = inside[model.gx_source]
                    for edge in np.flatnonzero(from_group):
                        reader = owner[model.gx_target[edge]]
                        (by_table if learned[edge] else by_hand).add(("input", reader))
                    for edge in np.flatnonzero(inside[model.gy_value]):
                        by_hand.add(("gate", owner[model.gy_target[edge]]))
                    if inside[model.gs_key].any() or inside[model.gs_value].any():
                        by_hand.add(("memory", "synapses"))
                    lines.append(
                        {
                            "task": task,
                            "chain": chain.name,
                            "block": name,
                            "group": target,
                            "neurons": len(group),
                            "hand": sorted(map(list, by_hand)),
                            "learned": sorted(map(list, by_table)),
                            "inner": not by_hand,
                        }
                    )
    return lines


def main():
    keys = [item.split("=")[0] for item in sys.argv[1:]]
    if len(set(keys)) != len(keys):
        twice = sorted(key for key in set(keys) if keys.count(key) > 1)[0]
        raise SystemExit(f"The argument `{twice}` is there twice.")
    options = dict(item.split("=") for item in sys.argv[1:])
    size_name = options.pop("size", "small")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    model = shared.build(
        size.rows, size.columns, size.variables, size.clauses, size.order, inner.NET_FORM
    )
    print(f"{size_name} size, {model.count} neurons", flush=True)
    lines = readers(model)
    for line in lines:
        print(json.dumps(line), flush=True)
    free = [f"{line['task']}.{line['group']}" for line in lines if line["inner"]]
    print(json.dumps({"groups": len(lines), "inner": len(free), "names": free}), flush=True)


if __name__ == "__main__":
    main()
