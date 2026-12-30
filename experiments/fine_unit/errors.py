"""Whole searches with learned sums that are wrong by a known amount, and no training.

The script takes the hand-written model. It makes learned outputs into pairs with a fine unit
(`fine.paired`): each weight to such a neuron is multiplied by the unit, as a trained weight in
steps of 1 / unit would be stored. Then it adds an error to each sum, a share of the unit of
the rule, and runs the model on made-up problems. A run is the same as the run of the
hand-written model if both stop in the same round with the same answer, and the same neurons
have an output in each round.

The errors, each for each share of `SHARES`:

- "too large": the sum of each neuron is too large by the share, in each round.
- "too small": too small by the share.
- "random signs": too large for a random half of the neurons and too small for the others.
- "random weights": each weight from a source of the block has a random error, also a weight
  that the hand-written rule does not have. The errors of the weights of one neuron add up
  to the share at most, for the largest outputs of its sources.

A share below one half must change no run: the threshold of a pair is one half. The shares of
`PLANTED` are above one half. They must change runs: they show that the comparison can fail.

The neurons with pairs, in two sets:

- "border": the groups that a hand-written neuron reads. The neurons of the inner blocks of
  the chains (`inner.SHARED_CHAINS`) keep their whole numbers.
- "each": each learned group whose readers need 0 or 1 only (`fine.learned_groups`).

Run it from the root of the repository:

    python experiments/fine_unit/errors.py size=small problems=300

`tasks=sudoku,maze` runs a part of the tasks. Each case runs two times: as it is, and with the
test of the memory of `shared.run`.
"""

import sys

import numpy as np

from bdh_sudoku.backtracking import fast, fine, trained

# The units of the pairs: a weight is stored in steps of 1 / unit. 1 is the model with pairs
# and whole numbers.
UNITS = (512, 65_536)
# The errors of a sum, as shares of the unit of the rule.
SHARES = (0.02, 0.30, 0.45)
# Shares above the threshold of a pair: each must change runs.
PLANTED = (0.60,)
KINDS = ("too large", "too small", "random signs", "random weights")
SETS = ("border", "each")


def blocks_of(task, groups):
    """Return the blocks of a task whose groups are all in `groups`."""
    return [block for block in trained.BLOCKS[task] if set(block.targets) <= set(groups)]


def errors(model, task, groups, size, kind, rng, largest):
    """Return the extra edges of `fine.paired` for the errors of one case, or None for no
    error. `size` is the error of a sum in the unit of the pairs, and `largest` has the
    largest output of each neuron of the model in the runs of the hand-written model."""
    if not size:
        return None
    on = model.groups[f"{task}.on"]
    if kind == "random weights":
        parts = []
        for block in blocks_of(task, groups):
            sources = trained.neurons(model, task, block)[1]
            most = np.maximum(largest[sources], 1)
            parts.append(fine.weight_errors(model, task, block, size, rng, most))
        return tuple(np.concatenate(column) for column in zip(*parts, strict=True))
    neurons = fine.group_neurons(model, task, groups)
    signs = {"too large": 1, "too small": -1}.get(kind)
    if signs is None:
        signs = rng.choice(np.array([-1, 1]), size=len(neurons))
    return fine.bias_errors(neurons, on, size, signs)


def main():
    options = dict(word.split("=") for word in sys.argv[1:])
    name, count = options.get("size", "small"), int(options.get("problems", 300))
    tasks = options.get("tasks", ",".join(trained.TASKS)).split(",")
    wrong = set(options) - {"size", "problems", "tasks"} or set(tasks) - set(trained.TASKS)
    if wrong or name not in fine.SIZES or count < 1:
        raise SystemExit("usage: errors.py size=small|full problems=<1 or more> [tasks=a,b]")
    size, pool = fine.SIZES[name]
    model = fine.hand_model(name)
    first = fast.FastKernel(model)
    rounds = fine.ROUNDS[name]
    print(f"size {name}: {size}, pool {pool}, {model.count} neurons")
    for task in tasks:
        texts = fine.texts(task, size, count, fine.SEED + 10 * trained.TASKS.index(task))
        read = model.groups[fine.READ[task]]
        on = model.groups[f"{task}.on"]
        for wipe in (False, True):
            base = fine.trace(first, texts, read, rounds, wipe)
            how = ", with each output set to 0 at each rest" if wipe else ""
            print(f"\n{task}{how}: {fine.summary(texts, base.runs)}")
            for which in SETS:
                groups = fine.learned_groups(task, inner_too=which == "each")
                neurons = fine.group_neurons(model, task, groups)
                print(f"  {which}: {len(neurons)} pairs, the groups {', '.join(groups)}")

                def case(unit, share, kind, neurons=neurons, groups=groups, base=base, wipe=wipe):
                    # The same errors with the test of the memory and without it.
                    rng = np.random.default_rng([fine.SEED, unit, int(1000 * share)])
                    extra = errors(model, task, groups, int(share * unit), kind, rng, base.largest)
                    changed = fine.paired(model, neurons, on, unit, extra)
                    try:
                        second = fast.FastKernel(changed)
                    except ValueError as error:
                        return f"no run: {error}"
                    result = fine.compare(base, second, texts, read, rounds, wipe)
                    text = f"{result['same_neurons']} of {result['runs']} runs the same"
                    if result["same_end"] != result["same_neurons"]:
                        text += f" ({result['same_end']} end in the same way)"
                    if result["overflow"]:
                        text += " (a number of a run does not fit into 64 bits)"
                    return text

                print(f"    unit 1, no error: {case(1, 0.0, '')}")
                for unit in UNITS:
                    print(f"    unit {unit}, no error: {case(unit, 0.0, '')}")
                    for share in SHARES:
                        for kind in KINDS:
                            print(f"    unit {unit}, error {share:.2f}, {kind}: "
                                  f"{case(unit, share, kind)}")
                    for share in PLANTED:
                        for kind in KINDS[:2]:
                            print(f"    unit {unit}, error {share:.2f}, {kind}, must change runs: "
                                  f"{case(unit, share, kind)}")


if __name__ == "__main__":
    main()
