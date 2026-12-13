"""Train a chain with the method `shared` of the module: `inner.train` with a chain of
`inner.SHARED_CHAINS`. Print the result of the chain and of each of its trainings.

    python module_run.py sudoku
    python module_run.py maze size=full seeds=0,1 tries=4
    python module_run.py sat chain=conflict

The first argument is the task: sudoku, maze or sat. Then key=value: `chain` (the name of a
chain of the task in `inner.SHARED_CHAINS`: with none, the first one, which is `guess` for
sudoku, `moves` for maze and `values` for sat), `size` (small or full), `seeds`, `spare`,
`tight` and `plain` (names of blocks with a plus between them; `tight=none` is no block),
`sites` (a name of `inner.Chain.sites`, as `one` for a training with no shared weights:
the chain `guess` has no such training), `small` (True: the training has the sizes of the
small model, `inner.Chain.small`), and the options of `inner.SHARED` and of `inner.learn`
that `train` does not set itself, as `tries`, `give_up`, `steps` or `device`. A value is a
number, True, False, or a text (`device=cpu`).

A chain of the task that is not in `inner.SHARED_CHAINS` runs as a try: the blocks of the
chain of `inner.CHAINS` with this name, the method "shared", and no numbers of its own. It
needs `sites`:

    python module_run.py sudoku chain=conflict sites=one excite=False cost=1e-4
"""

import dataclasses
import sys

from bdh_sudoku.backtracking import inner, shared


def value_of(text):
    """Return the value of an option: True, False, a whole number, a number, or the text."""
    if text in ("True", "False"):
        return text == "True"
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def main():
    task = sys.argv[1]
    options = dict(item.split("=") for item in sys.argv[2:])
    full = options.pop("size", "small") == "full"
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    size = shared.Sizes(3, **shared.BASE) if full else inner.SMALL_SIZES
    training = dict(inner.TRAINING if full else inner.SMALL_TRAINING)
    training.pop("seed", None)
    training["spare"] = int(options.pop("spare", training["spare"]))
    chains = {chain.name: chain for chain in inner.SHARED_CHAINS[task]}
    name = options.pop("chain", next(iter(chains)))
    if name in chains:
        chain = chains[name]
    else:
        # A try: a chain of the task with no settings for the method.
        base = next(one for one in inner.CHAINS[task] if one.name == name)
        chain = inner.Chain(base.name, base.inner, base.taught, method="shared")
    if "sites" in options:
        chain = dataclasses.replace(chain, sites=options.pop("sites"))
    if "small" in options:
        # The training has the sizes of the small model, for a model of each size.
        small = inner.SMALL_SIZES if value_of(options.pop("small")) else None
        chain = dataclasses.replace(chain, small=small)
    if "plain" in options:
        chain = dataclasses.replace(chain, plain=tuple(options.pop("plain").split("+")))
    if "tight" in options:
        names = options.pop("tight")
        tight = () if names == "none" else tuple(names.split("+"))
        chain = dataclasses.replace(chain, tight=tight)
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    more = {name: value_of(value) for name, value in options.items()}
    print(f"{task}, {'full' if full else 'small'} size, {chain}, {training}, {more}", flush=True)
    for seed in seeds:
        _, (fact,) = inner.train(
            size, model, (task,), {task: (chain,)}, seed=seed, **training, **more
        )
        print(f"seed {seed}: {inner._line(fact)}", flush=True)
        for one in fact.get("tried", ()):
            print(f"    {one}", flush=True)


if __name__ == "__main__":
    main()
