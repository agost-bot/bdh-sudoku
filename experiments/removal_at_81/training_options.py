"""Train the removal of candidates from the count with other options of its training.

    python training_options.py returns=8 cost=1e-4 tries=1 size=full task=sudoku seeds=400 pool=24

**The question.** At 81 cells, a training of the chain `writes` with the count of the
removal (`ruled=1` of `../never_both/learn.py`) is right in each example at some of its
checks, and it does not stay right (`README.md`). Does it stay right with another option
of the training?

The arguments are key=value. `returns`, `rate` and `eps` are options of `inner.learn` for
the chain `writes`: the largest mean number of places that a mistake has, up to the next
check, in the part of the batches that is drawn from the list of mistakes (a draw from the
whole lesson can be a mistake too), the size of a step, and the number `eps` of the optimizer, below
which a gradient moves a weight less. `cost` is the cost of the size of a weight of the
chain, and `tries` is the largest number of trainings of the chain. Without one of them,
the chain has what `inner.RULED_WRITES` has. Each other argument is one of
`../never_both/learn.py`, which this script runs with `ruled=1`. The first line of the
output has the options of the chain and the number of its trainings, and the cost if it is
not that of `inner.RULED_WRITES`. The other lines are those of that script. A wrong
argument ends the script with the reason.
"""

import dataclasses
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "never_both"))

import learn  # noqa: E402

from bdh_sudoku.backtracking import inner  # noqa: E402


def chain_of(arguments):
    """Return the chain `writes` that the arguments `returns`, `rate`, `eps`, `cost` and
    `tries` give, and the other arguments, with `ruled=1`."""
    options = learn.other.options_of(arguments)
    chain, own = inner.RULED_WRITES, {}
    tries, cost = chain.tries, chain.cost
    try:
        if "returns" in options:
            own["returns"] = int(options.pop("returns"))
        if "tries" in options:
            tries = int(options.pop("tries"))
        for key in ("rate", "eps"):
            if key in options:
                own[key] = float(options.pop(key))
        if "cost" in options:
            cost = float(options.pop("cost"))
    except ValueError:
        text = "The arguments `returns` and `tries` are whole numbers"
        raise SystemExit(f"{text}, and `rate`, `eps` and `cost` are numbers.") from None
    if own.get("returns", 0) < 0:
        raise SystemExit("The argument `returns` is 0 or more.")
    for key in ("rate", "eps"):
        if key in own and not (math.isfinite(own[key]) and own[key] > 0):
            raise SystemExit(f"The argument `{key}` is above 0.")
    if not (math.isfinite(cost) and cost >= 0):
        raise SystemExit("The argument `cost` is 0 or more.")
    if tries is not None and tries < 1:
        raise SystemExit("The argument `tries` is 1 or more.")
    if options.setdefault("ruled", "1") != "1":
        raise SystemExit("The script is for a lesson with the count: `ruled` is 1.")
    rest = [f"{key}={value}" for key, value in options.items()]
    mine = tuple((dict(chain.options) | own).items())
    return dataclasses.replace(chain, tries=tries, cost=cost, options=mine), rest


def main():
    chain, rest = chain_of(sys.argv[1:])
    tries = inner.SHARED["tries"] if chain.tries is None else chain.tries
    text = "chain writes"
    if chain.cost != inner.RULED_WRITES.cost:
        text = f"{text}, cost {chain.cost}"
    print(f"{text}, options {dict(chain.options)}, trainings {tries}", flush=True)
    sys.argv[1:] = rest
    learn.main(writes=chain)


if __name__ == "__main__":
    main()
