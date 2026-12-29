"""Train the removal of candidates from the count with another cost of the weights and
another number of steps.

    python cost_and_steps.py cost=1e-4 steps=30000 size=small seeds=400 chains=writes pool=8

**The question.** With `ruled=1`, the chain `writes` of `../never_both/learn.py` trains
with ten times the cost of the weights and four times the steps of the earlier experiments
(`inner.RULED_WRITES`). A pilot gave these two numbers. Does a training with the earlier
cost and the earlier steps give the count too?

The arguments are key=value. `cost` and `steps` are those of the chain `writes`: without
one of them, the chain has the number of `inner.RULED_WRITES`. Each other argument is one
of `../never_both/learn.py`, which this script runs with `ruled=1`. The first line of the
output has the cost and the steps. The other lines are those of that script. A wrong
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
    """Return the chain `writes` that the arguments `cost` and `steps` give, and the
    other arguments, with `ruled=1`."""
    options = learn.other.options_of(arguments)
    chain = inner.RULED_WRITES
    try:
        cost = float(options.pop("cost", chain.cost))
        steps = int(options.pop("steps", chain.steps))
    except ValueError:
        raise SystemExit("The argument `cost` is a number, and `steps` a whole number.") from None
    if not (math.isfinite(cost) and cost >= 0):
        raise SystemExit("The argument `cost` is 0 or more.")
    if steps < 1:
        raise SystemExit("The argument `steps` is 1 or more.")
    if options.setdefault("ruled", "1") != "1":
        raise SystemExit("The script is for a lesson with the count: `ruled` is 1.")
    rest = [f"{key}={value}" for key, value in options.items()]
    return dataclasses.replace(chain, cost=cost, steps=steps), rest


def main():
    chain, rest = chain_of(sys.argv[1:])
    print(f"chain writes, cost {chain.cost}, steps {chain.steps}", flush=True)
    sys.argv[1:] = rest
    learn.main(writes=chain)


if __name__ == "__main__":
    main()
