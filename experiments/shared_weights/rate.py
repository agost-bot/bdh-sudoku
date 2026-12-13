"""Count the trainings of the chain `guess` with the method `shared` that solve it.

    python rate.py
    python rate.py size=full seeds=0,1,2 trainings=2

`inner.train` ends the trainings of a seed with the first one that solves the chain. Here each
training of a seed runs to its end, so the counts say how often a training solves the chain.
A training is one call of `inner.learn`: the script puts a function in its place that runs
it, prints its result, and returns no tables. `train` then goes on with the next training.

The arguments are key=value: `size` (small or full), `seeds`, `trainings` (the number of
trainings of a seed: 6), `first` (the number of the first training of a seed: 0), and `show`
(1 prints the state of each training from time to time). A key with `chain.` changes a
number of the chain: `chain.cost=1e-3`, or `chain.loose=none` for no blocks. Each other key
is an option of `inner.learn`, and it comes after those of the chain. A value is a number,
True, False, None, or a text.

A line has the result of one training. `solved` says that the whole numbers are right in
each example of the training (`wrong` is 0) and that they fit the places of the model
(`fits`). `train` does not see the tables here: no line has a count of the test examples.
`stopped` says where a training stopped (`inner.learn`), and `left` how the spare neurons
left.
"""

import dataclasses
import json
import sys
import time

from bdh_sudoku.backtracking import inner, shared

# The numbers of a chain that are names of blocks, with a plus between them.
BLOCKS = ("loose", "tight", "wide", "alike", "late")


def value_of(text):
    """Return the value of an option: True, False, None, a whole number, a number, or the
    text."""
    if text in ("True", "False", "None"):
        return {"True": True, "False": False, "None": None}[text]
    for kind in (int, float):
        try:
            return kind(text)
        except ValueError:
            pass
    return text


def main():
    options = dict(item.split("=") for item in sys.argv[1:])
    full = options.pop("size", "small") == "full"
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    count, first = int(options.pop("trainings", "6")), int(options.pop("first", "0"))
    show = options.pop("show", "0") == "1"
    size = shared.Sizes(3, **shared.BASE) if full else inner.SMALL_SIZES
    training = dict(inner.TRAINING if full else inner.SMALL_TRAINING)
    training.pop("seed", None)
    training["spare"] = int(options.pop("spare", training["spare"]))
    chain = next(one for one in inner.SHARED_CHAINS["sudoku"] if one.name == "guess")
    changes = {
        name[len("chain.") :]: value_of(value)
        for name, value in options.items()
        if name.startswith("chain.")
    }
    for name in BLOCKS:
        if name in changes:
            changes[name] = () if changes[name] == "none" else tuple(changes[name].split("+"))
    chain = dataclasses.replace(chain, **changes)
    more = {
        name: value_of(value) for name, value in options.items() if not name.startswith("chain.")
    }
    model = shared.build(size.rows, size.columns, size.variables, size.clauses, size.order)
    learn, state = inner.learn, {"seed": 0, "solved": 0}

    def progress(fact):
        if show:
            print(f"      {fact}", flush=True)

    def one(*given, seed, **named):
        """Run one training, print its result, and return no tables."""
        number = (seed - state["seed"]) // 1000
        if number < first:
            return None, {"rounds": [], "in_use": {}, "stopped": "not run"}
        start = time.monotonic()
        tables, facts = learn(*given, seed=seed, **(named | more))
        wrong = (facts.get("rounds") or [None])[-1]
        solved = tables is not None and wrong == 0
        state["solved"] += solved
        line = {"seed": state["seed"], "training": number, "solved": solved}
        line |= {"fits": tables is not None, "wrong": wrong, "stopped": facts.get("stopped")}
        line |= {"mistakes": facts.get("mistakes"), "in_use": facts.get("in_use")}
        line |= {"left": facts.get("left"), "seconds": round(time.monotonic() - start, 1)}
        print(json.dumps(line), flush=True)
        return None, facts

    inner.learn = one
    print(f"{'full' if full else 'small'} size, {chain}, {training}, {more}", flush=True)
    for seed in seeds:
        state.update(seed=seed, solved=0)
        inner.train(
            size,
            model,
            ("sudoku",),
            {"sudoku": (chain,)},
            seed=seed,
            tries=first + count,
            progress=progress,
            **training,
        )
        print(f"seed {seed}: {state['solved']} of {count} trainings solved the chain", flush=True)


if __name__ == "__main__":
    main()
