"""Train the rule chains of Sudoku from puzzles of a task with pairs and from their
answers, and say if the learned model is the model of Sudoku.

    python learn.py task=knight seeds=0 device=cuda compare=500

**The question.** `measure.py` runs the hand-written model of Sudoku on puzzles of a task
with pairs (`tasks.py`), as the model that the trainings of this project give for such a
task: the causes of its answers are those of Sudoku. This script runs these trainings, to
see if that is so.

**The training** is that of `../other_regions/train.py` with the boxes of Sudoku as the
regions: the three rule chains with the source "answers", and no teacher. A lesson has
puzzles of the task and their answers (`tasks.puzzles`). Nothing gives a training the
pairs of the task.

The arguments are key=value: `task` (a task of `tasks.PAIRS`: knight), and those of
`../other_regions/train.py`: `size` (here full without the argument), `seeds`, `lesson`,
`random`, `few`, `device`, `chains`, `workers`, `threads`. `compare` is a number of
puzzles of the task (0), and `share` the share of their cells that keep a clue if the
puzzle has one answer with fewer (0.3). `notes` is a file that gets a line from time to
time while a chain trains.

With `together`, a number of answers (0), the removal of candidates of a lesson comes from
a count: a candidate that is written removes each candidate that is never together with it
in the answers of the lesson and in this number of answers more
(`answers.never_together`, `../removal_rule`). A line of a chain then has `together`: the
number of the answers of the count, its `pairs`, and `outside`, the pairs with no cause
that has both candidates. `check` has `together`, the answers of the puzzles of the test
with both candidates of a pair. With one or more, the lesson fails: the line of the chain
then has `failed`, the reason with this number, and neither `together` nor `check`. It
fails too if an answer more of the count does not have one candidate of each cause.

The lines of a chain are those of `../other_regions/train.py`: `known` says if the causes
of its lesson are the sets of the rules of Sudoku, and `reference_rule` if its learned
rule is that of the hand-written model of Sudoku. With `compare`, each seed has one line
more: the puzzles and their mean number of clues, under `sudoku` the runs of the
hand-written model of Sudoku on them (`measure.runs_of`), and under `learned` those of the
learned model, if each chain of the seed is solved: with no learned model the line has no
`learned`. `same_run` counts the runs of the learned model that end as the run of the
hand-written model does.

With `marks=1`, the target `sound` of a lesson is a mark of how a state was made, and no
sentence reads the causes for it (`marks` of `inner.Problems`, `../search_sentences`). With
`forced=1`, the target `naked` is a count of the answers in states that are made for one
cell at a time, and the chain `naked` has the cells as its sites (`forced` of
`inner.Problems`, `inner.PLACE_NAKED`, `../forced_count`). `marks=1` needs the chain
`conflict` and `forced=1` the chain `naked`: the script takes neither with another list of
chains. `marks=1` changes more than the target `sound`: the random states with a mark come
first in a lesson, before the states get their clues and their guess, so a chain that
reads the random states has another lesson than with `marks=0`. Of the random states, the
chain `conflict` has those with a mark only, and it has no state with few candidates. It
also has its states of one cause alone, which have no mark: their target is a count of the
answers inside (`sentences.inside`). The line of the chain `conflict` then has `marked`,
the states with a mark of the lesson and of its test, and `made`, its states of one cause
alone. `marks=1` needs 3 random states or more (`random`): with fewer, `inner.train` stops
with an error, after the model is built. The test of a lesson with marks has 3 random
states or more too, and not only a fifth of those of the lesson. The line of the chain
`naked` has `count`, the facts of the lesson of the count with those of its test under
`check`. The line of each chain has `sites`.
`../targets_at_once` has the runs with these two arguments and `together`.

With `ruled=1`, the target of the removal of candidates is a count of the answers too:
the number of the causes, the clues and the guesses that each rule a candidate out alone
(`sentences.ruled_times`, `ruled` of `inner.Problems`, `inner._ruled_states`). A cause
rules a candidate out alone if no answer has it among the answers that fit the candidates
of the cause, and it counts once for each of its candidates that is alive
(`inner.RULED_EACH`). The chain `writes` then has the states of the lesson with these targets,
and no sentence and no table of the candidates that are never together goes into its
target. With `together`, the answers more are answers of this count. The line of the
chain `writes` then has `ruled`, the facts of the lesson of the count with those of its
test under `check`. `ruled=1` needs the chain `writes`. `ruled=1` changes more than the
target: the chain `writes` then trains with ten times the cost of the weights and four
times the steps (`inner.RULED_WRITES`), and its lesson has states more: for each cause,
a state for each set of its candidates (`answers.subset_states`). `pool` is a number of
spare units of the model (0): places for rule neurons that no hand-written rule uses
(`shared.build`, `../spare_places`). The line of a chain then has `in_use` and `places`,
if the training gives them. With `ruled=1` and `compare`, the runs of each model also have
`rounds`, the mean number of rounds of a run: a model that removes more candidates in a
round can stop after fewer rounds. `../removal_from_count` has the runs with these two
arguments.

With `spread=1`, the runs of each model also have `spread`: how its guesses spread over
the puzzles (`spread_of`). The mean number of guesses of a line says little if a few runs
have most of the guesses. The argument needs `compare`.
"""

import dataclasses
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "other_regions"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "spare_places"))

import measure  # noqa: E402
import pool  # noqa: E402
import tasks  # noqa: E402
import train as other  # noqa: E402

from bdh_sudoku.backtracking import inner, shared  # noqa: E402

plain = tasks.plain


def problems_of(name, layout, workers=1, together=0, marks=False, forced=False, ruled=False):
    """Return what a task with pairs gives a lesson (`inner.Problems`): the record of
    Sudoku with the puzzles of the task for the training and for the test, with the sets
    of the rules of Sudoku as the known causes, which no training reads, and with no
    teacher. With `together`, the record has this number of answers of the task more
    for the count of the candidates that are never together (`together` of
    `inner.Problems`): answers of the kind `count` of the seed, with no puzzle. `marks` and
    `forced` are those of `inner.Problems`: the target `sound` from the marks of the
    states, and the target `naked` from a count of the answers. So is `ruled`: the target
    of the removal of candidates from a count of the answers."""

    def puzzles_of(kind):
        def draw(count, size, seed):
            return tasks.puzzles(layout, name, count, seed, kind, workers=workers)

        return draw

    def counted(size, seed):
        return tasks.puzzles(layout, name, together, seed, "count", 1.0, 1.0, workers)[1]

    return dataclasses.replace(
        inner.PROBLEMS["sudoku"],
        draw=puzzles_of("training"),
        fresh=puzzles_of("test"),
        known=lambda found, size: sorted(sorted(c) for c in found) == plain.rules(layout),
        teacher=False,
        together=counted if together else None,
        marks=marks,
        forced=forced,
        ruled=ruled,
    )


def spread_of(result):
    """Return how the guesses of the runs of a model spread over the puzzles
    (`train.runs`): `half`, `nine_of_ten` and `most` are the smallest numbers of guesses
    that half of the runs, 9 of 10 of them and each of them stay at or under.
    `not_stopped` has the guesses of each run that does not stop: those up to the limit
    of rounds of the script (`shared.ROUNDS`), from the fewest to the most, and not in the
    order of the puzzles. These runs count in the three other numbers too, as they do in
    the mean of a line."""
    guesses = np.sort(result.pushes)

    def at(share):
        return int(guesses[math.ceil(share * len(guesses)) - 1])

    late = np.sort(result.pushes[~(result.rounds > 0)])
    line = {"half": at(0.5), "nine_of_ten": at(0.9), "most": int(guesses[-1])}
    return line | {"not_stopped": [int(one) for one in late]}


def main(writes=None):
    """Run the script with the arguments of the command. `writes` is the chain `writes`
    of a lesson with the count of the removal, if it is not `inner.RULED_WRITES`:
    `../removal_from_count/cost_and_steps.py` gives one with another cost and other steps."""
    options = other.options_of(sys.argv[1:])
    size_name, name = options.pop("size", "full"), options.pop("task", "knight")
    if size_name not in ("small", "full"):
        raise SystemExit("The argument `size` is small or full.")
    if name not in tasks.PAIRS:
        raise SystemExit(f"There is no task `{name}`.")
    seeds = [int(seed) for seed in options.pop("seeds", "0").split(",")]
    lesson, device = int(options.pop("lesson", "2000")), options.pop("device", "cpu")
    if device not in ("cpu", "cuda"):
        raise SystemExit("The argument `device` is cpu or cuda.")
    numbers = inner.SMALL_TRAINING if size_name == "small" else inner.TRAINING
    states = {key: int(options.pop(key, numbers[key])) for key in ("random", "few")}
    count, share = int(options.pop("compare", "0")), float(options.pop("share", "0.3"))
    names = options.pop("chains", ",".join(other.CHAINS)).split(",")
    workers = int(options.pop("workers", os.cpu_count()))
    threads = int(options.pop("threads", os.cpu_count()))
    notes, together = options.pop("notes", None), int(options.pop("together", "0"))
    spread = options.pop("spread", "0")
    marks, forced = options.pop("marks", "0"), options.pop("forced", "0")
    ruled, units = options.pop("ruled", "0"), int(options.pop("pool", "0"))
    if options:
        raise SystemExit(f"The script has no argument `{sorted(options)[0]}`.")
    switches = {"spread": spread, "marks": marks, "forced": forced, "ruled": ruled}
    for key, value in switches.items():
        if value not in ("0", "1"):
            raise SystemExit(f"The argument `{key}` is 0 or 1.")
    spread, marks, forced, ruled = spread == "1", marks == "1", forced == "1", ruled == "1"
    least = {"seeds": min(seeds), "compare": count, "together": together, "pool": units} | states
    for key, number in least.items():
        if number < 0:
            raise SystemExit(f"The argument `{key}` is 0 or more.")
    if max(seeds) >= 1000:
        raise SystemExit("The argument `seeds` has numbers under 1000.")
    for key, number in {"lesson": lesson, "workers": workers, "threads": threads}.items():
        if number < 1:
            raise SystemExit(f"The argument `{key}` is 1 or more.")
    if not 0 <= share <= 1:
        raise SystemExit("The argument `share` is from 0 to 1.")
    if spread and not count:
        raise SystemExit("The argument `spread` needs `compare`: it is about the runs.")
    if len(set(seeds)) < len(seeds) or len(set(names)) < len(names):
        raise SystemExit("A seed or a chain is there twice.")
    if set(names) - set(other.CHAINS):
        raise SystemExit(f"There is no chain `{sorted(set(names) - set(other.CHAINS))[0]}`.")
    if marks and "conflict" not in names:
        raise SystemExit("The argument `marks` needs the chain `conflict`: it learns `sound`.")
    if forced and "naked" not in names:
        raise SystemExit("The argument `forced` needs the chain `naked`.")
    if ruled and "writes" not in names:
        raise SystemExit("The argument `ruled` needs the chain `writes`: it removes candidates.")
    # With the count of the forced candidates, the chain `naked` has the cells as its sites.
    known = other.CHAINS | ({"naked": inner.PLACE_NAKED} if forced else {})
    # With the count of the removal, the chain `writes` has a higher cost and more steps.
    known |= {"writes": writes or inner.RULED_WRITES} if ruled else {}
    chains = tuple(known[one] for one in names)
    size = inner.SMALL_SIZES if size_name == "small" else shared.Sizes(3, **shared.BASE)
    side = size.order**2
    boxes, pairs = plain.boxes(side), tasks.PAIRS[name](side)
    if not tasks.has_answer(boxes, name):
        raise SystemExit(f"The task `{name}` has no answer at the {size_name} size.")
    model = shared.build(
        size.rows, size.columns, size.variables, size.clauses, size.order, pool=units
    )
    head = f"{size_name} size, task {name}, {states}, device {device}, lesson {lesson}"
    head = f"{head}, compare {count}, share {share}, chains {','.join(names)}"
    head = f"{head}, together {together}" if together else head
    head = f"{head}, marks 1" if marks else head
    head = f"{head}, forced 1" if forced else head
    head = f"{head}, ruled 1" if ruled else head
    head = f"{head}, pool {units}" if units else head
    print(f"{head}, spread 1" if spread else head, flush=True)
    for seed in seeds:
        more = {}
        if notes is not None:
            # The lines of the notes of `pool.py`, without its look at the inner neurons.
            more = pool.notes_of(notes, seed)
            del more["keep"]
        learned, facts = inner.train(
            size,
            model,
            ("sudoku",),
            {"sudoku": chains},
            searches=lesson,
            seed=seed,
            device=device,
            problems={
                "sudoku": problems_of(name, boxes, workers, together, marks, forced, ruled)
            },
            **states,
            **more,
        )
        solved = all(fact["exact"] for fact in facts)
        wired = inner.wire(model, learned, size) if solved else None
        for fact in facts:
            line = other.line_of(seed, fact, learned, {"reference": model}, wired)
            if "together" in fact.get("answers", {}):
                line["together"] = fact["answers"]["together"]
            if marks or forced:
                line |= {key: fact[key] for key in ("made", "sites") if key in fact}
            if "marked" in fact.get("answers", {}) and fact["chain"] == "conflict":
                line["marked"] = [fact["answers"]["marked"], fact["answers"]["check"]["marked"]]
            if "forced" in fact.get("answers", {}) and fact["chain"] == "naked":
                places = dict(fact["answers"]["forced"])
                line["count"] = places | {"check": fact["answers"]["check"]["forced"]}
            if "ruled" in fact.get("answers", {}) and fact["chain"] == "writes":
                counted = dict(fact["answers"]["ruled"])
                line["ruled"] = counted | {"check": fact["answers"]["check"]["ruled"]}
            if units and "in_use" in fact:
                line |= {"in_use": fact["in_use"], "places": fact["places"]}
            print(json.dumps(line), flush=True)
        if not count:
            continue
        start = time.perf_counter()
        quiz, answers = tasks.puzzles(
            boxes, name, count, seed + 1000, "comparison", share, share, workers
        )
        line = {"seed": seed, "puzzles": count, "share": share}
        line["clues"] = round(float((quiz > 0).sum(axis=1).mean()), 2)
        # With the count of the removal, the runs have their mean number of rounds too.
        mine, before = measure.runs_of(
            model, quiz, answers, pairs, boxes, threads, rounds=ruled
        )
        line["sudoku"] = mine | ({"spread": spread_of(before)} if spread else {})
        if solved:
            mine, after = measure.runs_of(
                wired, quiz, answers, pairs, boxes, threads, before, rounds=ruled
            )
            line["learned"] = mine | ({"spread": spread_of(after)} if spread else {})
        print(json.dumps(line | {"seconds": round(time.perf_counter() - start, 1)}), flush=True)


if __name__ == "__main__":
    main()
