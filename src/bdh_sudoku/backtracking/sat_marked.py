"""A learned guess for formulas with whole numbers, in a form that neurons can compute.

`sat_costed.py` learns a score for the guess of a formula from the cost of a first guess. Its
score is a net with two layers of hidden neurons, which reads the logarithm of six counts
and gives a number with a point. No model can have that net as it is. This module learns a
score of the form that the model of Sudoku has for its learned guess (`relayed.py`): sums
with whole numbers, a threshold at 0, and classes. The model for formulas can have such a
score in its neurons: `sat.build` with `guess`. Each search of the training is a plain
program, as in `sat_costed.py`, and `agreement` compares the model that has a score with
the plain search that has it.

The terms, next to those of `sat_costed.py` (literal, alive, free, state, guess, cost of a
first guess):

- What a literal **reads** is the six numbers of `sat_costed.reads`, as they are: how many
  clauses with exactly 2, exactly 3, and 4 or more alive literals have it, and the same
  for its opposite.
- A **mark** of a literal is a sum of what it reads with weights and a bias, or 0 if this
  sum is below 0.
- The **number** of a literal is a sum of its marks with weights: an estimate of the
  logarithm of the cost of the guess, times a whole number (the `unit` of `whole`).
- The **levels** are rising thresholds of this number, and the **class** of a literal is
  the number of the levels that its number is above: 0 is the best class.

The guess is the first literal of a free variable in the best class that such a literal
has, in the order of the literals. A score with no level has one class, and its guess is
that of the present model: the first free variable is true.

`learned_marks` runs the count of the costs (`sat_costed.costs_of`), the fit of a net with
one layer of marks (`fit`), the step to whole numbers (`whole`) and the choice of the
levels (`costed.levels_of`) in turns. It reads formulas only: no answer of a formula, no
teacher, and no model. What a literal reads, the form of the net, and the
numbers of `NUMBERS` were chosen by hand.
"""

import dataclasses

import numpy as np

from bdh_sudoku.backtracking import costed, sat, sat_costed

# The numbers of `learned_marks`: those of the count of the costs (`sat_costed.NUMBERS`),
# the marks of a score, the largest weight of a mark as a whole number (`top`), the whole
# number that stands for a cost of 1 in the logarithm (`fine`), the most classes of a
# score, and about how many numbers `costed.levels_of` tells apart. `fine` is far above
# `top`: the weight of a mark in the number of a literal is divided by what the mark is
# multiplied by, and with a small `fine` it is rounded to 0. With these two numbers, each
# sum of the scores of `experiments/formula_marks` is under 2**31: the largest weight of
# an edge of the kernel in C.
NUMBERS = {key: sat_costed.NUMBERS[key] for key in ("searched", "states", "tried", "limit")}
NUMBERS |= {"turns": 2, "steps": 6000, "batch": 256, "marks": 8}
NUMBERS |= {"top": 32, "fine": 4096, "classes": 16, "bins": 512}
# The rate of the fit at its start.
RATE = 3e-3
# No sum of a score is above this number in size (`Marked.most`): a kernel that counts with
# floats gives the same guess as a normal program.
LARGEST = 2**52
# No whole number of a score is above this number in size: the sums of a normal program
# with 64 bits do not wrap before `Marked.most` is asked.
WIDEST = 2**40


@dataclasses.dataclass(frozen=True)
class Marked:
    """A score with whole numbers: the weights of each mark (marks, 2 * len(SIZES)), the
    bias of each mark, the weight of each mark in the number of a literal, and the levels,
    which rise."""

    marks: np.ndarray
    bias: np.ndarray
    out: np.ndarray
    levels: np.ndarray

    def __post_init__(self):
        tables = {}
        for name in ("marks", "bias", "out", "levels"):
            given = np.asarray(getattr(self, name))
            if given.size:
                if not np.issubdtype(given.dtype, np.number) or not np.isfinite(given).all():
                    raise ValueError(f"The table `{name}` of a score has whole numbers.")
                if (np.rint(given) != given).any():
                    raise ValueError(f"The table `{name}` of a score has whole numbers.")
                # No `abs`: the lowest number of 64 bits has none.
                if (given > WIDEST).any() or (given < -WIDEST).any():
                    raise ValueError(f"A number of the table `{name}` of a score is too large.")
            table = given.astype(np.int64)
            tables[name] = table
            object.__setattr__(self, name, table)
        width = 2 * len(sat_costed.SIZES)
        count = len(tables["bias"])
        forms = [tables[name].shape for name in ("marks", "bias", "out")]
        if forms != [(count, width), (count,), (count,)]:
            raise ValueError("The tables of the marks of a score have other forms.")
        levels = tables["levels"]
        if levels.ndim != 1 or (np.diff(levels) <= 0).any():
            raise ValueError("The levels of a score rise.")
        # The largest number that a literal can read with each sum of the plain program
        # under `LARGEST`: a sum grows with what a literal reads, so a search for it.
        low, high = -1, WIDEST
        while low < high:
            middle = (low + high + 1) // 2
            low, high = (middle, high) if self.most(middle) <= LARGEST else (low, middle - 1)
        object.__setattr__(self, "reads_most", low)

    def most(self, largest, literals=2):
        """Return the largest size that a sum of the score can have, in a plain program and
        in the neurons of a model with `literals` literals (`sat._guess`), if a literal
        reads `largest` at most in each of its numbers.

        The sums: a mark, the number of a literal, the number next to a level (what the
        neurons `above` and `below` add), the sums of these over the levels (the neurons
        `best` and `over`) and over the literals (the neurons `absent`), and the sum of
        `best` over the literals (the neurons `guess`), in each order of their parts. The
        result is a whole number of Python: it does not wrap."""
        marks = [
            sum(abs(weight) for weight in line) * int(largest) + abs(bias)
            for line, bias in zip(self.marks.tolist(), self.bias.tolist(), strict=True)
        ]
        number = sum(mark * abs(weight) for mark, weight in zip(marks, self.out.tolist()))
        levels = self.levels.tolist()
        level = max((abs(one) + 1 for one in levels), default=0)
        compared = number + level
        # `best` and `over`: a level and 1 for each `above`, 1 for each `absent`, and 2.
        # `absent`: each `above` of a level, and 1. `guess`: `best` is the levels and 1 at
        # most.
        count = max(len(levels), int(literals))
        summed = compared * count + 2 * len(levels) + 2
        first = (len(levels) + 1) * int(literals)
        return max(max(marks, default=0), compared, max(summed, first) if levels else 0)

    def numbers(self, read):
        """Return the number of each line of `read` (lines, 2 * len(SIZES)). A line with a
        number so large that a sum of the score could be above `LARGEST` is a
        `ValueError`: the sums of 64 bits do not wrap."""
        read = np.asarray(read, dtype=np.int64)
        most = self.reads_most
        if read.size and (int(read.max()) > most or int(read.min()) < -most):
            text = "A literal reads a number that is too large for the sums of the score."
            raise ValueError(text)
        return np.maximum(read @ self.marks.T + self.bias, 0) @ self.out

    def classes_of(self, numbers):
        """Return the class of each number of a literal: 0 is the best one."""
        numbers = np.asarray(numbers, dtype=np.int64)
        return (numbers[:, None] > self.levels[None, :]).sum(axis=1)

    def classes(self, read):
        """Return the class of each line of `read`: 0 is the best one."""
        return self.classes_of(self.numbers(read))

    def __call__(self, false, formula, rng):
        """The guess of the score: the first literal of a free variable in the best class
        that such a literal has."""
        classes = self.classes(sat_costed.reads(false, formula))
        free = np.repeat(sat_costed.free_of(false), 2)
        return int(np.argmin(np.where(free, classes, len(self.levels) + 1)))

    def lists(self):
        """Return the tables as lists, for a file."""
        return {name: getattr(self, name).tolist() for name in ("marks", "bias", "out", "levels")}

    @classmethod
    def of(cls, lists):
        """Return the score of the lists of `lists`. Lists of another form, or with a
        number that is no whole number, are a `ValueError`."""
        marks = np.array(lists["marks"])
        if marks.size == 0:
            marks = np.zeros((0, 2 * len(sat_costed.SIZES)), dtype=np.int64)
        return cls(marks, *(np.array(lists[name]) for name in ("bias", "out", "levels")))


def fit(read, cost, there, numbers, seed):
    """Fit a net with one layer of marks to the costs of first guesses with gradient
    descent. Return its weights with a point, as tables `marks`, `bias` and `out`, and the
    loss of its numbers on these costs (`sat_costed.loss_of`).

    The tables `read`, `cost` and `there` are those of `sat_costed.costs_of`. The net
    reads the six numbers of a literal as they are. The target, the loss and the steps are
    those of `sat_costed.fit`: the logarithm of the cost, the mean square after the
    difference has lost its mean in the state, and the rule of Adam with a rate that falls
    from `RATE` to 0 with a cosine. The fit runs on the processor, with one thread.
    """
    import torch

    torch.manual_seed(seed)
    model = torch.nn.Sequential(
        torch.nn.Linear(read.shape[2], numbers["marks"]),
        torch.nn.ReLU(),
        torch.nn.Linear(numbers["marks"], 1, bias=False),
    ).double()
    given = torch.from_numpy(read.astype(np.float64))
    target = torch.from_numpy(np.log(cost.astype(np.float64)))
    mine = torch.from_numpy(there)
    count = mine.sum(1, keepdim=True).clamp(min=1)
    steps = numbers["steps"] if len(read) else 0
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, max(steps, 1))
    rng = np.random.default_rng([seed, 6])
    for _ in range(steps):
        drawn = torch.from_numpy(rng.integers(len(read), size=numbers["batch"]))
        gap = (model(given[drawn]).squeeze(2) - target[drawn]) * mine[drawn]
        gap = (gap - gap.sum(1, keepdim=True) / count[drawn]) * mine[drawn]
        loss = ((gap**2).sum(1) / count[drawn].squeeze(1)).mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        plan.step()
    weights = {
        "marks": model[0].weight.detach().numpy().copy(),
        "bias": model[0].bias.detach().numpy().copy(),
        "out": model[2].weight.detach().numpy()[0].copy(),
    }
    return weights, sat_costed.loss_of(float_numbers(weights, read), np.log(cost), there)


def float_numbers(weights, read):
    """Return the numbers of the net with the weights `weights` for a table of what
    literals read (..., 2 * len(SIZES)): numbers with a point."""
    read = np.asarray(read, dtype=np.float64)
    return np.maximum(read @ weights["marks"].T + weights["bias"], 0.0) @ weights["out"]


def whole(weights, top, fine):
    """Return the weights of a net as a score with whole numbers and no level, and the
    whole number that stands for a cost of 1 in the logarithm.

    Each mark is multiplied by a number of its own, so that its largest weight is `top`,
    and its weights and its bias are rounded. Its weight in the number of a literal is
    divided by the same number, multiplied by `fine`, and rounded. A mark whose weights
    are all 0 is the same for each literal, and it is left out. So is a mark whose weight
    in the number of a literal is rounded to 0. A weight that is no number is a
    `ValueError`, and so is a whole number above `WIDEST` in size.
    """
    names = ("marks", "bias", "out")
    tables = {name: np.asarray(weights[name], dtype=np.float64) for name in names}
    if not all(np.isfinite(table).all() for table in tables.values()):
        raise ValueError("A weight of the net is no number.")
    if top < 1 or fine < 1:
        raise ValueError("The numbers `top` and `fine` of a score are 1 or more.")
    sizes = np.abs(tables["marks"]).max(axis=1, initial=0.0)
    alive = sizes > 0
    with np.errstate(over="ignore", invalid="ignore"):
        scale = top / sizes[alive]
        rounded = [
            np.rint(tables["marks"][alive] * scale[:, None]),
            np.rint(tables["bias"][alive] * scale),
            np.rint(tables["out"][alive] / scale * fine),
        ]
    for table in rounded:
        if not np.isfinite(table).all() or (np.abs(table) > WIDEST).any():
            raise ValueError("A weight of the net is too large for a whole number of a score.")
    marks, bias, out = (table.astype(np.int64) for table in rounded)
    used = out != 0
    none = np.zeros(0, dtype=np.int64)
    return Marked(marks[used], bias[used], out[used], none), int(fine)


def reads_of(formulas, states):
    """Return what the literals of the free variables of each state read: a list of tables
    (literals of the state, 2 * len(SIZES)). `states` has (the number of a formula of
    `formulas`, a state), as `sat_costed.costs_of` gives them."""
    tables = {}
    found = []
    for number, state in states:
        if number not in tables:
            tables[number] = sat_costed.table_of(*formulas[number])
        free = np.repeat(sat_costed.free_of(state), 2)
        found.append(sat_costed.reads(state, tables[number])[free])
    return found


def numbers_of(score, formulas, states):
    """Return the numbers that a score gives the literals of the free variables of each
    state: a list of tables, for the states of `reads_of`."""
    return [score.numbers(read) for read in reads_of(formulas, states)]


def most_read(formulas):
    """Return the largest number that a literal can read in a search of these formulas:
    the most places that one literal has in one formula. `formulas` has pairs (formula,
    variables)."""
    most = 0
    for formula, variables in formulas:
        table = sat_costed.table_of(formula, variables)
        if len(table.flat):
            most = max(most, int(np.bincount(table.flat).max()))
    return most


def learned_marks(formulas, seed, workers=1, **numbers):
    """Learn a score with whole numbers from the costs of first guesses, in turns. Return
    the score of the last turn, the score of each turn, and the facts of each turn.

    The turns are those of `sat_costed.learned_score`: in the first one the guesses of the
    searches are random (but the first guess of a search of a cost), and in each later
    one they are those of the score of the turn before, with its whole numbers and its
    levels. A turn counts the costs, fits a net with one layer of marks to them (`fit`),
    makes whole numbers of its weights (`whole`), and chooses the levels
    (`costed.levels_of`) from the numbers that the score gives the literals of the free
    variables of each state of the turn.

    `numbers` replaces numbers of `NUMBERS`. The facts of a turn are those of
    `sat_costed.costs_of`, `loss` (the loss of the net on the costs of the turn), `flat`
    (the loss of one number for each literal), `whole` (the loss of the score with whole
    numbers and no level, in the same unit), `marks` and `classes` (those of the score:
    it can have fewer marks than the net, see `whole`), `lost` (what the classes lose
    for a state against the many classes of the bins of `costed.levels_of`, as a cost in
    the logarithm: a comparison of two scores with bins, and not with a class for each
    number), and `most` (`Marked.most` of the score, for the most places that a literal
    has in a formula of the lesson and for the literals of its largest formula). A score
    whose `most` is above `LARGEST` is a `ValueError`, before a number of it is used. So is
    a turn in which no state has the costs of two first guesses (`sat_costed.usable`).

    The seeds: a turn draws with (`seed`, 7, turn) and (`seed`, turn), and its fit with
    `seed` + 1000 * turn. So two trainings share no draw if their seeds are under 1000.
    """
    unknown = set(numbers) - set(NUMBERS)
    if unknown:
        raise ValueError(f"The learned guess has no number `{sorted(unknown)[0]}`.")
    numbers = NUMBERS | numbers
    score, scores, facts = None, [], []
    for turn in range(numbers["turns"]):
        rng = np.random.default_rng([seed, 7, turn])
        chosen = np.sort(rng.permutation(len(formulas))[: numbers["searched"]])
        mine, states = [formulas[place] for place in chosen], []
        tables, counted = sat_costed.costs_of(
            mine, score, [seed, turn], numbers, workers, states=states
        )
        read, cost, there = tables
        if not sat_costed.usable(there):
            raise sat_costed.nothing_to_learn()
        weights, loss = fit(read, cost, there, numbers, seed + 1000 * turn)
        rough, unit = whole(weights, numbers["top"], numbers["fine"])
        # The bound of the sums comes before each sum: a literal reads the number of its
        # places in a formula at most.
        largest = most_read(formulas)
        literals = 2 * max((variables for _, variables in formulas), default=1)
        if rough.most(largest, literals) > LARGEST:
            raise ValueError("A sum of the score is too large for a kernel with floats.")
        levels, lost = costed.levels_of(
            numbers_of(rough, mine, states), numbers["classes"], numbers["bins"]
        )
        score = dataclasses.replace(rough, levels=levels)
        if score.most(largest, literals) > LARGEST:
            raise ValueError("A sum of the score is too large for a kernel with floats.")
        target = np.log(cost)
        fact = {"turn": turn} | counted | {"loss": round(loss, 5)}
        fact["flat"] = round(sat_costed.loss_of(np.zeros(cost.shape), target, there), 5)
        fact["whole"] = round(sat_costed.loss_of(rough.numbers(read) / unit, target, there), 5)
        fact |= {"marks": len(score.bias), "classes": len(levels) + 1}
        fact |= {"lost": round(float(lost) / unit, 5), "most": score.most(largest, literals)}
        scores.append(score)
        facts.append(fact)
    return score, scores, facts


def agreement(fast, score, formulas, runs=None, events=None, max_rounds=None, threads=None):
    """Run a model with the learned guess of `score` on each formula, and compare it with
    the plain search that has the score as its rule. Return counts of their agreement.

    `fast` is the `FastKernel` of `sat.build` with `guess=score`, and a formula is a pair
    (formula, variables) with the variables of the model. `runs` has the `sat_costed.Run`
    of the plain search of each formula, if the caller has them (`sat_costed.searches`
    makes them in more processes). The result is a dictionary:

    - `formulas`, and `solvable`: how many have an answer for the plain search.
    - `most`: the largest size that a sum of the score can have in this model with these
      formulas (`Marked.most`, for the most places of a literal in a formula). Above
      `LARGEST` it is a `ValueError`, before a run.
    - `stopped`: the runs of the model that stopped by themselves.
    - `same_answer`: the formulas where the model gives the values of the plain search, or
      no solution as the plain search does, with a valid end of its run (`sat.end_of`).
    - `satisfied`: the answers of the model that satisfy their formula. This check does
      not use the plain search.
    - `same_counts`: the formulas where the model makes as many guesses as the plain
      search and takes as many back. A run of the model that the limit `max_rounds`
      ended counts for no agreement, and so does a plain search that its limit of guesses
      ended: here and in `same_guesses`.
    - `events`: the formulas whose guesses are compared one by one. These are the first
      `events` formulas, or each with None. `same_guesses`: those of them where the model
      makes the guesses of the plain search and takes the same guesses back, in the same
      order.
    - numbers of the runs of the model: `guesses`, `backs` and `rounds` (sums),
      `rounds_max`, `max_sigma`, and the mean parts of the neurons with x > 0 and with
      y > 0. A run that the limit `max_rounds` ended counts with the rounds of the limit.
    """
    variables, _ = sat.sizes(fast.model)
    if any(count != variables for _, count in formulas):
        raise ValueError("A formula of the comparison has the variables of the model.")
    bound = score.most(most_read(formulas), 2 * variables)
    if bound > LARGEST:
        raise ValueError("A sum of the score is too large for a kernel with floats.")
    if runs is None:
        runs = sat_costed.searches(formulas, score)
    result = sat.solve(fast, [formula for formula, _ in formulas], max_rounds, threads)
    rounds = np.where(result.rounds < 0, max_rounds or 0, result.rounds)
    most = len(formulas) if events is None else min(events, len(formulas))
    same_answer = good = same_counts = same_guesses = 0
    for number, ((formula, _), run) in enumerate(zip(formulas, runs, strict=True)):
        end = sat.end_of(result, number)
        good += end == "solution" and sat.satisfied(formula, result.values[number])
        if run.values is None:
            same_answer += end == "no solution" and not run.capped
        else:
            same_answer += end == "solution" and tuple(result.values[number]) == run.values
        # A run that its limit ended is half a run: it counts for no agreement.
        ended = result.rounds[number] > 0 and not run.capped
        mine = (int(result.guesses[number]), int(result.backs[number]))
        same_counts += ended and mine == (run.guesses, run.backs)
        if number < most and ended:
            wanted = []
            table = sat_costed.table_of(formula, variables)
            sat_costed.search(table, score, None, LARGEST, events=wanted)
            found = sat.model_events(fast, formula, int(result.rounds[number]))
            same_guesses += found == wanted
    return {
        "formulas": len(formulas),
        "most": bound,
        "solvable": sum(run.values is not None for run in runs),
        "stopped": int((result.rounds > 0).sum()),
        "same_answer": int(same_answer),
        "satisfied": int(good),
        "same_counts": int(same_counts),
        "events": most,
        "same_guesses": int(same_guesses),
        "guesses": int(result.guesses.sum()),
        "backs": int(result.backs.sum()),
        "rounds": int(rounds.sum()),
        "rounds_max": int(rounds.max(initial=0)),
        "max_sigma": int(result.max_sigma.max(initial=0)),
        "x_active": round(float(result.x_active.mean()), 4) if len(rounds) else 0.0,
        "y_active": round(float(result.y_active.mean()), 4) if len(rounds) else 0.0,
    }
