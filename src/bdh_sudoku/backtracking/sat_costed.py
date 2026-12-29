"""A guess for formulas that is learned from the cost of a first guess, in plain searches.

The model for formulas guesses that the first variable with no value is true (`sat.rules`:
`pick` reads `free` only). This module counts what a first guess costs and fits a score to
the costs, as `costed.py` does for Sudoku. It changes no model: each search of this module
is a plain program, the search of `sat.dpll` with another guess. No neuron of a model has
the score yet.

The terms:

- A **literal** is a variable or its opposite: the literal 2 * v is the variable v, and
  2 * v + 1 is its opposite (`sat.literals_of`). A literal is **alive** if the search has
  not made it false. A variable is **free** if both of its literals are alive: it has no
  value.
- A **state** is what a search knows at a rest with no conflict: which literals are false.
- A **guess** makes a literal of a free variable true. If it leads to a conflict, the
  search takes it back, and the literal is false from then on.
- The **cost** of a first guess in a state is the number of the guesses of a search that
  starts at the state with this guess, and that ends with a value for each variable or
  with no guess left to take back.
- What a literal **reads** is six numbers (`reads`): how many clauses with exactly 2 alive
  literals have it, how many with exactly 3, and how many with 4 or more, and the same
  three numbers of its opposite. A clause counts once for each of its places with the
  literal, and a clause that is already true counts too: a true literal is alive. The
  model counts the alive literals of each clause with its attention (`tight`), so numbers
  of this kind are in its reach. It has no neurons for them today.
- A **score** gives each literal of a free variable a number from what it reads: an
  estimate of the logarithm of the cost. The search with a score guesses the literal with
  the lowest number, and the first of them if more have it.

`learned_score` runs the count and the fit in turns. It reads formulas only: no answer of
a formula, no teacher, and no model. The rule of its searches is the rule of the task: a
clause with one alive literal makes this literal true, and a clause with none is a
conflict. A person chose what a literal reads, the form of the net, and the numbers of
`NUMBERS`.
"""

import dataclasses
import multiprocessing

import numpy as np

from bdh_sudoku.backtracking import sat

# The sizes of a clause that a literal reads: its numbers of alive literals. The last one
# is this number or more.
SIZES = (2, 3, 4)
# The numbers of `learned_score`: the formulas whose searches give the states, the most
# states of a turn, the first guesses in a state, the most guesses of a search, the turns,
# and the steps, the states of a step and the hidden neurons of the fit.
NUMBERS = {"searched": 2000, "states": 4000, "tried": 8, "limit": 20_000, "turns": 2}
NUMBERS |= {"steps": 6000, "batch": 256, "hidden": 16}
# The rate of the fit at its start.
RATE = 3e-3
# The numbers of `reads` that a score reads, by the name of its kind: each of them, those
# of the literal, or those of its opposite.
KINDS = {"both": (0, 1, 2, 3, 4, 5), "own": (0, 1, 2), "opposite": (3, 4, 5)}
# A weight of a score has this many digits after the point: a log holds it exactly.
DIGITS = 6


@dataclasses.dataclass(frozen=True)
class Formula:
    """A formula as tables: the literal of each place of its clauses, in their order, and
    the clause of each place. A clause with no literal has no place."""

    variables: int
    clauses: int
    flat: np.ndarray
    owner: np.ndarray


def table_of(formula, variables):
    """Return a formula (a list of clauses, as `sat.literals_of` reads it) as a `Formula`."""
    clauses = sat.literals_of(formula, variables)
    flat = np.array([literal for clause in clauses for literal in clause], dtype=np.int64)
    owner = np.repeat(np.arange(len(clauses)), [len(clause) for clause in clauses])
    return Formula(variables, len(clauses), flat, owner.astype(np.int64))


def settle(false, formula):
    """Make literals false until nothing changes: the alive literal of a clause with one
    alive literal becomes true, if its variable is free, so its opposite becomes false.
    Return False if a clause has no alive literal: a conflict. `false` (literals,) changes
    in place. A literal that is in a clause more than once counts each time, as in
    `sat.dpll`."""
    flat, owner = formula.flat, formula.owner
    while True:
        alive = ~false[flat]
        counts = np.bincount(owner[alive], minlength=formula.clauses)
        if not counts.all():
            return False
        last = flat[alive & (counts[owner] == 1)]
        forced = last[~false[last ^ 1]]
        if not len(forced):
            return True
        false[forced ^ 1] = True


def reads(false, formula, open_only=False):
    """Return what each literal reads in a state (literals, 2 * len(SIZES)): the numbers of
    the clauses with exactly 2, exactly 3, and 4 or more alive literals in which it is
    alive, and then the same numbers of its opposite. A clause counts once for each of its
    places with the literal. A clause that is already true counts too: a literal is true
    if its opposite is false, and a true literal is alive. With `open_only`, a clause with
    a true literal counts for no literal: no score reads this, and `open_rule` does."""
    flat, owner = formula.flat, formula.owner
    alive = ~false[flat]
    size = np.bincount(owner[alive], minlength=formula.clauses)[owner]
    if open_only:
        true = np.bincount(owner[alive & false[flat ^ 1]], minlength=formula.clauses)
        alive = alive & (true[owner] == 0)
    literals = 2 * formula.variables
    kinds = [size == number for number in SIZES[:-1]] + [size >= SIZES[-1]]
    mine = np.stack(
        [np.bincount(flat[alive & kind], minlength=literals) for kind in kinds], axis=1
    )
    return np.concatenate([mine, mine[np.arange(literals) ^ 1]], axis=1)


def free_of(false):
    """Return for each variable of a state if it is free: both of its literals are alive."""
    return ~false[0::2] & ~false[1::2]


def first_rule(false, formula, rng):
    """The guess of the model: the first free variable is true."""
    return 2 * int(np.flatnonzero(free_of(false))[0])


def random_rule(false, formula, rng):
    """A random literal of a random free variable."""
    return 2 * int(rng.choice(np.flatnonzero(free_of(false)))) + int(rng.integers(2))


def short_rule(false, formula, rng):
    """A rule that a person wrote, as a measure: the literal with the most weight of the
    clauses that have it, where a clause with 2 alive literals weighs 4, one with 3 weighs
    2, and one with more weighs 1. The first such literal of a free variable is true. This
    is the rule of Jeroslow and Wang on what a score reads. It is not that rule itself:
    the numbers of `reads` count the clauses that are already true too."""
    weight = reads(false, formula)[:, : len(SIZES)] @ np.array([4, 2, 1])
    weight = np.where(np.repeat(free_of(false), 2), weight, -1)
    return int(np.argmax(weight))


def open_rule(false, formula, rng):
    """The rule of Jeroslow and Wang, a known rule of hand-written solvers, as a second
    measure: as `short_rule`, but a clause that is already true weighs nothing. A clause
    with k literals of free variables weighs 2 to the power of -k there: 4, 2 and 1 are
    these weights for 2, 3 and 4 literals, times 16. A clause with more than 4 such
    literals weighs 1 too (`SIZES`), which is more than that rule gives it: the function
    is the rule of Jeroslow and Wang for formulas whose clauses have 4 literals at most,
    as those of the experiments. The rule reads what no score here reads: which clauses
    are already true."""
    weight = reads(false, formula, open_only=True)[:, : len(SIZES)] @ np.array([4, 2, 1])
    weight = np.where(np.repeat(free_of(false), 2), weight, -1)
    return int(np.argmax(weight))


@dataclasses.dataclass(frozen=True)
class Score:
    """A score: a net with two layers of hidden neurons. `layers` has a table of weights
    and a table of biases for each layer. The input of the net is the logarithm of 1 plus
    each number that a literal reads, for the numbers of its kind `kind` (`KINDS`)."""

    layers: tuple
    kind: str = "both"

    def costs(self, read):
        """Return the number of each line of `read` (lines, 2 * len(SIZES))."""
        values = np.log1p(np.asarray(read, dtype=np.float64)[:, list(KINDS[self.kind])])
        for number, (weights, bias) in enumerate(self.layers):
            values = values @ weights + bias
            if number + 1 < len(self.layers):
                values = np.maximum(values, 0.0)
        return values[:, 0]

    def __call__(self, false, formula, rng):
        """The guess of the score: the literal of a free variable with the lowest number,
        and the first of them if more have it."""
        numbers = self.costs(reads(false, formula))
        numbers = np.where(np.repeat(free_of(false), 2), numbers, np.inf)
        return int(np.argmin(numbers))

    def lists(self):
        """Return the kind and the weights as lists, for a file."""
        layers = [[weights.tolist(), bias.tolist()] for weights, bias in self.layers]
        return {"kind": self.kind, "layers": layers}

    @classmethod
    def of(cls, lists):
        """Return the score of the lists of `lists`."""
        layers = tuple((np.array(weights), np.array(bias)) for weights, bias in lists["layers"])
        return cls(layers, lists["kind"])


@dataclasses.dataclass(frozen=True)
class Run:
    """The result of a search: its guesses, the guesses that it took back, the values of
    the variables (None if the formula has no answer from the first state, or if the
    search was stopped), and if it was stopped at its limit of guesses."""

    guesses: int
    backs: int
    values: tuple | None
    capped: bool


def search(formula, rule, rng, limit, start=None, first=None, seen=None, events=None):
    """Run a plain search of a formula with a rule for its guesses, and return a `Run`.

    The search is that of `sat.dpll`: it makes literals false with the rule of the task
    (`settle`). At a conflict it takes its last guess back: the state before the guess
    comes again, and the literal of the guess is false. With no conflict it makes a guess:
    `rule(false, formula, rng)` gives a literal of a free variable, which becomes true.
    The search ends with a value for each variable, with no guess left to take back, or
    after `limit` guesses.

    `start` is the first state (literals,): with none, no literal is false. With `first`,
    the first guess is this literal. `seen` is a list that gets a copy of each state in
    which the search makes a guess. `events` is a list that gets ("guess", literal) and
    ("back", literal) in their order. A guess that is no literal of a free variable, from
    `first` or from the rule, is an error.
    """
    literals = 2 * formula.variables
    false = np.zeros(literals, dtype=bool) if start is None else np.array(start, dtype=bool)
    stack, guesses, backs = [], 0, 0
    fine = settle(false, formula)
    while True:
        if not fine:
            if not stack:
                return Run(guesses, backs, None, False)
            false, literal = stack.pop()
            false[literal] = True
            backs += 1
            if events is not None:
                events.append(("back", literal))
        else:
            if not free_of(false).any():
                return Run(guesses, backs, tuple(bool(value) for value in ~false[0::2]), False)
            if guesses >= limit:
                return Run(guesses, backs, None, True)
            if seen is not None:
                seen.append(false.copy())
            literal = first if first is not None and not guesses else rule(false, formula, rng)
            if not 0 <= literal < literals or false[literal] or false[literal ^ 1]:
                raise ValueError(f"The guess {literal} is no literal of a variable with no value.")
            guesses += 1
            stack.append((false.copy(), literal))
            false[literal ^ 1] = True
            if events is not None:
                events.append(("guess", literal))
        fine = settle(false, formula)


# ---- The count of the costs, in more than one process -----------------------------------------


def _rule_of(lists):
    """Return the rule of the lists of a score: random guesses with None, a score with
    whole numbers (`sat_marked.Marked`) if the lists have marks, and a `Score` if not."""
    if lists is None:
        return random_rule
    if "marks" in lists:
        from bdh_sudoku.backtracking import sat_marked

        return sat_marked.Marked.of(lists)
    return Score.of(lists)


def _states(job):
    """Return the states in which the search of one formula makes a guess, and its run."""
    formula, variables, lists, limit, seed = job
    table, seen = table_of(formula, variables), []
    run = search(table, _rule_of(lists), np.random.default_rng(seed), limit, seen=seen)
    return seen, run


def _run(job):
    """Return the run of the search of one formula."""
    return _states(job)[1]


def _costs(job):
    """Return the tried literals of one state, what they read, their costs, and for each
    if its search ended at the limit: then its number of guesses is no cost."""
    formula, variables, state, lists, tried, limit, seed = job
    table, rng = table_of(formula, variables), np.random.default_rng(seed)
    can = np.flatnonzero(np.repeat(free_of(state), 2))
    chosen = np.sort(rng.permutation(can)[:tried])
    rule = _rule_of(lists)
    runs = [search(table, rule, rng, limit, start=state, first=int(one)) for one in chosen]
    costs = [run.guesses for run in runs]
    return chosen, reads(state, table)[chosen], costs, [run.capped for run in runs]


def _mapped(function, jobs, workers):
    if workers > 1 and len(jobs) > 1:
        with multiprocessing.get_context("forkserver").Pool(workers) as group:
            return group.map(function, jobs, chunksize=max(1, len(jobs) // (8 * workers)))
    return [function(job) for job in jobs]


def searches(formulas, score, limit=NUMBERS["limit"], seed=0, workers=1, rule=None):
    """Run the search of each formula (formula, variables) and return a list of `Run`.
    `score` is a `Score`, or None: then the guesses are random, with the random numbers of
    `seed`. With `rule`, a function as `first_rule`, the searches have this rule, in this
    process."""
    if rule is not None:
        rng = np.random.default_rng([seed, 5])
        return [search(table_of(*one), rule, rng, limit) for one in formulas]
    lists = None if score is None else score.lists()
    jobs = [
        (formula, variables, lists, limit, [seed, 3, number])
        for number, (formula, variables) in enumerate(formulas)
    ]
    return _mapped(_run, jobs, workers)


def facts_of(formulas, runs):
    """Return the facts of the searches of formulas (formula, variables): `formulas`,
    `guesses` and `backs` (their sums), `answers` (the searches that ended with values),
    `capped` (those that ended at their limit), and `wrong` (the values that do not
    satisfy their formula: 0 for a search that is right)."""
    wrong = sum(
        run.values is not None and not sat.satisfied(formula, list(run.values))
        for (formula, _), run in zip(formulas, runs, strict=True)
    )
    facts = {"formulas": len(runs), "guesses": sum(run.guesses for run in runs)}
    facts |= {"backs": sum(run.backs for run in runs)}
    facts |= {"answers": sum(run.values is not None for run in runs)}
    return facts | {"capped": sum(run.capped for run in runs), "wrong": int(wrong)}


def costs_of(formulas, score, seed, numbers, workers=1, states=None):
    """Count the costs of first guesses, and return the tables of a fit and facts.

    1. The search of each formula runs with the guesses of `score` (random with None). Each
       state in which a search makes a guess is kept.
    2. For each of `states` kept states at most, chosen at random, `tried` literals of free
       variables at most are the first guess of a search, chosen at random. The later
       guesses of such a search are those of `score` again.

    The tables: `read` (states, tried, 2 * len(SIZES)) has what each tried literal reads,
    `cost` (states, tried) the cost of each, and `there` says which places of the two
    tables have a tried literal with a cost: a search that ended at `limit` gives none.
    The facts: `formulas`, `guesses` and `backs` (of the searches of step 1), `kept` and
    `states` (the kept states, and those of step 2), `first_guesses` (the tried literals
    with a cost), and `capped` (the searches of both steps that ended at `limit`).
    `seed` is a number or a list of numbers. `states` is a list that gets the states of
    step 2, in the order of the tables: for each one the number of its formula in
    `formulas`, and the state.
    """
    lists = None if score is None else score.lists()
    limit, tried = numbers["limit"], numbers["tried"]
    seed = [int(one) for one in np.atleast_1d(seed)]
    jobs = [
        (formula, variables, lists, limit, [*seed, 1, number])
        for number, (formula, variables) in enumerate(formulas)
    ]
    found = _mapped(_states, jobs, workers)
    kept = [(number, state) for number, (seen, _) in enumerate(found) for state in seen]
    facts = {"formulas": len(formulas), "guesses": sum(run.guesses for _, run in found)}
    facts |= {"backs": sum(run.backs for _, run in found), "kept": len(kept)}
    capped = sum(run.capped for _, run in found)
    rng = np.random.default_rng([*seed, 2])
    chosen = np.sort(rng.permutation(len(kept))[: numbers["states"]])
    jobs = [
        (*formulas[kept[place][0]], kept[place][1], lists, tried, limit, [*seed, 4, int(place)])
        for place in chosen
    ]
    counted = _mapped(_costs, jobs, workers)
    if states is not None:
        states.extend(kept[place] for place in chosen)
    width = 2 * len(SIZES)
    read = np.zeros((len(counted), tried, width), dtype=np.int64)
    cost = np.ones((len(counted), tried), dtype=np.int64)
    there = np.zeros((len(counted), tried), dtype=bool)
    for line, (literals, mine, costs, stopped) in enumerate(counted):
        read[line, : len(literals)] = mine
        cost[line, : len(literals)] = costs
        there[line, : len(literals)] = ~np.array(stopped, dtype=bool)
        capped += sum(stopped)
    facts |= {"states": len(counted), "first_guesses": int(there.sum()), "capped": int(capped)}
    return (read, cost, there), facts


def loss_of(scores, target, there):
    """Return the loss of the scores of the tried literals (states, tried): the mean, over
    the states, of the mean square of score less target in a state, after this difference
    has lost its mean in the state. A score can thus be wrong by one number for each
    literal of a state: the guess of a state is the same."""
    count = np.maximum(there.sum(axis=1, keepdims=True), 1)
    gap = np.where(there, scores - target, 0.0)
    gap = np.where(there, gap - gap.sum(axis=1, keepdims=True) / count, 0.0)
    return float(((gap**2).sum(axis=1) / count[:, 0]).mean()) if len(gap) else 0.0


def usable(there):
    """Say if a fit can learn from the tried literals `there` (states, tried). A fit
    compares the costs of the literals of one state (`loss_of`): with no state that has two
    of them, the loss of each score is 0."""
    return bool((np.asarray(there).sum(axis=1) >= 2).any())


def nothing_to_learn():
    """Return the error of a turn whose states teach nothing (`usable`)."""
    text = "No state of the turn has the costs of two first guesses: a score learns nothing"
    return ValueError(f"{text} from it. Give more formulas, or a larger limit of a search.")


def fit(read, cost, there, numbers, seed, kind="both"):
    """Fit a net to the costs of first guesses with gradient descent, and return a
    `Score` and the loss of its numbers on these costs.

    The target of a tried literal is the logarithm of its cost. The net reads the numbers
    of `kind` (`KINDS`). The weights start as random numbers of `seed`. Each step draws
    `batch` states at random and moves each weight against the slope of their loss
    (`loss_of`), with the rule of Adam. The rate falls from `RATE` to 0 with a cosine. At
    the end each weight is rounded to `DIGITS` digits after the point. The fit runs on the
    processor, with one thread: two fits with the same numbers on two machines can give
    other weights.
    """
    import torch

    torch.manual_seed(seed)
    hidden = numbers["hidden"]
    read = read[:, :, list(KINDS[kind])]
    model = torch.nn.Sequential(
        torch.nn.Linear(read.shape[2], hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, hidden),
        torch.nn.ReLU(),
        torch.nn.Linear(hidden, 1),
    ).double()
    given = torch.from_numpy(np.log1p(read.astype(np.float64)))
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
    layers = tuple(
        (
            np.round(layer.weight.detach().numpy().T, DIGITS),
            np.round(layer.bias.detach().numpy(), DIGITS),
        )
        for layer in model
        if isinstance(layer, torch.nn.Linear)
    )
    score = Score(layers, kind)
    values = np.log1p(read.reshape(-1, read.shape[2]).astype(np.float64))
    for number, (weights, bias) in enumerate(layers):
        values = values @ weights + bias
        if number + 1 < len(layers):
            values = np.maximum(values, 0.0)
    return score, loss_of(values[:, 0].reshape(cost.shape), np.log(cost), there)


def learned_score(formulas, seed, workers=1, kind="both", **numbers):
    """Learn a score from the costs of first guesses, in turns. Return the score of the
    last turn, the score of each turn, and the facts of each turn.

    `formulas` is a list of (formula, variables). In the first turn, the guesses of the
    searches are random (but the first guess of a search of a cost). In each later turn
    they are those of the score of the turn before: the cost of a first guess is then the
    cost with the guesses that the search with this score makes after it. Each turn counts
    the costs (`costs_of`) of `searched` formulas at most, chosen at random for the turn,
    and fits a new net to them (`fit`), which reads the numbers of `kind` (`KINDS`).

    `numbers` replaces numbers of `NUMBERS`. The facts of a turn are those of `costs_of`,
    `loss` (the loss of the new score on the costs of the turn), and `flat` (the loss of
    one number for each literal: what a score gets that reads nothing). A turn in which no
    state has the costs of two first guesses is a `ValueError` (`usable`): a low limit of
    a search can stop each search of a cost.
    """
    unknown = set(numbers) - set(NUMBERS)
    if unknown:
        raise ValueError(f"The count of the cost of a guess has no number `{sorted(unknown)[0]}`.")
    if kind not in KINDS:
        raise ValueError(f"A score has no kind `{kind}`.")
    numbers = NUMBERS | numbers
    score, scores, facts = None, [], []
    for turn in range(numbers["turns"]):
        rng = np.random.default_rng([seed, 7, turn])
        chosen = np.sort(rng.permutation(len(formulas))[: numbers["searched"]])
        tables, counted = costs_of(
            [formulas[place] for place in chosen], score, [seed, turn], numbers, workers
        )
        read, cost, there = tables
        if not usable(there):
            raise nothing_to_learn()
        score, loss = fit(read, cost, there, numbers, seed + 1000 * turn, kind)
        flat = loss_of(np.zeros(cost.shape), np.log(cost), there)
        scores.append(score)
        facts.append({"turn": turn} | counted | {"loss": round(loss, 5), "flat": round(flat, 5)})
    return score, scores, facts
