# Tries: gradient descent with shared weights

These scripts are the first tries of one idea. They are not part of the package, and no test
runs them. `src/bdh_sudoku/backtracking/inner.py` has the methods that the model uses.

## The idea

A chain is a set of blocks of rule neurons that learn together: only its last block has
targets (see `inner.py`). Plain gradient descent does not solve the chain `guess` of Sudoku,
and it does not solve the chain `moves` of the maze at 16 by 16.

Here the weights are shared. A group is a set of neurons that does the same work at another
place: a cell of the Sudoku, or a cell of the maze. Each group has the same weights. Then
gradient descent has few numbers to learn, and each number gets a signal from each group.

- `guess`: the groups come from the examples (the steps 1 to 3 of `inner.derive`). A weight
  between two groups depends on the offset of the two groups in the order of the groups.
- `moves`: the grid is given by hand. A weight depends on the offset of the two cells: a
  convolution.

## Results

"Search" is the training with fractions: an example is wrong if a neuron is more than 0.3
away from its target. "Whole numbers" is the result after the rounding: an example is wrong if
a neuron is not equal to its target. Each line has 4 seeds, the small maze has 3.

| Chain | Size | Search | Whole numbers |
|---|---|---|---|
| `guess` | 16 cells | 4 seeds with at most 437 of 317,531 wrong | 2 seeds exact |
| `guess` | 81 cells | 2 seeds with 782 and 4,724 of 1,229,772 wrong | 1 seed exact |
| `moves` | 3 by 4 | 3 seeds with 0 wrong | 1 seed exact |
| `moves` | 16 by 16 | 4 seeds with 0 wrong | 2 seeds exact |

The lines come from `logs/run_grid9.log`, `logs/run_full3.log` and `logs/run_maze_full2.log`.
The runs of the small maze printed to the screen: they have no log. The other logs are older
tries. No result is in the model: the weights are not in the form of `trained.py`.

The runs of `guess` with 16 cells had first weights of the size 0.1 for the pick neurons. The
code now takes this size from the number of inputs of the neuron: 0.09 for 16 cells. So a new
run gives other numbers.

## Files

- `tied_lib.py`: the examples and the groups of `guess`, the shared weights, the training.
  `train4` is the last version. The older functions are the tries before it.
- `grid5.py`: runs `guess` for some seeds and settings.
- `maze_lib.py`, `maze1.py`: the same for `moves`.
- `try1.py` to `try4.py`, `diag1.py`: older tries.

## Run

In the dev container, from this folder, with `src` on the path:

```bash
PYTHONPATH=../../src python grid5.py 0,1,2,3 cost=1e-3,ramp=0.3,offset=1,show=1,train=4
```

```bash
PYTHONPATH=../../src python grid5.py full:0,1,2,3 cost=1e-3,ramp=0.3,offset=1,show=1,train=4
```

```bash
PYTHONPATH=../../src python maze1.py size=full seed=1 own=1 steps=30000
```
