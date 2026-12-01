"""This module gives the answers of a model and finds the solved puzzles.

The model gives one answer for each puzzle: one digit for each of the 81 cells. If all 81 digits
are correct, the model solves the puzzle. All scores of the project use these functions.

A layer pass is one use of one layer. A step uses each layer one time.
"""

import torch

from bdh_sudoku.model import NEURONS, D

BATCH_SIZE = 1_000  # All scores use batches of this size.

# TRM-MLP (Tiny Recursive Model with a multilayer perceptron) is a different model for Sudoku. It
# uses this number of passes and this counted number of multiply-adds for one puzzle.
TRM_PASSES = 672
TRM_MULTIPLY_ADDS = 205_051_133_952


def number_format(device):
    """Return the context for the model calculations.

    On a graphics processing unit, they use the number format bf16 (bfloat16).
    """
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda")


def passes_to_steps(passes, layers):
    """Return the number of steps that do this number of layer passes."""
    if passes < 1 or passes % layers:
        raise ValueError(f"With {layers} layers, no number of steps does {passes} layer passes.")
    return passes // layers


def saved_passes(layers):
    """Return the 37 pass counts of a full score, from the smallest to the largest.

    One of them is the calculation match with TRM-MLP. It is the largest number of passes that
    makes complete steps and fits in the multiply-adds of TRM-MLP.
    """
    neurons, width, cells = NEURONS, D, 81
    layer = 3 * cells * width * neurons + cells**2 * neurons + 4 * cells**2 * width
    match = layers * (TRM_MULTIPLY_ADDS // (layers * layer))
    return sorted([16, 32, 64, match, TRM_PASSES, *range(128, 4_097, 128)])


def puzzle_batches(clues, batch_size):
    """Give each batch of puzzles in order: its first position, its number of puzzles, its clues.

    All batches have the same size. Empty puzzles fill the last batch. The number of puzzles does
    not include them, and their answers are not results.
    """
    for first in range(0, len(clues), batch_size):
        part = clues[first : first + batch_size]
        batch = part.new_zeros(batch_size, 81)
        batch[: len(part)] = part
        yield first, len(part), batch


@torch.no_grad()
def batch_answers(model, clues, steps):
    """Return the answers and their confidences for one batch after each number of steps.

    The clues (n, 81) have the digits 0 to 9. The answers (len(steps), n, 81) have the digits 1 to
    9. The confidence (len(steps), n) of an answer uses the probability of the digit with the
    largest logit in each cell. It is the lowest of these probabilities in the empty cells. If a
    puzzle has no empty cells, the confidence is 1.
    """
    answers = torch.zeros(len(steps), *clues.shape, dtype=torch.uint8, device=clues.device)
    confidences = torch.zeros(len(steps), len(clues), device=clues.device)
    with number_format(clues.device):
        v = v0 = model.embed(clues)
        for step in range(1, max(steps) + 1):
            v = model.step(v, v0)
            for place, wanted in enumerate(steps):
                if step == wanted:
                    logits = model.logits(v)
                    answers[place] = logits.argmax(-1) + 1
                    largest = logits.float().softmax(-1).amax(-1)
                    confidences[place] = largest.masked_fill(clues > 0, 1).amin(-1)
    return answers, confidences


def solved(answers, solutions):
    """Return True for each answer (..., 81) with the correct digits in all 81 cells."""
    return (answers == solutions).all(-1)
