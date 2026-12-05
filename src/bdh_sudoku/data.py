"""The puzzles of the Sudoku Extreme dataset.

`load_train` reads `train.csv`. It tests the checksum of the file (Secure Hash Algorithm 256-bit,
SHA-256). `load_test` reads `test.csv`. Only the official test uses this function. A row number is
the position of a puzzle in its file. The first puzzle has the number 0.
"""

import csv
import dataclasses
import hashlib
import io

import numpy as np

from bdh_sudoku.grid import clues_agree, grid_keys, is_valid_solution, map_batches

DATASET = "sapientinc/sudoku-extreme"
REVISION = "58942f96baeb572ca3127e2a9e9c70f330783d6b"
TRAIN_PUZZLES = 3_831_994
TRAIN_SHA256 = "64b46674db0148e0d73a16346dadeb2b1c00824d3fca3f85b2ae7037f6b4b38e"
TEST_PUZZLES = 422_786

COLUMNS = ["source", "question", "answer", "rating"]


@dataclasses.dataclass(frozen=True)
class Puzzles:
    """The puzzles of one file. The arrays have one line for each puzzle."""

    clues: np.ndarray  # The clues (n, 81), uint8. The digit 0 is an empty cell.
    solutions: np.ndarray  # The solutions (n, 81), uint8.
    ratings: np.ndarray  # The number of backtracks of one solver.
    sources: np.ndarray  # The position of the source in `source_names`.
    source_names: list[str]


def sha256(content):
    """Return the SHA-256 checksum of the content of a file."""
    return hashlib.sha256(content).hexdigest()


def _digits(texts, characters):
    """Change texts of 81 characters to digits. `characters` gives the character of each digit."""
    if any(len(text) != 81 for text in texts):
        raise ValueError("A grid does not have 81 characters.")
    table = np.full(256, 255, dtype=np.uint8)
    for digit, character in characters.items():
        table[ord(character)] = digit
    digits = table[np.frombuffer("".join(texts).encode("ascii"), dtype=np.uint8)]
    if (digits == 255).any():
        raise ValueError("A grid has a wrong character.")
    return digits.reshape(-1, 81)


def read_puzzles(file):
    """Read an open dataset file of comma-separated values (CSV).

    If its form is wrong, raise an error.
    """
    reader = csv.reader(file)
    if next(reader, None) != COLUMNS:
        raise ValueError(f"The columns must be {', '.join(COLUMNS)}.")
    rows = list(reader)
    if not rows or any(len(row) != len(COLUMNS) for row in rows):
        raise ValueError(f"The file needs puzzles, and each row needs {len(COLUMNS)} values.")
    sources, questions, answers, ratings = zip(*rows, strict=True)
    digits = {digit: str(digit) for digit in range(1, 10)}
    source_names = sorted(set(sources))
    positions = {name: position for position, name in enumerate(source_names)}
    ratings = np.array([int(rating) for rating in ratings])
    if (ratings < 0).any():
        raise ValueError("A rating is negative.")
    return Puzzles(
        clues=_digits(questions, digits | {0: "."}),
        solutions=_digits(answers, digits),
        ratings=ratings,
        sources=np.array([positions[source] for source in sources]),
        source_names=source_names,
    )


def count_wrong_solutions(puzzles):
    """Return the number of invalid solutions and the number of puzzles with wrong clues.

    If a clue is not the digit of the solution, the puzzle has wrong clues.
    """
    valid = map_batches(is_valid_solution, puzzles.solutions)
    agree = map_batches(clues_agree, puzzles.clues, puzzles.solutions)
    return {"invalid_solutions": int((~valid).sum()), "wrong_clues": int((~agree).sum())}


def count_duplicates(puzzles):
    """Return the number of puzzles with the same clues as an earlier puzzle."""
    return len(puzzles.clues) - len(np.unique(grid_keys(puzzles.clues)))


def check_solutions(puzzles):
    """If a solution is not valid or does not agree with its clues, raise an error."""
    wrong = count_wrong_solutions(puzzles)
    if any(wrong.values()):
        raise ValueError(f"The data test failed: {wrong}.")


def _load(content, count):
    """Read the content of a dataset file. If its number of puzzles or its data is wrong, raise."""
    puzzles = read_puzzles(io.TextIOWrapper(io.BytesIO(content), encoding="utf-8", newline=""))
    if len(puzzles.clues) != count:
        raise ValueError(f"The file has {len(puzzles.clues)} puzzles, not {count}.")
    check_solutions(puzzles)
    return puzzles


def load_train(path):
    """Read `train.csv` of the dataset. If the file or its data is wrong, raise an error.

    The puzzles come from the content that has the correct checksum.
    """
    content = path.read_bytes()
    checksum = sha256(content)
    if checksum != TRAIN_SHA256:
        raise ValueError(
            f"The file is not train.csv of the revision {REVISION}. "
            f"Its SHA-256 checksum is {checksum}."
        )
    return _load(content, TRAIN_PUZZLES)


def load_test(path):
    """Read `test.csv` of the dataset. Return its puzzles and its checksum.

    If the number of puzzles or the data is wrong, raise an error.
    """
    content = path.read_bytes()
    return _load(content, TEST_PUZZLES), sha256(content)
