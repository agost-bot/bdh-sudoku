"""Tests of the data reader, the data tests and the data exploration."""

import dataclasses
import io

import numpy as np
import pytest
from made_up import made_up_puzzles, random_solutions, write_csv

from bdh_sudoku import data
from bdh_sudoku.data import (
    Puzzles,
    count_duplicates,
    count_wrong_solutions,
    load_train,
    read_puzzles,
)
from bdh_sudoku.explore import after_split, before_split, rating_bins
from bdh_sudoku.propagation import fill_cells

PUZZLES = made_up_puzzles(30, seed=30)[0]
HEADER = "source,question,answer,rating\n"
CLUES, SOLUTION = "." * 80 + "1", "1" * 81


def test_reader_gives_the_same_puzzles(tmp_path):
    write_csv(tmp_path / "puzzles.csv", PUZZLES)
    with open(tmp_path / "puzzles.csv", newline="") as file:
        found = read_puzzles(file)
    for field in dataclasses.fields(Puzzles):
        np.testing.assert_array_equal(getattr(found, field.name), getattr(PUZZLES, field.name))
    assert found.clues.dtype == found.solutions.dtype == np.uint8


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "columns"),
        (f"question,source,answer,rating\na,{CLUES},{SOLUTION},0\n", "columns"),
        (HEADER, "needs puzzles"),
        (f"{HEADER}a,{CLUES},{SOLUTION}\n", "needs 4 values"),
        (f"{HEADER}a,{CLUES[1:]},{SOLUTION},0\n", "81 characters"),
        (f"{HEADER}a,{CLUES},{SOLUTION}1,0\n", "81 characters"),
        (f"{HEADER}a,{CLUES[:-1]}0,{SOLUTION},0\n", "wrong character"),
        (f"{HEADER}a,{CLUES},{SOLUTION[:-1]}.,0\n", "wrong character"),
        (f"{HEADER}a,{CLUES},{SOLUTION},x\n", "invalid literal"),
        (f"{HEADER}a,{CLUES},{SOLUTION},-1\n", "negative"),
    ],
)
def test_wrong_file_is_an_error(text, message):
    with pytest.raises(ValueError, match=message):
        read_puzzles(io.StringIO(text, newline=""))


def wrong_puzzles(problem):
    clues, solutions = PUZZLES.clues.copy(), PUZZLES.solutions.copy()
    if problem == "invalid_solutions":
        solutions[3, [0, 1]] = solutions[3, [1, 0]]
        clues[3] = 0
    if problem == "wrong_clues":
        clues[4, 7] = solutions[4, 7] % 9 + 1
    if problem == "duplicate_puzzles":
        clues[6], solutions[6] = clues[5], solutions[5]
    return dataclasses.replace(PUZZLES, clues=clues, solutions=solutions)


@pytest.mark.parametrize("problem", ["invalid_solutions", "wrong_clues", "duplicate_puzzles"])
def test_each_problem_has_its_own_count(problem):
    def count(puzzles):
        return count_wrong_solutions(puzzles) | {"duplicate_puzzles": count_duplicates(puzzles)}

    expected = dict.fromkeys(("invalid_solutions", "wrong_clues", "duplicate_puzzles"), 0)
    assert count(PUZZLES) == expected
    assert count(wrong_puzzles(problem)) == expected | {problem: 1}


def test_train_file_needs_its_checksum_row_count_and_correct_solutions(tmp_path, monkeypatch):
    path = tmp_path / "train.csv"
    write_csv(path, PUZZLES)
    with pytest.raises(ValueError, match="not train.csv"):
        load_train(path)
    monkeypatch.setattr(data, "TRAIN_SHA256", data.sha256(path.read_bytes()))
    with pytest.raises(ValueError, match="3831994"):
        load_train(path)
    monkeypatch.setattr(data, "TRAIN_PUZZLES", len(PUZZLES.clues))
    np.testing.assert_array_equal(load_train(path).clues, PUZZLES.clues)

    for problem in ("invalid_solutions", "wrong_clues"):
        write_csv(path, wrong_puzzles(problem))
        monkeypatch.setattr(data, "TRAIN_SHA256", data.sha256(path.read_bytes()))
        with pytest.raises(ValueError, match="data test failed"):
            load_train(path)


def test_checksum_is_sha256():
    # The standard of SHA-256 gives this checksum of "abc" as an example.
    expected = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert data.sha256(b"abc") == expected
    assert len(data.TRAIN_SHA256) == len(expected)


def test_puzzles_come_from_the_content_with_the_correct_checksum(tmp_path, monkeypatch):
    train = tmp_path / "train.csv"
    write_csv(train, PUZZLES)
    monkeypatch.setattr(data, "TRAIN_SHA256", data.sha256(train.read_bytes()))
    monkeypatch.setattr(data, "TRAIN_PUZZLES", len(PUZZLES.clues))
    real = data.sha256

    def change_after_the_checksum(content):
        # Change the content of the same file.
        train.write_bytes(content.replace(b"puzzles0", b"puzzles9"))
        return real(content)

    monkeypatch.setattr(data, "sha256", change_after_the_checksum)
    assert load_train(train).source_names == PUZZLES.source_names
    with open(train, newline="") as file:
        assert read_puzzles(file).source_names != PUZZLES.source_names


def test_rating_bins_start_at_powers_of_two():
    ratings = [0, 1, 2, 3, 4, 7, 8, 1023, 1024, 10**6, 2**31 - 1, 2**31, 2**54 - 1, 2**54]
    bins = [0, 1, 2, 2, 4, 4, 8, 512, 1024, 2**19, 2**30, 2**31, 2**53, 2**54]
    ratings += [2**62 - 1, 2**62, 2**63 - 1]
    bins += [2**61, 2**62, 2**62]
    assert rating_bins(np.array(ratings)).tolist() == bins


def test_exploration_gives_the_known_totals():
    solutions = random_solutions(3, seed=31)[[0, 0, 0, 1, 1, 2]]
    clues = np.zeros_like(solutions)
    clues[0, :80] = solutions[0, :80]
    clues[1, 1:] = solutions[1, 1:]
    clues[2, :17] = solutions[2, :17]
    clues[3, :17] = solutions[3, :17]
    clues[4] = clues[3]
    clues[5, 2:] = solutions[5, 2:]
    puzzles = Puzzles(
        clues=clues,
        solutions=solutions,
        ratings=np.array([0, 0, 5, 6, 300, 1]),
        sources=np.array([0, 1, 0, 1, 1, 2]),
        source_names=["a", "b", "c"],
    )
    assert before_split(puzzles, np.array([1, 1, 1, 0, 0, 2])) == {
        "puzzles": 6,
        "grids": 3,
        "grids_in_more_than_one_source": 1,
        "invalid_solutions": 0,
        "wrong_clues": 0,
        "duplicate_puzzles": 1,
        "sources": {
            "a": {"puzzles": 2, "grids": 1, "grids_also_in_other_sources": 1},
            "b": {"puzzles": 3, "grids": 2, "grids_also_in_other_sources": 1},
            "c": {"puzzles": 1, "grids": 1, "grids_also_in_other_sources": 0},
        },
        "puzzles_on_each_grid": {"1": 1, "2": 1, "3": 1},
        "clue_counts": {"17": 3, "79": 1, "80": 2},
        "rating_bins": {"0": 2, "1": 1, "4": 2, "256": 1},
    }
    after = after_split(puzzles, np.array([0, 2, 3, 5]))
    assert after["all"] == {
        "puzzles": 4,
        "clue_counts": {"17": 2, "79": 1, "80": 1},
        "rating_bins": {"0": 1, "1": 1, "4": 2},
        "solved_by_singles": 2,
        "solved_by_singles_and_locked_candidates": 2,
    }
    assert {name: totals["puzzles"] for name, totals in after["sources"].items()} == {
        "a": 2,
        "b": 1,
        "c": 1,
    }
    assert after["sources"]["b"]["clue_counts"] == {"17": 1}
    assert after["sources"]["b"]["solved_by_singles"] == 0


def test_exploration_counts_both_levels_of_the_simple_rules():
    # Remove each clue that the two levels together do not need. Some puzzles then need both levels.
    solutions = random_solutions(40, seed=32)
    clues = solutions.copy()
    for cells in np.random.default_rng(33).random(solutions.shape).argsort(axis=1).T:
        fewer = clues.copy()
        fewer[np.arange(40), cells] = 0
        complete = (fill_cells(fewer, True) > 0).all(axis=1)
        clues[complete] = fewer[complete]
    puzzles = Puzzles(
        clues=clues,
        solutions=solutions,
        ratings=np.zeros(40, dtype=np.int64),
        sources=np.arange(40) % 2,
        source_names=["a", "b"],
    )
    after = after_split(puzzles, np.arange(40))
    singles, locked = ((fill_cells(clues, rule) > 0).all(axis=1) for rule in (False, True))
    assert 0 < singles.sum() < locked.sum() == 40
    for name, mask in (("all", slice(None)), ("a", slice(0, None, 2)), ("b", slice(1, None, 2))):
        totals = after["all"] if name == "all" else after["sources"][name]
        assert totals["solved_by_singles"] == singles[mask].sum()
        assert totals["solved_by_singles_and_locked_candidates"] == locked[mask].sum()
