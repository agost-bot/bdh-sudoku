"""These tests cover the samples of the interpretability study with a made-up training set."""

import numpy as np
import pytest

from bdh_sudoku.interpretability import samples


class MadeUpTraining(samples.Training):
    """A training set of 3,000 rows of 4,000, with groups and grids, and no file."""

    def __init__(self):
        rng = np.random.default_rng(0)
        self.rows = np.sort(rng.choice(4_000, 3_000, replace=False))
        self.held_out = np.setdiff1d(np.arange(4_000), self.rows)
        self.grids = rng.integers(0, 2_500, 4_000)
        self.groups = rng.integers(0, 3, 4_000).astype(np.int8)
        self.parts = samples.generator("parts").integers(0, 2, 2_500, dtype=np.int8)


@pytest.fixture
def training(monkeypatch):
    counts = (("forum_hardest", 300), ("01_file1", 150), ("other", 150))
    monkeypatch.setattr(samples, "MAIN_COUNTS", counts)
    monkeypatch.setattr(samples, "POOL_SIZE", 200)
    return MadeUpTraining()


def test_main_sample(training):
    main = samples.draw_main(training)
    assert len(main) == 600
    training.check(main)
    assert len(np.unique(training.grids[main])) == 600  # One puzzle on each grid.
    assert np.bincount(training.groups[main]).tolist() == [300, 150, 150]
    assert np.array_equal(main, samples.draw_main(training))  # The seed fixes the sample.
    assert not np.array_equal(np.sort(main), main)  # The order is random.


def test_pool(training):
    main = samples.draw_main(training)
    pool = samples.draw_pool(training, main)
    assert len(pool) == len(np.unique(pool)) == 200
    training.check(pool)
    assert (training.groups[pool] == 0).all()
    assert not np.isin(training.grids[pool], training.grids[main]).any()


def test_check_refuses_other_rows(training):
    with pytest.raises(ValueError):
        training.check(training.held_out[:1])


def test_grid_parts(training):
    rows = training.rows
    parts = training.part(rows)
    assert set(parts) == {0, 1}
    a, b = training.grids[rows[parts == 0]], training.grids[rows[parts == 1]]
    assert not np.isin(a, b).any()


def test_first_solved():
    correct = np.array([[80, 81, 81, 80], [81, 81, 80, 80], [81, 81, 81, 80]])
    assert samples.first_solved(correct).tolist() == [2, 1, 1, 0]


def test_failures_and_late_set(monkeypatch):
    monkeypatch.setattr(samples, "CAUSAL_SIZE", 3)
    pool = np.arange(100, 120)
    steps = 10
    correct = np.full((steps, 20), 70)
    first = np.array([0] * 5 + [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 9, 9, 8, 8, 2])
    for column, step in enumerate(first):
        if step:
            correct[step - 1 :, column] = 81
    failures, late, late_step, causal_failures, causal_late = samples.draw_failures(pool, correct)
    assert failures.tolist() == [100, 101, 102, 103, 104]
    # After step 8, 4 puzzles are solved first. After step 7, 7 puzzles are. The late set needs 5.
    assert late_step == 7
    assert len(late) == 5 and set(late) <= set(pool[(first > 7)])
    assert len(causal_failures) == len(causal_late) == 3
    assert set(causal_failures) <= set(failures) and set(causal_late) <= set(late)


def test_save_and_load(training, tmp_path):
    rows = training.rows[:10]
    samples.save(tmp_path, "made_up", rows, training)
    assert np.array_equal(samples.load(tmp_path, "made_up"), rows)
    with pytest.raises(FileExistsError):
        samples.save(tmp_path, "made_up", rows, training)
    np.save(tmp_path / "made_up.npy", rows[::-1].astype(np.int64))
    with pytest.raises(ValueError):
        samples.load(tmp_path, "made_up")


def test_subsets():
    main = np.arange(20_000)
    assert samples.subset(main, "causal_main").tolist() == list(range(3_000))
    assert samples.subset(main, "neurons").tolist() == list(range(8_000, 12_000))
    both = samples.untrained_set(main)
    assert both.tolist() == list(range(4_000)) + list(range(8_000, 12_000))
    # The puzzles of the synapse test and of the neuron choice do not overlap.
    assert not np.isin(samples.subset(main, "synapses"), samples.subset(main, "neurons")).any()


def test_training_loader_reads_only_the_given_rows(tmp_path, monkeypatch):
    from made_up import made_up_puzzles, write_csv

    from bdh_sudoku import data

    puzzles = made_up_puzzles(8, seed=3)[0]
    path = tmp_path / "train.csv"
    write_csv(path, puzzles)
    monkeypatch.setattr(data, "TRAIN_SHA256", data.sha256(path.read_bytes()))
    monkeypatch.setattr(data, "TRAIN_PUZZLES", len(puzzles.clues))
    rows = np.array([1, 4, 5])
    clues, solutions, groups = samples.load_training_puzzles(path, rows)
    assert np.array_equal(clues[rows], puzzles.clues[rows])
    assert np.array_equal(solutions[rows], puzzles.solutions[rows])
    others = np.setdiff1d(np.arange(len(clues)), rows)
    assert not clues[others].any() and not solutions[others].any()
    expected = [samples.group_of(puzzles.source_names[s]) for s in puzzles.sources]
    assert groups[rows].tolist() == [expected[row] for row in rows]
    assert (groups[others] == -1).all()  # The loader does not read the other rows.
