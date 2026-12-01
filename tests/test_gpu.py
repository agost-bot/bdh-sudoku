"""This test uses the graphics processing unit (GPU) with made-up puzzles.

The normal test command does not start it. This command starts it: `python -m pytest -m gpu`

The test does three updates, one progress score and one resume with the 2-layer model. It makes sure
that the logits are bf16 (bfloat16), and that the training and the score use `torch.compile`. It
does not measure the speed or the memory. It does not test if two runs give the same numbers.
"""

import math

import numpy as np
import pytest
import torch
from made_up import made_up_puzzles

from bdh_sudoku import checkpoint, train

pytestmark = pytest.mark.gpu


def test_training_score_and_checkpoint_work_on_the_gpu(tmp_path, monkeypatch):
    device = torch.device("cuda")
    monkeypatch.setattr(train, "BATCH_SIZE", 5)
    real_compile, compiled, used = torch.compile, [], set()

    def compile_function(function, **options):
        compiled.append((function.__self__, function.__name__, options))
        compiled_function = real_compile(function, **options)

        def use(*args):
            used.add(function.__self__)
            return compiled_function(*args)

        return use

    monkeypatch.setattr(torch, "compile", compile_function)
    puzzles = made_up_puzzles(40, seed=80)[0]
    rows = np.arange(len(puzzles.clues), dtype=np.int32)
    arrays = {
        "training": rows[12:],
        "selection": rows[:12],
        "selection_random": np.full(12, True),
    }
    # These are the settings of a 2-layer search run with fewer updates and progress puzzles.
    config = {"name": "gpu", "layers": 2, "updates": 3, "decay_start": 2, "warmup": 1}
    config |= {"progress_every": 2, "progress_puzzles": 10, "log_every": 1}
    trainer, folder = train.open_run(config, tmp_path, puzzles, arrays, device)
    options = {"dynamic": False}
    assert compiled == [(trainer.model, "step", options), (trainer.ema, "step", options)]
    real, types = trainer.model.logits, set()

    def logits(v):
        result = real(v)
        types.add(result.dtype)
        return result

    trainer.model.logits = logits
    assert not train.train(trainer, folder, lambda: trainer.updates == 2 and trainer.progress)
    assert types == {torch.bfloat16}
    # The training and the score use the compiled functions.
    assert used == {trainer.model, trainer.ema}
    assert checkpoint.number_of_updates(checkpoint.latest(folder)) == 2
    saved = trainer.state()

    trainer, folder = train.open_run(config, tmp_path, puzzles, arrays, device, resume=True)
    for key in ("model", "ema"):
        for name, value in trainer.state()[key].items():
            assert value.device.type == "cuda" and torch.equal(value, saved[key][name])
    assert train.train(trainer, folder)
    assert trainer.updates == 3
    assert all(math.isfinite(line["loss"]) for line in trainer.log) and len(trainer.log) == 3
    ((updates, score),) = trainer.progress.items()
    assert updates == 2 and score["passes"] == 512 and score["puzzles"] == 10
    ema = checkpoint.load_ema(checkpoint.latest(folder))
    for name, value in trainer.ema.state_dict().items():
        assert torch.equal(ema.state_dict()[name], value.cpu())
