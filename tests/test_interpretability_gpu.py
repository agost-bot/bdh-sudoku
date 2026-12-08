"""This test compiles the step of each kind of condition of the study on the GPU.

The normal test command does not start it. This command starts it: `python -m pytest -m gpu`

The test uses made-up puzzles and few steps. It makes sure that the compiled copy of the layer gives
the same answers as the compiled model, and that each change compiles and runs.
"""

import numpy as np
import pytest
import torch
from made_up import random_clues, random_solutions

from bdh_sudoku.interpretability import conditions, trace
from bdh_sudoku.interpretability.conditions import Condition
from bdh_sudoku.interpretability.layers import Change
from bdh_sudoku.model import BDH

pytestmark = pytest.mark.gpu

CHANGES = [
    Change(read="zero"),
    Change(swap=True),
    Change(read="peers"),
    Change(read="nonpeers"),
    Change(heads_off=(1,)),
    Change(layer_heads_off=((1, 2),)),
    Change(layers=3),
]


@torch.no_grad()
def test_conditions_compile_on_the_gpu(tmp_path):
    device = torch.device("cuda")
    model = BDH(2, torch.Generator().manual_seed(3)).to(device).requires_grad_(False)
    solutions = random_solutions(8, seed=4)
    clues = torch.from_numpy(random_clues(solutions, seed=5)).to(device)
    solutions = torch.from_numpy(solutions).to(device)
    spec = trace.Spec(steps=3, answer_steps=(3,), stats_steps=(2,), synapse_step=3, batch_size=4)
    index = np.tile(np.arange(4), (3, 4, 1))
    extra = {"y_index": index, "x_index": {"top": index}}

    def answers(name, condition):
        function = conditions.step_function(model, condition, device)
        path = tmp_path / name
        run_extra = extra if condition.change.layers in (None, 2) else None
        values = spec if run_extra else trace.Spec(steps=3, answer_steps=(3,), batch_size=4)
        assert trace.run_set(path, model, function, clues, solutions, values, condition.change,
                             lambda: False, run_extra)
        return trace.load(path, "answers")

    plain = answers("model", Condition("model"))
    assert np.array_equal(answers("copy", Condition("copy", copy=True)), plain)
    for number, change in enumerate(CHANGES):
        found = answers(f"change{number}", Condition(f"change{number}", change=change))
        assert found.shape == plain.shape
