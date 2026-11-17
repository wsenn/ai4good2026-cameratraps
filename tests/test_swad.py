"""Unit tests for dense SWAD averaging and loss-valley selection."""

import torch
import torch.nn as nn

from iwildcam.swad import LossValley, ParameterAverage


def _segment(value: float, step: int) -> ParameterAverage:
    model = nn.Linear(1, 1, bias=False)
    with torch.no_grad():
        model.weight.fill_(value)
    average = ParameterAverage()
    average.update(model, step)
    return average


def test_parameter_average_weights_segments_by_optimizer_steps():
    model = nn.Linear(1, 1, bias=False)
    average = ParameterAverage()
    for step, value in enumerate((1.0, 3.0, 8.0), start=1):
        with torch.no_grad():
            model.weight.fill_(value)
        average.update(model, step)

    other = ParameterAverage()
    with torch.no_grad():
        model.weight.fill_(12.0)
    other.update(model, 4)
    average.merge(other)
    average.copy_to(model)

    assert average.n_averaged == 4
    assert average.start_step == 1 and average.end_step == 4
    assert torch.allclose(model.weight, torch.tensor([[6.0]]))


def test_loss_valley_excludes_convergence_burn_in_and_overfit_tail():
    valley = LossValley(n_converge=3, n_tolerance=2, tolerance_ratio=0.1)
    # Convergence is found at value/step 3 from the window [3.0, 3.1, 3.2].  The final
    # two losses exceed its 3.41 threshold and are excluded as the overfit tail.
    losses = (5.0, 4.0, 3.0, 3.1, 3.2, 3.5, 3.6)
    for step, loss in enumerate(losses, start=1):
        valley.update(_segment(float(step), step), loss)
    average = valley.finalize()

    assert valley.converged and valley.dead
    assert average.start_step == 3 and average.end_step == 5
    assert average.n_averaged == 3
    model = nn.Linear(1, 1, bias=False)
    average.copy_to(model)
    assert torch.allclose(model.weight, torch.tensor([[4.0]]))


def test_short_run_falls_back_to_last_segment():
    valley = LossValley(n_converge=3, n_tolerance=6, tolerance_ratio=0.3)
    valley.update(_segment(1.0, 1), 2.0)
    valley.update(_segment(2.0, 2), 1.0)

    average = valley.finalize()
    assert not valley.converged
    assert average.start_step == average.end_step == 2
