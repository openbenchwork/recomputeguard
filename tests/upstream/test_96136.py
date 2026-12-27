from __future__ import annotations

import torch

from experiments import upstream

pytestmark = [__import__("pytest").mark.live, __import__("pytest").mark.upstream]


def test_96136_reproduces_tracked_batch_increment_two_vs_one() -> None:
    assert torch.__version__ in {"2.14.0+cpu", "2.3.1+cpu"}
    data = upstream.reproduce_96136(seed=0)
    assert data["tracked_batch_ordinary"] == 1
    assert data["tracked_batch_checkpointed_reentrant"] == 2
    assert data["tracked_batch_checkpointed_non_reentrant"] == 2
    assert data["checkpointed_non_reentrant"]["running_mean_abs_sum"] > 0
    assert data["ordinary"]["input_grad_abs_sum"] > 0
