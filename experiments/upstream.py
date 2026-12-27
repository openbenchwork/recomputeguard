"""Reproductions of the two published PyTorch checkpoint failures (S1)."""

from __future__ import annotations

import platform
import warnings
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint


def reproduce_96136(seed: int = 0) -> dict[str, Any]:
    """Reproduce PyTorch #96136: BatchNorm tracked-batch increment 2 vs 1.

    Both reentrant and non-reentrant checkpointing update the running
    ``num_batches_tracked`` buffer twice for a single forward/backward pass.
    """

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm1d(8, affine=False).double()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(x)

    def run(use_checkpoint: bool, reentrant: bool) -> dict[str, Any]:
        torch.manual_seed(seed)
        block = Block()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed + 17)
        x = (
            torch.randn(16, 8, generator=generator, dtype=torch.float64) * 0.7 + 0.4
        ).requires_grad_()
        if use_checkpoint:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                y = checkpoint(
                    block,
                    x,
                    use_reentrant=reentrant,
                    preserve_rng_state=True,
                )
        else:
            y = block(x)
        y.sum().backward()
        return {
            "tracked_batch_increment": int(block.bn.num_batches_tracked.item()),
            "running_mean_abs_sum": float(block.bn.running_mean.abs().sum().item()),
            "running_var_abs_sum": float(block.bn.running_var.abs().sum().item()),
            "input_grad_abs_sum": float(x.grad.abs().sum().item()),
        }

    ordinary = run(False, False)
    reentrant = run(True, True)
    non_reentrant = run(True, False)
    return {
        "issue": "pytorch/pytorch#96136",
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "seed": seed,
        "ordinary": ordinary,
        "checkpointed_reentrant": reentrant,
        "checkpointed_non_reentrant": non_reentrant,
        "tracked_batch_ordinary": ordinary["tracked_batch_increment"],
        "tracked_batch_checkpointed_reentrant": reentrant["tracked_batch_increment"],
        "tracked_batch_checkpointed_non_reentrant": non_reentrant[
            "tracked_batch_increment"
        ],
    }


def _dropout_mismatch(fn, seed: int) -> float:
    torch.manual_seed(seed)
    x = (torch.rand(64, 256) + 0.5).requires_grad_()
    y = fn(x)
    y.sum().backward()
    return float(((y != 0) != (x.grad != 0)).float().mean().item())


def reproduce_199251(seeds: tuple[int, ...] = (0, 1, 2)) -> dict[str, Any]:
    """Reproduce PyTorch #199251 exactly as described in the issue."""

    def block(t: torch.Tensor) -> torch.Tensor:
        return F.dropout(t * 1.0, 0.3, training=True)

    def f(x: torch.Tensor) -> torch.Tensor:
        return checkpoint(block, x, use_reentrant=False)

    per_seed: dict[str, dict[str, float]] = {}
    for seed in seeds:
        torch._dynamo.reset()
        eager = _dropout_mismatch(f, seed)
        torch._dynamo.reset()
        aot_eager = _dropout_mismatch(torch.compile(f, backend="aot_eager"), seed)
        torch._dynamo.reset()
        compile_eager = _dropout_mismatch(torch.compile(f, backend="eager"), seed)
        torch._dynamo.reset()
        per_seed[str(seed)] = {
            "eager": eager,
            "aot_eager": aot_eager,
            "compile_eager": compile_eager,
        }
    reference_values = [
        value
        for seed_data in per_seed.values()
        for key, value in seed_data.items()
        if key in ("eager", "aot_eager")
    ]
    compile_values = [seed_data["compile_eager"] for seed_data in per_seed.values()]
    return {
        "issue": "pytorch/pytorch#199251",
        "torch_version": torch.__version__,
        "python_version": platform.python_version(),
        "dropout_p": 0.3,
        "shape": [64, 256],
        "seeds": list(seeds),
        "per_seed": per_seed,
        "reference_max_mismatch": max(reference_values),
        "min_compile_eager_mismatch": min(compile_values),
    }
