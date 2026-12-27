"""Standalone #96136 reproduction for a pinned secondary PyTorch environment.

Only imports torch so it can run in an isolated environment without the
RecomputeGuard package installed.
"""

from __future__ import annotations

import argparse
import json
import platform
import warnings

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    class Block(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.bn = nn.BatchNorm1d(8, affine=False).double()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.bn(x)

    def run(use_checkpoint: bool, reentrant: bool) -> dict:
        torch.manual_seed(args.seed)
        block = Block()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(args.seed + 17)
        x = (
            torch.randn(16, 8, generator=generator, dtype=torch.float64) * 0.7 + 0.4
        ).requires_grad_()
        if use_checkpoint:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                y = checkpoint(
                    block, x, use_reentrant=reentrant, preserve_rng_state=True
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
    print(
        json.dumps(
            {
                "issue": "pytorch/pytorch#96136",
                "torch_version": torch.__version__,
                "python_version": platform.python_version(),
                "seed": args.seed,
                "ordinary": ordinary,
                "checkpointed_reentrant": reentrant,
                "checkpointed_non_reentrant": non_reentrant,
                "tracked_batch_ordinary": ordinary["tracked_batch_increment"],
                "tracked_batch_checkpointed_reentrant": reentrant[
                    "tracked_batch_increment"
                ],
                "tracked_batch_checkpointed_non_reentrant": non_reentrant[
                    "tracked_batch_increment"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
