"""Small parameter-free scenarios used by the CLI, tests and demos."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .config import CheckpointConfig
from .engine import Case


def make_input(seed: int, shape: tuple[int, int] = (8, 8)) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed * 7919 + 12345)
    return torch.randn(shape, generator=generator, dtype=torch.float64) * 0.7 + 0.4


class StatelessBlock(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x * 1.31 + 0.17) + 0.41 * torch.tanh(x * 0.83) + 0.29 * x * x


class DropoutBlock(nn.Module):
    def __init__(self, p: float = 0.3, scale: float = 1.17) -> None:
        super().__init__()
        self.p = float(p)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.dropout(x * self.scale, p=self.p, training=True)


class BatchNormBlock(nn.Module):
    def __init__(self, features: int = 8, momentum: float = 0.2) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(features, affine=False, momentum=momentum).double()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x)


class CustomBufferBlock(nn.Module):
    def __init__(self, features: int = 8, momentum: float = 0.2) -> None:
        super().__init__()
        self.momentum = float(momentum)
        self.register_buffer("running", torch.zeros(features, dtype=torch.float64))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            self.running.mul_(1.0 - self.momentum).add_(
                x.detach().mean(dim=0) * self.momentum
            )
        return torch.sin(x * 1.11) + 0.37 * torch.tanh(x * 0.79)


class CounterBlock(nn.Module):
    def __init__(self, use_in_forward: bool = False) -> None:
        super().__init__()
        self.calls = 0
        self.use_in_forward = bool(use_in_forward)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.calls += 1
        if self.use_in_forward:
            return x * (1.0 + 0.05 * self.calls) + 0.2 * torch.tanh(x)
        return torch.sin(x * 1.09) + 0.33 * torch.tanh(x * 0.91)


class DriftBlock(nn.Module):
    def __init__(self, delta: float = 0.2) -> None:
        super().__init__()
        self.delta = float(delta)
        # Deliberately a plain tensor attribute, not a registered buffer or
        # Parameter.  Each forward call mutates it, so recomputation sees a
        # different value.
        self.offset = torch.tensor(0.0, dtype=torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.offset.add_(self.delta)
        return x * (1.0 + self.offset) + 0.25 * torch.sin(x)


class ReadOnlyBufferBlock(nn.Module):
    def __init__(self, features: int = 8) -> None:
        super().__init__()
        scale = torch.linspace(0.5, 1.5, features, dtype=torch.float64)
        self.register_buffer("scale", scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + 0.2 * torch.tanh(x)


class BatchNormEvalBlock(nn.Module):
    def __init__(self, features: int = 8) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(features, affine=False).double()
        self.bn.eval()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x) + 0.1 * torch.sin(x)


def safe_graph_factories() -> tuple:
    return (StatelessBlock, StatelessBlock, ReadOnlyBufferBlock)


def builtin_case(name: str, seed: int = 0) -> Case:
    shape = (8, 8)
    if name == "stateless":
        return Case(
            "stateless",
            (lambda: StatelessBlock(),),
            lambda s: make_input(s, shape),
            label="safe",
        )
    if name == "dropout":
        return Case(
            "dropout",
            (lambda: DropoutBlock(0.3),),
            lambda s: make_input(s, (12, 16)),
            mechanism="rng_divergence",
            label="unsafe",
        )
    if name == "batchnorm":
        return Case(
            "batchnorm",
            (lambda: BatchNormBlock(8),),
            lambda s: make_input(s, shape),
            mechanism="repeated_buffer_updates",
            label="unsafe",
        )
    if name == "counter":
        return Case(
            "counter",
            (lambda: CounterBlock(use_in_forward=False),),
            lambda s: make_input(s, shape),
            mechanism="mutable_counters",
            label="unsafe",
        )
    if name == "drift":
        return Case(
            "drift",
            (lambda: DriftBlock(0.2),),
            lambda s: make_input(s, shape),
            mechanism="value_changing_recomputation",
            label="unsafe",
        )
    if name == "graph":
        return Case(
            "graph",
            (lambda: StatelessBlock(), lambda: StatelessBlock(), lambda: BatchNormBlock(8)),
            lambda s: make_input(s, shape),
            mechanism="repeated_buffer_updates",
            label="unsafe",
        )
    if name == "safe_graph":
        return Case(
            "safe_graph",
            (lambda: StatelessBlock(), lambda: ReadOnlyBufferBlock(8), lambda: StatelessBlock()),
            lambda s: make_input(s, shape),
            label="safe",
        )
    raise ValueError(f"unknown scenario: {name}")


SCENARIO_NAMES = (
    "stateless",
    "dropout",
    "batchnorm",
    "counter",
    "drift",
    "graph",
    "safe_graph",
)


def default_config(scenario: str) -> CheckpointConfig:
    """Return the CLI default configuration for a scenario."""
    if scenario == "dropout":
        return CheckpointConfig(
            use_reentrant=False, preserve_rng_state=False, compile_backend=None
        )
    return CheckpointConfig(
        use_reentrant=False, preserve_rng_state=True, compile_backend=None
    )
