"""Synthetic, parameter-free fixtures for the pre-registered acceptance gate.

Unsafe and safe fixtures are generated independently.  All blocks are
parameter-free (elementwise operations, dropouts, affine-free BatchNorm,
explicitly registered buffers and plain synthetic state).  Inputs and buffers
are float64 so comparisons can use atol=1e-9, rtol=1e-7.  No downloaded model
weights, GPU, or external services are used.
"""

from __future__ import annotations

from dataclasses import dataclass
from random import Random
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from recomputeguard.config import CheckpointConfig
from recomputeguard.engine import Case


def seeded_input(seed: int, shape: tuple[int, int], *, shift: float = 0.45) -> torch.Tensor:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed * 104729 + 1234567)
    return (
        torch.randn(shape, generator=generator, dtype=torch.float64) * 0.8 + shift
    )


# ---------------------------------------------------------------------------
# Unsafe building blocks (four distinct corruption mechanisms)
# ---------------------------------------------------------------------------


class UnsafeDropoutBlock(nn.Module):
    """RNG divergence when RNG state is not preserved across recomputation."""

    def __init__(self, p: float, scale: float, variant: int) -> None:
        super().__init__()
        self.p = float(p)
        self.scale = float(scale)
        self.variant = int(variant)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = x * self.scale
        if self.variant % 2:
            y = y + 0.23 * torch.tanh(x * 0.77)
        return F.dropout(y, p=self.p, training=True)


class UnsafeBatchNormBlock(nn.Module):
    """BatchNorm running statistics update once per forward/recompute."""

    def __init__(self, features: int, momentum: float, post_scale: float) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(features, affine=False, momentum=momentum).double()
        self.post_scale = float(post_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x) * self.post_scale + 0.11 * torch.sin(x)


class UnsafeBufferBlock(nn.Module):
    """Explicit registered buffer is updated on every forward execution."""

    def __init__(self, features: int, momentum: float, variant: int) -> None:
        super().__init__()
        self.momentum = float(momentum)
        self.variant = int(variant)
        self.register_buffer("running", torch.zeros(features, dtype=torch.float64))
        self.register_buffer("samples", torch.zeros((), dtype=torch.long))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            mean = x.detach().mean(dim=0)
            self.running.mul_(1.0 - self.momentum).add_(mean * self.momentum)
            self.samples.add_(1)
        if self.variant % 2:
            return torch.sin(x * 1.13) + 0.29 * torch.tanh(x * 0.81)
        return x * 1.07 + 0.19 * torch.sin(x * 0.63)


class UnsafeCounterBlock(nn.Module):
    """Mutable Python-side counter/container is incremented by recomputation."""

    def __init__(self, kind: str, use_in_forward: bool, step: float, variant: int) -> None:
        super().__init__()
        self.kind = kind
        self.use_in_forward = bool(use_in_forward)
        self.step = float(step)
        self.variant = int(variant)
        if kind == "int":
            self.calls = 0
        elif kind == "list":
            self.events: list[float] = []
        elif kind == "dict":
            self.counts: dict[str, int] = {"calls": 0}
        else:
            raise ValueError(f"unknown counter kind {kind}")

    def _bump(self) -> int:
        if self.kind == "int":
            self.calls += 1
            return int(self.calls)
        if self.kind == "list":
            self.events.append(self.step)
            return len(self.events)
        self.counts["calls"] = int(self.counts.get("calls", 0)) + 1
        return int(self.counts["calls"])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        count = self._bump()
        if self.use_in_forward:
            return x * (1.0 + 0.07 * count) + 0.21 * torch.tanh(x)
        if self.variant % 2:
            return torch.sin(x * 1.09) + 0.31 * torch.tanh(x * 0.89)
        return x * 1.03 + 0.17 * torch.sin(x * 0.71)


class UnsafeDriftBlock(nn.Module):
    """Recomputation sees a different value: a plain tensor drifts per call."""

    def __init__(self, delta: float, variant: int) -> None:
        super().__init__()
        self.delta = float(delta)
        self.variant = int(variant)
        # Plain tensor attribute (intentionally not register_buffer / Parameter).
        self.offset = torch.tensor(0.0, dtype=torch.float64)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        self.offset.add_(self.delta)
        if self.variant % 2:
            return torch.tanh(x * (1.0 + self.offset)) + 0.17 * x
        return x * (1.0 + self.offset) + 0.23 * torch.sin(x)


# ---------------------------------------------------------------------------
# Independently specified safe building blocks
# ---------------------------------------------------------------------------


class SafeElementwiseBlock(nn.Module):
    def __init__(self, variant: int) -> None:
        super().__init__()
        self.a = 0.83 + 0.07 * (variant % 5)
        self.b = 0.41 + 0.03 * (variant % 4)
        self.c = 0.29 + 0.02 * (variant % 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.a + torch.sin(x * self.b) * 0.37 + torch.tanh(x * self.c) * 0.11


class SafeDropoutBlock(nn.Module):
    def __init__(self, p: float, scale: float) -> None:
        super().__init__()
        self.p = float(p)
        self.scale = float(scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.dropout(x * self.scale, p=self.p, training=True)


class SafeReadOnlyBufferBlock(nn.Module):
    def __init__(self, features: int, variant: int) -> None:
        super().__init__()
        positions = torch.arange(features, dtype=torch.float64)
        scale = 0.75 + 0.04 * (variant % 5) + 0.25 * torch.sin(positions * 0.37)
        self.register_buffer("scale", scale)
        self.coeff = 0.19 + 0.01 * (variant % 4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.scale + self.coeff * torch.tanh(x)


class SafeBatchNormEvalBlock(nn.Module):
    def __init__(self, features: int, variant: int) -> None:
        super().__init__()
        self.bn = nn.BatchNorm1d(features, affine=False).double()
        self.bn.eval()
        self.coeff = 0.13 + 0.01 * (variant % 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.bn(x) + self.coeff * torch.tanh(x)


class SafePythonStateBlock(nn.Module):
    """Read-only Python attributes and purely local loop state."""

    def __init__(self, variant: int) -> None:
        super().__init__()
        self.tag = f"safe-{variant % 7}"
        self.history: list[int] = []
        self.meta: dict[str, int] = {"fixed": variant % 5}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        acc = x
        local_count = 0
        for index in range(3):
            local_count += 1
            acc = torch.sin(acc * (0.71 + 0.03 * index) + 0.11 * local_count)
        return acc + 0.17 * torch.tanh(x)


# ---------------------------------------------------------------------------
# Fixture specifications
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class UnsafeCaseSpec:
    case: Case
    config: CheckpointConfig
    seed: int
    mechanism: str


@dataclass(frozen=True)
class SafeCaseSpec:
    case: Case
    config: CheckpointConfig
    seed: int
    family: str


@dataclass(frozen=True)
class GraphCaseSpec:
    case: Case
    config: CheckpointConfig
    seed: int
    mechanism: str
    planted_region: int


@dataclass(frozen=True)
class RepairCaseSpec:
    case: Case
    failing_config: CheckpointConfig
    seed: int
    fresh_seeds: tuple[int, ...]
    independent_seeds: tuple[int, ...]
    expected_strategy: str
    mechanism: str


MECHANISMS = (
    "rng_divergence",
    "repeated_buffer_updates",
    "mutable_counters",
    "value_changing_recomputation",
)


def generate_unsafe_cases() -> list[UnsafeCaseSpec]:
    """120 seeded unsafe cases: 30 per mechanism."""
    specs: list[UnsafeCaseSpec] = []
    for mechanism_index, mechanism in enumerate(MECHANISMS):
        for j in range(30):
            batch = 8 + (j % 5)
            features = 8 + ((j // 2) % 4)
            shape = (batch, features)
            seed = 10000 * (mechanism_index + 1) + j * 13 + 7
            reentrant = bool(j % 2)
            if mechanism == "rng_divergence":
                p = 0.2 + 0.05 * (j % 6)
                scale = 0.9 + 0.1 * (j % 7)
                variant = j
                factories = (
                    lambda p=p, scale=scale, variant=variant: UnsafeDropoutBlock(
                        p, scale, variant
                    ),
                )
                config = CheckpointConfig(
                    use_reentrant=reentrant,
                    preserve_rng_state=False,
                    compile_backend=None,
                )
            elif mechanism == "repeated_buffer_updates":
                if j < 15:
                    momentum = [0.05, 0.1, 0.2, 0.3, 0.4][j % 5]
                    post_scale = 0.85 + 0.07 * (j % 4)
                    factories = (
                        lambda momentum=momentum, post_scale=post_scale, features=features: UnsafeBatchNormBlock(
                            features, momentum, post_scale
                        ),
                    )
                else:
                    momentum = [0.08, 0.15, 0.25, 0.35][j % 4]
                    variant = j
                    factories = (
                        lambda momentum=momentum, variant=variant, features=features: UnsafeBufferBlock(
                            features, momentum, variant
                        ),
                    )
                config = CheckpointConfig(
                    use_reentrant=reentrant,
                    preserve_rng_state=bool(j % 3),
                    compile_backend=None,
                )
            elif mechanism == "mutable_counters":
                kind = ["int", "list", "dict"][j % 3]
                use_in_forward = j % 2 == 0
                step = 0.02 + 0.005 * (j % 5)
                variant = j
                factories = (
                    lambda kind=kind, use_in_forward=use_in_forward, step=step, variant=variant: UnsafeCounterBlock(
                        kind, use_in_forward, step, variant
                    ),
                )
                config = CheckpointConfig(
                    use_reentrant=reentrant,
                    preserve_rng_state=bool(j % 2),
                    compile_backend=None,
                )
            else:  # value_changing_recomputation
                delta = 0.05 + 0.015 * (j % 10) + 0.01 * (j // 10)
                variant = j
                factories = (
                    lambda delta=delta, variant=variant: UnsafeDriftBlock(delta, variant),
                )
                config = CheckpointConfig(
                    use_reentrant=reentrant,
                    preserve_rng_state=bool(j % 2),
                    compile_backend=None,
                )
            case = Case(
                case_id=f"s2_{mechanism}_{j:02d}",
                region_factories=factories,
                input_factory=lambda s, shape=shape: seeded_input(s, shape),
                mechanism=mechanism,
                label="unsafe",
            )
            specs.append(
                UnsafeCaseSpec(
                    case=case,
                    config=config,
                    seed=seed,
                    mechanism=mechanism,
                )
            )
    return specs


def generate_safe_cases() -> list[SafeCaseSpec]:
    """80 independently specified safe cases across eight safe families."""
    specs: list[SafeCaseSpec] = []
    families = (
        "elementwise",
        "dropout_rng_preserved",
        "readonly_buffer",
        "batchnorm_eval",
        "readonly_python_state",
        "elementwise_buffer_graph",
        "elementwise_dropout_graph",
        "elementwise_bn_eval_buffer_graph",
    )
    for family_index, family in enumerate(families):
        for j in range(10):
            rng = Random(50000 + 100 * family_index + j)
            batch = 5 + (j % 5)
            features = 5 + (j % 4)
            shape = (batch, features)
            seed = 2000 * (family_index + 1) + j * 17 + 3
            reentrant = bool(rng.getrandbits(1))
            if family == "elementwise":
                variant = j
                case = Case(
                    f"s3_{family}_{j:02d}",
                    (lambda variant=variant: SafeElementwiseBlock(variant),),
                    lambda s, shape=shape: seeded_input(s, shape),
                    label="safe",
                )
                config = CheckpointConfig(
                    use_reentrant=reentrant,
                    preserve_rng_state=bool(rng.getrandbits(1)),
                    compile_backend=None,
                )
            elif family == "dropout_rng_preserved":
                p = 0.15 + 0.03 * (j % 5)
                scale = 0.9 + 0.1 * (j % 4)
                case = Case(
                    f"s3_{family}_{j:02d}",
                    (lambda p=p, scale=scale: SafeDropoutBlock(p, scale),),
                    lambda s, shape=(10, 10): seeded_input(s, shape),
                    label="safe",
                )
                config = CheckpointConfig(
                    use_reentrant=reentrant,
                    preserve_rng_state=True,
                    compile_backend=None,
                )
            elif family == "readonly_buffer":
                variant = j
                case = Case(
                    f"s3_{family}_{j:02d}",
                    (lambda variant=variant, features=features: SafeReadOnlyBufferBlock(
                        features, variant
                    ),),
                    lambda s, shape=shape: seeded_input(s, shape),
                    label="safe",
                )
                config = CheckpointConfig(
                    use_reentrant=reentrant,
                    preserve_rng_state=bool(rng.getrandbits(1)),
                    compile_backend=None,
                )
            elif family == "batchnorm_eval":
                variant = j
                case = Case(
                    f"s3_{family}_{j:02d}",
                    (lambda variant=variant, features=features: SafeBatchNormEvalBlock(
                        features, variant
                    ),),
                    lambda s, shape=shape: seeded_input(s, shape),
                    label="safe",
                )
                config = CheckpointConfig(
                    use_reentrant=reentrant,
                    preserve_rng_state=bool(rng.getrandbits(1)),
                    compile_backend=None,
                )
            elif family == "readonly_python_state":
                variant = j
                case = Case(
                    f"s3_{family}_{j:02d}",
                    (lambda variant=variant: SafePythonStateBlock(variant),),
                    lambda s, shape=shape: seeded_input(s, shape),
                    label="safe",
                )
                config = CheckpointConfig(
                    use_reentrant=reentrant,
                    preserve_rng_state=bool(rng.getrandbits(1)),
                    compile_backend=None,
                )
            elif family == "elementwise_buffer_graph":
                variant = j
                mask = [(True, True), (True, False), (False, True)][j % 3]
                case = Case(
                    f"s3_{family}_{j:02d}",
                    (
                        lambda variant=variant: SafeElementwiseBlock(variant),
                        lambda variant=variant, features=features: SafeReadOnlyBufferBlock(
                            features, variant + 1
                        ),
                    ),
                    lambda s, shape=shape: seeded_input(s, shape),
                    label="safe",
                )
                config = CheckpointConfig(
                    use_reentrant=reentrant,
                    preserve_rng_state=bool(rng.getrandbits(1)),
                    compile_backend=None,
                    region_mask=mask,
                )
            elif family == "elementwise_dropout_graph":
                p = 0.2 + 0.04 * (j % 4)
                mask = [(True, True), (True, False), (False, True)][j % 3]
                case = Case(
                    f"s3_{family}_{j:02d}",
                    (
                        lambda variant=j: SafeElementwiseBlock(variant),
                        lambda p=p: SafeDropoutBlock(p, 1.07),
                    ),
                    lambda s, shape=(10, 10): seeded_input(s, shape),
                    label="safe",
                )
                config = CheckpointConfig(
                    use_reentrant=reentrant,
                    preserve_rng_state=True,
                    compile_backend=None,
                    region_mask=mask,
                )
            else:  # elementwise_bn_eval_buffer_graph
                mask = [(True, True, True), (True, False, True), (False, True, True)][
                    j % 3
                ]
                case = Case(
                    f"s3_{family}_{j:02d}",
                    (
                        lambda variant=j: SafeElementwiseBlock(variant),
                        lambda variant=j, features=features: SafeBatchNormEvalBlock(
                            features, variant
                        ),
                        lambda variant=j, features=features: SafeReadOnlyBufferBlock(
                            features, variant + 2
                        ),
                    ),
                    lambda s, shape=shape: seeded_input(s, shape),
                    label="safe",
                )
                config = CheckpointConfig(
                    use_reentrant=reentrant,
                    preserve_rng_state=bool(rng.getrandbits(1)),
                    compile_backend=None,
                    region_mask=mask,
                )
            specs.append(
                SafeCaseSpec(
                    case=case,
                    config=config,
                    seed=seed,
                    family=family,
                )
            )
    return specs


def _unsafe_factory(mechanism: str, variant: int, features: int, rng: Random):
    if mechanism == "rng_divergence":
        p = 0.25 + 0.04 * (variant % 5)
        scale = 0.95 + 0.08 * (variant % 4)
        return lambda: UnsafeDropoutBlock(p, scale, variant)
    if mechanism == "repeated_buffer_updates":
        if variant % 2:
            momentum = [0.1, 0.2, 0.3][variant % 3]
            return lambda: UnsafeBatchNormBlock(features, momentum, 0.97)
        momentum = [0.1, 0.2, 0.3][variant % 3]
        return lambda: UnsafeBufferBlock(features, momentum, variant)
    if mechanism == "mutable_counters":
        kind = ["int", "list", "dict"][variant % 3]
        use_in_forward = variant % 2 == 0
        step = 0.03 + 0.01 * (variant % 4)
        return lambda: UnsafeCounterBlock(kind, use_in_forward, step, variant)
    delta = 0.08 + 0.02 * (variant % 7)
    return lambda: UnsafeDriftBlock(delta, variant)


def generate_graph_cases() -> list[GraphCaseSpec]:
    """40 synthetic graphs, each with exactly one planted unsafe checkpoint region."""
    specs: list[GraphCaseSpec] = []
    for j in range(40):
        mechanism = MECHANISMS[j // 10]
        variant = j % 10
        rng = Random(90000 + j * 19)
        n_regions = 3 + (j % 4)
        planted = rng.randrange(n_regions)
        batch = 8 + (j % 3)
        features = 8 + (j % 4)
        shape = (batch, features)
        seed = 40000 + j * 23 + 11
        factories: list[Any] = []
        for index in range(n_regions):
            if index == planted:
                factories.append(_unsafe_factory(mechanism, variant, features, rng))
            elif (j + index) % 3 == 0:
                factories.append(
                    lambda features=features, variant=j + index, index=index: SafeReadOnlyBufferBlock(
                        features, variant
                    )
                )
            else:
                factories.append(
                    lambda variant=j * 7 + index, index=index: SafeElementwiseBlock(variant)
                )
        case = Case(
            case_id=f"s4_graph_{mechanism}_{j:02d}",
            region_factories=tuple(factories),
            input_factory=lambda s, shape=shape: seeded_input(s, shape),
            mechanism=mechanism,
            label="planted",
        )
        preserve = False if mechanism == "rng_divergence" else True
        config = CheckpointConfig(
            use_reentrant=bool(j % 2),
            preserve_rng_state=preserve,
            compile_backend=None,
        )
        specs.append(
            GraphCaseSpec(
                case=case,
                config=config,
                seed=seed,
                mechanism=mechanism,
                planted_region=planted,
            )
        )
    return specs


def generate_repair_cases() -> list[RepairCaseSpec]:
    """40 cases with a known safe checkpoint alternative."""
    specs: list[RepairCaseSpec] = []
    # 10 single-region RNG cases: preserve_rng_state False -> True.
    for j in range(10):
        batch = 9 + (j % 3)
        features = 8 + (j % 4)
        shape = (batch, features)
        p = 0.22 + 0.04 * (j % 5)
        scale = 0.95 + 0.06 * (j % 4)
        case = Case(
            case_id=f"s5_rng_preserve_{j:02d}",
            region_factories=(lambda p=p, scale=scale, j=j: UnsafeDropoutBlock(p, scale, j),),
            input_factory=lambda s, shape=shape: seeded_input(s, shape),
            mechanism="rng_divergence",
            label="repairable",
        )
        failing = CheckpointConfig(
            use_reentrant=bool(j % 2),
            preserve_rng_state=False,
            compile_backend=None,
        )
        specs.append(
            RepairCaseSpec(
                case=case,
                failing_config=failing,
                seed=600 + j * 3 + 1,
                fresh_seeds=tuple(20000 + j * 97 + k * 13 for k in range(5)),
                independent_seeds=tuple(60000 + j * 89 + k * 17 for k in range(5)),
                expected_strategy="preserve_rng_state",
                mechanism="rng_divergence",
            )
        )
    # 10 multi-region buffer-update cases: exclude the stateful region.
    for j in range(10):
        n_regions = 2 + (j % 2)
        bad_index = j % n_regions
        features = 8 + (j % 3)
        shape = (8 + (j % 3), features)
        factories: list[Any] = []
        for index in range(n_regions):
            if index == bad_index:
                if j % 2:
                    factories.append(
                        lambda features=features, j=j: UnsafeBatchNormBlock(
                            features, 0.2, 0.93
                        )
                    )
                else:
                    factories.append(
                        lambda features=features, j=j: UnsafeBufferBlock(
                            features, 0.2, j
                        )
                    )
            else:
                factories.append(
                    lambda variant=j * 3 + index, index=index: SafeElementwiseBlock(variant)
                )
        case = Case(
            case_id=f"s5_buffer_exclude_{j:02d}",
            region_factories=tuple(factories),
            input_factory=lambda s, shape=shape: seeded_input(s, shape),
            mechanism="repeated_buffer_updates",
            label="repairable",
        )
        failing = CheckpointConfig(
            use_reentrant=bool(j % 2),
            preserve_rng_state=True,
            compile_backend=None,
        )
        specs.append(
            RepairCaseSpec(
                case=case,
                failing_config=failing,
                seed=700 + j * 3 + 1,
                fresh_seeds=tuple(21000 + j * 97 + k * 13 for k in range(5)),
                independent_seeds=tuple(61000 + j * 89 + k * 17 for k in range(5)),
                expected_strategy=f"exclude_region_{bad_index}",
                mechanism="repeated_buffer_updates",
            )
        )
    # 8 multi-region mutable-counter cases: exclude the counter region.
    for j in range(8):
        n_regions = 2 + (j % 2)
        bad_index = (j + 1) % n_regions
        features = 7 + (j % 3)
        shape = (8 + (j % 2), features)
        kind = ["int", "list", "dict"][j % 3]
        use_in_forward = j % 2 == 0
        factories = []
        for index in range(n_regions):
            if index == bad_index:
                factories.append(
                    lambda kind=kind, use_in_forward=use_in_forward, j=j: UnsafeCounterBlock(
                        kind, use_in_forward, 0.04, j
                    )
                )
            else:
                factories.append(
                    lambda features=features, variant=j * 5 + index, index=index: SafeReadOnlyBufferBlock(
                        features, variant
                    )
                )
        case = Case(
            case_id=f"s5_counter_exclude_{j:02d}",
            region_factories=tuple(factories),
            input_factory=lambda s, shape=shape: seeded_input(s, shape),
            mechanism="mutable_counters",
            label="repairable",
        )
        failing = CheckpointConfig(
            use_reentrant=bool(j % 2),
            preserve_rng_state=bool(j % 2),
            compile_backend=None,
        )
        specs.append(
            RepairCaseSpec(
                case=case,
                failing_config=failing,
                seed=800 + j * 3 + 1,
                fresh_seeds=tuple(22000 + j * 97 + k * 13 for k in range(5)),
                independent_seeds=tuple(62000 + j * 89 + k * 17 for k in range(5)),
                expected_strategy=f"exclude_region_{bad_index}",
                mechanism="mutable_counters",
            )
        )
    # 8 multi-region value-changing recomputation cases: exclude the drifting region.
    for j in range(8):
        n_regions = 2 + (j % 2)
        bad_index = j % n_regions
        features = 6 + (j % 4)
        shape = (8 + (j % 3), features)
        factories = []
        for index in range(n_regions):
            if index == bad_index:
                factories.append(
                    lambda j=j: UnsafeDriftBlock(0.11 + 0.02 * (j % 5), j)
                )
            else:
                factories.append(
                    lambda variant=j * 11 + index, index=index: SafeElementwiseBlock(variant)
                )
        case = Case(
            case_id=f"s5_drift_exclude_{j:02d}",
            region_factories=tuple(factories),
            input_factory=lambda s, shape=shape: seeded_input(s, shape),
            mechanism="value_changing_recomputation",
            label="repairable",
        )
        failing = CheckpointConfig(
            use_reentrant=bool(j % 2),
            preserve_rng_state=True,
            compile_backend=None,
        )
        specs.append(
            RepairCaseSpec(
                case=case,
                failing_config=failing,
                seed=900 + j * 3 + 1,
                fresh_seeds=tuple(23000 + j * 97 + k * 13 for k in range(5)),
                independent_seeds=tuple(63000 + j * 89 + k * 17 for k in range(5)),
                expected_strategy=f"exclude_region_{bad_index}",
                mechanism="value_changing_recomputation",
            )
        )
    # 4 compiled-eager RNG cases: switch compile backend to eager mode.
    for j in range(4):
        batch = 10 + j
        features = 10
        shape = (batch, features)
        p = 0.28 + 0.03 * j
        case = Case(
            case_id=f"s5_compile_eager_rng_{j:02d}",
            region_factories=(lambda p=p, j=j: UnsafeDropoutBlock(p, 1.13, j),),
            input_factory=lambda s, shape=shape: seeded_input(s, shape),
            mechanism="rng_divergence",
            label="repairable",
        )
        failing = CheckpointConfig(
            use_reentrant=False,
            preserve_rng_state=True,
            compile_backend="eager",
        )
        specs.append(
            RepairCaseSpec(
                case=case,
                failing_config=failing,
                seed=1000 + j * 3 + 1,
                fresh_seeds=tuple(24000 + j * 97 + k * 13 for k in range(5)),
                independent_seeds=tuple(64000 + j * 89 + k * 17 for k in range(5)),
                expected_strategy="compile_to_eager",
                mechanism="rng_divergence",
            )
        )
    return specs
