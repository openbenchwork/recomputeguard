"""Execution and parity-report engine for RecomputeGuard."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .compare import (
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    BufferComparison,
    TensorComparison,
    compare_buffers,
    compare_tensors,
    json_float,
)
from .config import CheckpointConfig
from .state import (
    capture_python_state,
    python_state_diff,
    rng_digest,
    rng_state,
    snapshot_buffers,
)


@dataclass(frozen=True)
class Case:
    """A reproducible block (or sequential regions) plus synthetic inputs.

    ``input_factory(seed)`` must be deterministic and return a fresh floating
    tensor.  Region factories must construct parameter-free modules
    deterministically.  Labels and mechanism names are metadata for reports;
    the parity engine never reads them.
    """

    case_id: str
    region_factories: tuple[Callable[[], nn.Module], ...]
    input_factory: Callable[[int], torch.Tensor]
    mechanism: str | None = None
    label: str | None = None

    def __post_init__(self) -> None:
        factories = tuple(self.region_factories)
        if not factories:
            raise ValueError("Case needs at least one region factory")
        object.__setattr__(self, "region_factories", factories)

    @property
    def n_regions(self) -> int:
        return len(self.region_factories)


@dataclass
class _ExecutionSnapshot:
    output: torch.Tensor | None = None
    output_requires_grad: bool | None = None
    input_grad: torch.Tensor | None = None
    input_initial: torch.Tensor | None = None
    input_final: torch.Tensor | None = None
    buffers_before: dict[str, torch.Tensor] | None = None
    buffers_after: dict[str, torch.Tensor] | None = None
    python_state_before: dict[str, Any] | None = None
    python_state_after: dict[str, Any] | None = None
    rng_before: torch.Tensor | None = None
    rng_after_forward: torch.Tensor | None = None
    rng_after_backward: torch.Tensor | None = None
    error: str | None = None


@dataclass
class ParityReport:
    case_id: str
    reference_case_id: str
    seed: int
    config: dict[str, Any]
    metadata_equal: bool
    shape_equal: bool
    output: TensorComparison
    gradient: TensorComparison
    buffer: BufferComparison
    input_values: TensorComparison
    rng_before_equal: bool
    rng_after_forward_equal: bool
    rng_state_equal: bool
    module_state_equal: bool
    module_state_diff: dict[str, dict[str, str]]
    initial_state_equal: bool
    rng_digest_ordinary: str | None
    rng_digest_checkpointed: str | None
    error: str | None
    safe: bool
    violation_channels: list[str]
    metadata_only_violation: bool
    violation_score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "reference_case_id": self.reference_case_id,
            "seed": self.seed,
            "config": self.config,
            "metadata_equal": self.metadata_equal,
            "shape_equal": self.shape_equal,
            "output": self.output.to_dict(),
            "gradient": self.gradient.to_dict(),
            "buffer": self.buffer.to_dict(),
            "input_values": self.input_values.to_dict(),
            "rng_before_equal": self.rng_before_equal,
            "rng_after_forward_equal": self.rng_after_forward_equal,
            "rng_state_equal": self.rng_state_equal,
            "module_state_equal": self.module_state_equal,
            "module_state_diff": self.module_state_diff,
            "initial_state_equal": self.initial_state_equal,
            "rng_digest_ordinary": self.rng_digest_ordinary,
            "rng_digest_checkpointed": self.rng_digest_checkpointed,
            "error": self.error,
            "safe": self.safe,
            "violation_channels": list(self.violation_channels),
            "metadata_only_violation": self.metadata_only_violation,
            "violation_score": json_float(self.violation_score),
        }


def _checkpoint_call(module: nn.Module, value: torch.Tensor, config: CheckpointConfig) -> torch.Tensor:
    def call(tensor: torch.Tensor) -> torch.Tensor:
        return checkpoint(
            module,
            tensor,
            use_reentrant=config.use_reentrant,
            preserve_rng_state=config.preserve_rng_state,
        )

    if config.compile_backend is None:
        return call(value)
    compiled = torch.compile(call, backend=config.compile_backend)
    return compiled(value)


def _execute(
    case: Case,
    config: CheckpointConfig,
    seed: int,
    *,
    use_checkpoint: bool,
) -> _ExecutionSnapshot:
    n_regions = case.n_regions
    mask = config.mask_for(n_regions) if use_checkpoint else (False,) * n_regions
    snapshot = _ExecutionSnapshot()
    compiled = bool(use_checkpoint and config.compile_backend is not None and any(mask))
    try:
        torch.manual_seed(seed)
        modules = [factory() for factory in case.region_factories]
        root = nn.ModuleList(modules)
        raw_input = case.input_factory(seed)
        if not isinstance(raw_input, torch.Tensor):
            raise TypeError("input_factory must return a torch.Tensor")
        x = raw_input.detach().clone()
        if x.is_floating_point() or x.is_complex():
            x.requires_grad_(True)
        snapshot.input_initial = x.detach().clone()

        # Both runs start forward from the exact same RNG state, module buffers
        # and inputs even if a factory or input builder used the global RNG.
        torch.manual_seed(seed)
        snapshot.rng_before = rng_state()
        snapshot.buffers_before = snapshot_buffers(root)
        snapshot.python_state_before = capture_python_state(root)

        if compiled:
            torch._dynamo.reset()

        y: torch.Tensor = x
        for index, module in enumerate(modules):
            if use_checkpoint and mask[index]:
                y = _checkpoint_call(module, y, config)
            else:
                y = module(y)

        if not isinstance(y, torch.Tensor):
            raise TypeError("block output must be a torch.Tensor")
        snapshot.output = y.detach().clone()
        snapshot.output_requires_grad = bool(y.requires_grad)
        snapshot.rng_after_forward = rng_state()

        if y.requires_grad:
            generator = torch.Generator(device="cpu")
            generator.manual_seed((seed * 1000003 + 17) & 0x7FFFFFFF)
            weight_dtype = y.dtype if (y.is_floating_point() or y.is_complex()) else torch.float64
            weights = torch.randn(y.shape, generator=generator, dtype=weight_dtype, device=y.device)
            loss = (y * weights).sum()
            loss.backward()

        snapshot.rng_after_backward = rng_state()
        snapshot.input_grad = x.grad.detach().clone() if x.grad is not None else None
        snapshot.input_final = x.detach().clone()
        snapshot.buffers_after = snapshot_buffers(root)
        snapshot.python_state_after = capture_python_state(root)
    except Exception as exc:  # noqa: BLE001 - execution failures are evidence
        snapshot.error = f"{type(exc).__name__}: {exc}"
    finally:
        if compiled:
            torch._dynamo.reset()
    return snapshot


def _tensors_equal(a: torch.Tensor | None, b: torch.Tensor | None) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return bool(torch.equal(a, b))


def compare_executions(
    reference_case: Case,
    config: CheckpointConfig,
    seed: int = 0,
    *,
    candidate_case: Case | None = None,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> ParityReport:
    """Compare ordinary execution of ``reference_case`` against candidate execution.

    When ``candidate_case`` is omitted the same case is used for both sides.
    Supplying a different candidate case lets callers verify that a proposed
    repair does not silently change the reference computation.
    """
    candidate = candidate_case or reference_case
    ordinary = _execute(reference_case, config, seed, use_checkpoint=False)
    checkpointed = _execute(candidate, config, seed, use_checkpoint=True)

    if ordinary.error is not None or checkpointed.error is not None:
        error = ordinary.error or checkpointed.error
        empty = TensorComparison(close=True, max_abs_diff=0.0)
        empty_buffer = BufferComparison()
        return ParityReport(
            case_id=candidate.case_id,
            reference_case_id=reference_case.case_id,
            seed=seed,
            config=config.to_dict(candidate.n_regions),
            metadata_equal=False,
            shape_equal=False,
            output=empty,
            gradient=empty,
            buffer=empty_buffer,
            input_values=empty,
            rng_before_equal=False,
            rng_after_forward_equal=False,
            rng_state_equal=False,
            module_state_equal=False,
            module_state_diff={},
            initial_state_equal=False,
            rng_digest_ordinary=rng_digest(ordinary.rng_after_backward),
            rng_digest_checkpointed=rng_digest(checkpointed.rng_after_backward),
            error=error,
            safe=False,
            violation_channels=["error"],
            metadata_only_violation=False,
            violation_score=10.0,
        )

    output_cmp = compare_tensors(
        ordinary.output,
        checkpointed.output,
        atol=atol,
        rtol=rtol,
        label="output",
    )
    gradient_cmp = compare_tensors(
        ordinary.input_grad,
        checkpointed.input_grad,
        atol=atol,
        rtol=rtol,
        label="input_grad",
    )
    buffer_cmp = compare_buffers(
        ordinary.buffers_after or {},
        checkpointed.buffers_after or {},
        atol=atol,
        rtol=rtol,
    )
    input_cmp = compare_tensors(
        ordinary.input_final,
        checkpointed.input_final,
        atol=atol,
        rtol=rtol,
        label="input_values",
    )

    rng_before_equal = _tensors_equal(ordinary.rng_before, checkpointed.rng_before)
    rng_after_forward_equal = _tensors_equal(
        ordinary.rng_after_forward, checkpointed.rng_after_forward
    )
    rng_state_equal = _tensors_equal(
        ordinary.rng_after_backward, checkpointed.rng_after_backward
    )
    module_state_equal = (ordinary.python_state_after or {}) == (
        checkpointed.python_state_after or {}
    )
    module_state_diff = (
        {}
        if module_state_equal
        else python_state_diff(
            ordinary.python_state_after or {},
            checkpointed.python_state_after or {},
        )
    )

    initial_buffers_equal = all(
        _tensors_equal((ordinary.buffers_before or {}).get(k), (checkpointed.buffers_before or {}).get(k))
        for k in set(ordinary.buffers_before or {}) | set(checkpointed.buffers_before or {})
    ) and set(ordinary.buffers_before or {}) == set(checkpointed.buffers_before or {})
    initial_state_equal = (
        _tensors_equal(ordinary.input_initial, checkpointed.input_initial)
        and initial_buffers_equal
    )
    output_requires_grad_equal = (
        ordinary.output_requires_grad == checkpointed.output_requires_grad
    )

    metadata_equal = (
        output_cmp.metadata_equal
        and gradient_cmp.metadata_equal
        and buffer_cmp.metadata_equal
        and input_cmp.metadata_equal
        and output_requires_grad_equal
        and (ordinary.rng_after_backward is None)
        == (checkpointed.rng_after_backward is None)
    )
    shape_equal = (
        output_cmp.shape_equal
        and gradient_cmp.shape_equal
        and buffer_cmp.shape_equal
        and input_cmp.shape_equal
    )

    channels: list[str] = []
    if not initial_state_equal:
        channels.append("setup")
    if not (output_cmp.shape_equal and gradient_cmp.shape_equal and buffer_cmp.shape_equal and input_cmp.shape_equal):
        channels.append("shape")
    if not metadata_equal:
        channels.append("metadata")
    if not output_cmp.close:
        channels.append("output")
    if not gradient_cmp.close:
        channels.append("gradient")
    if not buffer_cmp.close:
        channels.append("buffer")
    if not (rng_before_equal and rng_after_forward_equal and rng_state_equal):
        channels.append("rng_state")
    if not module_state_equal:
        channels.append("module_state")
    if not input_cmp.close:
        channels.append("input_values")

    safe = not channels
    metadata_only = (not safe) and set(channels) <= {"shape", "metadata"}

    score = 0.0
    if not initial_state_equal:
        score += 10.0
    if "shape" in channels:
        score += 5.0
    if "metadata" in channels:
        score += 5.0
    for cmp in (output_cmp, gradient_cmp, input_cmp):
        if not cmp.close:
            diff = 0.0 if cmp.max_abs_diff is None else abs(cmp.max_abs_diff)
            score += 1.0 + min(10.0, diff)
    if not buffer_cmp.close:
        diff = 0.0 if buffer_cmp.max_abs_diff is None else abs(buffer_cmp.max_abs_diff)
        score += 2.0 + min(10.0, diff)
    if not rng_state_equal or not rng_after_forward_equal or not rng_before_equal:
        score += 2.0
    if not module_state_equal:
        score += 2.0

    return ParityReport(
        case_id=candidate.case_id,
        reference_case_id=reference_case.case_id,
        seed=seed,
        config=config.to_dict(candidate.n_regions),
        metadata_equal=metadata_equal,
        shape_equal=shape_equal,
        output=output_cmp,
        gradient=gradient_cmp,
        buffer=buffer_cmp,
        input_values=input_cmp,
        rng_before_equal=rng_before_equal,
        rng_after_forward_equal=rng_after_forward_equal,
        rng_state_equal=rng_state_equal,
        module_state_equal=module_state_equal,
        module_state_diff=module_state_diff,
        initial_state_equal=initial_state_equal,
        rng_digest_ordinary=rng_digest(ordinary.rng_after_backward),
        rng_digest_checkpointed=rng_digest(checkpointed.rng_after_backward),
        error=None,
        safe=safe,
        violation_channels=channels,
        metadata_only_violation=metadata_only,
        violation_score=float(score),
    )


def evaluate_case(
    case: Case,
    config: CheckpointConfig,
    seed: int = 0,
    *,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> ParityReport:
    """Evaluate one case under ``config`` against its own ordinary execution."""
    return compare_executions(case, config, seed, atol=atol, rtol=rtol)
