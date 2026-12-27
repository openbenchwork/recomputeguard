"""Value-level comparison helpers used by the parity engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

DEFAULT_ATOL = 1e-9
DEFAULT_RTOL = 1e-7


def json_float(value: float | None) -> float | None:
    """Convert a float to a JSON-finite value (None for NaN/inf)."""
    if value is None:
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return float(value)


@dataclass
class TensorComparison:
    present: bool = True
    shape_equal: bool = True
    metadata_equal: bool = True
    close: bool = True
    max_abs_diff: float | None = 0.0
    nonfinite: bool = False
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "present": self.present,
            "shape_equal": self.shape_equal,
            "metadata_equal": self.metadata_equal,
            "close": self.close,
            "max_abs_diff": json_float(self.max_abs_diff),
            "nonfinite": self.nonfinite,
            "detail": self.detail,
        }


@dataclass
class BufferComparison:
    names_equal: bool = True
    shape_equal: bool = True
    metadata_equal: bool = True
    close: bool = True
    max_abs_diff: float | None = 0.0
    mismatched: list[str] = field(default_factory=list)
    details: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "names_equal": self.names_equal,
            "shape_equal": self.shape_equal,
            "metadata_equal": self.metadata_equal,
            "close": self.close,
            "max_abs_diff": json_float(self.max_abs_diff),
            "mismatched": list(self.mismatched),
            "details": dict(self.details),
        }


def _tensor_diff(a: torch.Tensor, b: torch.Tensor) -> float | None:
    if a.numel() == 0:
        return 0.0
    if a.is_complex() or b.is_complex():
        delta = (a - b).abs()
    elif a.dtype == torch.bool or b.dtype == torch.bool:
        delta = (a.to(torch.float64) - b.to(torch.float64)).abs()
    else:
        try:
            delta = (a.to(torch.float64) - b.to(torch.float64)).abs()
        except (RuntimeError, TypeError, ValueError):
            return None
    if delta.numel() == 0:
        return 0.0
    value = delta.max().item()
    return json_float(float(value))


def compare_tensors(
    a: torch.Tensor | None,
    b: torch.Tensor | None,
    *,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
    label: str = "tensor",
    compare_requires_grad: bool = False,
    compare_values: bool = True,
) -> TensorComparison:
    """Compare two optional tensors for metadata, shape and numeric parity."""
    if a is None and b is None:
        return TensorComparison(
            present=False,
            shape_equal=True,
            metadata_equal=True,
            close=True,
            max_abs_diff=0.0,
            detail=f"{label}: both absent",
        )
    if a is None or b is None:
        which = "ordinary" if a is None else "checkpointed"
        return TensorComparison(
            present=False,
            shape_equal=False,
            metadata_equal=False,
            close=False,
            max_abs_diff=None,
            detail=f"{label}: missing in {which} execution",
        )

    shape_equal = tuple(a.shape) == tuple(b.shape)
    metadata_bits: list[str] = []
    if not shape_equal:
        metadata_bits.append(f"shape {tuple(a.shape)} != {tuple(b.shape)}")
    if a.dtype != b.dtype:
        metadata_bits.append(f"dtype {a.dtype} != {b.dtype}")
    if a.device != b.device:
        metadata_bits.append(f"device {a.device} != {b.device}")
    if compare_requires_grad and a.requires_grad != b.requires_grad:
        metadata_bits.append(
            f"requires_grad {a.requires_grad} != {b.requires_grad}"
        )
    metadata_equal = not metadata_bits

    max_diff: float | None = None
    nonfinite = False
    close = False
    detail = ""

    if shape_equal:
        if a.is_floating_point() or a.is_complex() or b.is_floating_point() or b.is_complex():
            finite_a = bool(torch.isfinite(a).all().item()) if a.numel() else True
            finite_b = bool(torch.isfinite(b).all().item()) if b.numel() else True
            nonfinite = not (finite_a and finite_b)
        max_diff = _tensor_diff(a, b)
        if compare_values and metadata_equal:
            if a.dtype == torch.bool or not (a.is_floating_point() or a.is_complex()):
                close = bool(torch.equal(a, b))
            else:
                if nonfinite:
                    # Non-finite values are never treated as silently safe,
                    # even if both sides happen to contain the same NaN.
                    close = False
                else:
                    try:
                        close = bool(
                            torch.allclose(
                                a, b, atol=atol, rtol=rtol, equal_nan=False
                            )
                        )
                    except RuntimeError:
                        close = False
        elif compare_values and not metadata_equal:
            close = False
        else:
            close = metadata_equal
    else:
        close = False

    if metadata_bits:
        detail = f"{label}: " + "; ".join(metadata_bits)
    if nonfinite:
        detail = (detail + "; " if detail else f"{label}: ") + "non-finite values present"
    if not close and max_diff is not None and not metadata_bits and not nonfinite:
        detail = f"{label}: max_abs_diff={max_diff:.6g} exceeds atol={atol:g}, rtol={rtol:g}"

    return TensorComparison(
        present=True,
        shape_equal=shape_equal,
        metadata_equal=metadata_equal,
        close=close,
        max_abs_diff=max_diff,
        nonfinite=nonfinite,
        detail=detail,
    )


def compare_buffers(
    ordinary: dict[str, torch.Tensor],
    checkpointed: dict[str, torch.Tensor],
    *,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> BufferComparison:
    """Compare registered buffer snapshots, using exact equality for ints/bools."""
    ordinary_names = set(ordinary)
    checkpointed_names = set(checkpointed)
    names_equal = ordinary_names == checkpointed_names
    all_names = sorted(ordinary_names | checkpointed_names)
    shape_equal = True
    metadata_equal = names_equal
    close = names_equal
    mismatched: list[str] = []
    details: dict[str, str] = {}
    max_diff: float | None = 0.0

    for name in all_names:
        if name not in ordinary or name not in checkpointed:
            side = "ordinary" if name not in ordinary else "checkpointed"
            shape_equal = False
            metadata_equal = False
            close = False
            mismatched.append(name)
            details[name] = f"buffer missing in {side} execution"
            max_diff = None
            continue
        a = ordinary[name]
        b = checkpointed[name]
        comparison = compare_tensors(
            a, b, atol=atol, rtol=rtol, label=f"buffer {name}"
        )
        if not comparison.shape_equal:
            shape_equal = False
        if not comparison.metadata_equal:
            metadata_equal = False
        if not comparison.close:
            close = False
            mismatched.append(name)
            details[name] = comparison.detail or "buffer differs"
        if comparison.max_abs_diff is not None:
            if max_diff is None:
                max_diff = comparison.max_abs_diff
            else:
                max_diff = max(max_diff, comparison.max_abs_diff)
        elif not comparison.shape_equal:
            max_diff = None

    return BufferComparison(
        names_equal=names_equal,
        shape_equal=shape_equal,
        metadata_equal=metadata_equal,
        close=close,
        max_abs_diff=max_diff,
        mismatched=mismatched,
        details=details,
    )
