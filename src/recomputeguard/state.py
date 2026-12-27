"""Snapshots of RNG, registered buffers and mutable Python module state."""

from __future__ import annotations

import hashlib
from typing import Any

import torch
from torch import nn

# Attributes that every torch.nn.Module carries internally.  They are not
# user-visible mutable state and must not cause false alarms.
_TORCH_INTERNAL_ATTRS = frozenset(
    {
        "_parameters",
        "_buffers",
        "_modules",
        "_non_persistent_buffers_set",
        "_backward_pre_hooks",
        "_backward_hooks",
        "_is_full_backward_hook",
        "_forward_hooks",
        "_forward_hooks_with_kwargs",
        "_forward_hooks_always_called",
        "_forward_pre_hooks",
        "_forward_pre_hooks_with_kwargs",
        "_state_dict_hooks",
        "_state_dict_pre_hooks",
        "_load_state_dict_pre_hooks",
        "_load_state_dict_post_hooks",
        "_compiled_call_impl",
        "_version",
    }
)

_UNSUPPORTED = object()


def rng_state() -> torch.Tensor:
    """Return a snapshot of the default CPU RNG state."""
    return torch.get_rng_state().clone()


def rng_digest(state: torch.Tensor | None) -> str | None:
    if state is None:
        return None
    return hashlib.sha256(bytes(state.tolist())).hexdigest()


def snapshot_buffers(module: nn.Module) -> dict[str, torch.Tensor]:
    """Clone every registered buffer of ``module``, including descendants."""
    return {name: buf.detach().clone() for name, buf in module.named_buffers()}


def _snapshot_value(value: Any) -> Any:
    if value is None or isinstance(value, (bool, int, str, bytes)):
        return value
    if isinstance(value, float):
        # NaN is not equal to itself; store a tagged representation so that
        # two matching NaN states compare equal.
        if value != value:
            return ("__nan__",)
        return value
    if isinstance(value, (list, tuple)):
        items = [_snapshot_value(item) for item in value]
        if any(item is _UNSUPPORTED for item in items):
            return _UNSUPPORTED
        return tuple(items) if isinstance(value, tuple) else items
    if isinstance(value, (set, frozenset)):
        items = [_snapshot_value(item) for item in value]
        if any(item is _UNSUPPORTED for item in items):
            return _UNSUPPORTED
        try:
            ordered = sorted(items, key=repr)
        except TypeError:
            return _UNSUPPORTED
        return ("__set__", tuple(ordered))
    if isinstance(value, dict):
        out: dict[Any, Any] = {}
        for key, item in value.items():
            snapped_key = _snapshot_value(key)
            snapped_item = _snapshot_value(item)
            if snapped_key is _UNSUPPORTED or snapped_item is _UNSUPPORTED:
                return _UNSUPPORTED
            out[snapped_key] = snapped_item
        return out
    # Tensors, parameters, modules, callables, dtypes, devices and arbitrary
    # objects are handled elsewhere or intentionally not part of this snapshot.
    return _UNSUPPORTED


def capture_python_state(module: nn.Module) -> dict[str, Any]:
    """Capture mutable Python attributes of a module tree.

    Registered tensor state is compared separately through named buffers.  This
    snapshot targets Python-side counters, lists, dictionaries and flags that a
    checkpoint recomputation may mutate as an execution side effect.
    """
    captured: dict[str, Any] = {}
    for module_name, submodule in module.named_modules():
        prefix = f"{module_name}." if module_name else ""
        for key, value in vars(submodule).items():
            if key in _TORCH_INTERNAL_ATTRS:
                continue
            if isinstance(value, (nn.Module, torch.Tensor, nn.Parameter)):
                continue
            if callable(value):
                continue
            snapped = _snapshot_value(value)
            if snapped is _UNSUPPORTED:
                continue
            captured[f"{prefix}{key}"] = snapped
    return captured


def python_state_diff(
    ordinary: dict[str, Any], checkpointed: dict[str, Any]
) -> dict[str, dict[str, str]]:
    """Return a JSON-safe description of differing snapshot entries."""
    diff: dict[str, dict[str, str]] = {}
    for key in sorted(set(ordinary) | set(checkpointed)):
        left = ordinary.get(key, "<missing>")
        right = checkpointed.get(key, "<missing>")
        if left != right:
            diff[key] = {
                "ordinary": repr(left)[:160],
                "checkpointed": repr(right)[:160],
            }
    return diff
