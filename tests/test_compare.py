from __future__ import annotations

import math

import pytest
import torch

from recomputeguard.compare import (
    compare_buffers,
    compare_tensors,
    json_float,
)


def test_compare_tensors_allclose_within_tolerance() -> None:
    a = torch.tensor([1.0, 2.0, 3.0], dtype=torch.float64)
    b = a + 1e-11
    out = compare_tensors(a, b, atol=1e-9, rtol=1e-7)
    assert out.close
    assert out.shape_equal and out.metadata_equal
    assert out.max_abs_diff is not None and out.max_abs_diff < 1e-9


def test_compare_tensors_exceed_tolerance_reports_diff() -> None:
    a = torch.tensor([1.0, 2.0], dtype=torch.float64)
    b = torch.tensor([1.0, 2.00001], dtype=torch.float64)
    out = compare_tensors(a, b, atol=1e-9, rtol=1e-7)
    assert not out.close
    assert out.shape_equal
    assert out.max_abs_diff == pytest.approx(1e-5, abs=1e-12)


def test_compare_integer_tensors_require_exact_equality() -> None:
    a = torch.tensor([1, 2], dtype=torch.long)
    b = torch.tensor([1, 3], dtype=torch.long)
    out = compare_tensors(a, b, atol=1e-9, rtol=1e-7)
    assert not out.close
    assert out.max_abs_diff == 1.0


def test_compare_tensors_shape_mismatch_is_metadata_violation() -> None:
    a = torch.zeros(2, 3, dtype=torch.float64)
    b = torch.zeros(3, 2, dtype=torch.float64)
    out = compare_tensors(a, b)
    assert not out.close
    assert not out.shape_equal
    assert not out.metadata_equal


def test_compare_tensors_missing_gradient_is_not_safe() -> None:
    a = torch.ones(2, dtype=torch.float64)
    out = compare_tensors(a, None, label="input_grad")
    assert not out.close
    assert not out.present
    assert "missing" in out.detail


def test_compare_tensors_nonfinite_values_never_close() -> None:
    a = torch.tensor([float("nan")], dtype=torch.float64)
    b = torch.tensor([float("nan")], dtype=torch.float64)
    out = compare_tensors(a, b)
    assert not out.close
    assert out.nonfinite


def test_compare_buffers_reports_exact_mismatched_names() -> None:
    ordinary = {"bn.running_mean": torch.zeros(2, dtype=torch.float64)}
    checkpointed = {
        "bn.running_mean": torch.tensor([0.5, 0.0], dtype=torch.float64),
    }
    out = compare_buffers(ordinary, checkpointed, atol=1e-9, rtol=1e-7)
    assert not out.close
    assert out.mismatched == ["bn.running_mean"]
    assert out.max_abs_diff == 0.5


def test_compare_buffers_missing_buffer_is_flagged() -> None:
    out = compare_buffers({}, {"samples": torch.zeros((), dtype=torch.long)})
    assert not out.names_equal
    assert not out.close
    assert out.mismatched == ["samples"]


def test_json_float_sanitizes_nonfinite() -> None:
    assert json_float(float("nan")) is None
    assert json_float(float("inf")) is None
    assert json_float(1.25) == 1.25
    assert math.isclose(json_float(0.0), 0.0)
