from __future__ import annotations

import pytest
import torch

from experiments import upstream

pytestmark = [pytest.mark.live, pytest.mark.upstream]


@pytest.fixture(scope="module")
def repro() -> dict:
    assert torch.__version__ == "2.14.0+cpu"
    return upstream.reproduce_199251(seeds=(0, 1, 2))


def test_199251_compile_eager_mask_mismatch_exceeds_threshold(repro: dict) -> None:
    for seed in ("0", "1", "2"):
        assert repro["per_seed"][seed]["compile_eager"] >= 0.35
    assert repro["min_compile_eager_mismatch"] >= 0.35


def test_199251_reference_execution_near_zero_mismatch(repro: dict) -> None:
    for seed in ("0", "1", "2"):
        assert repro["per_seed"][seed]["eager"] <= 0.0001
        assert repro["per_seed"][seed]["aot_eager"] <= 0.0001
    assert repro["reference_max_mismatch"] <= 0.0001
