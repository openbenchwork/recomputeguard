from __future__ import annotations

import pytest

from recomputeguard import (
    Case,
    CheckpointConfig,
    search_repairs,
    verify_alternative,
)
from recomputeguard.scenarios import (
    BatchNormBlock,
    DropoutBlock,
    StatelessBlock,
    builtin_case,
    make_input,
)

pytestmark = pytest.mark.live


def test_search_repairs_finds_preserve_rng_state() -> None:
    case = builtin_case("dropout")
    failing = CheckpointConfig(preserve_rng_state=False)
    report = search_repairs(
        case, failing, seed=3, verify_seeds=(101, 102, 103, 104, 105)
    )
    assert report.failure_detected
    assert report.verified
    assert report.recommended_strategy == "preserve_rng_state"
    assert report.recommended is not None
    assert report.recommended["preserve_rng_state"] is True
    assert report.verification is not None
    assert report.verification.seeds == [101, 102, 103, 104, 105]
    assert report.verification.forward_gradient_buffer_parity


def test_search_repairs_excludes_stateful_region() -> None:
    case = Case(
        "two_region",
        (
            lambda: StatelessBlock(),
            lambda: BatchNormBlock(8),
            lambda: StatelessBlock(),
        ),
        lambda s: make_input(s, (8, 8)),
    )
    failing = CheckpointConfig()
    report = search_repairs(
        case, failing, seed=4, verify_seeds=(201, 202, 203, 204, 205)
    )
    assert report.failure_detected
    assert report.verified
    assert report.recommended_strategy == "exclude_region_1"
    assert report.recommended is not None
    assert report.recommended["effective_region_mask"] == [True, False, True]
    # Earlier candidate: switching reentrancy does not fix the buffer update.
    assert any(item.strategy == "switch_to_reentrant" for item in report.rejected)


def test_search_repairs_returns_unverified_when_initial_config_safe() -> None:
    case = builtin_case("stateless")
    report = search_repairs(
        case, CheckpointConfig(), seed=0, verify_seeds=(301, 302, 303, 304, 305)
    )
    assert not report.failure_detected
    assert not report.verified
    assert report.recommended is None


def test_search_repairs_requires_five_fresh_seeds() -> None:
    case = builtin_case("dropout")
    with pytest.raises(ValueError):
        search_repairs(
            case,
            CheckpointConfig(preserve_rng_state=False),
            seed=0,
            verify_seeds=(1, 2, 3, 4),
        )
    with pytest.raises(ValueError):
        search_repairs(
            case,
            CheckpointConfig(preserve_rng_state=False),
            seed=10,
            verify_seeds=(10, 2, 3, 4, 5),
        )


def test_reference_changing_candidate_is_rejected() -> None:
    reference = builtin_case("dropout")
    candidate = Case(
        "dropout_disabled",
        (lambda: DropoutBlock(p=0.0),),
        lambda s: make_input(s, (12, 16)),
    )
    verification = verify_alternative(
        reference,
        CheckpointConfig(preserve_rng_state=True),
        seeds=(401, 402, 403, 404, 405),
        candidate_case=candidate,
    )
    assert not verification.passed
    assert not verification.forward_gradient_buffer_parity
    assert "output" in verification.failed_channels


def test_verify_alternative_rejects_failing_checkpoint_config() -> None:
    case = builtin_case("dropout")
    verification = verify_alternative(
        case,
        CheckpointConfig(preserve_rng_state=False),
        seeds=(501, 502, 503, 504, 505),
    )
    assert not verification.passed
    assert not verification.forward_gradient_buffer_parity
    assert verification.failed_seeds == [501, 502, 503, 504, 505]
    assert "gradient" in verification.failed_channels
