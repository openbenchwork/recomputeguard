from __future__ import annotations

import pytest

from recomputeguard import Case, CheckpointConfig, evaluate_case
from recomputeguard.config import CheckpointConfig as ConfigClass
from recomputeguard.scenarios import (
    BatchNormBlock,
    CounterBlock,
    DriftBlock,
    DropoutBlock,
    StatelessBlock,
    builtin_case,
    make_input,
)

pytestmark = pytest.mark.live


def _case(case_id: str, factory) -> Case:
    return Case(case_id, (factory,), lambda s: make_input(s, (8, 8)))


def test_stateless_block_safe_both_checkpoint_flavors() -> None:
    case = builtin_case("stateless")
    for reentrant in (False, True):
        report = evaluate_case(
            case, CheckpointConfig(use_reentrant=reentrant, preserve_rng_state=True), seed=0
        )
        assert report.safe
        assert report.violation_channels == []
        assert report.metadata_equal and report.shape_equal


def test_dropout_preserve_rng_state_safe() -> None:
    case = builtin_case("dropout")
    report = evaluate_case(
        case,
        CheckpointConfig(use_reentrant=False, preserve_rng_state=True),
        seed=0,
    )
    assert report.safe
    assert report.rng_state_equal


def test_dropout_without_rng_preservation_detected() -> None:
    case = builtin_case("dropout")
    report = evaluate_case(
        case,
        CheckpointConfig(use_reentrant=False, preserve_rng_state=False),
        seed=0,
    )
    assert not report.safe
    assert "gradient" in report.violation_channels
    assert "rng_state" in report.violation_channels
    assert report.shape_equal and report.metadata_equal
    assert report.output.close  # forward output is unchanged; backward is wrong


def test_batchnorm_buffer_update_detected_without_shape_change() -> None:
    case = builtin_case("batchnorm")
    report = evaluate_case(case, CheckpointConfig(), seed=0)
    assert not report.safe
    assert report.violation_channels == ["buffer"]
    assert report.shape_equal and report.metadata_equal
    assert "0.bn.num_batches_tracked" in report.buffer.mismatched
    assert report.output.close and report.gradient.close


def test_pure_python_counter_detected_via_module_state() -> None:
    case = _case("counter", lambda: CounterBlock(use_in_forward=False))
    report = evaluate_case(case, CheckpointConfig(), seed=0)
    assert not report.safe
    assert report.violation_channels == ["module_state"]
    assert report.module_state_diff["0.calls"]["ordinary"] == "1"
    assert report.module_state_diff["0.calls"]["checkpointed"] == "2"
    assert report.output.close and report.gradient.close and report.buffer.close


def test_drift_detected_via_gradient_not_metadata() -> None:
    case = _case("drift", lambda: DriftBlock(0.2))
    report = evaluate_case(case, CheckpointConfig(), seed=0)
    assert not report.safe
    assert report.violation_channels == ["gradient"]
    assert report.metadata_equal and report.shape_equal
    assert not report.metadata_only_violation
    assert report.output.close and report.buffer.close and report.rng_state_equal


def test_compiled_aot_eager_safe_for_dropout_rng() -> None:
    case = builtin_case("dropout")
    report = evaluate_case(
        case,
        CheckpointConfig(
            use_reentrant=False,
            preserve_rng_state=True,
            compile_backend="aot_eager",
        ),
        seed=0,
    )
    assert report.safe
    assert report.rng_state_equal


def test_compiled_eager_rng_divergence_detected() -> None:
    case = builtin_case("dropout")
    report = evaluate_case(
        case,
        CheckpointConfig(
            use_reentrant=False,
            preserve_rng_state=True,
            compile_backend="eager",
        ),
        seed=0,
    )
    assert not report.safe
    assert "gradient" in report.violation_channels
    assert report.shape_equal and report.metadata_equal


def test_config_validation_and_roundtrip() -> None:
    config = ConfigClass(
        use_reentrant=True,
        preserve_rng_state=False,
        compile_backend="eager",
        region_mask=(True, False),
    )
    assert config.mask_for(2) == (True, False)
    with pytest.raises(ValueError):
        config.mask_for(3)
    restored = ConfigClass.from_dict(config.to_dict(2))
    assert restored == config
    with pytest.raises(TypeError):
        ConfigClass(compile_backend=123)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        Case("empty", (), lambda s: make_input(s))


def test_configured_region_lists_reject_empty_graph() -> None:
    case = _case("stateless", lambda: StatelessBlock())
    assert case.n_regions == 1
    with pytest.raises(ValueError):
        evaluate_case(case, CheckpointConfig(region_mask=()), seed=0)


def test_candidate_case_reference_change_detected() -> None:
    reference = builtin_case("dropout")
    changed = Case(
        "changed",
        (lambda: DropoutBlock(p=0.0),),
        lambda s: make_input(s, (12, 16)),
    )
    from recomputeguard import compare_executions

    report = compare_executions(
        reference,
        CheckpointConfig(preserve_rng_state=True),
        seed=0,
        candidate_case=changed,
    )
    assert not report.safe
    assert "output" in report.violation_channels
    assert "metadata" not in report.violation_channels


def test_batchnorm_reentrant_variant_also_fails_buffers() -> None:
    case = _case("bn_reentrant", lambda: BatchNormBlock(8))
    report = evaluate_case(
        case, CheckpointConfig(use_reentrant=True), seed=1
    )
    assert not report.safe
    assert "buffer" in report.violation_channels
