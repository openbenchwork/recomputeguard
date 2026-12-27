from __future__ import annotations

import pytest

from recomputeguard import Case, CheckpointConfig, localize_graph
from recomputeguard.scenarios import (
    BatchNormBlock,
    DriftBlock,
    ReadOnlyBufferBlock,
    StatelessBlock,
    builtin_case,
    make_input,
)

pytestmark = pytest.mark.live


def test_localize_graph_identifies_batchnorm_region() -> None:
    case = Case(
        "graph_bn",
        (
            lambda: StatelessBlock(),
            lambda: StatelessBlock(),
            lambda: BatchNormBlock(8),
        ),
        lambda s: make_input(s, (8, 8)),
    )
    report = localize_graph(case, CheckpointConfig(), seeds=(0, 1))
    assert not report.baseline_safe
    assert report.top1_region == 2
    assert report.top1_name == "region_2"
    scores = {item.region: item.score for item in report.region_scores}
    assert scores[2] > scores[0] == scores[1] == 0.0


def test_localize_graph_identifies_drift_region() -> None:
    case = Case(
        "graph_drift",
        (
            lambda: DriftBlock(0.25),
            lambda: StatelessBlock(),
            lambda: ReadOnlyBufferBlock(8),
        ),
        lambda s: make_input(s, (8, 8)),
    )
    report = localize_graph(case, CheckpointConfig(), seeds=(0, 1))
    assert not report.baseline_safe
    assert report.top1_region == 0
    assert "gradient" in report.baseline_channels


def test_localize_graph_safe_graph_reports_none() -> None:
    case = builtin_case("safe_graph")
    report = localize_graph(case, CheckpointConfig(), seeds=(0, 1))
    assert report.baseline_safe
    assert report.top1_region is None
    assert report.region_scores == []


def test_localize_graph_respects_partial_mask() -> None:
    case = builtin_case("graph")
    config = CheckpointConfig(region_mask=(False, False, True))
    report = localize_graph(case, config, seeds=(0,))
    assert report.top1_region == 2
    assert {item.region for item in report.region_scores} == {2}
