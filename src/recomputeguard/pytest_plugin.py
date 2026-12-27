"""Pytest integration for training-library CI.

A ``recomputeguard_check`` fixture is exposed to test suites that install the
package.  It compares ordinary and checkpointed execution and fails with the
diagnostic channels when parity is violated.
"""

from __future__ import annotations

from typing import Any

import pytest

from .compare import DEFAULT_ATOL, DEFAULT_RTOL
from .config import CheckpointConfig
from .engine import Case, ParityReport, evaluate_case


def assert_recompute_safe(
    case: Case,
    config: CheckpointConfig,
    seed: int = 0,
    *,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> ParityReport:
    report = evaluate_case(case, config, seed, atol=atol, rtol=rtol)
    assert report.safe, (
        f"checkpointing changed execution for {case.case_id} (seed {seed}): "
        f"channels={report.violation_channels}; report={report.to_dict()}"
    )
    return report


@pytest.fixture
def recomputeguard_check() -> Any:
    def check(
        case: Case,
        config: CheckpointConfig,
        seed: int = 0,
        *,
        atol: float = DEFAULT_ATOL,
        rtol: float = DEFAULT_RTOL,
    ) -> ParityReport:
        return assert_recompute_safe(case, config, seed, atol=atol, rtol=rtol)

    return check
