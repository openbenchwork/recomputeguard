"""Bounded alternative search and fresh-seed verification."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .compare import DEFAULT_ATOL, DEFAULT_RTOL
from .config import CheckpointConfig
from .engine import Case, compare_executions


@dataclass
class VerificationReport:
    case_id: str
    alternative: dict[str, Any]
    seeds: list[int]
    passed: bool
    forward_gradient_buffer_parity: bool
    failed_seeds: list[int]
    failed_channels: list[str]
    reports: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "alternative": self.alternative,
            "seeds": self.seeds,
            "passed": self.passed,
            "forward_gradient_buffer_parity": self.forward_gradient_buffer_parity,
            "failed_seeds": self.failed_seeds,
            "failed_channels": self.failed_channels,
            "reports": self.reports,
        }


def verify_alternative(
    reference_case: Case,
    alternative: CheckpointConfig,
    seeds: tuple[int, ...] | list[int],
    *,
    candidate_case: Case | None = None,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> VerificationReport:
    """Verify a proposed alternative against the executable ordinary reference.

    Every seed builds fresh modules and inputs, runs the ordinary reference, and
    compares the alternative execution's forward output, input gradient,
    registered buffers (and RNG/Python state) against that reference.
    """
    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("verify_alternative needs at least one fresh seed")
    reports: list[dict[str, Any]] = []
    failed_seeds: list[int] = []
    failed_channels: list[str] = []
    fgb_parity = True
    for seed in seed_list:
        report = compare_executions(
            reference_case,
            alternative,
            seed,
            candidate_case=candidate_case,
            atol=atol,
            rtol=rtol,
        )
        reports.append(report.to_dict())
        if not (report.output.close and report.gradient.close and report.buffer.close):
            fgb_parity = False
        if not report.safe:
            failed_seeds.append(seed)
            for channel in report.violation_channels:
                if channel not in failed_channels:
                    failed_channels.append(channel)
    passed = not failed_seeds and fgb_parity
    return VerificationReport(
        case_id=(candidate_case or reference_case).case_id,
        alternative=alternative.to_dict((candidate_case or reference_case).n_regions),
        seeds=seed_list,
        passed=passed,
        forward_gradient_buffer_parity=fgb_parity,
        failed_seeds=failed_seeds,
        failed_channels=failed_channels,
        reports=reports,
    )


@dataclass
class RejectedCandidate:
    strategy: str
    alternative: dict[str, Any]
    failed_seeds: list[int]
    failed_channels: list[str]
    stage: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "alternative": self.alternative,
            "failed_seeds": self.failed_seeds,
            "failed_channels": self.failed_channels,
            "stage": self.stage,
        }


@dataclass
class RepairReport:
    case_id: str
    seed: int
    failing_config: dict[str, Any]
    failure_detected: bool
    failure_channels: list[str]
    verify_seeds: list[int]
    recommended: dict[str, Any] | None
    recommended_config: CheckpointConfig | None
    recommended_strategy: str | None
    verification: VerificationReport | None
    verified: bool
    candidates_tested: int
    rejected: list[RejectedCandidate]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "seed": self.seed,
            "failing_config": self.failing_config,
            "failure_detected": self.failure_detected,
            "failure_channels": self.failure_channels,
            "verify_seeds": self.verify_seeds,
            "recommended": self.recommended,
            "recommended_strategy": self.recommended_strategy,
            "verification": self.verification.to_dict() if self.verification else None,
            "verified": self.verified,
            "candidates_tested": self.candidates_tested,
            "rejected": [item.to_dict() for item in self.rejected],
        }


def _candidate_configs(
    failing_config: CheckpointConfig, n_regions: int, max_candidates: int
) -> list[tuple[str, CheckpointConfig]]:
    base = failing_config
    base_mask = base.mask_for(n_regions)
    candidates: list[tuple[str, CheckpointConfig]] = []
    seen: set[str] = set()

    def add(strategy: str, config: CheckpointConfig) -> None:
        key = repr(sorted(config.to_dict(n_regions).items()))
        if key in seen:
            return
        seen.add(key)
        candidates.append((strategy, config))

    # Configuration repairs that keep every region checkpointed.
    if base.compile_backend is not None:
        add("compile_to_eager", base.with_(compile_backend=None))
        for backend in ("aot_eager", "eager"):
            if backend != base.compile_backend:
                add(f"compile_to_{backend}", base.with_(compile_backend=backend))
    if not base.preserve_rng_state:
        add("preserve_rng_state", base.with_(preserve_rng_state=True))
    add(
        "switch_to_reentrant" if not base.use_reentrant else "switch_to_non_reentrant",
        base.with_(use_reentrant=not base.use_reentrant),
    )
    if not base.preserve_rng_state:
        add(
            "preserve_rng_state_and_toggle_reentrant",
            base.with_(
                preserve_rng_state=True,
                use_reentrant=not base.use_reentrant,
            ),
        )
    # Selective-boundary repairs: keep checkpointing everywhere except one region.
    for index in range(n_regions):
        if not base_mask[index]:
            continue
        new_mask = list(base_mask)
        new_mask[index] = False
        strategy = (
            f"exclude_region_{index}" if any(new_mask) else "disable_checkpointing"
        )
        add(strategy, base.with_mask(tuple(new_mask)))
    if len(candidates) > max_candidates:
        return candidates[:max_candidates]
    return candidates


def _fresh_verify_seeds(seed: int, count: int = 5) -> list[int]:
    offsets = (101, 211, 307, 401, 503, 601, 701)
    return [seed + offsets[index % len(offsets)] for index in range(count)]


def search_repairs(
    case: Case,
    failing_config: CheckpointConfig,
    *,
    seed: int = 0,
    verify_seeds: tuple[int, ...] | list[int] | None = None,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
    max_candidates: int = 24,
) -> RepairReport:
    """Detect a failure and search bounded alternatives, verifying over fresh seeds."""
    fresh_seeds = (
        list(verify_seeds) if verify_seeds is not None else _fresh_verify_seeds(seed)
    )
    if len(fresh_seeds) != 5:
        raise ValueError("repair verification requires exactly five fresh seeds")
    if seed in fresh_seeds:
        raise ValueError("verification seeds must be fresh (different from failure seed)")

    failure = compare_executions(case, failing_config, seed, atol=atol, rtol=rtol)
    failure_detected = not failure.safe
    rejected: list[RejectedCandidate] = []
    tested = 0
    if not failure_detected:
        return RepairReport(
            case_id=case.case_id,
            seed=seed,
            failing_config=failing_config.to_dict(case.n_regions),
            failure_detected=False,
            failure_channels=[],
            verify_seeds=fresh_seeds,
            recommended=None,
            recommended_config=None,
            recommended_strategy=None,
            verification=None,
            verified=False,
            candidates_tested=0,
            rejected=[],
        )

    for strategy, candidate in _candidate_configs(
        failing_config, case.n_regions, max_candidates
    ):
        tested += 1
        # Cheap discovery check at the failure seed first.
        discovery = compare_executions(case, candidate, seed, atol=atol, rtol=rtol)
        if not discovery.safe:
            rejected.append(
                RejectedCandidate(
                    strategy=strategy,
                    alternative=candidate.to_dict(case.n_regions),
                    failed_seeds=[seed],
                    failed_channels=list(discovery.violation_channels),
                    stage="failure_seed",
                )
            )
            continue
        verification = verify_alternative(
            case, candidate, fresh_seeds, atol=atol, rtol=rtol
        )
        if verification.passed:
            return RepairReport(
                case_id=case.case_id,
                seed=seed,
                failing_config=failing_config.to_dict(case.n_regions),
                failure_detected=True,
                failure_channels=list(failure.violation_channels),
                verify_seeds=fresh_seeds,
                recommended=candidate.to_dict(case.n_regions),
                recommended_config=candidate,
                recommended_strategy=strategy,
                verification=verification,
                verified=True,
                candidates_tested=tested,
                rejected=rejected,
            )
        rejected.append(
            RejectedCandidate(
                strategy=strategy,
                alternative=candidate.to_dict(case.n_regions),
                failed_seeds=list(verification.failed_seeds),
                failed_channels=list(verification.failed_channels),
                stage="fresh_seed_verification",
            )
        )

    return RepairReport(
        case_id=case.case_id,
        seed=seed,
        failing_config=failing_config.to_dict(case.n_regions),
        failure_detected=True,
        failure_channels=list(failure.violation_channels),
        verify_seeds=fresh_seeds,
        recommended=None,
        recommended_config=None,
        recommended_strategy=None,
        verification=None,
        verified=False,
        candidates_tested=tested,
        rejected=rejected,
    )
