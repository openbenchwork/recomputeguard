"""Checkpoint-region localization by ablation in synthetic execution graphs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .compare import DEFAULT_ATOL, DEFAULT_RTOL
from .config import CheckpointConfig
from .engine import Case, compare_executions


@dataclass
class RegionScore:
    region: int
    name: str
    solo_failed_seeds: list[int]
    leave_one_out_safe_seeds: list[int]
    max_violation_score: float
    solo_channels: list[str]
    score: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "region": self.region,
            "name": self.name,
            "solo_failed_seeds": self.solo_failed_seeds,
            "leave_one_out_safe_seeds": self.leave_one_out_safe_seeds,
            "max_violation_score": self.max_violation_score,
            "solo_channels": self.solo_channels,
            "score": self.score,
        }


@dataclass
class LocalizationReport:
    case_id: str
    seeds: list[int]
    baseline_safe: bool
    baseline_channels: list[str]
    baseline_failed_seeds: list[int]
    top1_region: int | None
    top1_name: str | None
    region_scores: list[RegionScore]

    def to_dict(self) -> dict[str, Any]:
        return {
            "case_id": self.case_id,
            "seeds": list(self.seeds),
            "baseline_safe": self.baseline_safe,
            "baseline_channels": list(self.baseline_channels),
            "baseline_failed_seeds": self.baseline_failed_seeds,
            "top1_region": self.top1_region,
            "top1_name": self.top1_name,
            "region_scores": [item.to_dict() for item in self.region_scores],
        }


def localize_graph(
    case: Case,
    config: CheckpointConfig,
    seeds: tuple[int, ...] | list[int] = (0, 1),
    *,
    atol: float = DEFAULT_ATOL,
    rtol: float = DEFAULT_RTOL,
) -> LocalizationReport:
    """Locate the checkpoint region responsible for a parity failure.

    The method is black-box and label-free: it measures baseline parity, then
    checkpoints each enabled region alone (solo ablation) and removes each
    enabled region from the configuration (leave-one-out).  A region that fails
    on its own and whose removal restores parity receives the highest score.
    """
    seed_list = [int(seed) for seed in seeds]
    if not seed_list:
        raise ValueError("localize_graph needs at least one seed")
    n_regions = case.n_regions
    baseline_mask = config.mask_for(n_regions)

    baseline_reports = [
        compare_executions(case, config, seed, atol=atol, rtol=rtol)
        for seed in seed_list
    ]
    baseline_failed = [rep.seed for rep in baseline_reports if not rep.safe]
    baseline_channels: list[str] = []
    for rep in baseline_reports:
        for channel in rep.violation_channels:
            if channel not in baseline_channels:
                baseline_channels.append(channel)
    baseline_safe = not baseline_failed

    enabled = [index for index, flag in enumerate(baseline_mask) if flag]
    scores: list[RegionScore] = []
    if baseline_safe:
        return LocalizationReport(
            case_id=case.case_id,
            seeds=seed_list,
            baseline_safe=True,
            baseline_channels=baseline_channels,
            baseline_failed_seeds=baseline_failed,
            top1_region=None,
            top1_name=None,
            region_scores=[],
        )
    if enabled:
        for index in enabled:
            solo_mask = tuple(j == index for j in range(n_regions))
            leave_mask = tuple(
                baseline_mask[j] and j != index for j in range(n_regions)
            )
            solo_failed: list[int] = []
            solo_channels: list[str] = []
            max_violation = 0.0
            for seed in seed_list:
                rep = compare_executions(
                    case,
                    config.with_mask(solo_mask),
                    seed,
                    atol=atol,
                    rtol=rtol,
                )
                if not rep.safe:
                    solo_failed.append(seed)
                    max_violation = max(max_violation, float(rep.violation_score))
                    for channel in rep.violation_channels:
                        if channel not in solo_channels:
                            solo_channels.append(channel)
            leave_safe: list[int] = []
            for seed in seed_list:
                rep = compare_executions(
                    case,
                    config.with_mask(leave_mask),
                    seed,
                    atol=atol,
                    rtol=rtol,
                )
                if rep.safe:
                    leave_safe.append(seed)
            score = (
                100.0 * len(solo_failed)
                + 10.0 * len(leave_safe)
                + max_violation
            )
            scores.append(
                RegionScore(
                    region=index,
                    name=f"region_{index}",
                    solo_failed_seeds=solo_failed,
                    leave_one_out_safe_seeds=leave_safe,
                    max_violation_score=max_violation,
                    solo_channels=solo_channels,
                    score=score,
                )
            )
    scores.sort(key=lambda item: (-item.score, item.region))
    if baseline_safe or not scores:
        top1 = None
    else:
        top1 = scores[0].region
    return LocalizationReport(
        case_id=case.case_id,
        seeds=seed_list,
        baseline_safe=baseline_safe,
        baseline_channels=baseline_channels,
        baseline_failed_seeds=baseline_failed,
        top1_region=top1,
        top1_name=f"region_{top1}" if top1 is not None else None,
        region_scores=scores,
    )
