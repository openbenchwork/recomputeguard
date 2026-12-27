"""Regenerate RecomputeGuard acceptance evidence from real PyTorch runs.

Usage:
    .runtime/venv/bin/python experiments/run_acceptance.py [--only s1,s2,s3,s4,s5]

Each report is written atomically to reports/*.json.  Outputs contain no
timestamps or timing values, so clean runs are byte-for-byte deterministic.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import cases, upstream  # noqa: E402
from recomputeguard import (  # noqa: E402
    DEFAULT_ATOL,
    DEFAULT_RTOL,
    Case,
    CheckpointConfig,
    evaluate_case,
    localize_graph,
    search_repairs,
    verify_alternative,
)
from recomputeguard.scenarios import DropoutBlock, builtin_case, make_input  # noqa: E402

REPORTS = Path(os.environ.get("RECOMPUTEGUARD_REPORTS_DIR", ROOT / "reports"))
REPORTS.mkdir(parents=True, exist_ok=True)

PRIMARY_TORCH_PIN = "2.14.0+cpu"
SECONDARY_TORCH_PIN = "2.3.1+cpu"


def _write_json(name: str, payload: dict[str, Any]) -> None:
    target = REPORTS / name
    temp = REPORTS / f".{name}.tmp"
    temp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(target)


def _second_python() -> Path:
    override = os.environ.get("RECOMPUTEGUARD_SECOND_PYTHON")
    if override:
        return Path(override)
    return ROOT / ".runtime" / "venv-96136" / "bin" / "python"


def run_s1() -> dict[str, Any]:
    primary_96136 = upstream.reproduce_96136(seed=0)
    secondary_path = _second_python()
    if secondary_path.exists():
        completed = subprocess.run(
            [
                str(secondary_path),
                str(ROOT / "experiments" / "repro_96136_standalone.py"),
                "--seed",
                "0",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if completed.returncode == 0:
            secondary_96136 = json.loads(completed.stdout)
        else:
            secondary_96136 = {
                "issue": "pytorch/pytorch#96136",
                "error": f"exit {completed.returncode}: {completed.stderr[-500:]}",
            }
    else:
        secondary_96136 = {
            "issue": "pytorch/pytorch#96136",
            "error": f"secondary pinned interpreter not found: {secondary_path}",
        }
    repro_199251 = upstream.reproduce_199251(seeds=(0, 1, 2))
    payload = {
        "criteria_source": "GATE.md S1",
        "pins": {
            "primary_torch": PRIMARY_TORCH_PIN,
            "secondary_96136_torch": SECONDARY_TORCH_PIN,
        },
        "issue_96136": {
            "primary": primary_96136,
            "secondary": secondary_96136,
            "expected_ordinary_increment": 1,
            "expected_checkpointed_increment": 2,
        },
        "issue_199251": repro_199251,
        "thresholds": {
            "compile_eager_min_mask_mismatch": 0.35,
            "reference_max_mask_mismatch": 0.0001,
        },
    }
    _write_json("s1_reproduction.json", payload)
    return payload


def _case_config_summary(report_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        "case_id": report_dict["case_id"],
        "seed": report_dict["seed"],
        "config": report_dict["config"],
        "detected": not report_dict["safe"],
        "safe": report_dict["safe"],
        "violation_channels": report_dict["violation_channels"],
        "metadata_equal": report_dict["metadata_equal"],
        "shape_equal": report_dict["shape_equal"],
        "metadata_only_violation": report_dict["metadata_only_violation"],
        "output_max_abs_diff": report_dict["output"]["max_abs_diff"],
        "gradient_max_abs_diff": report_dict["gradient"]["max_abs_diff"],
        "buffer_max_abs_diff": report_dict["buffer"]["max_abs_diff"],
        "buffer_mismatched": report_dict["buffer"]["mismatched"],
        "buffer_close": report_dict["buffer"]["close"],
        "rng_state_equal": report_dict["rng_state_equal"],
        "module_state_equal": report_dict["module_state_equal"],
        "module_state_diff": report_dict["module_state_diff"],
        "input_values_max_abs_diff": report_dict["input_values"]["max_abs_diff"],
        "violation_score": report_dict["violation_score"],
        "error": report_dict["error"],
    }


def run_s2() -> dict[str, Any]:
    specs = cases.generate_unsafe_cases()
    results = []
    per_total: dict[str, int] = {}
    per_detected: dict[str, int] = {}
    for spec in specs:
        report = evaluate_case(spec.case, spec.config, spec.seed, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
        summary = _case_config_summary(report.to_dict())
        summary["mechanism"] = spec.mechanism
        results.append(summary)
        per_total[spec.mechanism] = per_total.get(spec.mechanism, 0) + 1
        if summary["detected"]:
            per_detected[spec.mechanism] = per_detected.get(spec.mechanism, 0) + 1
    detected = sum(1 for item in results if item["detected"])
    shape_metadata_identical_detected = sum(
        1
        for item in results
        if item["detected"] and item["metadata_equal"] and item["shape_equal"]
    )
    metadata_only_detected = sum(
        1
        for item in results
        if item["detected"] and item["metadata_only_violation"]
    )
    value_state_channels = {
        "output",
        "gradient",
        "buffer",
        "rng_state",
        "module_state",
        "input_values",
    }
    value_state_detected = sum(
        1
        for item in results
        if item["detected"]
        and value_state_channels.intersection(item["violation_channels"])
    )
    channel_counts: dict[str, int] = {}
    for item in results:
        for channel in item["violation_channels"]:
            channel_counts[channel] = channel_counts.get(channel, 0) + 1
    for mechanism in cases.MECHANISMS:
        per_total.setdefault(mechanism, 0)
        per_detected.setdefault(mechanism, 0)
    payload = {
        "criteria_source": "GATE.md S2",
        "tolerance": {"atol": DEFAULT_ATOL, "rtol": DEFAULT_RTOL},
        "total": len(results),
        "detected": detected,
        "per_mechanism_total": per_total,
        "per_mechanism_detected": per_detected,
        "channel_counts": channel_counts,
        "shape_metadata_identical_detected": shape_metadata_identical_detected,
        "metadata_only_detected": metadata_only_detected,
        "value_state_detected": value_state_detected,
        "cases": results,
    }
    _write_json("detection.json", payload)
    return payload


def run_s3() -> dict[str, Any]:
    specs = cases.generate_safe_cases()
    results = []
    family_totals: dict[str, int] = {}
    family_false_positives: dict[str, int] = {}
    false_positives = 0
    for spec in specs:
        report = evaluate_case(spec.case, spec.config, spec.seed, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL)
        summary = _case_config_summary(report.to_dict())
        summary["family"] = spec.family
        summary["false_positive"] = not summary["safe"]
        results.append(summary)
        family_totals[spec.family] = family_totals.get(spec.family, 0) + 1
        if summary["false_positive"]:
            false_positives += 1
            family_false_positives[spec.family] = (
                family_false_positives.get(spec.family, 0) + 1
            )
    payload = {
        "criteria_source": "GATE.md S3",
        "tolerance": {"atol": DEFAULT_ATOL, "rtol": DEFAULT_RTOL},
        "total": len(results),
        "false_positives": false_positives,
        "family_totals": family_totals,
        "family_false_positives": family_false_positives,
        "cases": results,
    }
    _write_json("controls.json", payload)
    return payload


def run_s4() -> dict[str, Any]:
    specs = cases.generate_graph_cases()
    results = []
    top1_correct = 0
    baseline_unsafe = 0
    per_mechanism: dict[str, dict[str, int]] = {}
    for spec in specs:
        report = localize_graph(
            spec.case,
            spec.config,
            seeds=(spec.seed, spec.seed + 1),
            atol=DEFAULT_ATOL,
            rtol=DEFAULT_RTOL,
        )
        correct = report.top1_region == spec.planted_region
        if correct:
            top1_correct += 1
        if not report.baseline_safe:
            baseline_unsafe += 1
        bucket = per_mechanism.setdefault(
            spec.mechanism, {"total": 0, "top1_correct": 0}
        )
        bucket["total"] += 1
        bucket["top1_correct"] += int(correct)
        results.append(
            {
                "case_id": spec.case.case_id,
                "mechanism": spec.mechanism,
                "seed": spec.seed,
                "n_regions": spec.case.n_regions,
                "planted_region": spec.planted_region,
                "localized_region": report.top1_region,
                "top1_correct": correct,
                "baseline_safe": report.baseline_safe,
                "baseline_channels": report.baseline_channels,
                "baseline_failed_seeds": report.baseline_failed_seeds,
                "region_scores": [score.to_dict() for score in report.region_scores],
            }
        )
    payload = {
        "criteria_source": "GATE.md S4",
        "total": len(results),
        "localization": {
            "top1_correct": top1_correct,
            "total": len(results),
            "baseline_unsafe": baseline_unsafe,
            "per_mechanism": per_mechanism,
        },
        "cases": results,
    }
    _write_json("localization.json", payload)
    return payload


def run_s5() -> dict[str, Any]:
    specs = cases.generate_repair_cases()
    results = []
    verified = 0
    invalid = 0
    recommended_count = 0
    independent_fgb_all = True
    strategy_counts: dict[str, int] = {}
    per_mechanism: dict[str, dict[str, int]] = {}
    for spec in specs:
        repair = search_repairs(
            spec.case,
            spec.failing_config,
            seed=spec.seed,
            verify_seeds=spec.fresh_seeds,
            atol=DEFAULT_ATOL,
            rtol=DEFAULT_RTOL,
        )
        independent = None
        is_invalid = False
        if repair.recommended_config is not None:
            recommended_count += 1
            independent = verify_alternative(
                spec.case,
                repair.recommended_config,
                spec.independent_seeds,
                atol=DEFAULT_ATOL,
                rtol=DEFAULT_RTOL,
            )
            independent_fgb_all = (
                independent_fgb_all and independent.forward_gradient_buffer_parity
            )
            is_invalid = not independent.passed
            if is_invalid:
                invalid += 1
        case_verified = bool(
            repair.failure_detected
            and repair.verified
            and repair.recommended_config is not None
            and independent is not None
            and independent.passed
        )
        if case_verified:
            verified += 1
        strategy = repair.recommended_strategy
        if strategy is not None:
            strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
        bucket = per_mechanism.setdefault(
            spec.mechanism, {"total": 0, "verified": 0}
        )
        bucket["total"] += 1
        bucket["verified"] += int(case_verified)
        results.append(
            {
                "case_id": spec.case.case_id,
                "mechanism": spec.mechanism,
                "seed": spec.seed,
                "failing_config": spec.failing_config.to_dict(spec.case.n_regions),
                "expected_strategy": spec.expected_strategy,
                "failure_detected": repair.failure_detected,
                "failure_channels": repair.failure_channels,
                "recommended_strategy": repair.recommended_strategy,
                "recommended": repair.recommended,
                "tool_verified": repair.verified,
                "tool_verification_seeds": repair.verify_seeds,
                "tool_verification_passed": repair.verification.passed
                if repair.verification
                else False,
                "independent_verification_seeds": spec.independent_seeds
                if repair.recommended_config is not None
                else None,
                "independent_verification_passed": independent.passed
                if independent
                else None,
                "independent_forward_gradient_buffer_parity": independent.forward_gradient_buffer_parity
                if independent
                else None,
                "verified": case_verified,
                "invalid": is_invalid,
                "candidates_tested": repair.candidates_tested,
                "rejected_candidates": [
                    item.to_dict() for item in repair.rejected
                ],
            }
        )

    # A deliberately reference-changing candidate must be rejected: disabling
    # dropout would "fix" the gradient mismatch but silently changes the
    # ordinary reference output and gradients.
    reference_probe_case = builtin_case("dropout", seed=0)
    candidate_probe_case = Case(
        case_id="reference_probe_dropout_disabled",
        region_factories=(lambda: DropoutBlock(p=0.0, scale=1.17),),
        input_factory=lambda s: make_input(s, (12, 16)),
        label="reference_changing_candidate",
    )
    probe_report = verify_alternative(
        reference_probe_case,
        CheckpointConfig(use_reentrant=False, preserve_rng_state=True, compile_backend=None),
        seeds=(7001, 7002, 7003, 7004, 7005),
        candidate_case=candidate_probe_case,
        atol=DEFAULT_ATOL,
        rtol=DEFAULT_RTOL,
    )
    reference_probe = {
        "description": "candidate that disables dropout (p=0.0) instead of preserving the reference",
        "case_id": reference_probe_case.case_id,
        "candidate_case_id": candidate_probe_case.case_id,
        "seeds": [7001, 7002, 7003, 7004, 7005],
        "passed": probe_report.passed,
        "forward_gradient_buffer_parity": probe_report.forward_gradient_buffer_parity,
        "failed_seeds": probe_report.failed_seeds,
        "failed_channels": probe_report.failed_channels,
        "rejected": not probe_report.passed,
    }

    payload = {
        "criteria_source": "GATE.md S5",
        "tolerance": {"atol": DEFAULT_ATOL, "rtol": DEFAULT_RTOL},
        "total": len(results),
        "repairs": {
            "verified": verified,
            "invalid": invalid,
            "total": len(results),
            "recommended": recommended_count,
            "fresh_seed_verification": {
                "seeds_per_recommendation": 5,
                "recommended_forward_gradient_buffer_parity": independent_fgb_all,
                "recommended_failed": invalid,
            },
            "strategy_counts": strategy_counts,
            "per_mechanism": per_mechanism,
        },
        "reference_probe": reference_probe,
        "cases": results,
    }
    _write_json("repairs.json", payload)
    return payload


RUNNERS = {"s1": run_s1, "s2": run_s2, "s3": run_s3, "s4": run_s4, "s5": run_s5}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--only",
        default="s1,s2,s3,s4,s5",
        help="Comma-separated subset of s1,s2,s3,s4,s5",
    )
    args = parser.parse_args(argv)
    selected = [part.strip().lower() for part in args.only.split(",") if part.strip()]
    unknown = [part for part in selected if part not in RUNNERS]
    if unknown:
        parser.error(f"unknown sections: {unknown}")
    for section in selected:
        payload = RUNNERS[section]()
        print(f"[{section}] wrote report ({len(json.dumps(payload))} bytes of JSON)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
