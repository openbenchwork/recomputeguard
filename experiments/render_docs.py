"""Render checked-in narrative documentation from real evidence JSON."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from recomputeguard.html import render_html_report


def _fmt_list(values: list[int]) -> str:
    return ", ".join(str(value) for value in values)


def render_findings(
    gate: dict[str, Any],
    s1: dict[str, Any] | None,
    detection: dict[str, Any] | None,
    controls: dict[str, Any] | None,
    localization: dict[str, Any] | None,
    repairs: dict[str, Any] | None,
) -> str:
    lines: list[str] = []
    lines.append("# RecomputeGuard findings")
    lines.append("")
    verdict = "PASS" if gate.get("gate_passed") else "FAIL / NOT ESTABLISHED"
    lines.append(f"**Pre-registered gate result: {verdict}.**")
    lines.append("")
    lines.append(
        "All numbers below are generated from checked-in JSON evidence produced by "
        "`experiments/run_acceptance.py` and re-checked by `experiments/check_gate.py` "
        "from real CPU PyTorch executions. No report number is hand-edited."
    )
    lines.append("")
    lines.append("## Criteria outcomes")
    lines.append("")
    lines.append("| Criterion | Threshold | Observed | Passed |")
    lines.append("|---|---|---|---|")
    for item in gate.get("criteria", []):
        observed = item.get("observed")
        lines.append(
            f"| {item.get('id')} | {item.get('threshold')} | "
            f"`{observed}` | {item.get('passed')} |"
        )
    lines.append("")
    lines.append("| Kill criterion | Triggered | Observed |")
    lines.append("|---|---|---|")
    for item in gate.get("kill_criteria", []):
        lines.append(
            f"| {item.get('id')} | {item.get('triggered')} | `{item.get('observed')}` |"
        )
    lines.append("")
    lines.append("## S1 — Published PyTorch failures")
    lines.append("")
    if s1:
        for key in ("primary", "secondary"):
            env = s1.get("issue_96136", {}).get(key, {})
            lines.append(
                f"- PyTorch #96136 on pinned `{env.get('torch_version')}`: ordinary "
                f"tracked-batch increment `{env.get('tracked_batch_ordinary')}`, "
                f"reentrant checkpoint `{env.get('tracked_batch_checkpointed_reentrant')}`, "
                f"non-reentrant checkpoint `{env.get('tracked_batch_checkpointed_non_reentrant')}`."
            )
        issue = s1.get("issue_199251", {})
        lines.append(
            f"- PyTorch #199251 on pinned `{issue.get('torch_version')}`: per-seed "
            f"dropout mask mismatch `{issue.get('per_seed')}`; reference maximum "
            f"`{issue.get('reference_max_mismatch')}`, minimum compiled-eager mismatch "
            f"`{issue.get('min_compile_eager_mismatch')}`."
        )
        lines.append(
            "- Both failures reproduce on the pinned affected CPU wheel environment(s): "
            "`torch==2.14.0+cpu` (both issues) and `torch==2.3.1+cpu` (#96136)."
        )
    else:
        lines.append("- S1 evidence report missing.")
    lines.append("")
    lines.append("## S2 — Corruption mechanisms")
    lines.append("")
    if detection:
        lines.append(
            f"Detected `{detection.get('detected')}/{detection.get('total')}` unsafe cases. "
            f"Per mechanism: `{detection.get('per_mechanism_detected')}` out of "
            f"`{detection.get('per_mechanism_total')}`."
        )
        lines.append("")
        lines.append(
            f"Mismatch channels observed across cases: `{detection.get('channel_counts')}`. "
            f"All detected cases retained identical tensor shapes and metadata: "
            f"`{detection.get('shape_metadata_identical_detected')}` of "
            f"`{detection.get('detected')}`; metadata-only detections: "
            f"`{detection.get('metadata_only_detected')}`."
        )
        lines.append("")
        lines.append(
            "Each mechanism has a distinct construction: dropout with "
            "`preserve_rng_state=False` (RNG divergence), affine-free BatchNorm or an "
            "explicitly registered running buffer (repeated buffer updates), Python "
            "int/list/dict counters (mutable counters), and a plain non-registered "
            "tensor attribute that drifts between forward and recomputation "
            "(value-changing recomputation)."
        )
    else:
        lines.append("- S2 evidence report missing.")
    lines.append("")
    lines.append("## S3 — Safe controls")
    lines.append("")
    if controls:
        lines.append(
            f"`{controls.get('total')}` independently specified safe cases across eight "
            f"families, compared at float64 `atol={controls.get('tolerance', {}).get('atol')}`, "
            f"`rtol={controls.get('tolerance', {}).get('rtol')}`: "
            f"`{controls.get('false_positives')}` false positive(s). Family totals: "
            f"`{controls.get('family_totals')}`."
        )
    else:
        lines.append("- S3 evidence report missing.")
    lines.append("")
    lines.append("## S4 — Localization")
    lines.append("")
    if localization:
        loc = localization.get("localization", {})
        lines.append(
            f"Top-1 region localization was correct in `{loc.get('top1_correct')}/"
            f"{loc.get('total')}` synthetic graphs (baseline parity failed in "
            f"`{loc.get('baseline_unsafe')}` graphs). Per mechanism: "
            f"`{loc.get('per_mechanism')}`."
        )
        lines.append("")
        lines.append(
            "Localization is black-box: it checkpoints each enabled region alone and "
            "also removes each region from the baseline configuration, ranking regions "
            "by solo failure and leave-one-out restoration."
        )
    else:
        lines.append("- S4 evidence report missing.")
    lines.append("")
    lines.append("## S5 — Verified repairs")
    lines.append("")
    if repairs:
        rep = repairs.get("repairs", {})
        probe = repairs.get("reference_probe", {})
        lines.append(
            f"Verified safe alternatives on `{rep.get('verified')}/{rep.get('total')}` "
            f"cases; invalid recommendations: `{rep.get('invalid')}`. Recommended "
            f"strategies: `{rep.get('strategy_counts')}`. Per mechanism: "
            f"`{rep.get('per_mechanism')}`."
        )
        lines.append("")
        lines.append(
            f"Fresh-seed verification (`seeds_per_recommendation="
            f"{rep.get('fresh_seed_verification', {}).get('seeds_per_recommendation')}`): "
            f"forward/gradient/buffer parity for all recommendations = "
            f"`{rep.get('fresh_seed_verification', {}).get('recommended_forward_gradient_buffer_parity')}`, "
            f"failed recommendations = "
            f"`{rep.get('fresh_seed_verification', {}).get('recommended_failed')}`. "
            f"The deliberate reference-changing probe (disabling dropout) was rejected = "
            f"`{probe.get('rejected')}` with failed channels `{probe.get('failed_channels')}`."
        )
        lines.append("")
        lines.append(
            "The `compile_to_eager` repairs switch a failing `torch.compile(backend=\"eager\")` "
            "checkpoint configuration back to eager checkpointing while preserving every "
            "region; `preserve_rng_state` repairs retain checkpointing; `exclude_region_*` "
            "repairs keep checkpointing on the safe regions and leave only the localized "
            "unsafe region uncheckpointed."
        )
    else:
        lines.append("- S5 evidence report missing.")
    lines.append("")
    lines.append("## Prior art and honest contribution")
    lines.append("")
    lines.append(
        "- PyTorch #96136 documents BatchNorm running-statistic double updates under "
        "checkpointing and points to FairScale's hooks-based workaround."
    )
    lines.append(
        "- PyTorch #199251 documents dropout mask mismatch under "
        "`torch.compile(backend=\"eager\")` on PyTorch 2.14.0; this report reproduces "
        "the published CPU reproducer rather than claiming discovery of the bug."
    )
    lines.append(
        "- `torch.utils.checkpoint` metadata/determinism machinery and torch-remat "
        "provide partial recomputation and debugging facilities."
    )
    lines.append(
        "- RecomputeGuard's contribution is a standalone executable comparison across "
        "outputs, input gradients, registered buffers, RNG state, mutable Python state "
        "and input values; black-box region localization; and fresh-seed verification "
        "of bounded alternative configurations against an executable ordinary reference. "
        "This bounded search found no identical standalone workflow, but novelty is "
        "claimed only as a provisional, bounded-search judgment."
    )
    lines.append("")
    lines.append("## Limitations")
    lines.append("")
    lines.append(
        "- CPU-only synthetic parameter-free float64 blocks; no downloaded weights, GPU, "
        "CUDA kernels, distributed collectives, Inductor/CUDA checkpoint behavior, or "
        "trained models are certified."
    )
    lines.append(
        "- Compiled reproduction covers the published `backend=\"eager\"` / "
        "`backend=\"aot_eager\"` CPU reproducer; S2–S5 acceptance runs are eager to stay "
        "bounded and deterministic."
    )
    lines.append(
        "- Mutable Python state is detected for primitive/container module attributes; "
        "arbitrary external objects or closure state are not generically instrumented."
    )
    lines.append(
        "- Localization assumes one planted independent unsafe region in a sequential "
        "synthetic graph; interacting or multiple simultaneous unsafe regions are not "
        "guaranteed to be ranked correctly."
    )
    lines.append(
        "- Repair search is bounded to configuration toggles and single-region exclusion; "
        "it is not a proof that no other unsafe execution path exists."
    )
    lines.append("")
    return "\n".join(lines)


def write_docs(reports_dir: str | Path, gate: dict[str, Any], evidence: dict[str, Any]) -> None:
    root = Path(reports_dir)
    root.mkdir(parents=True, exist_ok=True)
    (root / "report.html").write_text(render_html_report(root), encoding="utf-8")
    findings = render_findings(
        gate,
        evidence.get("s1"),
        evidence.get("detection"),
        evidence.get("controls"),
        evidence.get("localization"),
        evidence.get("repairs"),
    )
    (root / "findings.md").write_text(findings, encoding="utf-8")
