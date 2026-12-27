"""Self-contained offline HTML report rendering from evidence JSON files."""

from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def _table_rows(criteria: list[dict[str, Any]]) -> str:
    rows = []
    for item in criteria:
        passed = bool(item.get("passed"))
        badge = "pass" if passed else "fail"
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(item.get('id', '')))}</td>"
            f"<td>{html.escape(str(item.get('description', '')))}</td>"
            f"<td>{html.escape(str(item.get('threshold', '')))}</td>"
            f"<td>{html.escape(str(item.get('observed', '')))}</td>"
            f"<td><span class='badge {badge}'>{badge}</span></td>"
            "</tr>"
        )
    return "\n".join(rows)


def _kill_rows(criteria: list[dict[str, Any]]) -> str:
    rows = []
    for item in criteria:
        triggered = bool(item.get("triggered"))
        badge = "triggered" if triggered else "clear"
        rows.append(
            "<tr>"
            f"<td>{html.escape(str(item.get('id', '')))}</td>"
            f"<td>{html.escape(str(item.get('description', '')))}</td>"
            f"<td>{html.escape(str(item.get('observed', '')))}</td>"
            f"<td><span class='badge {'fail' if triggered else 'pass'}'>{badge}</span></td>"
            "</tr>"
        )
    return "\n".join(rows)


def _summary(reports: dict[str, dict[str, Any]]) -> str:
    items = []
    for name, data in reports.items():
        if name == "gate.json":
            continue
        items.append(
            "<tr>"
            f"<td>{html.escape(name)}</td>"
            f"<td><pre>{html.escape(json.dumps(data, indent=2, sort_keys=True)[:1600])}</pre></td>"
            "</tr>"
        )
    return "\n".join(items)


def render_html_report(reports_dir: str | Path) -> str:
    """Render an offline, dependency-free HTML report from reports/*.json."""
    root = Path(reports_dir)
    gate = _load(root / "gate.json") or {}
    evidence_names = [
        "s1_reproduction.json",
        "detection.json",
        "controls.json",
        "localization.json",
        "repairs.json",
    ]
    evidence = {
        name: _load(root / name)
        for name in evidence_names
        if (root / name).exists()
    }
    gate_summary = {
        key: gate.get(key)
        for key in ("all_success_passed", "kill_triggered", "gate_passed")
    }
    status = "PASS" if gate.get("gate_passed") else "FAIL / NOT ESTABLISHED"
    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>RecomputeGuard report</title>
<style>
body {{ font-family: system-ui, -apple-system, sans-serif; margin: 2rem; color: #1f2933; }}
h1, h2 {{ line-height: 1.2; }}
table {{ border-collapse: collapse; width: 100%; margin: 1rem 0; }}
th, td {{ border: 1px solid #cbd5e1; padding: 0.45rem 0.55rem; text-align: left; vertical-align: top; }}
th {{ background: #f1f5f9; }}
pre {{ white-space: pre-wrap; font-size: 0.78rem; margin: 0; }}
.badge {{ padding: 0.1rem 0.45rem; border-radius: 999px; font-size: 0.78rem; font-weight: 600; }}
.badge.pass {{ background: #dcfce7; color: #166534; }}
.badge.fail {{ background: #fee2e2; color: #991b1b; }}
.note {{ background: #f8fafc; border-left: 4px solid #64748b; padding: 0.75rem 1rem; }}
</style>
</head>
<body>
<h1>RecomputeGuard — activation checkpointing parity report</h1>
<p class="note">Status: <strong>{status}</strong>. Generated offline from checked-in JSON evidence.
Comparisons are CPU-only, parameter-free blocks, float64 with atol=1e-9 and rtol=1e-7;
no downloaded model weights, GPU or external services are used.</p>
<h2>Gate summary</h2>
<pre>{html.escape(json.dumps(gate_summary, indent=2, sort_keys=True))}</pre>
<h2>Success criteria</h2>
<table>
<thead><tr><th>ID</th><th>Description</th><th>Threshold</th><th>Observed</th><th>Result</th></tr></thead>
<tbody>{_table_rows(gate.get('criteria', []))}</tbody>
</table>
<h2>Kill criteria</h2>
<table>
<thead><tr><th>ID</th><th>Description</th><th>Observed</th><th>Status</th></tr></thead>
<tbody>{_kill_rows(gate.get('kill_criteria', []))}</tbody>
</table>
<h2>Prior art and scope</h2>
<p>Reproduces PyTorch #96136 (BatchNorm tracked-batch increment 2 vs 1 under
checkpointing) and #199251 (dropout mask mismatch under
<code>torch.compile(backend="eager")</code> on pinned CPU PyTorch 2.14.0).
The tool measures forward outputs, input gradients, registered buffers, RNG
state, mutable Python module state and input values; localizes a failing region
by single-region and leave-one-out ablation; and verifies repairs over fresh
seeds against an ordinary executable reference. It cannot certify CUDA kernels,
distributed collectives or GPU-specific randomness.</p>
<h2>Raw evidence excerpt</h2>
<table>
<thead><tr><th>Report</th><th>Content (truncated)</th></tr></thead>
<tbody>{_summary(evidence)}</tbody>
</table>
</body>
</html>
"""
