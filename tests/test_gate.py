from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

from experiments import check_gate
from experiments.render_docs import render_findings
from recomputeguard.html import render_html_report

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def test_checked_in_gate_json_matches_recomputed_gate() -> None:
    gate, _evidence = check_gate.evaluate_gate()
    checked_in = json.loads((REPORTS / "gate.json").read_text(encoding="utf-8"))
    assert checked_in == gate
    assert gate["gate_passed"] is True
    assert gate["all_success_passed"] is True
    assert gate["kill_triggered"] is False
    assert [item["id"] for item in gate["criteria"]] == ["S1", "S2", "S3", "S4", "S5"]
    assert [item["id"] for item in gate["kill_criteria"]] == ["K1", "K2", "K3"]
    for criterion in gate["criteria"]:
        assert criterion["passed"] is True
        assert criterion["observed"]
    for kill in gate["kill_criteria"]:
        assert kill["triggered"] is False


def test_checked_in_reports_are_fresh_and_consistent() -> None:
    gate, evidence = check_gate.evaluate_gate()
    expected_findings = render_findings(
        gate,
        evidence["s1"],
        evidence["detection"],
        evidence["controls"],
        evidence["localization"],
        evidence["repairs"],
    )
    assert (REPORTS / "findings.md").read_text(encoding="utf-8") == expected_findings
    assert (REPORTS / "report.html").read_text(encoding="utf-8") == render_html_report(REPORTS)
    for name in (
        "s1_reproduction.json",
        "detection.json",
        "controls.json",
        "localization.json",
        "repairs.json",
        "gate.json",
    ):
        assert (REPORTS / name).stat().st_size > 0


def test_gate_thresholds_match_preregistered_values() -> None:
    gate = json.loads((REPORTS / "gate.json").read_text(encoding="utf-8"))
    by_id = {item["id"]: item for item in gate["criteria"]}
    assert "114/120" in by_id["S2"]["threshold"]
    assert "27/30" in by_id["S2"]["threshold"]
    assert "36" in by_id["S4"]["threshold"]
    assert "36" in by_id["S5"]["threshold"]
    controls = json.loads((REPORTS / "controls.json").read_text(encoding="utf-8"))
    assert controls["tolerance"] == {"atol": 1e-9, "rtol": 1e-7}


def test_check_gate_cli_exits_zero_without_changing_gate() -> None:
    before = (REPORTS / "gate.json").read_text(encoding="utf-8")
    completed = subprocess.run(
        [sys.executable, str(ROOT / "experiments" / "check_gate.py"), "--no-docs"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    after = (REPORTS / "gate.json").read_text(encoding="utf-8")
    assert before == after
    payload = json.loads(completed.stdout)
    assert payload["gate_passed"] is True
