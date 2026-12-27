"""Shared execution-contract checks (offline, repro, resume, budget, audit).

These complement the pre-registered S1-S5 gate with the common release contract
from the proposal.  They operate under ignored ``.runtime/`` only and never
modify checked-in reports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
WORK = ROOT / ".runtime" / "gate-contracts"
PY = str(ROOT / ".runtime" / "venv" / "bin" / "python")
EVIDENCE_FILES = (
    "s1_reproduction.json",
    "detection.json",
    "controls.json",
    "localization.json",
    "repairs.json",
)

SITECUSTOMIZE = '''\
import os
import sys

if os.environ.get("RECOMPUTEGUARD_BLOCK_NETWORK") == "1":
    _BLOCKED = {
        "socket.connect",
        "socket.bind",
        "socket.sendto",
        "socket.getaddrinfo",
        "urllib.Request",
        "http.client.connect",
        "smtplib.connect",
        "ftplib.connect",
    }

    def _hook(event, args):
        if event in _BLOCKED:
            raise RuntimeError(f"network access blocked by gate-offline audit hook: {event}")

    sys.addaudithook(_hook)
'''

WEIGHT_SUFFIXES = {
    ".pt",
    ".pth",
    ".ckpt",
    ".safetensors",
    ".onnx",
    ".bin",
    ".h5",
    ".pb",
    ".gguf",
    ".model",
}


def _clean_dir(path: Path) -> None:
    if path.exists():
        shutil.rmtree(path)
    path.mkdir(parents=True, exist_ok=True)


def _offline_env(reports_dir: Path) -> dict[str, str]:
    site_dir = WORK / "offline_site"
    site_dir.mkdir(parents=True, exist_ok=True)
    (site_dir / "sitecustomize.py").write_text(SITECUSTOMIZE, encoding="utf-8")
    env = os.environ.copy()
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = str(site_dir) + (os.pathsep + existing if existing else "")
    env["RECOMPUTEGUARD_BLOCK_NETWORK"] = "1"
    env["RECOMPUTEGUARD_REPORTS_DIR"] = str(reports_dir)
    for key in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        env[key] = "http://127.0.0.1:9"
    env["NO_PROXY"] = ""
    return env


def _run_acceptance(reports_dir: Path, *, offline: bool = False) -> dict[str, Any]:
    _clean_dir(reports_dir)
    env = _offline_env(reports_dir) if offline else os.environ.copy()
    if not offline:
        env["RECOMPUTEGUARD_REPORTS_DIR"] = str(reports_dir)
    acceptance = subprocess.run(
        [PY, str(ROOT / "experiments" / "run_acceptance.py")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if acceptance.returncode != 0:
        return {
            "passed": False,
            "stage": "run_acceptance",
            "returncode": acceptance.returncode,
            "stderr": acceptance.stderr[-1000:],
        }
    gate_proc = subprocess.run(
        [PY, str(ROOT / "experiments" / "check_gate.py")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    if gate_proc.returncode != 0:
        return {
            "passed": False,
            "stage": "check_gate",
            "returncode": gate_proc.returncode,
            "stderr": gate_proc.stderr[-1000:],
        }
    gate = json.loads((reports_dir / "gate.json").read_text(encoding="utf-8"))
    return {
        "passed": bool(gate.get("gate_passed")),
        "all_success_passed": gate.get("all_success_passed"),
        "kill_triggered": gate.get("kill_triggered"),
        "offline_network_blocked": offline,
    }


def cmd_offline() -> int:
    reports_dir = WORK / "offline" / "reports"
    result = _run_acceptance(reports_dir, offline=True)
    summary = {"contract": "gate-offline", **result}
    (WORK / "offline_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if result["passed"] else 1


def _canonical_report_hashes(reports_dir: Path) -> dict[str, str]:
    hashes = {}
    for name in (*EVIDENCE_FILES, "gate.json"):
        path = reports_dir / name
        payload = json.loads(path.read_text(encoding="utf-8"))
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"))
        hashes[name] = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    return hashes


def cmd_repro() -> int:
    run_hashes: list[dict[str, str]] = []
    gates: list[bool] = []
    for index in range(1, 4):
        reports_dir = WORK / "repro" / f"run{index}"
        result = _run_acceptance(reports_dir)
        if not result["passed"]:
            print(json.dumps({"contract": "gate-repro", "passed": False, "run": index, "result": result}, indent=2))
            return 1
        gates.append(bool(result["passed"]))
        run_hashes.append(_canonical_report_hashes(reports_dir))
    identical = all(hashes == run_hashes[0] for hashes in run_hashes[1:])
    summary = {
        "contract": "gate-repro",
        "runs": 3,
        "identical": identical,
        "all_gates_passed": all(gates),
        "passed": bool(identical and all(gates)),
        "hashes": run_hashes[0],
    }
    (WORK / "repro_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["passed"] else 1


def cmd_resume() -> int:
    detection = json.loads((ROOT / "reports" / "detection.json").read_text(encoding="utf-8"))
    baseline_cases = sorted(detection["cases"], key=lambda item: item["case_id"])
    baseline_canonical = json.dumps(baseline_cases, sort_keys=True, separators=(",", ":"))
    baseline_hash = hashlib.sha256(baseline_canonical.encode("utf-8")).hexdigest()
    total = len(baseline_cases)
    checks = []
    for pct in (30, 70):
        work_dir = WORK / "resume" / f"p{pct}"
        _clean_dir(work_dir)
        stop_after = (total * pct) // 100
        env = os.environ.copy()
        env["RECOMPUTEGUARD_INTERRUPT_AFTER"] = str(stop_after)
        first = subprocess.run(
            [PY, str(ROOT / "experiments" / "resume_runner.py"), "--work-dir", str(work_dir)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        completed_at_stop = len(
            [path for path in work_dir.glob("*.json") if path.name != "combined.json"]
        )
        env.pop("RECOMPUTEGUARD_INTERRUPT_AFTER", None)
        second = subprocess.run(
            [PY, str(ROOT / "experiments" / "resume_runner.py"), "--work-dir", str(work_dir)],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        combined_path = work_dir / "combined.json"
        combined = (
            json.loads(combined_path.read_text(encoding="utf-8"))
            if combined_path.exists()
            else {}
        )
        resumed_hash = combined.get("canonical_sha256")
        check = {
            "percent": pct,
            "stop_after": stop_after,
            "interrupted_returncode": first.returncode,
            "completed_at_stop": completed_at_stop,
            "resume_returncode": second.returncode,
            "final_count": combined.get("count"),
            "expected_count": total,
            "baseline_sha256": baseline_hash,
            "resumed_sha256": resumed_hash,
            "matches_uninterrupted": resumed_hash == baseline_hash,
            "passed": bool(
                first.returncode == 75
                and completed_at_stop == stop_after
                and second.returncode == 0
                and combined.get("count") == total
                and resumed_hash == baseline_hash
            ),
        }
        checks.append(check)
    summary = {
        "contract": "gate-resume",
        "total_cases": total,
        "checks": checks,
        "passed": all(item["passed"] for item in checks),
    }
    (WORK / "resume_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["passed"] else 1


def _parse_time_output(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8", errors="replace")
    rss_match = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", text)
    elapsed_match = re.search(r"Elapsed \(wall clock\) time.*?:\s*([0-9:.]+)", text)
    elapsed_seconds = None
    if elapsed_match:
        parts = [float(part) for part in elapsed_match.group(1).split(":")]
        if len(parts) == 2:
            elapsed_seconds = parts[0] * 60 + parts[1]
        elif len(parts) == 3:
            elapsed_seconds = parts[0] * 3600 + parts[1] * 60 + parts[2]
    return {
        "max_rss_kib": int(rss_match.group(1)) if rss_match else None,
        "elapsed_seconds": elapsed_seconds,
    }


def cmd_budget() -> int:
    reports_dir = WORK / "budget" / "reports"
    _clean_dir(reports_dir)
    time_file = WORK / "budget" / "time.txt"
    env = os.environ.copy()
    env["RECOMPUTEGUARD_REPORTS_DIR"] = str(reports_dir)
    timed = subprocess.run(
        [
            "/usr/bin/time",
            "-v",
            "-o",
            str(time_file),
            PY,
            str(ROOT / "experiments" / "run_acceptance.py"),
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    parsed = _parse_time_output(time_file) if time_file.exists() else {}
    gate_proc = subprocess.run(
        [PY, str(ROOT / "experiments" / "check_gate.py")],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    gate_passed = False
    if gate_proc.returncode == 0 and (reports_dir / "gate.json").exists():
        gate_passed = bool(
            json.loads((reports_dir / "gate.json").read_text(encoding="utf-8")).get(
                "gate_passed"
            )
        )
    evidence_bytes = sum(
        (reports_dir / name).stat().st_size
        for name in EVIDENCE_FILES
        if (reports_dir / name).exists()
    )
    fixture_code_bytes = (ROOT / "experiments" / "cases.py").stat().st_size
    fixture_bundle_bytes = evidence_bytes + fixture_code_bytes
    max_rss_mib = (
        parsed.get("max_rss_kib", 0) / 1024.0 if parsed.get("max_rss_kib") else None
    )
    elapsed = parsed.get("elapsed_seconds")
    summary = {
        "contract": "gate-budget",
        "acceptance_returncode": timed.returncode,
        "gate_passed": gate_passed,
        "peak_rss_mib": max_rss_mib,
        "peak_rss_limit_mib": 4096,
        "acceptance_seconds": elapsed,
        "acceptance_limit_seconds": 7200,
        "fixture_bundle_bytes": fixture_bundle_bytes,
        "fixture_bundle_limit_bytes": 25 * 1024 * 1024,
        "passed": bool(
            timed.returncode == 0
            and gate_passed
            and max_rss_mib is not None
            and max_rss_mib <= 4096
            and elapsed is not None
            and elapsed <= 7200
            and fixture_bundle_bytes <= 25 * 1024 * 1024
        ),
    }
    (WORK / "budget_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["passed"] else 1


def cmd_audit() -> int:
    offline_dir = WORK / "audit" / "reports"
    offline_result = _run_acceptance(offline_dir, offline=True)
    tests = subprocess.run(
        [PY, "-m", "pytest", "-q"],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    test_output = tests.stdout + tests.stderr
    passed_match = re.search(r"(\d+) passed", test_output)
    passed_count = int(passed_match.group(1)) if passed_match else 0
    skipped_present = bool(re.search(r"\bskipped\b", test_output))
    weight_files = []
    skip_dirs = {".runtime", ".git", ".venv", "build", "dist"}
    for path in ROOT.rglob("*"):
        if any(part in skip_dirs for part in path.parts):
            continue
        if path.is_file() and path.suffix.lower() in WEIGHT_SUFFIXES:
            weight_files.append(str(path.relative_to(ROOT)))
    network_import_pattern = re.compile(
        r"^\s*(?:import|from)\s+(?:requests|urllib|httpx|aiohttp|http\.client|socket)\b",
        re.MULTILINE,
    )
    network_imports = []
    for folder in ("src", "experiments"):
        for path in (ROOT / folder).rglob("*.py"):
            text = path.read_text(encoding="utf-8")
            if network_import_pattern.search(text):
                network_imports.append(str(path.relative_to(ROOT)))
    summary = {
        "contract": "gate-audit",
        "offline_gate_passed": offline_result.get("passed", False),
        "offline_network_blocked": offline_result.get("offline_network_blocked", False),
        "pytest_returncode": tests.returncode,
        "pytest_passed_count": passed_count,
        "pytest_skipped_present": skipped_present,
        "model_weight_files": weight_files,
        "network_client_imports": network_imports,
        "passed": bool(
            offline_result.get("passed", False)
            and tests.returncode == 0
            and passed_count >= 50
            and not skipped_present
            and not weight_files
            and not network_imports
        ),
    }
    (WORK / "audit_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0 if summary["passed"] else 1


COMMANDS = {
    "offline": cmd_offline,
    "repro": cmd_repro,
    "resume": cmd_resume,
    "budget": cmd_budget,
    "audit": cmd_audit,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("check", choices=sorted(COMMANDS))
    args = parser.parse_args(argv)
    return int(COMMANDS[args.check]())


if __name__ == "__main__":
    raise SystemExit(main())
