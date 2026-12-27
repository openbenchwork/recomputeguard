from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from recomputeguard import CheckpointConfig, __version__
from recomputeguard.cli import main
from recomputeguard.pytest_plugin import assert_recompute_safe
from recomputeguard.scenarios import builtin_case

pytestmark = pytest.mark.live
ROOT = Path(__file__).resolve().parents[1]


def test_cli_check_unsafe_dropout_reports_channels(tmp_path: Path) -> None:
    out = tmp_path / "check.json"
    code = main(
        ["check", "--scenario", "dropout", "--seed", "0", "--json", str(out)]
    )
    assert code == 1
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["safe"] is False
    assert "gradient" in payload["violation_channels"]
    assert "rng_state" in payload["violation_channels"]


def test_cli_check_stateless_is_safe(tmp_path: Path) -> None:
    out = tmp_path / "safe.json"
    code = main(["check", "--scenario", "stateless", "--seed", "0", "--json", str(out)])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["safe"] is True
    assert payload["violation_channels"] == []


def test_cli_scan_recommends_verified_repair(tmp_path: Path) -> None:
    out = tmp_path / "scan.json"
    code = main(["scan", "--scenario", "dropout", "--seed", "0", "--json", str(out)])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["verified"] is True
    assert payload["recommended_strategy"] == "preserve_rng_state"


def test_cli_localize_graph_identifies_region(tmp_path: Path) -> None:
    out = tmp_path / "loc.json"
    code = main(["localize", "--scenario", "graph", "--seed", "0", "--json", str(out)])
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["top1_region"] == 2


def test_cli_html_is_offline_and_reflects_gate(tmp_path: Path) -> None:
    out = tmp_path / "report.html"
    code = main(["html", "--reports-dir", str(ROOT / "reports"), "--out", str(out)])
    assert code == 0
    text = out.read_text(encoding="utf-8")
    assert "RecomputeGuard" in text
    assert "PASS" in text
    assert "http://" not in text and "https://" not in text
    assert "<script" not in text


def test_cli_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["version"]) == 0
    assert capsys.readouterr().out.strip() == __version__


def test_pytest_helper_safe_and_unsafe() -> None:
    safe_case = builtin_case("stateless")
    report = assert_recompute_safe(safe_case, CheckpointConfig(), seed=0)
    assert report.safe
    unsafe_case = builtin_case("dropout")
    with pytest.raises(AssertionError, match="checkpointing changed execution"):
        assert_recompute_safe(
            unsafe_case, CheckpointConfig(preserve_rng_state=False), seed=0
        )


def test_pytest_fixture_registered_via_entry_point(tmp_path: Path) -> None:
    test_file = tmp_path / "test_generated_fixture.py"
    test_file.write_text(
        "from recomputeguard import CheckpointConfig\n"
        "from recomputeguard.scenarios import builtin_case\n"
        "\n"
        "def test_fixture_works(recomputeguard_check):\n"
        "    report = recomputeguard_check(builtin_case('stateless'), CheckpointConfig(), seed=0)\n"
        "    assert report.safe\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            str(test_file),
        ],
        capture_output=True,
        text=True,
        check=False,
        cwd=tmp_path,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
