"""Per-case resumable runner for the S2 detection report (used by gate-resume).

Writes immutable per-case JSON files atomically under ``--work-dir``.  When
``RECOMPUTEGUARD_INTERRUPT_AFTER=N`` is set, the process hard-exits after N new
case files have been committed, simulating termination; a subsequent invocation
with the same work directory skips completed cases and finishes the run.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from experiments import cases  # noqa: E402
from experiments.run_acceptance import _case_config_summary  # noqa: E402
from recomputeguard import DEFAULT_ATOL, DEFAULT_RTOL, evaluate_case  # noqa: E402


def _atomic_write(path: Path, payload: dict[str, Any]) -> None:
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    temp.replace(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--work-dir", required=True)
    args = parser.parse_args(argv)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    interrupt_after = os.environ.get("RECOMPUTEGUARD_INTERRUPT_AFTER")
    limit = int(interrupt_after) if interrupt_after else None
    newly_completed = 0
    specs = cases.generate_unsafe_cases()
    for spec in specs:
        target = work_dir / f"{spec.case.case_id}.json"
        if target.exists():
            try:
                json.loads(target.read_text(encoding="utf-8"))
                continue
            except json.JSONDecodeError:
                # Corrupted partial file is ignored and recomputed.
                pass
        report = evaluate_case(
            spec.case, spec.config, spec.seed, atol=DEFAULT_ATOL, rtol=DEFAULT_RTOL
        )
        summary = _case_config_summary(report.to_dict())
        summary["mechanism"] = spec.mechanism
        _atomic_write(target, summary)
        newly_completed += 1
        if limit is not None and newly_completed >= limit:
            os._exit(75)

    summaries = []
    for spec in specs:
        target = work_dir / f"{spec.case.case_id}.json"
        summaries.append(json.loads(target.read_text(encoding="utf-8")))
    summaries.sort(key=lambda item: item["case_id"])
    canonical = json.dumps(summaries, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
    combined = {
        "count": len(summaries),
        "canonical_sha256": digest,
        "cases": summaries,
    }
    _atomic_write(work_dir / "combined.json", combined)
    print(json.dumps({"count": len(summaries), "canonical_sha256": digest}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
