# RecomputeGuard pre-registered release gate

Copied verbatim from `proposals/batch-09-selected.md` (batch 09, project #82
`recomputeguard`) on 2026-12-27 before implementation. Thresholds are not
weakened after seeing results.

## Pre-registered gate

- S1: reproduce #96136 (tracked-batch increment 2 vs 1) and #199251 (>=35% mask mismatch for each seed 0/1/2, <=0.01% reference) on pinned affected CPU environments.
- S2: 120 seeded unsafe cases across 4 mechanisms (RNG divergence, repeated buffer updates, mutable counters, value-changing recomputation); detect >=114/120 and >=27/30 per mechanism.
- S3: 80 independently specified safe cases with <=1 false positive (atol=1e-9, rtol=1e-7).
- S4: 40 synthetic execution graphs with one planted unsafe region; localization.top1_correct >=36.
- S5: 40 cases with known safe alternative; repairs.verified >=36; every recommended alternative passes forward/gradient/buffer parity over 5 fresh seeds; repairs.invalid == 0.
- Kill: either published failure cannot reproduce; tool only detects shape/metadata; any proposed repair silently changes reference result.
- Parameter-free blocks only; no downloaded weights.

## Exact automated checks

All checks are run offline against the pinned CPU Python environments created in
`.runtime/venv` (PyTorch `2.14.0+cpu`) and `.runtime/venv-96136` (PyTorch
`2.3.1+cpu`), both ignored. `experiments/run_acceptance.py` regenerates every
evidence report from real PyTorch executions; `experiments/check_gate.py`
independently re-runs the gate checks against those reports and emits
`reports/gate.json`.

| Criterion | Exact command | Evidence | Decidable threshold |
|---|---|---|---|
| S1 | `.runtime/venv/bin/python experiments/run_acceptance.py --only s1 && .runtime/venv/bin/python experiments/check_gate.py` and `.runtime/venv/bin/pytest -q tests/upstream` | `reports/s1_reproduction.json`, `reports/gate.json` | `#96136`: tracked-batch increments `checkpointed == 2` (reentrant and non-reentrant) and `ordinary == 1` on both pinned affected CPU environments (`2.14.0+cpu` and `2.3.1+cpu`); `#199251`: mask mismatch `>= 0.35` for each seed 0, 1, 2 under `compile(backend="eager")`, reference mismatch `<= 0.0001` for eager and `aot_eager` on pinned affected CPU PyTorch (`2.14.0+cpu`). |
| S2 | `.runtime/venv/bin/python experiments/run_acceptance.py --only s2 && .runtime/venv/bin/python experiments/check_gate.py` | `reports/detection.json`, `reports/gate.json` | 120 seeded unsafe cases (30 per mechanism: RNG divergence, repeated buffer updates, mutable counters, value-changing recomputation); detected `>= 114/120` and `>= 27/30` per mechanism. |
| S3 | `.runtime/venv/bin/python experiments/run_acceptance.py --only s3 && .runtime/venv/bin/python experiments/check_gate.py` | `reports/controls.json`, `reports/gate.json` | 80 independently specified safe cases; false positives `<= 1`; float64 comparisons use `atol=1e-9`, `rtol=1e-7`. |
| S4 | `.runtime/venv/bin/python experiments/run_acceptance.py --only s4 && .runtime/venv/bin/python experiments/check_gate.py` | `reports/localization.json`, `reports/gate.json` | 40 synthetic execution graphs with one planted unsafe checkpoint region; `localization.top1_correct >= 36`. |
| S5 | `.runtime/venv/bin/python experiments/run_acceptance.py --only s5 && .runtime/venv/bin/python experiments/check_gate.py` | `reports/repairs.json`, `reports/gate.json` | 40 cases with a known safe alternative; `repairs.verified >= 36`; every recommended alternative passes forward/gradient/buffer parity over 5 fresh seeds; `repairs.invalid == 0`. |
| Kill K1 | `.runtime/venv/bin/python experiments/check_gate.py` | `reports/gate.json` | Either published failure cannot reproduce (S1 not passed). |
| Kill K2 | `.runtime/venv/bin/python experiments/check_gate.py` | `reports/gate.json`, `reports/detection.json` | Tool only detects shape/metadata changes: zero metadata-only detections, and detection is driven by numeric output/gradient/buffer/RNG/input values or mutable Python module-state differences. |
| Kill K3 | `.runtime/venv/bin/python experiments/check_gate.py` | `reports/gate.json`, `reports/repairs.json` | Any proposed repair silently changes the reference result: `repairs.invalid > 0` (a recommended alternative fails forward/gradient/buffer reference parity on any of 5 fresh seeds) or the deliberately reference-changing probe is accepted. |

## Post-release (not part of gate)

Distribution and adoption (PyPI publication, upstream issue/PR filing,
maintainer adoption, downloads, stars) are explicitly outside this gate and
were not part of the pass/fail decision.
