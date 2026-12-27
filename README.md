# RecomputeGuard

**Prove that PyTorch activation checkpointing preserves outputs, gradients,
persistent buffers and random behavior — then localize the unsafe checkpoint
region and verify a safe alternative configuration against an executable
ordinary reference.**

RecomputeGuard is a small, CPU-only diagnostic library, CLI and pytest helper.
It compares ordinary execution against `torch.utils.checkpoint` execution for
parameter-free synthetic blocks and reports value-level parity across:

- forward outputs,
- input gradients (using a deterministic non-uniform scalar loss),
- registered buffers (during and after forward/backward),
- CPU RNG state (before forward, after forward, after backward),
- mutable Python module state (counters, lists, dictionaries and flags), and
- input tensor values.

It never relies on shape or metadata equality alone. For a failing multi-region
graph it localizes the likely unsafe checkpoint region by single-region and
leave-one-out ablation, then searches a bounded set of alternative checkpoint
configurations and recommends only alternatives that pass forward, gradient and
buffer parity over **five fresh seeds** against the ordinary reference.

## Pre-registered gate result

The gate was copied verbatim from `proposals/batch-09-selected.md` into
[`GATE.md`](GATE.md) before implementation. The automated check
`experiments/check_gate.py` reads the real-run evidence in `reports/` and emits
[`reports/gate.json`](reports/gate.json). Checked-in snapshot (2026-12-27,
CPU-only pinned environments):

| Criterion | Threshold | Observed | Result |
|---|---|---|---|
| **S1** reproduce published failures | `#96136` tracked-batch increment 2 vs 1; `#199251` >=35% mask mismatch for each seed 0/1/2 and <=0.01% reference on pinned affected CPU environments | `#96136`: `1` ordinary vs `2` reentrant / `2` non-reentrant on `torch 2.14.0+cpu` **and** `torch 2.3.1+cpu`; `#199251` on `2.14.0+cpu`: compile-eager mismatch `0.4180 / 0.4295 / 0.4179` for seeds 0/1/2, reference max mismatch `0.0` | **PASS** |
| **S2** detect four mechanisms | 120 seeded unsafe cases (30/mechanism); >=114/120 and >=27/30 per mechanism | `120/120`; per mechanism `30/30` each (RNG divergence, repeated buffer updates, mutable counters, value-changing recomputation); `0` metadata-only detections, `120/120` shape- and metadata-identical | **PASS** |
| **S3** avoid false alarms | 80 independently specified safe cases, <=1 false positive, float64 `atol=1e-9`, `rtol=1e-7` | `0/80` false positives across 8 safe families | **PASS** |
| **S4** localize region | 40 synthetic graphs with one planted unsafe region; `localization.top1_correct >= 36` | `40/40` top-1 correct (baseline failed in all 40) | **PASS** |
| **S5** verified alternatives | 40 repairable cases; `repairs.verified >= 36`; every recommendation passes forward/gradient/buffer parity over 5 fresh seeds; `repairs.invalid == 0` | `40/40` verified; `40` recommendations checked over 5 independent fresh seeds each; `repairs.invalid = 0`; deliberate reference-changing probe rejected | **PASS** |

Kill criteria in `reports/gate.json`: **K1 clear** (both published failures
reproduce), **K2 clear** (all 120 detections use numeric/state channels, zero
metadata-only detections), **K3 clear** (`0` invalid recommendations and the
reference-changing probe was rejected). **Gate result: PASS.**

Full narrative: [`reports/findings.md`](reports/findings.md). Offline HTML:
[`reports/report.html`](reports/report.html). Raw JSON evidence:
`reports/s1_reproduction.json`, `reports/detection.json`,
`reports/controls.json`, `reports/localization.json`, `reports/repairs.json`,
`reports/gate.json`.

## Pinned environment and scope

- Python `3.12.13` (`.python-version`), CPU-only PyTorch wheels.
- Primary environment `.runtime/venv`: `torch==2.14.0+cpu`, `pytest==9.2.0`,
  `ruff==0.17.8` (the wheels are from `https://download.pytorch.org/whl/cpu`).
- Secondary environment `.runtime/venv-96136`: `torch==2.3.1+cpu` for the second
  pinned affected environment of PyTorch #96136.
- Parameter-free blocks only (`BatchNorm1d(affine=False)`, dropout, synthetic
  elementwise operations, explicitly registered buffers and plain Python
  counters). No downloaded model weights, no GPU, no paid APIs, no external
  services during acceptance. Dependency wheels are downloaded only during
  environment setup.
- Float64 inputs/buffers; deterministic comparisons use `atol=1e-9`,
  `rtol=1e-7`.
- Acceptance runs are eager except S1 (`torch.compile(backend="eager")` and
  `"aot_eager"` reproductions) and the 4 compiled-eager repair cases; CPU only.

## Quick start

Install the pinned environments (downloads CPU wheels during setup only):

```bash
bash scripts/setup_env.sh
```

Or use `uv` directly with the checked-in lockfile:

```bash
uv sync --frozen          # creates .venv with torch==2.14.0+cpu and dev tools
uv run pytest -q
uv run ruff check .
uv run recomputeguard check --scenario dropout --seed 0
```

Note: the acceptance `reports/` require both pinned interpreters, so use
`scripts/setup_env.sh` for the full gate run.

### CLI

```bash
# Compare ordinary vs checkpointed execution; exit 1 on parity violation.
.runtime/venv/bin/recomputeguard check --scenario dropout --seed 0 --json /tmp/check.json

# Search bounded alternatives and verify the recommendation over 5 fresh seeds.
.runtime/venv/bin/recomputeguard scan --scenario dropout --seed 0

# Localize an unsafe region in a sequential graph (exit 0 when localized).
.runtime/venv/bin/recomputeguard localize --scenario graph --seed 0

# Render the self-contained offline HTML report from reports/*.json.
.runtime/venv/bin/recomputeguard html --reports-dir reports --out reports/report.html
```

Built-in scenarios: `stateless`, `dropout`, `batchnorm`, `counter`, `drift`,
`graph`, `safe_graph`. Flags: `--use-reentrant`,
`--preserve-rng-state/--no-preserve-rng-state`, `--compile-backend {eager,aot_eager}`.

### Python API

```python
from recomputeguard import (
    Case, CheckpointConfig, evaluate_case, localize_graph, search_repairs,
    verify_alternative,
)
from recomputeguard.scenarios import builtin_case

case = builtin_case("dropout")
failing = CheckpointConfig(use_reentrant=False, preserve_rng_state=False)

report = evaluate_case(case, failing, seed=0)
assert not report.safe
print(report.violation_channels)  # ['gradient', 'rng_state']

repair = search_repairs(case, failing, seed=0)
assert repair.verified
print(repair.recommended_strategy)  # 'preserve_rng_state'

# User-defined parameter-free block factory:
# case = Case("my_block", (MyBlock,), lambda seed: make_my_input(seed))
```

`localize_graph` returns `top1_region` plus per-region solo-failure and
leave-one-out scores. `verify_alternative` accepts a separate `candidate_case`
to verify that a proposed code-changing repair does not silently alter the
ordinary reference result.

### Pytest integration

Installing the package registers a `recomputeguard_check` fixture (entry point
`pytest11`) and exports `assert_recompute_safe(case, config, seed=0)` from
`recomputeguard.pytest_plugin`:

```python
def test_my_block_is_checkpoint_safe(recomputeguard_check):
    recomputeguard_check(my_case, CheckpointConfig(), seed=0)
```

### Reproduce the gate locally

```bash
.runtime/venv/bin/python experiments/run_acceptance.py   # regenerates reports/*.json
.runtime/venv/bin/python experiments/check_gate.py       # emits reports/gate.json + docs
.runtime/venv/bin/pytest -q                              # 52 tests
.runtime/venv-96136/bin/pytest -q tests/upstream/test_96136.py  # second pinned env
```

`experiments/run_acceptance.py --only s1` etc. regenerates one section. Reports
contain no timestamps or timings, so clean runs are deterministic.

The proposal's common execution-contract checks are also implemented through
`make` and write only under ignored `.runtime/gate-contracts/`:

```bash
make gate-offline   # full acceptance + check_gate with Python sockets/HTTP blocked
make gate-repro     # three clean acceptance runs; identical canonical SHA-256 hashes
make gate-resume    # hard-kill at 30% (36/120) and 70% (84/120), resume, compare
make gate-budget    # peak RSS <=4 GiB, full run <=120 min, fixture bundle <=25 MiB
make gate-audit     # offline gate, 52 tests with zero skips, zero weight files/network imports
```

Local run (2026-12-27): all five contract checks passed; `gate-repro` produced
identical hashes across three clean runs, `gate-resume` matched the
uninterrupted S2 report at both interruption points, `gate-budget` measured
about `313 MiB` peak RSS and `372 KB` fixture/evidence bundle, and `gate-audit`
reported `52 passed` with no skips, no weight files and no network-client
imports. These helper checks are supplementary to the pre-registered S1–S5
gate, which is solely what `reports/gate.json` decides.

## Prior art and honest gap

- [PyTorch #96136](https://github.com/pytorch/pytorch/issues/96136):
  `torch.utils.checkpoint` updates BatchNorm running statistics twice; FairScale
  ships hooks to avoid the second update. We reproduce the issue's
  tracked-batch increment (`2` vs `1`) on two pinned CPU versions and do not
  claim discovery of the bug.
- [PyTorch #199251](https://github.com/pytorch/pytorch/issues/199251):
  checkpointed dropout under `torch.compile(backend="eager")` draws a different
  mask during backward on PyTorch 2.14.0. Its published CPU reproducer reports
  about 42% mismatch; we reproduce it for seeds 0/1/2 (observed
  `0.4180 / 0.4295 / 0.4179`) while eager and `aot_eager` references are `0.0`.
- `torch/utils/checkpoint.py` provides determinism checks and debugging hooks,
  but its metadata comparison does not establish numerical output/gradient/buffer
  equality or recommend verified alternative configurations.
- FairScale's BatchNorm patch and `torch-remat` address specific recomputation
  problems rather than a standalone parity + localization + repair workflow.

**Gap claimed (bounded-search judgment, not exhaustive):** a standalone tool
that measures numerical parity across outputs, gradients, buffers, RNG, mutable
Python state and input values; localizes a failing region in an execution graph
by black-box ablation; and verifies bounded alternative configurations over
fresh seeds against an executable ordinary reference. This was validated only
on our synthetic CPU fixtures; no upstream adoption, PyPI publication or
maintainer endorsement is claimed or required by the gate.

## Limitations

- CPU-only, synthetic parameter-free float64 blocks. Results do **not** certify
  CUDA kernels, GPU-specific randomness, distributed collectives or Inductor
  compilation.
- Compiled reproduction is limited to the published `backend="eager"` bug and
  `backend="aot_eager"` reference on CPU; S2–S5 acceptance runs are eager.
- Mutable Python state instrumentation covers primitive/container attributes on
  modules; arbitrary external objects or closure state are not generically
  intercepted.
- Localization assumes one planted independent unsafe region in a sequential
  synthetic graph; interacting or multiple simultaneous unsafe regions are not
  guaranteed to be ranked correctly.
- Repair search is bounded to configuration toggles and single-region exclusion
  (plus switching compiled eager back to eager execution); it is not a proof of
  absence of other unsafe paths.
- The gate, counts and fixtures are intentionally small and deterministic for a
  fast CPU preflight; they are not a substitute for full training-suite testing.

## Repository layout

```text
GATE.md                       pre-registered criteria and exact check commands
src/recomputeguard/           library, CLI, HTML renderer, pytest plugin
experiments/cases.py          independently specified unsafe/safe/graph/repair fixtures
experiments/run_acceptance.py regenerates real-run evidence JSON
experiments/check_gate.py     recomputes gate.json from evidence and writes docs
experiments/render_docs.py    findings.md + report.html rendering
experiments/upstream.py       #96136 and #199251 reproductions
tests/                        unit, live, upstream and gate freshness tests
reports/                      checked-in evidence, gate.json, findings.md, report.html
docs/methodology.md           detailed methodology and reproducibility notes
```

## License

Apache-2.0 for original code and synthetic fixtures. Consumed third-party
libraries (PyTorch, pytest, ruff) remain under their own licenses.
