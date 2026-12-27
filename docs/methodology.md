# Methodology

## Question

Does enabling PyTorch activation checkpointing preserve the ordinary execution's
observable behavior — forward outputs, input gradients, registered buffers, RNG
state, mutable Python module state and input values — and if not, which
checkpoint region is responsible and which alternative configuration restores
parity without changing the reference computation?

## Execution model

A **case** is a reproducible sequence of one or more parameter-free region
factories plus a deterministic synthetic input factory. Each comparison builds
fresh modules and inputs for the ordinary and candidate executions from the same
seed, resets the global CPU RNG to the seed immediately before forward, and
runs:

1. Ordinary execution: every region called directly (no `torch.utils.checkpoint`).
2. Candidate execution: selected regions wrapped in `checkpoint(module, x,
   use_reentrant=..., preserve_rng_state=...)`, optionally wrapped in
   `torch.compile(..., backend=...)` when a compiled backend is requested.

Both sides use the same deterministic non-uniform scalar loss
`sum(output * weights)`, where `weights` are drawn from a seed-derived local
`torch.Generator`, so input gradients depend on every output element.

### Measured observables

Before forward: input tensor clone, registered buffer snapshots, Python module
state snapshot, CPU RNG state, and module construction state. After forward:
output clone, output `requires_grad`, RNG state. After backward: input
gradient, RNG state, final input tensor, final registered buffers, and final
Python module state.

Comparisons:

- Floating tensors: `torch.allclose(..., atol=1e-9, rtol=1e-7, equal_nan=False)`;
  non-finite values are never treated as safe.
- Integer/bool tensors (e.g. BatchNorm `num_batches_tracked`): exact equality.
- Registered buffers: compared by name, dtype/shape/device metadata, and value
  (integer exact, float tolerance).
- RNG state: exact byte equality before forward, after forward, and after
  backward, with SHA-256 digests recorded in reports.
- Mutable Python state: primitive and container attributes (`int`, `float`,
  `bool`, `str`, `list`, `tuple`, `dict`, `set`) on modules and submodules,
  excluding Torch internal attributes and tensor/parameter attributes.
  Non-registered plain tensor attributes are intentionally excluded from this
  snapshot; value-changing recomputation via such attributes is caught by
  numerical output/gradient parity instead.
- Shape and metadata equality are recorded separately. A detection is
  classified as `metadata_only_violation` if only shape/dtype/device/name
  metadata differs; the gate requires zero such detections and requires every
  detected case to differ in numeric or state channels.

A case is safe only if there is no execution error and every observable is
equal within tolerance with identical metadata/shape.

## Four unsafe mechanisms (S2)

120 seeded cases (30 per mechanism), generated deterministically in
`experiments/cases.py`:

1. **RNG divergence**: dropout with `preserve_rng_state=False`. Forward outputs
   match, backward masks differ, gradients and final RNG state diverge.
2. **Repeated buffer updates**: `BatchNorm1d(affine=False)` (running mean,
   running variance, `num_batches_tracked`) or an explicit registered running
   buffer updated under `torch.no_grad()` on every forward/recomputation.
   Forward/gradient can match while persistent buffers change twice.
3. **Mutable counters**: module Python attributes (`calls` int, `events` list,
   `counts` dict) incremented in forward; half also use the counter in the
   forward value. Recomputation mutates state twice.
4. **Value-changing recomputation**: a plain non-registered tensor attribute
   (`offset`) drifts on every forward call. Forward output equals ordinary, but
   backward recomputation sees a different value, producing wrong gradients
   with identical metadata/shape/buffers/RNG/Python state.

## Independently specified safe controls (S3)

80 cases across eight families, generated separately from unsafe cases using
only semantically safe blocks: stateless elementwise blocks; dropout with
`preserve_rng_state=True`; read-only registered buffers; `BatchNorm1d` in eval
mode (no running-stat updates); read-only Python attributes with local loop
variables; and three selective multi-region graph families combining the above
with partial region masks. Reentrant/non-reentrant and RNG-preservation options
are varied. All comparisons use float64 `atol=1e-9`, `rtol=1e-7`.

## Localization (S4)

40 sequential synthetic graphs (3–6 regions) have exactly one planted unsafe
region selected from the four mechanisms; other regions are safe stateless or
read-only-buffer blocks. For the RNG mechanism, the global configuration uses
`preserve_rng_state=False` and only the planted region consumes randomness, so
other regions remain safe under solo checkpointing.

Given only the region factories and configuration (never the planted label),
`localize_graph` runs baseline parity over two seeds and then for every enabled
region:

- checkpoints that region alone (solo ablation),
- checkpoints all enabled regions except it (leave-one-out).

Each region is scored by solo failures, leave-one-out restoration, and maximum
violation score; top-1 is the highest-scoring region. Evidence compares top-1
against the planted index (`localization.top1_correct`).

## Verified alternatives (S5)

40 repairable cases have a known safe alternative configuration:

- 10 single-region dropout cases: `preserve_rng_state=False` → `True`;
- 10 multi-region buffer-update cases: exclude the stateful region;
- 8 multi-region mutable-counter cases: exclude the counter region;
- 8 multi-region drifting-value cases: exclude the drifting region;
- 4 single-region compiled-eager dropout cases: switch from
  `compile(backend="eager")` back to eager checkpointing.

`search_repairs` first checks the failure at the failing seed, then generates a
bounded ordered candidate list (compile fixes, RNG preservation, reentrancy
toggle, single-region exclusions), performs a cheap failure-seed check, and
verifies promising candidates over five fresh seeds. Verification compares the
candidate execution against a freshly constructed ordinary reference for each
seed across forward output, input gradient, registered buffers, RNG and state.
A recommended alternative must pass forward/gradient/buffer parity and full
safety on all five fresh seeds.

The experiment independently re-verifies every recommendation on a separate
set of five fresh seeds; `repairs.invalid` counts recommendations failing that
check. A deliberate reference-changing candidate (disabling dropout under
checkpointing) is also passed through `verify_alternative` with a separate
candidate case; it must be rejected because its output/gradients differ from
the original ordinary reference, demonstrating that fixes are not accepted just
because they remove a mismatch.

## Published reproductions (S1)

- **PyTorch #96136**: a parameter-free `BatchNorm1d(affine=False)` block in
  training mode; one forward/backward pass under ordinary execution increments
  `num_batches_tracked` once, while reentrant and non-reentrant checkpointing
  increment it twice. Run in both pinned environments (`torch 2.14.0+cpu` and
  `2.3.1+cpu`).
- **PyTorch #199251**: the issue's exact CPU reproducer (64×256 positive input,
  `F.dropout(t * 1.0, 0.3, training=True)` inside
  `checkpoint(block, x, use_reentrant=False)`, compared under eager,
  `torch.compile(backend="aot_eager")` and `torch.compile(backend="eager")`),
  run for seeds 0, 1, 2 on `torch 2.14.0+cpu`. Mask mismatch is computed as
  `((y != 0) != (x.grad != 0)).float().mean()`. Thresholds: >=0.35 per seed for
  compiled eager and <=0.0001 for the eager/`aot_eager` references.

## Gate computation and determinism

`experiments/run_acceptance.py` writes five report files atomically using
`json.dumps(..., sort_keys=True, allow_nan=False)` with no timestamps or
timings. `experiments/check_gate.py` recomputes all criterion counts and
thresholds from the raw case rows (not from convenience summary booleans),
constructs `reports/gate.json`, and regenerates `reports/report.html` and
`reports/findings.md`. The gate passes only if all S1–S5 criteria pass and no
kill criterion K1–K3 is triggered.

## Bounded scope and environment

All experiments run on CPU with Python 3.12, `torch==2.14.0+cpu` (primary) and
`torch==2.3.1+cpu` (second #96136 environment), no GPU, no downloaded model
weights, no paid APIs. Compiled cases run sequentially with Dynamo reset between
runs. The full acceptance pass takes roughly half a minute on the development
machine; memory use is small (tiny synthetic tensors).
