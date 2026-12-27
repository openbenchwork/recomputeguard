# Changelog

## v0.1.0 — 2026-12-27

Initial release. Pre-registered gate PASS (`reports/gate.json`).

### Added

- CPU-only parity engine comparing ordinary vs activation-checkpointed execution
  for outputs, input gradients, registered buffers, RNG state, mutable Python
  module state and input values (`atol=1e-9`, `rtol=1e-7` on float64).
- Checkpoint configuration options: reentrant / non-reentrant,
  `preserve_rng_state`, eager vs `torch.compile` backends (`eager`,
  `aot_eager`), and selective region masks.
- Black-box region localization by solo-region checkpointing and leave-one-out
  ablation on sequential execution graphs.
- Bounded repair search with five-fresh-seed reference verification and
  rejection of reference-changing candidates.
- CLI (`recomputeguard check|scan|localize|html|version`), pytest plugin with
  `recomputeguard_check` fixture, and self-contained offline HTML report.
- Reproductions for PyTorch #96136 and #199251 on pinned CPU environments
  (`torch 2.14.0+cpu`, and `2.3.1+cpu` for #96136).
- Acceptance evidence: S1 pass, S2 120/120 detections (30/30 per mechanism),
  S3 0/80 false positives, S4 40/40 localization, S5 40/40 verified repairs with
  0 invalid recommendations; kill criteria K1–K3 clear.
- Pytest suite (52 tests), ruff checks, uv lockfile, build/package metadata,
  GitHub Actions CI workflow and Apache-2.0 license.

### Known limitations

- CPU synthetic parameter-free float64 blocks only; no CUDA/GPU, distributed,
  Inductor or trained-model certification.
- Localization assumes one failing independent region; repair search is bounded
  to configuration toggles and single-region exclusion.
