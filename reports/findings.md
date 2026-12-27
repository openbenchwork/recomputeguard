# RecomputeGuard findings

**Pre-registered gate result: PASS.**

All numbers below are generated from checked-in JSON evidence produced by `experiments/run_acceptance.py` and re-checked by `experiments/check_gate.py` from real CPU PyTorch executions. No report number is hand-edited.

## Criteria outcomes

| Criterion | Threshold | Observed | Passed |
|---|---|---|---|
| S1 | #96136 tracked-batch increment checkpointed==2 vs ordinary==1 on pinned affected CPU environments (torch 2.14.0+cpu and 2.3.1+cpu); #199251 >=35% mask mismatch for each seed 0/1/2 under compile(backend='eager') and <=0.01% reference mismatch for eager/aot_eager on torch 2.14.0+cpu | `{'pins': {'primary_torch': '2.14.0+cpu', 'secondary_96136_torch': '2.3.1+cpu'}, 'issue_96136': {'primary': {'torch_version': '2.14.0+cpu', 'expected_version': '2.14.0+cpu', 'tracked_batch_ordinary': 1, 'tracked_batch_checkpointed_reentrant': 2, 'tracked_batch_checkpointed_non_reentrant': 2, 'reproduced': True}, 'secondary': {'torch_version': '2.3.1+cpu', 'expected_version': '2.3.1+cpu', 'tracked_batch_ordinary': 1, 'tracked_batch_checkpointed_reentrant': 2, 'tracked_batch_checkpointed_non_reentrant': 2, 'reproduced': True}}, 'issue_199251': {'torch_version': '2.14.0+cpu', 'per_seed': {'0': {'eager': 0.0, 'aot_eager': 0.0, 'compile_eager': 0.41802978515625, 'passed': True}, '1': {'eager': 0.0, 'aot_eager': 0.0, 'compile_eager': 0.42950439453125, 'passed': True}, '2': {'eager': 0.0, 'aot_eager': 0.0, 'compile_eager': 0.41790771484375, 'passed': True}}, 'min_compile_eager_mismatch': 0.41790771484375, 'max_reference_mismatch': 0.0, 'reference_threshold': 0.0001, 'compile_eager_threshold': 0.35}, 'errors': []}` | True |
| S2 | 120 seeded unsafe cases across 4 mechanisms (30 each); detect >=114/120 and >=27/30 per mechanism | `{'total': 120, 'detected': 120, 'per_mechanism_total': {'rng_divergence': 30, 'repeated_buffer_updates': 30, 'mutable_counters': 30, 'value_changing_recomputation': 30}, 'per_mechanism_detected': {'rng_divergence': 30, 'repeated_buffer_updates': 30, 'mutable_counters': 30, 'value_changing_recomputation': 30}, 'unknown_mechanisms': {}, 'counts_ok': True, 'reported_detected': 120, 'reported_per_mechanism_detected': {'mutable_counters': 30, 'repeated_buffer_updates': 30, 'rng_divergence': 30, 'value_changing_recomputation': 30}}` | True |
| S3 | 80 independently specified safe cases with <=1 false positive (deterministic float64 comparison, atol=1e-9, rtol=1e-7) | `{'total': 80, 'false_positives': 0, 'tolerance': {'atol': 1e-09, 'rtol': 1e-07}, 'tolerance_matches_preregistered': True, 'reported_false_positives': 0}` | True |
| S4 | 40 synthetic execution graphs with one planted unsafe region; localization.top1_correct >= 36 | `{'top1_correct': 40, 'total': 40, 'baseline_unsafe': 40, 'reported_top1_correct': 40}` | True |
| S5 | 40 cases with a known safe alternative; repairs.verified >= 36; every recommended alternative passes forward/gradient/buffer parity over 5 fresh seeds; repairs.invalid == 0 | `{'total': 40, 'verified': 40, 'invalid': 0, 'recommended': 40, 'recommendations_passing_5_fresh_seeds': 40, 'fresh_seed_count_ok': True, 'reported_verified': 40, 'reported_invalid': 0}` | True |

| Kill criterion | Triggered | Observed |
|---|---|---|
| K1 | False | `{'s1_passed': True, 'errors': [], 'issue_96136': {'primary': {'torch_version': '2.14.0+cpu', 'expected_version': '2.14.0+cpu', 'tracked_batch_ordinary': 1, 'tracked_batch_checkpointed_reentrant': 2, 'tracked_batch_checkpointed_non_reentrant': 2, 'reproduced': True}, 'secondary': {'torch_version': '2.3.1+cpu', 'expected_version': '2.3.1+cpu', 'tracked_batch_ordinary': 1, 'tracked_batch_checkpointed_reentrant': 2, 'tracked_batch_checkpointed_non_reentrant': 2, 'reproduced': True}}, 'issue_199251': {'torch_version': '2.14.0+cpu', 'per_seed': {'0': {'eager': 0.0, 'aot_eager': 0.0, 'compile_eager': 0.41802978515625, 'passed': True}, '1': {'eager': 0.0, 'aot_eager': 0.0, 'compile_eager': 0.42950439453125, 'passed': True}, '2': {'eager': 0.0, 'aot_eager': 0.0, 'compile_eager': 0.41790771484375, 'passed': True}}, 'min_compile_eager_mismatch': 0.41790771484375, 'max_reference_mismatch': 0.0, 'reference_threshold': 0.0001, 'compile_eager_threshold': 0.35}}` |
| K2 | False | `{'detected': 120, 'metadata_only_detections': 0, 'value_or_state_channel_detections': 120, 'shape_and_metadata_identical_detections': 120}` |
| K3 | False | `{'recommended_alternatives': 40, 'recommended_failing_reference_parity': 0, 'reference_probe_passed': False, 'reference_probe_rejected': True, 'reference_probe_failed_channels': ['output', 'gradient', 'rng_state', 'module_state']}` |

## S1 — Published PyTorch failures

- PyTorch #96136 on pinned `2.14.0+cpu`: ordinary tracked-batch increment `1`, reentrant checkpoint `2`, non-reentrant checkpoint `2`.
- PyTorch #96136 on pinned `2.3.1+cpu`: ordinary tracked-batch increment `1`, reentrant checkpoint `2`, non-reentrant checkpoint `2`.
- PyTorch #199251 on pinned `2.14.0+cpu`: per-seed dropout mask mismatch `{'0': {'aot_eager': 0.0, 'compile_eager': 0.41802978515625, 'eager': 0.0}, '1': {'aot_eager': 0.0, 'compile_eager': 0.42950439453125, 'eager': 0.0}, '2': {'aot_eager': 0.0, 'compile_eager': 0.41790771484375, 'eager': 0.0}}`; reference maximum `0.0`, minimum compiled-eager mismatch `0.41790771484375`.
- Both failures reproduce on the pinned affected CPU wheel environment(s): `torch==2.14.0+cpu` (both issues) and `torch==2.3.1+cpu` (#96136).

## S2 — Corruption mechanisms

Detected `120/120` unsafe cases. Per mechanism: `{'mutable_counters': 30, 'repeated_buffer_updates': 30, 'rng_divergence': 30, 'value_changing_recomputation': 30}` out of `{'mutable_counters': 30, 'repeated_buffer_updates': 30, 'rng_divergence': 30, 'value_changing_recomputation': 30}`.

Mismatch channels observed across cases: `{'buffer': 30, 'gradient': 60, 'module_state': 30, 'rng_state': 30}`. All detected cases retained identical tensor shapes and metadata: `120` of `120`; metadata-only detections: `0`.

Each mechanism has a distinct construction: dropout with `preserve_rng_state=False` (RNG divergence), affine-free BatchNorm or an explicitly registered running buffer (repeated buffer updates), Python int/list/dict counters (mutable counters), and a plain non-registered tensor attribute that drifts between forward and recomputation (value-changing recomputation).

## S3 — Safe controls

`80` independently specified safe cases across eight families, compared at float64 `atol=1e-09`, `rtol=1e-07`: `0` false positive(s). Family totals: `{'batchnorm_eval': 10, 'dropout_rng_preserved': 10, 'elementwise': 10, 'elementwise_bn_eval_buffer_graph': 10, 'elementwise_buffer_graph': 10, 'elementwise_dropout_graph': 10, 'readonly_buffer': 10, 'readonly_python_state': 10}`.

## S4 — Localization

Top-1 region localization was correct in `40/40` synthetic graphs (baseline parity failed in `40` graphs). Per mechanism: `{'mutable_counters': {'top1_correct': 10, 'total': 10}, 'repeated_buffer_updates': {'top1_correct': 10, 'total': 10}, 'rng_divergence': {'top1_correct': 10, 'total': 10}, 'value_changing_recomputation': {'top1_correct': 10, 'total': 10}}`.

Localization is black-box: it checkpoints each enabled region alone and also removes each region from the baseline configuration, ranking regions by solo failure and leave-one-out restoration.

## S5 — Verified repairs

Verified safe alternatives on `40/40` cases; invalid recommendations: `0`. Recommended strategies: `{'compile_to_eager': 4, 'exclude_region_0': 13, 'exclude_region_1': 9, 'exclude_region_2': 4, 'preserve_rng_state': 10}`. Per mechanism: `{'mutable_counters': {'total': 8, 'verified': 8}, 'repeated_buffer_updates': {'total': 10, 'verified': 10}, 'rng_divergence': {'total': 14, 'verified': 14}, 'value_changing_recomputation': {'total': 8, 'verified': 8}}`.

Fresh-seed verification (`seeds_per_recommendation=5`): forward/gradient/buffer parity for all recommendations = `True`, failed recommendations = `0`. The deliberate reference-changing probe (disabling dropout) was rejected = `True` with failed channels `['output', 'gradient', 'rng_state', 'module_state']`.

The `compile_to_eager` repairs switch a failing `torch.compile(backend="eager")` checkpoint configuration back to eager checkpointing while preserving every region; `preserve_rng_state` repairs retain checkpointing; `exclude_region_*` repairs keep checkpointing on the safe regions and leave only the localized unsafe region uncheckpointed.

## Prior art and honest contribution

- PyTorch #96136 documents BatchNorm running-statistic double updates under checkpointing and points to FairScale's hooks-based workaround.
- PyTorch #199251 documents dropout mask mismatch under `torch.compile(backend="eager")` on PyTorch 2.14.0; this report reproduces the published CPU reproducer rather than claiming discovery of the bug.
- `torch.utils.checkpoint` metadata/determinism machinery and torch-remat provide partial recomputation and debugging facilities.
- RecomputeGuard's contribution is a standalone executable comparison across outputs, input gradients, registered buffers, RNG state, mutable Python state and input values; black-box region localization; and fresh-seed verification of bounded alternative configurations against an executable ordinary reference. This bounded search found no identical standalone workflow, but novelty is claimed only as a provisional, bounded-search judgment.

## Limitations

- CPU-only synthetic parameter-free float64 blocks; no downloaded weights, GPU, CUDA kernels, distributed collectives, Inductor/CUDA checkpoint behavior, or trained models are certified.
- Compiled reproduction covers the published `backend="eager"` / `backend="aot_eager"` CPU reproducer; S2–S5 acceptance runs are eager to stay bounded and deterministic.
- Mutable Python state is detected for primitive/container module attributes; arbitrary external objects or closure state are not generically instrumented.
- Localization assumes one planted independent unsafe region in a sequential synthetic graph; interacting or multiple simultaneous unsafe regions are not guaranteed to be ranked correctly.
- Repair search is bounded to configuration toggles and single-region exclusion; it is not a proof that no other unsafe execution path exists.
