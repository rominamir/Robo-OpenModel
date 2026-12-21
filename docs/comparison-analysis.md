# Paired comparison analysis

`wsp.comparison_analysis` analyzes a completed, registered three-arm comparison of Astra, base Qwen and directly edited Qwen. It is an offline analysis component, not a robotics executor or evidence authenticator. The current tests use synthetic outcomes only. No measured robotics result is supplied by this module.

```bash
.venv/bin/python -m wsp.comparison_analysis results.json --bootstrap-samples 2000 --seed 2026 > analysis.json
.venv/bin/python -m unittest tests.test_comparison_analysis -v
```

The CLI exits 2 for malformed input or an explicitly incomplete benchmark. It does not silently discard failed or missing trials. Fully observed benchmarks remain separately reported when another benchmark is incomplete.

## Input contract

Input is one JSON object with `schema_version: 1`, `evidence_kind: "research"` or `"synthetic"`, `registration`, `registration_sha256`, and `results`. Compute the registration digest from UTF-8 JSON with sorted keys, compact separators and no nonfinite numbers, using SHA256. The caller must preserve the registration before collecting final outcomes. A matching digest alone cannot establish when it was written.

The registration contains:

- `editors`: exactly `astra_reference`, `qwen_base`, and `qwen_direct`. Each has `model` and a 64-character lowercase `identity_sha256`. For local models, use the frozen checkpoint-manifest identity. For a provider, use a pinned identity/adapter receipt digest; it does not turn an alias into an immutable snapshot. Base and edited Qwen identities must differ. Each editor identity is fixed across all tasks and both benchmark families.
- `benchmarks`: a map from benchmark ID to `protocol_sha256` and `budget_sha256`. The external protocol covers allowed tools, observation modalities, stopping/selection rules, reviewer settings, fallback behavior, and final scoring. The budget artifact covers the matched within-benchmark deployment caps. Actual implementation and budget enforcement still require audit.
- `trials`: every expected trial, with `benchmark`, `task`, `cluster`, nonnegative integer `run_seed`, and `episodes`. Each episode declares `condition` and nonnegative integer `seed`. Each task belongs to a single cluster across editing runs. Register all tasks/runs before final evaluation, including those that later fail.

Choose `cluster` at the actual independent sampling unit: related tasks sharing a robot-policy lineage or failure family belong to the same group. Names cannot establish independence. Group semantically related tasks before splitting or collecting results. Benchmark-specific condition sets must be identical across tasks/runs, though the number of episodes may differ. Conditions such as `target` and `preserve` are analyzed separately.

Each result row contains `benchmark`, `task`, `run_seed`, `arm`, `editor_identity_sha256`, `protocol_sha256`, `budget_sha256`, `program_valid`, `status`, and `episodes`. Each completed row also requires `selected_policy_sha256`. Outcomes have the registered `condition` and `seed`, and strictly boolean `success` and `violation`. All three arms must have exactly the registered trial/episode coverage; duplicate, missing, extra or mismatched evidence fails validation.

`program_valid` is a trial-level registered validity result, not a count of invalid intermediate proposals. A valid selected policy can still fail a task. An editor with invalid output can still leave a measurable last or unchanged policy under a registered fallback rule. Record the actual selected policy and its actual rollout outcomes, and mark invalid generation separately. Do not invent robot outcomes from parser validity. All intermediate attempts and proposal validity counts remain in the executor ledger and require separate analysis.

An `infrastructure_failure` row requires a nonempty `failure_reason` and an empty episode list. Its `program_valid` can be null when generation validity was unavailable; this is not counted as an observed invalid program. Known invalid programs preceding infrastructure failure are counted separately from completed-trial invalid programs. It represents unobserved outcomes, not task failure. Any infrastructure failure blocks success comparisons for that whole benchmark; the report retains failure counts/reasons. Partial rollouts should remain in raw evidence; this conservative analysis requires a complete registered comparison or an independently specified missing-data treatment. Never repair missingness by selectively dropping an arm or task after seeing outcomes.

## Estimand and uncertainty

For each benchmark and condition, average episodes within each editing run, runs within each task, then tasks equally. This keeps a task with more episodes or repeated runs from silently dominating the estimate. Compute Astra-minus-base, Astra-minus-edited and edited-minus-base differences in percentage points from paired evidence. Report the fraction of the Astra gap closed only when Astra's observed rate exceeds base Qwen. Ratios are not clipped: negative improvement and values above 100% remain visible. Ratios near a zero base gap are unstable; this module intentionally supplies no interval for that ratio.

Paired percentile bootstrap draws independent task clusters with replacement, retaining every task, run, episode and arm within each sampled cluster. For each draw, recompute the same equal-task estimator; correlated episodes are never treated as independent editor trials. Intervals therefore describe task-group sampling variation conditional on the selected Qwen checkpoint and collected run realizations. They do not quantify checkpoint-search variability or fully model extra within-task editing-run uncertainty. A separately registered hierarchical procedure is needed for that broader target.

No interval is emitted with fewer than two clusters. Fewer than ten clusters triggers an exploratory-only warning; ten is a diagnostic threshold, not a power calculation or guarantee of bootstrap coverage. Even many clusters with degenerate observed effects can produce degenerate intervals. Power, representativeness and finite-sample coverage need independent judgment. Intervals are marginal, unadjusted for multiplicity, and do not establish equivalence/noninferiority, general capability or novelty. No automatic significance or promotion decision is made.

Success and violation rates are reported per condition; current intervals cover only paired success differences. The program-validity and infrastructure counts are reported separately. There is no pooled score mixing SmolVLA repair with WISP synthesis, or target performance with preservation. Random-edit, SFT and other controls still require dedicated registered comparisons; a three-arm analyzer alone is not a complete causal study.

## Cost and provenance limits

Matched episode/proposal limits do not mean equal compute. Subscription prompt overhead, hidden model revisions, reasoning-token differences, local throughput and simulator use require separate resource reporting. This module does not measure or validate costs, token caps, cumulative discovery budgets, model serving, independent contexts, baseline resets, tool parity or the authenticity of collected outcomes. The executor must retain those records, charge failed attempts and disclose unknown costs. Do not make an equal-compute claim from matching budget hashes.

A local hash binds declarations and file content only. It cannot prove actual model execution, prevent forged evidence, demonstrate sealed final tasks, or certify that final feedback was excluded from Qwen editing. Those are responsibilities of the trusted collector and independent reviewer. The `evidence_kind` is preserved from input; changing it does not transform synthetic outcomes into research evidence.

## Synthetic CLI demonstration

The test helper `tests.test_comparison_analysis.fixture()` returns an explicitly synthetic example conforming to this schema. To exercise the CLI without pretending to have research results:

```bash
.venv/bin/python -c 'import json; from tests.test_comparison_analysis import fixture; print(json.dumps(fixture()))' > /tmp/wsp-synthetic-comparison.json
.venv/bin/python -m wsp.comparison_analysis /tmp/wsp-synthetic-comparison.json --bootstrap-samples 100
```

Use a fresh output path when preserving a demo receipt. These fixed outcomes only check calculations; they do not involve Qwen, Astra or robot execution.
