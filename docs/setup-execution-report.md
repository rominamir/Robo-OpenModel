# Setup execution report — 20 December 2026

**Setup validation completed with implementation and independent review agents. The scientific robotics campaign remains blocked.** All 190 tests passed without skips. No robot episodes or Astra performance comparison ran.

## What actually ran

| Check | Observed result | Interpretation |
|---|---|---|
| Full repository suite | 190 tests passed in 3.045 seconds | Software validation, including 18 new analysis tests |
| Real pretrained Qwen checkpoint edit | Independent full copy; exactly one BF16 scalar changed | Direct checkpoint construction works; this is not a learned useful edit |
| Original and edited model loads | Separate GPU processes; expected scalar verified; finite outputs on identical nine-token input | Actual edited weights reached the loaded model |
| Independent checkpoint review | Every tensor in changed shard compared; every candidate file had independent inode | Exactly one stored scalar changed; original remained separate |
| Analysis CLI | Explicitly synthetic fixture validated and analyzed | CLI and paired-report path work; scores are not research results |
| Plan/readiness audit | Exit 2; 29 configuration issues and two executor blockers | Validation passed, campaign not ready |
| Resource cleanup | GPU processes exited and memory returned near initial levels | No unattended experiment or model server left running |

The Qwen smoke changed `model.language_model.layers.14.mlp.down_proj.weight`, scalar zero, from `0.0014190673828125` to `0.00142669677734375`. The stored delta was `7.62939453125e-06`; both step and original-relative limits were one scalar and that magnitude. This is an intentionally trivial load-path check, not the scientific edit strategy. The candidate is excluded from research-release status.

Original and candidate manifest identities are recorded in [runtime completion](../artifacts/direct-setup-runtime-001/completion.json). Each forward pass used approximately 18.88 GB allocated GPU memory. BF16 runtime casting and non-guaranteed kernel determinism are disclosed. Equal top-five diagnostic logits neither establish equivalence nor show improvement. No text was generated and no reasoning traces were collected.

Astra access was established by the preceding bounded subscription probe; it was not rerun or counted as a benchmark in this setup execution. The native research interface and isolated tool access remain unverified.

## Scientific and analytical comparison

The main design remains Astra, original Qwen and one frozen directly edited Qwen. Development edits must be selected using permitted development evidence, then frozen before held-out evaluation. Each arm receives matched native observations, tools, robot starting state, task/run/scene identities and deployment limits within each benchmark. Astra's offline patch-proposer role must remain separate from its reference trials; the deployed Qwen condition receives no Astra help.

The new analyzer enforces registered three-arm trial and episode coverage, frozen editor identity declarations and common protocol/budget digests. It rejects missing/duplicate evidence. Explicit infrastructure failures block incomplete benchmark comparisons rather than becoming invented robot failures or selectively omitted trials.

It reports each benchmark and target/preservation condition separately, with equal task weighting and paired percentage-point differences. Uncertainty uses paired task-group bootstrap intervals: related tasks must share a registered independence group, rather than treating correlated episodes as independent evidence. With fewer than two groups no interval is emitted; small group counts carry an exploratory warning. Intervals are conditional on the chosen checkpoint and collected runs, not uncertainty over the outer search. Gap closure is undefined when Astra does not outperform base Qwen; negative and above-one values remain visible.

Hashes validate declarations, not authentic rollout collection or actual budget enforcement. Costs, random-edit/SFT controls, repeated outer searches, retention promotion gates, power and multiple-comparison decisions still need separate registered implementation and review. Equal rollout/proposal caps are not equal compute. No novelty, improvement, equivalence or general capability claim follows from these checks. See [analysis contract](comparison-analysis.md).

## Agent review and fixes

The runtime worker constructed and loaded real checkpoints. A separate asset/integrity reviewer inspected the actual tensor differences, independent file copies and both forward receipts, with no blocking findings for the stated smoke scope. That reviewer also checked the setup runner and re-audited primary paper assets.

The analysis worker implemented the paired estimator and tests. Root independently reviewed the algorithm and evidence validation, requested strict schema/duplicate-key handling and separation of unavailable generation from invalid programs, then verified those fixes through the complete suite and a synthetic CLI run. Review approval applies to offline setup/analysis, not experiment readiness.

## Remaining blockers

WISP's official project still lists code as forthcoming. No exact SO-101 policy/environment release for the SmolVLA paper was located in the inspected sources. Both native asset/adaptor entries remain empty; cached LIBERO models have not been substituted. See the dated [asset audit](setup-asset-audit.md).

Internal work also remains: integrate the native robotics loops, isolated model/tool adapters, candidate serving and nested evaluation executor; enforce total budgets; register real independent task cohorts, edit bounds and promotion thresholds. The external asset gap is not the only blocker. The existing plan/doctor and this setup command do not implement the full scientific scheduler.

No full unattended experiment is running. The next scientific gate requires verified native assets and fresh unchanged-policy episodes, followed by independently reviewed integration and frozen registration. The Astra performance gap remains **unmeasured**.

## Reproduce and inspect

Run local validation in a new output directory:

```bash
.venv-train/bin/python scripts/run_direct_setup.py --output artifacts/direct-setup-NEW
```

The command records configuration, Python source hashes, tests, plan, doctor outputs and artifact hashes. Exit 2 currently means local validation passed while the campaign is blocked. It never launches a research campaign.

- [Setup receipt](../artifacts/direct-setup-validation-001/receipt.json)
- [Full test log](../artifacts/direct-setup-validation-001/tests.stderr.log)
- [Readiness detail](../artifacts/direct-setup-validation-001/doctor.json)
- [Runtime procedure](direct-setup-runtime.md)
- [Runtime completion](../artifacts/direct-setup-runtime-001/completion.json)
- [Synthetic CLI input](../artifacts/comparison-analysis-smoke-001/synthetic-input.json) and [synthetic output](../artifacts/comparison-analysis-smoke-001/synthetic-analysis.json)
