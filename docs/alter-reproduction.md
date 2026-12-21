# ALTER reproduction checks and released-record reanalysis

Completed 20 December 2026. **Twelve official CPU tests and the minimal example passed. A selected portion of the authors' released episode records was reanalyzed successfully. No new robot rollouts or Astra/Qwen editor sessions ran.** This is a reportable secondary analysis and infrastructure check, not a completed reproduction of the physical/simulation experiments or our proposed editor comparison.

## Pinned inputs

- Official source: [lzrbit/ALTER](https://github.com/lzrbit/ALTER), commit `770e482888011db216801645a3971f4627831254`, cloned into `external/ALTER`; tracked files were not modified.
- Official release: [Hugging Face dataset](https://huggingface.co/datasets/lzrbit/ALTER), revision `34349f603323864809f3b44d037432250d21ef9c`.
- Downloaded seven Table II/III record files and their seven strict-recheck reports: 22,280,957 bytes, plus metadata and the arm map. Each arm has 600 historical held-out episode records, for 4,200 records total. Files remain in their original released form; no path-rewriting script was applied.
- Separate `.venv-alter`: Python 3.12.3, NumPy 2.5.5, SciPy 1.18.1, safetensors 0.8.0, pytest 9.2.0. This is a CPU analysis environment, not the pinned full robot stack. Other environments were not changed.

The downloaded subset includes the original robot policy, the seed-1000 learned LoRA, ALTER-R(0.3) on that seed, and four published agent submissions. It excludes raw agent conversations, training datasets, probe tensors, the full reference frontier and most other paper arms. The source's submitted weight programs were inspected as code; private reasoning/session transcripts were not downloaded.

## Actual execution and checks

The official suite passed **12 tests in 3.18 seconds**. Its synthetic tests cover program identities, editing CLI, analysis and download-path handling. The official `examples/minimal_ridge.py` reported `ALL CHECKS PASSED`; it checks small random matrices, not robot behavior.

The project driver `scripts/alter_reproduction.py` verified source commit/clean tracked files and downloaded record hashes, then checked seven complete sets of 600 unique paired episode IDs. It checked held-out labels, binary outcomes, arm identities, strict-report plan identity, strict coverage of exactly all raw successes, no strict-recheck errors, and agreement between strict row sums and the authors' summary. Per-tier raw rates agreed with the release's `arm_map.json` within its rounding precision. An independent reviewer separately checked the paired keys and strict metadata.

For each arm, strict successes are reconstructed on **derived copies**: raw failures remain failures; raw successes take the corresponding observed strict-recheck result. Original bytes remain untouched. The native `paper_tables.py` analyzed both `success` and `success_strict` with 10,000 joint cluster-bootstrap draws and comparison name `pilot1/frontier`. No `--frontier` argument was supplied; the comparison name is the author's bootstrap seed label and does not mean the 18-arm frontier was reproduced.

## Selected author-record results

These are percentages recomputed from the authors' historical records, **not our fresh trials**. Old-task retention equally weights tiers a, b1, b2 and c, following ALTER; tier d remains separately available in the machine-readable outputs. Do not pool all 600 episodes into one success score.

| Released arm | Raw new-task success | Raw old-task retention | Strict new-task success | Strict old-task retention |
|---|---:|---:|---:|---:|
| Original robot policy (`v044`) | 20.00 | 97.50 | 17.33 | 95.50 |
| LoRA, seed 1000 (`S`) | 73.67 | 26.00 | 72.00 | 25.50 |
| ALTER-R(0.3), seed 1000 (`C9_F03`) | 72.00 | 82.25 | 70.00 | 80.75 |
| Published session s=0.5 (`p2b_edit`) | 70.67 | 89.25 | 68.33 | 89.00 |
| Published session s=3 (`p2a_edit`) | 50.67 | 89.50 | 49.67 | 89.25 |
| Published session s=4 a (`p2c_edit`) | 46.67 | 93.50 | 44.67 | 92.75 |
| Published session s=4 b (`p2d_edit`) | 49.33 | 93.25 | 48.33 | 92.75 |

For the selected seed, ALTER-R(0.3) versus LoRA changes raw old-task retention by **+56.25 percentage points** (native paired 95% interval: **+49.00 to +63.25**) and raw new-task success by **−1.67 points** (**−9.33 to +6.00**). This demonstrates that the released data support the stated retention/plasticity tradeoff under this analysis. An interval spanning zero does not establish equivalence or noninferiority. The full paper has seed-averaged rows; our single-seed row must not be mislabeled as that average.

Raw and strict outcomes differ, so both are retained. The primary reanalysis uses the original `success` field to match the native published-record calculation; the strict reconstruction is a sensitivity analysis. The intervals quantify resampling of released episode clusters within tasks, conditional on these fixed policies and published runs. They do not measure variability of new editor sessions, repeated Qwen development, or generalization to new task families. No full-table, full-frontier, causal mechanism, new rollout, or Astra-versus-Qwen claim follows.

## Repeat and inspect

From the project directory, using a new output directory:

```bash
.venv-alter/bin/python scripts/alter_reproduction.py \
  --inputs artifacts/alter-reproduction-001 \
  --output artifacts/alter-reanalysis-NEW
```

The driver runs offline on the already downloaded, hash-checked records. It does not download model weights, contact an LLM, train, or simulate. Its output contains derived copies, both native analyses and a receipt with command lines, identities and artifact hashes.

- [Completion receipt](../artifacts/alter-reproduction-001/completion.json)
- [Official test output](../artifacts/alter-reproduction-001/upstream-tests.log)
- [Minimal example](../artifacts/alter-reproduction-001/minimal-ridge.log)
- [Download manifest](../artifacts/alter-reproduction-001/download-manifest.json)
- [Analysis receipt](../artifacts/alter-reproduction-001/analysis/receipt.json)
- [Raw native analysis](../artifacts/alter-reproduction-001/analysis/success-analysis.json)
- [Strict sensitivity analysis](../artifacts/alter-reproduction-001/analysis/success_strict-analysis.json)

## Remaining work for our scientific baseline

Fresh Astra/base-Qwen/edited-Qwen trials require the pinned robot stack, policy and adapter inputs, probe moments, simulator/layout integration, isolated native agent tools, runtime model adapters, budget enforcement and a registered evaluation split. Some real-session components are explicitly absent from the public harness release; its CPU tests do not implement them. Replaying a published submitted program is a separate reproduction control and cannot stand in for a fresh Qwen editing session. Qwen's direct-weight intervention and selection still need their own outer development loop and untouched final tasks.
