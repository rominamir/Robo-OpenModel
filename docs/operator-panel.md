# ALTER operator selection with a fixed-solver control

This is a separate development ablation on the same six ss0 practice cases used in [the recursive pilot](recursive-results.md). There are 30 new simulator episodes. The original robot and trained adapter were rechecked as paired reference records from the first pilot. There was no held-out evaluation and no Qwen weight selection.

Each agent receives the same measured response table from the frozen pi0.5 robot. Each group of S adapter factors admits five operations. Keep S, remove S, solve a balanced least-squares problem, emphasize prior spatial tasks, or weaken the penalty on prior responses. For the three solves the ridge is 0.01. The respective prior strengths and shares assigned specifically to old spatial tasks are (1,0), (1,0.75) and (0.25,0). The [moment-based derivation](recursive-qwen.md) applies within each module. Two action projections stay at S.

The summary gives the per-group median of normalized squared response to new inputs relative to S, and residual response to each practice guard pool. The new-task numerator measures the squared difference between edited and S outputs. Both guard numerators use the edited output itself. All three denominators use S response on their respective inputs. Models see the same precomputed table, no test data or published programs, and emit one operation per group. The fixed solver always picks balance. The solver itself supplies all matrix computations.

| Robot editor | Attention | Feedforward | Time | New /2 | Old spatial /2 | Anchors /2 | Total |
|---|---|---|---|---:|---:|---:|---:|
| Fixed solver | balance | balance | balance | 1 | 0 | 2 | 3/6 |
| Original Qwen | balance | balance | spatial | 1 | 0 | 2 | 3/6 |
| Recursive Qwen | balance | balance | spatial | 1 | 0 | 2 | 3/6 |
| Astra-edited Qwen | balance | balance | spatial | 1 | 0 | 2 | 3/6 |
| Astra directly | spatial | spatial | balance | 2 | 2 | 2 | 6/6 |

All three Qwen programs yielded identical robot weights and actions. Compared with the fixed solver, changing the time group changed the action traces without improving success. Astra's different assignment solved all six cases. This small result motivates a test of operation selection across unfamiliar cases. It does not isolate which group caused the gain. The prior 5/6 and 6/6 scores used a different action space. Avoid comparisons across these interfaces as if only the model changed.

[Model choices, checkpoint digests and action hashes](operator-results.json) and [input response table](../artifacts/operator-001/stats.json) provide the compact record. The analysis checked the registered source hashes, matched the inference hashes against the design and verified the episode files against the strict audit. The original design omitted the score aggregation source, so its hash is recorded separately with the results.

## Repeat with prepared local assets

The recursive-001 paths below require the direct checkpoint copies and pinned training environment from the first pilot. The code allocates one local inference call per Qwen condition and one Astra subscription request. Full model files, moments, local logs and simulator trajectories stay off GitHub.

```bash
set -e
export CUDA_VISIBLE_DEVICES=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=5
for stage in prepare infer compile simulate
do
  .venv-train/bin/python scripts/operator_study.py artifacts/operator-NEW "$stage" artifacts/recursive-001
done
```
