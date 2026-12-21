# Frozen Lift editors on a second robot policy family

The transfer probe asks whether the frozen Qwen interventions developed for Robosuite Lift change how the model selects weight edits on pi0.5 in LIBERO. This is an exploratory use of the existing [ALTER operator panel](operator-panel.md). The six scenarios and corresponding input table were previously used for development. Only the new Lift study withholds them from editor fitting. There is one editor decision per arm on one practice task. This design cannot establish generalization to a previously unseen benchmark.

## Protocol

The driver checks every digest in the Lift freeze receipt before generation and after the simulator audit. Each Qwen arm starts from the same verified base checkpoint. An intervention replaces one MLP tensor on GPU 1. The driver verifies its recorded digest, shape, dtype and displacement before use, then restores the original tensor exactly after the call. Each editor receives the same practice summary from the earlier frozen pi0.5 moment measurements. The summary includes no prior editor choices or rollout outcomes.

Qwen receives one greedy call per arm with thinking disabled and at most 160 new tokens. The direct Astra reference has one separate no-tool subscription call. The services have different token accounting and internal inference budgets. Both receive the same robot interface. A fixed solver uses balance in each group. The Lift arm named fixed is a Qwen intervention and is distinct from this robot-side control.

The trusted compiler starts from the same S adapter for each valid decision, edits the attention, feedforward and time groups, leaves action projections fixed and checks each stored factor. Invalid decisions consume their call and get no robot episodes. Arms with identical compiled weight bytes and auxiliary configuration files share one fresh six-episode simulation. Reports count each simulation once. Simulation and strict goal rechecks use the original drivers with both CUDA and EGL set to physical device 1. The audit checks matching observations, episode IDs, seeds, adapter digests and strict success predicates.

## Repeat

Use the prepared project environments and frozen study directory on the execution server. The pinned table is stored locally at `artifacts/operator-001/stats.json`. The following command creates a new directory and consumes one Astra subscription request.

```bash
.venv-train/bin/python scripts/rw_transfer.py run artifacts/rw-transfer-NEW artifacts/rw-001
```

## Evidence

All nine Qwen conditions returned valid decisions. Base, Q1, self, frozen parent, teacher, blind, fixed, random and noise selected balance for attention and feedforward and spatial for time. All produced byte-identical adapters with matching configuration. The self and frozen-parent Qwen patches were themselves identical. This panel provides no behavioral separation between Qwen conditions.

See [decisions, patch digests, shared simulations and scores](rw-transfer-results.json). The three unique adapters each received six fresh episodes, for 18 total. Results must be interpreted per adapter. The nine Qwen entries share the same six rollouts. The direct Astra call chose a different time operation from the previous study, demonstrating that even the same prompt can yield a different program in a new session.

| Condition | Attention | Feedforward | Time | New /2 | Prior spatial /2 | Anchors /2 | Total /6 |
|---|---|---|---|---:|---:|---:|---:|
| Fixed robot solver | balance | balance | balance | 1 | 0 | 2 | 3 |
| Every frozen Qwen condition | balance | balance | spatial | 1 | 0 | 2 | 3 |
| Direct Astra | spatial | spatial | preserve | 2 | 1 | 2 | 5 |

All reported successes passed strict checks. The one-shot Astra reference solved one additional swap and one additional prior spatial case compared with Qwen. The earlier direct Astra session scored 6/6 with balance for time. Neither session is an estimate of expected performance across independent tasks. The run took 265 seconds including inference, compilation, fresh simulation, and verification.
