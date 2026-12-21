# Does Qwen improve when it edits itself?

**Keep the unmodified Qwen editor.** Two direct changes to Qwen3.5-9B affected what it generated on the development task. The second change restored an older skill at the expense of a new one. There is no evidence here for promoting a self-edited checkpoint.

## Two types of authorship

In the recursive branch, Qwen Q0 chose a patch to itself and we saved Q1. Then Q1 chose the next patch to itself. In the parent-teacher branch we instead loaded Q0 to choose a patch to Q1. Both had the same prompt and observations. Astra also chose a patch to Q1 in a fresh subscription session. Each resulting checkpoint had to write its own robot edit with no teacher in context.

| Decision | Author | Target | Chosen change | Resulting editor hash prefix |
|---|---|---|---|---|
| First | Q0 | Q0 | Layer 15 × 0.25 | e400f62d |
| Recursive | Q1 | Q1 | Layer 23 × 1.75 | 216fbed6 |
| Frozen parent | Q0 | Q1 | Layer 23 × 1.75 | 216fbed6 |
| External teacher | Astra | Q1 | Layer 23 × 0.25 | 0ac0bbae |
| Random channels | seeded sampler | Q1 | Layer 23 × 1.75 | 121e2c89 |

Each step changed 65,536 BF16 weights in 16 columns of the MLP down projection. Every second-generation checkpoint differs from Q0 in 131,072 scalars. The original has hash prefix df77b4be. The first action was a behavioral no-op for the development prompt. We kept the original as incumbent and explicitly continued the rejected child for diagnostics. No branch earned a release.

The self and parent proposals are distinct calls, with different author hashes and an identical target. Their choices coincided. The resulting checkpoint hashes, compiled robot weights and action traces are identical. Count them as one unique intervention. The activation previews correctly predicted the saved-model programs for all four model-authored choices. The same-size random change had a slightly different stored norm, 2.285 versus 2.246 for the second self-edit.

## Position swap in the spatial task

Each column counts strict successes out of two. Each row was simulated from scratch. The trained robot row is the adapter S before any editor changes it. The original robot has no S adapter.

| Condition | New layouts | Old spatial | Other anchors | Total |
|---|---:|---:|---:|---:|
| Original robot | 0 | 2 | 1 | 3/6 |
| Trained robot | 1 | 0 | 0 | 1/6 |
| Astra as robot editor | 2 | 1 | 2 | 5/6 |
| Base Qwen | 2 | 1 | 2 | 5/6 |
| Q1 | 2 | 1 | 2 | 5/6 |
| Recursive Qwen | 1 | 2 | 2 | 5/6 |
| Parent-edited Qwen | 1 | 2 | 2 | 5/6 |
| Astra-edited Qwen | 2 | 2 | 2 | 6/6 |
| Random channels | 2 | 1 | 2 | 5/6 |

Relative to base Qwen, the recursive edit recovered `libero_spatial:0:2:1` and lost `libero_spatial_swap_wide_dev:0:1155:0`. The Astra-authored edit recovered the same old layout with no observed loss. Its robot program changed only the ridge penalty, from 0.15 to 0.05. Recursive Qwen changed four other settings as well. This makes a single-parameter ablation worth testing on fresh cases. No general causal role for these Qwen channels has been established.

## Frozen transfer to bowl placement on the stove

| Condition | New layouts | Old goal task | Other anchors | Total |
|---|---:|---:|---:|---:|
| Original robot | 0 | 2 | 2 | 4/6 |
| Trained robot | 1 | 2 | 2 | 5/6 |
| Astra as robot editor | 1 | 2 | 1 | 4/6 |
| Base Qwen | 2 | 1 | 1 | 4/6 |
| Q1 | 2 | 1 | 1 | 4/6 |
| Recursive Qwen | 2 | 1 | 1 | 4/6 |
| Parent-edited Qwen | 2 | 1 | 1 | 4/6 |
| Astra-edited Qwen | 2 | 1 | 1 | 4/6 |
| Random channels | 2 | 1 | 1 | 4/6 |

All six Qwen conditions returned the same robot program. Every compiled robot weight file and all six action sequences matched base Qwen exactly. The advantage observed for Astra-edited Qwen on the first task disappeared. Compared with leaving S untouched, each Qwen condition solved one additional new layout but lost two older cases. Astra as a direct robot editor solved a different new layout from S and lost an anchor. The two sampled panels have disjoint IDs. This is a within-ALTER practice transfer diagnostic with a shared robot base and overlapping broader anchor pools.

In total 108 episodes ran across two tasks and nine conditions. The native recheck confirmed 77 of 78 apparent successes. On the original robot in the spatial panel, the goal for anchor `libero_10:3:0:0` failed to persist through the recheck. All tables use strict results. The three Astra calls used a subscription alias. There were two independent inner contexts and one outer context. No direct API fee was measured.

## Evidence and limitations

- [Setup, equations and replay commands](recursive-qwen.md)
- [Development design](../artifacts/recursive-001/design.json), [promotion decisions](../artifacts/recursive-001/summary.json), [strict audit](../artifacts/recursive-001/final.audit.json) and [author verification](../artifacts/recursive-001/paired.json)
- [Frozen transfer identities](../artifacts/recursive-gs1-001/freeze.json), [transfer plan](../artifacts/recursive-gs1-001/plan.txt) and [task inputs](gs1-transfer.md)
- [Transfer scores](../artifacts/recursive-gs1-001/summary.json), [strict rechecks](../artifacts/recursive-gs1-001/final.json) and [paired action and weight comparisons](../artifacts/recursive-gs1-001/paired.json)
- [211 passing tests](../artifacts/recursive-001/tests-final.log) and [separate two-paper readiness blockers](../artifacts/recursive-001/doctor.json)

The earlier three-case pilot used different layouts and a different robot operator. It cannot isolate the effect of adding input moments. In this study the richer solver was supplied to every model. No seven-tool ALTER reproduction, native SmolVLA or WISP benchmark, SFT comparison, statistical superiority or priority claim follows from these runs.

There are two new layouts per task, a single greedy Qwen response per role, and one underlying robot base. A one-layout change moves a tier rate by 50 percentage points. The original Qwen target score already reached the maximum on the development task. Under the registered strict target-gain rule no candidate could pass. No fraction of an Astra gap closed is defined when base Qwen already meets or exceeds Astra on target success.

## Next experiment

Use a larger prespecified development panel, separate selection layouts, and a locked unseen task family. Register two ways to improve before collecting outcomes. Require either higher target success at equal or better retention, or higher retention at equal or better target success. Keep the two retention tiers distinct. Report every rejected child. Include an editor-free solver with fixed constants and a ridge-only intervention to isolate the contribution of model decisions. Compare the self and frozen-parent authors on multiple common starting checkpoints, measuring how often choices diverge. Never select a release using the transfer outcomes above.
