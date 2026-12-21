# Can Astra or Qwen repair a yellow-block grasp?

**No patch passed the independent check.** This reconstructed MuJoCo task uses the paper's lift objective and a different starting policy. The arm rarely reached the block. Of 60 evaluation episodes the unchanged policy made gripper contact in two. Its largest observed rise was 5.85 mm, far short of 50 mm. The evidence cannot determine whether Astra matches Claude.

The [original study, sections III and IV](https://arxiv.org/html/2612.10458v1) reports 15/60 successes before editing and 49/60 after a chain of ten edits developed with Claude Opus 5.5. Its SmolVLA was fine-tuned for 6,000 steps on 20 yellow-block demonstrations. The [release audit](grasp-release.md) located the first author's interactive companion and editing toolkit. We could not verify the actual weights, demonstrations, simulator calibration, or original scene splits. We used a [public SO-101 checkpoint](hf-grasp.md) trained for a different task. Scores across those setups cannot be compared as a model ranking.

## Measured outcomes

The [recorded programs and per-episode evidence](yellow-results.json) cover 208 robot rollouts. Development used 48, the independent check used 40, and evaluation used 120. Four program rejections consumed no robot rollouts. Each development and check panel paired four distinct placements under two lighting conditions. The evaluation used 30 separate placements with shadows both on and off. A pair shares the placement and noise seed.

| Candidate | Valid proposals | Development success | Check success | Check contacts | Check jitter |
|---|---:|---:|---:|---:|---:|
| Unchanged | — | 0/8 | 0/8 | 0/8 | 1.436 |
| Published padding intervention | — | 0/8 | 0/8 | 0/8 | 1.596 |
| Direct Astra, second proposal | 2/2 | 0/8 | 0/8 | 0/8 | 1.276 |
| Base Qwen, first proposal | 1/2 | 0/8 | 0/8 | 0/8 | 1.427 |
| Astra-revised Qwen | 0/2 | Invalid | — | — | — |
| Self-revised Qwen, second proposal | 1/2 | 0/8 | 0/8 | 2/8 | 1.691 |

Contacts count episodes with any gripper–block contact. Jitter is the mean absolute second difference across all six clipped commands and the full 540-tick trajectory. The first Astra proposal scored 0/8 with jitter 1.424 on development. Its revision changed 5,094 weights, including the visual patch projection bias and physical flow outputs. It reduced jitter by 11.1% on the check panel. The self revision brought the gripper site closer on average (5.10 cm versus 7.17 cm) but increased jitter and achieved only 6.73 mm maximum rise. Its comment incorrectly claimed a drop after a successful hold. Treat generated diagnoses as unverified hypotheses.

Only the two predetermined controls reached the separate evaluation panel. Both scored 0/60. Zeroing the 26 auxiliary input columns changed 18,720 entries and increased mean jitter from 1.441 to 1.609. This is a transfer test of one published operation. No editor received that implementation or those evaluation scores. No editor was assigned a score on unrun scenes.

## What ran

- The [scene](../scripts/yellow_sim.py) uses a yellow 34.9 × 28.6 mm block with assumed height 60 mm, no tray, a fixed starting arm posture and the alternative collector's camera settings. Positions are sampled uniformly in x from 325 to 375 mm and y from 175 to 225 mm. The simulator retains its own physics. The prompt is “Pick up the yellow block”. Success requires the block center to rise at least 50 mm above its initial height for 30 consecutive control samples during an 18-second episode at 30 Hz. Contact is recorded separately. Two RGB streams, joint state, 50-command chunks and ten flow steps drive the policy.
- [Workers](../scripts/yellow_worker.py) restore changed tensors from an immutable copy. Editors receive a compressed tensor map, five first-forward activation summaries, and paired development outcomes. The [interpreter](../scripts/grasp_tensor.py) supports indexed assignments, arithmetic, reductions and outer products across named model parameters. It stages and verifies writes before committing them. No gradient updates, arbitrary Python execution, evaluator changes or new demonstrations occur. Programs can use up to 32 statements subject to memory and expression limits.
- [Astra and Qwen](../scripts/yellow_editors.py) each get two proposals. The revision receives its own first proposal and its outcomes or compiler rejection. Each revision restates its desired patch from the original robot. The comparison uses the [same frozen Qwen variants](program-teaching.md) trained on earlier tasks. Self means Q1 selected update strengths using teacher demonstrations. No new Qwen weight training took place. Qwen decoded greedily with a 480-token limit. Astra ran via an isolated no-tool subscription call with service-controlled decoding. Proposal counts match, compute does not.
- The [reviewer](../scripts/yellow_review.py) ranks valid proposals by development success, then lower jitter, then earlier proposal. Fresh scenes check the top one per editor. A patch must increase success, retain each prior success and lower jitter. The implementation checks both development and checker panels, while the design file specifies the checker condition. Here every candidate failed the checker success condition. No promotion was possible. An independent reviewer verified reconstructed parameter hashes, scene pairing and all 88 development and checker episode records. Saved command hashes and aggregate diagnostics do not support recomputing jitter from raw trajectories.
- This two-round pilot uses automatic probes, a numerical interpreter and deterministic review. The original study used a much larger agent-controlled search, more development placements, arbitrary offline probes and a persistent branching patch history. We have not reproduced that budget or matched the starting-policy skill.

## Diagnosis after selection

A separate [color and instruction check](yellow-diagnostic.json) re-ran the eight development episodes exactly and varied two factors. With the tray absent, the pickup instruction gave mean closest gripper-site distances of 6.54 cm for yellow and 5.98 cm for dark blocks. Changing to the original tray instruction gave 18.00 and 18.49 cm. No variant succeeded. These 32 runs do not enter the comparison.

[Restoring the tray](yellow-tray-diagnostic.json) for another 32 diagnostic episodes changed the result of the approach. The yellow block with the pickup instruction received gripper contact on 4/8 trials versus 0/8 without a tray. With the tray instruction and yellow block the mean closest distance fell from 18.00 to 7.60 cm. No block met the lift criterion in any of the four conditions. The effect of this extra object suggests dependence on scene context. These are repeated development placements. They cannot isolate a particular visual feature or establish success on new placements.

Before another comparative run, verify a yellow-grasp checkpoint with repeatable baseline successes and failures, camera and joint calibration, and independent placements. Add signed jaw-to-block offsets at closure and contact timelines to the editor feedback. Without a working baseline, a failure to lift cannot establish that one model is a worse weight editor.

## Running the staged pipeline

Follow [the SO-101 setup](so101-rollout.md) for the simulator revision, processors, offline caches, OSMesa and extra Python packages. Set YELLOW_SIM to the clean simulator checkout. The scripts rely on the staged alternative checkpoint, local frozen editor patches, two GPUs and the configured Astra subscription. From the repository root run

```bash
export YELLOW_SIM="$work/sim"
YELLOW_RUN=yellow-002 python3 scripts/run_yellow.py
```

The [launcher](../scripts/run_yellow.py) recreates workers, editors, checks and evaluation in a fresh directory. The recorded run used the same components individually and queued predetermined evaluation controls early. Selection read only development and checker results. The optional post hoc diagnostics use the original yellow-001 directory. New service calls can return different proposals.
