# Can a frozen Qwen editor repair two robot policies?

**Do not promote an editor.** On ALTER, self-edited and parent-edited Qwen produced identical robot weights. They scored highest overall by removing all 126 expert updates. This recovered old skills while discarding most of the new task performance. Of the valid editor programs, only direct Astra matched the unchanged adapter’s new-task success count while increasing both retention counts.

## Strict evaluation on fresh GS1 practice scenes

| Editor or control | New swap /6 | Original /6 | Object /6 | Total /18 | Wins / losses vs S |
|---|---:|---:|---:|---:|---:|
| Unchanged S | 3 | 2 | 2 | 7 | 0 / 0 |
| Uniform 0.8 | 2 | 3 | 3 | 8 | 4 / 3 |
| Base Qwen | 2 | 3 | 2 | 7 | 4 / 4 |
| Q1 | 1 | 4 | 4 | 9 | 5 / 3 |
| Shuffled second step | 1 | 4 | 4 | 9 | 5 / 3 |
| Q1 self-revised | 1 | 6 | 5 | 12 | 8 / 3 |
| Frozen-parent revision | 1 | 6 | 5 | 12 | 8 / 3 |
| Astra-revised Qwen | — | — | — | Invalid | — |
| Direct Astra | 3 | 4 | 4 | 11 | 7 / 3 |

We ran 42 development and 108 evaluation episodes. Q1 and the shuffle control produced the same policy. Self and parent also matched each other. Those two pairs make six distinct evaluated policies including controls. Self gained four scenes and lost three against direct Astra (exact paired p = 1). Against base Qwen it gained seven and lost two (p = 0.180). Direct Astra gained seven and lost three against S (p = 0.344). Two of S’s three successful swap scenes remained successful with direct Astra. Self lost all three and solved a different one. The total score alone rewards sacrificing the new skill because two of three tiers measure retention.

For a follow-up, include the deterministic all-zero expert control and the unadapted backbone. Require preservation of the new skill alongside retention, with the tolerance and uncertainty rule set before evaluating on new tasks. Include cases in which the correct intervention is to leave weights alone. Test whether choices change when the evidence changes. No such gate was retroactively applied here.

## What changes

There are two networks in each experiment. We load the same frozen Qwen3.5-9B editor variants from the [previous direct weight study](program-teaching.md). Each produces one numeric program. A checked compiler applies that program to a fresh robot checkpoint. Only the robot runs during closed-loop evaluation. Direct GPT-6.3 Astra gets the same user prompt through a separate, tool-disabled subscription call. Service instructions, decoding and compute differ, so this compares deployment paths at equal proposal count.

Q1 is the original direct edit of the layer 31 MLP down projection. For the second step, Astra supplied examples and a solver wrote new BF16 weights. Astra, frozen parent Qwen, or Q1 itself chose the strengths. “Self” means Q1 authored those strengths with teacher demonstrations and an external solver. It is limited recursive authorship. These variants were learned on earlier sensor and motor repairs. No additional training or new Lift episodes enter this study. A direct Astra proposal does not pass through Qwen.

All editors had one attempt. Invalid outputs are reported separately. A zero multiplier removes an update. It does not restore weights outside the edited group. For identical compiled policies, the GS1 comparison shares one set of episodes and counts those results once when reporting compute.

## ALTER on LIBERO

We used the [GS1 release inputs](gs1-transfer.md) and π0.5 v044 with the trained rank-32 S adapter. The new task puts the bowl on the stove after a position swap. The original goal tests the old layout. Two object tasks provide a narrow retention check. We used the practice plan only. Within each tier we excluded the earlier six GS1 starts and repeated noise variants, took two distinct scenes for development and reserved the next six for evaluation. Anchors also occur in the wider SS0 practice plan.

For each of 126 expert modules the effective weight is W + gBA. Each gain applies to one family and six consecutive layers. There are three depth ranges and two families. Four time and action projections stay unchanged. Each intervention sets one gain to zero and the remaining five to one. Each editor receives the paired binary outcomes below and chooses six gains in [0, 1.5]. The uniform control uses 0.8 everywhere. No per-scene selection is allowed.

| Development intervention | Swap /2 | Original /2 | Object /2 |
|---|---:|---:|---:|
| Unchanged S | 0 | 1 | 1 |
| Remove attention 0–5 | 1 | 1 | 1 |
| Remove MLP 0–5 | 1 | 1 | 1 |
| Remove attention 6–11 | 1 | 1 | 2 |
| Remove MLP 6–11 | 1 | 1 | 2 |
| Remove attention 12–17 | 2 | 1 | 1 |
| Remove MLP 12–17 | 0 | 0 | 0 |

The late attention intervention helped on both development swaps. It also changed **which** anchor succeeded. Late MLP removal lost both previous successes. These are effects of whole groups conditional on the rest of S. They cannot establish which single tensor matters or predict interactions between edits. The direct Astra proposal used 0.1 for late attention and 1 for late MLP. Every valid Qwen proposal used 0 for late MLP.

The runner verifies all 260 PEFT tensors on each load, resets the policy per episode, checks the same seeds and initial observation hashes across workers, and rechecks successful terminal states with the upstream strict predicate. The primary score is strict successes out of 18 with equal tier weighting. The [machine-readable report](gs1-blocks.json) includes the paired programs, initial conditions, action digests and outcomes. Exact two-sided McNemar values are descriptive only. They are unadjusted across arms and assume independent discordant pairs, a questionable assumption with repeated tasks. This restricted experiment cannot estimate performance on ALTER's full tool interface or official held-out benchmark.

## SmolVLA on SO-101

This [cube-on-tray simulator](so101-rollout.md) uses a separate public checkpoint. It does not establish reproduction of the yellow-block experiment in *Patch, Don’t Retrain*. We provided the three fixed-placement development summaries, including the separate post-trial hold. Each model chose one gain in [0.9, 1.1] per physical row of the 32 × 720 action output matrix. These change the flow velocity inside every denoising step. All biases, padded rows and other parameters stay frozen.

Seed 3 through 8 each defines a new cube placement, tray placement and flow noise. Each center moves independently within ±25 mm on each horizontal axis using Python's seeded random generator. Using one noise seed per placement leaves both sources of variation coupled. We verify the initial centers, original matrix digest and constant edited digest across trials. The primary criterion requires full cube containment, tray contact and no other cube contact at the final 30 sampled ticks of 750. The subsequent hold is diagnostic only. See [the complete paired records](so101-edit.json).

The unchanged policy, base Qwen, Astra-revised Qwen and direct Astra each scored **0/6**. The self revision returned an invalid program and received no rollouts. All 24 scored episodes had zero consecutive qualifying samples at cutoff and none passed the hold. Cutting the required duration alone would therefore leave the result unchanged. This panel provides no ranking. It lacks a successful reference policy under these changed placements, separate retention tasks and paired development interventions on the projection rows. Before another editor comparison, establish a range of placements with repeatable successes and failures on independent calibration seeds, then freeze new evaluation placements and multiple flow seeds.

## Why did the teacher revision fail on GS1?

Astra directly produced a usable policy. As a teacher it had a different job, supplying examples and strengths for an earlier repair task. The [frozen revision](program-teaching.md) changed 45,835,596 BF16 entries relative to Q1, with a step norm of 7.78. The original Q1 edit had norm 0.78. Size alone cannot explain performance.

In a [post hoc check](teacher-transfer-check.json) we interpolated the layer 31 down projection from Q1 toward the Astra revision, holding the other weights and the prompt fixed. We decoded once at each point. The GS1 output at 0% matched Q1. At 25% and 50% it was an all-zero program. At 75% and 100% it failed JSON parsing. All five SO-101 outputs parsed and stayed within bounds. This shows task-dependent sensitivity to the same weight change. It does not identify a particular neuron, prove an optimal strength or show that the teacher generally fails. At the invalid endpoint we checked token count and validity. The earlier run did not store the malformed text, so identical wording cannot be verified. No interpolated checkpoint was deployed or selected.

## Reproduction on the staged server

Use a fresh output location. The scripts reserve artifacts/gs1-blocks and artifacts/so101-edit and refuse to overwrite earlier evidence. The previous editor freeze and model weights are required locally. Follow the [GS1 staging notes](gs1-transfer.md) and [SO-101 setup](so101-rollout.md). For an automated rerun after staging, use `bash scripts/run_robot_transfer.sh "$work/sim"`. This generates new reports under artifacts and leaves the committed reports intact. It uses the configured subscription for two direct Astra calls. The original run executed the stages individually.

For individual reproduction, keep the three fixed-scene logs as simsettle0.log through simsettle2.log in the directory named by LOGS. Use the Python environments from the corresponding studies. Run the subscription calls serially. New Astra calls can vary.

```bash
set -e
.venv-alter/bin/python scripts/gs1_blocks.py
.venv-alter/bin/python scripts/gs1_transfer.py dev editors probe
.venv-alter/bin/python scripts/gs1_report.py
.venv-train/bin/python scripts/so101_edit.py init "$LOGS"
.venv-train/bin/python scripts/so101_edit.py astra
.venv-train/bin/python scripts/so101_edit.py qwen
export OMP_NUM_THREADS=3 LP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
.venv-sim/bin/python -B scripts/so101_panel.py batch "$work/sim" source astra base teacher self
.venv-sim/bin/python scripts/so101_report.py
.venv-train/bin/python scripts/teacher_transfer_check.py
```

The measured run launched development separately on GPUs 0 and 1 with the same arm split as the launcher. The SO-101 source and direct Astra jobs ran as a separate CPU batch. Use a clean working copy without the two generated report JSONs for regeneration. The [asset review](suite-recheck.md) records remaining requirements for WISP and Targeted Repair.
