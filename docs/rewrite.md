# From valid Qwen programs to robot success

**One frozen Qwen3.5-9B produced valid SmolVLA edits for all six task and checkpoint pairs without teaching examples at inference. Its edits completed 33 of 36 trials. The unchanged robots completed 34 and direct Astra completed 35.** This is progress in writing executable code. We have no evidence of better overall robot performance and have not promoted the editor.

## Confirmation with one frozen checkpoint

Each entry under a robot checkpoint counts 18 paired test starts. Each of three tasks contributed six starts on each robot. The same Qwen weights were used throughout. The [confirmation records](rewrite-confirm.json) include programs, first-stage provenance, selection parameters, prompt hashes and outcomes.

| Author or control | Executable programs | HuggingFaceVLA | LeRobot | Total | Gains / losses vs unchanged |
|---|---:|---:|---:|---:|---:|
| Unchanged | — | 18 | 16 | 34 | — |
| Fixed padding removal | — | 16 | 17 | 33 | 1 / 2 |
| Base Qwen, no examples | 0/6 | — | — | No rollouts | — |
| Base Qwen with six examples | 6/6 | 17 | 17 | 34 | 1 / 1 |
| Frozen revised Qwen, no examples | 6/6 | 16 | 17 | 33 | 1 / 2 |
| Direct Astra | 6/6 | 18 | 17 | 35 | 1 / 0 |

The confirmation tasks were placing the bowl on the cabinet, putting the barbecue sauce in the basket, and placing the bowl next to the ramekin on the plate. These are additional task IDs in the existing goal, object and spatial suites. The original pretrained policies may have seen them. No claim is made about generalization to new robot architectures or new task families.

Revised Qwen solved 11/12 per task. It recovered LeRobot cabinet start 23 and lost HuggingFaceVLA cabinet start 24 and basket start 22. The latter two also distinguish it from direct Astra. On LeRobot all 18 trajectories matched fixed padding removal exactly. On HuggingFaceVLA none matched that control, but the total success count was the same. Every generated program reproduced a teaching program verbatim. This could reflect schema and program recall. It does not establish new program synthesis or robust diagnosis of individual failures.

For a fair reading, ordinary Qwen's six invalid submissions had no simulator outcomes. It succeeded with the six in-context examples. This shorter, single-attempt, 160-token local interface is different from the [previous two-round interface](libpatch.md). No evidence supports attributing the change in base Qwen validity across studies to model weights.

## Why the old edits failed

The [first study records](rewrite-first.json) include both the original-prompt replay and 180 new paired training-task interventions. The first-round prompts matched across prior arms. We substituted one stored layer 31 MLP down-projection matrix at a time into the original Qwen. The probability of generating a digit first was approximately 0.001% on the original and below 0.001% on Q1. It rose to 80.36% and 88.39% after the Astra-assisted revision. We reproduced the archived digit-heavy prefixes and restored the original probabilities by putting the original matrix back. This isolates an effect of the complete revision on these prompts. It does not identify a single responsible token weight or implicate Astra's own ability to edit robots.

Self-revised Qwen changed the robot's action output projection aggressively. We tested those operations alone, keeping other robot tensors unchanged on nine new starts per checkpoint.

| Isolated intervention | HuggingFaceVLA | LeRobot | Total /18 |
|---|---:|---:|---:|
| Original | 8 | 8 | 16 |
| Action output ×0.30 | 0 | 0 | 0 |
| Action output ×3.33 | 0 | 1 | 1 |
| State projection ×0.80 | 5 | 8 | 13 |

The 3.33 factor was applied to the original robot. It could not undo the preceding 0.30 proposal because each proposal restarts at the original weights. Both extreme factors raised jitter substantially. The state-only control was less disruptive.

## Building and testing the new editor

1. **Verify programs in simulation.** On the original three LIBERO tasks, use starts 4–6 and ten interventions per robot, including controls and decompositions. Admit an edit only with at least one success, no lost successes, and either a gain or at least 5% lower mean jitter. Select by successes then lower jitter. Of six selected examples, two improved completion and four retained all successes while smoothing commands. Four examples were the identical padding rule. No previous final scores entered fitting.
2. **Localize the write.** Start from unmodified Qwen. At each correct answer prefix, substitute one MLP output from a run that also received the verified solution. Measure the change in next-token negative log likelihood. Test zero-based layers 7, 15, 19, 23, 27, 29, 30 and 31. Layer 30 had the largest average reduction, 0.319 nats per token. Layer 31 made the loss worse by 0.636. This measures a causal effect on solution prediction under supplied prefixes. It cannot identify a general robotics reasoning circuit.
3. **Write a direct update.** Use a ridge solve to approximate the measured activation differences at layer 30 while limiting movement on four unrelated prompts. Select the lowest training loss with mean first-token guard KL at most 0.05. The BF16 replacement changed 48,089,175 coefficients. Training loss fell from 1.863 to 1.497 but exact free generation was 0/6.
4. **Preserve the first experiment.** Freeze the layer-only editor. On wine bottle to cabinet, salad dressing to basket and center bowl to plate, it produced one valid program in six requests. That program succeeded 6/6 where the original also scored 6/6. Five submissions ended with incomplete expressions. Base Qwen had zero valid programs, in-context Qwen scored 34/36, the original policies 34/36, padding 31/36 and Astra 35/36.
5. **Add a separate output correction.** The missed training programs motivated an additional experiment. Using only the same six verified programs and 114 teacher-forced token positions, solve for changes to 27 rows of the untied output matrix. The target raises a deficient correct token relative to its strongest rival. Penalize drift at the four guard prompts. All three tested margins reproduced 5/6 programs. The KL tie-break selected margin 8 by a negligible difference. The second update changed 97,019 BF16 values. Neither update used gradient training.
6. **Freeze again before confirmation.** Apply both direct changes to the same original Qwen, using a new disjoint panel. There is no prompt example for the edited arm, no retraining, no per-task weight change and no retry. The two panels differ, so their score difference cannot estimate the readout correction's effect by itself.

## Scope and audit

Both transfer panels used original-policy observation starts 7 and 8, then test starts 21–26 per task. Feedback includes success, steps, jitter, travel, gripper aperture and closure summaries. One program per robot and task runs on all six paired test starts. A tool-disabled GPT-6.3 Astra subscription served as the direct comparison. Its decoding budget differs from local greedy generation. Small repeated samples, high baseline success, and possible exposure during original policy training limit inference.

The experiment ran 534 simulator episodes including 180 for training evidence, 24 observation runs and 330 scored runs. Invalid programs had no rollouts. Reviewers verified original tensors, paired states, prompts and checkpoint hashes. The original driver check resolved a prior run's identical simulator digest in part of the pipeline. We separately rechecked every recorded receipt against its own run's pinned simulator digest. A queue lock was added after the first transfer process launched. All 144 editor requests on that panel matched their original calls. No collision was observed.

## Local deployment and reproduction

The frozen checkpoint is a pair of direct replacements on the verified base. The server holds `artifacts/rewrite-001/editor.safetensors` and `artifacts/rewrite-002/head.safetensors`, plus each directory's freeze.json. The [loader](../scripts/frozen_rewrite.py) checks the release, base, parent and tensor hashes. The weights remain local. We verified a clean reload by reproducing the HuggingFaceVLA barbecue-sauce program exactly.

```bash
CUDA_VISIBLE_DEVICES=1 .venv-train/bin/python scripts/frozen_rewrite.py artifacts/rewrite-002/hf/edited-object.prompt.json
```

For a separate run on the [staged LIBERO server](libpatch.md), the [launcher](../scripts/run_rewrite.sh) assumes the archived libpatch-001 development programs, pt-001 diagnostic weights, two GPUs and the configured Astra subscription. Set fresh REWRITE_RUN and CONFIRM_RUN names. The recorded run executed the stages individually. The launcher reruns the fitting and evaluation stages and can produce different service outputs.
