# Learning to Edit Robot Policies Through Recursive Weight-Space Programming

## Autonomous robot editing pilot

The question is whether a frozen editor can diagnose a robot failure, choose the weights to change, test its numerical program and revise it. The [earlier direct Qwen interventions](rw-pilot.md) were frozen before this experiment. Here Qwen and Astra write robot edits. We performed no additional Qwen training and no checkpoint selection. This is an exploratory test of the inner loop.

**Result.** When allowed to abstain, every Qwen condition left the robot unchanged on both tasks. Direct Astra produced two effective repairs for Panda Lift and failed to improve the ALTER position swap. The second task provides a useful limit on the Lift finding. None of these scores demonstrate a transferable advantage from editing Qwen.

The study logged 1,976 simulated episodes across the Lift experiments (1,960) and ALTER experiments (16), excluding a 16-episode Lift smoke test. Many episodes reuse the same program or scene. They are not independent tests of editor skill.

On [ALTER](autoalter.md), the unmodified adapter and all Qwen abstentions scored 1/2 on the second pair. Astra changed all 130 B matrices and scored 0/2. In a second run requiring an edit, all eight Qwen replies failed instruction validation. Their fallback scores belong only to the unchanged policy. Strict scoring initially rejected the two-case panel because the legacy checker expected six cases. The revised two-tier checker verified the original records without repeating rollouts.

### What ran

| Setting | Robot task and failure | Model access | Evaluation |
|---|---|---|---|
| Robosuite Panda Lift | Lift a cube after either a displacement-sensor bias or an X motion offset | All six MLP tensors addressable, read actual numeric slices, author numerical transformations | Fresh paired shifted and original scenes, 12 pairs per fault |
| [ALTER on LIBERO](autoalter.md) | Place a black bowl on a plate after a position swap and retain a prior spatial task | Numerical samples and norms for all 130 pairs of pi0.5 adapter factors, continuous gains per range and rank channel | Two existing practice layouts for feedback, two other reused layouts for the final decision |

Both are simulations with independently executed robot policies. These are controlled adaptations of [Sim-to-Real Policy Repair](https://arxiv.org/abs/2612.17806) and [ALTER](https://arxiv.org/abs/2612.16706). The editor has a bounded instruction language. It cannot run arbitrary Python or change the evaluator. The [SmolVLA asset limitations](hf-grasp.md) and [WISP integration limits](suite-assets.md) remain.

### Lift protocol

Each author sees the same original policy, shapes, RMS values and five entries per tensor plus summaries from four paired baseline episodes per condition. Observations include normalized perceived displacement, phase, commanded and applied actions and resulting cube height at four times. The actuator discrepancy is visible in the logs. The prompt omits the fault identity, its injected parameters and the repair formula. The two faults are a [23, −16, 2] mm sensor bias with 1 mm Gaussian noise, and a +0.52 offset to the first normalized motor command before clipping.

1. Request up to four numerical slices of up to 256 values each. An invalid read consumes its slot.
2. Author a program with at most 12 instructions on any scalar, row, column, vector or matrix. An instruction adds, sets, scales or adds a scaled equal-shaped slice. The compiler checks types, indices, shape, finiteness and displacement before saving the float32 policy. The maximum absolute change is 2 and the L2 limit is 20.
3. Simulate the patch on the practice pairs. The author sees its first program and practice outcomes, or a validation error. Generate a complete replacement from the same original policy. The final submission is binding even if the first scored better.
4. Run the second program on practice scenes for reporting and lock it for the separate test. An invalid submission receives no test episodes. A valid empty program runs as the original policy when permitted. No test outcome reaches any editor. Recompute controller actions and success from saved inputs and trajectories and check paired initial states, seed schedules, tensor reconstruction and hashes. Success requires cube z above 0.84 m at step 100.

Qwen3.5-9B runs greedily with thinking disabled, up to 160 tokens per inspection and 384 per edit. Direct Astra uses GPT-6.3 Astra through separate no-tool subscription calls. The number of interactions is matched. Internal inference budgets and token accounting differ. The authors include original Qwen, Q1, the self and Astra-authored children of Q1, a shuffled Qwen weight intervention and random Qwen gains. The frozen-parent child has the same tensor digest as the self child and adds no independent comparison. Scores for a shared checkpoint are never counted as independent evidence.

### When abstention is allowed

[Original study evidence](autonomous-lift-results.json) includes 768 episodes across the baseline, both rounds, controls and final tests. A separate 16-episode simulator smoke run reused practice seeds and is excluded. Each pair gives shifted successes followed by original successes, each out of 12.

| Method | Sensor | Motor |
|---|---:|---:|
| Unchanged policy | (1, 12) | (0, 12) |
| All six Qwen conditions | (1, 12) | (0, 12) |
| Direct Astra | (12, 12) | (12, 12) |
| Full empirical correction | (12, 1) | (12, 8) |
| Half empirical correction | (11, 12) | (10, 12) |

All Qwen versions returned empty inspection lists and empty edits. The empty reads failed validation. The edits were valid abstentions. Astra read three input columns and the first bias for the sensor fault. Its program changed 1,024 values by shifting that bias and rescaling three input columns. For the motor fault it inspected the X output row and output bias. It scaled the X row by 3.2 and set the X bias to −0.1636864, changing 257 values. It repeated both initial solutions after successful practice. This study cannot isolate a benefit from revision.

The empirical controls use the initial difference in normalized displacement to shift the input bias and the difference between commanded and applied motion at step 39 to shift the output bias, at full or half strength. These estimates use the practice observations. Clipping can affect them.

### Random robot-weight control

Shuffling the self arm's zero update leaves the robot unchanged. We therefore ran a [separate exploratory check](al-random.json) with three signed permutations of Astra's actual deltas within each tensor on 12 more paired scenes per fault. Each perturbation matched the original number of stored changes and L2 magnitude within rounding. No additional author calls were made. Astra again recorded 12 shifted and 12 original successes on each fault. Shuffled sensor edits achieved 5, 2 and 0 shifted successes. Shuffled motor edits achieved 0, 0 and 1. The last motor permutation also reduced original successes to 1/12. This 240-episode sensitivity test does not estimate the success probability of a random search.

### Separating interface failure from failed repair

After observing the empty arrays, we required all authors to supply a valid nonempty read and an actual stored weight change. This [second run](al-active-results.json) used a structured JSON object and fresh seeds. Every Qwen inspection was rejected, so **no Qwen test score exists for that run**. [Greedy replay of both base Qwen reads](al-replay.json) reproduced malformed JSON. Raw model responses were not retained. Astra and the half correction each achieved 12/12 shifted and 12/12 original successes on both faults. This run used 240 episodes.

The [plain-text inspection follow-up](al-simple-results.json) required a real edit and allowed one literal selector. A failed read would consume the call and return no extra values. We kept the structured edit format. This exploratory change followed the inspection failures and used a third seed cohort. Changes across runs combine interface and scene effects. All 12 Qwen inspections succeeded, 9 of 12 first proposals and 11 of 12 final proposals were valid. The sole invalid final program supplied malformed instructions for the Astra-edited Qwen motor trial. This run used 712 episodes. The design file binds the executed simulator under two keys because the follow-up replaces the active simulator path. Both refer to the same executed file.

| Plain-text follow-up | Sensor shifted | Sensor original | Motor shifted | Motor original |
|---|---:|---:|---:|---:|
| Unchanged | 2 | 12 | 0 | 12 |
| Qwen base, Q1, self, shuffled Qwen step, random gains | 2 | 12 | 0 | 12 |
| Astra-edited Qwen | 2 | 12 | invalid | invalid |
| Direct Astra | 12 | 12 | 12 | 12 |
| Full empirical rule | 12 | 2 | 12 | 7 |
| Half empirical rule | 12 | 12 | 11 | 12 |
| Randomized self-authored robot patch | 4 | 12 | 0 | 12 |

All entries count successes out of 12. For the sensor error, self-edited Qwen inspected column 6 of W2, set W2[6,0] to 0.5 and then also zeroed b2[6]. Those entries control the gripper. Astra shifted the input bias using three measured input columns. On the motor problem, self-edited Qwen submitted an invalid four-field add, then corrected the syntax and added 0.00469 to column 6 of W2. Astra scaled the first output row and changed the corresponding bias. The traces suggest a localization problem even after the formatting issue was resolved. Two faults on one actor cannot establish a general ranking.

The most useful next test is to separate diagnosis, tensor selection and numerical patch synthesis. Score each using independently generated faults on new policy checkpoints. Include a reference tensor location as an explicit ablation. Requiring a nonempty edit is suitable for diagnosis of capability but can damage healthy policies.

### Reproduce and audit

The commands below use prepared project environments, the original Lift actor and pinned [rw-001](rw-pilot.md) checkpoint files. Use new directories. Each Lift study uses six independent Astra subscription calls. Costs in dollars are unavailable. The random control needs no additional model inference. The [ALTER runbook](autoalter.md) covers the second family. Keep the optional and required settings separate.

```bash
set -e
p=.venv-train/bin/python
s=.venv-simrepair/bin/python
d=artifacts/al-NEW
"$p" scripts/al_run.py "$d"
"$p" scripts/al_receipt.py "$d" "$d/results.json" optional
"$s" scripts/al_random.py "$d-random" "$d/results.json"
"$p" scripts/al_active.py "$d-active"
"$p" scripts/al_receipt.py "$d-active" "$d-active/results.json" active
"$p" scripts/al_simple.py "$d-active" replay "$d-active/replay.json"
"$p" scripts/al_simple.py "$d-simple" run
"$p" scripts/al_simple.py "$d-simple" audit "$d-simple/results.json"
```
