# Does the frozen Qwen robot editor transfer to six more tasks?

**Executable editing transferred. A consistent improvement in robot success remains unproven.** With no examples at inference, frozen Qwen produced 12 valid edits out of 12. It completed 59/72 trials, one more than the unchanged robots and two fewer than direct Astra. Across both panels using these exact Qwen weights, frozen Qwen and unchanged SmolVLA each completed 92/108, with six recoveries and six regressions. Astra completed 96/108. We kept the editor experimental.

## Experiment

We used the [same frozen Qwen3.5-9B](rewrite.md) as in the three-task confirmation. Its layer 30 and output-row replacements stayed fixed. Each proposal edits the weights of a separate SmolVLA policy. Every rollout starts from the original policy with just the assigned edit applied. There is no recursive update to Qwen here.

The six task IDs were excluded from editor fitting and earlier transfer panels. Both SmolVLA checkpoints may have encountered these tasks in pretraining. Plate pushing and stove activation broaden the behavior beyond pick-and-place. All tasks remain in LIBERO, with the native simulator completion criterion.

Each editor received the instruction, checkpoint identity, tensor information and two unchanged-policy rollout summaries from starts 7 and 8. We ran one proposal per task and checkpoint on starts 21–26, with no retries or selection on test results. Base Qwen with examples received six additional verified examples. The frozen editor received none. Local decoding was greedy with a 160-token cap. The direct GPT-6.3 Astra service had a different decoding budget and tools disabled. The bounded tensor language and token limit constrain what these results say about general coding ability.

## Outcomes on the six additional tasks

The run included 24 feedback rollouts and 360 scored rollouts. Each checkpoint column counts successes over 36 starts. Gains and losses compare the same starts against the unchanged policy.

| Condition | Valid programs | HuggingFaceVLA | LeRobot | Total | Gains / losses | Mean jitter |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | — | 29 | 29 | 58 | — | 0.03858 |
| Fixed padding removal | — | 27 | 31 | 58 | 5 / 5 | 0.02920 |
| Base Qwen | 0/12 | — | — | No rollouts | — | — |
| Base Qwen with examples | 12/12 | 27 | 31 | 58 | 4 / 4 | 0.03655 |
| Frozen Qwen | 12/12 | 28 | 31 | 59 | 5 / 4 | 0.03112 |
| Direct Astra | 12/12 | 29 | 32 | 61 | 6 / 3 | 0.03851 |

Ten base programs had incomplete syntax. Two failed the tensor interpreter's operation or name checks. Invalid proposals generated rejection receipts only. Mean action jitter fell by about 19% for frozen Qwen relative to unchanged. Fixed padding removal achieved the lowest jitter. Episode duration and outcome can affect this secondary measure.

| Task (12 starts each) | Unchanged | Fixed padding | Qwen with examples | Frozen Qwen | Astra |
|---|---:|---:|---:|---:|---:|
| Goal 5 · Push plate in front of stove | 11 | 12 | 12 | 12 | 12 |
| Goal 7 · Turn on stove | 12 | 12 | 12 | 12 | 12 |
| Object 5 · Tomato sauce into basket | 10 | 9 | 6 | 7 | 8 |
| Object 8 · Chocolate pudding into basket | 11 | 11 | 11 | 11 | 11 |
| Spatial 6 · Bowl beside cookie box onto plate | 8 | 7 | 9 | 10 | 8 |
| Spatial 9 · Bowl on cabinet onto plate | 6 | 7 | 8 | 7 | 10 |

The two non-grasp tasks left just one failure to recover. Every valid editing condition recovered it. The clearest trade-off was between the two bowl tasks and the tomato sauce task. Frozen Qwen gained three net completions across the bowl tasks and lost three on tomato sauce, all on HuggingFaceVLA. On LeRobot, all 36 frozen Qwen action trajectories matched the fixed padding control exactly.

Directly paired against Astra, Qwen succeeded alone on three starts and failed alone on five. Against fixed padding it gained three and lost two. Starts share programs, and both checkpoints share scenes. Pooling the two checkpoints by task, frozen Qwen improved three tasks, tied two and worsened one versus unchanged. An exploratory two-sided exact sign test across four non-tied tasks gives p = 0.625. The tasks were deliberately selected and the sample is small. These results establish neither superiority nor equivalence.

## Combined evidence with the same editor

| Condition | Earlier 3 tasks | Additional 6 tasks | All 9 tasks |
|---|---:|---:|---:|
| Unchanged | 34/36 | 58/72 | 92/108 |
| Fixed padding | 33/36 | 58/72 | 91/108 |
| Qwen with examples | 34/36 | 58/72 | 92/108 |
| Frozen Qwen | 33/36 | 59/72 | 92/108 |
| Direct Astra | 35/36 | 61/72 | 96/108 |

The [earlier confirmation](rewrite-confirm.json) used the same two tensor replacements. The preceding single-tensor experiment is excluded. Frozen Qwen generated 18/18 executable programs across the two panels, while base Qwen without examples generated 0/18. The fixed padding control reproduced every LeRobot trajectory across both panels.

## Did Qwen use the feedback?

All 12 frozen Qwen programs exactly matched a program from the six fitting examples. On LeRobot all six zeroed the input projection columns beyond the seven active channels. On HuggingFaceVLA four multiplied those columns by 0.70. The other two multiplied them by 0.85 and added 0.045 to the gripper output bias.

After generating all main proposals, we exchanged the two tasks’ rollout summaries within each suite and checkpoint while keeping each instruction unchanged. The frozen model switched programs for both goal and both object prompts on HuggingFaceVLA. It kept the original programs on the two spatial prompts and all six LeRobot prompts. These 12 diagnostic proposals were never deployed. This demonstrates sensitivity to the supplied numbers in four cases. Whether those switches helped remains untested.

## Reproduction

The [results](expanded-results.json) include per-start observations, program text, hashes, paired changes and action trajectory digests. The [queue](../scripts/expand_jobs.py) binds each receipt to a suite, task, start and seed. The [editor](../scripts/expand_edit.py) verifies the previous frozen artifacts. The [reporter](../scripts/expand_report.py) checks prompts, revisions, executed programs and initial states.

On the [staged server](libpatch.md) with the original rewrite-001 and rewrite-002 artifacts, both robot checkpoints, two GPUs and Astra access, use a fresh directory name.

```bash
PYTHONPATH=/tmp/dc_deps EXPAND_RUN=expand-002 bash scripts/run_expand.sh
```

The recorded run executed the same stages individually and added GPU 1 rollout workers after inference. The launcher uses GPU 0 for all simulation. Fresh service outputs can vary. The public records support offline checks without access to the local weights.
