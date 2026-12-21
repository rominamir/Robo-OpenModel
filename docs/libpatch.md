# Editing SmolVLA on three LIBERO tasks using public demonstrations

**The fixed padding edit scored 23/24. The original policies, direct Astra and base Qwen each scored 22/24.** Gains and losses differed across tasks. Neither Qwen revision is ready to deploy. No checkpoint was promoted.

## Paired test results

Each task column is out of four. Gains and losses are relative to that checkpoint's original policy on exactly the same scenes. [All proposals, tensor digests, per-scene records and comparisons](libpatch-results.json) cover 84 development rollouts and 120 test rollouts. Setup checks and invalid proposals are excluded from the rollout count.

| Robot checkpoint | Editor or control | Stove | Basket | Plate | Total /12 | Gained / lost | Jitter |
|---|---|---:|---:|---:|---:|---:|---:|
| HuggingFaceVLA | Unchanged | 4 | 4 | 2 | 10 | 0 / 0 | 0.0431 |
| HuggingFaceVLA | Padding edit | 4 | 4 | 3 | 11 | 1 / 0 | 0.0345 |
| HuggingFaceVLA | Direct Astra | 4 | 4 | 3 | 11 | 1 / 0 | 0.0361 |
| HuggingFaceVLA | Base Qwen | 4 | 3 | 3 | 10 | 1 / 1 | 0.0532 |
| HuggingFaceVLA | Self-revised Qwen | 0 | 0 | 0 | 0 | 0 / 10 | 0.4307 |
| LeRobot | Unchanged | 4 | 4 | 4 | 12 | 0 / 0 | 0.0292 |
| LeRobot | Padding edit | 4 | 4 | 4 | 12 | 0 / 0 | 0.0223 |
| LeRobot | Direct Astra | 4 | 4 | 3 | 11 | 0 / 1 | 0.0329 |
| LeRobot | Base Qwen | 4 | 4 | 4 | 12 | 0 / 0 | 0.0615 |
| LeRobot | Self-revised Qwen | 0 | 0 | 0 | 0 | 0 / 12 | 0.6726 |

**Astra-revised Qwen** returned four invalid submissions across two rounds and two robot checkpoints. The strings contained numerical continuations without valid tensor assignments. It produced no deployable patch and received no rollout score. The self-revised editor produced executable programs. Its selected patches multiplied the full action output projection by 0.30 on HuggingFaceVLA and approximately 3.33 on LeRobot, along with other edits. Both failed on every test start. A selection rule that always submits a candidate can expose such failures. A deployment rule should allow abstaining.

Astra attenuated the auxiliary input columns and adjusted vertical and gripper output biases. On HuggingFaceVLA, Astra, base Qwen and the fixed edit all recovered spatial start 11. Base Qwen lost basket start 13. On LeRobot, Astra lost spatial start 13. The unedited LeRobot policy already solved every test episode. Only two of the 24 original trials offered room for a gain, and the same scenes repeat across policies. The exact paired p-value for the fixed control against the original is 1 on each checkpoint. The one-episode difference cannot establish superiority.

For a stronger follow-up, screen additional multi-stage LIBERO tasks on separate calibration starts, retain both solvable and failing cases, then freeze a larger paired test. Include the fixed control and require any Qwen update to pass a program-validity and skill-retention check on development tasks first.

## Task and demonstration match

We replaced the unmatched SO-101 checkpoint and yellow-block scene with two [verified SmolVLA checkpoints and compatible public LIBERO data](libpatch-assets.md). Both original policies succeeded on four of the six development starts. No new demonstrations or gradient updates were needed.

| Task | LIBERO ID | Public episode IDs | Frames |
|---|---|---|---:|
| Put the bowl on the stove | goal 1 | 392, 394, 395 | 318 |
| Put the alphabet soup in the basket | object 0 | 813, 818, 825 | 472 |
| Put the black bowl between the plate and ramekin onto the plate | spatial 0 | 1272, 1273, 1275 | 297 |

The editor saw [action summaries](libpatch-demos.json) from these nine demonstrations spanning 1,087 frames. They include action moments, timing of first closure and jitter. Three additional drawer demonstrations were verified during setup and excluded from the editor inputs. All 1,492 frames across twelve examples matched the [LeRobot mirror](libpatch-mirror.json) in the seven shared numerical columns. This check does not compare images. Both releases use the same global statistics. The LeRobot card names the dataset. The HuggingFaceVLA checkpoint has matching statistics but lacks explicit training attribution.

## Method and limitations

We adapted the [Patch, Don’t Retrain](https://arxiv.org/abs/2612.10458) editing loop to LIBERO. Each editor saw a compressed map of named tensors, first-forward activation summaries from one development start, the three demonstrations per task and six baseline outcomes. Editors returned numerical assignments to existing weights. A checked interpreter supported slices, arithmetic, reductions and outer products across the model. No program could access the simulator, modify the evaluator or execute arbitrary Python.

Direct GPT-6.3 Astra, original Qwen3.5-9B, Astra-revised Qwen and self-revised Qwen each had two proposals per checkpoint. Round two received the first program and its six measured results or its rejection. Each proposal started from pristine robot weights. The same proposal had to work across all three tasks for that checkpoint. The [earlier Qwen revisions](program-teaching.md) stayed fixed. They were learned on a different repair domain. Self-revision used Astra demonstrations and a solver, with Q1 choosing update strengths. The Astra subscription and local greedy Qwen decoding differ in compute and prompting infrastructure.

Each editor’s highest development success count determined its candidate. Ties favored lower jitter, then the earlier proposal. Every editor with a valid program went to the paired test, even if the program degraded development performance. Invalid outputs received no robot scores. The padding control zeros the 25 unused input columns of a 32-channel action projection, adapting the paper's six-action operation to seven actions. The simulation uses the native task success predicate. Mean absolute command second difference is descriptive because successful runs can terminate earlier.

Development used initial-state indices 1 and 2 per task. The test used indices 11 through 14. Flow seeds were 6000 plus the index. We checked initial observation hashes, prompts, patch hashes and task identity. The original and fixed padding policies ran in advance. The selection routine reads only development results before unlocking test comparisons. The prompt describes the demonstrations as different starts. Their exact overlap with the simulator's initial-state library or policy training is unknown. The test starts are separate from editor development. They support a small paired comparison within this benchmark. They cannot establish unseen-task transfer, a benefit from demonstrations alone or equivalence to the paper's larger search.

## Reproduction on the staged server

Run `PYTHONPATH=/tmp/dc_deps LIBPATCH_RUN=libpatch-002 python3 scripts/run_libpatch.py` from the repository root with a fresh run name. The [launcher](../scripts/run_libpatch.py) stages and checks the public data, runs GPU workers, invokes the two-round editors and writes a report under the run directory. The recorded run used the individual stages. The local setup uses two GPUs, a configured Astra subscription, both cached checkpoints and tokenizers, the frozen Qwen patches, LIBERO paths in data/alter/sim/libero/config, and num2words in the extra Python path. The simulation environment uses LeRobot 0.6.1, hf-libero 0.1.4, MuJoCo 3.8.1, robosuite 1.4.0, PyTorch 2.11.0+cu128 and Transformers 5.5.4. Fresh Astra calls can vary.
