# ALTER gs1 transfer preflight

**Execution update.** The [frozen transfer experiment](recursive-results.md) completed after this input check. The steps below describe the preflight and replication requirements.

The second ALTER target is LIBERO-PRO goal swap task 1. We staged the original trained robot adapter S, both official probe archives and the published practice plan. CPU preflight passed with zero simulator episodes and zero editor calls. No result records, edited robot adapters or final plans were requested by this staging job. The guard archive includes audit samples and must stay outside the editor context. Its hash was checked without extracting examples.

From the project root, reproduce with

```bash
python3 scripts/gs1_stage.py
CUDA_VISIBLE_DEVICES="" .venv-sim/bin/python scripts/gs1_check.py
```

The stage script verifies 15 files from [the pinned release](https://huggingface.co/datasets/lzrbit/ALTER/tree/34349f603323864809f3b44d037432250d21ef9c) and localizes paths in a separate adapter directory. The check verifies S weight identity, input digests, v044 base, target layout files, source revision, native plan parsing, tier counts and cross-plan overlap. Receipts live in `data/alter/gs1/{inputs,check}.json`. The release reports no tier-a leaks. The original leak-check file is unavailable for independent verification.

The practice plan contains 100 new-task episodes, 50 original-task episodes and 50 anchor episodes. All 50 anchor IDs also occur in ss0 practice. Both tasks share v044, and the two robot adapters were learned for different tasks. Report this as exploratory transfer of a frozen editor within one policy family. Separate the reused anchors from novel-target performance, cluster repeated noise draws by initial state and avoid counting episodes as independent task replications.

## Before running transfer

1. Freeze all Qwen checkpoints, controls, generation rules, prompts, budgets, and analysis, including how failures will be reported. Keep gs1 outcomes out of parent selection. An external teacher editing Qwen and Qwen proposing its own edits require separate lineages.
2. Copy the probes from `data/alter/gs1/release/probes/gs1` to a separate writable cache. Use upstream `scripts/moments/record_task2_acts.py --task gs1 --probes ABSOLUTE_CACHE_DIR` in the native ALTER environment with v044. Keep its leak check enabled. Verify role sample counts of 288 new, 1,944 practice guard and 208 practice tier-a across 130 modules with reference losses checked. Expose only permitted practice summaries.
3. Bind the restricted compiler to these moments and `data/alter/gs1/runtime/adapters/gs1/lora_s1000`. Bind the evaluator to `data/alter/gs1/release/plans/t2gs1_practice.json` with shared layout root `data/alter/release`. Existing ss0 defaults must be replaced for this run. Independently review the task binding, strict predicate and paired v044/S simulator preflight before comparing editors.

This is an input readiness check. Transfer execution and those three steps are outstanding. The separate direct-study doctor also still reports missing verified integrations, budgets, protocols, assets, native commands and review for SmolVLA and WISP.

## Optional frozen transfer commands

`scripts/gs1_run.py` now implements the above task bindings. The selected six episodes are the first two distinct new-task layouts (1150, 1153), first two distinct original-task starts (0, 1), and the first starts of object tasks 0 and 1. All use noise 0. None occur in the ss0 six-episode development panel. Use the same prompt for every editor as stored in `gs1_run.PROMPT`. The task is “Put the bowl on the stove” in a swapped layout, according to the native BDDL and task metadata.

The launcher assumes the caller has frozen the study and recorded all checkpoint digests. It does not select any model or edit Qwen. From the project root after that freeze, set OUT to a fresh run directory. The native moment command is a one-time operation requiring at least 20 GiB available GPU memory. The native v044 cache covers the whole guard archive internally. Only practice guard moments are consumed by the compiler. Preserve the resulting `data/alter/gs1/moment-pins.json` with the run.

```bash
mkdir "$OUT"
.venv-sim/bin/python scripts/gs1_run.py moments 1
.venv-sim/bin/python scripts/gs1_run.py rollout "$OUT/base" base
.venv-sim/bin/python scripts/gs1_run.py rollout "$OUT/trained" trained S
.venv-sim/bin/python scripts/gs1_run.py audit "$OUT/control.json" "$OUT/base" "$OUT/trained"
```

Use fresh unique arm names, a frozen model directory and its independent canonical digest for each Qwen condition. Call Astra once in a separate reference condition. For each valid proposal compile the corresponding action receipt and simulate from a clean process. Invalid responses must be recorded and handled per the frozen rule. Rollouts and strict state rechecks use GPU 0.

```bash
.venv-train/bin/python scripts/gs1_run.py qwen "$MODEL" "$DIGEST" "$OUT/$ARM.json"
.venv-train/bin/python scripts/gs1_run.py astra "$OUT/astra.json"
.venv-alter/bin/python scripts/gs1_run.py compile "$OUT/$ARM-adapter" "$OUT/$ARM.json"
.venv-sim/bin/python scripts/gs1_run.py rollout "$OUT/$ARM" "$ARM" "$OUT/$ARM-adapter"
```

Use one joint audit report including all rollout directories, for example

```bash
.venv-sim/bin/python scripts/gs1_run.py audit "$OUT/joint.json" "$OUT/base" "$OUT/trained" "$OUT/qwen" "$OUT/edited" "$OUT/astra"
```

CPU validation exercised native panel construction, S loading and factor counts, unit scales and mocked inner prompt dispatch. These checks do not demonstrate task execution. Preserve per-arm action receipts and check each simulated adapter hash against its compiled checkpoint. Record the exact inputs and code used before interpreting outcomes.
