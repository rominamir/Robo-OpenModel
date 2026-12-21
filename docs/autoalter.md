# Numerical adapter editing on ALTER practice scenes

This controlled adaptation of [Learn, Then Edit](https://arxiv.org/abs/2612.16706) asks the editor to write a short numerical program that modifies a real pi0.5 robot policy. The robot starts with the S adapter learned for a bowl-to-plate position swap. We ask for equal performance on the new task and a previous spatial task. This is a limited test of editing numerical weights and of using simulator feedback. The paper's full suite of editing tools is outside this pilot.

## What the model sees and controls

Each editor receives the same task description and 130-row module table. For every pair of rank-32 LoRA factors A and B, the row shows the module and layer, both first entries and both Frobenius norms. Every factor is addressable. Input access is a fixed numerical summary. No one receives a solution, previous study result or probe trajectory.

The editor writes up to eight disjoint instructions. Each chooses an inclusive module range, A or B, an individual rank channel or all channels, and a real multiplier from 0 to 1.5. The compiler scales rows of A or columns of B directly. The model can remove an update, attenuate it, amplify it or leave it intact. The trusted compiler interprets only the validated JSON array. No model-generated Python is run. An empty array preserves the original weights. An invalid response is logged as null and the fallback is unchanged S.

Round one runs the proposed program on one new and one prior spatial scene. Round two supplies the editor with only its own program, its two strict outcome flags and those of the unchanged robot. The editor then submits a complete replacement program starting from S. That final program runs on a different pair of scenes. The four scenes are drawn from previously used practice layouts. No outcome is used to update Qwen or rerank the final programs.

## Controls and audit

The four greedy Qwen editors use the same frozen Lift study checkpoints, with no thinking and at most 256 output tokens. Direct Astra gets one isolated no-tool subscription request per round. Their token budgets differ. The permutation control shuffles the self arm's parameter differences within each factor before adding them to S, using seed 631. A zero difference leaves no random signal. Numerical rounding can slightly change actual displacement. All weights are checked after float32 storage.

The simulator uses a warm pi0.5 policy within each round. Before each unique adapter, all 260 PEFT tensors are overwritten and checked against the corresponding file. Episode seeding and the upstream rollout loop remain unchanged. Each distinct adapter receives both scenes. Equal weights and configurations share results. A strict recheck covers successful episodes, and the auditor verifies initial observation pairing, seeds, adapter identity, prompts, reconstructed tensors and execution records. Local inputs include the original ss0 adapter, ALTER checkout, simulator assets and the rw-001 freeze files.

## Repeat

Run on GPU 1 in the prepared project environments. A fresh run consumes two Astra requests. Paths must be new.

```bash
d=artifacts/autoalter-NEW
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 .venv-train/bin/python scripts/autoalter_run.py "$d" fresh
OPENBLAS_NUM_THREADS=1 .venv-train/bin/python scripts/autoalter_receipt.py "$d" "$d/receipt.json"
```

## Audit intervention

The first execution called a legacy audit that required six episodes per adapter, including two unrelated anchor cases. It rejected the two-episode development subset at the coverage check. We retained the initial programs, weights and rollout files. The corrected audit requires exactly the two preselected IDs with one new and one prior spatial episode. Its strict success and pairing rules are unchanged. The run resumed at the audit without repeating a decision or trajectory. The new driver uses this audit for both rounds. Use the documented entry point above. The older internal driver in `autoalter.py` is pinned for evidence integrity and its standalone `all` path still invokes the incompatible six-episode audit.

## Findings

All ten editor calls returned valid programs. Base Qwen, first-generation Qwen, self-edited Qwen and Astra-edited Qwen all explicitly emitted an empty list in each round, including after their two development failures. No Qwen-proposed program changed S. The matched random robot control also left S intact because the self arm's displacement was zero. This experiment therefore cannot estimate random-edit performance.

Direct Astra modified all 130 B matrices, grouped into eight module ranges. It changed 7,471,328 stored entries per round. The first program used gains from 0.55 to 0.85. After both development episodes failed, Astra lowered the gains to 0.25–0.50. The L2 distance from S rose from 3.28 to 7.54. Different scenes are used between the two rounds, so a change between scores cannot identify a causal effect of feedback.

[Audited programs and episodes](autoalter-results.json) contain eight executed episodes. Two distinct policies were evaluated in each round on two scenes each. On the second pair, unchanged S succeeded on the new layout and failed on the old spatial layout. The revised Astra program failed on both. This tiny practice comparison found no added value relative to unchanged S.

## Follow-up requiring a nonzero candidate

The decision to require an edit followed the empty programs. This exploratory diagnostic repeats the same practice layouts, frozen checkpoints and outcomes interface. No earlier results enter the model prompt. The editor submits a JSON object containing one explicit `first_op` and a list of up to seven `additional` instructions. At least one gain must differ from 1 by at least 0.000001. The compiler verifies nonzero change after storage. The random control shuffles the self arm's actual factor displacements. When any program is invalid, the fallback robot is unchanged S. Its scores belong to unchanged S alone. Consult the `valid_scores` field for editor results.

```bash
CUDA_VISIBLE_DEVICES=1 OPENBLAS_NUM_THREADS=1 .venv-train/bin/python scripts/autoalter_required.py artifacts/autoalter-required-NEW fresh
```

All eight mandatory Qwen responses failed validation. They consumed 68–104 output tokens in round one and 85–123 in round two, below the 256-token limit. They receive no editor scores. The attempted permutation control is unavailable because the self editor produced no valid delta. Direct Astra supplied valid six-instruction programs in both rounds. The first program failed both development scenes.

A separate post hoc greedy replay uses the same frozen prompts and model tensors to classify invalid responses. The initial generation stored parsed decisions and token counts only. Replay checks both against original results. It cannot prove byte-for-byte identity of a discarded response. No replay output is sent to the simulator or to another editor.

```bash
d=artifacts/autoalter-required-NEW
.venv-train/bin/python scripts/autoalter_replay.py "$d" "$d/replay.json"
```

The [mandatory receipt](autoalter-required-results.json) records eight additional simulator episodes. Unchanged S scored 0/2 in development and 1/2 on the other pair. Direct Astra scored 0/2 on both. The [replay audit](autoalter-replay.json) reproduced the parsed status and token counts on GPU 0. All eight Qwen replies parsed as JSON objects with the expected top-level fields, but each contained at least one invalid instruction. No random arm or Qwen arm had a valid score in this diagnostic.
