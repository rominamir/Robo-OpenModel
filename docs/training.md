# Updating the Qwen editor

This stage trains the **editor**, not the robot policy. Robot-policy edits remain
gradient-free. The implementation performs supervised LoRA distillation of reviewed
JSON actions, with a frozen vision backbone and LoRA on language MLP projections.
It supports both a first LoRA update and continued training of a previously saved
adapter. This is cumulative supervised training, not direct recursive self-editing
of Qwen's weights, and does not establish improved robotic repair. That requires
the separate before/after repair evaluation and version-promotion gate.

## Inputs and leakage boundary

Every training JSONL row must include:

```json
{
  "split": "train",
  "task_id": "benchmark/task-family/train-case",
  "benchmark_id": "benchmark",
  "run_id": "worker-run-001",
  "source_model": "exact-teacher-or-qwen-model-version",
  "accepted": true,
  "review": {"verdict": "accept", "reviewer_id": "independent-review-session"},
  "evaluation": {
    "split": "train",
    "passed": true,
    "artifact": "relative-or-absolute-path-to-real-evaluation.json",
    "sha256": "replace-with-the-evaluation-artifact-sha256"
  },
  "messages": [
    {"role": "system", "content": "Return a bounded robot weight patch as JSON."},
    {"role": "user", "content": "Observed failure and permitted tensor evidence."},
    {"role": "assistant", "content": "{\"parent_sha256\":\"aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\",\"hypothesis\":\"No supported correction is available.\",\"edits\":[]}"}
  ]
}
```

This is a schema illustration, not usable training evidence. The final assistant
message must be the actual evaluated action and must pass `wsp.patches.validate_patch`.
The loader requires the evidence file and its matching `evaluation.sha256`.
The evidence must contain `kind: "accepted_patch"`, matching `task_id`, `benchmark_id`,
and `run_id`, the patch's `parent_sha256`, a valid `candidate_sha256`,
`gate_passed: true`, nonempty `practice` and `selection` result dictionaries, and
`review: {"verdict": "accept", "reviewer_id": ...}` matching the record's reviewer.
Its `patch_sha256` must equal SHA256 of
`json.dumps(action, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()`.
Thus unrelated metrics or a different accepted patch cannot authorize a training
target. Tensor bounds and numerical budgets are checked by the patch runner.
Acceptance artifacts must come from the deterministic runner, never from an agent's
unverified assertion. Hash binding provides integrity checking, not authentication
against an actor able to forge both the dataset and its runner artifacts.

The manifest is a JSON object with nonempty, disjoint `train_task_ids`,
`validation_task_ids`, and `test_task_ids` arrays. Use globally unique IDs prefixed
by benchmark. Split by task/failure family before collecting data, not by individual
conversation rows after collection. The manifest is a trusted, preregistered input:
this module checks declared partition IDs but cannot decide whether two differently
named tasks are semantically equivalent, detect mislabeled scenes, or recognize
hidden evaluation facts copied into prose. The runner must enforce the actual
observation boundary, and reviewers must check task-family grouping before runs.

Only the final assistant action receives token loss. Previous assistant attempts,
user messages, and tool evidence are masked. Rejected attempts are not positive
targets. To retain a correction example, set `accepted:false` and supply
`corrected_messages`, `correction_review`, and `correction_evaluation`; the correction
must itself pass review and train-only evaluation. No-op decisions are allowed.
Only public concise hypotheses, actions, and measured outcomes belong in records;
reasoning-trace fields and `<think>` content are rejected.

## Commands

Validation and export use only Python's standard library:

```bash
python3 -m wsp.training validate --input data/train.jsonl --manifest configs/task-splits.json
python3 -m wsp.training export --input data/train.jsonl --manifest configs/task-splits.json --output data/train-validated.jsonl
```

Training requires an isolated environment with compatible PyTorch, Transformers,
PEFT, and Accelerate. Do not upgrade unrelated project environments. Validate
architecture loading first, then capture exact installed package versions. The
training provenance file records those versions, the immutable base-model revision,
training configuration, source-data hash, manifest hash, and normalized record hash.

```bash
CUDA_VISIBLE_DEVICES=0 python -m wsp.training train \
  --input data/train-validated.jsonl \
  --manifest configs/task-splits.json \
  --model Qwen/Qwen3.5-9B \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --output artifacts/qwen-editor-v1 \
  --steps 100 --max-length 2048 --rank 8 \
  --gradient-accumulation 8 --learning-rate 2e-5 --seed 42 \
  --local-files-only
```

The revision above identifies the locally discovered cached snapshot; verify it
against the selected experiment manifest before use. It is not a claim of model
quality or a recommended universal training configuration. Local model paths are
accepted only as `.../snapshots/<revision>` directories so Transformers cannot
silently ignore a mismatched revision argument. Existing nonempty output directories
are refused. Oversized examples fail rather than silently losing the action target.

Qwen3.5 multimodal checkpoints use `AutoModelForImageTextToText`; the loader selects
this for known Qwen multimodal configurations. Text-only Qwen checkpoints use
`AutoModelForCausalLM`. This training path consumes textual tensor/trajectory
summaries, not image batches. For a fair evaluation, both original and trained
editors must receive the same observation interface. Adding image-conditioned
training requires a processor-aware collator and separate verification.

## Continuing from a previous editor version

For generation `n+1`, initialize from the accepted generation `n` adapter instead
of resetting LoRA. Supply the trusted parent weight hash from the experiment's
version registry, rather than computing an expected value from an unreviewed file
just to bypass the check:

```bash
CUDA_VISIBLE_DEVICES=1 python -m wsp.training train \
  --input data/round-2-reviewed-train.jsonl \
  --manifest configs/task-splits.json \
  --model Qwen/Qwen3.5-9B \
  --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --init-adapter artifacts/qwen-editor-v1 \
  --init-adapter-sha256 REGISTERED_PARENT_ADAPTER_SHA256 \
  --output artifacts/qwen-editor-v2-candidate \
  --steps 100 --max-length 2048 --rank 8 \
  --gradient-accumulation 8 --learning-rate 2e-5 --seed 43
```

`--init-adapter` and `--init-adapter-sha256` are required together. The parent must
have completed training provenance, the exact same pinned base revision and model
identity, and the same LoRA rank. A standard Hugging Face cache snapshot under
`models--ORG--MODEL/snapshots/REVISION` is recognized as the corresponding HF model
ID; ambiguous local directories and conflicting adapter base metadata are rejected.
Legacy first-step artifacts may lack embedded artifact hashes, but the externally
registered weight hash is still mandatory. New artifacts record weight/config/
tokenizer hashes in their provenance.

The loader uses `PeftModel.from_pretrained(..., is_trainable=True)` for the existing
adapter. It verifies finite language-MLP LoRA tensors, verifies loaded values equal
the saved parent before the optimizer starts, and checks that only those LoRA
parameters are trainable. It does not stack a second randomly initialized adapter
or merge the parent into the frozen base. The optimizer state is fresh for each
training generation; this is parameter continuation, not exact optimizer-state
resumption. The parent's dropout/alpha configuration is retained.

Output directories must be disjoint from the parent directory, and parent artifact
hashes are rechecked after loading, after training and after saving. The child
provenance records `update_kind: continued_lora_sft`, the parent artifact hashes,
parent provenance digest, cumulative lineage, new data hashes and new adapter hash.
The original base and every parent remain immutable. These hashes provide integrity
for trusted local artifacts, not authentication against a malicious artifact author.

The new adapter remains a **candidate**. Continued training does not automatically
promote it; use the independent robotics evaluation and generation registry. The
same train-only admission rules apply to every round. Do not turn repeated reuse of
validation or final-test feedback into apparent recursive improvement.

## Review and rerun

1. Check that `training_provenance.json` says `completed` and adapter weights exist.
2. Reload the adapter on its exact base revision in a fresh inference process.
3. Check structured-action validity on editor-validation tasks; do not tune on test.
4. Freeze the selected adapter and its serving configuration.
5. Run both baseline and updated editors on the same untouched robot checkpoints,
   task splits, independent run seeds, tools, and budgets.
6. Compare held-out repair gains, preserved-task regressions, invalid actions, and
   rollout/compute cost. A completed training job alone does not establish improvement.

If no reviewed successful training records exist, this stage stops. Do not replace
missing evidence with synthetic success labels. A tiny deliberately synthetic
fixture may test plumbing, but must never enter research results or training data.

Primary implementation references:
[Qwen3.5 architecture](https://huggingface.co/docs/transformers/en/model_doc/qwen3_5),
[PEFT LoRA workflow](https://huggingface.co/docs/peft/en/quicktour), and
[chat templates](https://huggingface.co/docs/transformers/en/chat_templating).
