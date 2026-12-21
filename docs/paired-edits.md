# Paired robot-edit evidence: standalone validation and export

`wsp.paired_edits` prepares evidence-bound preference records for the proposed
robotics editor training study. It does **not** run a simulator, collect Qwen
proposals, train a preference model, or establish that the method is novel or
better than accepted-action supervised fine-tuning. Existing training admission,
runner behavior and scientific campaign settings are unchanged.

The existing sequential runner records are not this dataset: consecutive edits
can have different parent checkpoints, prompts and feedback. Do not relabel them
as matched comparisons. A future trusted collector must create independent
candidate branches from one pre-action context and parent, and run paired
outcome evaluations. This v1 bridge accepts only the existing fixed-tensor patch
schema; WISP architecture synthesis, visual message serialization and multimodal
training need a separate version and integration.

## Commands

```bash
.venv/bin/python -m wsp.paired_edits validate --source /absolute/source.json
.venv/bin/python -m wsp.paired_edits export --source /absolute/source.json --output /absolute/new-preference-directory
```

The output directory must not already exist. Validation errors stop the entire
export. Valid evidence with no qualifying preference produces an empty dataset
and an explicit exclusion audit; it does not authorize training. The CLI prints
whether the evidence is `research` or `synthetic` and admitted/excluded counts.

## Strict source and file references

All JSON objects below allow exactly the documented keys. Duplicate JSON keys,
NaN/Infinity, aggregate score fields and caller-supplied winner labels are
rejected. File references always have exactly `path` and lowercase `sha256`.
Relative paths are interpreted relative to the JSON file containing that
reference; source, split, policy, pair, context, action and evaluator files are
hashed. JSON hashes for patch bindings use `wsp.common.object_digest`, while file
references use SHA256 of the exact file bytes.

Source manifest:

```json
{
  "schema_version": 1,
  "evidence_kind": "synthetic",
  "task_splits": {"path": "splits.json", "sha256": "<file hash>"},
  "policy": {"path": "policy.json", "sha256": "<file hash>"},
  "pairs": [{"path": "pair.json", "sha256": "<file hash>"}]
}
```

`evidence_kind` must be `synthetic` or `research` and match every pair/evaluation.
The split file has exactly `train_task_ids`, `validation_task_ids` and
`test_task_ids`: nonempty lists of unique, mutually disjoint strings. Only train
IDs may appear in pairs. These strings do not prove semantic task-family or
checkpoint-lineage separation; the dataset builder must audit that separately.

Policy file:

```json
{
  "schema_version": 1,
  "min_target_gain": 0.05,
  "max_preserve_regression": 0.02,
  "min_pair_gain": 0.05
}
```

These numbers illustrate the schema, not approved experiment thresholds. Rates
must be finite and in `[0,1]`; the two gain margins must be positive. Register the
policy and collection protocol **before** outcomes are known. Their hashes record
which bytes were used but cannot establish that registration occurred earlier.

## Pair and context files

Each pair has exactly:

- `pair_id`, `task_id`, `benchmark_id`, `run_id`: nonempty strings.
- `partition`: `train`.
- `evidence_kind`: matching the source.
- `protocol_sha256`: recorded collection/evaluation protocol hash.
- `parent_sha256`: original common robot checkpoint hash.
- `policy_seed`: integer controlling policy/evaluator stochasticity.
- `scene_seeds`: a nonempty list of distinct integer seeds.
- `context`: reference to the shared pre-action context file.
- `parent_evaluation`: reference to the unedited parent's evaluation.
- `candidates`: exactly two objects, each with `action`, `evaluation` file
  references and nonempty `source_model`. Both candidates must use the same
  source-model identifier. Identities should encode the immutable served model
  version; this identifier is not independently authenticated by the exporter.

Context has exactly `timing: "pre_action"` and `messages`. Messages are nonempty
`role`/`content` objects, using system/user/assistant/tool roles. A system message
can appear only first; the final message must be user/tool and at least one user
message is required. Additional fields, including private reasoning fields, are
rejected. Explicit `<think>` markers are rejected in context and action hypotheses.

The exported prompt is exactly these messages. The exporter never inserts the
candidate outcome scores, evaluator episode records or preference label into it.
However, a `pre_action` flag and schema cannot prove chronology or detect all
leakage hidden in natural-language text. The trusted collector must freeze the
context **before** both candidate actions and audit its allowed information.
Previous permitted observations may be present; outcomes of the compared actions
must not be retroactively added.

Action files use the existing strict patch schema:
`{parent_sha256, hypothesis, edits}`. Edits specify tensor, flat indices,
operation (`add`, `set`, `scale`) and values. Parent hashes must match the pair.
Both actions and resulting checkpoint hashes must differ. The validator checks
patch syntax; it does **not** load checkpoints, replay patches, verify allowlists,
check shapes or edit norms, or authenticate an evaluator's claimed checkpoint.
Those are mandatory trusted collector/patch-engine responsibilities.

## Per-episode evidence

Each parent/candidate evaluation has exactly:

```json
{
  "kind": "paired_edit_evaluation",
  "partition": "train",
  "evidence_kind": "synthetic",
  "task_id": "training-family/example",
  "benchmark_id": "registered-benchmark",
  "run_id": "registered-run",
  "protocol_sha256": "<same hash as pair>",
  "parent_sha256": "<same parent hash>",
  "context_sha256": "<exact context file hash>",
  "checkpoint_sha256": "<evaluated checkpoint hash>",
  "patch_sha256": null,
  "policy_seed": 13,
  "episodes": [
    {"seed": 1, "condition": "target", "success": false, "violation": false},
    {"seed": 1, "condition": "preserve", "success": true, "violation": false}
  ]
}
```

The parent has `patch_sha256: null` and its checkpoint hash must equal
`parent_sha256`. A candidate instead has `patch_sha256` equal to the canonical
JSON object hash of its action. Both candidates and parent must bind to exactly
the same context, parent, protocol, task, benchmark, run, partition, evidence
kind and policy seed.

All three evaluations require exactly one target and one preservation episode
for **every** registered scene seed. Success and violation fields are genuine
Booleans, not numbers. Missing, repeated, unexpected and mismatched coverage is
rejected. Success rates and total violation counts are calculated from these
records, never supplied as precomputed scores.

The future collector must enforce matched proposal/tool/rollout budgets and
record all attempted collection and rejected infrastructure costs under its
pinned protocol. This exporter verifies matched recorded episode coverage; it
does not enforce launch budgets, audit hidden extra rollouts, or independently
compare wall time/tool consumption. The same RNG seed also does not guarantee
identical stochastic behavior unless the simulator protocol implements it.

## Deterministic preference rule and limitations

A candidate is admissible when target improvement over the parent is at least
`min_target_gain`, preservation loss is at most `max_preserve_regression`, and
its total violations are no higher than the parent's.

1. Exactly one admissible candidate: prefer it (`only_one_admissible`).
2. Neither admissible: exclude (`neither_admissible`).
3. Both admissible: prefer one only when its target score exceeds the other's
   by at least `min_pair_gain`, with no lower preservation and no more violations
   (`admissible_target_dominance`). Otherwise exclude
   (`tie_or_retention_tradeoff`).

`min_pair_gain` applies only to rule 3. Rule 1 can select candidates arbitrarily
close to an admission boundary; it is a threshold-defined training preference,
not evidence of a reliable difference. The rules operate on finite-sample
aggregate metrics, lack per-task/episode safety or confidence guarantees, and
make no causal or statistical-significance claim. They do not infer mechanisms
from the public hypothesis text. Choose episode counts and any stronger criteria
before collecting a scientific dataset, rather than tuning them to retain more
pairs. More conservative confidence-aware preferences would require a new
registered rule and tests.

## Export and trust boundary

`preferences.jsonl` contains only `prompt` (message list), `chosen` and `rejected`
(JSON action strings). The rejected action is a preference alternative, not an
accepted supervised-action target for the existing trainer.
`provenance.json` records evidence kind, source path, policy, every input file
hash, exported dataset hash, pair metrics, winner index, admission/exclusion
reason and mapping to output record index. Duplicate pair IDs and duplicate
admitted examples are rejected. Source artifacts are rehashed before export
completes. Keep provenance with the dataset; a future trainer must verify it and
refuse synthetic fixtures for research training.

Hashes provide integrity binding, not signatures of truth or Qwen authorship.
All evaluator files, policy registration and pre-action context capture must
remain under a trusted process outside editor write access. Input file references
may be absolute; this API is for trusted local callers, not arbitrary untrusted
uploads. In particular, a user able to fabricate both evidence and its hashes
can fabricate a dataset. No claim of authentication is made.

`tests/test_paired_edits.py` exercises synthetic examples only. Its tests cover
matched-state identity, episode completeness, train-only partitions, preference
rules, hidden fields, artifact mutation, immutable output and audit export. They
provide no robotics performance evidence. Before deployment, independently
review a real collector, preference trainer, multimodal/tool interface, and the
frozen-editor transfer protocol; compare against ordinary accepted-action SFT
from the same collected candidate pool at matched data/compute budgets.
