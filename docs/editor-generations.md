# Editor generation registry

`wsp.editor_generations` records adapter lineage and admits candidates using
independent, development-only evaluator artifacts. It is infrastructure, not an
autonomous recursive campaign or evidence of improved robotics performance.
The scientific design is in [recursive-editor-protocol.md](recursive-editor-protocol.md).

## Implemented interface

```bash
.venv/bin/python -m wsp.editor_generations init \
  --root artifacts/editor-registry --adapter /absolute/initial-adapter \
  --policy /absolute/registered-policy.json
.venv/bin/python -m wsp.editor_generations register \
  --root artifacts/editor-registry --adapter /absolute/candidate-adapter \
  --update-kind direct_adapter_patch
.venv/bin/python -m wsp.editor_generations decide \
  --root artifacts/editor-registry --evidence /absolute/evidence.json
.venv/bin/python -m wsp.editor_generations seal --root artifacts/editor-registry
```

Use separate registries for continued LoRA training, direct adapter edits,
matched random edits, and frozen-proposer edits. The registered `update_kind`
fixes the arm. `q0` means the registry's starting **adapter**, which can be the
protocol's trained Q1; it does not necessarily mean the unadapted Qwen base.
`q1`, `q2`, and `q3` number attempted candidates, including rejected candidates.

Initialization copies the adapter, pins its manifest and evaluation policy,
and preregisters at most three disjoint validation cohorts. Training and final
task IDs must be disjoint from validation and each other. The policy includes:

```json
{
  "max_rounds": 3,
  "base_revision": "<40 lowercase hex characters>",
  "protocol_sha256": "<64 lowercase hex characters>",
  "evidence_kind": "research",
  "update_kind": "direct_adapter_patch",
  "editor_seeds": [0, 1, 2],
  "train_task_ids": ["training-family-1"],
  "final_test_task_ids": ["locked-final-family-1"],
  "round_task_ids": [["development-1"], ["development-2"], ["development-3"]],
  "min_gain": 0.05,
  "max_regression": 0.05,
  "max_invalid_rate": 0.1,
  "max_proposals_per_trial": 8,
  "max_episodes_per_trial": 560,
  "max_total_episodes": 15120,
  "direct_patch_limits": {
    "max_changed": 64,
    "max_abs_delta": 0.0001,
    "max_l2_delta": 0.0005,
    "max_effective_l2_delta": 0.001
  }
}
```

This is an illustrative schema, not approved experimental hyperparameters.
Replace hash placeholders with actual pinned values. Choose family assignments,
gates and budgets before experiments. Task strings alone cannot establish that
related scenes or checkpoints are independent: the dataset builder must enforce
that. `evidence_kind: synthetic` is required for infrastructure fixtures.

## Candidate construction and lineage

`prepare_direct_patch(parent, output, patch, limits)` creates an offline candidate
using the bounded JSON patch format from `wsp.patches`. Its initial supported
surface is FP32 language-MLP LoRA B matrices. A matrices, configuration and base
weights remain fixed; DoRA and per-layer scaling overrides are unsupported.
The effective change bound measures the Frobenius norm of
`scale * (B_candidate - B_parent) * A`, not just the factor difference.
The registration gate also applies the preregistered limits against the starting
adapter, preventing a sequence of individually small edits from exceeding the
registered cumulative displacement.

Registration validates lineage and snapshots candidates. Direct patches must
replay against the current parent and reproduce the submitted weights; a
self-reported parent hash alone does not authorize arbitrary adapter changes.
Continued-training candidates require completed matching-base training
provenance and the exact parent adapter hash. See [training.md](training.md) for
continued LoRA training. Neither a manifest nor a lineage hash proves Qwen
authorship, sound training-data selection, or improved editing ability.

## Evaluator evidence and promotion

An evidence document identifies the pending candidate and contains one
comparison per registered `(task_id, seed)` pair. Each comparison has `anchor`,
`parent`, and `candidate` entries containing a real evaluator JSON file `path`
and its `sha256`. Each evaluator artifact contains:

- `status: completed`, `partition: validation`, and a Boolean `research_evidence`.
- `editor_manifest_digest`, `protocol_sha256`, `task_id`, integer `seed`, and
  `original_sha256` for the untouched robot checkpoint being repaired.
- `selection: {target, preserve, violations}` with success rates in `[0, 1]` and
  a nonnegative integer violation count.
- `usage: {proposals, invalid, episodes}` with positive proposal/episode counts
  and an invalid count no greater than proposals.

Hashes bind files to identities; they are not signatures proving evaluator
trust. The evaluator and its output directory must remain outside editor write
access. The same original robot checkpoint, task and seed must be used for all
three editors. All candidate repairs start from that original robot checkpoint,
not a robot policy already repaired by its parent.

Promotion requires a strict target improvement over the parent of at least
`min_gain`, preservation within `max_regression` of both parent and anchor,
no increase in mean violations relative to either, and acceptable invalid-action
rate. These are cohort means and **do not** enforce a per-task regression bound
or a statistical confidence threshold. Target gain is parent-relative only;
a candidate can improve its parent while remaining worse than the starting
adapter on that fresh cohort. Preregister a stronger scientific gate
before making a superiority claim. A failed performance gate records a rejection,
consumes that round, and leaves the current editor unchanged. Invalid or incomplete
evidence raises an error and leaves the candidate pending for investigation.
Subsequent registry operations recheck historical evidence documents and the
referenced evaluator files as well as all registered adapter manifests. The
validation artifact schema is strict: additional fields, including final-test
result envelopes, are rejected.

The registry checks episode budgets when evidence is admitted. It does not
reserve GPU time or prevent an external launcher from overspending before
submission. Identical anchor/parent artifact references can share episode charges
when both refer to the starting adapter. Budget reservations and accounting for
failed infrastructure runs belong in the future execution scheduler.

Sealing prevents further registration or promotion in this registry. It records
the selected editor but does not launch or police final evaluation elsewhere.
Final results cannot be promotion evidence. Never implement recursion by calling
the existing complete campaign runner repeatedly: that would expose its final
test between candidate generations.

## Remaining integration gates

The registry does not yet generate self-edit prompts, authenticate which Qwen
instance authored an edit, launch/reload candidate model services, allocate fresh
robot tasks, run the three-editor comparisons, generate evaluator artifacts,
schedule controls, or conduct the once-only locked final evaluation. These must
be wired to independently verified SmolVLA assets and a development-only runner.
Until then, report generation-registry checks as infrastructure validation only.

`tests/test_editor_generations.py` uses tiny synthetic adapters and synthetic
evaluation records to check lineage, immutable artifacts, bounded edits,
partition identity, budgets, and promotion/rejection behavior. It does not run
Qwen or robot simulation and provides no evidence of recursive improvement.
