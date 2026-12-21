# Direct pretrained checkpoint edits

`wsp.model_patches` constructs a new Hugging Face checkpoint by applying bounded,
non-gradient edits to explicitly named language MLP tensors in the pretrained
editor model itself. It needs no trained adapter or LoRA checkpoint. This is the
checkpoint construction primitive for the proposed Qwen editor study, not evidence
that the edits improve Qwen or robotics performance.

The implementation supports single-file `model.safetensors` checkpoints and
sharded checkpoints with `model.safetensors.index.json`. Actual shard headers must
agree exactly with the index. It preserves tensor names, shapes, stored dtypes,
safetensors metadata, shard assignment, config, tokenizer, and all other files.
Edited tensors must be BF16 or FP32, contain `.mlp.` in their exact name, and have
no `vision`, `visual`, or `lora_` marker. The caller must register explicit tensor
names; there is no wildcard expansion. This naming restriction is an initial
scope filter, not an architecture-independent identification of language layers.

For example, the cached Qwen3.5-9B index contains language tensors named
`model.language_model.layers.14.mlp.down_proj.weight`. Only metadata was inspected
to establish this naming example; these tests do not copy or alter that model.

## Python API and binding

```python
from wsp.model_patches import checkpoint_manifest, apply_model_patch

anchor = checkpoint_manifest(original_directory)
parent = checkpoint_manifest(parent_directory)
patch = {
    "parent_sha256": parent["sha256"],
    "hypothesis": "A preregistered candidate hypothesis",
    "edits": [{
        "tensor": "model.language_model.layers.14.mlp.down_proj.weight",
        "operation": "add",
        "indices": [0],
        "values": [0.001],
    }],
}
report = apply_model_patch(
    parent_directory, new_output_directory, patch,
    original=original_directory,
    original_sha256=anchor["sha256"],
    allowed_tensors=[patch["edits"][0]["tensor"]],
    step_limits={"max_changed": 1, "max_abs_delta": 0.01, "max_l2_delta": 0.01},
    cumulative_limits={"max_changed": 16, "max_abs_delta": 0.02, "max_l2_delta": 0.05},
)
```

The numerical limits above illustrate the API and are not validated research
hyperparameters. BF16 rounding may make a proposed edit ineffective or larger
than its requested delta. A nonempty patch that produces no stored-value change
is rejected. The underlying shard bridge also rejects an edited shard whose
requested edits all round to no change.

`checkpoint_manifest` returns `files` (relative filename to SHA-256), `sha256`, and
`weight_map` (tensor name to shard filename). The directory digest is
`wsp.common.object_digest(files)`: SHA-256 of canonical JSON with sorted keys and
compact separators. It hashes file contents, including nonweight files; it does
not incorporate absolute directory names, permissions, or timestamps. Pin the
original digest once in the study registration and retain it across generations.
Do not regenerate the registered anchor from a later candidate. Each proposal's
`parent_sha256` must match its immediate parent's entire directory manifest.

`indices` are flattened tensor offsets. Existing patch validation requires
finite JSON numbers, supported `add`, `scale`, or `set` operations, and valid
unique indices. Both budget objects require exactly `max_changed`,
`max_abs_delta`, and `max_l2_delta`; booleans are not accepted as numbers. The
per-step budget compares candidate to parent. The cumulative budget compares
candidate to the immutable original, and also checks the supplied parent before
construction. Counts and norms cover all changed tensors across all shards and
measure actual stored values after rounding. They measure displacement, not the
sum of path lengths through preceding generations.

## Output and integration

All files are copied into a fresh, disjoint output directory. HF cache file
symlinks are dereferenced into independent files; directory symlinks, broken
symlinks, alternate checkpoint formats, adapter checkpoints, and declared
quantization are rejected. No writable hardlinks to the parent are created.
Existing outputs and receipts cannot be overwritten. Construction errors remove
this invocation's incomplete output. The source manifests are checked again
before success.

The JSON receipt is `str(new_output_directory) + ".manifest.json"`, outside the
checkpoint directory. It records parent/original/candidate hashes, per-file
candidate hashes, exact patch, allowlist, both budgets and measured displacements.
Its status is `constructed_unevaluated`. Callers must wait for successful function
return and validate a complete receipt before loading a candidate: directory
construction and receipt writing are not an atomic publication protocol. Treat
source directories as immutable throughout the operation; this primitive does
not lock external processes or defend against hostile concurrent filesystem
changes.

CLI equivalents:

```sh
python -m wsp.model_patches inspect --checkpoint ORIGINAL
python -m wsp.model_patches apply --parent PARENT --output NEW_CANDIDATE \
  --original ORIGINAL --original-sha256 REGISTERED_DIGEST \
  --patch proposal.json --policy policy.json
```

The policy JSON contains exactly `allowed_tensors`, `step_limits`, and
`cumulative_limits`. The module imports torch lazily; application runs on CPU.
Complete checkpoint copies and repeated content hashing require disk space and
I/O proportional to model size. Modified shards are loaded on CPU, with
additional copies of edited tensors and comparison buffers. The implementation
does not promise constant memory or cheap repeated full-model construction.
Unchanged shards are compared by digest; it is not a full numerical audit of
every untouched source tensor.

The actual model-serving adapter, endpoint reload, robotics evaluator, proposal
generation, and selection loop must consume these artifacts separately. Creating
a valid checkpoint does not establish behavioral equivalence, loading success,
task improvement, generalization, or off-the-shelf readiness. Those require the
registered baseline and held-out evaluations. This module does not claim a
completed Qwen robotics run or scientific novelty.

## Verification

`tests/test_model_patches.py` uses tiny synthetic single-file and multi-shard
fixtures on CPU. It covers unchanged source files, non-target shards, frozen
config and tensors, index mapping, metadata/dtype preservation, independent
copies of HF file symlinks, immutable destinations, exact manifest binding,
global per-step and original-relative cumulative budgets, BF16 rounding and
ineffective edits, malformed limits, and unsupported formats.

```sh
.venv-train/bin/python -m unittest discover -s tests -p test_model_patches.py -v
```

The core environment can discover the same tests without torch and skips the
optional tensor tests. Synthetic tests establish artifact handling only.
