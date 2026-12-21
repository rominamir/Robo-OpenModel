# Structured tensor patches

`wsp.patches` operates on a single safetensors file. It has no model-code execution
path. Install `numpy` and `safetensors` for checkpoint operations. The benchmark
adapter must select the checkpoint shard and the explicit editable-tensor list.
This implementation supports NumPy-compatible checkpoint dtypes; BF16, quantized,
and sharded model integration must be checked by the adapter before an experiment.
Do not silently convert precision to make a run work.

```json
{
  "parent_sha256": "<64 lowercase hexadecimal characters from the parent file>",
  "hypothesis": "A small output bias will reduce a repeatable positioning error.",
  "edits": [
    {
      "tensor": "policy.head.bias",
      "indices": [0, 2],
      "operation": "add",
      "values": [0.01, -0.02]
    }
  ]
}
```

Indices use C-order flattening. Operations are `set`, `add`, and `scale`.
Each index has exactly one numeric value and may appear only once per patch,
including across edit entries. NaN, infinity, negative indices, out-of-bounds
indices, integer-tensor edits, and edits outside the whitelist are rejected.
An empty `edits` list is an explicit no-op control. Nonempty patches with no actual
stored-value change are rejected, including changes lost to dtype rounding.

```bash
python -m wsp.patches inspect assets/model.safetensors --tensor policy.head.bias
python -m wsp.patches apply assets/model.safetensors patch.json runs/candidate.safetensors \
  --allow-tensor policy.head.bias --max-changed 2 --max-abs-delta 0.05 --max-l2-delta 0.1
```

The output directory must already exist. Existing candidates, manifests, parent
files, and symlink outputs are never overwritten. A successful operation writes
the candidate plus `candidate.safetensors.manifest.json`, preserving checkpoint
metadata and all unedited tensors. The manifest contains parent/candidate hashes,
the exact patch, whitelist, limits, actual changed counts, and L2/max-absolute
deltas after casting to storage dtype. Setting a nonzero weight to zero counts as
an edit. Candidate publication is exclusive and atomic within its directory;
the candidate and manifest are two separate files, so this is not a cross-file
transaction or a sandbox against a malicious process with filesystem access.

These checks certify tensor integrity only. They do not certify behavioral safety,
causal explanations, non-regression, or task success; the deterministic evaluator
and independent reviewer must check those. Keep baseline assets read-only and
restrict worker processes to candidate directories in a production deployment.

Programmatic interface:

```python
from wsp.patches import apply_patch, inspect_checkpoint, sha256_file

manifest = apply_patch(
    parent_path, output_path, patch,
    allowed_tensors=["policy.head.bias"],
    max_changed=1024, max_abs_delta=1.0, max_l2_delta=10.0,
)
```
