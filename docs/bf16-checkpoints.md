# Optional BF16 checkpoint bridge

`wsp.torch_patches` is a standalone CPU implementation for a single safetensors file. It does **not** change campaign runner/preflight behavior or make a benchmark ready. Importing it does not import PyTorch; invoking its functions requires the optional `torch` and `safetensors` packages. No CUDA allocation is requested.

```python
from wsp.torch_patches import apply_patch, inspect_checkpoint

summary = inspect_checkpoint(parent, tensors=["model.action_in_proj.weight"])
report = apply_patch(
    parent, candidate, patch,
    allowed_tensors=["model.action_in_proj.weight"],
    max_changed=128, max_abs_delta=0.05, max_l2_delta=0.25,
)
```

The patch uses the existing `wsp.patches.validate_patch` schema: a parent SHA-256, a public hypothesis, and explicit tensor names/flat indices with `add`, `set`, or `scale` operations. The returned report and adjacent `.manifest.json` record actual changes and parent/candidate hashes. An optional `manifest_path` behaves as in the original patch API.

Only BF16 and FP32 tensors may be edited. Other tensor dtypes remain untouched. Arithmetic on selected coordinates uses CPU float64; each result is rounded into its original stored dtype before counting changed coordinates or measuring absolute/L2 deltas. This matters for BF16: adding 0.004 to 1 stores 1.0078125, so a 0.005 absolute-delta limit rejects the edit. Zeroing a nonzero coordinate counts as a change. A nonempty patch that rounds entirely away is rejected; an empty patch is an explicit identity control.

The bridge preserves tensor names, shapes, actual stored dtypes, unedited values, and safetensors metadata. It never converts the saved checkpoint to FP32. Checkpoint file bytes may differ after serialization even when tensor bytes and metadata match; both file hashes are recorded. The source is hash checked before load, after edit construction, and before publication. Existing output paths and symlinks are refused; the candidate and manifest use exclusive publication with candidate cleanup if manifest publication fails. Finite values, supported editable dtypes, bounds, explicit tensor allowlists and finite nonnegative budgets are checked. This verifies tensor integrity, not behavioral safety or task improvement.

## Validation

Run the optional CPU checks with:

```bash
.venv-train/bin/python -m unittest discover -s tests -p test_torch_patches.py -v
```

Twelve tests cover BF16 rounding in both directions, actual-delta budgets, zeroing, FP32 scaling, overflow/nonfinite rejection, identity preservation, unchanged tensor bytes/metadata/shapes, parent hashes, output protection, publication cleanup and bounded inspection. In the core environment without PyTorch, these tests skip cleanly.

The separate [identity verification](../artifacts/smolvla-readiness/bf16-copy/verification.json) checks every stored tensor in the cached 450M SmolVLA-LIBERO checkpoint after serialization. It is an infrastructure check with no policy forward call, GPU use, simulator rollout, or research outcome. The source checkpoint is unrelated to the missing SO101 paper assets.

Runner integration still needs an explicit backend choice, adapter compatibility verification, and provenance checks. Do not pass the mixed-dtype checkpoint to the current NumPy path or infer that this primitive alone enables a campaign.
