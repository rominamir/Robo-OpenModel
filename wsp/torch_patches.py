"""Optional CPU-only, dtype-preserving single-file safetensors patch bridge.

Not wired into the campaign runner. Importing this module does not import torch.
Edits are restricted to BF16/FP32; other stored tensors pass through unchanged.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile

from .patches import (PatchError, validate_patch, sha256_file, _finite_number,
                      _check_new_path, _publish_exclusive)


def _dependencies():
    try:
        import torch
        from safetensors import safe_open
        from safetensors.torch import load_file, save_file
    except ImportError as exc:
        raise RuntimeError("Install torch and safetensors for the optional typed checkpoint bridge") from exc
    return torch, safe_open, load_file, save_file


def inspect_checkpoint(path, tensors=None, sample_size=8):
    """Return bounded CPU summaries while retaining the stored dtype name."""
    if type(sample_size) is not int or not 0 <= sample_size <= 256:
        raise PatchError("sample_size must be an integer between 0 and 256")
    torch, safe_open, _, _ = _dependencies()
    result = {"sha256": sha256_file(path), "tensors": {}}
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        names = sorted(handle.keys()) if tensors is None else list(tensors)
        for name in names:
            if name not in handle.keys():
                raise PatchError(f"Unknown tensor: {name}")
            tensor = handle.get_tensor(name)
            flat = tensor.reshape(-1)
            entry = {"shape": list(tensor.shape), "dtype": str(tensor.dtype),
                     "numel": tensor.numel(), "stored_dtype": handle.get_slice(name).get_dtype()}
            # Unsupported floating formats are preserved by apply_patch but not edited.
            if tensor.dtype in (torch.bfloat16, torch.float32, torch.float64, torch.float16,
                                torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8, torch.bool):
                values = flat.to(torch.float64)
                entry["finite"] = bool(torch.isfinite(values).all())
                if entry["finite"] and values.numel():
                    entry.update(mean=float(values.mean()), std=float(values.std(correction=0)),
                                 min=float(values.min()), max=float(values.max()))
                entry["samples"] = [{"index": i, "value": float(values[i])}
                                    for i in range(min(sample_size, flat.numel()))
                                    if bool(torch.isfinite(values[i]))]
            result["tensors"][name] = entry
    return result


def apply_patch(parent_path, output_path, patch, *, allowed_tensors,
                max_changed=1024, max_abs_delta=1.0, max_l2_delta=10.0,
                manifest_path=None):
    """Create a candidate and provenance manifest, without mutating its parent.

    Budgets measure actual stored-value differences, including zeroing. This is
    a tensor-integrity check, not a claim of behavioral safety or task success.
    """
    validate_patch(patch)
    if type(max_changed) is not int or max_changed < 0:
        raise PatchError("max_changed must be a nonnegative integer")
    for name, limit in (("max_abs_delta", max_abs_delta), ("max_l2_delta", max_l2_delta)):
        if not _finite_number(limit) or limit < 0:
            raise PatchError(f"{name} must be a finite nonnegative number")
    if not isinstance(allowed_tensors, (list, tuple, set, frozenset)) or any(not isinstance(t, str) for t in allowed_tensors):
        raise PatchError("allowed_tensors must be an explicit collection of tensor names")
    whitelist = set(allowed_tensors)
    parent = Path(parent_path).absolute()
    output = _check_new_path(output_path, parent)
    manifest = _check_new_path(manifest_path or str(output) + ".manifest.json", parent)
    if output.resolve() == manifest.resolve():
        raise PatchError("Manifest and candidate paths must differ")
    initial_hash = sha256_file(parent)
    if initial_hash != patch["parent_sha256"]:
        raise PatchError("Parent checkpoint hash mismatch")
    torch, safe_open, load_file, save_file = _dependencies()
    with safe_open(str(parent), framework="pt", device="cpu") as handle:
        metadata = handle.metadata()
    arrays = load_file(str(parent), device="cpu")
    tensor_counts, changed, largest, squared = {}, 0, 0.0, 0.0
    for edit in patch["edits"]:
        name = edit["tensor"]
        if name not in whitelist:
            raise PatchError(f"Tensor is not allowed: {name}")
        if name not in arrays:
            raise PatchError(f"Unknown tensor: {name}")
        tensor = arrays[name].clone()
        arrays[name] = tensor
        if tensor.dtype not in (torch.bfloat16, torch.float32):
            raise PatchError(f"Only BF16 and FP32 floating tensors can be edited: {name}")
        if not bool(torch.isfinite(tensor).all()):
            raise PatchError(f"Non-finite parent tensor: {name}")
        indices = edit["indices"]
        if any(i >= tensor.numel() for i in indices):
            raise PatchError(f"Index out of bounds: {name}")
        flat = tensor.reshape(-1)
        old = flat[indices].to(torch.float64)
        values = torch.tensor(edit["values"], dtype=torch.float64, device="cpu")
        result = old + values if edit["operation"] == "add" else old * values if edit["operation"] == "scale" else values
        stored = result.to(tensor.dtype)
        if not bool(torch.isfinite(stored).all()):
            raise PatchError("Edit overflows destination dtype")
        delta = stored.to(torch.float64) - old
        count = int(torch.count_nonzero(delta))
        changed += count
        tensor_counts[name] = tensor_counts.get(name, 0) + count
        largest = max(largest, float(torch.max(torch.abs(delta))))
        squared += float(torch.dot(delta, delta))
        if changed > max_changed or largest > max_abs_delta or math.sqrt(squared) > max_l2_delta:
            raise PatchError("Actual stored edit exceeds change or norm budget")
        flat[indices] = stored
    if patch["edits"] and changed == 0:
        raise PatchError("Nonempty patch makes no actual stored-value changes")
    # Check for external changes while loading and computing the candidate.
    if sha256_file(parent) != initial_hash:
        raise PatchError("Parent checkpoint changed during patch application")
    temporary = None
    manifest_temporary = None
    published = False
    try:
        with tempfile.NamedTemporaryFile(dir=output.parent, prefix=".wsp-patch-", delete=False) as handle:
            temporary = handle.name
        save_file(arrays, temporary, metadata=metadata)
        report = {
            "schema_version": 1, "parent_sha256": initial_hash,
            "candidate_sha256": sha256_file(temporary),
            "parent_path": str(parent.resolve()), "candidate_path": str(output),
            "patch": patch, "changed_parameters": changed,
            "changed_per_tensor": tensor_counts, "max_abs_delta": largest,
            "l2_delta": math.sqrt(squared), "no_op": not patch["edits"],
            "limits": {"max_changed": max_changed, "max_abs_delta": max_abs_delta, "max_l2_delta": max_l2_delta},
            "allowed_tensors": sorted(whitelist),
        }
        with tempfile.NamedTemporaryFile(mode="w", dir=manifest.parent, prefix=".wsp-manifest-", delete=False) as handle:
            manifest_temporary = handle.name
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
        if sha256_file(parent) != initial_hash:
            raise PatchError("Parent checkpoint changed during serialization")
        _publish_exclusive(temporary, output)
        temporary = None
        published = True
        _publish_exclusive(manifest_temporary, manifest)
        manifest_temporary = None
        return report
    except Exception:
        if published:
            output.unlink(missing_ok=True)
        raise
    finally:
        for path in (temporary, manifest_temporary):
            if path:
                Path(path).unlink(missing_ok=True)

