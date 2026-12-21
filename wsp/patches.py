"""Bounded, non-executable edits of one safetensors checkpoint.

This module never imports checkpoint-supplied Python. Large/sharded models must
be handled by a benchmark adapter which pins the shard and its tensor whitelist.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile


class PatchError(ValueError):
    """A patch or checkpoint violates a deterministic acceptance rule."""


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dependencies():
    try:
        import numpy as np
        from safetensors import safe_open
        from safetensors.numpy import load_file, save_file
    except ImportError as exc:
        raise RuntimeError("Install numpy and safetensors to inspect/apply checkpoints") from exc
    return np, safe_open, load_file, save_file


def _finite_number(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def validate_patch(patch):
    """Validate syntax before loading any tensor; return the original mapping."""
    if not isinstance(patch, dict) or set(patch) != {"parent_sha256", "hypothesis", "edits"}:
        raise PatchError("Patch requires exactly parent_sha256, hypothesis, edits")
    if not isinstance(patch["parent_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", patch["parent_sha256"]):
        raise PatchError("parent_sha256 must be a lowercase SHA-256 digest")
    if not isinstance(patch["hypothesis"], str) or not patch["hypothesis"].strip():
        raise PatchError("hypothesis must be a concise, public behavioral hypothesis")
    if not isinstance(patch["edits"], list):
        raise PatchError("edits must be a list")
    seen = set()
    for edit in patch["edits"]:
        if not isinstance(edit, dict) or set(edit) != {"tensor", "indices", "operation", "values"}:
            raise PatchError("Each edit requires exactly tensor, indices, operation, values")
        if not isinstance(edit["tensor"], str) or not edit["tensor"]:
            raise PatchError("tensor must be a nonempty name")
        if edit["operation"] not in ("add", "set", "scale"):
            raise PatchError("operation must be add, set, or scale")
        indices, values = edit["indices"], edit["values"]
        if not isinstance(indices, list) or not indices or not isinstance(values, list) or len(indices) != len(values):
            raise PatchError("indices and values must be nonempty lists of equal length")
        for index, value in zip(indices, values):
            if type(index) is not int or index < 0:
                raise PatchError("indices must be nonnegative flat integers")
            if not _finite_number(value):
                raise PatchError("Patch values must be finite numbers")
            key = (edit["tensor"], index)
            if key in seen:
                raise PatchError("Repeated tensor index in patch")
            seen.add(key)
    return patch


def inspect_checkpoint(path, tensors=None, sample_size=8):
    """Return bounded summaries. No activation or simulator data is inferred."""
    if type(sample_size) is not int or not 0 <= sample_size <= 256:
        raise PatchError("sample_size must be an integer between 0 and 256")
    np, safe_open, _, _ = _dependencies()
    result = {"sha256": sha256_file(path), "tensors": {}}
    with safe_open(str(path), framework="numpy") as handle:
        names = sorted(handle.keys()) if tensors is None else list(tensors)
        for name in names:
            if name not in handle.keys():
                raise PatchError(f"Unknown tensor: {name}")
            tensor = handle.get_tensor(name)
            flat = tensor.reshape(-1)
            entry = {"shape": list(tensor.shape), "dtype": str(tensor.dtype), "numel": int(tensor.size)}
            if np.issubdtype(tensor.dtype, np.number):
                values = flat.astype(np.float64)
                entry["finite"] = bool(np.isfinite(values).all())
                if entry["finite"] and values.size:
                    entry.update(mean=float(values.mean()), std=float(values.std()),
                                 min=float(values.min()), max=float(values.max()))
                entry["samples"] = [{"index": i, "value": float(flat[i])} for i in range(min(sample_size, flat.size)) if np.isfinite(flat[i])]
            result["tensors"][name] = entry
    return result


def _check_new_path(path, parent):
    path = Path(path).absolute()
    if path.resolve() == parent.resolve() or path.exists() or path.is_symlink():
        raise PatchError(f"Refusing to overwrite existing path: {path}")
    if not path.parent.is_dir():
        raise PatchError(f"Output directory does not exist: {path.parent}")
    return path


def _publish_exclusive(temporary, destination):
    # Hard-link publication is atomic and fails if another writer got there first.
    os.link(temporary, destination)
    os.unlink(temporary)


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
    np, safe_open, load_file, save_file = _dependencies()
    with safe_open(str(parent), framework="numpy") as handle:
        metadata = handle.metadata()
    arrays = load_file(str(parent))
    tensor_counts, changed, largest, squared = {}, 0, 0.0, 0.0
    for edit in patch["edits"]:
        name = edit["tensor"]
        if name not in whitelist:
            raise PatchError(f"Tensor is not allowed: {name}")
        if name not in arrays:
            raise PatchError(f"Unknown tensor: {name}")
        tensor = arrays[name]
        if not np.issubdtype(tensor.dtype, np.floating):
            raise PatchError(f"Only floating tensors can be edited: {name}")
        if not np.isfinite(tensor).all():
            raise PatchError(f"Non-finite parent tensor: {name}")
        indices = edit["indices"]
        if any(i >= tensor.size for i in indices):
            raise PatchError(f"Index out of bounds: {name}")
        flat = tensor.reshape(-1)
        old = flat[indices].astype(np.float64)
        values = np.asarray(edit["values"], dtype=np.float64)
        with np.errstate(over="ignore", invalid="ignore"):
            result = old + values if edit["operation"] == "add" else old * values if edit["operation"] == "scale" else values
            stored = result.astype(tensor.dtype)
        if not np.isfinite(stored).all():
            raise PatchError("Edit overflows destination dtype")
        delta = stored.astype(np.float64) - old
        count = int(np.count_nonzero(delta))
        changed += count
        tensor_counts[name] = tensor_counts.get(name, 0) + count
        largest = max(largest, float(np.max(np.abs(delta))))
        with np.errstate(over="ignore", invalid="ignore"):
            squared += float(np.dot(delta, delta))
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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("checkpoint")
    inspect.add_argument("--tensor", action="append")
    inspect.add_argument("--sample-size", type=int, default=8)
    apply = commands.add_parser("apply")
    apply.add_argument("parent")
    apply.add_argument("patch")
    apply.add_argument("output")
    apply.add_argument("--allow-tensor", action="append", required=True)
    apply.add_argument("--max-changed", type=int, default=1024)
    apply.add_argument("--max-abs-delta", type=float, default=1.0)
    apply.add_argument("--max-l2-delta", type=float, default=10.0)
    args = parser.parse_args(argv)
    try:
        if args.command == "inspect":
            result = inspect_checkpoint(args.checkpoint, args.tensor, args.sample_size)
        else:
            with open(args.patch) as handle:
                patch = json.load(handle)
            result = apply_patch(args.parent, args.output, patch, allowed_tensors=args.allow_tensor,
                                 max_changed=args.max_changed, max_abs_delta=args.max_abs_delta,
                                 max_l2_delta=args.max_l2_delta)
        print(json.dumps(result, indent=2, allow_nan=False))
    except (ValueError, RuntimeError, OSError) as exc:
        parser.exit(2, f"patch error: {exc}\n")


if __name__ == "__main__":
    main()
