"""Direct, non-gradient edits of immutable HF safetensors model directories.

No model code is executed, no adapter is trained, and no behavior is evaluated.
Torch is imported only while applying/checking tensor changes.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

from .common import digest, object_digest
from .patches import PatchError, _finite_number, validate_patch


def _json(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise PatchError("Duplicate JSON key")
            result[key] = value
        return result
    value = json.loads(Path(path).read_text(), object_pairs_hook=pairs)
    json.dumps(value, allow_nan=False)
    return value


def _files(directory):
    directory = Path(directory).resolve()
    if not directory.is_dir():
        raise PatchError("Checkpoint must be a directory")
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() and not path.is_file():
            raise PatchError("Directory or broken symlinks are unsupported")
        if path.is_dir():
            continue
        if not path.is_file():
            raise PatchError("Only regular checkpoint files are supported")
        files[str(path.relative_to(directory))] = digest(path)
    return files


def checkpoint_manifest(directory):
    """Hash all file bytes and verify shard-index/header agreement.

    HF snapshot file symlinks are dereferenced; directory symlinks are rejected.
    sha256 is object_digest(files), independent of the checkpoint's location.
    """
    from safetensors import safe_open
    directory = Path(directory).resolve()
    files = _files(directory)
    if "config.json" not in files:
        raise PatchError("Missing config.json")
    config = _json(directory / "config.json")
    if not isinstance(config, dict) or config.get("quantization_config"):
        raise PatchError("Quantized or malformed model config is unsupported")
    if "adapter_config.json" in files or any(p.endswith((".bin", ".pt", ".pth", ".gguf")) for p in files):
        raise PatchError("Expected a pretrained safetensors model, not adapters or alternate weight formats")
    shards = {p for p in files if p.endswith(".safetensors")}
    if not shards or any(Path(p).name != p for p in shards):
        raise PatchError("Expected root-level safetensors model shards")
    actual = {}
    for shard in sorted(shards):
        with safe_open(str(directory / shard), framework="numpy") as handle:
            for name in handle.keys():
                if name in actual:
                    raise PatchError("Tensor occurs in multiple shards")
                actual[name] = shard
    if "model.safetensors.index.json" in files:
        index = _json(directory / "model.safetensors.index.json")
        if not isinstance(index, dict) or not isinstance(index.get("weight_map"), dict):
            raise PatchError("Malformed shard index")
        if index["weight_map"] != actual or set(actual.values()) != shards:
            raise PatchError("Shard index does not exactly match stored tensor locations")
    elif shards != {"model.safetensors"}:
        raise PatchError("Multiple or nonstandard shards require model.safetensors.index.json")
    if not actual:
        raise PatchError("Empty model checkpoint")
    return {"files": files, "sha256": object_digest(files), "weight_map": actual}


def _limits(value):
    if not isinstance(value, dict) or set(value) != {"max_changed", "max_abs_delta", "max_l2_delta"}:
        raise PatchError("Explicit changed/max-absolute/L2 limits are required")
    if type(value["max_changed"]) is not int or value["max_changed"] < 0:
        raise PatchError("max_changed must be a nonnegative integer")
    for name in ("max_abs_delta", "max_l2_delta"):
        if not _finite_number(value[name]) or value[name] < 0:
            raise PatchError("Delta limits must be finite nonnegative numbers")


def _allowlist(value, weight_map):
    if not isinstance(value, (list, tuple, set, frozenset)) or not value:
        raise PatchError("An explicit nonempty language-MLP tensor allowlist is required")
    for name in value:
        if not isinstance(name, str) or name not in weight_map:
            raise PatchError("Unknown allowlisted tensor")
        if ".mlp." not in name or any(term in name.lower() for term in ("vision", "visual", "lora_")):
            raise PatchError("Only pretrained language-MLP tensors are supported initially")
    return set(value)


def _displacement(reference, candidate, ref_manifest, new_manifest, allowed, limits):
    """Compare actual stored values, one shard/tensor chunk at a time."""
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    shards = set(ref_manifest["weight_map"].values())
    if (ref_manifest["weight_map"] != new_manifest["weight_map"]
            or set(ref_manifest["files"]) != set(new_manifest["files"])):
        raise PatchError("Checkpoint layout changed")
    for name, expected in ref_manifest["files"].items():
        if name not in shards and new_manifest["files"][name] != expected:
            raise PatchError("Frozen configuration/tokenizer/nonweight file changed")
    changed, largest, squared = 0, 0.0, 0.0
    per_tensor = {}
    for shard in sorted(shards):
        if ref_manifest["files"][shard] == new_manifest["files"][shard]:
            continue
        with safe_open(str(reference / shard), framework="pt") as before, safe_open(str(candidate / shard), framework="pt") as after:
            if before.metadata() != after.metadata():
                raise PatchError("Safetensors metadata changed")
        originals = load_file(str(reference / shard), device="cpu")
        updated = load_file(str(candidate / shard), device="cpu")
        for name, old in originals.items():
            new = updated[name]
            if old.shape != new.shape or old.dtype != new.dtype:
                raise PatchError("Tensor shape or stored dtype changed")
            if torch.equal(old.reshape(-1).view(torch.uint8), new.reshape(-1).view(torch.uint8)):
                continue
            if name not in allowed or old.dtype not in (torch.bfloat16, torch.float32):
                raise PatchError("Frozen or unsupported tensor changed")
            old, new = old.reshape(-1), new.reshape(-1)
            count = 0
            for start in range(0, old.numel(), 1048576):
                left = old[start:start+1048576].to(torch.float64)
                right = new[start:start+1048576].to(torch.float64)
                if not bool(torch.isfinite(left).all() and torch.isfinite(right).all()):
                    raise PatchError("Nonfinite values in a changed tensor")
                delta = right - left
                count += int(torch.count_nonzero(delta))
                if delta.numel():
                    largest = max(largest, float(delta.abs().max()))
                    squared += float(torch.dot(delta, delta))
            changed += count
            per_tensor[name] = count
        del originals, updated
    if (changed > limits["max_changed"] or largest > limits["max_abs_delta"]
            or not math.isfinite(squared) or math.sqrt(squared) > limits["max_l2_delta"]):
        raise PatchError("Stored model displacement exceeds registered budget")
    return {"changed_parameters": changed, "changed_per_tensor": per_tensor,
            "max_abs_delta": largest, "l2_delta": math.sqrt(squared)}


def apply_model_patch(parent, output, patch, *, original, original_sha256,
                      allowed_tensors, step_limits, cumulative_limits):
    """Create a full checkpoint copy; sidecar receipt is the completion marker.

    Both delta budgets measure stored BF16/FP32 values, including rounding and
    zeroing. The immutable original is mandatory even for later generations.
    """
    from .torch_patches import apply_patch
    validate_patch(patch)
    _limits(step_limits)
    _limits(cumulative_limits)
    if not isinstance(original_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", original_sha256):
        raise PatchError("Pinned original checkpoint manifest hash required")
    parent, original = Path(parent).resolve(), Path(original).resolve()
    output = Path(output).absolute()
    report_path = Path(str(output) + ".manifest.json")
    for source in (parent, original):
        resolved = output.resolve()
        if resolved == source or source in resolved.parents or resolved in source.parents:
            raise PatchError("Output must be disjoint from parent and original")
    if output.exists() or output.is_symlink() or report_path.exists() or report_path.is_symlink():
        raise PatchError("Output directory and receipt must be new")
    if not output.parent.is_dir():
        raise PatchError("Output parent directory must exist")
    before = checkpoint_manifest(parent)
    anchor = before if original == parent else checkpoint_manifest(original)
    if before["sha256"] != patch["parent_sha256"] or anchor["sha256"] != original_sha256:
        raise PatchError("Parent or original checkpoint manifest hash mismatch")
    allowed = _allowlist(allowed_tensors, anchor["weight_map"])
    _displacement(original, parent, anchor, before, allowed, cumulative_limits)
    grouped = {}
    for edit in patch["edits"]:
        if edit["tensor"] not in allowed:
            raise PatchError("Tensor is not allowlisted")
        grouped.setdefault(before["weight_map"][edit["tensor"]], []).append(edit)
    output.mkdir(exist_ok=False)
    receipt_created = False
    try:
        for name in before["files"]:
            target = output / name
            target.parent.mkdir(parents=True, exist_ok=True)
            if name not in grouped:
                shutil.copy2(parent / name, target, follow_symlinks=True)
        with tempfile.TemporaryDirectory(prefix="model-patch-receipts-") as temporary:
            for index, (shard, edits) in enumerate(grouped.items()):
                apply_patch(parent / shard, output / shard,
                            {**patch, "parent_sha256": before["files"][shard], "edits": edits},
                            allowed_tensors=allowed, manifest_path=Path(temporary) / f"{index}.json",
                            **step_limits)
        after = checkpoint_manifest(output)
        step = _displacement(parent, output, before, after, allowed, step_limits)
        cumulative = _displacement(original, output, anchor, after, allowed, cumulative_limits)
        if patch["edits"] and step["changed_parameters"] == 0:
            raise PatchError("Candidate has no actual stored-value change")
        if checkpoint_manifest(parent) != before or checkpoint_manifest(original) != anchor:
            raise PatchError("Source checkpoint changed during construction")
        report = {"schema_version": 1, "update_kind": "direct_pretrained_weight_patch",
                  "parent_path": str(parent), "original_path": str(original), "candidate_path": str(output),
                  "parent_sha256": before["sha256"], "original_sha256": anchor["sha256"],
                  "candidate_sha256": after["sha256"], "candidate_files": after["files"],
                  "patch": patch, "allowed_tensors": sorted(allowed), "step": step, "cumulative": cumulative,
                  "step_limits": step_limits, "cumulative_limits": cumulative_limits,
                  "no_op": not patch["edits"], "status": "constructed_unevaluated"}
        with report_path.open("x") as handle:
            receipt_created = True
            json.dump(report, handle, indent=2, allow_nan=False)
            handle.write("\n")
        return report
    except BaseException:
        shutil.rmtree(output)
        if receipt_created:
            report_path.unlink(missing_ok=True)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    inspect = sub.add_parser("inspect")
    inspect.add_argument("--checkpoint", required=True)
    apply = sub.add_parser("apply")
    for name in ("parent", "output", "patch", "original", "original-sha256", "policy"):
        apply.add_argument("--" + name, required=True)
    args = parser.parse_args()
    if args.command == "inspect":
        result = checkpoint_manifest(args.checkpoint)
    else:
        policy = _json(args.policy)
        if set(policy) != {"allowed_tensors", "step_limits", "cumulative_limits"}:
            raise PatchError("Patch policy requires exactly allowlist and two budget objects")
        result = apply_model_patch(args.parent, args.output, _json(args.patch),
                                  original=args.original, original_sha256=args.original_sha256, **policy)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
