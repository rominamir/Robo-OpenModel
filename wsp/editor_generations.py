"""Version and gate Qwen adapter candidates; never let an editor grade itself.

This module consumes trusted evaluator artifacts. It does not run robot tasks or
establish that self-editing works. Final-test data cannot authorize promotion.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import fcntl
import json
import math
from pathlib import Path
import re
import shutil
import tempfile

from .common import digest, object_digest, read_json, write_json
from .patches import apply_patch


UPDATE_KINDS = ("continued_lora_sft", "direct_adapter_patch", "random_adapter_patch", "frozen_proposer_patch")
EDIT_METADATA = {"editor_edit_provenance.json", "adapter_model.safetensors.manifest.json"}


def _check_limits(limits):
    if not isinstance(limits, dict) or type(limits.get("max_changed")) is not int or limits["max_changed"] <= 0:
        raise ValueError("Positive max_changed direct-edit limit required")
    for key in ("max_abs_delta", "max_l2_delta", "max_effective_l2_delta"):
        value = limits.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"Positive finite direct-edit limit required: {key}")


def _direct_displacement(parent, candidate, limits):
    """Recompute raw and effective displacement, including frozen tensor checks."""
    import numpy as np
    from safetensors.numpy import load_file
    original = load_file(str(Path(parent) / "adapter_model.safetensors"))
    updated = load_file(str(Path(candidate) / "adapter_model.safetensors"))
    config = read_json(Path(parent) / "adapter_config.json")
    if original.keys() != updated.keys():
        raise ValueError("Direct edit changed adapter tensor keys")
    rank, alpha = config["r"], config["lora_alpha"]
    scale = alpha / (math.sqrt(rank) if config.get("use_rslora") else rank)
    changed, largest, raw_squared, effective_squared = 0, 0.0, 0.0, 0.0
    for name, old in original.items():
        new = updated[name]
        if old.shape != new.shape or old.dtype != new.dtype or not np.isfinite(old).all() or not np.isfinite(new).all():
            raise ValueError("Invalid adapter tensor shape, dtype or values")
        if np.array_equal(old, new):
            continue
        if not (".mlp." in name and "lora_B" in name and "visual" not in name
                and "vision" not in name and str(old.dtype) == "float32"):
            raise ValueError("Direct edit changed a frozen tensor")
        delta = new.astype(np.float64) - old.astype(np.float64)
        changed += int(np.count_nonzero(delta))
        largest = max(largest, float(np.abs(delta).max()))
        raw_squared += float(np.sum(delta ** 2))
        a_name = name.replace("lora_B", "lora_A")
        if a_name not in original:
            raise ValueError("Missing frozen LoRA A matrix")
        a = original[a_name].astype(np.float64)
        if a.ndim != 2 or delta.ndim != 2 or a.shape[0] != rank or delta.shape[1] != rank:
            raise ValueError("LoRA matrix shape/rank mismatch")
        effective_squared += scale ** 2 * float(np.trace((delta.T @ delta) @ (a @ a.T)))
    if (changed > limits["max_changed"] or largest > limits["max_abs_delta"]
            or not math.isfinite(raw_squared) or raw_squared > limits["max_l2_delta"] ** 2
            or not math.isfinite(effective_squared) or effective_squared < 0
            or effective_squared > limits["max_effective_l2_delta"] ** 2):
        raise ValueError("Direct editor displacement budget exceeded")
    return {"changed": changed, "max_abs_delta": largest, "l2_delta": math.sqrt(raw_squared),
            "effective_l2_delta": math.sqrt(effective_squared)}


def bundle_manifest(folder):
    folder = Path(folder).resolve()
    for name in ("adapter_config.json", "adapter_model.safetensors"):
        if not (folder / name).is_file():
            raise ValueError(f"Missing adapter file: {name}")
    return {str(p.relative_to(folder)): digest(p) for p in sorted(folder.rglob("*")) if p.is_file()}


def _snapshot(source, destination):
    before = bundle_manifest(source)
    if Path(destination).exists():
        raise ValueError("Snapshot destination already exists")
    try:
        shutil.copytree(source, destination)
        if bundle_manifest(source) != before or bundle_manifest(destination) != before:
            raise ValueError("Adapter changed during immutable snapshot")
    except BaseException:
        shutil.rmtree(destination, ignore_errors=True)
        raise
    return {"path": str(Path(destination).resolve()), "files": before, "digest": object_digest(before)}


@contextmanager
def _state(root):
    root = Path(root).resolve()
    with (root / "state.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        state = read_json(root / "state.json")
        if object_digest(state["policy"]) != state["policy_sha256"]:
            raise ValueError("Registered evaluation policy changed")
        if state["sealed"]:
            raise ValueError("Final protocol sealed; no further candidates or promotion")
        for version in state["versions"].values():
            if bundle_manifest(version["path"]) != version["files"]:
                raise ValueError("Registered editor artifact was modified")
        for decision in state["decisions"]:
            if digest(decision["evidence_path"]) != decision["evidence_sha256"]:
                raise ValueError("Historical evaluation evidence was modified")
            for entry in decision["evaluation_artifacts"]:
                if digest(entry["path"]) != entry["sha256"]:
                    raise ValueError("Historical evaluator artifact was modified")
        yield state
        write_json(root / "state.json", state)


def initialize(root, adapter, policy):
    """Policy registers fresh round-validation cohorts, seeds and numerical gates."""
    if type(policy.get("max_rounds")) is not int or not 1 <= policy["max_rounds"] <= 3:
        raise ValueError("Initial pilot supports one to three candidate rounds")
    if not re.fullmatch(r"[0-9a-f]{40}", policy.get("base_revision", "")):
        raise ValueError("Pin the Qwen base revision")
    if not re.fullmatch(r"[0-9a-f]{64}", policy.get("protocol_sha256", "")):
        raise ValueError("Pin the evaluator protocol hash")
    if policy.get("evidence_kind") not in ("research", "synthetic"):
        raise ValueError("Explicit research or synthetic evidence kind required")
    if policy.get("update_kind") not in UPDATE_KINDS:
        raise ValueError("Pre-register a fixed editor update mechanism")
    if policy["update_kind"] != "continued_lora_sft":
        _check_limits(policy.get("direct_patch_limits"))
    for key in ("min_gain", "max_regression", "max_invalid_rate"):
        value = policy.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError(f"Invalid gate: {key}")
    for key in ("max_proposals_per_trial", "max_episodes_per_trial", "max_total_episodes"):
        if type(policy.get(key)) is not int or policy[key] <= 0:
            raise ValueError(f"Positive integer budget required: {key}")
    seeds = policy.get("editor_seeds")
    if not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
        raise ValueError("Distinct integer editor seeds required")
    cohorts = policy.get("round_task_ids")
    if not isinstance(cohorts, list) or len(cohorts) != policy["max_rounds"]:
        raise ValueError("Pre-register one fresh task cohort for each round")
    seen = set()
    for cohort in cohorts:
        if not isinstance(cohort, list) or not cohort or any(not isinstance(x, str) or not x for x in cohort):
            raise ValueError("Each round needs nonempty task IDs")
        if len(set(cohort)) != len(cohort) or seen.intersection(cohort):
            raise ValueError("Round-validation tasks cannot repeat")
        seen.update(cohort)
    for key in ("train_task_ids", "final_test_task_ids"):
        ids = policy.get(key)
        if not isinstance(ids, list) or not ids or any(not isinstance(x, str) or not x for x in ids) or len(set(ids)) != len(ids):
            raise ValueError("Declare distinct train and final task IDs separately")
    reserved = policy["train_task_ids"] + policy["final_test_task_ids"]
    if seen.intersection(reserved) or set(policy["train_task_ids"]).intersection(policy["final_test_task_ids"]):
        raise ValueError("Training, round validation and final test must be disjoint")
    root = Path(root).resolve()
    if root == Path(adapter).resolve() or Path(adapter).resolve() in root.parents:
        raise ValueError("Registry cannot be inside its source adapter")
    root.mkdir(parents=True, exist_ok=False)
    original = _snapshot(adapter, root / "versions" / "q0")
    write_json(root / "state.json", {"schema_version": 1, "policy": policy,
        "policy_sha256": object_digest(policy), "sealed": False, "current": "q0",
        "versions": {"q0": {**original, "status": "anchor", "parent": None}},
        "decisions": [], "pending": None, "used_episodes": 0})
    return original


def register(root, adapter, update_kind):
    if update_kind not in UPDATE_KINDS:
        raise ValueError("Explicit update mechanism required")
    with _state(root) as state:
        if update_kind != state["policy"]["update_kind"]:
            raise ValueError("Candidate update mechanism differs from registered arm")
        if state["pending"]:
            raise ValueError("Evaluate or reject the pending candidate first")
        if len(state["decisions"]) >= state["policy"]["max_rounds"]:
            raise ValueError("Candidate-round budget exhausted")
        parent = state["versions"][state["current"]]
        if digest(Path(adapter) / "adapter_config.json") != parent["files"]["adapter_config.json"]:
            raise ValueError("Adapter configuration changed; keep rank, base and target modules fixed")
        # Bind candidate creation to actual parent weights, not only a prose claim.
        if update_kind == "continued_lora_sft":
            provenance = read_json(Path(adapter) / "training_provenance.json")
            if provenance.get("status") != "completed" or provenance.get("base_revision") != state["policy"]["base_revision"]:
                raise ValueError("Completed matching-base training provenance required")
            parent_hash = provenance.get("parent_adapter_sha256")
        else:
            provenance = read_json(Path(adapter) / "editor_edit_provenance.json")
            parent_hash = provenance.get("parent_adapter_sha256")
        if parent_hash != parent["files"]["adapter_model.safetensors"]:
            raise ValueError("Candidate did not derive from the current editor")
        if digest(Path(adapter) / "adapter_model.safetensors") == parent_hash:
            raise ValueError("Candidate did not change editor weights")
        if update_kind != "continued_lora_sft":
            limits = state["policy"]["direct_patch_limits"]
            actual = bundle_manifest(adapter)
            immutable = lambda files: {k: v for k, v in files.items()
                                       if k != "adapter_model.safetensors" and k not in EDIT_METADATA}
            if immutable(actual) != immutable(parent["files"]):
                raise ValueError("Direct edit changed nonweight adapter files")
            with tempfile.TemporaryDirectory(prefix="editor-patch-replay-") as temporary:
                replay = Path(temporary) / "candidate"
                prepare_direct_patch(parent["path"], replay, provenance["patch"], limits)
                if digest(replay / "adapter_model.safetensors") != actual["adapter_model.safetensors"]:
                    raise ValueError("Submitted adapter does not match the bounded parent patch")
            _direct_displacement(state["versions"]["q0"]["path"], adapter, limits)
        candidate_id = "q" + str(len(state["decisions"]) + 1)
        snapshot = _snapshot(adapter, Path(root) / "versions" / candidate_id)
        state["versions"][candidate_id] = {**snapshot, "status": "candidate",
            "parent": state["current"], "update_kind": update_kind}
        state["pending"] = candidate_id
        return {"candidate_id": candidate_id, **snapshot}


def _trial(entry, version, policy):
    path = Path(entry["path"])
    if digest(path) != entry["sha256"]:
        raise ValueError("Evaluation artifact hash mismatch")
    row = read_json(path)
    required = {"status", "partition", "research_evidence", "editor_manifest_digest",
                "protocol_sha256", "selection", "usage", "seed", "task_id", "original_sha256"}
    if set(row) != required or set(row.get("selection", {})) != {"target", "preserve", "violations"} or set(row.get("usage", {})) != {"proposals", "invalid", "episodes"}:
        raise ValueError("Evaluator artifact must use the strict validation-only schema")
    if row.get("status") != "completed" or row.get("partition") != "validation" or "final_test" in row:
        raise ValueError("Promotion requires development validation, never final-test outcomes")
    if row.get("research_evidence") is not (policy["evidence_kind"] == "research"):
        raise ValueError("Synthetic and research evidence cannot be mixed")
    if row.get("editor_manifest_digest") != version["digest"] or row.get("protocol_sha256") != policy["protocol_sha256"]:
        raise ValueError("Evaluation is not bound to the editor and fixed evaluator")
    metrics = row["selection"]
    for key in ("target", "preserve"):
        v = metrics[key]
        if type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1:
            raise ValueError("Invalid success rate")
    if type(metrics["violations"]) is not int or metrics["violations"] < 0:
        raise ValueError("Invalid constraint-violation count")
    proposals, invalid = row["usage"]["proposals"], row["usage"]["invalid"]
    if type(proposals) is not int or proposals <= 0 or type(invalid) is not int or not 0 <= invalid <= proposals:
        raise ValueError("Invalid action accounting")
    episodes = row["usage"].get("episodes")
    if (proposals > policy["max_proposals_per_trial"] or type(episodes) is not int
            or episodes <= 0 or episodes > policy["max_episodes_per_trial"]):
        raise ValueError("Nested evaluation trial budget exceeded")
    if type(row.get("seed")) is not int or not re.fullmatch(r"[0-9a-f]{64}", row.get("original_sha256", "")):
        raise ValueError("Invalid run seed or original robot checkpoint identity")
    return row, {**metrics, "invalid_rate": invalid / proposals}


def decide(root, evidence_path):
    evidence = read_json(evidence_path)
    evidence_hash = digest(evidence_path)
    if set(evidence) != {"candidate_id", "comparisons"}:
        raise ValueError("Unexpected evaluation evidence envelope")
    with _state(root) as state:
        candidate_id = state["pending"]
        if not candidate_id or evidence.get("candidate_id") != candidate_id:
            raise ValueError("Evidence must identify the pending candidate")
        policy = state["policy"]
        round_index = len(state["decisions"])
        expected = {(task, seed) for task in policy["round_task_ids"][round_index] for seed in policy["editor_seeds"]}
        observed = set()
        scores = {role: [] for role in ("anchor", "parent", "candidate")}
        charged = {}
        versions = {"anchor": state["versions"]["q0"], "parent": state["versions"][state["current"]],
                    "candidate": state["versions"][candidate_id]}
        for comparison in evidence["comparisons"]:
            if set(comparison) != set(versions):
                raise ValueError("Expected exactly anchor, parent and candidate evaluations")
            identifiers = []
            for role, version in versions.items():
                row, score = _trial(comparison[role], version, policy)
                # A shared anchor/parent evaluation may be reused when Qparent=Q0.
                key_artifact = (str(Path(comparison[role]["path"]).resolve()), comparison[role]["sha256"])
                charged[key_artifact] = row["usage"]["episodes"]
                identifiers.append((row["task_id"], row["seed"], row["original_sha256"]))
                scores[role].append(score)
            if len(set(identifiers)) != 1:
                raise ValueError("Editors must repair the same original robot checkpoint/task/seed")
            key = identifiers[0][:2]
            if key not in expected or key in observed:
                raise ValueError("Unexpected, reused or duplicate round-validation trial")
            observed.add(key)
        if observed != expected:
            raise ValueError("Missing registered round-validation trials")
        episodes = sum(charged.values())
        if state["used_episodes"] + episodes > policy["max_total_episodes"]:
            raise ValueError("Outer-loop evaluation episode budget exceeded")
        means = {role: {key: sum(s[key] for s in values) / len(values)
                        for key in ("target", "preserve", "violations", "invalid_rate")}
                 for role, values in scores.items()}
        anchor, parent, child = (means[k] for k in ("anchor", "parent", "candidate"))
        promoted = (child["target"] > parent["target"]
                    and child["target"] >= parent["target"] + policy["min_gain"]
                    and child["preserve"] >= max(anchor["preserve"], parent["preserve"]) - policy["max_regression"]
                    and child["violations"] <= min(anchor["violations"], parent["violations"])
                    and child["invalid_rate"] <= policy["max_invalid_rate"])
        artifacts = [{"path": path, "sha256": sha} for path, sha in charged]
        if digest(evidence_path) != evidence_hash or any(digest(e["path"]) != e["sha256"] for e in artifacts):
            raise ValueError("Evaluator evidence changed while being read")
        decision = {"candidate_id": candidate_id, "parent": state["current"], "round": round_index,
                    "promoted": promoted, "means": means, "evidence_path": str(Path(evidence_path).resolve()),
                    "evidence_sha256": evidence_hash, "policy_sha256": state["policy_sha256"],
                    "evaluation_artifacts": artifacts}
        state["decisions"].append(decision)
        state["used_episodes"] += episodes
        state["versions"][candidate_id]["status"] = "promoted" if promoted else "rejected"
        if promoted:
            state["current"] = candidate_id
        state["pending"] = None
        write_json(Path(root) / f"decision-{round_index}.json", decision)
        return decision


def prepare_direct_patch(parent, output, patch, limits):
    """Create a bounded LoRA-weight candidate; this is not a promotion or self-edit claim."""
    parent, output = Path(parent).resolve(), Path(output).resolve()
    _check_limits(limits)
    if output == parent or parent in output.parents or output in parent.parents:
        raise ValueError("Candidate output must be separate from its parent")
    before = bundle_manifest(parent)
    config = read_json(parent / "adapter_config.json")
    if config.get("peft_type") != "LORA" or config.get("use_dora") or config.get("rank_pattern") or config.get("alpha_pattern"):
        raise ValueError("Direct self-edit prototype requires ordinary LoRA without per-layer scaling or DoRA")
    rank, alpha = config.get("r"), config.get("lora_alpha")
    if type(rank) is not int or rank <= 0 or type(alpha) not in (int, float) or not math.isfinite(alpha) or alpha <= 0:
        raise ValueError("Invalid fixed LoRA scaling")
    effective_limit = limits.get("max_effective_l2_delta")
    if type(effective_limit) not in (int, float) or not math.isfinite(effective_limit) or effective_limit <= 0:
        raise ValueError("An effective delta-W norm budget is required")
    import numpy as np
    from safetensors.numpy import load_file
    tensors = load_file(str(parent / "adapter_model.safetensors"))
    allowed = [k for k, v in tensors.items() if ".mlp." in k and "lora_B" in k
               and "visual" not in k and "vision" not in k and str(v.dtype) == "float32"]
    if not allowed:
        raise ValueError("No supported FP32 language-MLP LoRA B tensors")
    output.mkdir(parents=True, exist_ok=False)
    for source in parent.rglob("*"):
        if source.is_file() and str(source.relative_to(parent)) not in EDIT_METADATA | {"adapter_model.safetensors"}:
            target = output / source.relative_to(parent)
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
    manifest = apply_patch(parent / "adapter_model.safetensors", output / "adapter_model.safetensors", patch,
                           allowed_tensors=allowed, **{k: limits[k] for k in ("max_changed", "max_abs_delta", "max_l2_delta")})
    if manifest["no_op"]:
        raise ValueError("A direct-editor candidate must change weights")
    if bundle_manifest(parent) != before:
        raise ValueError("Parent editor changed during candidate construction")
    updated = load_file(str(output / "adapter_model.safetensors"))
    scale = alpha / (math.sqrt(rank) if config.get("use_rslora") else rank)
    effective_squared = 0.0
    for name in {e["tensor"] for e in patch["edits"]}:
        a_name = name.replace("lora_B", "lora_A")
        if a_name not in tensors:
            raise ValueError("Missing frozen LoRA A matrix")
        a = tensors[a_name].astype(np.float64)
        delta_b = updated[name].astype(np.float64) - tensors[name].astype(np.float64)
        if a.ndim != 2 or delta_b.ndim != 2 or a.shape[0] != rank or delta_b.shape[1] != rank:
            raise ValueError("LoRA matrix shape/rank mismatch")
        # ||dB A||_F^2 = tr((dB^T dB)(A A^T)); avoid allocating a dense delta-W.
        effective_squared += scale ** 2 * float(np.trace((delta_b.T @ delta_b) @ (a @ a.T)))
    effective_norm = math.sqrt(max(0.0, effective_squared))
    if not math.isfinite(effective_squared) or effective_squared < 0 or effective_norm > effective_limit:
        raise ValueError("Effective delta-W norm budget exceeded; candidate is unregistered")
    manifest["effective_l2_delta"] = effective_norm
    manifest["max_effective_l2_delta"] = effective_limit
    write_json(output / "editor_edit_provenance.json", {"update_kind": "direct_adapter_patch",
        "parent_adapter_sha256": before["adapter_model.safetensors"],
        "parent_bundle_digest": object_digest(before), "patch": patch, "manifest": manifest,
        "status": "unevaluated", "note": "Patch creation does not establish Qwen authorship or improved editing ability"})
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    init = sub.add_parser("init")
    init.add_argument("--root", required=True)
    init.add_argument("--adapter", required=True)
    init.add_argument("--policy", required=True)
    register_cmd = sub.add_parser("register")
    register_cmd.add_argument("--root", required=True)
    register_cmd.add_argument("--adapter", required=True)
    register_cmd.add_argument("--update-kind", required=True)
    decision = sub.add_parser("decide")
    decision.add_argument("--root", required=True)
    decision.add_argument("--evidence", required=True)
    seal = sub.add_parser("seal")
    seal.add_argument("--root", required=True)
    args = parser.parse_args()
    if args.command == "init":
        result = initialize(args.root, args.adapter, read_json(args.policy))
    elif args.command == "register":
        result = register(args.root, args.adapter, args.update_kind)
    elif args.command == "decide":
        result = decide(args.root, args.evidence)
    else:
        with _state(args.root) as state:
            if state["pending"]:
                raise ValueError("Resolve the candidate before sealing final evaluation")
            state["sealed"] = True
            result = {"sealed": True, "selected_editor": state["current"]}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
