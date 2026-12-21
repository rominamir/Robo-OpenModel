"""Validate matched robot-edit experiments and export offline preference examples.

No rollouts, Qwen training, or outcome/authorship authentication happens here.
Only trusted evaluator records may enter this standalone, strict-format bridge.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import shutil

from .common import object_digest
from .patches import validate_patch


class PairError(ValueError):
    pass


def _exact(value, keys, label):
    if not isinstance(value, dict) or set(value) != set(keys.split()):
        raise PairError(f"{label}: unexpected or missing fields")


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise PairError(f"{label}: nonempty string required")


def _hash(value, label):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise PairError(f"{label}: lowercase SHA256 required")


def _decode(raw):
    def pairs(values):
        result = {}
        for key, value in values:
            if key in result:
                raise PairError("Duplicate JSON field")
            result[key] = value
        return result
    def constant(value):
        raise PairError(f"Nonfinite JSON value: {value}")
    result = json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)
    # Also reject overflowed JSON exponents, e.g. 1e999.
    json.dumps(result, allow_nan=False)
    return result


class _Inputs:
    def __init__(self):
        self.files = {}

    def read(self, path, expected=None):
        path = Path(path).resolve()
        raw = path.read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        if expected is not None and actual != expected:
            raise PairError(f"Artifact hash mismatch: {path}")
        if str(path) in self.files and self.files[str(path)] != actual:
            raise PairError("Input artifact changed during validation")
        self.files[str(path)] = actual
        return _decode(raw)

    def reference(self, ref, directory):
        _exact(ref, "path sha256", "file reference")
        _text(ref["path"], "reference path")
        _hash(ref["sha256"], "reference hash")
        path = Path(ref["path"])
        if not path.is_absolute():
            path = directory / path
        return self.read(path, ref["sha256"]), path.resolve().parent


def _splits(value):
    _exact(value, "train_task_ids validation_task_ids test_task_ids", "task splits")
    seen = set()
    for tasks in value.values():
        if not isinstance(tasks, list) or not tasks:
            raise PairError("Each task split must be a nonempty list")
        for task in tasks:
            _text(task, "task ID")
            if task in seen:
                raise PairError("Duplicate or overlapping task partitions")
            seen.add(task)
    return set(value["train_task_ids"])


def _policy(value):
    _exact(value, "schema_version min_target_gain max_preserve_regression min_pair_gain", "policy")
    if type(value["schema_version"]) is not int or value["schema_version"] != 1:
        raise PairError("Unsupported policy schema")
    for key in ("min_target_gain", "max_preserve_regression", "min_pair_gain"):
        number = value[key]
        if type(number) not in (int, float) or not math.isfinite(number) or not 0 <= number <= 1:
            raise PairError("Policy rates must be finite numbers in [0,1]")
    if value["min_target_gain"] <= 0 or value["min_pair_gain"] <= 0:
        raise PairError("Strictly positive improvement margins required")


def _context(value):
    _exact(value, "timing messages", "context")
    if value["timing"] != "pre_action":
        raise PairError("Context must be captured before candidate actions")
    messages = value["messages"]
    if not isinstance(messages, list) or not messages:
        raise PairError("Nonempty pre-action messages required")
    for index, message in enumerate(messages):
        _exact(message, "role content", "message")
        if message["role"] not in ("system", "user", "assistant", "tool"):
            raise PairError("Unsupported message role")
        if message["role"] == "system" and index != 0:
            raise PairError("System message must be first")
        _text(message["content"], "message content")
        if any(marker in message["content"].lower() for marker in ("<think>", "</think>")):
            raise PairError("Hidden reasoning is not preference context")
    if messages[-1]["role"] not in ("user", "tool") or not any(m["role"] == "user" for m in messages):
        raise PairError("Pre-action context must end before a new assistant action")
    return messages


def _evaluation(value, pair, patch_hash, expected_checkpoint=None):
    _exact(value, "kind partition evidence_kind task_id benchmark_id run_id protocol_sha256 parent_sha256 context_sha256 checkpoint_sha256 patch_sha256 policy_seed episodes", "evaluation")
    if value["kind"] != "paired_edit_evaluation":
        raise PairError("Trusted paired-edit evaluation required")
    for key in ("partition", "evidence_kind", "task_id", "benchmark_id", "run_id", "protocol_sha256", "parent_sha256", "policy_seed"):
        if value[key] != pair[key] or type(value[key]) is not type(pair[key]):
            raise PairError(f"Evaluation mismatch: {key}")
    if value["context_sha256"] != pair["context"]["sha256"] or value["patch_sha256"] != patch_hash:
        raise PairError("Evaluation context/action binding mismatch")
    _hash(value["checkpoint_sha256"], "evaluated checkpoint")
    if expected_checkpoint is not None and value["checkpoint_sha256"] != expected_checkpoint:
        raise PairError("Parent evaluation checkpoint mismatch")
    episodes = value["episodes"]
    if not isinstance(episodes, list):
        raise PairError("Per-episode evidence required")
    expected = {(condition, seed) for condition in ("target", "preserve") for seed in pair["scene_seeds"]}
    observed = set()
    counts = {"target": 0, "preserve": 0, "violations": 0}
    for episode in episodes:
        _exact(episode, "seed condition success violation", "episode")
        if type(episode["seed"]) is not int or type(episode["success"]) is not bool or type(episode["violation"]) is not bool:
            raise PairError("Invalid episode value types")
        _text(episode["condition"], "episode condition")
        key = (episode["condition"], episode["seed"])
        if key not in expected or key in observed:
            raise PairError("Duplicate or unregistered episode")
        observed.add(key)
        counts[episode["condition"]] += int(episode["success"])
        counts["violations"] += int(episode["violation"])
    if observed != expected:
        raise PairError("Incomplete paired episode coverage")
    return {"target": counts["target"] / len(pair["scene_seeds"]),
            "preserve": counts["preserve"] / len(pair["scene_seeds"]), "violations": counts["violations"]}


def _preference(parent, candidates, policy):
    admitted = [c["target"] - parent["target"] >= policy["min_target_gain"]
                and parent["preserve"] - c["preserve"] <= policy["max_preserve_regression"]
                and c["violations"] <= parent["violations"] for c in candidates]
    if sum(admitted) == 1:
        return admitted.index(True), "only_one_admissible"
    if not any(admitted):
        return None, "neither_admissible"
    for index in (0, 1):
        better, other = candidates[index], candidates[1-index]
        if (better["target"] - other["target"] >= policy["min_pair_gain"]
                and better["preserve"] >= other["preserve"] and better["violations"] <= other["violations"]):
            return index, "admissible_target_dominance"
    return None, "tie_or_retention_tradeoff"


def validate(source_path):
    """Return preference records and a separate provenance/exclusion audit."""
    source_path = Path(source_path).resolve()
    inputs = _Inputs()
    source = inputs.read(source_path)
    _exact(source, "schema_version evidence_kind task_splits policy pairs", "source manifest")
    if type(source["schema_version"]) is not int or source["schema_version"] != 1:
        raise PairError("Unsupported source schema")
    if source["evidence_kind"] not in ("synthetic", "research"):
        raise PairError("Explicit evidence kind required")
    splits, _ = inputs.reference(source["task_splits"], source_path.parent)
    train = _splits(splits)
    policy, _ = inputs.reference(source["policy"], source_path.parent)
    _policy(policy)
    if not isinstance(source["pairs"], list) or not source["pairs"]:
        raise PairError("Source must reference at least one pair")
    records, audit, seen_ids, seen_examples = [], [], set(), set()
    for reference in source["pairs"]:
        pair, folder = inputs.reference(reference, source_path.parent)
        _exact(pair, "pair_id task_id benchmark_id run_id partition evidence_kind protocol_sha256 parent_sha256 policy_seed scene_seeds context parent_evaluation candidates", "pair")
        for key in ("pair_id", "task_id", "benchmark_id", "run_id"):
            _text(pair[key], key)
        if pair["pair_id"] in seen_ids:
            raise PairError("Duplicate pair ID")
        seen_ids.add(pair["pair_id"])
        if pair["partition"] != "train" or pair["task_id"] not in train:
            raise PairError("Held-out or unregistered task cannot enter preferences")
        if pair["evidence_kind"] != source["evidence_kind"]:
            raise PairError("Mixed research and synthetic evidence")
        for key in ("protocol_sha256", "parent_sha256"):
            _hash(pair[key], key)
        seeds = pair["scene_seeds"]
        if type(pair["policy_seed"]) is not int or not isinstance(seeds, list) or not seeds or any(type(s) is not int for s in seeds) or len(set(seeds)) != len(seeds):
            raise PairError("Distinct integer scene seeds and integer policy seed required")
        context, _ = inputs.reference(pair["context"], folder)
        messages = _context(context)
        parent, _ = inputs.reference(pair["parent_evaluation"], folder)
        parent_metrics = _evaluation(parent, pair, None, pair["parent_sha256"])
        if not isinstance(pair["candidates"], list) or len(pair["candidates"]) != 2:
            raise PairError("Exactly two matched candidates required")
        actions, metrics, checkpoints = [], [], []
        for candidate in pair["candidates"]:
            _exact(candidate, "action evaluation source_model", "candidate")
            _text(candidate["source_model"], "source model")
            action, _ = inputs.reference(candidate["action"], folder)
            validate_patch(action)
            if action["parent_sha256"] != pair["parent_sha256"]:
                raise PairError("Candidate parent mismatch; sequential edits are not paired")
            if any(marker in action["hypothesis"].lower() for marker in ("<think>", "</think>")):
                raise PairError("Hidden reasoning is not a preference target")
            evaluation, _ = inputs.reference(candidate["evaluation"], folder)
            metrics.append(_evaluation(evaluation, pair, object_digest(action)))
            actions.append(action)
            checkpoints.append(evaluation["checkpoint_sha256"])
        if pair["candidates"][0]["source_model"] != pair["candidates"][1]["source_model"]:
            raise PairError("Matched candidates must use the same source model")
        if object_digest(actions[0]) == object_digest(actions[1]) or checkpoints[0] == checkpoints[1]:
            raise PairError("Preference candidates must be distinct")
        chosen, reason = _preference(parent_metrics, metrics, policy)
        entry = {"pair_id": pair["pair_id"], "task_id": pair["task_id"], "benchmark_id": pair["benchmark_id"],
                 "source_model": pair["candidates"][0]["source_model"],
                 "pair_reference": reference, "parent": parent_metrics, "candidates": metrics,
                 "chosen_index": chosen, "reason": reason, "record_index": None}
        if chosen is not None:
            record = {"prompt": messages,
                      "chosen": json.dumps(actions[chosen], sort_keys=True, allow_nan=False),
                      "rejected": json.dumps(actions[1-chosen], sort_keys=True, allow_nan=False)}
            fingerprint = object_digest(record)
            if fingerprint in seen_examples:
                raise PairError("Duplicate preference example")
            seen_examples.add(fingerprint)
            entry["record_index"] = len(records)
            records.append(record)
        audit.append(entry)
    return records, {"schema_version": 1, "evidence_kind": source["evidence_kind"],
                     "source_path": str(source_path), "policy": policy, "input_files": inputs.files,
                     "admitted": len(records), "excluded": len(audit)-len(records), "pairs": audit,
                     "trust_boundary": "Trusted evaluator required; hashes do not authenticate outcomes or model authorship"}


def export(source_path, output):
    records, audit = validate(source_path)
    output = Path(output).absolute()
    if output.exists() or output.is_symlink():
        raise PairError("Preference output must be a new directory")
    resolved = output.resolve()
    if any(resolved == Path(p) or resolved in Path(p).parents for p in audit["input_files"]):
        raise PairError("Output cannot contain input artifacts")
    output.mkdir(parents=True, exist_ok=False)
    try:
        with (output / "preferences.jsonl").open("x") as handle:
            for record in records:
                handle.write(json.dumps(record, allow_nan=False) + "\n")
        audit["preferences_sha256"] = hashlib.sha256((output / "preferences.jsonl").read_bytes()).hexdigest()
        with (output / "provenance.json").open("x") as handle:
            json.dump(audit, handle, indent=2, allow_nan=False)
            handle.write("\n")
        for path, expected in audit["input_files"].items():
            if hashlib.sha256(Path(path).read_bytes()).hexdigest() != expected:
                raise PairError("Input changed before export completed")
    except BaseException:
        shutil.rmtree(output)
        raise
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("validate", "export"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.command == "export":
        if args.output is None:
            parser.error("export requires --output")
        audit = export(args.source, args.output)
    else:
        if args.output is not None:
            parser.error("validate does not write output")
        _, audit = validate(args.source)
    print(json.dumps({k: audit[k] for k in ("evidence_kind", "admitted", "excluded")}, indent=2))


if __name__ == "__main__":
    main()
