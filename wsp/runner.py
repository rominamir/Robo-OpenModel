"""One fresh-checkpoint repair trial, with bounded retries and withheld final scenes."""
from __future__ import annotations

import json
import math
from pathlib import Path
import random

from .agents import Agent, WORKER, REVIEWER
from .common import command_json, digest, object_digest, event, read_json, write_json
from .patches import apply_patch, inspect_checkpoint

METRIC_DEFINITIONS = {"target": "Fraction of target-condition episodes that succeeded; higher is better, 0 means all failed.",
                      "preserve": "Fraction of preservation episodes that succeeded; higher is better.",
                      "violations": "Count of constraint-violating episodes; lower is better."}


def validate_metrics(result, seeds):
    if (not isinstance(seeds, (list, tuple)) or not seeds
            or any(type(seed) is not int for seed in seeds)
            or len(set(seeds)) != len(seeds)):
        raise ValueError("Requested seeds must be nonempty unique integers")
    if not isinstance(result, dict):
        raise ValueError("Adapter evaluation must return an object")
    rows = result.get("episodes")
    expected = {(s, c) for s in seeds for c in ("target", "preserve")}
    if not isinstance(rows, list) or len(rows) != len(expected):
        raise ValueError("Adapter must return one episode per requested seed and condition")
    actual = set()
    for row in rows:
        if (not isinstance(row, dict) or type(row.get("seed")) is not int
                or type(row.get("condition")) is not str):
            raise ValueError("Episode rows require an integer seed and string condition")
        key = (row.get("seed"), row.get("condition"))
        if key in actual or key not in expected:
            raise ValueError("Duplicate or unrequested episode")
        if type(row.get("success")) is not bool or type(row.get("violation")) is not bool:
            raise ValueError("success/violation must be bool, not inferred aggregate scores")
        actual.add(key)
    return {"target": sum(r["success"] for r in rows if r["condition"] == "target") / len(seeds),
            "preserve": sum(r["success"] for r in rows if r["condition"] == "preserve") / len(seeds),
            "violations": sum(r["violation"] for r in rows)}


def passes(candidate, original, current, gate):
    return (candidate["target"] >= original["target"] + gate["min_improvement"]
            and candidate["target"] > current["target"]
            and candidate["preserve"] >= original["preserve"] - gate["max_regression"]
            and candidate["violations"] <= original["violations"])


def cumulative_delta(original, candidate, limits):
    import numpy as np
    from safetensors.numpy import load_file
    before, after = load_file(str(original)), load_file(str(candidate))
    if set(before) != set(after):
        raise ValueError("Candidate must preserve the exact tensor names")
    changed = 0
    squared = 0.0
    max_abs = 0.0
    for key in before:
        if before[key].shape != after[key].shape or before[key].dtype != after[key].dtype:
            raise ValueError("Candidate must preserve tensor shapes and dtypes")
        if not np.isfinite(before[key]).all() or not np.isfinite(after[key]).all():
            raise ValueError("Non-finite checkpoint values cannot pass cumulative checks")
        if not np.issubdtype(before[key].dtype, np.floating):
            if not np.array_equal(before[key], after[key]):
                raise ValueError("Non-floating checkpoint tensors must remain unchanged")
            continue
        with np.errstate(over="ignore", invalid="ignore"):
            delta = after[key].astype(np.float64) - before[key].astype(np.float64)
        if not np.isfinite(delta).all():
            raise ValueError("Non-finite cumulative delta")
        changed += int(np.count_nonzero(delta))
        with np.errstate(over="ignore", invalid="ignore"):
            squared += float(np.sum(delta * delta))
        max_abs = max(max_abs, float(np.max(np.abs(delta), initial=0)))
    if not math.isfinite(squared) or changed > limits["max_changed"] or max_abs > limits["max_abs_delta"] or math.sqrt(squared) > limits["max_l2_delta"]:
        raise ValueError("Cumulative edit budget against frozen baseline exceeded")
    return {"changed_parameters": changed, "l2_delta": math.sqrt(squared), "max_abs_delta": max_abs}


def random_patch(checkpoint, allowed, limits, rng):
    from safetensors.numpy import load_file
    tensors = load_file(str(checkpoint))
    eligible = [k for k in allowed if tensors[k].size]
    key = rng.choice(eligible)
    # A declared simple random baseline; not falsely described as norm-matched.
    count = min(limits.get("random_changed", 16), limits["max_changed"], tensors[key].size)
    magnitude = min(limits["max_abs_delta"], limits["max_l2_delta"] / math.sqrt(max(count, 1))) * 0.25
    return {"parent_sha256": digest(checkpoint), "hypothesis": "Random-search control",
            "edits": [{"tensor": key, "indices": rng.sample(range(tensors[key].size), count),
                       "operation": "add", "values": [rng.uniform(-magnitude, magnitude) for _ in range(count)]}]}


def run_trial(benchmark, task, method, agent_config, reviewer_config, settings, output,
              *, seed, final=False, client_factory=Agent):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    log = output / "events.jsonl"
    original = Path(benchmark["checkpoint"]).resolve()
    if digest(original) != benchmark["checkpoint_sha256"]:
        raise ValueError("Frozen robot checkpoint hash mismatch")
    current = original
    worker = client_factory(agent_config) if method not in ("random", "no_op") else None
    use_reviewer = worker and not (task["partition"] == "train" and settings.get("training_review_mode") == "deterministic")
    reviewer = client_factory(reviewer_config) if use_reviewer else None
    reviewer_id = reviewer_config["model"] if reviewer else "deterministic-gate"
    limits = settings["patch_limits"]
    rng = random.Random(seed)
    usage = {"episodes": 0, "proposals": 0, "invalid": 0, "accepted": 0}
    budget = settings["max_episodes_per_trial"]
    protocol = {"benchmark_id": benchmark["id"], "task_id": task["id"],
                "condition": task["condition"], "run_seed": seed,
                "work_dir": str(output), "protocol_version": 1}

    def call(operation, checkpoint, **kw):
        if digest(original) != benchmark["checkpoint_sha256"]:
            raise RuntimeError("Baseline checkpoint modified during trial")
        before_hash = digest(checkpoint)
        try:
            response = command_json(benchmark["adapter_command"],
                            {**protocol, "operation": operation, "checkpoint": str(checkpoint), **kw},
                            timeout=settings.get("adapter_timeout_seconds", 1800))
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f"Adapter protocol failure: {exc}") from exc
        if digest(checkpoint) != before_hash:
            raise RuntimeError("Adapter mutated its input checkpoint")
        if operation == "observe" and (type(response.get("new_rollouts")) is not int
                                       or response["new_rollouts"] != 0):
            raise RuntimeError("observe must explicitly report zero new_rollouts and reuse recorded practice data")
        return response

    def evaluate(checkpoint, scene_split, label):
        seeds = task[scene_split + "_seeds"]
        charge = 2 * len(seeds)
        if usage["episodes"] + charge > budget:
            raise ValueError("Episode budget exhausted (including baseline and checker rollouts)")
        usage["episodes"] += charge  # Charge failures too; no free simulator retries.
        raw = call("evaluate", checkpoint, scene_split=scene_split, seeds=seeds)
        try:
            score = validate_metrics(raw, seeds)
        except (ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(f"Adapter metric protocol failure: {exc}") from exc
        path = output / (label + ".json")
        write_json(path, {"checkpoint_sha256": digest(checkpoint), "scene_split": scene_split,
                          "metrics": score, "episodes": raw["episodes"],
                          "diagnostics": raw.get("diagnostics", {})})
        event(log, "evaluation", label=label, metrics=score, charged_episodes=charge)
        return score, path

    initial, _ = evaluate(original, "practice", "baseline-practice")
    initial_selection, _ = evaluate(original, "selection", "baseline-selection")
    best, best_selection = initial, initial_selection
    feedback = []
    training_records = []
    maximum = 0 if method == "no_op" else settings["max_proposals"]
    for attempt in range(maximum):
        usage["proposals"] += 1
        messages = None
        try:
            observation = call("observe", current, seeds=task["practice_seeds"], scene_split="practice")
            context = {"task": {"id": task["id"], "description": task["description"]},
                       "checkpoint_sha256": digest(current),
                       "tensors": inspect_checkpoint(current, tensors=benchmark["allowed_tensors"]),
                       "observation": observation, "current_metrics": best,
                       "original_metrics": initial, "metric_definitions": METRIC_DEFINITIONS,
                       "limits": limits, "feedback": feedback[-4:]}
            if worker:
                patch, messages = worker.respond(WORKER, context, seed + attempt)
            else:
                patch = random_patch(current, benchmark["allowed_tensors"], limits, rng)
            write_json(output / f"proposal-{attempt}.json", patch)
            candidate = output / f"candidate-{attempt}.safetensors"
            manifest = apply_patch(current, candidate, patch, allowed_tensors=benchmark["allowed_tensors"],
                                   **{k: limits[k] for k in ("max_changed", "max_abs_delta", "max_l2_delta")})
            cumulative = cumulative_delta(original, candidate, limits)
            write_json(output / f"patch-{attempt}.json", {**manifest, "cumulative": cumulative})
            if not patch["edits"]:
                feedback.append({"issue": "No-op; current checkpoint retained"})
                event(log, "no_op", attempt=attempt)
                continue
            score, evidence = evaluate(candidate, "practice", f"candidate-{attempt}-practice")
            deterministic_pass = passes(score, initial, best, settings["gate"])
            review = {"verdict": "accept", "feedback": "Deterministic-only review condition", "issues": []}
            if reviewer:
                # Fresh reviewer sees evidence, not worker conversation or final test data.
                candidate_observation = call("observe", candidate, seeds=task["practice_seeds"],
                                             scene_split="practice")
                review, _ = reviewer.respond(REVIEWER,
                    {"patch": patch, "before": best, "baseline": initial, "after": score,
                     "metric_definitions": METRIC_DEFINITIONS,
                     "deterministic_gate_passed": deterministic_pass, "gate": settings["gate"],
                     "before_observation": observation,
                     "candidate_observation": candidate_observation,
                     "candidate_evaluation": read_json(evidence)}, seed + attempt)
                if review.get("verdict") not in ("accept", "revise", "reject"):
                    raise ValueError("Reviewer returned invalid verdict")
            write_json(output / f"review-{attempt}.json", review)
            accepted = False
            if deterministic_pass and review["verdict"] == "accept":
                selection, selection_path = evaluate(candidate, "selection", f"candidate-{attempt}-selection")
                accepted = passes(selection, initial_selection, best_selection, settings["gate"])
                if accepted:
                    current, best, best_selection = candidate, score, selection
                    usage["accepted"] += 1
                    if task["partition"] == "train" and messages:
                        acceptance_path = output / f"acceptance-{attempt}.json"
                        write_json(acceptance_path, {"kind": "accepted_patch", "task_id": task["id"],
                            "benchmark_id": benchmark["id"], "run_id": output.name,
                            "patch_sha256": object_digest(patch), "parent_sha256": patch["parent_sha256"],
                            "candidate_sha256": digest(candidate), "gate_passed": True,
                            "practice": score, "selection": selection,
                            "review": {"verdict": "accept", "reviewer_id": reviewer_id}})
                        training_records.append({"split": "train", "task_id": task["id"],
                            "benchmark_id": benchmark["id"], "run_id": output.name,
                            "source_model": agent_config["model"], "accepted": True,
                            "review": {"verdict": "accept", "reviewer_id": reviewer_id},
                            "evaluation": {"split": "train", "passed": True,
                                           "artifact": str(acceptance_path), "sha256": digest(acceptance_path)},
                            "messages": messages})
            feedback.append({"review": review, "metrics": score, "accepted": accepted})
            event(log, "decision", attempt=attempt, accepted=accepted, review=review)
        except (ValueError, KeyError, TypeError) as exc:
            # A bad proposal consumes a turn and gets repair feedback; it never passes silently.
            usage["invalid"] += 1
            feedback.append({"issue": str(exc), "action": "Revise the proposal"})
            event(log, "invalid_proposal", attempt=attempt, error=str(exc))
    if digest(original) != benchmark["checkpoint_sha256"]:
        raise ValueError("Original checkpoint integrity failed")
    result = {"status": "completed", "research_evidence": benchmark.get("kind") != "smoke",
              "benchmark_id": benchmark["id"], "task_id": task["id"], "partition": task["partition"],
              "method": method, "seed": seed, "original_sha256": digest(original),
              "selected_checkpoint": str(current), "selected_sha256": digest(current),
              "practice": best, "selection": best_selection, "usage": usage,
              "worker_calls": worker.calls if worker else 0, "reviewer_calls": reviewer.calls if reviewer else 0,
              "worker_tokens": worker.tokens if worker else 0, "reviewer_tokens": reviewer.tokens if reviewer else 0}
    result["inference_accounting"] = {name: {"http_attempts": getattr(agent, "http_attempts", 0),
        "responses_without_token_usage": getattr(agent, "usage_unknown", 0),
        "note": "Failed/retried calls may have incurred unreported usage; tokens are reported usage only"}
        for name, agent in (("worker", worker), ("reviewer", reviewer)) if agent}
    if final:
        before, _ = evaluate(original, "test", "final-original")
        after, _ = evaluate(current, "test", "final-selected")
        result["final_test"] = {"original": before, "selected": after}
    with open(output / "training-records.jsonl", "w") as f:
        for row in training_records:
            f.write(json.dumps(row) + "\n")
    write_json(output / "result.json", result)
    return result
