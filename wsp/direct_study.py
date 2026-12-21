"""Plan and audit a direct-pretrained-Qwen robotics editor study.

This command never launches an agent, simulator, endpoint, or paid API request.
Configuration validity is distinct from the missing nested execution integration.
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
from urllib.parse import urlparse

from .common import digest, object_digest


DEFAULT_CONFIG = Path(__file__).resolve().parents[1] / "configs/direct-qwen-study.json"
CAPABILITIES = {
    "smolvla-repair": {"vision", "sensor_trace_read", "weight_read_write", "fixed_architecture", "paired_evaluation"},
    "wisp-synthesis": {"vision", "sensor_trace_read", "weight_read_write", "architecture_write", "no_reward_feedback", "last_policy_selection"},
}
EXECUTION_BLOCKERS = [
    "Nested development evaluator and budget-reserving outer executor are not integrated",
    "Direct-pretrained candidate serving identity and native benchmark execution need integration",
]
STAGES = [
    {"id": "assets", "worker": "benchmark_integration_worker", "reviewer": "independent_integration_reviewer", "gate": "Pinned assets, native tools and fresh baseline evidence"},
    {"id": "baseline", "worker": "benchmark_runner", "reviewer": "independent_evidence_reviewer", "gate": "Astra and base Qwen use the same within-benchmark tools and budgets"},
    {"id": "qwen_patch", "worker": "fixed_outer_patch_proposer", "reviewer": "independent_patch_reviewer", "gate": "Direct pretrained weights only; exact parent, dtype, whitelist and cumulative limits"},
    {"id": "development", "worker": "nested_robot_evaluation_worker", "reviewer": "independent_evidence_reviewer", "gate": "Fresh development cohort; deterministic downstream robotics promotion or rollback"},
    {"id": "freeze", "worker": "release_worker", "reviewer": "independent_release_reviewer", "gate": "One immutable selected Qwen and frozen protocol before final outcomes"},
    {"id": "final", "worker": "paired_benchmark_runner", "reviewer": "independent_evidence_reviewer", "gate": "Astra, base Qwen and directly edited Qwen on identical registered held-out instances"},
    {"id": "report", "worker": "analysis_worker", "reviewer": "independent_statistics_reviewer", "gate": "Absolute reference gap, defined gap closure, uncertainty and all costs/failures"},
]


def _load(path):
    def pairs(items):
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError("Duplicate JSON field")
            result[key] = value
        return result
    value = json.loads(Path(path).read_text(), object_pairs_hook=pairs,
                       parse_constant=lambda _: (_ for _ in ()).throw(ValueError("Nonfinite JSON")))
    json.dumps(value, allow_nan=False)
    return value


def _sha(value, length=64):
    return isinstance(value, str) and re.fullmatch(f"[0-9a-f]{{{length}}}", value) is not None


def _positive(value):
    return type(value) is int and value > 0


def _secret_free(value):
    if isinstance(value, dict):
        if any(k.lower() in {"api_key", "password", "secret", "token", "authorization"} for k in value):
            raise ValueError("Literal credential fields are forbidden; use auth_env names")
        for item in value.values():
            _secret_free(item)
    elif isinstance(value, list):
        for item in value:
            _secret_free(item)


def reference_gap(base, edited, astra):
    """Descriptive fractions only; task/run-aware uncertainty is a separate analysis."""
    for value in (base, edited, astra):
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Success rates must be finite fractions in [0,1]")
    gap = astra - base
    return {"base_gap_pp": 100 * gap, "edited_gap_pp": 100 * (astra - edited),
            "edited_gain_pp": 100 * (edited - base),
            "gap_closed_fraction": (edited - base) / gap if gap > 0 else None,
            "gap_closure_defined": gap > 0,
            "note": "Do not clip negative or >1 closure; undefined when Astra is not ahead of base. Descriptive, not significance."}


def plan(config):
    return {"study_kind": "direct_pretrained_editor", "primary_arms": ["astra_reference", "qwen_base", "qwen_direct"],
            "secondary_controls": ["qwen_random_edit", "qwen_sft"], "stages": STAGES,
            "benchmark_order": [b.get("id") for b in config.get("benchmarks", [])],
            "qwen_update": "Direct non-gradient pretrained-weight edits; no trained LoRA prerequisite",
            "deployment": "One frozen Qwen checkpoint across tasks; fresh robot-policy edits and context per task",
            "execution_implemented": False, "execution_blockers": EXECUTION_BLOCKERS}


def doctor(config, root, *, phase="development"):
    root = Path(root).resolve()
    issues = []

    def issue(message):
        issues.append(message)

    def artifact(ref, label):
        if not isinstance(ref, dict) or set(ref) != {"path", "sha256"} or not isinstance(ref.get("path"), str) or not ref["path"] or not _sha(ref.get("sha256")):
            issue(f"{label}: pinned file path and SHA256 required")
            return None
        path = Path(ref["path"])
        path = path if path.is_absolute() else root / path
        if not path.is_file() or digest(path) != ref["sha256"]:
            issue(f"{label}: file missing or hash mismatch")
            return None
        try:
            value = _load(path)
            if not isinstance(value, dict):
                raise ValueError("Object artifact required")
            return value
        except (ValueError, OSError):
            issue(f"{label}: valid JSON artifact required")
            return None

    _secret_free(config)
    if config.get("schema_version") != 1 or type(config.get("schema_version")) is not int or config.get("study_kind") != "direct_pretrained_editor":
        issue("Explicit direct_pretrained_editor schema version 1 required")
    if config.get("evidence_kind") != "research":
        issue("Research manifest required; synthetic fixtures cannot authorize robotics runs")
    if config.get("qwen_update_method") != "direct_non_gradient_pretrained_weights":
        issue("Main method must directly edit pretrained Qwen weights, not substitute SFT or LoRA training")
    editor = config.get("editor", {})
    if not isinstance(editor.get("model_id"), str) or not editor["model_id"] or not _sha(editor.get("revision"), 40):
        issue("Pin base Qwen model ID and exact revision")
    manifest = artifact(editor.get("checkpoint_manifest"), "Qwen checkpoint manifest")
    if manifest is not None:
        try:
            from .model_patches import checkpoint_manifest
            model_root = Path(editor.get("checkpoint_path") or "")
            model_root = model_root if model_root.is_absolute() else root / model_root
            if checkpoint_manifest(model_root) != manifest:
                issue("Qwen checkpoint bytes/layout differ from pinned full manifest")
        except (ValueError, OSError, ImportError, KeyError, TypeError) as exc:
            issue(f"Qwen checkpoint verification unavailable or invalid: {type(exc).__name__}")
    allowed = editor.get("allowed_tensors")
    if not isinstance(allowed, list) or not allowed or any(not isinstance(n, str) or ".mlp." not in n or "vision" in n or "visual" in n for n in allowed) or len(set(allowed)) != len(allowed):
        issue("Explicit unique language-MLP tensor whitelist required for initial direct-edit study")
    for scope in ("step_limits", "cumulative_limits"):
        limits = editor.get(scope, {})
        if not isinstance(limits, dict) or not _positive(limits.get("max_changed")) or any(type(limits.get(k)) not in (int, float) or not math.isfinite(limits[k]) or limits[k] <= 0 for k in ("max_abs_delta", "max_l2_delta")):
            issue(f"Register positive direct-Qwen {scope}; parent and original-relative budgets are distinct")

    endpoints = config.get("endpoints", {})
    arms = config.get("arms", {})
    for arm in ("astra_reference", "qwen_base", "qwen_direct"):
        if not isinstance(arms.get(arm), dict) or arms[arm].get("enabled") is not True or arms[arm].get("endpoint") not in endpoints:
            issue(f"{arm}: enabled arm with explicit endpoint required")
    for arm in ("qwen_random_edit", "qwen_sft"):
        if not isinstance(arms.get(arm), dict) or type(arms[arm].get("enabled")) is not bool:
            issue(f"{arm}: explicitly declare control enabled or deferred")
    used = {a.get("endpoint") for a in arms.values() if isinstance(a, dict) and a.get("enabled") is True}
    proposer = config.get("outer_proposer", {})
    if proposer.get("mode") != "fixed_editor" or proposer.get("endpoint") not in endpoints:
        issue("Register a fixed outer patch proposer separately from the Astra reference role")
    else:
        used.add(proposer["endpoint"])
        if proposer["endpoint"] != arms.get("astra_reference", {}).get("endpoint"):
            issue("Primary fixed outer proposer must use the registered Astra model")
    if proposer.get("separate_context_and_cost_ledger") is not True or proposer.get("final_test_access") is not False:
        issue("Outer Astra proposer requires separate reference context/cost and no final-test access")
    if any(config.get("comparison_protocol", {}).get(k) is not True for k in ("same_tools_per_benchmark", "same_episode_budget", "separate_agent_contexts", "fixed_qwen_deployment")):
        issue("Register matched comparison tools, budgets, isolated contexts and frozen deployed Qwen")
    gate = config.get("promotion_gate", {})
    for key in ("min_target_gain", "max_retention_regression", "max_invalid_rate"):
        value = gate.get(key)
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1 or (key == "min_target_gain" and value <= 0):
            issue(f"Register downstream development gate: {key}")
    reviewer = config.get("reviewer", {})
    if reviewer.get("endpoint") != arms.get("qwen_base", {}).get("endpoint") or reviewer.get("frozen") is not True or reviewer.get("authority") != "advisory":
        issue("Common comparison reviewer must be frozen base Qwen with advisory authority")
    for name in sorted(x for x in used if isinstance(x, str)):
        endpoint = endpoints.get(name, {})
        route = endpoint.get("transport")
        if route == "codex_subscription":
            command = endpoint.get("command")
            if not isinstance(command, list) or not command or not all(isinstance(x, str) and x for x in command) or not shutil.which(command[0]):
                issue(f"{name}: executable Codex subscription command required")
            if endpoint.get("base_url") is not None or endpoint.get("paid") is not False:
                issue(f"{name}: subscription route must be explicitly distinct from paid HTTP API")
        else:
            parsed = urlparse(endpoint.get("base_url") or "")
            if route not in ("openai_compatible", "openai_responses") or parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.username or parsed.password or parsed.query:
                issue(f"{name}: explicit supported route and credential-free endpoint URL required")
        identity_policy = endpoint.get("identity_policy")
        if not isinstance(endpoint.get("model"), str) or not endpoint["model"]:
            issue(f"{name}: exact requested model identifier required; Astra is not an assumed alias")
        if identity_policy == "provider_alias_recorded":
            if endpoint.get("provider") != "openai":
                issue(f"{name}: provider-alias mode is limited to the explicitly recorded OpenAI reference")
        elif identity_policy not in ("immutable_snapshot", "checkpoint_revision") or not isinstance(endpoint.get("snapshot"), str) or not endpoint["snapshot"]:
            issue(f"{name}: snapshot identity or explicit provider-alias recording policy required")
        verification = artifact(endpoint.get("verification"), f"{name} endpoint verification")
        if verification is not None and (verification.get("model") != endpoint.get("model") or verification.get("snapshot") != endpoint.get("snapshot") or verification.get("base_url") != endpoint.get("base_url") or verification.get("transport") != route or verification.get("identity_policy") != identity_policy or verification.get("access_verified") is not True):
            issue(f"{name}: verification does not match endpoint identity/access")
        if verification is not None and route == "codex_subscription" and verification.get("command_digest") != object_digest(endpoint.get("command")):
            issue(f"{name}: subscription command differs from verified command")
        if verification is not None and not {"text", "image", "tool_calls"} <= set(verification.get("capabilities", [])):
            issue(f"{name}: image and tool interface support not verified")
        if type(endpoint.get("paid")) is not bool:
            issue(f"{name}: declare paid API or local/subscription billing route")
        if endpoint.get("paid") is True:
            env = endpoint.get("auth_env")
            if not isinstance(env, str) or not re.fullmatch(r"[A-Z][A-Z0-9_]*", env) or not os.environ.get(env):
                issue(f"{name}: configured authentication environment variable is unavailable")
            cap = config.get("budgets", {}).get("api_usd_cap")
            if type(cap) not in (int, float) or not math.isfinite(cap) or cap <= 0:
                issue("Paid calls blocked until a positive authorized API dollar cap is registered")
    budgets = config.get("budgets", {})
    for key in ("max_outer_candidates", "max_total_episodes", "max_total_model_calls", "max_total_output_tokens", "wall_time_seconds"):
        if not _positive(budgets.get(key)):
            issue(f"Register positive budget: {key}")
    cohorts = config.get("cohorts", {})
    seen = {}
    task_ids = set()
    for key in ("development", "selection", "final"):
        rows = cohorts.get(key)
        if not isinstance(rows, list) or not rows:
            issue(f"Register nonempty {key} task/lineage cohort")
            continue
        for row in rows:
            if not isinstance(row, dict) or not all(isinstance(row.get(k), str) and row[k] and "PLACEHOLDER" not in row[k] and "UNSPECIFIED" not in row[k] for k in ("task_id", "lineage_group", "benchmark_id")):
                issue("Cohort entries need actual task, lineage group and benchmark IDs")
                continue
            identities = {("task", row["task_id"]), ("lineage", row["lineage_group"])}
            if row["task_id"] in task_ids or any(identity in seen and seen[identity] != key for identity in identities):
                issue("Task duplication or lineage overlap across registered cohorts")
            task_ids.add(row["task_id"])
            for identity in identities:
                seen[identity] = key
            if row["benchmark_id"] not in CAPABILITIES:
                issue("Unrecognized benchmark in cohort")
    benchmarks = config.get("benchmarks", [])
    if not isinstance(benchmarks, list) or [b.get("id") for b in benchmarks if isinstance(b, dict)] != ["smolvla-repair", "wisp-synthesis"]:
        issue("Register SmolVLA first and WISP second as distinct native benchmark interfaces")
        benchmarks = []
    for benchmark in benchmarks:
        name = benchmark["id"]
        expected = CAPABILITIES[name]
        if benchmark.get("status") != "verified":
            issue(f"{name}: benchmark integration is not verified")
        if not _positive(benchmark.get("max_episodes_per_trial")) or not _positive(benchmark.get("max_editor_calls_per_trial")):
            issue(f"{name}: register native trial budgets")
        if name == "wisp-synthesis" and (benchmark.get("selection") != "last_policy" or benchmark.get("editor_feedback") != "visual_sensor_only" or benchmark.get("reviewer_mode") != "native_no_scalar_checker"):
            issue("WISP must preserve last-policy selection and exclude explicit success/reward feedback")
        if name == "smolvla-repair" and benchmark.get("selection") != "registered_repair_gate":
            issue("SmolVLA requires its registered repair/retention gate")
        protocol = artifact(benchmark.get("protocol"), f"{name} protocol")
        argv = benchmark.get("adapter_command")
        if not isinstance(argv, list) or not argv or any(not isinstance(x, str) or not x for x in argv) or not shutil.which(argv[0]):
            issue(f"{name}: executable native adapter argv required")
        assets = benchmark.get("assets")
        if not isinstance(assets, list) or not assets:
            issue(f"{name}: pinned native source/config/assets required")
            assets = []
        for asset in assets:
            if not isinstance(asset, dict) or not all(asset.get(k) for k in ("path", "sha256", "source_url", "license")):
                issue(f"{name}: asset provenance incomplete")
                continue
            path = Path(asset["path"])
            path = path if path.is_absolute() else root / path
            if not _sha(asset["sha256"]) or not path.is_file() or digest(path) != asset["sha256"]:
                issue(f"{name}: asset missing or changed")
        review = artifact(benchmark.get("integration_review"), f"{name} integration review")
        if protocol is not None and (protocol.get("benchmark_id") != name or set(protocol.get("capabilities", [])) != expected):
            issue(f"{name}: protocol native capabilities mismatch")
        if review is not None:
            if (review.get("benchmark_id") != name or review.get("approved") is not True or not review.get("reviewer_id") or review.get("reviewer_id") == review.get("worker_id") or review.get("protocol_sha256") != (benchmark.get("protocol") or {}).get("sha256") or review.get("assets_digest") != object_digest(assets) or review.get("adapter_command_digest") != object_digest(argv)):
                issue(f"{name}: review is not independent or bound to current assets/protocol/command")
            baseline = artifact(review.get("baseline_evidence"), f"{name} fresh baseline evidence")
            if baseline is not None and (baseline.get("benchmark_id") != name or baseline.get("kind") != "fresh_native_baseline" or baseline.get("research_evidence") is not True or not isinstance(baseline.get("episodes"), list) or not baseline["episodes"]):
                issue(f"{name}: real baseline episode evidence required")
    if phase == "final":
        release = artifact(config.get("frozen_release"), "Frozen direct-Qwen release")
        if release is not None and (release.get("sealed") is not True or release.get("update_method") != "direct_non_gradient_pretrained_weights" or not _sha(release.get("checkpoint_manifest_sha256")) or release.get("protocol_sha256") != object_digest({"benchmarks": benchmarks, "cohorts": cohorts})):
            issue("Final comparison requires sealed direct-weight checkpoint and registered benchmark/cohort identity")
        if release is not None:
            candidate = artifact(release.get("checkpoint_manifest"), "Sealed candidate checkpoint manifest")
            if candidate is not None:
                try:
                    from .model_patches import checkpoint_manifest
                    candidate_path = Path(release.get("checkpoint_path") or "")
                    candidate_path = candidate_path if candidate_path.is_absolute() else root / candidate_path
                    actual = checkpoint_manifest(candidate_path)
                    if actual != candidate or actual["sha256"] != release.get("checkpoint_manifest_sha256"):
                        issue("Sealed candidate bytes/layout differ from pinned manifest")
                except (ValueError, OSError, ImportError, KeyError, TypeError) as exc:
                    issue(f"Sealed candidate verification unavailable or invalid: {type(exc).__name__}")
        if arms.get("qwen_random_edit", {}).get("enabled") is not True:
            issue("Matched random Qwen-edit control is deferred; confirmatory final comparison is not ready")
    return {"status": "blocked", "configuration_ready": not issues, "execution_ready": False,
            "phase": phase, "config_sha256": object_digest(config), "issues": issues,
            "execution_blockers": EXECUTION_BLOCKERS,
            "limitations": ["Provider aliases are not immutable snapshots; retain dated access receipts and returned model identity"],
            "trust_boundary": "Read-only local checks; no endpoint calls, outcome authentication, budget reservation or job execution"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("plan", "doctor"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--phase", choices=("development", "final"), default="development")
    args = parser.parse_args()
    try:
        config = _load(args.config)
        result = plan(config) if args.command == "plan" else doctor(config, args.config.resolve().parents[1], phase=args.phase)
    except (ValueError, TypeError, KeyError, AttributeError, OSError) as exc:
        result = {"status": "blocked", "error": str(exc), "execution_ready": False}
    print(json.dumps(result, indent=2, allow_nan=False))
    if args.command == "doctor" or "error" in result:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
