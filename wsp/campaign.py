"""Auditable experiment scheduler. Missing assets block execution, never fake results."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import time

from .agents import Agent
from .common import digest, event, object_digest, read_json, write_json
from .patches import inspect_checkpoint
from .runner import run_trial

STAGES = ["preflight", "base_qwen_validation", "collect_reviewed_train_trajectories",
          "validate_training_data", "train_qwen_adapter", "updated_qwen_validation",
          "freeze_final_protocol", "paired_final_test", "report"]


def collect_training_records(trials_root, destination):
    """Deduplicate repeated successful actions without discarding their raw trial evidence."""
    seen = set()
    duplicates = 0
    with Path(destination).open("x") as out:
        for path in sorted(Path(trials_root).glob("*/*/training-source-*/training-records.jsonl")):
            for line in path.read_text().splitlines():
                if not line.strip():
                    continue
                row = json.loads(line)
                key = object_digest({"task_id": row["task_id"], "messages": row["messages"]})
                if key in seen:
                    duplicates += 1
                    continue
                seen.add(key)
                out.write(json.dumps(row, allow_nan=False) + "\n")
    return {"unique_examples": len(seen), "duplicate_examples_excluded": duplicates,
            "raw_evidence_retained": True}


def preflight(config, *, check_endpoints=False):
    import math
    from urllib.parse import urlparse

    issues = []
    def finite(value):
        if type(value) not in (int, float):
            return False
        try:
            return math.isfinite(value)
        except OverflowError:
            return False

    def specified(value):
        return (isinstance(value, str) and bool(value.strip())
                and not re.search(r"PLACEHOLDER|UNSPECIFIED|UNCONFIGURED|REPLACE_ME|\bTODO\b|\bTBD\b", value, re.I))

    def argv_list(value):
        return isinstance(value, list) and bool(value) and all(isinstance(v, str) and v.strip() for v in value)

    if not isinstance(config, dict):
        return {"status": "blocked", "issues": ["Campaign configuration must be an object"], "config_sha256": None}
    benchmarks = config.get("benchmarks", [])
    tasks = config.get("tasks", [])
    if (not isinstance(benchmarks, list) or any(not isinstance(b, dict) for b in benchmarks)
            or not isinstance(tasks, list) or any(not isinstance(t, dict) for t in tasks)
            or any(not isinstance(config.get(key, {}), dict) for key in ("agents", "settings", "training"))):
        return {"status": "blocked", "issues": ["Benchmarks/tasks must be object lists; agents/settings/training must be objects"], "config_sha256": None}
    if any(not isinstance(b.get("id", ""), str) for b in benchmarks) or any(not isinstance(t.get("id", ""), str) for t in tasks):
        return {"status": "blocked", "issues": ["Benchmark and task IDs must be strings"], "config_sha256": None}
    study_mode = config.get("study_mode", "two_benchmark_study")
    if study_mode not in ("two_benchmark_study", "single_benchmark_pilot"):
        issues.append("study_mode must be two_benchmark_study or single_benchmark_pilot")
    if study_mode == "single_benchmark_pilot":
        if len(benchmarks) != 1:
            issues.append("A single_benchmark_pilot requires exactly one benchmark target")
    elif len(benchmarks) < 2 or len({b.get("id") for b in benchmarks}) != len(benchmarks):
        issues.append("At least two distinct benchmark targets are required")
    ids = [t.get("id") for t in tasks]
    if not tasks or len(ids) != len(set(ids)):
        issues.append("Tasks must be nonempty with unique IDs")
    if any(not isinstance(x, str) or not re.fullmatch(r"[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+", x) for x in ids):
        issues.append("Task IDs must have safe benchmark/task format")
    groups = {}
    benchmark_ids = {b.get("id") for b in benchmarks}
    for task in tasks:
        prefix = task.get("id", "unknown")
        if not isinstance(task.get("benchmark_id"), str) or task.get("benchmark_id") not in benchmark_ids:
            issues.append(f"{prefix}: unknown benchmark_id")
        partition = task.get("partition")
        if partition not in ("train", "validation", "test"):
            issues.append(f"{prefix}: invalid task partition")
        group = task.get("leakage_group")
        if not specified(group):
            issues.append(f"{prefix}: missing or placeholder failure/checkpoint lineage leakage_group")
        elif group in groups and groups[group] != partition:
            issues.append(f"{prefix}: leakage group crosses task partitions")
        if isinstance(group, str):
            groups[group] = partition
        if not specified(task.get("description")):
            issues.append(f"{prefix}: task description must be nonempty and nonplaceholder")
        condition = task.get("condition")
        if (not isinstance(condition, dict) or not condition
                or any(isinstance(v, str) and not specified(v) for v in condition.values())):
            issues.append(f"{prefix}: condition must be a nonempty configured object without placeholder values")
        all_seeds = []
        for split in ("practice", "selection", "test"):
            seeds = task.get(split + "_seeds")
            if not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds):
                issues.append(f"{prefix}: {split}_seeds must be nonempty nonnegative integer list")
            else:
                all_seeds.extend(seeds)
        if len(all_seeds) != len(set(all_seeds)):
            issues.append(f"{prefix}: practice/selection/test scenes overlap")
    for benchmark in benchmarks:
        name = benchmark.get("id", "unknown")
        if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
            issues.append(f"Invalid benchmark ID: {name}")
        if benchmark.get("status") != "ready":
            issues.append(f"{name}: assets not verified; {benchmark.get('blocked_reason', 'status is not ready')}")
        if benchmark.get("fidelity") not in ("exact_reproduction", "controlled_reimplementation"):
            issues.append(f"{name}: declare exact_reproduction or controlled_reimplementation")
        if benchmark.get("fidelity") == "controlled_reimplementation" and not benchmark.get("deviations"):
            issues.append(f"{name}: reimplementation needs explicit deviations")
        if not argv_list(benchmark.get("adapter_command")):
            issues.append(f"{name}: no valid simulator adapter command argv configured")
        whitelist = benchmark.get("allowed_tensors")
        if not isinstance(whitelist, list) or not whitelist or any(not isinstance(v, str) or not v for v in whitelist):
            issues.append(f"{name}: tensor whitelist missing")
        checkpoint_value = benchmark.get("checkpoint")
        checkpoint = Path(checkpoint_value if isinstance(checkpoint_value, str) and checkpoint_value else "__MISSING_CHECKPOINT__")
        if not checkpoint.is_file():
            issues.append(f"{name}: robot checkpoint missing")
        elif digest(checkpoint) != benchmark.get("checkpoint_sha256"):
            issues.append(f"{name}: robot checkpoint SHA256 mismatch")
        else:
            try:
                info = inspect_checkpoint(checkpoint, tensors=benchmark["allowed_tensors"])
                if any(not t.get("finite", False) for t in info["tensors"].values()):
                    issues.append(f"{name}: checkpoint contains nonfinite tensors")
            except Exception as exc:
                issues.append(f"{name}: unsupported checkpoint/whitelist: {exc}")
        assets = benchmark.get("assets", [])
        if not isinstance(assets, list) or not assets or any(not isinstance(a, dict) for a in assets):
            issues.append(f"{name}: no pinned simulator/prompt/config asset manifest")
            assets = []
        for asset in assets:
            asset_path = asset.get("path")
            path = Path(asset_path if isinstance(asset_path, str) and asset_path else "__MISSING_ASSET__")
            if not path.is_file() or digest(path) != asset.get("sha256"):
                issues.append(f"{name}: missing or mismatched asset {path}")
            if not asset.get("license") or not asset.get("source_url"):
                issues.append(f"{name}: asset source/license unrecorded for {path}")
        present = {t.get("partition") for t in tasks if t.get("benchmark_id") == name}
        if present != {"train", "validation", "test"}:
            issues.append(f"{name}: need train, validation, test task families")
    settings = config.get("settings", {})
    if settings.get("training_review_mode", "llm") not in ("llm", "deterministic"):
        issues.append("training_review_mode must be llm or deterministic; final reviewer is held fixed")
    training_benchmarks = config.get("training_benchmarks", list(benchmark_ids))
    if (not isinstance(training_benchmarks, list) or not training_benchmarks
            or any(not isinstance(b, str) for b in training_benchmarks)
            or not set(training_benchmarks) <= benchmark_ids):
        issues.append("training_benchmarks must name a nonempty subset of benchmark IDs")
    for key in ("max_proposals", "max_episodes_per_trial", "min_training_examples_per_benchmark"):
        if type(settings.get(key)) is not int or settings[key] <= 0:
            issues.append(f"settings.{key} must be a positive integer")
    seeds = settings.get("editor_seeds", [])
    if (not isinstance(seeds, list) or not seeds or any(type(s) is not int or s < 0 for s in seeds)
            or len(seeds) != len(set(seeds))):
        issues.append("editor_seeds must be distinct nonnegative integers")
    gate = settings.get("gate", {})
    for key in ("min_improvement", "max_regression"):
        value = gate.get(key) if isinstance(gate, dict) else None
        if not finite(value) or not 0 <= value <= 1:
            issues.append(f"settings.gate.{key} must be a finite number in [0, 1]")
    limits = settings.get("patch_limits", {})
    if not isinstance(limits, dict):
        limits = {}
    for key in ("max_changed", "random_changed"):
        value = limits.get(key, 16 if key == "random_changed" else None)
        if type(value) is not int or value <= 0:
            issues.append(f"settings.patch_limits.{key} must be a positive integer")
    for key in ("max_abs_delta", "max_l2_delta"):
        if not finite(limits.get(key)) or limits[key] <= 0:
            issues.append(f"settings.patch_limits.{key} must be finite and positive")
    adapter_timeout = settings.get("adapter_timeout_seconds", 1800)
    if not finite(adapter_timeout) or adapter_timeout <= 0:
        issues.append("adapter_timeout_seconds must be finite and positive")
    for task in tasks:
        if (all(isinstance(task.get(k + "_seeds"), list) for k in ("practice", "selection", "test"))
                and type(settings.get("max_proposals")) is int and type(settings.get("max_episodes_per_trial")) is int):
            # Worst case includes paired baseline, all practice/checker rounds, paired final.
            need = 2 * (1 + settings.get("max_proposals", 0)) * (len(task["practice_seeds"]) + len(task["selection_seeds"])) + 4 * len(task["test_seeds"])
            if settings.get("max_episodes_per_trial", 0) < need:
                issues.append(f"{task['id']}: episode cap needs at least {need} for declared proposal budget")
    for name in dict.fromkeys(["baseline", "reviewer", "updated", *config.get("agents", {})]):
        agent = config.get("agents", {}).get(name, {})
        if not isinstance(agent, dict):
            issues.append(f"{name}: agent configuration must be an object")
            continue
        if any(not specified(agent.get(key)) for key in ("model", "base_url", "revision")):
            issues.append(f"{name}: model, endpoint, and revision required")
        endpoint = urlparse(agent.get("base_url", "") if isinstance(agent.get("base_url"), str) else "")
        if endpoint.scheme not in ("http", "https") or not endpoint.netloc:
            issues.append(f"{name}: base_url must be an HTTP(S) endpoint")
        extra = agent.get("extra_body", {})
        if not isinstance(extra, dict):
            issues.append(f"{name}: extra_body must be an object")
            extra = {}
        for values in (agent, extra):
            tokens = values.get("max_tokens", 2048)
            if type(tokens) is not int or not 1 <= tokens <= 131072:
                issues.append(f"{name}: max_tokens must be an integer in [1, 131072]")
            temperature = values.get("temperature", 0.2)
            if not finite(temperature) or not 0 <= temperature <= 2:
                issues.append(f"{name}: temperature must be a finite number in [0, 2]")
        timeout = agent.get("timeout_seconds", 180)
        if not finite(timeout) or timeout <= 0:
            issues.append(f"{name}: timeout_seconds must be finite and positive")
        if "server" in agent:
            server_config = agent["server"]
            if not isinstance(server_config, dict) or not argv_list(server_config.get("command")):
                issues.append(f"{name}: managed server needs a command argv")
            else:
                startup = server_config.get("startup_timeout_seconds", 900)
                if not finite(startup) or startup <= 0:
                    issues.append(f"{name}: startup timeout must be finite and positive")
        if check_endpoints and name != "updated" and agent:
            try:
                Agent(agent).available()
            except Exception as exc:
                issues.append(f"{name}: inference endpoint unavailable: {exc}")
    baseline = config.get("agents", {}).get("baseline", {})
    updated = config.get("agents", {}).get("updated", {})
    baseline = baseline if isinstance(baseline, dict) else {}
    updated = updated if isinstance(updated, dict) else {}
    if baseline.get("model") == updated.get("model"):
        issues.append("Updated editor must have a distinct served model/adapter identity")
    training = config.get("training", {})
    if not isinstance(training.get("revision"), str) or not re.fullmatch(r"[0-9a-f]{40}", training["revision"]):
        issues.append("training.revision must pin the Qwen base commit")
    if training.get("revision") != baseline.get("revision"):
        issues.append("Training and baseline editor must use the same pinned base revision")
    for key in ("model", "python"):
        if not specified(training.get(key)):
            issues.append(f"training.{key} must be a configured nonempty string")
    python_path = Path(training.get("python", "")) if isinstance(training.get("python"), str) else None
    if python_path and python_path.exists() and (not python_path.is_file() or not os.access(python_path, os.X_OK)):
        issues.append("training.python exists locally but is not executable")
    for key in ("steps", "max_length", "rank"):
        if type(training.get(key)) is not int or training[key] <= 0:
            issues.append(f"training.{key} must be a positive integer")
    if type(training.get("seed")) is not int or training["seed"] < 0:
        issues.append("training.seed must be a nonnegative integer")
    for key, default in (("timeout_seconds", 14400), ("learning_rate", 2e-5)):
        value = training.get(key, default)
        if not finite(value) or value <= 0:
            issues.append(f"training.{key} must be finite and positive")
    accumulation = training.get("gradient_accumulation", 8)
    if type(accumulation) is not int or accumulation <= 0:
        issues.append("training.gradient_accumulation must be a positive integer")
    server = updated.get("server", {})
    argv = server.get("command", []) if isinstance(server, dict) else []
    argv = argv if argv_list(argv) else []
    adapter_binding = str(updated.get("model", "")) + "={adapter_dir}"
    if (argv.count("--lora-modules") != 1 or "--enable-lora" not in argv
            or argv.index("--lora-modules") + 1 >= len(argv)
            or argv[argv.index("--lora-modules") + 1] != adapter_binding):
        issues.append("Updated editor requires a managed LoRA server bound to model={adapter_dir}")
    for flag, expected in (("--model", training.get("model")), ("--revision", training.get("revision"))):
        if argv.count(flag) != 1 or argv.index(flag) + 1 >= len(argv) or argv[argv.index(flag) + 1] != expected:
            issues.append(f"Updated server {flag} must match the pinned training base")
    if updated.get("revision") != training.get("revision"):
        issues.append("Updated base revision must match training; adapter digest is recorded separately")
    if not isinstance(config.get("training_source", "baseline"), str) or config.get("training_source", "baseline") not in config.get("agents", {}):
        issues.append("training_source must identify a configured teacher or baseline agent")
    try:
        config_hash = object_digest(config)
    except (ValueError, TypeError):
        issues.append("Configuration must contain only finite JSON values")
        config_hash = None
    return {"status": "blocked" if issues else "ready", "issues": issues,
            "benchmark_count": len(benchmarks), "task_count": len(tasks), "config_sha256": config_hash}


@contextmanager
def service(agent_config, output, substitutions=None):
    """Manage only processes started here; never kill an unrelated inference server."""
    substitutions = substitutions or {}
    server = agent_config.get("server")
    process = None
    log = None
    try:
        if server:
            argv = [arg.format(**substitutions) for arg in server["command"]]
            log = open(output, "w")
            process = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT,
                                       env={**os.environ, **server.get("env", {})}, start_new_session=True)
            deadline = time.monotonic() + server.get("startup_timeout_seconds", 900)
            while True:
                if process.poll() is not None:
                    raise RuntimeError(f"Inference server failed; see {output}")
                try:
                    Agent(agent_config).available(expected_root=substitutions.get("adapter_dir"))
                    break
                except Exception:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"Inference server startup timed out; see {output}")
                    time.sleep(2)
        else:
            Agent(agent_config).available()
        yield
    finally:
        if process and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        if log:
            log.close()


def run_campaign(config, output):
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    try:
        report = preflight(config)
    except Exception as exc:
        write_json(output / "status.json", {"status": "blocked", "stage": "preflight",
                   "error_type": type(exc).__name__, "error": str(exc)})
        return 2
    write_json(output / "preflight.json", report)
    if report["status"] != "ready":
        write_json(output / "status.json", {"status": "blocked", "stage": "preflight", "issues": report["issues"]})
        return 2
    write_json(output / "config.frozen.json", config)
    source_hashes = {str(p.resolve()): digest(p) for p in Path(__file__).parent.glob("*.py")}
    write_json(output / "source-hashes.json", source_hashes)
    manifest = {f"{split}_task_ids": [t["id"] for t in config["tasks"] if t["partition"] == split]
                for split in ("train", "validation", "test")}
    manifest_path = output / "task-splits.json"
    write_json(manifest_path, manifest)
    settings, agents = config["settings"], config["agents"]
    benchmarks = {b["id"]: b for b in config["benchmarks"]}
    results = []
    stage = "preflight"

    def announce(name):
        nonlocal stage
        stage = name
        write_json(output / "status.json", {"status": "running", "stage": stage})
        event(output / "campaign.jsonl", "stage", name=name)
        print(f"Stage: {name}", flush=True)

    def trials(partition, method, agent_name, *, final=False):
        phase_results = []
        for task in config["tasks"]:
            if task["partition"] != partition:
                continue
            if partition == "train" and task["benchmark_id"] not in config.get("training_benchmarks", benchmarks):
                continue
            for seed in settings["editor_seeds"]:
                trial = output / "trials" / task["id"] / f"{method}-{seed}"
                phase_results.append(run_trial(benchmarks[task["benchmark_id"]], task, method,
                    agents.get(agent_name, {}), agents["reviewer"], settings, trial, seed=seed, final=final))
        results.extend(phase_results)
        return phase_results

    try:
        with service(agents["baseline"], output / "base-server.log"):
            Agent(agents["reviewer"]).available()
            announce("base_qwen_validation")
            trials("validation", "qwen-base", "baseline")
            announce("collect_reviewed_train_trajectories")
            source = config.get("training_source", "baseline")
            Agent(agents[source]).available()
            trials("train", "training-source", source)
            dataset = output / "train.jsonl"
            collection = collect_training_records(output / "trials", dataset)
            write_json(output / "collection.json", collection)
            announce("validate_training_data")
            from .training import validate_dataset
            records, data_metadata = validate_dataset(dataset, manifest_path)
            counts = Counter(r["benchmark_id"] for r in records)
            if any(counts[b] < settings["min_training_examples_per_benchmark"] for b in config.get("training_benchmarks", benchmarks)):
                raise ValueError("Insufficient accepted training actions per benchmark; collect more train tasks, do not use held-out data")
            write_json(output / "dataset-metadata.json", data_metadata)
            announce("train_qwen_adapter")
            training = config["training"]
            adapter = output / "qwen-editor-v1"
            argv = [training["python"], "-m", "wsp.training", "train", "--input", str(dataset),
                    "--manifest", str(manifest_path), "--output", str(adapter),
                    "--model", training["model"], "--revision", training["revision"],
                    "--steps", str(training["steps"]), "--max-length", str(training["max_length"]),
                    "--rank", str(training["rank"]), "--seed", str(training["seed"]),
                    "--learning-rate", str(training.get("learning_rate", 2e-5)),
                    "--gradient-accumulation", str(training.get("gradient_accumulation", 8))]
            with (output / "training.log").open("w") as log:
                subprocess.run(argv, check=True, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, **training.get("env", {})}, timeout=training.get("timeout_seconds", 14400))
            if not (adapter / "adapter_model.safetensors").is_file():
                raise ValueError("Training did not produce an adapter checkpoint")
            provenance = read_json(adapter / "training_provenance.json")
            if (provenance.get("status") != "completed" or provenance.get("base_revision") != training["revision"]
                    or provenance.get("input_sha256") != digest(dataset)):
                raise ValueError("Trained adapter provenance does not match this campaign")
            adapter_hash = digest(adapter / "adapter_model.safetensors")
            adapter_files = {str(p.relative_to(adapter)): digest(p) for p in adapter.rglob("*") if p.is_file()}
            write_json(output / "adapter-hashes.json", adapter_files)
            with service(agents["updated"], output / "updated-server.log", {"adapter_dir": str(adapter)}):
                announce("updated_qwen_validation")
                trials("validation", "qwen-updated", "updated")
                announce("freeze_final_protocol")
                if any(not (adapter / name).is_file() or digest(adapter / name) != sha for name, sha in adapter_files.items()):
                    raise ValueError("Adapter weights/config/tokenizer changed after training")
                if any(digest(path) != sha for path, sha in source_hashes.items()):
                    raise ValueError("Harness code changed during campaign; start a new frozen campaign")
                check = preflight(config)
                if check["status"] != "ready":
                    raise ValueError("Asset integrity failed before final evaluation: " + str(check["issues"]))
                write_json(output / "final-lock.json", {"config_sha256": object_digest(config),
                    "adapter_sha256": adapter_hash, "adapter_files": adapter_files, "dataset_sha256": digest(dataset),
                    "source_hashes": source_hashes, "methods": ["no_op", "random", "qwen-base", "qwen-updated"]
                    + (["reference"] if "reference" in agents else [])})
                announce("paired_final_test")
                for method, agent_name in (("no_op", None), ("random", None), ("qwen-base", "baseline"), ("qwen-updated", "updated")):
                    trials("test", method, agent_name, final=True)
                if "reference" in agents:
                    Agent(agents["reference"]).available()
                    trials("test", "reference", "reference", final=True)
        announce("report")
        write_json(output / "results.json", results)
        summarize(results, output / "summary.json")
        write_json(output / "status.json", {"status": "completed", "stage": "report",
            "study_mode": config.get("study_mode", "two_benchmark_study"),
            "benchmark_count": len(benchmarks),
            "scope": "bounded-action campaign; fidelity follows benchmark declarations; a single-benchmark pilot does not complete the two-paper objective",
            "not_implemented": ["automatic arbitrary simulator integration", "norm-matched random edits",
                                "gradient-based robot repair baseline", "inferential statistics", "automatic interrupted-run resume"]})
        return 0
    except Exception as exc:
        write_json(output / "status.json", {"status": "blocked", "stage": stage,
            "error_type": type(exc).__name__, "error": str(exc),
            "recovery": "Inspect saved evidence and repair the adapter/configuration; start a fresh campaign after protocol changes. No final-test feedback may enter training."})
        print(f"Blocked at {stage}: {exc}", file=sys.stderr)
        return 2


def summarize(results, path):
    groups = {}
    for result in results:
        if result.get("status") != "completed" or result.get("research_evidence") is not True or "final_test" not in result:
            continue
        key = result["benchmark_id"] + "/" + result["method"]
        groups.setdefault(key, []).append(result)
    report = {}
    for key, rows in groups.items():
        gains = [r["final_test"]["selected"]["target"] - r["final_test"]["original"]["target"] for r in rows]
        report[key] = {"trials": len(rows), "mean_target_gain": sum(gains) / len(gains),
                       "min_gain": min(gains), "max_gain": max(gains),
                       "trial_gains": gains, "episodes_used": sum(r["usage"]["episodes"] for r in rows)}
    write_json(path, {"descriptive_only": True, "groups": report,
                     "note": "No significance or novelty claim. Confirmatory analysis must respect task/seed clustering and preregistered power."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("doctor", "plan", "run"):
        p = sub.add_parser(command)
        p.add_argument("--config", default="configs/smolvla-pilot.json")
        p.add_argument("--output")
        if command == "doctor":
            p.add_argument("--check-endpoints", action="store_true")
    args = parser.parse_args()
    config = read_json(args.config)
    if args.command == "run":
        if not args.output:
            parser.error("run needs a new --output directory")
        return run_campaign(config, args.output)
    if args.command == "doctor":
        report = preflight(config, check_endpoints=args.check_endpoints)
    else:
        report = {"stages": STAGES, "preflight": preflight(config),
                  "benchmarks": [{k: b.get(k) for k in ("id", "paper_url", "fidelity", "status")} for b in config["benchmarks"]]}
    if args.output:
        write_json(args.output, report)
    print(json.dumps(report, indent=2))
    return 2 if report.get("status") == "blocked" else 0


if __name__ == "__main__":
    raise SystemExit(main())
