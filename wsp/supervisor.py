"""Bounded engineering-worker / independent-reviewer repair supervisor.

Engineering agents fix integration code, never robot weights or registered rules.
Missing paper assets and failures after final testing require external resolution.
"""
from __future__ import annotations

import argparse
import ast
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

from .common import digest, read_json, write_json

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = {"type": "object", "properties": {
    "verdict": {"type": "string", "enum": ["accept", "revise", "blocked"]},
    "summary": {"type": "string"}, "issues": {"type": "array", "items": {"type": "string"}}},
    "required": ["verdict", "summary", "issues"], "additionalProperties": False}


def check_readiness(config_path):
    # Fresh imports are essential after a worker repairs implementation code.
    result = subprocess.run([sys.executable, "-m", "wsp.campaign", "doctor", "--config", str(config_path)],
                            capture_output=True, text=True, cwd=ROOT, timeout=300)
    if result.returncode not in (0, 2):
        raise RuntimeError(f"Readiness process failed: {result.stderr[-2000:]}")
    report = json.loads(result.stdout)
    if not isinstance(report, dict) or report.get("status") not in ("ready", "blocked"):
        raise ValueError("Readiness process returned an invalid report")
    return report


def launch_campaign(config_path, attempt, timeout):
    argv = [sys.executable, "-m", "wsp.campaign", "run", "--config", str(config_path),
            "--output", str(attempt)]
    with attempt.with_suffix(".log").open("w") as handle:
        process = subprocess.Popen(argv, stdout=handle, stderr=subprocess.STDOUT,
                                   cwd=ROOT, start_new_session=True)
        try:
            return process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            # Python's KeyboardInterrupt unwinds managed-server context managers.
            os.killpg(process.pid, signal.SIGINT)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            raise


def engineering_agent(role, issue, output, schema, timeout):
    prompt = f"""Act as the {role} for this robotics WSP repository.
Read README.md, docs/research-protocol.md, docs/adapter-contract.md and docs/review-log.md.
Issue evidence: {json.dumps(issue)}
Scope: this project only. Worker may repair implementation/integration bugs and add meaningful
new test files. Existing tests are frozen; do not edit/delete them. Reviewer must independently
inspect actual files and run checks; it must not edit files. Never modify wsp/supervisor.py.
Never weaken tests, edit frozen checkpoints/assets/configuration, change success definitions,
change split partitions, fabricate paper assets/results, inspect hidden test scenes, launch
research campaigns, or change research parameters to make a failing result pass. Do not modify
original brief, reference audit, or runner.passes / runner.validate_metrics success checks.
If external assets are absent, report blocked. Infrastructure fixes must preserve the registered
experiment. Resolve any previous reviewer issues explicitly. Return the required JSON verdict
with concise evidence, not private reasoning.
"""
    argv = ["codex", "exec", "--skip-git-repo-check", "--ephemeral", "--cd", str(ROOT),
            "--sandbox", "read-only" if role == "reviewer" else "workspace-write",
            "-c", 'approval_policy="never"', "--output-schema", str(schema),
            "--output-last-message", str(output), "-"]
    with output.with_suffix(".log").open("w") as handle:
        process = subprocess.Popen(argv, stdin=subprocess.PIPE, text=True, stdout=handle,
                                   stderr=subprocess.STDOUT, cwd=ROOT, start_new_session=True)
        try:
            process.communicate(prompt, timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.communicate(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.communicate()
            raise
        if process.returncode:
            raise subprocess.CalledProcessError(process.returncode, argv)
    return read_json(output)


def validate_verdict(response):
    if (not isinstance(response, dict) or set(response) != {"verdict", "summary", "issues"}
            or response["verdict"] not in ("accept", "revise", "blocked")
            or not isinstance(response["summary"], str)
            or not isinstance(response["issues"], list)
            or any(not isinstance(issue, str) for issue in response["issues"])):
        raise ValueError("Engineering agent returned an invalid review schema")
    return response


def _success_rules():
    """Protect source structure of deterministic success tests, not just prompts."""
    path = ROOT / "wsp" / "runner.py"
    if not path.exists():
        return None
    tree = ast.parse(path.read_text())
    wanted = {"passes", "validate_metrics"}
    rules = {node.name: ast.dump(node, include_attributes=False) for node in tree.body
             if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name in wanted}
    if set(rules) != wanted:
        raise RuntimeError("Deterministic success-rule functions are missing")
    return rules


def _registered_files(config_path, config, folder):
    paths = {Path(config_path).resolve(), Path(__file__).resolve()}
    for base in (ROOT / "configs", ROOT / "tests"):
        if base.exists():
            paths.update(p.resolve() for p in base.rglob("*") if p.is_file()
                         and "__pycache__" not in p.parts and p.suffix in (".py", ".json", ".yaml", ".yml", ".toml"))
    for relative in ("weight_space_programming_robotics_project_brief.txt", "docs/benchmark-audit.md"):
        path = ROOT / relative
        if path.is_file():
            paths.add(path.resolve())
    for benchmark in config.get("benchmarks", []):
        for raw in [benchmark.get("checkpoint")] + [a.get("path") for a in benchmark.get("assets", [])]:
            if raw and Path(raw).is_file():
                paths.add(Path(raw).resolve())
    # Failed campaign inputs become protected before the next repair attempt.
    for name in ("config.frozen.json", "task-splits.json", "source-hashes.json"):
        paths.update(p.resolve() for p in folder.rglob(name))
    return {str(path): digest(path) for path in paths}


def _verify_guard(protected, rules):
    changed = [path for path, expected in protected.items()
               if not Path(path).is_file() or digest(path) != expected]
    if changed or _success_rules() != rules:
        raise RuntimeError("Protected experiment state changed: " + ", ".join(changed or ["deterministic success rules"]))


def _review_snapshot(folder):
    """Reviewers may create tool logs/bytecode, but cannot edit project content."""
    paths = []
    for base in (ROOT / "wsp", ROOT / "tests", ROOT / "configs", ROOT / "docs"):
        if base.exists():
            paths.extend(p for p in base.rglob("*") if p.is_file()
                         and "__pycache__" not in p.parts and not p.is_relative_to(folder))
    paths.extend(p for p in ROOT.iterdir() if p.is_file())
    return {str(p.resolve()): digest(p) for p in paths}


def _locked(folder):
    return any(folder.rglob("final-lock.json"))


def _missing_assets(config):
    missing = []
    for benchmark in config.get("benchmarks", []):
        if (benchmark.get("status") != "ready"
                or not Path(benchmark.get("checkpoint") or "__missing__").is_file()
                or any(not Path(asset.get("path") or "__missing__").is_file()
                       for asset in benchmark.get("assets", []))):
            missing.append(benchmark.get("id", "unknown"))
    return missing


def supervise(config_path, output, *, max_repairs=3, agent_timeout=900):
    """Run at most three worker repairs; every launch requires a fresh review."""
    if type(max_repairs) is not int or not 0 <= max_repairs <= 3:
        raise ValueError("max_repairs must be between 0 and 3")
    if type(agent_timeout) is not int or agent_timeout <= 0:
        raise ValueError("agent_timeout must be a positive integer")
    folder = Path(output).resolve()
    folder.mkdir(parents=True, exist_ok=False)
    config_path = Path(config_path).resolve()
    schema = folder / "review-schema.json"
    write_json(schema, SCHEMA)
    repairs, review_count, campaign_count = 0, 0, 0

    def status(kind, **fields):
        write_json(folder / "status.json", {"status": kind, "automatic_repairs_attempted": repairs,
                                            "reviews_completed": review_count, **fields})

    try:
        status("running", stage="preflight")
        config = read_json(config_path)
        protected = _registered_files(config_path, config, folder)
        rules = _success_rules()
        issue = None
        while True:
            _verify_guard(protected, rules)
            if _locked(folder):
                status("blocked", reason="final_test_locked",
                       note="Automatic engineering repair is disabled after final protocol lock.")
                return 2
            config = read_json(config_path)
            readiness = check_readiness(config_path)
            missing = _missing_assets(config)
            if missing:
                status("blocked", reason="external_benchmark_assets", benchmarks=missing, preflight=readiness)
                return 2
            if issue is not None:
                if repairs >= max_repairs:
                    status("blocked", reason="repair_budget_exhausted", issue=issue)
                    return 2
                status("running", stage="implementation_repair", issue=issue)
                index = repairs
                repairs += 1
                worker = engineering_agent("implementation worker", issue, folder / f"worker-{index}.json",
                                           schema, agent_timeout)
                _verify_guard(protected, rules)
                worker = validate_verdict(worker)
                # Newly added tests become frozen before later repair attempts.
                protected.update(_registered_files(config_path, config, folder))
                if worker["verdict"] == "blocked":
                    status("blocked", reason="worker_blocked", worker=worker)
                    return 2
                if _locked(folder):
                    status("blocked", reason="final_test_locked")
                    return 2
                readiness = check_readiness(config_path)
            tests = subprocess.run([sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
                                   capture_output=True, text=True, cwd=ROOT, timeout=300)
            log_path = folder / f"tests-{repairs}-{review_count}.log"
            log_path.write_text(tests.stdout + tests.stderr)
            _verify_guard(protected, rules)
            if readiness["status"] != "ready" or tests.returncode != 0:
                issue = {"preflight": readiness, "tests_failed": tests.returncode != 0,
                         "test_log": str(log_path), "previous_issue": issue}
                continue
            review_issue = {"preflight": readiness, "tests_passed": True,
                            "test_log": str(log_path), "previous_issue": issue,
                            "instruction": "Independently verify the repository and any repair before campaign launch."}
            status("running", stage="independent_review")
            snapshot = _review_snapshot(folder)
            review = engineering_agent("reviewer", review_issue, folder / f"review-{review_count}.json",
                                       schema, agent_timeout)
            _verify_guard(protected, rules)
            if _review_snapshot(folder) != snapshot:
                raise RuntimeError("Read-only reviewer mutated project files")
            review = validate_verdict(review)
            review_count += 1
            if review["verdict"] == "blocked":
                status("blocked", reason="reviewer_blocked", reviewer=review)
                return 2
            if review["verdict"] == "revise":
                issue = {"reason": "review_requires_revision", "reviewer": review,
                         "test_log": str(log_path)}
                continue
            if _locked(folder):
                status("blocked", reason="final_test_locked")
                return 2
            attempt = folder / f"campaign-{campaign_count}"
            campaign_count += 1
            status("running", stage="campaign", campaign=str(attempt), reviewer=review)
            code = launch_campaign(config_path, attempt,
                                   config.get("supervisor_campaign_timeout_seconds", 86400))
            _verify_guard(protected, rules)
            state = read_json(attempt / "status.json")
            if code == 0 and state.get("status") == "completed":
                status("completed", campaign=str(attempt))
                return 0
            if _locked(folder):
                status("blocked", reason="final_test_locked", campaign=str(attempt), issue=state)
                return 2
            protected.update(_registered_files(config_path, config, folder))
            issue = {"reason": "campaign_failed", "campaign": str(attempt), "state": state}
    except KeyboardInterrupt:
        status("blocked", reason="interrupted")
        return 130
    except Exception as exc:
        reason = "final_test_locked" if _locked(folder) else "supervisor_error"
        status("blocked", reason=reason, error_type=type(exc).__name__, error=str(exc))
        return 2


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/smolvla-pilot.json")
    parser.add_argument("--output", required=True)
    parser.add_argument("--max-repairs", type=int, default=3)
    parser.add_argument("--agent-timeout", type=int, default=900)
    args = parser.parse_args(argv)
    if not 0 <= args.max_repairs <= 3:
        parser.error("max-repairs must be between 0 and 3")
    if args.agent_timeout <= 0:
        parser.error("agent-timeout must be positive")
    return supervise(args.config, args.output, max_repairs=args.max_repairs, agent_timeout=args.agent_timeout)


if __name__ == "__main__":
    raise SystemExit(main())
