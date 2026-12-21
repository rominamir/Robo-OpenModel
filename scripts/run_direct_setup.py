#!/usr/bin/env python3
"""Run bounded local validation and preserve an auditable setup receipt.

This is not the nested robotics executor. Exit 2 means setup checks passed but
the scientific campaign is blocked; exit 1 means a validation command failed.
"""
import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    config = root / "configs/direct-qwen-study.json"
    raw = config.read_bytes()
    (output / "config.json").write_bytes(raw)
    sources = sorted(path for directory in ("wsp", "tests", "scripts")
                     for path in (root / directory).rglob("*.py"))
    hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
              for path in sources}
    (output / "source-manifest.json").write_text(json.dumps(hashes, indent=2) + "\n")
    receipt = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "interpreter": sys.executable,
        "config_sha256": hashlib.sha256(raw).hexdigest(),
        "research_evidence": False,
        "commands": [],
    }
    commands = [
        ("tests", ["-m", "unittest", "discover", "-s", "tests", "-v"], 600),
        ("plan", ["-m", "wsp.direct_study", "plan", "--config", str(config)], 60),
        ("doctor", ["-m", "wsp.direct_study", "doctor", "--config", str(config)], 600),
    ]
    failed = False
    for name, arguments, timeout in commands:
        argv = [sys.executable, *arguments]
        suffix = "log" if name == "tests" else "json"
        with (output / f"{name}.{suffix}").open("w") as stdout, (output / f"{name}.stderr.log").open("w") as stderr:
            try:
                result = subprocess.run(argv, cwd=root, stdout=stdout, stderr=stderr, timeout=timeout)
                code = result.returncode
            except subprocess.TimeoutExpired:
                code = 124
        receipt["commands"].append({"name": name, "argv": argv, "exit_code": code, "timeout_seconds": timeout})
        if code not in ({0, 2} if name == "doctor" else {0}):
            failed = True
    if config.read_bytes() != raw:
        failed = True
        receipt["configuration_changed_during_checks"] = True
    current_sources = sorted(path for directory in ("wsp", "tests", "scripts")
                             for path in (root / directory).rglob("*.py"))
    current_hashes = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
                      for path in current_sources}
    if hashes != current_hashes:
        failed = True
        receipt["source_changed_during_checks"] = True
    try:
        doctor = json.loads((output / "doctor.json").read_text())
    except (ValueError, OSError):
        doctor = {}
        failed = True
    receipt.update({
        "finished_utc": datetime.now(timezone.utc).isoformat(),
        "validation_passed": not failed,
        "execution_ready": doctor.get("execution_ready") is True,
        "scientific_campaign_launched": False,
        "configuration_issues": doctor.get("issues", []),
        "execution_blockers": doctor.get("execution_blockers", []),
        "status": "validation_failed" if failed else (
            "validated_not_launched" if doctor.get("execution_ready") is True
            else "validated_campaign_blocked"),
    })
    receipt["artifact_hashes"] = {
        path.name: hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(output.iterdir()) if path.is_file()
    }
    (output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps({"status": receipt["status"], "receipt": str(output / "receipt.json")}))
    return 1 if failed else (0 if doctor.get("execution_ready") is True else 2)


if __name__ == "__main__":
    raise SystemExit(main())
