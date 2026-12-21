"""Run infrastructure smoke; synthetic results never count as research evidence."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
from safetensors.numpy import save_file

from .agents import Agent, WORKER
from .common import digest, read_json, write_json
from .runner import run_trial


class ScriptedFixtureAgent:
    """Deliberately scripted test double, never called Qwen or a learned editor."""
    def __init__(self, config):
        self.calls = self.tokens = 0

    def respond(self, system, context, seed):
        self.calls += 1
        if system == WORKER:
            response = {"parent_sha256": context["checkpoint_sha256"],
                        "hypothesis": "Fixture controller gain 0.05 is too small to settle in 40 steps.",
                        "edits": [{"tensor": "controller.gain", "indices": [0, 1],
                                   "operation": "set", "values": [2.0, 2.0]}]}
        else:
            response = {"verdict": "accept" if context["deterministic_gate_passed"] else "reject",
                        "feedback": "Scripted fixture reviewer", "issues": []}
        return response, [{"role": "system", "content": system},
                          {"role": "user", "content": json.dumps(context)},
                          {"role": "assistant", "content": json.dumps(response)}]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True)
    parser.add_argument("--agent-config", help="Optional real agent JSON; otherwise a scripted test double")
    args = parser.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    parent = output / "original.safetensors"
    save_file({"controller.gain": np.array([0.05, 0.05], dtype=np.float32)}, str(parent))
    benchmark = {"id": "synthetic-fixture", "kind": "smoke", "checkpoint": str(parent),
                 "checkpoint_sha256": digest(parent), "allowed_tensors": ["controller.gain"],
                 "adapter_command": [sys.executable, "-m", "wsp.smoke_adapter"]}
    task = {"id": "synthetic-fixture/gain", "partition": "train", "condition": {},
            "description": "Infrastructure-only point controller; repair low gains without losing preservation cases.",
            "practice_seeds": [1, 2, 3], "selection_seeds": [101, 102, 103], "test_seeds": [201, 202, 203]}
    settings = {"max_proposals": 2, "max_episodes_per_trial": 100,
                "patch_limits": {"max_changed": 2, "max_abs_delta": 3, "max_l2_delta": 4},
                "gate": {"min_improvement": 0.1, "max_regression": 0}, "adapter_timeout_seconds": 30}
    agent_config = read_json(args.agent_config) if args.agent_config else {"model": "SCRIPTED_FIXTURE"}
    factory = Agent if args.agent_config else ScriptedFixtureAgent
    if args.agent_config:
        Agent(agent_config).available()
    result = run_trial(benchmark, task, "real-qwen-fixture" if args.agent_config else "scripted-fixture",
                       agent_config, agent_config, settings, output / "trial", seed=42, final=True,
                       client_factory=factory)
    result["warning"] = "INFRASTRUCTURE ONLY. Synthetic fixture, not robotics paper reproduction or learned-editor improvement."
    write_json(output / "smoke-result.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
