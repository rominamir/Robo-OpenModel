"""Synthetic 2-D point-controller fixture. NOT either robotics paper benchmark."""
import json
from pathlib import Path
import sys

import numpy as np
from safetensors.numpy import load_file

from .common import digest, read_json, write_json


def main():
    request = json.load(sys.stdin)
    checkpoint = request["checkpoint"]
    cache = Path(request["work_dir"]) / ("fixture-practice-" + digest(checkpoint) + ".json")
    if request["operation"] == "observe":
        if not cache.is_file():
            raise ValueError("No practice rollout cache for this checkpoint")
        print(json.dumps({"new_rollouts": 0, "fixture_only": True,
              "description": "Toy point controller: action = gain * (target - position); 40 steps of dt=0.1.",
              "success_definition": "Final Euclidean distance must be strictly below 0.03; aggregate target/preserve metrics are success rates, not errors.",
              "practice_diagnostics": read_json(cache)["diagnostics"]}))
        return
    if request["operation"] != "evaluate":
        raise ValueError("Unknown operation")
    gain = load_file(checkpoint)["controller.gain"]
    episodes = []
    errors = []
    for seed in request["seeds"]:
        for condition in ("target", "preserve"):
            rng = np.random.default_rng(seed)
            target = rng.uniform(0.4, 0.8, size=2)
            position = target + rng.uniform(-0.01, 0.01, size=2) if condition == "preserve" else np.zeros(2)
            for _ in range(40):
                action = np.clip(gain * (target - position), -0.5, 0.5)
                position = position + 0.1 * action
            distance = float(np.linalg.norm(target - position))
            errors.append({"seed": seed, "condition": condition, "final_error": distance})
            episodes.append({"seed": seed, "condition": condition, "success": distance < 0.03,
                             "violation": bool(np.any(np.abs(position) > 2))})
    result = {"episodes": episodes, "diagnostics": {"fixture_only": True, "final_errors": errors}}
    if request["scene_split"] == "practice":
        write_json(cache, result)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
