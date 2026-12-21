"""Generate intentionally blocked research configs; never invent missing paper assets."""
import copy
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Qwen/Qwen3.5-9B"
REVISION = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
PYTHON = "/home/rmir/.venvs/vllm/bin/python"


def server(model_name, port, gpu, adapter=False):
    command = [PYTHON, "-m", "vllm.entrypoints.openai.api_server", "--model", MODEL,
               "--revision", REVISION, "--served-model-name", model_name,
               "--host", "127.0.0.1", "--port", str(port), "--max-model-len", "16384",
               "--gpu-memory-utilization", "0.75", "--enforce-eager"]
    if adapter:
        command += ["--enable-lora", "--max-lora-rank", "16", "--lora-modules", "qwen-wsp-v1={adapter_dir}"]
    return {"command": command, "env": {"CUDA_VISIBLE_DEVICES": str(gpu)}, "startup_timeout_seconds": 900}


def build():
    base = {"base_url": "http://127.0.0.1:8017/v1", "model": "qwen-wsp-base", "revision": REVISION,
            "max_tokens": 2048, "temperature": 0.2,
            "extra_body": {"chat_template_kwargs": {"enable_thinking": False}}}
    config = {
        "schema_version": 1,
        "study": "Qwen robotics WSP: reviewed editor specialization across two benchmark families",
        "scope": "controlled_reimplementation; not paper reproduction until exact assets and full tools are verified",
        "training_source": "baseline",
        "training_benchmarks": ["bc-repair", "smolvla-repair"],
        "agents": {"baseline": {**base, "server": server("qwen-wsp-base", 8017, 0)},
                   "reviewer": {**base, "temperature": 0.0},
                   "updated": {**base, "base_url": "http://127.0.0.1:8018/v1", "model": "qwen-wsp-v1",
                               "server": server("qwen-base-with-adapter", 8018, 1, adapter=True)}},
        "settings": {"editor_seeds": [11, 23, 37, 51, 67], "max_proposals": 25,
                     "max_episodes_per_trial": 12000, "adapter_timeout_seconds": 1800,
                     "min_training_examples_per_benchmark": 20, "training_review_mode": "llm",
                     "gate": {"min_improvement": 0.05, "max_regression": 0.02},
                     "patch_limits": {"max_changed": 4096, "max_abs_delta": 2.0,
                                      "max_l2_delta": 25.0, "random_changed": 16}},
        "training": {"python": str(ROOT / ".venv-train/bin/python"), "model": MODEL, "revision": REVISION,
                     "steps": 100, "max_length": 16384, "rank": 8, "seed": 42,
                     "env": {"CUDA_VISIBLE_DEVICES": "1"}, "timeout_seconds": 14400},
        "benchmarks": [], "tasks": []}
    targets = [("bc-repair", "https://jstranghoener.github.io/blog/robotic-weight-space-programming/",
                "Vision BC pick-and-place; OCBench-derived modified environment", "Claude Opus 5.5"),
               ("smolvla-repair", "https://arxiv.org/abs/2612.10458",
                "SmolVLA / simulated SO-101 grasping calibration repair", "Claude Opus 5.5")]
    for i, (name, url, description, original) in enumerate(targets):
        config["benchmarks"].append({"id": name, "paper_url": url, "description": description,
            "original_editor": original, "kind": "robotics", "status": "blocked",
            "blocked_reason": "Exact author checkpoint, simulator variant and harness bundle not located; see docs/benchmark-audit.md",
            "fidelity": "controlled_reimplementation",
            "deviations": ["Bounded JSON patch actions and fixed observations differ from paper Python/tool interfaces",
                           "Same Qwen reviewer for base and updated editors", "Text-only diagnostic observation pilot"],
            "checkpoint": None, "checkpoint_sha256": None, "adapter_command": [], "allowed_tensors": [], "assets": []})
        for j, partition in enumerate(("train", "validation", "test")):
            offset = 100000 * i + 10000 * j
            config["tasks"].append({"id": name + "/" + partition + "-family-001",
                "benchmark_id": name, "partition": partition,
                "leakage_group": name + "/UNSPECIFIED-" + partition,
                "description": "PLACEHOLDER: define a distinct verified failure family before running",
                "condition": {"status": "unconfigured"},
                "practice_seeds": list(range(offset, offset + 100)),
                "selection_seeds": list(range(offset + 1000, offset + 1100)),
                "test_seeds": list(range(offset + 2000, offset + 2200))})
    return config


def smolvla_pilot(config):
    """A smaller first-stage campaign; preserve the full two-paper study separately."""
    pilot = copy.deepcopy(config)
    pilot["study_mode"] = "single_benchmark_pilot"
    pilot["study"] = "SmolVLA-first pilot: base Qwen, reviewed training, updated Qwen"
    pilot["training_benchmarks"] = ["smolvla-repair"]
    pilot["benchmarks"] = [b for b in pilot["benchmarks"] if b["id"] == "smolvla-repair"]
    pilot["tasks"] = [t for t in pilot["tasks"] if t["benchmark_id"] == "smolvla-repair"]
    pilot["settings"].update(editor_seeds=[11, 23, 37], max_proposals=8, max_episodes_per_trial=560)
    for task in pilot["tasks"]:
        task["practice_seeds"] = task["practice_seeds"][:8]
        task["selection_seeds"] = task["selection_seeds"][:16]
        task["test_seeds"] = task["test_seeds"][:32]
    return pilot


if __name__ == "__main__":
    config = build()
    folder = ROOT / "configs"
    folder.mkdir(exist_ok=True)
    variants = {"campaign.json": config, "smolvla-pilot.json": smolvla_pilot(config)}
    for name, benchmark in (("bc-to-smolvla", "bc-repair"), ("smolvla-to-bc", "smolvla-repair")):
        variant = copy.deepcopy(config)
        variant["training_benchmarks"] = [benchmark]
        variants[name + ".json"] = variant
    variant = copy.deepcopy(config)
    variant["settings"]["training_review_mode"] = "deterministic"
    variants["deterministic-review-training.json"] = variant
    for name, value in variants.items():
        path = folder / name
        if path.exists():
            raise SystemExit(f"Refusing to overwrite {path}; edit configs directly after generation")
        path.write_text(json.dumps(value, indent=2) + "\n")
