"""Campaign integrity gates; no inference or robotics result is synthesized."""
import copy
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

from wsp.campaign import preflight, run_campaign, summarize, collect_training_records
from wsp.agents import Agent
from wsp.common import digest


class BlockedCampaignTests(unittest.TestCase):
    def test_collection_deduplicates_repeated_successes_but_preserves_raw_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            record = {"task_id": "paper/task", "messages": [{"role": "assistant", "content": "same"}]}
            for seed in (1, 2):
                folder = root / "paper" / "task" / f"training-source-{seed}"
                folder.mkdir(parents=True)
                (folder / "training-records.jsonl").write_text(json.dumps(record) + "\n")
            stats = collect_training_records(root, root / "train.jsonl")
            self.assertEqual(stats["unique_examples"], 1)
            self.assertEqual(stats["duplicate_examples_excluded"], 1)
            self.assertEqual(len(list(root.glob("*/*/training-source-*/training-records.jsonl"))), 2)

    def test_runtime_updated_model_must_attest_exact_adapter_root(self):
        agent = Agent({"model": "updated", "base_url": "http://localhost:19002/v1"})
        with tempfile.TemporaryDirectory() as tmp:
            expected = str(Path(tmp) / "new-adapter")
            for record in ({"id": "updated"}, {"id": "updated", "root": str(Path(tmp) / "old-adapter")},
                           {"id": "wrong-model", "root": expected}):
                with self.subTest(record=record), patch.object(agent, "_request", return_value={"data": [record]}):
                    with self.assertRaises(ValueError):
                        agent.available(expected_root=expected)
            with patch.object(agent, "_request", return_value={"data": [{"id": "updated", "root": expected}]}):
                self.assertEqual(agent.available(expected_root=expected)["root"], expected)

    def test_unavailable_paper_assets_block_before_any_agent_or_trial(self):
        config = {
            "benchmarks": [{"id": "paper_a", "status": "blocked", "blocked_reason": "author checkpoint missing"},
                           {"id": "paper_b", "status": "blocked", "blocked_reason": "author simulator missing"}],
            "tasks": [],
        }
        report = preflight(config)
        self.assertEqual(report["status"], "blocked")
        self.assertTrue(any("author checkpoint missing" in issue for issue in report["issues"]))
        self.assertTrue(any("author simulator missing" in issue for issue in report["issues"]))
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "campaign"
            with patch("wsp.campaign.run_trial") as trial, patch("wsp.campaign.service") as service:
                self.assertEqual(run_campaign(config, output), 2)
                trial.assert_not_called()
                service.assert_not_called()
            status = json.loads((output / "status.json").read_text())
            self.assertEqual(status["status"], "blocked")
            self.assertEqual(status["stage"], "preflight")
            self.assertFalse((output / "results.json").exists())
            self.assertFalse((output / "summary.json").exists())
            self.assertFalse((output / "qwen-editor-v1").exists())

    def test_empty_report_never_invents_a_success(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            summarize([{"status": "blocked", "stage": "preflight"}], path)
            report = json.loads(path.read_text())
            self.assertEqual(report["groups"], {})
            self.assertTrue(report["descriptive_only"])

    def test_blocked_or_smoke_rows_cannot_be_research_results(self):
        base = {
            "status": "completed", "research_evidence": True,
            "benchmark_id": "paper_a", "method": "qwen-base",
            "final_test": {"selected": {"target": 1.0}, "original": {"target": 0.0}},
            "usage": {"episodes": 4},
        }
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            summarize([{**base, "status": "blocked"}, {**base, "research_evidence": False}], path)
            self.assertEqual(json.loads(path.read_text())["groups"], {})

    def test_report_aggregates_completed_research_trials_without_cherry_picking(self):
        rows = [{"status": "completed", "research_evidence": True,
                 "benchmark_id": "paper_a", "method": "qwen-base",
                 "final_test": {"selected": {"target": selected}, "original": {"target": 0.5}},
                 "usage": {"episodes": 16}} for selected in (0.75, 0.25)]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "report.json"
            summarize(rows, path)
            result = json.loads(path.read_text())["groups"]["paper_a/qwen-base"]
            self.assertEqual(result["trials"], 2)
            self.assertEqual(result["mean_target_gain"], 0.0)
            self.assertEqual(result["trial_gains"], [0.25, -0.25])
            self.assertEqual(result["episodes_used"], 32)


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("safetensors"), "requires numpy and safetensors")
class PreflightTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from safetensors.numpy import save_file

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        checkpoint = self.root / "robot.safetensors"
        save_file({"head.bias": np.array([0.1, -0.2], dtype=np.float32)}, str(checkpoint))
        asset = self.root / "adapter.py"
        asset.write_text("# Test fixture asset; never a robotics simulator.\n")
        revision = "a" * 40
        self.config = {
            "benchmarks": [], "tasks": [],
            "settings": {"max_proposals": 2, "max_episodes_per_trial": 16,
                         "min_training_examples_per_benchmark": 1, "editor_seeds": [0, 1],
                         "gate": {"min_improvement": 0.1, "max_regression": 0.05},
                         "patch_limits": {"max_changed": 2, "max_abs_delta": 0.5, "max_l2_delta": 1.0, "random_changed": 1}},
            "agents": {
                "baseline": {"model": "Qwen/pinned", "base_url": "http://localhost:19001/v1", "revision": revision},
                "reviewer": {"model": "Qwen/pinned", "base_url": "http://localhost:19001/v1", "revision": revision},
                "updated": {"model": "qwen-editor-v1", "base_url": "http://localhost:19002/v1", "revision": revision,
                            "server": {"command": [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", "Qwen/pinned",
                                                   "--revision", revision, "--enable-lora", "--lora-modules", "qwen-editor-v1={adapter_dir}"]}},
            },
            "training": {"revision": revision, "model": "Qwen/pinned", "python": sys.executable,
                         "steps": 1, "max_length": 128, "rank": 2, "seed": 42},
            "training_source": "baseline",
        }
        for benchmark_id in ("paper_a", "paper_b"):
            self.config["benchmarks"].append({
                "id": benchmark_id, "status": "ready", "fidelity": "controlled_reimplementation",
                "deviations": ["UNIT TEST FIXTURE ONLY; not a paper reproduction"],
                "adapter_command": [sys.executable, str(asset)], "allowed_tensors": ["head.bias"],
                "checkpoint": str(checkpoint), "checkpoint_sha256": digest(checkpoint),
                "assets": [{"path": str(asset), "sha256": digest(asset), "license": "test-fixture",
                            "source_url": "https://example.invalid/test-fixture"}],
            })
            for partition in ("train", "validation", "test"):
                self.config["tasks"].append({
                    "id": f"{benchmark_id}/{partition}", "benchmark_id": benchmark_id,
                    "partition": partition, "leakage_group": f"{benchmark_id}-{partition}",
                    "description": "Correct a configured action offset while preserving the nominal task.",
                    "condition": {"action_offset": 0.1},
                    "practice_seeds": [0], "selection_seeds": [1], "test_seeds": [2],
                })

    def assert_blocked(self, config, text):
        report = preflight(config)
        self.assertEqual(report["status"], "blocked", report)
        self.assertTrue(any(text in issue for issue in report["issues"]), report["issues"])

    def test_pinned_two_benchmark_fixture_is_ready(self):
        report = preflight(self.config)
        self.assertEqual(report["status"], "ready", report["issues"])
        self.assertEqual(report["benchmark_count"], 2)
        self.assertEqual(report["task_count"], 6)

    def test_requires_two_benchmarks_and_three_task_partitions(self):
        one = copy.deepcopy(self.config)
        one["benchmarks"] = one["benchmarks"][:1]
        self.assert_blocked(one, "two distinct")
        no_test = copy.deepcopy(self.config)
        no_test["tasks"] = [t for t in no_test["tasks"] if t["partition"] != "test"]
        self.assert_blocked(no_test, "train, validation, test")

    def test_single_benchmark_requires_explicit_pilot_mode(self):
        config = copy.deepcopy(self.config)
        config["benchmarks"] = config["benchmarks"][:1]
        config["tasks"] = [t for t in config["tasks"] if t["benchmark_id"] == "paper_a"]
        self.assert_blocked(config, "two distinct")
        config["study_mode"] = "single_benchmark_pilot"
        self.assertEqual(preflight(config)["status"], "ready")
        config["benchmarks"][0]["status"] = "blocked"
        self.assert_blocked(config, "assets not verified")

    def test_pilot_mode_requires_exactly_one_and_rejects_unknown_modes(self):
        config = copy.deepcopy(self.config)
        config["study_mode"] = "single_benchmark_pilot"
        self.assert_blocked(config, "exactly one")
        config["study_mode"] = "skip_checks"
        self.assert_blocked(config, "study_mode must be")

    def test_smolvla_profile_preserves_integrity_and_training_gates(self):
        from scripts.make_configs import build, smolvla_pilot
        full = build()
        pilot = smolvla_pilot(full)
        self.assertEqual([b["id"] for b in pilot["benchmarks"]], ["smolvla-repair"])
        self.assertEqual(pilot["training_benchmarks"], ["smolvla-repair"])
        self.assertEqual(pilot["agents"], full["agents"])
        self.assertEqual(pilot["training"], full["training"])
        for key in ("gate", "patch_limits", "min_training_examples_per_benchmark"):
            self.assertEqual(pilot["settings"][key], full["settings"][key])
        self.assertEqual(len(full["benchmarks"]), 2)
        for task in pilot["tasks"]:
            self.assertEqual(task["benchmark_id"], "smolvla-repair")
            needed = 2 * 9 * (len(task["practice_seeds"]) + len(task["selection_seeds"])) + 4 * len(task["test_seeds"])
            self.assertEqual(needed, pilot["settings"]["max_episodes_per_trial"])
        report = preflight(pilot)
        self.assertEqual(report["status"], "blocked")
        self.assertFalse(any("two distinct" in issue or "bc-repair" in issue for issue in report["issues"]))

    def test_leakage_groups_cannot_cross_task_partitions(self):
        self.config["tasks"][1]["leakage_group"] = self.config["tasks"][0]["leakage_group"]
        self.assert_blocked(self.config, "leakage group crosses")

    def test_duplicate_task_ids_are_rejected(self):
        self.config["tasks"][1]["id"] = self.config["tasks"][0]["id"]
        self.assert_blocked(self.config, "unique IDs")

    def test_seed_overlap_invalid_types_and_negative_seeds_are_rejected(self):
        for seeds, expected in (([0], "scenes overlap"), ([1, 1], "scenes overlap"),
                                ([-1], "nonnegative integer"), ([True], "nonnegative integer"),
                                ([1.5], "nonnegative integer"), ([], "nonempty nonnegative")):
            with self.subTest(seeds=seeds):
                config = copy.deepcopy(self.config)
                config["tasks"][0]["selection_seeds"] = seeds
                self.assert_blocked(config, expected)

    def test_editor_run_seeds_must_be_distinct_integers(self):
        for seeds in ([0, 0], [True], [], ["1"]):
            with self.subTest(seeds=seeds):
                config = copy.deepcopy(self.config)
                config["settings"]["editor_seeds"] = seeds
                self.assert_blocked(config, "editor_seeds")

    def test_episode_cap_reserves_paired_final_and_candidate_evaluations(self):
        # 2 * (1 + 2 proposals) * (1 practice + 1 selection) + 4 * 1 test = 16.
        self.config["settings"]["max_episodes_per_trial"] = 15
        self.assert_blocked(self.config, "at least 16")

    def test_training_and_baseline_revision_must_match(self):
        self.config["training"]["revision"] = "b" * 40
        self.assert_blocked(self.config, "same pinned base revision")

    def test_mutable_training_revision_is_rejected(self):
        self.config["training"]["revision"] = "main"
        self.assert_blocked(self.config, "pin the Qwen base commit")

    def test_updated_model_must_have_distinct_identity(self):
        self.config["agents"]["updated"]["model"] = self.config["agents"]["baseline"]["model"]
        self.assert_blocked(self.config, "distinct served model")

    def test_modified_robot_checkpoint_or_asset_blocks(self):
        config = copy.deepcopy(self.config)
        config["benchmarks"][0]["checkpoint_sha256"] = "0" * 64
        self.assert_blocked(config, "checkpoint SHA256 mismatch")
        self.config["benchmarks"][0]["assets"][0]["sha256"] = "0" * 64
        self.assert_blocked(self.config, "missing or mismatched asset")

    def test_reimplementation_requires_declared_deviations(self):
        self.config["benchmarks"][0]["deviations"] = []
        self.assert_blocked(self.config, "explicit deviations")

    def test_missing_or_placeholder_task_definition_is_blocked(self):
        for change, expected in (({"description": ""}, "description"),
                                 ({"description": "PLACEHOLDER: define task"}, "description"),
                                 ({"condition": {}}, "condition"),
                                 ({"condition": {"status": "unconfigured"}}, "condition"),
                                 ({"leakage_group": "paper_a/UNSPECIFIED-test"}, "leakage_group")):
            with self.subTest(change=change):
                config = copy.deepcopy(self.config)
                config["tasks"][0].update(change)
                self.assert_blocked(config, expected)

    def test_gate_rejects_missing_boolean_nonfinite_and_out_of_range_values(self):
        for key in ("min_improvement", "max_regression"):
            for value in (None, True, -0.1, 1.1, float("nan"), float("inf"), "0.1"):
                with self.subTest(key=key, value=value):
                    config = copy.deepcopy(self.config)
                    config["settings"]["gate"][key] = value
                    self.assert_blocked(config, "settings.gate." + key)

    def test_patch_limits_must_be_positive_finite_and_correctly_typed(self):
        for key, value in (("max_changed", None), ("max_changed", True), ("max_changed", 1.5),
                           ("max_changed", 0), ("random_changed", -1), ("max_abs_delta", float("inf")),
                           ("max_l2_delta", float("nan")), ("max_l2_delta", False), ("max_abs_delta", 0)):
            with self.subTest(key=key, value=value):
                config = copy.deepcopy(self.config)
                config["settings"]["patch_limits"][key] = value
                self.assert_blocked(config, "settings.patch_limits." + key)

    def test_training_hyperparameters_and_local_python_permissions(self):
        for key, value in (("steps", 0), ("max_length", True), ("rank", 1.5), ("seed", -1),
                           ("timeout_seconds", float("inf")), ("learning_rate", float("nan")),
                           ("gradient_accumulation", False), ("model", ""), ("python", "")):
            with self.subTest(key=key, value=value):
                config = copy.deepcopy(self.config)
                config["training"][key] = value
                self.assert_blocked(config, "training." + key)
        nonexecutable = self.root / "not-python"
        nonexecutable.write_text("not executable")
        self.config["training"]["python"] = str(nonexecutable)
        self.assert_blocked(self.config, "not executable")

    def test_agent_sampling_limits_and_declarations_are_validated(self):
        for change, expected in (({"max_tokens": True}, "max_tokens"), ({"max_tokens": 0}, "max_tokens"),
                                 ({"max_tokens": 131073}, "max_tokens"), ({"temperature": float("nan")}, "temperature"),
                                 ({"model": "UNSPECIFIED"}, "model, endpoint"),
                                 ({"base_url": "file:///tmp/model"}, "HTTP(S)"),
                                 ({"extra_body": {"max_tokens": -1}}, "max_tokens")):
            with self.subTest(change=change):
                config = copy.deepcopy(self.config)
                config["agents"]["baseline"].update(change)
                self.assert_blocked(config, expected)

    def test_managed_updated_server_requires_new_adapter_binding_and_pinned_base(self):
        for flag, replacement, expected in (("--lora-modules", "updated=/old/adapter", "bound to"),
                                             ("--model", "Other/base", "--model"),
                                             ("--revision", "b" * 40, "--revision")):
            with self.subTest(flag=flag):
                config = copy.deepcopy(self.config)
                command = config["agents"]["updated"]["server"]["command"]
                command[command.index(flag) + 1] = replacement
                self.assert_blocked(config, expected)
        config = copy.deepcopy(self.config)
        config["agents"]["updated"].pop("server")
        self.assert_blocked(config, "managed LoRA server")
        config = copy.deepcopy(self.config)
        command = config["agents"]["updated"]["server"]["command"]
        command.insert(command.index("--lora-modules") + 1, "old=/old/adapter")
        self.assert_blocked(config, "bound to")
        config = copy.deepcopy(self.config)
        config["agents"]["updated"]["server"]["command"].extend(["--model", "Other/base"])
        self.assert_blocked(config, "--model")

    def test_malformed_budget_types_report_blocked_without_crashing(self):
        for value in ("two", None, True):
            with self.subTest(value=value):
                config = copy.deepcopy(self.config)
                config["settings"]["max_proposals"] = value
                self.assert_blocked(config, "settings.max_proposals")


if __name__ == "__main__":
    unittest.main()
