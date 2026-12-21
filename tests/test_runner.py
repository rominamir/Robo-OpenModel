"""Deterministic harness checks. Fixtures are not robotics research evidence."""
import copy
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from safetensors.numpy import load_file, save_file

from wsp.agents import REVIEWER
from wsp.common import digest
from wsp.runner import cumulative_delta, run_trial, validate_metrics


def episode_rows(seeds, target=True):
    return [{"seed": seed, "condition": condition,
             "success": target if condition == "target" else True,
             "violation": False}
            for seed in seeds for condition in ("target", "preserve")]


class MetricsTests(unittest.TestCase):
    def test_exact_seed_condition_coverage(self):
        seeds = [10, 20]
        score = validate_metrics({"episodes": episode_rows(seeds)}, seeds)
        self.assertEqual(score, {"target": 1.0, "preserve": 1.0, "violations": 0})
        duplicate = episode_rows(seeds)
        duplicate[-1] = duplicate[0]
        for rows in (duplicate, episode_rows([10, 30]), episode_rows(seeds)[:-1]):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                validate_metrics({"episodes": rows}, seeds)

    def test_success_and_violation_are_explicit_booleans(self):
        for key in ("success", "violation"):
            rows = episode_rows([10])
            rows[0][key] = 1
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_metrics({"episodes": rows}, [10])

    def test_response_seed_requires_actual_integer(self):
        for value in (True, 1.0):
            rows = episode_rows([1])
            rows[0]["seed"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_metrics({"episodes": rows}, [1])

    def test_empty_or_duplicate_requested_seeds_rejected(self):
        for seeds in ([], [1, 1]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                validate_metrics({"episodes": episode_rows(seeds)}, seeds)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.original = self.root / "robot.safetensors"
        save_file({"head.bias": np.array([0.0], dtype=np.float32)}, str(self.original))
        self.benchmark = {
            "id": "test_fixture", "kind": "smoke", "checkpoint": str(self.original),
            "checkpoint_sha256": digest(self.original), "allowed_tensors": ["head.bias"],
            "adapter_command": ["not-executed-fixture"],
        }
        self.task = {
            "id": "training_fixture", "description": "Synthetic harness fixture",
            "condition": {"offset": 0.2}, "partition": "train",
            "practice_seeds": [11, 12], "selection_seeds": [21, 22],
            "test_seeds": [999001, 999002],
        }
        self.settings = {
            "patch_limits": {"max_changed": 1, "max_abs_delta": 0.3, "max_l2_delta": 0.3},
            "max_episodes_per_trial": 100, "max_proposals": 1,
            "gate": {"min_improvement": 0.1, "max_regression": 0.0},
        }
        self.contexts = []
        self.adapter_calls = []
        self.verdict = "accept"

    def factory(self, config):
        outer = self

        class FakeAgent:
            def __init__(self):
                self.calls = 0
                self.tokens = 0

            def respond(self, system, context, seed):
                self.calls += 1
                self.tokens += 10
                outer.contexts.append({"system": system, "context": copy.deepcopy(context)})
                if system == REVIEWER:
                    response = {"verdict": outer.verdict, "feedback": "Fixture review", "issues": []}
                else:
                    response = {"parent_sha256": context["checkpoint_sha256"],
                                "hypothesis": "Synthetic fixture correction",
                                "edits": [{"tensor": "head.bias", "indices": [0],
                                           "operation": "add", "values": [0.2]}]}
                messages = [{"role": "system", "content": system},
                            {"role": "user", "content": json.dumps(context)},
                            {"role": "assistant", "content": json.dumps(response)}]
                return response, messages

        return FakeAgent()

    def adapter(self, argv, request, **kwargs):
        self.adapter_calls.append(copy.deepcopy(request))
        if request["operation"] == "observe":
            return {"new_rollouts": 0, "summary": "Fixture practice observations only"}
        value = float(load_file(request["checkpoint"])["head.bias"][0])
        seeds = request["seeds"]
        rows = episode_rows(seeds, target=False)
        for row in rows:
            if row["condition"] == "target":
                row["success"] = value > 0.1 and (value > 0.3 or row["seed"] == seeds[0])
        return {"episodes": rows, "diagnostics": {"fixture_only": True}}

    def run_fixture(self, *, final=False):
        with patch("wsp.runner.command_json", side_effect=self.adapter):
            return run_trial(self.benchmark, self.task, "qwen_base",
                             {"model": "fixture-worker"}, {"model": "fixture-reviewer"},
                             self.settings, self.root / "trial", seed=7, final=final,
                             client_factory=self.factory)

    def test_reviewer_reject_blocks_promotion_and_training_export(self):
        self.verdict = "reject"
        result = self.run_fixture()
        self.assertEqual(result["usage"]["accepted"], 0)
        self.assertEqual(result["selected_sha256"], digest(self.original))
        self.assertEqual((self.root / "trial" / "training-records.jsonl").read_text(), "")
        selections = [r for r in self.adapter_calls if r.get("scene_split") == "selection"]
        self.assertEqual(len(selections), 1)  # Baseline only; rejected candidate isn't promoted.

    def test_reviewer_receives_actual_candidate_evidence(self):
        self.run_fixture()
        review = next(c["context"] for c in self.contexts if c["system"] == REVIEWER)
        self.assertIn("before_observation", review)
        self.assertIn("candidate_observation", review)
        self.assertEqual(review["candidate_evaluation"]["scene_split"], "practice")
        self.assertEqual(len(review["candidate_evaluation"]["episodes"]), 4)
        self.assertTrue(review["candidate_evaluation"]["diagnostics"]["fixture_only"])

    def test_adapter_protocol_failure_stops_instead_of_becoming_repair_feedback(self):
        original_adapter = self.adapter

        def broken_adapter(argv, request, **kwargs):
            result = original_adapter(argv, request, **kwargs)
            if request["operation"] == "observe":
                result["new_rollouts"] = 1
            return result

        self.adapter = broken_adapter
        with self.assertRaisesRegex(RuntimeError, "zero new_rollouts"):
            self.run_fixture()
        self.assertFalse((self.root / "trial" / "result.json").exists())

    def test_cumulative_budget_cannot_be_evaded_with_small_steps(self):
        self.settings["max_proposals"] = 2
        result = self.run_fixture()
        self.assertEqual(result["usage"]["accepted"], 1)
        self.assertEqual(result["usage"]["invalid"], 1)
        actual = float(load_file(result["selected_checkpoint"])["head.bias"][0])
        self.assertAlmostEqual(actual, 0.2)
        self.assertEqual(digest(self.original), self.benchmark["checkpoint_sha256"])
        logs = (self.root / "trial" / "events.jsonl").read_text()
        self.assertIn("Cumulative edit budget", logs)

    def test_final_scenes_never_enter_agent_context_or_training_records(self):
        result = self.run_fixture(final=True)
        self.assertIn("final_test", result)
        self.assertFalse(result["research_evidence"])
        for hidden_seed in self.task["test_seeds"]:
            self.assertNotIn(str(hidden_seed), json.dumps(self.contexts))
            self.assertNotIn(str(hidden_seed), (self.root / "trial" / "training-records.jsonl").read_text())
        test_requests = [r for r in self.adapter_calls if r.get("scene_split") == "test"]
        self.assertEqual(len(test_requests), 2)
        self.assertEqual(result["usage"]["episodes"], 24)
        records = [json.loads(line) for line in (self.root / "trial" / "training-records.jsonl").read_text().splitlines()]
        self.assertEqual(len(records), 1)
        self.assertTrue(records[0]["accepted"])

    def test_evaluation_tasks_never_export_training_records(self):
        self.task["partition"] = "evaluation"
        result = self.run_fixture()
        self.assertEqual(result["usage"]["accepted"], 1)
        self.assertEqual((self.root / "trial" / "training-records.jsonl").read_text(), "")

    def test_episode_budget_counts_baseline_and_candidate_attempts(self):
        self.settings["max_episodes_per_trial"] = 8
        result = self.run_fixture()
        self.assertEqual(result["usage"]["episodes"], 8)
        self.assertEqual(result["usage"]["accepted"], 0)
        self.assertEqual(result["usage"]["invalid"], 1)

    def test_nonfinite_cumulative_delta_cannot_pass(self):
        candidate = self.root / "nan.safetensors"
        save_file({"head.bias": np.array([float("nan")], dtype=np.float32)}, str(candidate))
        with self.assertRaises(ValueError):
            cumulative_delta(self.original, candidate, self.settings["patch_limits"])

    def test_cumulative_comparison_requires_identical_tensor_schema(self):
        candidate = self.root / "shape.safetensors"
        save_file({"head.bias": np.array([[0.0]], dtype=np.float32)}, str(candidate))
        with self.assertRaises(ValueError):
            cumulative_delta(self.original, candidate, self.settings["patch_limits"])


if __name__ == "__main__":
    unittest.main()
