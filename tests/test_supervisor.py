"""Supervisor lifecycle tests; no real agents or research campaigns are launched."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from wsp import supervisor


def verdict(value="accept"):
    return {"verdict": value, "summary": "Fixture review", "issues": ["Fix integration"] if value == "revise" else []}


class SupervisorTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        for name in ("wsp", "tests", "docs", "configs"):
            (self.root / name).mkdir()
        (self.root / "wsp" / "runner.py").write_text("def passes(x):\n    return x\n\ndef validate_metrics(x):\n    return x\n")
        self.test_file = self.root / "tests" / "test_frozen.py"
        self.test_file.write_text("# Existing registered test\n")
        self.checkpoint = self.root / "robot.safetensors"
        self.checkpoint.write_bytes(b"fixture-not-a-real-checkpoint")
        self.asset = self.root / "environment.json"
        self.asset.write_text('{"success": "lift-and-hold"}')
        self.config = self.root / "configs" / "campaign.json"
        self.config.write_text(json.dumps({"benchmarks": [{"id": "fixture", "status": "ready",
            "checkpoint": str(self.checkpoint), "assets": [{"path": str(self.asset)}]}]}))
        self.output = self.root / "supervision"
        self.roles = []
        self.issues = []
        self.campaigns = []
        self.test_calls = 0
        self.review_verdicts = []
        self.worker_hook = None
        self.reviewer_hook = None
        self.campaign_hook = None
        self.test_failures = 0

    def agent(self, role, issue, output, schema, timeout):
        self.roles.append(role)
        self.issues.append(issue)
        if role == "implementation worker":
            if self.worker_hook:
                self.worker_hook()
            return verdict()
        if self.reviewer_hook:
            self.reviewer_hook()
        return verdict(self.review_verdicts.pop(0) if self.review_verdicts else "accept")

    def fake_checks(self, *args, **kwargs):
        self.test_calls += 1
        return subprocess.CompletedProcess(args[0], int(self.test_calls <= self.test_failures), "fixture tests", "")

    def campaign(self, config_path, attempt, timeout):
        self.campaigns.append(attempt)
        attempt.mkdir()
        if self.campaign_hook:
            return self.campaign_hook(attempt)
        (attempt / "status.json").write_text('{"status":"completed"}')
        return 0

    def run_supervisor(self, **kwargs):
        with patch.object(supervisor, "ROOT", self.root), \
             patch.object(supervisor, "check_readiness", return_value={"status": "ready", "issues": []}), \
             patch.object(supervisor, "engineering_agent", side_effect=self.agent), \
             patch.object(supervisor, "launch_campaign", side_effect=self.campaign), \
             patch.object(supervisor.subprocess, "run", side_effect=self.fake_checks):
            code = supervisor.supervise(self.config, self.output, **kwargs)
        return code, json.loads((self.output / "status.json").read_text())

    def test_ready_repository_still_requires_independent_review(self):
        code, status = self.run_supervisor()
        self.assertEqual(code, 0)
        self.assertEqual(self.roles, ["reviewer"])
        self.assertEqual(status["reviews_completed"], 1)
        self.assertEqual(len(self.campaigns), 1)

    def test_revision_feedback_reaches_worker_before_next_review(self):
        self.review_verdicts = ["revise", "accept"]
        code, status = self.run_supervisor()
        self.assertEqual(code, 0)
        self.assertEqual(self.roles, ["reviewer", "implementation worker", "reviewer"])
        self.assertEqual(self.issues[1]["reviewer"]["verdict"], "revise")
        self.assertEqual(status["automatic_repairs_attempted"], 1)
        self.assertEqual(len(self.campaigns), 1)

    def test_at_most_three_worker_repairs(self):
        self.review_verdicts = ["revise"] * 10
        code, status = self.run_supervisor()
        self.assertEqual(code, 2)
        self.assertEqual(status["reason"], "repair_budget_exhausted")
        self.assertEqual(self.roles.count("implementation worker"), 3)
        self.assertEqual(self.roles.count("reviewer"), 4)
        self.assertEqual(self.campaigns, [])

    def test_failing_tests_require_repair_and_retest_before_review(self):
        self.test_failures = 1
        code, status = self.run_supervisor()
        self.assertEqual(code, 0)
        self.assertEqual(self.roles, ["implementation worker", "reviewer"])
        self.assertEqual(self.test_calls, 2)
        self.assertTrue(self.issues[0]["tests_failed"])

    def test_missing_paper_assets_block_without_agent_or_campaign(self):
        self.checkpoint.unlink()
        code, status = self.run_supervisor()
        self.assertEqual(code, 2)
        self.assertEqual(status["reason"], "external_benchmark_assets")
        self.assertEqual(self.roles, [])
        self.assertEqual(self.campaigns, [])

    def test_worker_cannot_modify_registered_configuration(self):
        self.test_failures = 1
        self.worker_hook = lambda: self.config.write_text(self.config.read_text() + "\n")
        code, status = self.run_supervisor()
        self.assertEqual(code, 2)
        self.assertIn("Protected experiment state changed", status["error"])
        self.assertEqual(self.campaigns, [])

    def test_worker_cannot_weaken_existing_tests(self):
        self.test_failures = 1
        self.worker_hook = lambda: self.test_file.write_text("# Removed checks\n")
        code, status = self.run_supervisor()
        self.assertEqual(code, 2)
        self.assertIn("Protected experiment state changed", status["error"])

    def test_worker_may_add_new_tests(self):
        self.test_failures = 1
        self.worker_hook = lambda: (self.root / "tests" / "test_added.py").write_text("# Added regression test\n")
        code, status = self.run_supervisor()
        self.assertEqual(code, 0)

    def test_read_only_reviewer_mutation_blocks_launch(self):
        self.reviewer_hook = lambda: (self.root / "docs" / "new.md").write_text("Unexpected edit")
        code, status = self.run_supervisor()
        self.assertEqual(code, 2)
        self.assertIn("Read-only reviewer mutated", status["error"])
        self.assertEqual(self.campaigns, [])

    def test_success_rule_mutation_blocks_launch(self):
        self.test_failures = 1
        self.worker_hook = lambda: (self.root / "wsp" / "runner.py").write_text(
            "def passes(x):\n    return True\n\ndef validate_metrics(x):\n    return x\n")
        code, status = self.run_supervisor()
        self.assertEqual(code, 2)
        self.assertIn("deterministic success rules", status["error"])
        self.assertEqual(self.campaigns, [])

    def test_no_automatic_repair_after_final_lock(self):
        def fail_after_lock(attempt):
            (attempt / "final-lock.json").write_text("{}")
            (attempt / "status.json").write_text('{"status":"blocked","stage":"paired_final_test"}')
            return 2
        self.campaign_hook = fail_after_lock
        code, status = self.run_supervisor()
        self.assertEqual(code, 2)
        self.assertEqual(status["reason"], "final_test_locked")
        self.assertEqual(self.roles, ["reviewer"])

    def test_agent_timeout_is_persisted(self):
        def time_out():
            raise subprocess.TimeoutExpired("codex", 10)
        self.reviewer_hook = time_out
        code, status = self.run_supervisor()
        self.assertEqual(code, 2)
        self.assertEqual(status["error_type"], "TimeoutExpired")
        self.assertEqual(status["status"], "blocked")
        self.assertEqual(self.campaigns, [])

    def test_invalid_agent_schema_fails_closed(self):
        self.agent = lambda *args: {"verdict": "accept"}
        code, status = self.run_supervisor()
        self.assertEqual(code, 2)
        self.assertIn("invalid review schema", status["error"])
        self.assertEqual(self.campaigns, [])

    def test_pre_final_infrastructure_failure_can_be_repaired(self):
        def campaign_result(attempt):
            if len(self.campaigns) == 1:
                (attempt / "status.json").write_text('{"status":"blocked","stage":"base_qwen_validation"}')
                (attempt / "config.frozen.json").write_text(self.config.read_text())
                return 2
            (attempt / "status.json").write_text('{"status":"completed"}')
            return 0
        self.campaign_hook = campaign_result
        code, status = self.run_supervisor()
        self.assertEqual(code, 0)
        self.assertEqual(self.roles, ["reviewer", "implementation worker", "reviewer"])
        self.assertEqual(self.issues[1]["reason"], "campaign_failed")
        self.assertEqual(len(self.campaigns), 2)


if __name__ == "__main__":
    unittest.main()
