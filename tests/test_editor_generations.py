"""Synthetic tiny-adapter fixtures only; these are not robotics experiments."""
import copy
from pathlib import Path
import tempfile
import unittest

import numpy as np
from safetensors.numpy import load_file, save_file

from wsp.common import digest, read_json, write_json
from wsp.editor_generations import initialize, register, decide, prepare_direct_patch


A = "base_model.model.layers.0.mlp.down_proj.lora_A.weight"
B = A.replace("lora_A", "lora_B")


class EditorGenerationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.folder = Path(self.temp.name)
        self.adapter = self.folder / "adapter"
        self.adapter.mkdir()
        write_json(self.adapter / "adapter_config.json", {
            "peft_type": "LORA", "r": 1, "lora_alpha": 1, "use_dora": False,
        })
        save_file({A: np.ones((1, 2), dtype=np.float32),
                   B: np.ones((2, 1), dtype=np.float32)},
                  str(self.adapter / "adapter_model.safetensors"))
        self.root = self.folder / "registry"
        self.policy = {
            "max_rounds": 3, "base_revision": "a" * 40,
            "protocol_sha256": "b" * 64, "evidence_kind": "synthetic",
            "min_gain": .05, "max_regression": .1, "max_invalid_rate": .1,
            "max_proposals_per_trial": 8, "max_episodes_per_trial": 50,
            "max_total_episodes": 500, "editor_seeds": [0],
            "round_task_ids": [["round-0"], ["round-1"], ["round-2"]],
            "train_task_ids": ["train"], "final_test_task_ids": ["final"],
        }
        self.limits = {"max_changed": 1, "max_abs_delta": .5,
                       "max_l2_delta": .5, "max_effective_l2_delta": 1.0}
        self.policy["update_kind"] = "direct_adapter_patch"
        self.policy["direct_patch_limits"] = self.limits.copy()

    def init(self):
        initialize(self.root, self.adapter, self.policy)

    def state(self):
        return read_json(self.root / "state.json")

    def patch(self, parent, tensor=B, value=.1):
        return {"parent_sha256": digest(Path(parent) / "adapter_model.safetensors"),
                "hypothesis": "Synthetic fixture: perturb one adapter coefficient.",
                "edits": [{"tensor": tensor, "indices": [0], "operation": "add", "values": [value]}]}

    def candidate(self):
        state = self.state()
        parent = Path(state["versions"][state["current"]]["path"])
        output = self.folder / f"candidate-{len(state['decisions'])}"
        prepare_direct_patch(parent, output, self.patch(parent), self.limits)
        return output

    def evidence(self, target=.7, preserve=.9, parent_target=.5,
                 parent_preserve=.9, anchor_preserve=.9):
        state = self.state()
        round_index = len(state["decisions"])
        folder = self.folder / f"evidence-{round_index}"
        folder.mkdir()
        comparison = {}
        for role, version_id, score, retention in (
            ("anchor", "q0", .5, anchor_preserve),
            ("parent", state["current"], parent_target, parent_preserve),
            ("candidate", state["pending"], target, preserve),
        ):
            path = folder / f"{role}.json"
            write_json(path, {
                "status": "completed", "partition": "validation", "research_evidence": False,
                "editor_manifest_digest": state["versions"][version_id]["digest"],
                "protocol_sha256": self.policy["protocol_sha256"],
                "selection": {"target": score, "preserve": retention, "violations": 0},
                "usage": {"proposals": 8, "invalid": 0, "episodes": 20},
                "seed": 0, "task_id": f"round-{round_index}", "original_sha256": "c" * 64,
            })
            comparison[role] = {"path": str(path), "sha256": digest(path)}
        path = folder / "evidence.json"
        write_json(path, {"candidate_id": state["pending"], "comparisons": [comparison]})
        return path

    def mutate_row(self, evidence, role, update, rehash=True):
        document = read_json(evidence)
        entry = document["comparisons"][0][role]
        row = read_json(entry["path"])
        row.update(update)
        write_json(entry["path"], row)
        if rehash:
            entry["sha256"] = digest(entry["path"])
        write_json(evidence, document)

    def pending(self):
        self.init()
        output = self.candidate()
        register(self.root, output, "direct_adapter_patch")

    def test_initialize_rejects_overlapping_cohorts_and_partitions(self):
        for kind in ("round", "train", "final"):
            with self.subTest(kind=kind):
                policy = copy.deepcopy(self.policy)
                if kind == "round":
                    policy["round_task_ids"][1] = ["round-0"]
                else:
                    policy[f"{kind}_task_ids" if kind == "train" else "final_test_task_ids"] = ["round-0"]
                with self.assertRaises(ValueError):
                    initialize(self.root, self.adapter, policy)
                self.assertFalse(self.root.exists())

    def test_rejects_wrong_parent_hash_before_snapshot(self):
        self.init()
        output = self.candidate()
        provenance = read_json(output / "editor_edit_provenance.json")
        provenance["parent_adapter_sha256"] = "d" * 64
        write_json(output / "editor_edit_provenance.json", provenance)
        with self.assertRaises(ValueError):
            register(self.root, output, "direct_adapter_patch")
        self.assertIsNone(self.state()["pending"])
        self.assertFalse((self.root / "versions" / "q1").exists())

    def test_failed_candidate_retains_parent_and_consumes_round(self):
        self.pending()
        decision = decide(self.root, self.evidence(target=.4))
        self.assertFalse(decision["promoted"])
        state = self.state()
        self.assertEqual(state["current"], "q0")
        self.assertEqual(state["versions"]["q1"]["status"], "rejected")
        self.assertEqual(state["used_episodes"], 60)
        register(self.root, self.candidate(), "direct_adapter_patch")
        self.assertEqual(self.state()["pending"], "q2")
        self.assertEqual(self.state()["versions"]["q2"]["parent"], "q0")

    def test_promoted_child_is_next_parent_and_anchor_limits_drift(self):
        self.pending()
        self.assertTrue(decide(self.root, self.evidence(preserve=.82))["promoted"])
        output = self.candidate()
        provenance = read_json(output / "editor_edit_provenance.json")
        self.assertEqual(provenance["parent_adapter_sha256"],
                         self.state()["versions"]["q1"]["files"]["adapter_model.safetensors"])
        register(self.root, output, "direct_adapter_patch")
        decision = decide(self.root, self.evidence(target=.9, parent_target=.7,
                          preserve=.75, parent_preserve=.82, anchor_preserve=.9))
        self.assertFalse(decision["promoted"])
        self.assertEqual(self.state()["current"], "q1")

    def test_final_partition_rejected(self):
        self.pending()
        evidence = self.evidence()
        self.mutate_row(evidence, "candidate", {"partition": "final_test"})
        with self.assertRaises(ValueError):
            decide(self.root, evidence)
        self.assertEqual(self.state()["pending"], "q1")

    def test_final_payload_cannot_hide_inside_validation_artifact(self):
        self.pending()
        evidence = self.evidence()
        self.mutate_row(evidence, "candidate", {"results": {"final_test": {"target": 1.0}}})
        with self.assertRaises(ValueError):
            decide(self.root, evidence)

    def test_synthetic_evidence_cannot_be_relabelled_research(self):
        self.pending()
        evidence = self.evidence()
        self.mutate_row(evidence, "candidate", {"research_evidence": True})
        with self.assertRaises(ValueError):
            decide(self.root, evidence)

    def test_candidate_must_repair_same_original_checkpoint(self):
        self.pending()
        evidence = self.evidence()
        self.mutate_row(evidence, "candidate", {"original_sha256": "d" * 64})
        with self.assertRaises(ValueError):
            decide(self.root, evidence)

    def test_direct_cumulative_bound_rejects_individually_valid_second_edit(self):
        self.limits["max_abs_delta"] = .15
        self.policy["direct_patch_limits"] = self.limits.copy()
        self.pending()
        self.assertTrue(decide(self.root, self.evidence())["promoted"])
        output = self.candidate()
        with self.assertRaises(ValueError):
            register(self.root, output, "direct_adapter_patch")
        self.assertEqual(self.state()["current"], "q1")
        self.assertIsNone(self.state()["pending"])

    def test_rejected_candidate_exhausts_registered_round_budget(self):
        self.policy["max_rounds"] = 1
        self.policy["round_task_ids"] = [["round-0"]]
        self.pending()
        decide(self.root, self.evidence(target=.4))
        with self.assertRaises(ValueError):
            register(self.root, self.candidate(), "direct_adapter_patch")

    def test_registry_rejects_arm_change(self):
        self.init()
        with self.assertRaises(ValueError):
            register(self.root, self.candidate(), "random_adapter_patch")

    def test_wrong_cohort_rejected(self):
        self.pending()
        evidence = self.evidence()
        for role in ("anchor", "parent", "candidate"):
            self.mutate_row(evidence, role, {"task_id": "round-1"})
        with self.assertRaises(ValueError):
            decide(self.root, evidence)

    def test_forged_evidence_hash_rejected(self):
        self.pending()
        evidence = self.evidence()
        self.mutate_row(evidence, "candidate", {"task_id": "forged"}, rehash=False)
        with self.assertRaises(ValueError):
            decide(self.root, evidence)

    def test_wrong_editor_identity_rejected_even_with_correct_file_hash(self):
        self.pending()
        evidence = self.evidence()
        self.mutate_row(evidence, "candidate", {"editor_manifest_digest": "d" * 64})
        with self.assertRaises(ValueError):
            decide(self.root, evidence)

    def test_registered_artifact_mutation_rejected(self):
        self.pending()
        evidence = self.evidence()
        adapter = Path(self.state()["versions"]["q1"]["path"])
        (adapter / "unexpected.txt").write_text("mutated")
        with self.assertRaises(ValueError):
            decide(self.root, evidence)

    def test_historical_evaluator_mutation_blocks_further_registration(self):
        self.pending()
        evidence = self.evidence()
        decide(self.root, evidence)
        output = self.candidate()
        self.mutate_row(evidence, "candidate", {"task_id": "changed-history"}, rehash=False)
        with self.assertRaises(ValueError):
            register(self.root, output, "direct_adapter_patch")

    def test_direct_registration_rejects_forged_provenance_for_other_weights(self):
        self.init()
        output = self.candidate()
        arrays = load_file(str(output / "adapter_model.safetensors"))
        arrays[A][0, 0] += 1.0
        save_file(arrays, str(output / "adapter_model.safetensors"))
        with self.assertRaises(ValueError):
            register(self.root, output, "direct_adapter_patch")
        self.assertIsNone(self.state()["pending"])

    def test_trial_and_total_episode_budgets_enforced(self):
        self.policy["max_total_episodes"] = 59
        self.pending()
        evidence = self.evidence()
        with self.assertRaises(ValueError):
            decide(self.root, evidence)
        self.mutate_row(evidence, "candidate", {"usage": {"proposals": 9, "invalid": 0, "episodes": 20}})
        with self.assertRaises(ValueError):
            decide(self.root, evidence)
        self.assertEqual(self.state()["used_episodes"], 0)

    def test_direct_patch_keeps_a_parent_and_config_unchanged(self):
        output = self.folder / "direct"
        before = digest(self.adapter / "adapter_model.safetensors")
        manifest = prepare_direct_patch(self.adapter, output, self.patch(self.adapter), self.limits)
        self.assertEqual(before, digest(self.adapter / "adapter_model.safetensors"))
        self.assertEqual(digest(self.adapter / "adapter_config.json"), digest(output / "adapter_config.json"))
        np.testing.assert_array_equal(load_file(str(output / "adapter_model.safetensors"))[A], np.ones((1, 2)))
        self.assertAlmostEqual(manifest["effective_l2_delta"], np.sqrt(2) * .1, places=6)

    def test_direct_patch_rejects_a_edits_and_effective_weight_excess(self):
        with self.assertRaises(ValueError):
            prepare_direct_patch(self.adapter, self.folder / "a-edit", self.patch(self.adapter, tensor=A), self.limits)
        limits = {**self.limits, "max_effective_l2_delta": .01}
        with self.assertRaises(ValueError):
            prepare_direct_patch(self.adapter, self.folder / "excess", self.patch(self.adapter), limits)


if __name__ == "__main__":
    unittest.main()
