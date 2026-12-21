import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from wsp.training import (DatasetError, encode_example, load_manifest, sha256_file, validate_dataset,
                          validate_initial_adapter, assert_parent_unchanged, base_identity, load_trainable_parent)


class CharacterTokenizer:
    """Stable chat boundary for checking the loss mask without ML packages."""
    def apply_chat_template(self, messages, tokenize, add_generation_prompt, enable_thinking):
        rendered = "".join(f"<{m['role']}>{m['content']}<end>" for m in messages)
        return rendered + ("<assistant>" if add_generation_prompt else "")

    def __call__(self, text, add_special_tokens):
        return {"input_ids": [ord(c) for c in text]}


class TrainingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.manifest = self.root / "manifest.json"
        self.manifest.write_text(json.dumps({"train_task_ids": ["a/train"], "validation_task_ids": ["a/val"], "test_task_ids": ["a/test"]}))
        self.action = {"parent_sha256": "a" * 64, "hypothesis": "No supported correction is available.", "edits": []}
        self.row = {
            "split": "train", "task_id": "a/train", "benchmark_id": "a",
            "run_id": "run0", "source_model": "Qwen/test", "accepted": True,
            "review": {"verdict": "accept", "reviewer_id": "review0"},
            "evaluation": {"split": "train", "passed": True, "artifact": "evaluation.json"},
            "messages": [{"role": "user", "content": "Repair the policy."},
                         {"role": "assistant", "content": json.dumps(self.action)}],
        }
        self.artifact = {
            "kind": "accepted_patch", "task_id": "a/train", "benchmark_id": "a", "run_id": "run0",
            "parent_sha256": self.action["parent_sha256"], "candidate_sha256": "b" * 64,
            "patch_sha256": hashlib.sha256(json.dumps(self.action, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest(),
            "gate_passed": True, "review": self.row["review"],
            "practice": {"successes": 10, "episodes": 10}, "selection": {"successes": 10, "episodes": 10},
        }
        self.write_artifact()
        self.input = self.root / "data.jsonl"

    def write_artifact(self, data=None):
        path = self.root / "evaluation.json"
        path.write_text(json.dumps(self.artifact if data is None else data))
        self.row["evaluation"]["sha256"] = sha256_file(path)

    def write(self, row=None):
        self.input.write_text(json.dumps(self.row if row is None else row) + "\n")

    def test_accepts_and_hashes_evidence(self):
        self.write()
        rows, metadata = validate_dataset(self.input, self.manifest)
        self.assertEqual(metadata["examples"], 1)
        self.assertEqual(len(rows[0]["evaluation"]["sha256"]), 64)
        self.assertTrue(Path(rows[0]["evaluation"]["artifact"]).is_absolute())

    def test_rejects_heldout_rows(self):
        for change in ({"split": "test"}, {"task_id": "a/test"}, {"task_id": "unregistered"}):
            with self.subTest(change=change):
                self.write({**self.row, **change})
                with self.assertRaises(DatasetError):
                    validate_dataset(self.input, self.manifest)

    def test_rejects_overlapping_partitions(self):
        self.manifest.write_text(json.dumps({"train_task_ids": ["same"], "validation_task_ids": ["val"], "test_task_ids": ["same"]}))
        with self.assertRaisesRegex(DatasetError, "leakage"):
            load_manifest(self.manifest)

    def test_failed_action_cannot_be_positive_target(self):
        self.write({**self.row, "accepted": False})
        with self.assertRaisesRegex(DatasetError, "correction"):
            validate_dataset(self.input, self.manifest)

    def test_correction_requires_its_own_evaluation_and_review(self):
        row = {**self.row, "accepted": False, "corrected_messages": self.row["messages"]}
        self.write(row)
        with self.assertRaises(DatasetError):
            validate_dataset(self.input, self.manifest)
        row.update(correction_review=self.row["review"], correction_evaluation=self.row["evaluation"])
        self.write(row)
        rows, _ = validate_dataset(self.input, self.manifest)
        self.assertEqual(rows[0]["example_kind"], "reviewed_correction")

    def test_rejects_missing_tampered_or_test_evidence(self):
        for change in ({"artifact": "missing"}, {"sha256": "incorrect"}, {"split": "test"}, {"passed": False}):
            with self.subTest(change=change):
                row = {**self.row, "evaluation": {**self.row["evaluation"], **change}}
                self.write(row)
                with self.assertRaises(DatasetError):
                    validate_dataset(self.input, self.manifest)

    def test_does_not_admit_hidden_reasoning_or_malformed_action(self):
        for change in ({"reasoning_content": "private trace"}, {"content": "<think>trace</think>{}"}, {"content": "not JSON"}, {"content": '{"value":NaN}'}):
            with self.subTest(change=change):
                row = copy.deepcopy(self.row)
                row["messages"][-1].update(change)
                self.write(row)
                with self.assertRaises(DatasetError):
                    validate_dataset(self.input, self.manifest)

    def test_rejects_duplicate_conversations(self):
        self.input.write_text((json.dumps(self.row) + "\n") * 2)
        with self.assertRaisesRegex(DatasetError, "duplicate"):
            validate_dataset(self.input, self.manifest)

    def test_rejects_valid_json_that_is_not_a_patch(self):
        self.row["messages"][-1]["content"] = '{"arbitrary":"instruction"}'
        self.write()
        with self.assertRaisesRegex(DatasetError, "Patch requires"):
            validate_dataset(self.input, self.manifest)

    def test_evidence_must_bind_exact_patch_task_run_and_reviewer(self):
        for change in ({"kind": "metrics"}, {"gate_passed": False}, {"task_id": "a/test"},
                       {"benchmark_id": "other"}, {"run_id": "other"}, {"patch_sha256": "0" * 64},
                       {"parent_sha256": "0" * 64}, {"candidate_sha256": "bad"},
                       {"review": {"verdict": "accept", "reviewer_id": "other"}}, {"selection": {}}):
            with self.subTest(change=change):
                self.write_artifact({**self.artifact, **change})
                self.write()
                with self.assertRaises(DatasetError):
                    validate_dataset(self.input, self.manifest)

    def test_edit_after_evaluation_invalidates_binding(self):
        action = {**self.action, "hypothesis": "Different action hypothesis"}
        self.row["messages"][-1]["content"] = json.dumps(action)
        self.write()
        with self.assertRaisesRegex(DatasetError, "bound"):
            validate_dataset(self.input, self.manifest)

    def test_only_final_assistant_action_receives_loss(self):
        messages = [
            {"role": "user", "content": "Task"},
            {"role": "assistant", "content": '{"bad":"attempt"}'},
            {"role": "user", "content": "Rejected: try again"},
            {"role": "assistant", "content": '{"action":"noop"}'},
        ]
        encoded = encode_example(CharacterTokenizer(), messages, 2048)
        supervised = "".join(chr(value) for value in encoded["labels"] if value != -100)
        self.assertEqual(supervised, '{"action":"noop"}<end>')
        self.assertEqual(len(encoded["labels"]), len(encoded["input_ids"]))

    def test_refuses_target_truncation(self):
        with self.assertRaisesRegex(DatasetError, "max length"):
            encode_example(CharacterTokenizer(), self.row["messages"], 4)

    def test_refuses_nonprefix_template(self):
        class BadTemplate(CharacterTokenizer):
            def apply_chat_template(self, messages, **kwargs):
                return "prefix" if kwargs["add_generation_prompt"] else "different"
        with self.assertRaisesRegex(DatasetError, "prefix"):
            encode_example(BadTemplate(), self.row["messages"], 2048)


class ContinuationProvenanceTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.parent = self.root / "parent"
        self.parent.mkdir()
        self.revision = "a" * 40
        self.model = "Qwen/test"
        self.output = self.root / "child"
        (self.parent / "adapter_model.safetensors").write_bytes(b"metadata fixture only; tensor validation is separate")
        self.sha = sha256_file(self.parent / "adapter_model.safetensors")
        self.provenance = {"status": "completed", "base_model": self.model,
                           "base_revision": self.revision, "lora_rank": 2}
        self.config = {"peft_type": "LORA", "base_model_name_or_path": self.model, "revision": None, "r": 2}
        self.save()

    def save(self):
        (self.parent / "training_provenance.json").write_text(json.dumps(self.provenance))
        (self.parent / "adapter_config.json").write_text(json.dumps(self.config))

    def validate(self, **kwargs):
        return validate_initial_adapter(self.parent, model=self.model, revision=self.revision,
                                        output=self.output, expected_sha256=self.sha, rank=2, **kwargs)

    def test_valid_parent_binds_all_existing_artifacts(self):
        parent = self.validate()
        self.assertEqual(parent["adapter_sha256"], self.sha)
        self.assertEqual(set(parent["artifact_hashes"]),
                         {"adapter_model.safetensors", "adapter_config.json", "training_provenance.json"})
        assert_parent_unchanged(parent)

    def test_parent_model_revision_and_completion_must_match(self):
        for change in ({"status": "started"}, {"base_revision": "b" * 40},
                       {"base_model": "Qwen/different"}, {"base_identity": "Qwen/different"}):
            with self.subTest(change=change):
                original = copy.deepcopy(self.provenance)
                self.provenance.update(change)
                self.save()
                with self.assertRaises(DatasetError):
                    self.validate()
                self.provenance = original

    def test_expected_hash_and_recorded_artifact_hash_are_enforced(self):
        (self.parent / "adapter_model.safetensors").write_bytes(b"tampered")
        with self.assertRaisesRegex(DatasetError, "SHA256 mismatch"):
            self.validate()
        self.sha = sha256_file(self.parent / "adapter_model.safetensors")
        self.provenance["artifact_hashes"] = {"adapter_config.json": "0" * 64}
        self.save()
        with self.assertRaisesRegex(DatasetError, "recorded provenance hashes"):
            self.validate()

    def test_parent_directory_cannot_overlap_output(self):
        for output in (self.parent, self.parent / "child", self.root):
            with self.subTest(output=output):
                self.output = output
                with self.assertRaisesRegex(DatasetError, "overlap"):
                    self.validate()

    def test_changed_or_added_parent_artifacts_are_detected(self):
        parent = self.validate()
        (self.parent / "new-file").write_text("unexpected mutation")
        with self.assertRaisesRegex(DatasetError, "changed during continuation"):
            assert_parent_unchanged(parent)

    def test_same_revision_on_different_base_is_rejected(self):
        self.config["base_model_name_or_path"] = "Other/model"
        self.save()
        with self.assertRaisesRegex(DatasetError, "different base"):
            self.validate()

    def test_continuation_cannot_silently_change_rank_or_recipe(self):
        for change in ({"r": 4}, {"peft_type": "IA3"}, {"use_dora": True},
                       {"modules_to_save": ["lm_head"]}, {"bias": "all"}):
            with self.subTest(change=change):
                original = copy.deepcopy(self.config)
                self.config.update(change)
                self.save()
                with self.assertRaises(DatasetError):
                    self.validate()
                self.config = original

    def test_standard_cache_snapshot_and_hf_id_have_same_identity(self):
        snapshot = self.root / "models--Qwen--test" / "snapshots" / self.revision
        snapshot.mkdir(parents=True)
        self.assertEqual(base_identity(str(snapshot), self.revision), self.model)
        self.provenance["base_model"] = str(snapshot)
        self.config["base_model_name_or_path"] = str(snapshot)
        self.save()
        self.assertEqual(self.validate()["base_identity"], self.model)
        with self.assertRaisesRegex(DatasetError, "immutable"):
            base_identity(str(snapshot), "b" * 40)


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("peft"),
                     "CPU LoRA integration uses isolated training environment")
class ContinuationLoadingTests(unittest.TestCase):
    def setUp(self):
        import torch
        from transformers import Qwen2Config, Qwen2ForCausalLM
        from peft import LoraConfig, get_peft_model
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.parent = Path(self.tmp.name) / "adapter"
        self.parent.mkdir()
        self.config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                                 num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
        self.config._name_or_path = "Qwen/test"
        self.base = Qwen2ForCausalLM(self.config)
        model = get_peft_model(self.base, LoraConfig(r=2, lora_alpha=4, target_modules=["gate_proj", "up_proj", "down_proj"],
                                                     task_type="CAUSAL_LM", bias="none"))
        with torch.no_grad():
            for name, tensor in model.named_parameters():
                if "lora_B" in name:
                    tensor.fill_(0.125)
        model.save_pretrained(self.parent)
        self.provenance = {"status": "completed", "base_model": "Qwen/test", "base_revision": "a" * 40, "lora_rank": 2}
        (self.parent / "training_provenance.json").write_text(json.dumps(self.provenance))
        self.sha = sha256_file(self.parent / "adapter_model.safetensors")

    def parent_metadata(self):
        return validate_initial_adapter(self.parent, model="Qwen/test", revision="a" * 40,
                                        output=self.parent.parent / "child", expected_sha256=self.sha, rank=2)

    def test_loaded_lora_values_are_parent_values_and_only_lora_is_trainable(self):
        import torch
        from transformers import Qwen2ForCausalLM
        loaded = load_trainable_parent(Qwen2ForCausalLM(self.config), self.parent_metadata())
        trainable = [(name, tensor) for name, tensor in loaded.named_parameters() if tensor.requires_grad]
        self.assertTrue(trainable)
        self.assertTrue(all("lora_" in name for name, _ in trainable))
        for name, tensor in trainable:
            if "lora_B" in name:
                self.assertTrue(torch.equal(tensor, torch.full_like(tensor, 0.125)))
        self.assertEqual(list(loaded.peft_config), ["default"])

    def test_nonfinite_parent_lora_is_rejected_before_loading(self):
        import torch
        from transformers import Qwen2ForCausalLM
        from safetensors.torch import load_file, save_file
        path = self.parent / "adapter_model.safetensors"
        tensors = load_file(str(path))
        next(iter(tensors.values())).view(-1)[0] = float("nan")
        save_file(tensors, str(path))
        self.sha = sha256_file(path)
        with self.assertRaisesRegex(DatasetError, "finite language-MLP"):
            load_trainable_parent(Qwen2ForCausalLM(self.config), self.parent_metadata())


if __name__ == "__main__":
    unittest.main()
