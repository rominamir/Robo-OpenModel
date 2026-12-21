import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from wsp.common import digest, object_digest
from wsp.model_patches import checkpoint_manifest, apply_model_patch
from wsp.patches import PatchError


@unittest.skipUnless(importlib.util.find_spec("torch") and importlib.util.find_spec("safetensors"),
                     "optional torch and safetensors required")
class ModelPatchTests(unittest.TestCase):
    def setUp(self):
        import torch
        from safetensors.torch import save_file
        self.torch, self.save = torch, save_file
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.parent = self.root / "original"
        self.parent.mkdir()
        self.names = ["model.language_model.layers.0.mlp.up_proj.weight",
                      "model.language_model.layers.1.mlp.down_proj.weight"]
        self.shards = ["model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors"]
        save_file({self.names[0]: torch.ones((2, 2), dtype=torch.bfloat16),
                   "model.visual.mlp.weight": torch.ones(2)}, self.parent / self.shards[0], metadata={"format": "pt"})
        save_file({self.names[1]: torch.ones((2, 2)), "lm_head.weight": torch.ones(2)},
                  self.parent / self.shards[1], metadata={"format": "pt"})
        self.index = {"metadata": {"total_size": 40}, "weight_map": {
            self.names[0]: self.shards[0], self.names[1]: self.shards[1],
            "model.visual.mlp.weight": self.shards[0], "lm_head.weight": self.shards[1]}}
        self.write("model.safetensors.index.json", self.index)
        self.write("config.json", {"model_type": "synthetic-fixture"})
        self.write("tokenizer.json", {"version": "fixture"})
        (self.parent / "chat_template.jinja").write_text("{{ messages }}")
        self.original = checkpoint_manifest(self.parent)
        self.patch = {"parent_sha256": self.original["sha256"], "hypothesis": "Synthetic bounded edit",
                      "edits": [{"tensor": self.names[0], "indices": [0], "operation": "add", "values": [.25]}]}
        self.limits = {"max_changed": 4, "max_abs_delta": 1., "max_l2_delta": 2.}

    def write(self, name, value):
        (self.parent / name).write_text(json.dumps(value))

    def apply(self, **kwargs):
        args = dict(parent=self.parent, output=self.root / "candidate", patch=self.patch,
                    original=self.parent, original_sha256=self.original["sha256"],
                    allowed_tensors=self.names, step_limits=self.limits, cumulative_limits=self.limits)
        args.update(kwargs)
        return apply_model_patch(**args)

    def test_manifest_and_sharded_candidate_preserve_everything_else(self):
        from safetensors import safe_open
        from safetensors.torch import load_file
        self.assertEqual(self.original["sha256"], object_digest(self.original["files"]))
        report = self.apply()
        output = self.root / "candidate"
        after = checkpoint_manifest(output)
        self.assertEqual(report["candidate_sha256"], after["sha256"])
        self.assertEqual(report["step"]["changed_parameters"], 1)
        self.assertEqual(report["step"]["max_abs_delta"], .25)
        self.assertEqual(report["status"], "constructed_unevaluated")
        self.assertEqual(checkpoint_manifest(self.parent), self.original)
        for name in self.original["files"]:
            if name != self.shards[0]:
                self.assertEqual(digest(output / name), self.original["files"][name])
            self.assertNotEqual((self.parent / name).stat().st_ino, (output / name).stat().st_ino)
            self.assertFalse((output / name).is_symlink())
        old = load_file(str(self.parent / self.shards[0]))
        new = load_file(str(output / self.shards[0]))
        self.assertEqual(new[self.names[0]].dtype, self.torch.bfloat16)
        self.assertTrue(self.torch.equal(new["model.visual.mlp.weight"], old["model.visual.mlp.weight"]))
        with safe_open(str(output / self.shards[0]), framework="pt") as handle:
            self.assertEqual(handle.metadata(), {"format": "pt"})
        self.assertEqual(json.loads(Path(str(output) + ".manifest.json").read_text()), report)

    def test_step_budget_is_global_across_shards(self):
        self.patch["edits"].append({"tensor": self.names[1], "indices": [0], "operation": "add", "values": [.25]})
        limits = {**self.limits, "max_changed": 1}
        with self.assertRaisesRegex(PatchError, "budget"):
            self.apply(step_limits=limits)
        self.assertFalse((self.root / "candidate").exists())

    def test_cumulative_original_budget_cannot_be_reset(self):
        first = self.apply()
        self.patch["parent_sha256"] = first["candidate_sha256"]
        cumulative = {**self.limits, "max_abs_delta": .3}
        with self.assertRaisesRegex(PatchError, "budget"):
            self.apply(parent=self.root / "candidate", output=self.root / "second", cumulative_limits=cumulative)
        self.assertFalse((self.root / "second").exists())
        self.assertEqual(checkpoint_manifest(self.parent), self.original)

    def test_bf16_rounding_uses_stored_delta(self):
        self.patch["edits"][0]["values"] = [.004]
        with self.assertRaisesRegex(PatchError, "budget"):
            self.apply(step_limits={**self.limits, "max_abs_delta": .005})
        report = self.apply()
        self.assertEqual(report["step"]["max_abs_delta"], .0078125)

    def test_rounding_to_zero_rejected(self):
        self.patch["edits"][0]["values"] = [.001]
        with self.assertRaisesRegex(PatchError, "no actual"):
            self.apply()
        self.assertFalse((self.root / "candidate").exists())

    def test_parent_and_anchor_hash_are_required(self):
        self.patch["parent_sha256"] = "0" * 64
        with self.assertRaisesRegex(PatchError, "hash mismatch"):
            self.apply()
        self.patch["parent_sha256"] = self.original["sha256"]
        with self.assertRaisesRegex(PatchError, "hash mismatch"):
            self.apply(original_sha256="0" * 64)

    def test_modified_frozen_config_in_parent_is_rejected(self):
        first = self.apply()
        parent = self.root / "candidate"
        (parent / "tokenizer.json").write_text("{}")
        self.patch["parent_sha256"] = checkpoint_manifest(parent)["sha256"]
        with self.assertRaisesRegex(PatchError, "Frozen configuration"):
            self.apply(parent=parent, output=self.root / "second")

    def test_frozen_weight_change_in_parent_is_rejected(self):
        from safetensors.torch import load_file
        self.apply()
        parent = self.root / "candidate"
        tensors = load_file(str(parent / self.shards[1]))
        tensors["lm_head.weight"][0] = 2
        self.save(tensors, parent / self.shards[1], metadata={"format": "pt"})
        self.patch["parent_sha256"] = checkpoint_manifest(parent)["sha256"]
        with self.assertRaisesRegex(PatchError, "Frozen or unsupported"):
            self.apply(parent=parent, output=self.root / "second")

    def test_index_wrong_mapping_or_extra_tensor_rejected(self):
        self.index["weight_map"][self.names[0]] = self.shards[1]
        self.write("model.safetensors.index.json", self.index)
        with self.assertRaisesRegex(PatchError, "index"):
            checkpoint_manifest(self.parent)
        self.index["weight_map"][self.names[0]] = self.shards[0]
        self.index["weight_map"]["unknown.weight"] = "../../other.safetensors"
        self.write("model.safetensors.index.json", self.index)
        with self.assertRaisesRegex(PatchError, "index"):
            checkpoint_manifest(self.parent)

    def test_allowlist_not_arbitrary_model_surface(self):
        for allowed in ([], ["unknown"], ["lm_head.weight"], ["model.visual.mlp.weight"]):
            with self.subTest(allowed=allowed), self.assertRaises(PatchError):
                self.apply(allowed_tensors=allowed)
        self.patch["edits"][0]["tensor"] = "lm_head.weight"
        with self.assertRaisesRegex(PatchError, "allowlisted"):
            self.apply()

    def test_existing_nested_output_and_receipt_protected(self):
        for output in (self.parent, self.parent / "child", self.root):
            with self.subTest(output=output), self.assertRaises(PatchError):
                self.apply(output=output)
        (self.root / "candidate.manifest.json").write_text("existing")
        with self.assertRaises(PatchError):
            self.apply()
        self.assertEqual((self.root / "candidate.manifest.json").read_text(), "existing")

    def test_snapshot_file_symlinks_are_copied_not_linked(self):
        shard = self.parent / self.shards[0]
        external = self.root / "blob"
        shard.rename(external)
        shard.symlink_to(external)
        self.assertEqual(checkpoint_manifest(self.parent), self.original)
        self.apply()
        self.assertFalse((self.root / "candidate" / self.shards[0]).is_symlink())
        self.assertEqual(digest(external), self.original["files"][self.shards[0]])

    def test_directory_symlink_and_unsupported_model_format_rejected(self):
        folder = self.root / "outside"
        folder.mkdir()
        link = self.parent / "linked"
        link.symlink_to(folder, target_is_directory=True)
        with self.assertRaisesRegex(PatchError, "symlinks"):
            checkpoint_manifest(self.parent)
        link.unlink()
        (self.parent / "pytorch_model.bin").write_bytes(b"not supported")
        with self.assertRaisesRegex(PatchError, "alternate"):
            checkpoint_manifest(self.parent)

    def test_single_file_checkpoint_and_noop_copy(self):
        from safetensors.torch import load_file
        tensors = {}
        for shard in self.shards:
            tensors.update(load_file(str(self.parent / shard)))
            (self.parent / shard).unlink()
        (self.parent / "model.safetensors.index.json").unlink()
        self.save(tensors, self.parent / "model.safetensors", metadata={"format": "pt"})
        self.original = checkpoint_manifest(self.parent)
        self.patch.update(parent_sha256=self.original["sha256"], edits=[])
        report = self.apply()
        self.assertTrue(report["no_op"])
        self.assertEqual(report["candidate_sha256"], self.original["sha256"])

    def test_nonfinite_and_wrong_limit_types_rejected(self):
        for limits in ({**self.limits, "max_changed": True}, {**self.limits, "max_l2_delta": float("nan")}):
            with self.subTest(limits=limits), self.assertRaises(PatchError):
                self.apply(step_limits=limits)
        self.patch["edits"][0]["values"] = [float("inf")]
        with self.assertRaises(PatchError):
            self.apply()


if __name__ == "__main__":
    unittest.main()
