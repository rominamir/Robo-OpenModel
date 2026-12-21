import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

from wsp.patches import PatchError, apply_patch, inspect_checkpoint, sha256_file, validate_patch


class SyntaxTests(unittest.TestCase):
    def test_unrepresentable_integer_value_rejected(self):
        patch = {"parent_sha256": "0" * 64, "hypothesis": "Test", "edits": [
            {"tensor": "bias", "indices": [0], "operation": "add", "values": [10 ** 1000]}]}
        with self.assertRaises(PatchError):
            validate_patch(patch)

    def test_nonfinite_and_duplicate_indices_rejected(self):
        patch = {"parent_sha256": "0" * 64, "hypothesis": "A small action bias corrects the offset", "edits": [
            {"tensor": "bias", "indices": [0], "operation": "add", "values": [float("nan")]}]}
        with self.assertRaises(PatchError):
            validate_patch(patch)
        patch["edits"][0]["values"] = [0.1]
        patch["edits"].append(copy.deepcopy(patch["edits"][0]))
        with self.assertRaises(PatchError):
            validate_patch(patch)


@unittest.skipUnless(importlib.util.find_spec("numpy") and importlib.util.find_spec("safetensors"), "requires numpy and safetensors")
class CheckpointTests(unittest.TestCase):
    def setUp(self):
        import numpy as np
        from safetensors.numpy import save_file
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.parent = self.root / "parent.safetensors"
        self.output = self.root / "candidate.safetensors"
        save_file({"head.weight": np.array([[1, 2], [3, 4]], dtype=np.float32),
                   "counter": np.array([5], dtype=np.int64)}, str(self.parent), metadata={"experiment": "test"})
        self.original_hash = sha256_file(self.parent)
        self.patch = {"parent_sha256": self.original_hash, "hypothesis": "Correct one output direction", "edits": [
            {"tensor": "head.weight", "indices": [0, 3], "operation": "add", "values": [0.25, -0.5]}]}

    def apply(self, **kwargs):
        return apply_patch(self.parent, self.output, self.patch, allowed_tensors=["head.weight"], **kwargs)

    def test_valid_patch_preserves_parent_other_tensors_dtype_metadata(self):
        from safetensors import safe_open
        from safetensors.numpy import load_file
        report = self.apply()
        self.assertEqual(sha256_file(self.parent), self.original_hash)
        self.assertEqual(load_file(str(self.output))["head.weight"].tolist(), [[1.25, 2], [3, 3.5]])
        self.assertEqual(load_file(str(self.output))["counter"].tolist(), [5])
        with safe_open(str(self.output), framework="numpy") as handle:
            self.assertEqual(handle.metadata(), {"experiment": "test"})
        self.assertEqual(report["changed_parameters"], 2)
        self.assertAlmostEqual(report["l2_delta"], (0.25 ** 2 + 0.5 ** 2) ** 0.5)
        self.assertEqual(json.loads(Path(str(self.output) + ".manifest.json").read_text()), report)

    def test_hash_mismatch_creates_no_candidate(self):
        self.patch["parent_sha256"] = "0" * 64
        with self.assertRaisesRegex(PatchError, "hash mismatch"):
            self.apply()
        self.assertFalse(self.output.exists())

    def test_overwrite_and_symlink_rejected(self):
        with self.assertRaises(PatchError):
            apply_patch(self.parent, self.parent, self.patch, allowed_tensors=["head.weight"])
        self.output.symlink_to(self.parent)
        with self.assertRaises(PatchError):
            self.apply()
        self.assertEqual(sha256_file(self.parent), self.original_hash)

    def test_bounds_and_whitelist(self):
        self.patch["edits"][0]["indices"] = [0, 4]
        with self.assertRaisesRegex(PatchError, "out of bounds"):
            self.apply()
        self.patch["edits"][0]["tensor"] = "counter"
        with self.assertRaisesRegex(PatchError, "not allowed"):
            self.apply()

    def test_budgets_measure_actual_changes_including_zeroing(self):
        for limits in ({"max_changed": 1}, {"max_abs_delta": 0.1}, {"max_l2_delta": 0.5}):
            with self.subTest(limits=limits), self.assertRaisesRegex(PatchError, "budget"):
                self.apply(**limits)
        self.patch["edits"] = [{"tensor": "head.weight", "indices": [0], "operation": "set", "values": [0]}]
        with self.assertRaisesRegex(PatchError, "budget"):
            self.apply(max_changed=0)
        self.assertEqual(self.apply()["changed_parameters"], 1)

    def test_noop_requires_empty_edits(self):
        self.patch["edits"][0]["values"] = [0, 0]
        with self.assertRaisesRegex(PatchError, "no actual"):
            self.apply()
        self.patch["edits"] = []
        self.assertTrue(self.apply()["no_op"])

    def test_overflow_rejected(self):
        self.patch["edits"][0]["values"] = [1e300, 1e300]
        with self.assertRaisesRegex(PatchError, "overflows"):
            self.apply()

    def test_integer_tensor_rejected_even_if_whitelisted(self):
        self.patch["edits"] = [{"tensor": "counter", "indices": [0], "operation": "set", "values": [6]}]
        with self.assertRaisesRegex(PatchError, "Only floating"):
            apply_patch(self.parent, self.output, self.patch, allowed_tensors=["counter"])

    def test_rounding_cannot_claim_an_edit(self):
        self.patch["edits"][0]["values"] = [1e-20, -1e-20]
        with self.assertRaisesRegex(PatchError, "no actual"):
            self.apply()

    def test_inspection_bounded(self):
        report = inspect_checkpoint(self.parent, ["head.weight"], sample_size=2)
        self.assertEqual(len(report["tensors"]["head.weight"]["samples"]), 2)
        self.assertEqual(report["sha256"], self.original_hash)


if __name__ == "__main__":
    unittest.main()
