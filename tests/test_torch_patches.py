import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch as mock_patch

from wsp.patches import PatchError, sha256_file
from wsp.torch_patches import apply_patch, inspect_checkpoint


@unittest.skipUnless(importlib.util.find_spec('torch') and importlib.util.find_spec('safetensors'),
                     'optional torch and safetensors are required')
class TypedCheckpointTests(unittest.TestCase):
    def setUp(self):
        import torch
        from safetensors.torch import save_file
        self.torch = torch
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.parent = self.root / 'parent.safetensors'
        self.output = self.root / 'output.safetensors'
        self.original = {'bf': torch.tensor([[1., 2.], [3., 4.]], dtype=torch.bfloat16),
                         'fp': torch.tensor([1., -0., 2.], dtype=torch.float32),
                         'count': torch.tensor([7], dtype=torch.int64)}
        save_file(self.original, self.parent, metadata={'origin': 'immutable'})
        self.digest = sha256_file(self.parent)
        self.patch = {'parent_sha256': self.digest, 'hypothesis': 'Correct a bounded output offset',
                      'edits': [{'tensor': 'bf', 'indices': [0], 'operation': 'add', 'values': [.01]}]}

    def apply(self, **kw):
        return apply_patch(self.parent, self.output, self.patch, allowed_tensors=['bf', 'fp'], **kw)

    def test_rounded_delta_dtype_shape_metadata_and_unchanged_bytes(self):
        from safetensors import safe_open
        from safetensors.torch import load_file
        report = self.apply()
        self.assertEqual(report['max_abs_delta'], .0078125)
        self.assertEqual(report['l2_delta'], .0078125)
        self.assertEqual(report['changed_parameters'], 1)
        loaded = load_file(self.output)
        for name in self.original:
            self.assertEqual(loaded[name].shape, self.original[name].shape)
            self.assertEqual(loaded[name].dtype, self.original[name].dtype)
        for name in ['fp', 'count']:
            self.assertTrue(self.torch.equal(loaded[name].view(self.torch.uint8), self.original[name].view(self.torch.uint8)))
        self.assertTrue(self.torch.equal(loaded['bf'].flatten()[1:], self.original['bf'].flatten()[1:]))
        self.assertEqual(sha256_file(self.parent), self.digest)
        with safe_open(self.output, framework='pt') as h:
            self.assertEqual(h.metadata(), {'origin': 'immutable'})
        self.assertEqual(json.loads(Path(str(self.output)+'.manifest.json').read_text()), report)

    def test_rounding_up_exceeds_budget(self):
        self.patch['edits'][0]['values'] = [.004]
        with self.assertRaisesRegex(PatchError, 'budget'):
            self.apply(max_abs_delta=.005)
        self.assertFalse(self.output.exists())

    def test_rounding_to_zero_is_not_an_edit(self):
        self.patch['edits'][0]['values'] = [.001]
        with self.assertRaisesRegex(PatchError, 'no actual'):
            self.apply()

    def test_set_zero_counts_and_scale_fp32(self):
        self.patch['edits'] = [dict(tensor='bf', indices=[0], operation='set', values=[0]),
                               dict(tensor='fp', indices=[2], operation='scale', values=[.75])]
        for kw in [{'max_changed': 1}, {'max_abs_delta': .75}, {'max_l2_delta': 1.}]:
            with self.subTest(kw=kw), self.assertRaisesRegex(PatchError, 'budget'):
                self.apply(**kw)
        r = self.apply()
        self.assertEqual(r['changed_parameters'], 2)
        self.assertAlmostEqual(r['l2_delta'], 1.25**.5)

    def test_identity_preserves_every_tensor(self):
        from safetensors.torch import load_file
        self.patch['edits'] = []
        self.assertTrue(self.apply()['no_op'])
        for k, v in load_file(self.output).items():
            self.assertTrue(self.torch.equal(v.view(self.torch.uint8), self.original[k].view(self.torch.uint8)))

    def test_overflow_and_nonfinite_parent_rejected(self):
        self.patch['edits'][0]['values'] = [1e300]
        with self.assertRaisesRegex(PatchError, 'overflows'):
            self.apply()
        from safetensors.torch import save_file
        save_file({'bf': self.torch.tensor([float('nan')], dtype=self.torch.bfloat16)}, self.parent)
        self.patch['parent_sha256'] = sha256_file(self.parent)
        with self.assertRaisesRegex(PatchError, 'Non-finite parent'):
            self.apply()

    def test_invalid_hash_bounds_allowlist_integer(self):
        self.patch['parent_sha256'] = '0'*64
        with self.assertRaisesRegex(PatchError, 'hash mismatch'): self.apply()
        self.patch['parent_sha256'] = self.digest
        self.patch['edits'][0]['indices'] = [4]
        with self.assertRaisesRegex(PatchError, 'out of bounds'): self.apply()
        self.patch['edits'][0].update(tensor='count', indices=[0])
        with self.assertRaisesRegex(PatchError, 'not allowed'): self.apply()
        with self.assertRaisesRegex(PatchError, 'Only BF16'):
            apply_patch(self.parent,self.output,self.patch,allowed_tensors=['count'])

    def test_duplicate_indices_and_nonfinite_limits(self):
        self.patch['edits'][0].update(indices=[0,0],values=[1,1])
        with self.assertRaisesRegex(PatchError, 'Repeated'): self.apply()
        self.patch['edits'] = []
        for kw in [{'max_abs_delta': float('nan')}, {'max_l2_delta': float('inf')}, {'max_changed': True}]:
            with self.subTest(kw=kw), self.assertRaises(PatchError): self.apply(**kw)

    def test_output_parent_and_symlink_protected(self):
        with self.assertRaises(PatchError):
            apply_patch(self.parent,self.parent,self.patch,allowed_tensors=['bf'])
        self.output.symlink_to(self.parent)
        with self.assertRaises(PatchError): self.apply()
        self.assertEqual(sha256_file(self.parent),self.digest)

    def test_manifest_publication_failure_rolls_back_candidate(self):
        from wsp.patches import _publish_exclusive
        calls = []
        def publish(src,dst):
            calls.append(dst)
            if len(calls)==2: raise OSError('simulated competing manifest writer')
            _publish_exclusive(src,dst)
        with mock_patch('wsp.torch_patches._publish_exclusive',side_effect=publish):
            with self.assertRaises(OSError): self.apply()
        self.assertFalse(self.output.exists())
        self.assertEqual(list(self.root.glob('.wsp-*')),[])

    def test_parent_change_before_publication_rejected(self):
        with mock_patch('wsp.torch_patches.sha256_file',side_effect=[self.digest,self.digest,'a'*64,'b'*64]):
            with self.assertRaisesRegex(PatchError,'changed during serialization'): self.apply()
        self.assertFalse(self.output.exists())

    def test_inspection_is_bounded_and_reports_bf16(self):
        r=inspect_checkpoint(self.parent,['bf'],sample_size=2)
        self.assertEqual(r['tensors']['bf']['stored_dtype'],'BF16')
        self.assertEqual(len(r['tensors']['bf']['samples']),2)
        self.assertEqual(r['tensors']['bf']['shape'],[2,2])
        with self.assertRaises(PatchError): inspect_checkpoint(self.parent,sample_size=257)
        with self.assertRaises(PatchError): inspect_checkpoint(self.parent,['absent'])
