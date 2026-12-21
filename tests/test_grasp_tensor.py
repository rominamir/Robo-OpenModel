import importlib.util
import json
import unittest
from scripts.grasp_tensor import apply

if importlib.util.find_spec("torch"):
    import torch


@unittest.skipUnless(importlib.util.find_spec("torch"), "needs torch")
class GraspTensor(unittest.TestCase):
    def setUp(self):
        self.net = torch.nn.Linear(8,3)
        with torch.no_grad():
            self.net.weight.fill_(2.)
            self.net.bias.fill_(1.)

    def test_slice(self):
        info = apply(self.net, "W['weight'][:,6:] = 0\nW['bias'][-1] *= 0.5")
        self.assertEqual(info["changed"],7)
        self.assertTrue(torch.all(self.net.weight[:,:6]==2))
        self.assertTrue(torch.all(self.net.weight[:,6:]==0))
        self.assertTrue(self.net.weight.requires_grad)
        self.assertEqual(len(info["tensors"]["bias"]["after"]),64)
        json.dumps(info,allow_nan=False)

    def test_rank_one_and_snapshot(self):
        code = """
x = W['weight']
W['weight'] += outer(x.mean(1), x.mean(dim=0))
W['bias'] = x.T.mean(0)
"""
        apply(self.net,code)
        self.assertTrue(torch.all(self.net.weight==6))
        self.assertTrue(torch.all(self.net.bias==2))

    def test_bad_edits_are_atomic(self):
        for rhs in ["W['bias'] += W['weight']", "W['bias'] /= 0", "import os",
                    "a = print(0)", "W['hidden'] = 1", "W['weight'] *= 0.5",
                    "W['bias'] = 1e400", "W['bias'][False] = 0", "W['bias'].zero_()",
                    "W['bias'][:] = W['weight'].__class__", "W['bias'][:0] = 3",
                    "for i in range(10): pass", "a=3\n"*33]:
            with self.subTest(rhs):
                with self.assertRaises(ValueError):
                    apply(self.net, "W['weight'] *= 2\n"+rhs)
                self.assertTrue(torch.all(self.net.weight==2))
                self.assertTrue(torch.all(self.net.bias==1))

    def test_cost_limit(self):
        net = torch.nn.Linear(4096,1)
        with self.assertRaises(ValueError):
            apply(net, "v=W['weight'][0]\na=outer(v,v)\nW['bias']=0")

    def test_bf16(self):
        self.net.bfloat16()
        self.assertEqual(apply(self.net, "W['weight'] *= 0.5")["changed"],24)
        with self.assertRaises(ValueError):
            apply(self.net,"W['weight'] += 1e-10")
