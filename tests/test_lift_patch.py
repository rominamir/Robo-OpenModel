import sys
from pathlib import Path
import unittest
try:
    import torch
except ImportError:
    raise unittest.SkipTest('requires training environment')
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from lift_patch import fit, bounded, examples
from lift_verify import parse_op
from lift_contrast import convert, minus
from lift_editor import execute


class ClosedForm(unittest.TestCase):
    def test_fit(self):
        torch.manual_seed(31)
        keys=torch.randn(6,11)
        targets=torch.randn(6,9)
        update=fit(keys,targets)
        ridge=.03*keys.square().sum(1).mean()
        optimum=torch.linalg.solve(keys.T@keys+ridge*torch.eye(11),keys.T@targets).T
        torch.testing.assert_close(update,optimum,atol=1e-5,rtol=1e-4)
        u,s,v=torch.linalg.svd(update)
        torch.testing.assert_close(fit(keys,targets,True),s[0]*torch.outer(u[:,0],v[0]),
                                   atol=1e-5,rtol=1e-4)

    def test_bf16_bounds(self):
        x=torch.randn(60,60).bfloat16()
        w,metrics=bounded(x,torch.randn_like(x).float()*50)
        self.assertLessEqual(metrics['l2'],12)
        self.assertLessEqual(metrics['max_abs'],.25)
        self.assertEqual(metrics['changed'],int((w!=x).sum()))

    def test_formula(self):
        prompt='b0_new = b0 + W0 '+('{"source":{"initial_xyz_m":[0.01,0.01,0]},'
                                 '"target":{"initial_xyz_m":[0.02,0,0]}}')
        self.assertEqual(execute(prompt,'source-target'),dict(dx=-.01,dy=.01,dz=0))
        self.assertEqual(execute(prompt,'source-target'),convert(execute(minus(prompt),'target-source')))
        self.assertEqual(parse_op('{"op":"source-target"}'),'source-target')
        for raw in ('[["op","source-target"]]','{"op":"zero","op":"zero"}','{}','{"op":"sum"}'):
            self.assertIsNone(parse_op(raw))

    def test_shuffle(self):
        p={'d1':'1','d2':'2','d3':'3','d4':'4'}
        self.assertEqual([a for _,a in examples(p,p,'shuffled')],['"2"','"1"','"4"','"3"'])
