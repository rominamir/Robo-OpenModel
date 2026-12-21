import unittest
import numpy as np
from scripts.simrepair_edit import parse, patch


class TestLiftBias(unittest.TestCase):
    def test_action(self):
        for s in ['{"dx":0,"dy":0,"dz":true}', '{"dx":0,"dx":0,"dy":0,"dz":0}',
                  '{"dx":0.051,"dy":0,"dz":0}', '{"dx":0,"dy":NaN,"dz":0}']:
            self.assertIsNone(parse(s))

    def test_exact_affine_change(self):
        rng=np.random.default_rng(22)
        original=dict(W0=rng.normal(size=(256,5)),b0=rng.normal(size=256))
        bias=original['b0'].copy()
        action=dict(dx=-.02,dy=.009,dz=0)
        changed=patch(original,action)
        np.testing.assert_array_equal(original['b0'],bias)
        x=rng.normal(size=5)
        np.testing.assert_allclose(changed['W0']@x+changed['b0'],
            original['W0']@(x+[-.4,.18,0,0,0])+bias)
