import sys
import unittest
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from operator_panel import response, validate, CONTROL
from operator_study import parse


class OperatorStudy(unittest.TestCase):
    def test_response(self):
        rng=np.random.default_rng(4)
        a,b,x=rng.normal(size=(3,5)),rng.normal(size=(2,3)),rng.normal(size=(5,11))
        self.assertAlmostEqual(response(a,b,x@x.T/11),np.sum((b@a@x)**2)/11)

    def test_reject(self):
        validate(CONTROL)
        for change in [dict(attention='run'),dict(extra='remove'),dict(time=True)]:
            with self.assertRaises(ValueError):
                validate(dict(CONTROL,**change))
        self.assertIsNone(parse('{"time":"balance","time":"spatial","attention":"keep","feedforward":"keep"}',False))
