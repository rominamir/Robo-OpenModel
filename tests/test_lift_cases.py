import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
with patch.dict(os.environ):
    from lift_cases import SHIFTS,seeds
    from lift_cases_eval import programs


class LiftCaseTest(unittest.TestCase):
    def test_seeds(self):
        seen=set()
        for case in SHIFTS:
            for evaluation in (True,False):
                seq=seeds(case,evaluation)
                self.assertEqual(len(seq),8)
                self.assertFalse(seen.intersection(seq))
                seen.update(seq)
        self.assertEqual(len(seen),128)
        self.assertEqual(len(set(tuple(v) for v in SHIFTS.values())),8)

    def test_controls_and_invalid(self):
        action={'dx':.03,'dy':-.01,'dz':0.}
        cases={'d1':{'correction':action}}
        output=programs(cases,{'base':{'d1':None}})
        self.assertEqual(output['original']['d1']['dx'],0)
        self.assertEqual(output['analytic']['d1'],action)
        self.assertIsNone(output['base']['d1'])
        for malformed in [{'analytic':{}},{'../../x':{'d1':action}},{'x':{}},
                          {'x':{'t1':action}},{'x':{'d1':dict(action,dz=True)}},
                          {'x':{'d1':dict(action,dx=.051)}}]:
            with self.assertRaises(ValueError):
                programs(cases,malformed)
