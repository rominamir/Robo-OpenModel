import unittest
import numpy as np
from scripts.alter_hotswap import diff, verdict

class TestActionParity(unittest.TestCase):
    def test_adapter_checks(self):
        x=np.ones((64,50,7),np.float32)
        r=x/2
        base=x*0
        comparisons={'H_X vs C_X':diff(x,x),'H_R vs C_R':diff(r,r),
                     'H_0 vs C_0':diff(base,base),'H_null vs C_0':diff(base,base),
                     'C_X vs C_R':diff(x,r),'C_X vs C_0':diff(x,base)}
        self.assertEqual(verdict(comparisons)['verdict'],'PASS')
        for name,values in comparisons.items():
            broken={**comparisons,name:diff(x,r) if name.startswith('H') else diff(x,x)}
            self.assertEqual(verdict(broken)['verdict'],'FAIL')
        with self.assertRaises(ValueError):verdict({})
    def test_corrupt_action_chunks(self):
        x=np.ones((64,50,7),np.float32)
        for other in (x[:1],x*np.nan,x.astype(float)):
            with self.assertRaises(ValueError):diff(x,other)

class TestEditorProgram(unittest.TestCase):
    def test_reject_ambiguous_or_invalid_multipliers(self):
        from scripts.alter_editor_pilot import parse
        valid='{"attention":0.3,"time":0.2,"feedforward":0.8}'
        self.assertEqual(parse(valid)['attention'],0.3)
        for raw in [valid.replace('0.3','0.3,"attention":0.9'),valid.replace('0.3','true'),
                    valid.replace('0.3','NaN'),valid.replace('0.3','-0.1'),valid.replace('0.3','1.01'),'[]','{}']:
            with self.assertRaises(ValueError):parse(raw)
