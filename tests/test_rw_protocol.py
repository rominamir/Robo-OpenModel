from pathlib import Path
import sys
import unittest
import json

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import rw_protocol as rp


class Protocol(unittest.TestCase):
    def test_permutations_and_sign(self):
        self.assertEqual(len(set(rp.ORDERS)),12)
        p = 'b0_new = b0 + W0. Maximize target. Supply only ' + json.dumps(
            dict(source=dict(initial_xyz_m=[.02,-.02,0]),target=dict(initial_xyz_m=[0,0,.02])))
        for i in range(12):
            self.assertIn('b0 - W0' if i%2 else 'b0 + W0',rp.question(p,i))
            for f in rp.LEVELS:
                self.assertEqual(rp.action(p,i,rp.letter(i,f)),dict(dx=.02*f,dy=-.02*f,dz=-.02*f))
            self.assertIsNone(rp.action(p,i,None))

    def test_strict_author(self):
        for v in [False,.24,1.51,float('nan'),float('inf'),'1']:
            self.assertIsNone(rp.parse(json.dumps(dict.fromkeys(rp.KEYS,v)),True))
        self.assertIsNone(rp.parse('{"d5":1,"d5":1,"d6":1,"d7":1,"d8":1}',True))
        self.assertIsNone(rp.parse('AB',False))
        self.assertEqual(rp.parse(' A\n',False),'A')
        self.assertEqual(rp.parse(json.dumps(dict.fromkeys(rp.KEYS,1)),True),dict.fromkeys(rp.KEYS,1))

    def test_training_only_and_strict_superiority(self):
        r = dict(split='dev',n=8,arms={a:{k:dict(source=8,target=8 if a=='half' else 1)
              for k in rp.KEYS} for a in ('analytic','original','half','reverse','random_robot')})
        self.assertEqual(len(rp.evidence(r)),4)
        with self.assertRaises(ValueError):
            rp.evidence(dict(r,split='transfer'))
        r['arms']['original']['d5']['target'] = 8
        with self.assertRaises(ValueError):
            rp.evidence(r)

    def test_screen(self):
        parent = dict(source=20,target=15,valid=4,abstain=True)
        child = dict(parent,target=16)
        self.assertTrue(rp.decision(child,parent))
        for kwargs in [dict(source=19),dict(valid=3),dict(abstain=False),dict(target=15)]:
            self.assertFalse(rp.decision(dict(child,**kwargs),parent))
