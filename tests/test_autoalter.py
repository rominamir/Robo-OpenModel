import importlib.util
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
if importlib.util.find_spec('numpy'):
    import types
    import numpy as np
    # Parser and tensor tests only. Native ALTER loading/saving is tested on the server.
    lora = types.ModuleType("wsp_cl.lora")
    lora.load_adapter = lora.save_adapter = None
    missing = {} if (Path(__file__).resolve().parents[1]/'external/ALTER/wsp_cl/lora.py').is_file() else {"wsp_cl.lora":lora}
    with patch.dict(os.environ),patch.dict(sys.modules,missing),patch.object(sys,"path",sys.path.copy()):
        import autoalter as a
        import autoalter_required as r


@unittest.skipUnless(importlib.util.find_spec('numpy'),'needs numpy')
class AutoAlter(unittest.TestCase):
    def test_parser(self):
        for bad in ('{}','["x"]','[[0,1,"A",-2,1]]','[[0,130,"B",-1,1]]',
                    '[[0,3,"A",-1,1],[3,4,"B",0,0]]','[[0,0,"A",true,1]]',
                    '[[0,1,"A",0,NaN]]','[[0,0,"A",-1,2]]','[[1,0,"B",0,0]]'):
            self.assertIsNone(a.parse(bad))
        self.assertEqual(a.parse('[]'),[])
        self.assertEqual(a.parse('[[0,129,"A",31,0]]'),[[0,129,'A',31,0]])

    def test_disjoint(self):
        self.assertFalse(set(a.IDS['dev']) & set(a.IDS['probe']))

    def test_channel_and_random(self):
        factors={k:(np.ones((32,3)),np.ones((2,32)),1) for k in ('p','q')}
        written={}
        def save(x,*_):
            written.update({k:(u,v,1) for k,(u,v) in x.items()})
        with patch.object(a,'save_adapter',save), patch.object(a,'load_adapter',return_value=(None,written)),patch.object(a,'digest',return_value='mock'):
            program=[[0,0,'A',2,1.5],[1,1,'B',5,.25]]
            result=a.compile_arm(factors,program,Path('example'))
            self.assertEqual(result['changed'],5)
            self.assertTrue((written['p'][0][2]==1.5).all())
            self.assertTrue((written['q'][1][:,5]==.25).all())
            self.assertTrue((factors['p'][0]==1).all())
            self.assertEqual(a.compile_arm(factors,program,Path('example'),True),result)

    def test_mandatory(self):
        for raw in ('{"first_op":[0,0,"A",1,1.00000001],"additional":[]}','[]','{}','{"first_op":[0,0,"A",1,1],"additional":[]}',
                    '{"first_op":[0,1,"A",0,0],"first_op":[],"additional":[]}',
                    '{"first_op":[0,0,"B",3,0],"additional":[[0,0,"A",1,0]]}',
                    '{"first_op":[0,0,"B",0,0],"additional":0}'):
            self.assertIsNone(r.mandatory(raw))
        self.assertEqual(r.mandatory('{"first_op":[0,0,"A",1,0.5],"additional":[]}'),[[0,0,'A',1,.5]])

    def test_threshold_and_instruction(self):
        self.assertIsNone(r.mandatory('{"first_op":[1,1,"B",-1,1.0000001],"additional":[]}'))
        txt=r.instruction({'model.example':(np.ones((32,32)),np.ones((32,32)),1)})
        self.assertIn('first_op',txt)
        self.assertIn('nonzero',txt)
        self.assertNotIn('Empty array keeps',txt)
