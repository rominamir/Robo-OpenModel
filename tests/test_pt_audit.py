"""Regression tests for invalid substitution, stored tensor identity, and pairing."""
import os
import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from tempfile import TemporaryDirectory

with patch.dict(os.environ), patch.object(sys,'path',[str(Path(__file__).resolve().parents[1]/'scripts'),*sys.path]):
    import pt_audit as audit
    from pt_audit import np


class Audit(unittest.TestCase):
    def test_initial_mismatch(self):
        seen={}
        a=np.zeros(5)
        b=np.ones(3)
        audit.bind_initial(seen,'d1',12,a,b)
        audit.bind_initial(seen,'d1',12,a,b)
        for x,y in [(a+1,b),(a,b+1)]:
            with self.assertRaises(ValueError):
                audit.bind_initial(seen,'d1',12,x,y)

    def test_invalid_not_scored(self):
        with TemporaryDirectory() as tmp:
            invalid=dict(program=None,invalid='instruction count')
            self.assertFalse(audit.recompile({},Path(tmp),'d1','a',invalid,{},{}))
            with self.assertRaises(ValueError):
                audit.recompile({},Path(tmp),'d1','a',invalid,{},dict(a={}))
            (Path(tmp)/'d1-a.npz').touch()
            with self.assertRaises(ValueError):
                audit.recompile({},Path(tmp),'d1','a',invalid,{},{})

    def test_reconstruct_before_trusting_hash(self):
        with TemporaryDirectory() as tmp:
            root=Path(tmp)
            path=root/'d1-a.npz'
            base={k:np.zeros(shape,np.float32) for k,shape in
                  dict(W0=(256,5),W1=(256,256),W2=(7,256),b0=(256,),b1=(256,),b2=(7,)).items()}
            ops=[['set','b2[0]',.125]]
            out,metrics=audit.compile_patch(base,ops)
            for actual in (out,base):
                np.savez(path,**actual)
                h=audit.sha(path)
                args=(base,root,'d1','a',dict(program=ops,sha=h,**metrics),
                      dict(a=path.name),dict(a=dict(weights=h)))
                if actual is out:
                    self.assertTrue(audit.recompile(*args))
                else:
                    with self.assertRaises(ValueError):
                        audit.recompile(*args)
