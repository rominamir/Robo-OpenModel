"""Exercise parser, counterfactual and reporting invariants without loading a checkpoint."""
import importlib.util
from pathlib import Path
import sys
from unittest.mock import patch
import unittest

torch_available=importlib.util.find_spec('torch') and importlib.util.find_spec('safetensors')
if torch_available:
    with patch.object(sys,'path',[str(Path(__file__).resolve().parents[1]/'scripts'),*sys.path]):
        import pt_common as pt
        from pt_fit import divergence, categories
        from pt_report import summarize
        from pt_replay import classify


@unittest.skipUnless(torch_available,'requires torch and safetensors')
class ProgramTests(unittest.TestCase):
    def test_validation(self):
        self.assertEqual(pt.parse('{"ops":[]}'),[])
        self.assertEqual(classify('[]'),'bare empty array')
        for bad in ('[]','{"ops": NaN}', '{"ops":[],"ops":[]}', '{"ops":[[1e999]]}', 'null'):
            self.assertIsNone(pt.parse(bad))
        for value in (True,0.0,2.1,'1'):
            self.assertIsNone(pt.parse(pt.compact(dict.fromkeys(pt.TEACH,value)),True))
        self.assertEqual(pt.parse(pt.compact(dict.fromkeys(pt.TEACH,1)),True),dict.fromkeys(pt.TEACH,1))

    def test_first_divergence_only(self):
        self.assertEqual(divergence([1,3,4],[1,2,9,4]),(1,3,2))
        self.assertIsNone(divergence([2],[2]))

    def test_role_spans(self):
        class Char:
            eos_token_id=0
            def __call__(self,text,**kw):
                self.text=text
                self.input_ids=list(map(ord,text))
                self.offset_mapping=[(i,i+1) for i in range(len(text))]
                return self
        tok=Char()
        ids,roles=categories(tok,[['axpy','b0','W0[:,0]',-.3]])
        self.assertEqual(len(ids),len(roles))
        for word,expected in [('axpy','operation'),('W0[:,0]','tensor'),('-0.3','number')]:
            start=tok.text.index(word)
            self.assertEqual(set(roles[start:start+len(word)]),{expected})
        self.assertEqual(roles[-1],'syntax')

    def test_only_superior_contrasts(self):
        rows=dict(original=dict(outcomes=[0,6]),demo=dict(changed=4,program=[1],outcomes=[6,5]),
                  demo_flip=dict(program=[2],outcomes=[0,3]))
        self.assertIsNone(pt.teacher_example(rows,'demo'))
        rows['demo']['outcomes']=[6,6]
        self.assertEqual(pt.teacher_example(rows,'demo')['negative'],[2])
        rows['demo_flip']['outcomes']=[6,6]
        self.assertIsNone(pt.teacher_example(rows,'demo'))

    def test_mutation(self):
        program=[['scale','W0[:,0]',2],['add','b2[0]',.3]]
        self.assertEqual(pt.flip(program)[1][-1],-.3)
        self.assertEqual(program[1][-1],.3)
        self.assertEqual(pt.flip(program[:1]),[])

    def test_exclude_invalid(self):
        v=summarize(dict(h1=dict(invalid='invalid'),h2=dict(changed=0,outcomes=[3,12])),['h1','h2'])
        self.assertEqual(v,dict(valid=1,changed=0,trials=12,target=3,source=12,balanced=3))
