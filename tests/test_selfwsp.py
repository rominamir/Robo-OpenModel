from pathlib import Path
import sys,unittest,random
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
try:
    import torch
    from selfwsp_editor import patch,restore
    from selfwsp_solver import answer,math_answer
    from selfwsp_search import gains
except ImportError as e:
    raise unittest.SkipTest(str(e))

class SelfWSP(unittest.TestCase):
    def setUp(self):
        self.x={'k':torch.arange(1,10,dtype=torch.bfloat16).reshape(3,3)}
        self.orig={'k':self.x['k'].clone()}
        self.e=dict(tensor='k',layout='rows',start=2,count=2,operation='zero',value=0)

    def test_wrap_and_rollback(self):
        prev,count=patch(self.x,self.orig,[self.e],1)
        self.assertEqual(count,6)
        self.assertEqual(self.x['k'].sum(),15)
        restore(self.x,prev)
        self.assertTrue(torch.equal(self.x['k'],self.orig['k']))

    def test_invalid(self):
        for bad in [dict(value=True),dict(count=4),dict(operation='scale',value=1),
                    dict(operation='scale',count=3,value=2),dict(operation='expression',expression='__import__')]:
            with self.assertRaises(ValueError): patch(self.x,self.orig,[dict(self.e,**bad)],1)
            self.assertTrue(torch.equal(self.x['k'],self.orig['k']))

    def test_projection(self):
        patch(self.x,self.orig,[dict(self.e,layout='columns',start=0,count=1,
                                   operation='project',direction=0,value=1)],1)
        self.assertLess(self.x['k'][:,0].abs().max().item(),.001)

    def test_scoring(self):
        self.assertIsNone(answer('partial 23'))
        self.assertEqual(answer(r'</think>\boxed{1,234}'),'1234')
        self.assertEqual(math_answer(r'</think>\boxed{\frac{1}{2}}'),r'\frac{1}{2}')
        self.assertEqual(gains([dict(correct=True),dict(correct=False)],
                         [dict(correct=False),dict(correct=True)],1),[-1,1])

    def test_fractions(self):
        self.assertIsNone(answer(r'</think>\boxed{1/2}'))
        self.assertIsNone(answer(r'</think>\boxed{\frac{1}{2}}'))
        self.assertIsNone(answer('</think>answer is 1 / 0'))
        self.assertEqual(answer('</think>answer is 6 / 3'),'2')
        self.assertEqual(answer(r'</think>\boxed{\frac{8}{4}}'),'2')
