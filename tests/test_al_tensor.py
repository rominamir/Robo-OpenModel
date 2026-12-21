import sys
from pathlib import Path
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from al_tensor import compile_patch, inspect, randomize, parse


class Programs(unittest.TestCase):
    def setUp(self):
        self.weights = dict(W0=np.array([[.25,.5],[0.,-.25]],dtype='float32'),
                            b0=np.zeros(2,dtype='float32'))

    def test_ops(self):
        w,stats = compile_patch(self.weights,[['axpy','b0','W0[:,1]',-1],
             ['scale','W0[0,:]',2],['set','W0[0,1]',.25],['add','b0[1]',-.25]])
        self.assertEqual(inspect(w,['b0','W0[0,:]']),{'b0':[-.5,0.],'W0[0,:]':[.5,.25]})
        self.assertEqual(stats['changed'],3)
        self.assertEqual(self.weights['b0'].sum(),0)
        self.assertEqual(randomize(self.weights,w,33)[1]['l2'],stats['l2'])

    def test_reject(self):
        for name in ('b0[-1]','W0[1]','W0[2,1]','b0.__class__','b0[0:3]',False):
            with self.assertRaises(ValueError):
                inspect(self.weights,[name])
        for op in [['axpy','W0','b0',.2],['add','b0',True],['set','b0',float('nan')],
                   ['scale','b0',11],['call','W0',1],['add','b0',3]]:
            with self.assertRaises(ValueError):
                compile_patch(self.weights,[op])
        self.assertIsNone(parse('import os',False))
        self.assertIsNone(parse("[1e999]",False))
        self.assertIsNone(parse("[NaN]",False))
        self.assertEqual(compile_patch(self.weights,[])[1]['changed'],0)
