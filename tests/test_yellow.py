import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from yellow_jobs import PANELS
from yellow_review import paired
from yellow_editors import parse


def panel(success,jitter):
    return dict(jitter=jitter,episodes=[
        dict(success=bool(w),hold_steps=30 if w else 29,seed=i,shadow=False,
             xy=[0.,0.],image_sha256=str(i)) for i,w in enumerate(success)])


class YellowTests(unittest.TestCase):
    def test_no_overlap(self):
        seeds = sum(PANELS.values(),[])
        self.assertEqual(len(seeds),len(set(seeds)))
        self.assertEqual(len(PANELS["eval"]),30)
        self.assertNotIn(101,seeds)

    def test_acceptance(self):
        source=panel([1,0,0],1.)
        self.assertTrue(paired(source,panel([1,1,0],.9))["confirmed"])
        for x in (panel([1,0,0],.1),panel([0,1,1],.9),panel([1,1,1],1.)):
            self.assertFalse(paired(source,x)["confirmed"])
        row = panel([1,1,0],.8)
        row["episodes"][0]["shadow"]=True
        with self.assertRaises(ValueError):
            paired(source,row)
        with self.assertRaises(ValueError):
            paired(source,panel([1,1],.7))

    def test_output(self):
        self.assertEqual(parse("```python\nW['x'] += 1\n```"),"W['x'] += 1")
        self.assertIsNone(parse(" "))
        self.assertIsNone(parse("<think>"))
