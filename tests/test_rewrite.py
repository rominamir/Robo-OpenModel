import sys
from pathlib import Path
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from rewrite_cases import eligible, TASKS, NEW, SPLITS, split
from rewrite_io import question


def sample(outcomes,jitter=.1):
    return dict(episodes=[dict(suite="libero_goal",task=1,seed=i,index=i,
        instruction="test",initial_sha256=str(i),success=v,steps=100,jitter=jitter,
        min_aperture_m=0,travel_m=0,grip_switches=1,close_fraction=.4)
        for i,v in enumerate(outcomes)],jitter=jitter,wins=sum(outcomes))


class RewriteChecks(unittest.TestCase):
    def test_acceptance(self):
        original=sample([1,0,0])
        self.assertFalse(eligible(original,sample([0,1,1])))
        self.assertFalse(eligible(original,sample([1,0,0],.099)))
        self.assertTrue(eligible(original,sample([1,0,0],.094)))
        self.assertTrue(eligible(original,sample([1,1,0])))
        self.assertFalse(eligible(sample([0]),sample([0],.01)))

    def test_disjoint(self):
        self.assertFalse(set(TASKS)&set(NEW))
        self.assertFalse(set(SPLITS["observe"])&set(SPLITS["score"]))

    def test_model_specific_shape(self):
        row=split(sample([1,0]),"goal")
        self.assertIn("[480,32]",question(row,"hf"))
        self.assertIn("[720,32]",question(row,"lerobot"))
        row["episodes"][0]["instruction"]="another task"
        with self.assertRaises(ValueError):
            question(row,"hf")
