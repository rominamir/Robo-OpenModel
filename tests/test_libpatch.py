import unittest
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from libpatch_jobs import SPLITS
from libpatch_review import compare,rank


class LibPatch(unittest.TestCase):
    def test_splits(self):
        ids=sum(SPLITS.values(),[])
        self.assertNotIn(0,ids)
        self.assertEqual(len(ids),len(set(ids)))

    def test_selection(self):
        self.assertIsNone(rank({"first":dict(invalid="bad")}))
        first=dict(wins=3,jitter=.05)
        self.assertEqual(rank(dict(a=first,b=dict(wins=2,jitter=0))),"a")
        self.assertEqual(rank(dict(a=first,b=dict(wins=3,jitter=.01))),"b")
        self.assertEqual(rank(dict(a=first,b=first)),"a")

    def test_matched(self):
        src=[dict(suite="goal",task=1,index=i,seed=i,instruction="test",initial_sha256=str(i),
                  success=False) for i in range(6)]
        candidate=[dict(e,success=True) for e in src]
        self.assertEqual(compare(src,candidate)["p_exact"],.03125)
        self.assertEqual(compare(src,src)["p_exact"],1)
        candidate[1]["initial_sha256"]="different"
        with self.assertRaises(ValueError):
            compare(src,candidate)
        with self.assertRaises(ValueError):
            compare(src[:2]*2,src[:2]*2)
