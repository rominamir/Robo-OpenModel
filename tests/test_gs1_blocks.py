import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from gs1_blocks import index
from gs1_transfer import parse
from gs1_report import compare
import gs1_local_sim as sim


class BlockStudy(unittest.TestCase):
    def test_validity(self):
        self.assertEqual(parse("[0,0.1,0.4,1,1.2,1.5]"),[0,.1,.4,1,1.2,1.5])
        for val in ("NaN","true","1.51","-0.1","null",'"0"'):
            self.assertIsNone(parse("[0,0,0,0,0,"+val+"]"))
        self.assertIsNone(parse("[1,2]"))
        self.assertIsNone(parse("[1,1,1,1,1,1] extra"))

    def test_groups(self):
        for j in range(18):
            for i,kind in enumerate(("self_attn","mlp")):
                self.assertEqual(index(f"model.layers.{j}.{kind}.x"),2*(j//6)+i)
        self.assertIsNone(index("model.time_mlp_in"))
        with self.assertRaises(ValueError):
            index("model.unknown")

    def test_panel(self):
        episodes = [dict(tier=t,episode_id=f"{t}:{i}:{noise}")
                    for t in ("new","a","anchor") for i in range(9) for noise in (0,1)]
        with patch.object(sim,"old",[f"{t}:0:0" for t in ("new","a","anchor")]), patch.object(sim,"PLAN") as plan:
            plan.read_text.return_value = json.dumps(dict(episodes=episodes))
            ids = sim.panel("dev")+sim.panel("probe")
            self.assertEqual(len(ids),24)
            self.assertEqual(len({k[:-2] for k in ids}),24)
            self.assertFalse(any(k.endswith(":0:0") for k in ids))

    def test_paired(self):
        zero = {i:dict(strict=0) for i in range(6)}
        one = {i:dict(strict=1) for i in reversed(range(6))}
        self.assertEqual(compare(zero,zero)["exact_p"],1)
        self.assertEqual(compare(one,zero),dict(wins=6,losses=0,ties=0,exact_p=.03125))
        with self.assertRaises(ValueError):
            compare(one,{})
