import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from so101_report import parse_log, scene, SEEDS


class SmolTransfer(unittest.TestCase):
    def test_sampling(self):
        self.assertEqual(len({str(scene(seed)) for seed in SEEDS}),6)
        for seed in SEEDS:
            self.assertEqual(scene(seed),scene(seed))
            for xy,nominal in zip(scene(seed),((.35,.2),(.1,.35))):
                for x,y in zip(xy,nominal):
                    self.assertLessEqual(abs(x-y),.025)
        with self.assertRaises(ValueError):
            scene(0)

    def test_audit(self):
        box,tray = scene(3)
        rows = [dict(arm="source",before="original",after="original",seed=3),
                dict(seed=3,start=box+[.03],tray=tray+[.01])]
        rows.extend(dict(step=k) for k in range(0,750,50))
        rows.append(dict(steps=750,seed=3,success=False,terminal_supported_steps=29,hold_steps=30))
        with tempfile.TemporaryDirectory() as d:
            path = Path(d)/"test.log"
            def run():
                path.write_text("\n".join(map(json.dumps,rows)))
                return parse_log(path,"source",3)
            self.assertFalse(run()["result"]["success"])
            rows[-1]["success"] = True
            with self.assertRaises(ValueError):
                run()
            rows[-1]["terminal_supported_steps"] = 30
            self.assertTrue(run()["result"]["success"])
            rows[1]["start"][0] += .01
            with self.assertRaises(ValueError):
                run()
