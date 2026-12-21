"""Program teaching cohorts have disjoint seeds and independent sensor faults."""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

with patch.dict(os.environ), patch.object(sys,'path',[str(Path(__file__).resolve().parents[1]/'scripts'),*sys.path]):
    import pt_sim as pt
    import pt_screen as screen


class ProgramScenes(unittest.TestCase):
    def test_disjoint(self):
        seen=set()
        for key in pt.CASES:
            cohorts=[(pt.seeds(key,'practice'),4),(pt.seeds(key,'test'),6 if key[0]=='d' else 12)]
            if key[0]=='d':
                cohorts.append((screen.seeds(key,'test'),6))
            else:
                with self.assertRaises(ValueError):
                    screen.seeds(key,'test')
            for seeds,size in cohorts:
                self.assertEqual(len(set(seeds)),size)
                self.assertFalse(set(seeds)&seen)
                seen.update(seeds)
        self.assertGreaterEqual(min(seen),5000)

    def test_fault_scope(self):
        before=pt.sim.SENSOR,pt.sim.MOTOR
        for case in pt.CASES:
            with pt.configure(case) as kind:
                actual = pt.sim.SENSOR if kind=='sensor' else pt.sim.MOTOR
                other = pt.sim.MOTOR if kind=='sensor' else pt.sim.SENSOR
                self.assertFalse(any(other))
                if case=='h5':
                    self.assertFalse(any(actual))
                    self.assertEqual(kind,'healthy')
                else:
                    self.assertEqual(pt.np.flatnonzero(actual).tolist(),[int(case.startswith('h'))])
                    self.assertEqual(int(pt.np.sign(actual.sum())),1 if int(case[-1])%2 else -1)
        self.assertIs(pt.sim.SENSOR,before[0])
        self.assertIs(pt.sim.MOTOR,before[1])

    def test_bad_case(self):
        with self.assertRaises(ValueError):
            pt.seeds('unexpected','test')
        with self.assertRaises(ValueError):
            pt.seeds('d1','training')
