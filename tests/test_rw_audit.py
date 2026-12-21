import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
with patch.dict(os.environ):
    import rw_audit as audit
    from rw_audit import np


class EvidenceTest(unittest.TestCase):
    def test_healthy_repetition_ok_but_not_shift_or_seed_reuse(self):
        audit.separation()
        with patch.dict(audit.PANELS['gate'], g1=audit.PANELS['train']['d5']):
            with self.assertRaises(ValueError):
                audit.separation()
        with patch.object(audit, 'seeds', return_value=list(range(8))):
            with self.assertRaises(ValueError):
                audit.separation()

    def test_trajectory_binds_actions_success_and_seed(self):
        weights = {}
        for i, (m, n) in enumerate(((3, 5), (3, 3), (7, 3))):
            weights[f'W{i}'] = np.zeros((m, n))
            weights[f'b{i}'] = np.zeros(m)
        ids = list(range(8))
        row = dict(initial=np.zeros((8, 32)), x=np.zeros((8, 100, 5)),
                   actions=np.zeros((8, 100, 7)), z=np.full((8, 100), .84),
                   success=np.zeros(8, dtype=bool), seeds=np.array(ids))
        row['x'][:, 40:, 3] = 1
        row['x'][:, 60:, 4] = 1
        audit.trajectory(row, weights, ids)
        for key in row:
            with self.subTest(field=key):
                corrupted = {k: v.copy() for k, v in row.items()}
                if key == 'initial':
                    corrupted[key][0, 0] = np.nan
                elif key == 'x':
                    corrupted[key][0, 0, 3] = 1
                elif key == 'z':
                    corrupted[key][0, -1] = .85
                else:
                    corrupted[key].flat[0] = 1
                with self.assertRaises(ValueError):
                    audit.trajectory(corrupted, weights, ids)


if __name__ == '__main__':
    unittest.main()
