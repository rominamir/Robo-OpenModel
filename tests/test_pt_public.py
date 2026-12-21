import json
import unittest
from pathlib import Path


class Receipt(unittest.TestCase):
    def test_counts_and_exclusions(self):
        root=Path(__file__).resolve().parents[1]/'docs'
        study=json.loads((root/'program-results.json').read_text())
        replay=json.loads((root/'program-replay.json').read_text())
        self.assertEqual(replay['freeze'],study['freeze'])
        audit=study['audit']
        self.assertEqual(sum(v['episodes'] for v in audit['batches'].values()),audit['episodes'])
        for panel,summary in study['summary'].items():
            count=0
            for arm,scores in summary.items():
                rows=study['results'][panel]
                valid=[r[arm] for k,r in rows.items() if k!='h5' and 'outcomes' in r[arm]]
                s=scores.get('faults',scores)
                self.assertEqual(s['valid'],len(valid))
                self.assertEqual(s['target'],sum(x['outcomes'][0] for x in valid))
                self.assertEqual(s['source'],sum(x['outcomes'][1] for x in valid))
                count+=2*s['trials']
                if panel=='transfer' and 'outcomes' in rows['h5'][arm]:
                    count+=24
            self.assertEqual(count,audit['batches'][panel]['episodes'])
        self.assertEqual(study['patches']['noise']['step'],study['patches']['teacher']['step'])
