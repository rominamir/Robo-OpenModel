"""Published aggregate consistency, independent from raw trajectory audit."""
from pathlib import Path
import json
import unittest


class Published(unittest.TestCase):
    def test_receipts(self):
        docs = Path(__file__).resolve().parents[1]/'docs'
        lift = json.loads((docs/'rw-results.json').read_text())
        cross = json.loads((docs/'rw-transfer-results.json').read_text())
        self.assertEqual(lift['freeze'],cross['freeze'])
        self.assertEqual(lift['transfer_audit'],cross['audit'])
        self.assertEqual(lift['patches']['noise']['step'],lift['patches']['self']['step'])
        for arm,item in lift['patches'].items():
            self.assertEqual(item['sha256'],cross['decisions'][arm]['patch'])
        for panel in ('gate','probe'):
            table = lift[panel]['table']
            self.assertEqual(lift[panel]['episodes'],16*sum(x['valid'] for x in table.values()))
            for row in table.values():
                pairs = list(row['shifted_pairs'].values())
                self.assertEqual(len(pairs),3)
                self.assertEqual([sum(x) for x in zip(*pairs)],[row['target'],row['source']])
                self.assertEqual(sum(map(min,pairs)),row['sum_case_minima'])
        self.assertEqual(cross['episodes'],6*len(set(cross['representatives'].values())))
        for name,rep in cross['representatives'].items():
            self.assertEqual(cross['scores'][name],cross['scores'][rep])
