import hashlib
import json
import unittest
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1]/'docs'


def load(name):
    return json.loads((DOCS/name).read_text())


class LiftStudy(unittest.TestCase):
    def test_coverage(self):
        for file in ('autonomous-lift-results.json','al-active-results.json','al-simple-results.json'):
            report = load(file)
            episodes = 0
            for case in report['cases'].values():
                scores = case['scores']
                for stage,rows in scores.items():
                    n = 12 if stage=='test' else 4
                    self.assertTrue(all(len(pair)==2 and min(pair)>=0 and max(pair)<=n for pair in rows.values()))
                    episodes += 2*n*len(rows)
                for a,row in case['calls'].items():
                    for stage in ('first','second'):
                        self.assertEqual(a in scores[stage], 'invalid' not in row[stage]['state'])
                    self.assertEqual(a in scores['second'],a in scores['test'])
                    if a in scores['test']:
                        self.assertEqual(row['second']['state']['weights'],case['actors'][a])
            self.assertEqual(episodes,report['episodes'])

    def test_random(self):
        report = load('al-random.json')
        source = DOCS/'autonomous-lift-results.json'
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(),report['design']['source'])
        for case,actors in report['design']['changes'].items():
            self.assertEqual(load(source)['cases'][case]['actors']['astra'],report['simulation']['actors'][case]['astra'])
            for j in range(3):
                delta = actors['shuffle'+str(j)]
                self.assertAlmostEqual(delta['l2'],actors['astra']['l2'],places=6)
                self.assertEqual(delta['changed'],actors['astra']['changed'])
