from pathlib import Path
import hashlib
import json
import unittest


class Localization(unittest.TestCase):
    def setUp(self):
        self.docs = Path(__file__).resolve().parents[1]/'docs'
        self.r = json.loads((self.docs/'causal-results.json').read_text())

    def test_hashes(self):
        for name,h in self.r['design']['code'].items():
            self.assertEqual(hashlib.sha256((self.docs.parent/'scripts'/(name+'.py')).read_bytes()).hexdigest(),h)
        self.assertEqual(self.r['protocol']['reference'],
                         hashlib.sha256((self.docs/'autonomous-lift-results.json').read_bytes()).hexdigest())

    def test_pairing(self):
        n = 0
        used = set()
        for stage,panel in self.r['evidence'].items():
            for k,data in panel['cases'].items():
                seeds=panel['lock']['seeds'][k]
                self.assertEqual(seeds,self.r['protocol']['practice' if stage=='prepare' else 'test'][k])
                if stage!='models':
                    self.assertFalse(set(seeds)&used)
                    used.update(seeds)
                for row in data['rows'].values():
                    for role in ('target','source'):
                        self.assertEqual(len(row[role]),len(seeds))
                        self.assertLessEqual(set(row[role]),{0,1})
                        n+=len(seeds)
                if stage=='factorial':
                    for role in ('source','target'):
                        a,b,c,d=[sum(data['rows'][m][role]) for m in ('none','matrix','bias','both')]
                        self.assertEqual(d-b-c+a,data['effects'][role]['interaction_count'])
        self.assertEqual(n,self.r['episodes'])

    def test_count_unique_actors(self):
        for arm,result in self.r['results'].items():
            for case in ('sensor','motor'):
                for mode,row in result[case].items():
                    if 'invalid' in row:
                        self.assertNotIn('successes',row)
                        continue
                    actual=self.r['evidence']['models']['cases'][case]['rows'][row['representative']]
                    self.assertEqual(actual['weights'],row['weights'])
                    for role in ('target','source'):
                        self.assertEqual(row['successes'][role],sum(actual[role]))
