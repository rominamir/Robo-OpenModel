import json
from pathlib import Path
import tempfile
import unittest
from wsp.paper_selection import schedule, select, paired


class PaperSelection(unittest.TestCase):
    def test_schedule(self):
        self.assertEqual(schedule('math')['stages']['continued4']['parents'],6)
        self.assertEqual(schedule('gsm8k')['stages']['shuffled']['budgets'],[4,6,12])
        self.assertEqual(schedule('gsm8k')['stages']['continued8']['runs'],12)
        self.assertEqual(schedule('math')['stages']['continued12']['runs'],12)

    def test_paired(self):
        result=paired([[0,0],[0,0]],[[1,1],[1,1]],3)
        self.assertEqual(result['n'],2)
        self.assertEqual(result['simultaneous_interval'],[1,1])
        for a in ([[1]],[[2,1]],[[0],[1]]):
            with self.assertRaises(ValueError):
                paired(a,[[1,0]],3)

    def test_validation_only(self):
        with tempfile.TemporaryDirectory() as t:
            d=Path(t)
            (d/'plan.json').write_text(json.dumps(dict(seed=1,validation=1,budgets=[1,1])))
            (d/'baseline.json').write_text('[{"correct":false}]')
            (d/'self-0-validation.json').write_text('[{"correct":false}]')
            (d/'self-1-validation.json').write_text('[{"correct":true}]')
            (d/'summary.json').write_text(json.dumps(dict(self=[
                dict(gain=0,changed=[]),dict(gain=1,changed=['a'])])))
            with self.assertRaises(ValueError): select([d])
            (d/'self-1.safetensors').write_bytes(b'test')
            self.assertEqual(select([d])[0]['round'],1)
            with self.assertRaises(ValueError): select([d,d])

    def test_stage_lock(self):
        import sys
        sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
        import paper_rounds as runner
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder)/'runs'
            def fake(cmd, **kwargs):
                d=Path(cmd[2])
                d.mkdir()
                cfg=schedule('gsm8k')['stages']['ordered']
                runner.save(d/'plan.json',dict(dataset='gsm8k',interface='ordered',frozen_author=False,
                    start_sha256=None,limit=32768,seed=int(d.name.split('-')[1]),**cfg))
                score=[dict(correct=False)]*512
                runner.save(d/'baseline.json',score)
                for i in range(4):
                    runner.save(d/f'self-{i}-validation.json',score)
                runner.save(d/'summary.json',dict(self=[dict(changed=[],gain=0)]*4))
            with patch.object(runner.subprocess,'run',side_effect=fake):
                runner.launch(root,'gsm8k','ordered',8,None,False)
            lock=root/'self.lock.json'
            data=runner.verified(lock)
            self.assertEqual(len(data['spot_checks']),6)
            self.assertEqual(data['selected'],[])
            data['selected'].append({'path':'wrong'})
            lock.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                runner.verified(lock)
