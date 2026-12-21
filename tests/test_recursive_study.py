import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
import recursive_study as study
from recursive_inference import parse

class Recursion(unittest.TestCase):
    def test_schema(self):
        for text in ['{"layer":15,"scale":1.75,"scale":0.25}', '{"layer":15,"scale":true}',
                     '{"layer":31,"scale":2}', '{"layer":5,"scale":0.25}']:
            self.assertIsNone(parse(text,True))
        self.assertEqual(23,parse('{"layer":23,"scale":0.25}',True)['layer'])
        program=dict(attention=1,time=.7,feedforward=.6,guard=0,tier_a=.1,ridge=.001)
        self.assertEqual(program,parse(json.dumps(program),False))
        for value in [True,-1,0,float('nan'),float('inf')]:
            self.assertIsNone(parse(json.dumps(dict(program,ridge=value)),False))

    def test_paired_gate(self):
        base=dict(new=1,a=1,anchor=2)
        self.assertFalse(study.improves(base,base))
        self.assertTrue(study.improves(dict(base,new=2),base))
        self.assertFalse(study.improves(dict(base,new=2,a=0),base))
        self.assertFalse(study.improves(dict(base,new=2,anchor=1),base))
        results={k:dict(strict=1,tier=study.TIERS[i//2]) for i,k in enumerate(study.IDS)}
        self.assertEqual(study.counts(dict(results=results)),dict(new=2,a=2,anchor=2))
        results.pop(study.IDS[-1])
        with self.assertRaises(ValueError): study.counts(dict(results=results))

    def test_control(self):
        selection={'layer':23,'scale':1.75}
        parent=dict(checkpoint='x',channels={'23':dict(indices=list(range(16)),shape=[2,64])})
        with patch.object(study,'read',return_value=parent),patch.object(study,'save'),patch.object(
                study,'apply_model_patch',return_value={'candidate_sha256':'y'}) as make:
            for name in ('random2','self2'):
                study.construct(Path('/tmp'),name,Path('path'),'first',selection,'author')
                action=make.call_args.args[2]['edits'][0]
                self.assertEqual(action['values'],[1.75]*32)
                self.assertEqual(len(set(action['indices'])),32)
                self.assertEqual(all(i%64>=16 for i in action['indices']),name=='random2')

    def test_failed_parent_blocks_better_child(self):
        import tempfile
        from contextlib import ExitStack
        with tempfile.TemporaryDirectory() as directory, ExitStack() as stack:
            root=Path(directory)
            def record(name):
                new=2 if name=='self2' else 1
                return dict(adapter=name,results={
                    k:dict(strict=int(i>=2 or i<new),tier=study.TIERS[i//2])
                    for i,k in enumerate(study.IDS)})
            def audit(d,tag,names):
                return {name:record(name) for name in names}
            def evaluate(d,name):
                (d/name).mkdir()
                (d/name/'receipt.json').touch()
            def infer(d,path,sha,prompt,name,probe=False):
                study.save(d/(name+'.json'),dict(checkpoint=sha,previews=[],program={'valid':1}))
                return {'valid':1}
            def prepare(d):
                (d/'inner.txt').write_text(study.PROMPT)
                infer(d,'path',study.ANCHOR,'','base')
                evaluate(d,'base')
                study.save(d/'initial.audit.json',dict(arms={'base':record('base')}))
            def construct(d,name,parent,source,choice,author):
                self.assertEqual(author,{'first':study.ANCHOR,'self2':'first','teacher2':study.ANCHOR,
                                         'astra2':'gpt-6.3-astra','random2':'random:11'}[name])
                self.assertEqual(source,'base' if name=='first' else 'first')
                if name!='first': self.assertEqual(parent,d/'first')
                return d/name,name
            for fn,impl in dict(sources=lambda: {},initial=prepare,verify=lambda *args:None,infer=infer,construct=construct,
                                evaluate=evaluate,audit=audit,astra=lambda *args:{'valid':1}).items():
                stack.enter_context(patch.object(study,fn,impl))
            result=study.run(root/'dev')
            self.assertTrue(result['decisions']['self2']['improved'])
            self.assertFalse(result['decisions']['self2']['eligible'])
            self.assertEqual(result['self_incumbent'],study.ANCHOR)
            self.assertFalse(result['release'])
