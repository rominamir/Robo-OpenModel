"""Pair real Lift outcomes and independently bind each edit to its saved NPZ."""
import json
import sys
from pathlib import Path
import numpy as np
from simrepair_edit import ROOT, sha, BRANCHES, patch, evidence


def audit(out):
    design = json.loads((out/'design.json').read_text())
    if any(sha(ROOT/k)!=v for k,v in design['code'].items()):
        raise ValueError('code drift')
    if design['actor']!=sha(out/'original.npz') or design['prompt']!=evidence(out)[0]:
        raise ValueError('design mismatch')
    actor=dict(np.load(out/'original.npz'))
    initial=None
    rows={}
    for arm in BRANCHES:
        entry = {}
        if arm != 'original':
            author=json.loads((out/(arm+'.json')).read_text())
            expected=patch(actor,author['program'])
            actual=dict(np.load(out/(arm+'.npz')))
            if set(expected)!=set(actual) or any(not np.array_equal(expected[k],actual[k]) for k in expected):
                raise ValueError('patch mismatch')
            entry.update(author)
        entry['actor']=sha(out/(arm+'.npz'))
        for role in ('source','shift'):
            path=out/f'test_{arm}_{role}.npz'
            meta=json.loads(path.with_suffix('.json').read_text())
            if (meta['data']!=sha(path) or entry['actor']!=meta['actor']
                    or meta['code']!=design['code']['scripts/simrepair_lift.py']):
                raise ValueError('rollout mismatch')
            with np.load(path) as r:
                if initial is None:
                    initial=r['initial']
                if not np.array_equal(initial,r['initial']) or not np.array_equal(np.arange(300,332),r['seeds']):
                    raise ValueError('panel mismatch')
                for key,shape in [('x',(32,100,5)),('actions',(32,100,7)),('z',(32,100))]:
                    if r[key].shape!=shape or not np.isfinite(r[key]).all():
                        raise ValueError('bad rollout')
                passed=r['z'][:,-1]>.84
                if not np.array_equal(passed,r['success']) or meta['successes']!=int(passed.sum()):
                    raise ValueError('score mismatch')
                entry[role]=dict(passed=int(passed.sum()),failed_seeds=r['seeds'][~passed].tolist(),
                                 rollout=meta['data'])
        rows[arm]=entry
    return dict(scope='independent BC Lift adaptation, perception shift',n=32,arms=rows,design=sha(out/'design.json'),
                audit=sha(__file__))


if __name__=='__main__':
    target=Path(sys.argv[1])
    result=audit(target)
    with (target/'report.json').open('x') as f:
        json.dump(result,f,indent=2)
    print({arm:[row['source']['passed'],row['shift']['passed']] for arm,row in result['arms'].items()})
