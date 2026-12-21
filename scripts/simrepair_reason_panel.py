"""Rerun all frozen decisions on an independent pair of Lift panels."""
import sys
import shutil
from pathlib import Path
import numpy as np
from simrepair_reason import EDITORS, read, save
from simrepair_edit import BRANCHES, sha, ROOT, patch
import simrepair_lift as lift


def validate(src, out):
    design = read(out/'design.json')
    if (design['seeds']!=[400,431] or design['parent_design']!=sha(src/'design.json')
            or any(sha(ROOT/p)!=digest for p,digest in design['code'].items())
            or any(sha(src/(k+'.npz'))!=design['controls'][k] for k in BRANCHES)):
        raise ValueError('design drift')
    valid,invalid=[],[]
    for arm in EDITORS:
        name=arm+'_on'
        decision=read(out/(name+'.json'))
        if decision['checkpoint']!=design['checkpoints'][arm]:
            raise ValueError('editor mismatch')
        if not decision['program']:
            invalid.append(name)
            continue
        expected=patch(dict(np.load(src/'original.npz')),decision['program'])
        actual=dict(np.load(out/(name+'.npz')))
        if set(expected)!=set(actual) or any(not np.array_equal(expected[k],actual[k]) for k in expected):
            raise ValueError('actor mismatch')
        valid.append(name)
    return valid,invalid


def run(src, out):
    valid,invalid=validate(src,out)
    for key in BRANCHES:
        with (out/(key+'.npz')).open('xb') as f:
            f.write((src/(key+'.npz')).read_bytes())
        if key!='original':
            shutil.copyfile(src/(key+'.json'),out/(key+'.json'))
    arms=BRANCHES+valid
    save(out/'freeze.json',dict(driver=sha(__file__),design=sha(out/'design.json'),
                                actors={k:sha(out/(k+'.npz')) for k in arms}))
    lift.SPLITS['test']=(400,32)
    for name in arms:
        for shifted in (False,True):
            lift.rollout(out,'test',shifted,name,out/(name+'.npz'))
    audited=audit(src,out)
    save(out/'report.json',audited)


def audit(src,out):
    valid,invalid=validate(src,out)
    lock=read(out/'freeze.json')
    if lock['driver']!=sha(__file__) or lock['design']!=sha(out/'design.json'):
        raise ValueError('frozen inputs changed')
    table={}
    initial=None
    for name in BRANCHES+valid:
        actor=sha(out/(name+'.npz'))
        if actor!=lock['actors'][name]:
            raise ValueError('actor changed')
        row={} if name=='original' else read(out/(name+'.json'))
        row['actor']=actor
        for role in ('source','shift'):
            path=out/f'test_{name}_{role}.npz'
            meta=read(path.with_suffix('.json'))
            r=dict(np.load(path))
            if (meta['data']!=sha(path) or meta['actor']!=actor or meta['code']!=sha(lift.__file__)
                    or not np.array_equal(r['seeds'],np.arange(400,432))):
                raise ValueError('rollout mismatch')
            if initial is None:
                initial=r['initial']
            if not np.array_equal(r['initial'],initial):
                raise ValueError('initial state mismatch')
            if r['z'].shape!=(32,100) or not all(np.isfinite(r[k]).all() for k in ('x','actions','z')):
                raise ValueError('bad trajectories')
            passed=r['z'][:,-1]>.84
            if not np.array_equal(passed,r['success']) or int(passed.sum())!=meta['successes']:
                raise ValueError('score mismatch')
            row[role]=dict(passed=int(passed.sum()),failed_seeds=r['seeds'][~passed].tolist(),
                           data=meta['data'])
        table[name]=row
    return dict(arms=table,n=32,invalid={k:read(out/(k+'.json')) for k in invalid},
                freeze=lock,scope='same prompt with reasoning and extended token cap, exploratory')


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
