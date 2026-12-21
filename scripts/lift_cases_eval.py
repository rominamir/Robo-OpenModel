"""Evaluate frozen Lift corrections under paired shifted and nominal observations."""
import argparse
import json
from pathlib import Path
import re
from lift_cases import actor, load, save, sha, seeds, design, run, ProcessPoolExecutor, np
from simrepair_edit import patch, parse


def programs(cases, supplied):
    ids=set(cases)
    if not isinstance(supplied,dict) or set(supplied)&{'original','analytic'}:
        raise ValueError('reserved names')
    result=dict(original={k:dict(dx=0,dy=0,dz=0) for k in ids},
                analytic={k:row['correction'] for k,row in cases.items()})
    for arm,actions in supplied.items():
        if not re.fullmatch('[a-zA-Z0-9_-]{1,64}',arm) or not isinstance(actions,dict) or set(actions)!=ids:
            raise ValueError('arm name or coverage')
        if any(v is not None and parse(json.dumps(v)) is None for v in actions.values()):
            raise ValueError('invalid correction')
        result[arm]=actions
    return result


def check(source):
    if load(source/'design.json')!=design():
        raise ValueError('design drift')
    for rel,pin in load(source/'manifest.json').items():
        if sha(source/rel)!=pin:
            raise ValueError('case digest mismatch')


def evaluate(source,inputs,out,split):
    check(source)
    cases={row['id']:row for row in load(source/'cases.json') if row['split']==split}
    if len(cases)!=4:
        raise ValueError('expected 4 cases')
    controls=programs(cases,load(inputs))
    out.mkdir(exist_ok=False)
    lock=dict(source=sha(source/'manifest.json'),programs=controls,inputs=sha(inputs),
              split=split,code=sha(__file__),compiler=sha(Path(__file__).with_name('simrepair_edit.py')),
              seeds={k:seeds(k,True) for k in cases})
    save(out/'lock.json',lock)
    base=actor()
    with ProcessPoolExecutor(8) as pool:
        for arm,actions in controls.items():
            for case in cases:
                program=actions[case]
                if program is None:
                    continue
                folder=out/arm/case
                folder.mkdir(parents=True)
                weights=base if arm=='original' else patch(base,program)
                with (folder/'weights.npz').open('xb') as f:
                    np.savez(f,**weights)
                run(pool,folder,case,weights,test=True)
    check(source)
    if sha(inputs)!=lock['inputs'] or load(out/'lock.json')!=lock:
        raise ValueError('frozen programs changed')
    pairs={}
    report=dict(split=split,n=8,arms={},episodes=0,lock=sha(out/'lock.json'))
    for arm,actions in controls.items():
        rows={}
        for case in cases:
            program=actions[case]
            if program is None:
                rows[case]=None
                continue
            folder=out/arm/case
            original=base if arm=='original' else patch(base,program)
            actual=dict(np.load(folder/'weights.npz',allow_pickle=False))
            if set(actual)!=set(original) or any(not np.array_equal(v,actual[k]) for k,v in original.items()):
                raise ValueError('policy mismatch')
            row=dict(weights=sha(folder/'weights.npz'),files={},successes={})
            for role in ('source','target'):
                path=folder/(role+'.npz')
                row['files'][role]=sha(path)
                with np.load(path,allow_pickle=False) as data:
                    pairs.setdefault(case,data['initial'])
                    if not np.array_equal(pairs[case],data['initial']) or not np.array_equal(data['seeds'],seeds(case,True)):
                        raise ValueError('pair mismatch')
                    success=data['z'][:,-1]>.84
                    if not np.array_equal(success,data['success']):
                        raise ValueError('score mismatch')
                    row[role]=int(success.sum())
                    row['successes'][role]=success.tolist()
                report['episodes']+=8
            rows[case]=row
        report['arms'][arm]=rows
    save(out/'report.json',report)
    print(json.dumps({a:{k:[v['source'],v['target']] if v else None for k,v in rows.items()}
                      for a,rows in report['arms'].items()}))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    for k in ('source','inputs','out'):
        parser.add_argument(k,type=Path)
    parser.add_argument('--split',choices=['dev','transfer'],required=True)
    evaluate(**vars(parser.parse_args()))
