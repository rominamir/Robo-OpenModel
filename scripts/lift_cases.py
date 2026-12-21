"""CPU-only BC Lift sensitivity cases with fixed disjoint practice and evaluation seeds."""
from pathlib import Path
import json
from concurrent.futures import ProcessPoolExecutor

import simrepair_lift as lift
import numpy as np
from simrepair_edit import ROOT, sha, parse

SOURCE=ROOT/'artifacts/simrepair-001'
ACTOR=SOURCE/'original.npz'
HASH='dd766ff48bf1ab2292224998eca402616ba026216e71051f0c72f8f99f08349c'
# Fixed before practice runs, in millimetres. The null condition also omits sensor noise.
SHIFTS=dict(d1=[32,18,0],d2=[-32,-18,0],d3=[17,-36,7],d4=[-17,36,-7],
            t1=[-38,12,0],t2=[22,-33,-5],t3=[16,21,5],t4=[0,0,0])


def seeds(case, test=False):
    first=600+16*list(SHIFTS).index(case)+8*int(test)
    return list(range(first,first+8))


def save(path,obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def load(path):
    def unique(pairs):
        if len(dict(pairs))!=len(pairs):
            raise ValueError('duplicate')
        return dict(pairs)
    return json.loads(path.read_text(),object_pairs_hook=unique)


def actor():
    if sha(ACTOR)!=HASH:
        raise ValueError('source actor mismatch')
    return dict(np.load(ACTOR,allow_pickle=False))


def episode(task):
    case,role,seed,weights=task
    lift.SHIFT=np.asarray(SHIFTS[case])/1000.
    return lift.run_episode((seed,role=='target' and any(SHIFTS[case]),weights))


def run(pool,dest,case,weights,test=False):
    ids=seeds(case,test)
    roles=['source','target']
    results={}
    for role in roles:
        args=[(case,role,seed,weights) for seed in ids]
        initial,x,actions,z=map(np.asarray,zip(*pool.map(episode,args)))
        if (x.shape!=(8,100,5) or actions.shape!=(8,100,7) or z.shape!=(8,100)
                or not all(np.isfinite(a).all() for a in (initial,x,actions,z))):
            raise ValueError('invalid episode data')
        row=dict(initial=initial,x=x,actions=actions,z=z,success=z[:,-1]>.84,seeds=np.array(ids))
        with (dest/(role+'.npz')).open('xb') as f:
            np.savez(f,**row)
        results[role]=row
    if not np.array_equal(results['source']['initial'],results['target']['initial']):
        raise ValueError('initial state mismatch')
    return results


def stats(r):
    return dict(success=int(r['success'].sum()),
        initial_xyz_m=(.05*r['x'][:,0,:3].mean(0)).round(6).tolist(),
        mean_first_action=r['actions'][:,0,:3].mean(0).round(5).tolist(),
        mean_xyz_before_close_m=(.05*r['x'][:,39,:3].mean(0)).round(6).tolist())


def design():
    return dict(actor=HASH,code={p.name:sha(p) for p in
                (Path(__file__),Path(lift.__file__),ROOT/'requirements/simrepair.txt')},
                shifts_mm=SHIFTS,practice={k:seeds(k) for k in SHIFTS},
                evaluation={k:seeds(k,True) for k in SHIFTS},
                noise_sigma_m=lift.SIGMA,zero_case_noiseless=True,
                scope='exploratory within-task perception-shift transfer')


def prepare(out):
    out.mkdir(exist_ok=False)
    save(out/'design.json',design())
    weights=actor()
    prefix=load(SOURCE/'design.json')['prompt'].split('{"source":')[0].replace('20 paired','8 paired')
    if not prefix.endswith('. ') or '8 paired' not in prefix:
        raise ValueError('unexpected prompt')
    cases=[]
    with ProcessPoolExecutor(16) as pool:
        for case in SHIFTS:
            folder=out/case
            folder.mkdir()
            records=run(pool,folder,case,weights)
            delta=.05*(records['source']['x'][:,0,:3]-records['target']['x'][:,0,:3]).mean(0)
            correction=dict(zip(('dx','dy','dz'),delta.tolist()))
            if not parse(json.dumps(correction)):
                raise ValueError('correction out of range')
            prompt=prefix+json.dumps({k:stats(v) for k,v in records.items()})
            cases.append(dict(id=case,split='dev' if case.startswith('d') else 'transfer',
                              prompt=prompt,correction=correction))
            print(case, [int(r['success'].sum()) for r in records.values()],flush=True)
    save(out/'cases.json',cases)
    save(out/'manifest.json',{str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*')) if p.is_file()})


if __name__=='__main__':
    import sys
    prepare(Path(sys.argv[1]))
