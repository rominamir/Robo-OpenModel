"""After the first sensitivity analysis, check fixed editors on eight additional shifts."""
import sys
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import lift_cases as lc
import lift_cases_eval as ev
from lift_cases import ROOT, save, sha

VALUES={'c1':[41,0,0], 'c2':[-41,0,0], 'c3':[0,40,0], 'c4':[0,-40,0],
        'c5':[29,-30,6], 'c6':[-29,30,-6], 'c7':[26,27,-4], 'c8':[-26,-27,4]}


def new_seeds(case,test=False):
    first=800+16*list(VALUES).index(case)+8*int(test)
    return list(range(first,first+8))


def prepare(d):
    d.mkdir(exist_ok=False)
    frozen=ROOT/'artifacts/lift-edit-001'
    save(d/'design.json',lc.design())
    save(d/'challenge.json',dict(frozen={k:sha(frozen/k) for k in ['freeze.json','contrast-lock.json',
        'iterated.safetensors','dual.safetensors','transfer-lock.json']},code=sha(Path(__file__)),
        driver=sha(Path(__file__).with_name('lift_challenge_model.py')),teacher_calls=8,
        scope='additional same-actor diagnostic after initial transfer, no further edits',
        arms=['base_raw','iterated_raw','base_symbol','dual_symbol','dual_reordered','astra']))
    weights=lc.actor()
    rows=[]
    prefix=lc.load(lc.SOURCE/'design.json')['prompt'].split('{"source":')[0].replace('20 paired','8 paired')
    with ProcessPoolExecutor(12) as pool:
        for k in VALUES:
            path=d/k
            path.mkdir()
            r=lc.run(pool,path,k,weights)
            delta=.05*(r['source']['x'][:,0,:3]-r['target']['x'][:,0,:3]).mean(0)
            prompt=prefix+json.dumps({role:lc.stats(r[role]) for role in ('source','target')})
            rows.append(dict(id=k,split='transfer',prompt=prompt,correction=dict(zip(('dx','dy','dz'),delta.tolist()))))
    save(d/'cases.json',rows)
    save(d/'manifest.json',{str(p.relative_to(d)):sha(p) for p in sorted(d.rglob('*')) if p.is_file()})


if __name__=='__main__':
    lc.SHIFTS=VALUES
    lc.seeds=ev.seeds=new_seeds
    d=Path(sys.argv[1])
    if sys.argv[2]=='prepare':
        prepare(d)
    elif sys.argv[2]=='evaluate':
        # Two four-case panels, retaining each full input digest.
        for i in (0,4):
            ids=list(VALUES)[i:i+4]
            panel=d/f'panel{i}'
            panel.mkdir()
            for f in ['design.json','challenge.json']:
                (panel/f).write_bytes((d/f).read_bytes())
            ev.check(d)
            save(panel/'cases.json',[r for r in lc.load(d/'cases.json') if r['id'] in ids])
            save(panel/'manifest.json',{p.name:sha(p) for p in panel.iterdir()})
            chosen={**lc.load(d/'programs.json'),**lc.load(d/'astra.json')}
            if set(chosen)!=set(lc.load(d/'challenge.json')['arms']):
                raise ValueError('incomplete study')
            save(panel/'actions.json',{arm:{k:v[k] for k in ids} for arm,v in chosen.items()})
            ev.evaluate(panel,panel/'actions.json',panel/'eval','transfer')
    else:
        raise ValueError('unknown stage')
