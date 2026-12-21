"""Paired ablation of a frozen robot patch on new scenes."""
from pathlib import Path
import sys
import al_sim as sim
from lift_cases import np, actor, load, save, sha
from al_tensor import compile_patch

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT/'docs/autonomous-lift-results.json'
GROUPS = {'sensor':('W0','b0'), 'motor':('W2','b2')}
MASKS = ('none','matrix','bias','both')


def seeds(case, split):
    if split not in ('practice','test'):
        raise ValueError('split')
    start = {'sensor':4200,'motor':4300}[case]
    return list(range(start,start+4) if split=='practice' else range(start+20,start+32))


def subset(base,edited,case,mask):
    if mask not in MASKS or base.keys()!=edited.keys():
        raise ValueError('coverage')
    matrix,bias = GROUPS[case]
    if {k for k in base if not np.array_equal(base[k],edited[k])}!={matrix,bias}:
        raise ValueError('unexpected support')
    keep = {'none':(), 'matrix':(matrix,), 'bias':(bias,), 'both':(matrix,bias)}
    return {k:edited[k] if k in keep[mask] else v for k,v in base.items()}


def effects(rows,role):
    flags = [np.asarray(rows[k][role],dtype=int) for k in MASKS]
    if len({v.shape for v in flags})!=1:
        raise ValueError('unpaired')
    a,b,c,d = flags
    return dict(interaction_count=int((d-b-c+a).sum()),
                **{name:dict(wins=int((x>y).sum()),losses=int((x<y).sum()))
                   for name,x,y in [('add_matrix_to_bias',d,c),('add_bias_to_matrix',d,b),('both_vs_none',d,a)]})


def batch(d,stage):
    path = d/stage
    if stage=='prepare':
        d.mkdir()
        path.mkdir()
        if sha(REF)!='bb80ea78d7d6701dcfb785b714d38de2f81a09720cb7c77a14882d5c48bfa26b':
            raise ValueError('reference changed')
        save(d/'protocol.json',dict(sha=sha(__file__),reference=sha(REF),groups=GROUPS,
                                    practice={k:seeds(k,'practice') for k in GROUPS},
                                    test={k:seeds(k,'test') for k in GROUPS}))
    if sha(__file__)!=load(d/'protocol.json')['sha'] or sha(REF)!=load(d/'protocol.json')['reference']:
        raise ValueError('drift')
    if stage in ('prepare','factorial'):
        path.mkdir(exist_ok=True)
        inputs = {}
        for case in GROUPS:
            base = actor()
            ref = load(REF)['cases'][case]
            edited,_ = compile_patch(base,ref['calls']['astra']['second']['call']['program'])
            inputs[case] = {}
            for mask in (('none',) if stage=='prepare' else MASKS):
                f = path/(case+'-'+mask+'.npz')
                with f.open('xb') as stream:
                    np.savez(stream,**subset(base,edited,case,mask))
                if mask in ('none','both') and sha(f)!=ref['actors']['original' if mask=='none' else 'astra']:
                    raise ValueError('reconstruction')
                inputs[case][mask] = f.name
        save(path/'inputs.json',inputs)
    (path/'split.txt').open('x').write('practice' if stage=='prepare' else 'test')
    sim.seeds = seeds
    sim.execute(path)
    report = sim.audit(path)
    if report!=load(path/'report.json'):
        raise ValueError('audit')
    data = {}
    for case,arms in report.items():
        rows = {}
        for name,item in arms.items():
            flags = {}
            for role in sim.ROLES:
                with np.load(path/case/name/(role+'.npz')) as src:
                    flags[role] = src['success'].astype(int).tolist()
                    if stage=='models':
                        with np.load(d/'factorial'/case/'none'/(role+'.npz')) as ref:
                            if not np.array_equal(ref['initial'],src['initial']):
                                raise ValueError('arm pairing')
            rows[name]=dict(**flags,weights=item['weights'])
        data[case]=dict(rows=rows)
        if stage=='factorial':
            data[case]['effects']={r:effects(rows,r) for r in sim.ROLES}
    save(path/'paired.json',dict(report=sha(path/'report.json'),lock=load(path/'simulation-lock.json'),cases=data))
    print({k:{a:[sum(v['target']),sum(v['source'])] for a,v in x['rows'].items()} for k,x in data.items()})


if __name__=='__main__':
    batch(Path(sys.argv[1]),sys.argv[2])
