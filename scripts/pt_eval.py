"""Frozen deployment. No screen feedback enters held-out prompts."""
import sys
from pt_round2 import accepted, author_request
from pt_fit import *

GROUPS=(('base','q1','teacher','self','parent'),('letter','fewshot','positive','unit','noise'))
COHORTS=('practice','baseline','demo','review','revision')


def design(d):
    r.design()
    if accepted(d)!=read(d/'examples2.json') or verify(d,'demo','demo')!=read(d/'examples1.json'):
        raise ValueError('teaching drift')
    local_files=['pt_common','pt_sim','pt_screen','pt_demo','pt_fit','pt_revise','pt_round2',
                 'pt_eval','pt_audit','al_tensor','lift_patch','rw_edit','recursive_inference','alter_editor_pilot',
                 'lift_editor','al_run','al_sim','simrepair_lift','lift_cases']
    inputs=[p for p in d.iterdir() if p.suffix in ('.json','.safetensors') and p.name!='freeze.json']
    for folder in (*COHORTS,'calls'):
        inputs.extend((d/folder).glob('*.json'))
    return dict(scope='all arms diagnostic only, identical actor, no held-out selection',
                transfer=list(TEST),screen=list(DEV),groups=[list(g) for g in GROUPS],max_tokens=256,
                actor=sha(ACTOR),base=r.engine.ANCHOR,letter=r.PIN,
                pins={str(p.relative_to(d)):sha(p) for p in inputs},
                code={n:sha(Path(__file__).with_name(n+'.py')) for n in local_files})


def queries(d):
    rows=read(d/'practice/report.json')
    return {k:prompt(rows[k]['original']) for k in DEV+TEST}


def examples_text(d):
    pairs=read(d/'examples2.json')
    return 'Verified practice examples. Infer the applicable correction for the new logs.\n'+'\n'.join(
        p+'\n'+target(pairs[k]['positive']) for k,p in read(d/'development.json')['prompts'].items())+'\nNew case.\n'


def freeze(d):
    spec=design(d)
    save(d/'freeze.json',spec)
    f=d/'deployment'
    f.mkdir()
    save(f/'queries.json',queries(d))
    save(f/'fewshot.json',dict(prefix=examples_text(d)))


def check(d):
    if read(d/'freeze.json')!=design(d) or read(d/'deployment/queries.json')!=queries(d):
        raise ValueError('editor freeze drift')


@torch.inference_mode()
def infer(d,worker):
    check(d)
    folder=d/'deployment'
    requests=queries(d)
    if worker=='astra':
        for k in TEST:
            print(k,astra(requests[k],folder/(k+'-astra.json')),flush=True)
        return
    m,t=r.load_model()
    for arm in GROUPS[int(worker)]:
        path=None
        if arm=='letter':
            path=r.FROZEN/'teacher.safetensors'
        elif arm not in ('base','fewshot'):
            path=d/(arm+'.safetensors')
        if path:
            w,orig=r.apply(m,path)
        try:
            for k in (TEST if arm in ('letter','fewshot') else DEV+TEST):
                q=(examples_text(d) if arm=='fewshot' else '')+requests[k]
                ops=local(m,t,q,folder/(k+'-'+arm+'.json'))
                print(arm,k,ops,flush=True)
        finally:
            if path:
                w.copy_(orig)
                if not torch.equal(w,orig):
                    raise ValueError('restore')
    check(d)


def half(row):
    result=[]
    for i in range(3):
        a,b=(row[s]['initial_x'][i] for s in ('source','target'))
        if a!=b:
            result.append(['axpy','b0',f'W0[:,{i}]',(a-b)/2])
        snap=row['target']['snapshots']['39']
        v=snap['action'][i]-snap['applied'][i]
        if v:
            result.append(['add',f'b2[{i}]',v/2])
    return result


def collect(d,stage):
    calls=d/'deployment'
    rows=read(d/'practice/report.json')
    programs={}
    names=GROUPS[0]+GROUPS[1]
    if stage=='transfer':
        names+=('astra',)
    else:
        names=tuple(a for a in names if a not in ('letter','fewshot'))
    for k in (TEST if stage=='transfer' else DEV):
        programs[k]=dict(original=[],half=half(rows[k]['original']))
        for arm in names:
            out=calls/(k+'-'+arm+'.json')
            text=(examples_text(d) if arm=='fewshot' else '')+prompt(rows[k]['original'])
            if read(out.with_suffix('.prompt.json'))['text']!=text:
                raise ValueError('prompt drift')
            ops=read(out)['program']
            programs[k][arm]=ops
    return programs


if __name__=='__main__':
    d=Path(sys.argv[1]).resolve()
    stage=sys.argv[2]
    if stage=='freeze':
        freeze(d)
    elif stage in ('0','1','astra'):
        infer(d,stage)
    elif stage in ('screen','transfer'):
        check(d)
        batch(d,stage,collect(d,stage))
    else:
        raise ValueError(stage)
