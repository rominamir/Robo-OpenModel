"""Bounded, model-authored numerical pi0.5 policy edits. Two practice cohorts."""
from pathlib import Path
import os,sys,json,subprocess
from unittest.mock import patch
import numpy as np
from recursive_panel import ROOT,S
from recursive_robot import SOURCE_PINS,checked
import lift_editor as ed
import recursive_inference as engine
import rw_transfer as transfer
sys.path.insert(0,str(ROOT/"external/ALTER"))
from wsp_cl.lora import load_adapter,save_adapter
from autoalter_sim import IDS
from wsp.common import digest

SOURCE=ROOT/'artifacts/rw-001'
NAMES=('base','q1','self','teacher')
read,save=ed.read,ed.save


def parse(raw, outer=False):
    try:
        ops=json.loads(raw)
    except ValueError:
        return None
    if type(ops)!=list or len(ops)>8:
        return None
    seen=set()
    for op in ops:
        if type(op)!=list or len(op)!=5:
            return None
        lo,hi,f,c,g=op
        if not (type(lo)==type(hi)==type(c)==int and 0<=lo<=hi<130 and f in ('A','B')
                and -1<=c<=31 and type(g) in (int,float) and 0<=g<=1.5):
            return None
        for j in range(lo,hi+1):
            if j in seen:
                return None
            seen.add(j)
    return ops


def source():
    for k,h in SOURCE_PINS.items():
        checked(S/k,h)
    _,x=load_adapter(S)
    if len(x)!=130 or any(v[2]!=1 or v[0].shape[0]!=32 or v[1].shape[1]!=32 for v in x.values()):
        raise ValueError('adapter')
    return x


def context(x):
    rows=[]
    for i,(k,(a,b,_)) in enumerate(x.items()):
        name=k.split('layers.')[-1].removeprefix('model.').replace('.self_attn.','.').replace('.mlp.','.')
        rows.append([i,name,*[round(float(z),5) for z in (a[0,0],b[0,0],np.linalg.norm(a),np.linalg.norm(b))]])
    return ('Edit a pi0.5 robot policy LoRA adapter S trained on a black bowl to plate position swap. '
            'S may interfere with prior spatial skills. Maximize equal-weight binary success on the new swap '
            'and prior spatial tasks. Each module adds B @ A to its pretrained weights. Inspect the actual '
            'adapter table [module id, layer.name, A[0,0], B[0,0], normA, normB]. '
            'Return ONLY a JSON array of at most eight instructions [firstID,lastID,"A" or "B",channel,gain]. '
            'Each multiplies the specified factor by the real gain in [0,1.5] for every module ID in the inclusive '
            'range. IDs must be integers 0..129 with no overlap. Channel integer 0..31 selects an A row or B column, '
            'or -1 means all channels. Unlisted modules remain unchanged. Empty array keeps S. No tools or explanations. '
            +json.dumps(rows,separators=(',',':')))


def compile_arm(x,ops,d,shuffle=False):
    if parse(json.dumps(ops)) is None:
        raise ValueError('invalid program')
    out={k:(a.copy(),b.copy()) for k,(a,b,_) in x.items()}
    rng=np.random.default_rng(631)
    for lo,hi,f,c,g in ops:
        for k in list(x)[lo:hi+1]:
            w=out[k][int(f=='B')]
            v=w if c==-1 else (w[c] if f=='A' else w[:,c])
            v*=g
    count=0
    norm=0.
    for k,pair in out.items():
        for w,u in zip(pair,x[k][:2]):
            delta=w.astype('float32').astype(float)-u
            if shuffle:
                delta=rng.permutation(delta.ravel()).reshape(delta.shape)
                w[:]=u+delta
            actual=w.astype('float32').astype(float)-u
            count+=int(np.count_nonzero(actual))
            norm+=float(np.square(actual).sum())
    save_adapter(out,d,S,dict(operator='autoalter',params=ops,shuffled=shuffle))
    _,stored=load_adapter(d)
    for k,(a,b,s) in stored.items():
        if s!=1 or not all(np.array_equal(v,u.astype('float32')) for v,u in zip((a,b),out[k])):
            raise ValueError('reloaded factor')
    return dict(hash=digest(d/'adapter_model.safetensors'),l2=norm**.5,changed=count)


def design():
    files=['autoalter','autoalter_sim','rw_transfer','lift_editor','recursive_panel','recursive_inference',
           'alter_rollout','recursive_audit','alter_editor_pilot']
    return dict(source=SOURCE_PINS,ids=IDS,freeze=digest(SOURCE/'freeze.json'),
        checkpoints={k:transfer.frozen(SOURCE)[k] for k in NAMES},code={k:digest(ROOT/'scripts'/(k+'.py')) for k in files},
        max_calls_per_author=2,seed=631,scope='two pairs on reused ss0 practice layouts, last program, no selection')


def run(d,stage):
    if stage=='dev':
        d.mkdir(exist_ok=False)
        save(d/'design.json',design())
    if read(d/'design.json')!=design():
        raise ValueError('drift')
    x=source()
    path=d/stage
    path.mkdir()
    pre=context(x)
    prompts={name:pre for name in (*NAMES,'astra')}
    if stage=='probe':
        result=verify(d,'dev')
        for name in prompts:
            prompts[name]+=(' Update your program after paired simulator feedback on two practice scenes. '
              'Return the full replacement program from original S. Invalid initial programs used S as fallback. '
              +json.dumps({k:result[k] for k in ('original',name)}))
    save(path/'prompts.json',prompts)
    with patch.object(engine,'parse',parse):
        engine.astra(prompts['astra'],path/'astra.json',False)
    m,t=ed.load_model()
    import torch
    for arm in NAMES:
        file=read(d/'design.json')['checkpoints'][arm]
        if file:
            w,old=ed.apply(m,SOURCE/file)
        try:
            inp=t(ed.wrap(t,prompts[arm]),return_tensors='pt').to('cuda')
            with torch.inference_mode():
                y=m.generate(**inp,max_new_tokens=256,do_sample=False)[0,inp.input_ids.shape[1]:]
            save(path/(arm+'.json'),dict(program=parse(t.decode(y,skip_special_tokens=True)),
                     input_tokens=int(inp.input_ids.shape[1]),generated_tokens=len(y)))
        finally:
            if file:
                with torch.no_grad():
                    w.copy_(old)
    programs={k:read(path/(k+'.json'))['program'] for k in prompts}
    programs.update(original=[],random=programs['self'])
    save(path/'programs.json',programs)
    print(programs,flush=True)
    adapters={}
    metrics={}
    reps={}
    for arm,ops in programs.items():
        row=compile_arm(x,ops or [],path/(arm+'.adapter'),arm=='random')
        reps[arm]=adapters.setdefault(row['hash'],arm)
        metrics[arm]=row
    save(path/'plan.json',dict(adapters=list(adapters.values()),metrics=metrics,ids=IDS,reps=reps,
         pins={f.name:digest(f) for f in path.glob('*.json')}))


def verify(d,stage):
    path=d/stage
    plan=read(path/'plan.json')
    if any(digest(path/k)!=h for k,h in plan['pins'].items()):
        raise ValueError('program drift')
    rows=read(path/'audit.json')['arms']
    ops=read(path/'programs.json')
    result={}
    for a,r in plan['reps'].items():
        row=rows[r]
        if (row['adapter']!=plan['metrics'][a]['hash'] or set(row['results'])!=set(IDS[stage])
            or row['adapter']!=digest(path/(a+'.adapter')/'adapter_model.safetensors')):
            raise ValueError(a)
        scores={v['tier']:v['strict'] for v in row['results'].values()}
        if set(scores)!={'a','new'}:
            raise ValueError('coverage')
        result[a]=dict(program=ops[a],new=scores['new'],prior_spatial=scores['a'])
    return result


if __name__=='__main__':
    d=Path(sys.argv[1]).resolve()
    if sys.argv[2]=='all':
        for stage in ('dev','probe'):
            subprocess.run([sys.executable,__file__,d,stage],check=True)
            subprocess.run([ROOT/'.venv-sim/bin/python',ROOT/'scripts/autoalter_sim.py',d/stage,stage],check=True)
            print(verify(d,stage),flush=True)
        if design()!=read(d/'design.json'):
            raise ValueError('drift')
        save(d/'summary.json',dict(design=design(),panels={s:dict(rows=verify(d,s),plan=read(d/s/'plan.json'),
            audit=digest(d/s/'audit.json')) for s in ('dev','probe')}))
    else:
        run(d,sys.argv[2])
