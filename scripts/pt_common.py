"""Program-teaching pilot. One call per case, stateless inference and immutable simulator batches."""
import json
import subprocess
from pathlib import Path
from unittest.mock import patch
import numpy as np
import al_run as r
from al_run import sha, save, read, ROOT, ACTOR
from al_tensor import compile_patch

DEV = ('d1','d2','d3','d4')
TEST = ('h1','h2','h3','h4','h5')
TEACH = ('operation','tensor','number','syntax')
TASK = """Edit a Panda Lift robot policy from logs of four paired initial scenes in the source and target environments. Reach the cube and lift it above z=0.84 m after 100 steps. Maximize the smaller of source and target successes, then their sum. Use no change if healthy. Infer the fault from the logs. A single fixed policy serves both. x[0:3] is measured cube-minus-gripper XYZ displacement divided by 0.05 m. The last two inputs are phase indicators. The network applies tanh(W0 @ x + b0), tanh(W1 @ hidden + b1), then clips W2 @ hidden + b2 to [-1,1]. Outputs are XYZ motion, rotation XYZ and grip. Snapshots show mean inputs x, policy action, actual applied command and cube height. Shapes and values below are from the original weights.
"""
FORMAT = """Return only a JSON object with key "ops" containing a list of at most 12 sequential instructions. Each instruction is ["add",destination,number], ["set",destination,number], ["scale",destination,number] or ["axpy",destination,source,number] for destination += number * source of matching shape. Use string selectors for entire tensors, rows, columns or scalars with zero-based indices such as W1[2,:], W1[:,4], b1[3]. Use literal signed numbers between -10 and 10. Final absolute weight change at most 2 per entry and L2 at most 20. Empty list leaves the policy intact. No tools or explanations."""


def compact(x):
    return json.dumps(x,separators=(',',':'),allow_nan=False)


def prompt(row):
    base=dict(np.load(ACTOR))
    meta={k:[list(v.shape),v.ravel()[:4].astype(float).round(6).tolist()] for k,v in base.items()}
    data={k:dict(success=row[k]['success'],snapshots={i:row[k]['snapshots'][i] for i in ('0','39','75')})
          for k in ('source','target')}
    return TASK+compact(meta)+'\nLogs '+compact(data)+'\n'+FORMAT


def unique(items):
    if len(dict(items))!=len(items):
        raise ValueError('duplicate')
    return dict(items)


def parse(text,outer=False):
    try:
        obj=json.loads(text,object_pairs_hook=unique)
        compact(obj)
        if type(obj)!=dict:
            return None
        if outer:
            if set(obj)==set(TEACH) and all(type(x) in (int,float) and .25<=x<=2 for x in obj.values()):
                return obj
        elif set(obj)=={'ops'} and type(obj['ops'])==list:
            return obj['ops']
    except (ValueError,RecursionError):
        pass
    return None


def local(m,t,text,out,outer=False):
    import torch
    save(out.with_suffix('.prompt.json'),dict(text=text))
    x=t(r.wrap(t,text),return_tensors='pt').to('cuda')
    n=x.input_ids.shape[1]
    with torch.inference_mode():
        y=m.generate(**x,do_sample=False,max_new_tokens=128 if outer else 256)[0,n:]
    obj=parse(t.decode(y,skip_special_tokens=True),outer)
    save(out,dict(program=obj,input_tokens=n,output_tokens=len(y)))
    return obj


def astra(text,out,outer=False):
    save(out.with_suffix('.prompt.json'),dict(text=text))
    with patch.object(r.engine,'parse',parse):
        return r.engine.astra(text,out,outer)


def batch(d,name,programs):
    base=dict(np.load(ACTOR))
    folder=d/name
    folder.mkdir()
    inputs,details={},{}
    for k,arms in programs.items():
        inputs[k]={}
        details[k]={}
        for a,ops in arms.items():
            try:
                w,metrics=compile_patch(base,ops)
            except ValueError as err:
                details[k][a]=dict(invalid=str(err),program=ops)
                continue
            path=r.store_actor(folder/(k+'-'+a+'.npz'),w)
            inputs[k][a]=path.name
            details[k][a]=dict(program=ops,sha=sha(path),**metrics)
    save(folder/'compiled.json',details)
    save(folder/'inputs.json',inputs)
    with (folder/'simulation.log').open('x') as log:
        subprocess.run([r.CPU,ROOT/('scripts/pt_screen.py' if name=='screen' else 'scripts/pt_sim.py'),d,name],stdout=log,stderr=log,timeout=600,check=True)
    return scores(d,name)


def scores(d,name):
    folder=d/name
    results=read(folder/'report.json')
    details=read(folder/'compiled.json')
    for k,rows in details.items():
        for a,item in rows.items():
            if 'invalid' in item:
                if a in results.get(k,{}):
                    raise ValueError('invalid scored')
                continue
            row=results[k][a]
            if row['weights']!=item['sha']:
                raise ValueError('actor mismatch')
            item['outcomes']=[row[role]['success'] for role in ('target','source')]
    return details


def good(row,base):
    if not row.get('changed'):
        return False
    t,s=row['outcomes']
    t0,s0=base['outcomes']
    return t>t0 and s>=s0 and t>=5


def flip(ops):
    if not ops:
        return None
    # One numeric mutation. Reverse the largest additive direction, or delete the last operation.
    result=[list(op) for op in ops]
    eligible=[i for i,op in enumerate(result) if op[0] in ('add','axpy','set') and op[-1]!=0]
    if not eligible:
        return result[:-1]
    idx=max(eligible,key=lambda i:abs(result[i][-1]))
    result[idx][-1]*=-1
    return result


def teacher_example(rows,author):
    row=rows[author]
    neg=rows[author+'_flip']
    if not good(row,rows['original']) or 'outcomes' not in neg or min(neg['outcomes'])>=min(row['outcomes']):
        return None
    return dict(positive=row['program'],negative=neg['program'],scores=[row['outcomes'],neg['outcomes']])
