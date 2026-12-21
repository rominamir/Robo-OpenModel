"""Compile declarative edits and execute a matched, practice-only ALTER pilot."""
from pathlib import Path
import sys, subprocess, json, hashlib, argparse
from collections import Counter
import numpy as np
root=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'external/ALTER'))
from wsp_cl.lora import load_adapter,save_adapter
import os
dev=Path(os.environ.get('ALTER_PILOT_OUTPUT',root/'artifacts/alter-editor-dev-001'))
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def compile_arms(source,dest):
    dest.mkdir(exist_ok=False)
    _,f=load_adapter(source)
    if len(f)!=130: raise ValueError('expected 130 modules')
    report={}
    for name in ['astra','base','direct']:
        program=json.loads((dev/(name+'.json')).read_text())['program']
        if not isinstance(program,dict) or set(program)!={'attention','feedforward','time'} or any(type(x) not in (int,float) or not 0<=x<=1 for x in program.values()):raise ValueError(name)
        factors={}
        counts=Counter()
        for k,(a,b,s) in f.items():
            group=('attention' if '.self_attn.' in k else 'feedforward' if '.mlp.' in k else 'time' if k.startswith('model.time_mlp_') else 'fixed')
            counts[group]+=1
            if s!=1:raise ValueError(k)
            factors[k]=(a,b*program.get(group,1))
        if counts!=dict(attention=72,feedforward=54,time=2,fixed=2):raise ValueError(counts)
        save_adapter(factors,dest/name,source,dict(operator='group_scale',params=program,base_adapter=str(source)))
        _,stored=load_adapter(dest/name)
        for k,(a,b) in factors.items():
            x,y,s=stored[k]
            if s!=1 or not np.array_equal(x,a) or not np.array_equal(y,b.astype('float32')):raise ValueError(k)
        report[name]=dict(groups=counts,program=program,sha256=sha(dest/name/'adapter_model.safetensors'))
    plan=json.loads((root/'data/alter/release/plans/ss0_practice.json').read_text())
    ids=[next(e['episode_id'] for e in plan['episodes'] if e['tier']==t and e['split']=='practice') for t in ['new','a','anchor']]
    (dest/'compiled.json').write_text(json.dumps(dict(source=sha(source/'adapter_model.safetensors'),arms=report,ids=ids),indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('source',type=Path)
    a.add_argument('dest',type=Path)
    args=a.parse_args()
    compile_arms(args.source.resolve(),args.dest.resolve())
