"""New prompts and unchanged editor checkpoint files. Separate the reference process."""
import sys
from pathlib import Path
from lift_editor import ROOT, load_model, read, save, sha, apply, generate, symbolic, execute, parse
from lift_verify import variant, predict
import recursive_inference as engine
import torch


def run(d,reference):
    root=ROOT/'artifacts/lift-edit-001'
    design=read(d/'challenge.json')
    if sha(Path(__file__))!=design['driver'] or any(sha(root/k)!=h for k,h in design['frozen'].items()):
        raise ValueError('frozen inputs changed')
    if sha(d/'cases.json')!=read(d/'manifest.json')['cases.json']:
        raise ValueError('cases changed')
    prompts={r['id']:r['prompt'] for r in read(d/'cases.json')}
    if len(prompts)!=design['teacher_calls']:
        raise ValueError('case count')
    if reference:
        engine.parse=parse
        save(d/'astra.json',{'astra':{k:engine.astra(p,d/(k+'.json'),False) for k,p in prompts.items()}})
        return
    m,t=load_model()
    results={}
    for arm in ('base_raw','iterated_raw','base_symbol','dual_symbol','dual_reordered'):
        name,mode=arm.split('_')
        if name!='base':
            w,old=apply(m,root/(name+'.safetensors'))
        try:
            if mode=='reordered':
                rows={}
                for k,p in prompts.items():
                    row=predict(m,t,variant(symbolic(p)))
                    rows[k]=dict(**row,program=execute(p,row['op']) if row['op'] else None)
            elif mode=='symbol':
                rows={}
                for k,p in prompts.items():
                    row=predict(m,t,symbolic(p))
                    rows[k]=dict(**row,program=execute(p,row['op']) if row['op'] else None)
            else:
                rows=generate(m,t,prompts)
            results[arm]={k:r['program'] for k,r in rows.items()}
            save(d/(arm+'.json'),rows)
        finally:
            if name!='base':
                with torch.no_grad():
                    w.copy_(old)
    save(d/'programs.json',results)


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2]=='reference')
