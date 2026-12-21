"""Evaluate all frozen diagnostic branches on the gs1 practice panel."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import json
import os
import subprocess
import sys
from gs1_run import ROOT, STAGE, S, IDS, PROMPT, sha
from recursive_inference import BASE, ANCHOR, save
from recursive_eval import read

def command(label,env,*args):
    with (dest/(label+'.log')).open('x') as log:
        subprocess.run([ROOT/f'.venv-{env}/bin/python',ROOT/'scripts/gs1_run.py',*args],
                       cwd=ROOT,timeout=800,check=True,stdout=log,stderr=log,
                       env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='6'))

def control(name):
    command(name,'sim','rollout',dest/name,name,*(['S'] if name=='trained' else []))

def execute(name):
    program=dest/(name+'.json')
    if read(program)['program'] is None:
        save(dest/(name+'.invalid.json'),dict(invalid=True))
        return
    adapter=dest/(name+'.adapter')
    command(name+'.compile','alter','compile',adapter,program)
    command(name,'sim','rollout',dest/name,name,adapter)

def audit(names,tag):
    path=dest/(tag+'.json')
    command(tag,'sim','audit',path,*(dest/name for name in names))
    arms=read(path)['arms']
    if set(arms)!=set(names): raise ValueError('missing arm')
    scores={}
    for name,row in arms.items():
        if name=='original':
            if row['adapter'] is not None: raise ValueError(name)
        else:
            adapter=S if name=='trained' else dest/(name+'.adapter')
            if sha(adapter/'adapter_model.safetensors')!=row['adapter']: raise ValueError(name)
            if name!='trained' and read(adapter/'wsp_edit.json')['params']!=read(dest/(name+'.json'))['program']:
                raise ValueError(name)
        if set(row['results'])!=set(IDS): raise ValueError(name)
        scores[name]={}
        for tier in ('new','a','anchor'):
            values=[e['strict'] for e in row['results'].values() if e['tier']==tier]
            if len(values)!=2: raise ValueError(tier)
            scores[name][tier]=sum(values)
    return scores

def freeze():
    subprocess.run(['sha256sum','-c',dest/'inputs.sha256'],cwd=ROOT,check=True)
    ckpts={'base':(str(BASE),ANCHOR)}
    for arm in ('first','self2','teacher2','astra2','random2'):
        if (source/(arm+'.invalid.json')).exists(): continue
        receipt=read(source/(arm+'.weights.manifest.json'))
        if (receipt['original_sha256']!=ANCHOR or
            receipt['candidate_sha256']!=read(source/(arm+'.json'))['checkpoint']):
            raise ValueError(arm)
        ckpts[arm]=(receipt['candidate_path'],receipt['candidate_sha256'])
    save(dest/'freeze.json',dict(ckpts=ckpts,ids=IDS,prompt=PROMPT,driver=sha(Path(__file__)),
         plan=sha(dest/'plan.txt'),moments=sha(STAGE/'moment-pins.json'),
         development=sha(source/'summary.json'),release=False))
    return ckpts

def run():
    ckpts=freeze()
    controls=['original','trained']
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(control,controls))
        audit(controls,'preflight')
        command('astra.infer','train','astra',dest/'astra.json')
        jobs=[pool.submit(execute,'astra')]
        for name,(path,digest) in ckpts.items():
            command(name+'.infer','train','qwen',path,digest,dest/(name+'.json'))
            if read(dest/(name+'.json'))['checkpoint']!=digest: raise ValueError(name)
            jobs.append(pool.submit(execute,name))
        for job in jobs: job.result()
    arms=controls+[name for name in ['astra',*ckpts] if (dest/name/'receipt.json').exists()]
    scores=audit(arms,'final')
    subprocess.run(['sha256sum','-c',dest/'inputs.sha256'],cwd=ROOT,check=True)
    save(dest/'summary.json',dict(scores=scores,invalid=sorted(set(['astra',*ckpts])-set(arms)),
                                       scope='transfer diagnostics, no promotion'))
    print(json.dumps(scores))

if __name__=='__main__':
    source,dest=map(lambda s: Path(s).resolve(),sys.argv[1:])
    run()
