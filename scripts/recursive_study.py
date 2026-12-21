"""Two-step ALTER practice experiment. Run with .venv-train/bin/python."""
import os
import sys
import random
import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from recursive_eval import ROOT, evaluate, audit, read, save, simulate
from recursive_panel import IDS, S
from recursive_inference import BASE, ANCHOR, LAYERS, PROMPT, astra, tensor
from wsp.common import digest
from wsp.model_patches import apply_model_patch

STEP=dict(max_changed=65536,max_abs_delta=1.,max_l2_delta=10.)
TOTAL=dict(max_changed=131072,max_abs_delta=1.5,max_l2_delta=18.)
BRANCHES=('self2','teacher2','astra2','random2')
TIERS=('new','a','anchor')

def counts(row):
    results=row['results']
    if set(results)!=set(IDS): raise ValueError('episode mismatch')
    scores={}
    for tier in TIERS:
        values=[x['strict'] for x in results.values() if x['tier']==tier]
        if len(values)!=2 or any(type(x)!=int or x not in (0,1) for x in values):
            raise ValueError('bad panel')
        scores[tier]=sum(values)
    return scores

def improves(child,parent):
    return child['new']>parent['new'] and all(child[k]>=parent[k] for k in ('a','anchor'))

def verify(d,records):
    for name,row in records.items():
        if name=='original':
            if row['adapter'] is not None: raise ValueError('unexpected adapter')
            continue
        path=S if name=='trained' else d/(name+'.adapter')
        if digest(path/'adapter_model.safetensors')!=row['adapter']:
            raise ValueError('adapter mismatch')
        if name!='trained':
            meta=read(path/'wsp_edit.json')
            if (meta['params']!=read(d/(name+'.json'))['program'] or
                meta['compiler_sha256']!=digest(ROOT/'scripts/recursive_robot.py')):
                raise ValueError('compiler mismatch')
    return records

def infer(d,path,sha,prompt,name,probe=False):
    with (d/(name+'.infer.log')).open('x') as f:
        subprocess.run([sys.executable,ROOT/'scripts/recursive_inference.py',path,sha,prompt,
                        d/(name+'.json'),'yes' if probe else 'no'],check=True,timeout=360,
                        env=dict(os.environ,CUDA_VISIBLE_DEVICES='1',OMP_NUM_THREADS='6'),stdout=f,stderr=f)
    return read(d/(name+'.json'))['program']

def outer_prompt(target,scores,history):
    evidence=dict(previous=history,successes_out_of_two=scores,robot_program=target['program'],
        activation_trials=target['previews'])
    return (PROMPT.split('Return only')[0]+
        " Your job now is to edit the Qwen editor itself. Choose a direct weight change that makes its next robot program improve new-task success without reducing either preservation count. "
        "Each trial temporarily scaled 16 MLP channels most active on editing vs ordinary prompts at one layer. The preview is the resulting robot program, with no rollout. The corresponding permanent edit multiplies the matching down projection columns. Choose a trial that changes the program and addresses measured failures. No tools. "
        "Return only a JSON object with exactly two numeric fields layer (15,23,31) and scale (0.25 or 1.75). Evidence "+json.dumps(evidence,sort_keys=True))

def construct(d,name,parent,source,choice,author):
    row=read(d/(source+'.json'))
    sha=row['checkpoint']
    if not choice:
        save(d/(name+'.invalid.json'),dict(rejected='invalid outer action',author=author,target=sha))
        return None
    layer=choice['layer']
    channels=row['channels'][str(layer)]
    rows,cols=channels['shape']
    selected=channels['indices']
    if name=='random2':
        selected=random.Random(11).sample(sorted(set(range(cols))-set(selected)),16)
    idx=[r*cols+c for r in range(rows) for c in selected]
    patch=dict(parent_sha256=sha,hypothesis='Practice-only bounded column scaling, '+name,
        edits=[dict(tensor=tensor(layer),operation='scale',indices=idx,values=[choice['scale']]*len(idx))])
    child=d/(name+'.weights')
    save(d/(name+'.lineage.json'),dict(author=author,target=sha,choice=choice,channels=selected))
    from wsp.patches import PatchError
    try:
        report=apply_model_patch(parent,child,patch,original=BASE,original_sha256=ANCHOR,
            allowed_tensors=[tensor(l) for l in LAYERS],step_limits=STEP,cumulative_limits=TOTAL)
    except PatchError as exc:
        if 'budget' not in str(exc) and 'limit' not in str(exc): raise
        save(d/(name+'.invalid.json'),dict(rejected=str(exc)))
        return None
    return child,report['candidate_sha256']

def sources():
    files=[*ROOT.glob('scripts/recursive*.py'),*(ROOT/'scripts'/x for x in
           ['alter_editor_pilot.py','alter_rollout.py']),*(ROOT/'wsp'/x for x in
           ['common.py','patches.py','model_patches.py','torch_patches.py']),
           ROOT/'data/alter/release/plans/ss0_practice.json',ROOT/'data/alter/asset-manifest.json']
    return {str(p.relative_to(ROOT)):digest(p) for p in files}

def design():
    return dict(scope='ss0 practice only, no release',ids=IDS,base=ANCHOR,step=STEP,total=TOTAL,
        prompt=PROMPT,code=sources(),branches=BRANCHES,random_seed=11,max_episodes=54,
        gate='strict target count increases and neither guard count falls. Failed first step makes its descendants diagnostic only.',
        budgets='2 subscription calls, 6 activation previews per parent, 160 new tokens per local generation, 5 direct checkpoints, no retries')

def initial(d):
    (d/'inner.txt').write_text(PROMPT)
    with ThreadPoolExecutor(4) as pool:
        jobs=[pool.submit(simulate,d,'original',None),pool.submit(simulate,d,'trained',S),
              pool.submit(astra,PROMPT,d/'astra.json',False),
              pool.submit(infer,d,BASE,ANCHOR,d/'inner.txt','base',True)]
        for j in jobs: j.result()
        list(pool.map(lambda name:evaluate(d,name),['base','astra']))
    audit(d,'initial',[n for n in ('original','trained','base','astra') if (d/n).exists()])

def run(d,prepared=False):
    if not prepared: d.mkdir(exist_ok=False)
    save(d/'design.json',dict(**design(),precomputed_controls=prepared))
    if not prepared: initial(d)
    if (d/'inner.txt').read_text()!=PROMPT or read(d/'base.json')['checkpoint']!=ANCHOR:
        raise ValueError('wrong input')
    controls=read(d/'initial.audit.json')['arms']
    if prepared: controls=audit(d,'confirm',['original','trained','base','astra'])
    verify(d,controls)
    scores={k:counts(v) for k,v in controls.items()}
    if 'base' not in scores: raise ValueError('invalid base')
    base=read(d/'base.json')
    first=outer_prompt(base,scores['base'],None)
    (d/'first.txt').write_text(first)
    choice=infer(d,BASE,ANCHOR,d/'first.txt','first_action')
    candidate=construct(d,'first',BASE,'base',choice,ANCHOR)
    if not candidate:
        return dict(scores=scores,stop='invalid first action',incumbent=ANCHOR)
    parent,sha=candidate
    program=infer(d,parent,sha,d/'inner.txt','first',True)
    evaluate(d,'first')
    if not program:
        return dict(scores=scores,stop='invalid first program',incumbent=ANCHOR)
    paired=audit(d,'first',['base','first'])
    scores['first']=counts(paired['first'])
    if counts(paired['base'])!=scores['base']: raise ValueError('base changed')
    verify(d,paired)
    accepted=paired['first']['adapter']!=paired['base']['adapter'] and improves(scores['first'],scores['base'])
    save(d/'gate1.json',dict(scores=scores,accepted=accepted,diagnostic_descendants=not accepted))
    second=outer_prompt(read(d/'first.json'),scores['first'],
        dict(action=choice,program=base['program'],scores=scores['base']))
    prompt=d/'second.txt'
    prompt.write_text(second)
    tasks={}
    authors=dict(self2=sha,teacher2=ANCHOR,astra2='gpt-6.3-astra',random2='random:11')
    with ThreadPoolExecutor(3) as patches, ThreadPoolExecutor(2) as sims:
        remote=patches.submit(astra,second,d/'astra2_action.json',True)
        own=infer(d,parent,sha,prompt,'self2_action')
        tasks['self2']=patches.submit(construct,d,'self2',parent,'first',own,sha)
        if own:
            tasks['random2']=patches.submit(construct,d,'random2',parent,'first',own,authors['random2'])
        frozen=infer(d,BASE,ANCHOR,prompt,'teacher2_action')
        for name,action in [('teacher2',frozen),('astra2',remote.result())]:
            tasks[name]=patches.submit(construct,d,name,parent,'first',action,authors[name])
        jobs={}
        for name in BRANCHES:
            if name not in tasks: continue
            child=tasks[name].result()
            if not child: continue
            infer(d,*child,d/'inner.txt',name)
            jobs[name]=sims.submit(evaluate,d,name)
        for job in jobs.values(): job.result()
    names=[n for n in [*controls,'first',*BRANCHES] if (d/n/'receipt.json').exists()]
    records=audit(d,'final',names)
    verify(d,records)
    final={n:counts(row) for n,row in records.items()}
    if any(final[n]!=scores[n] for n in scores): raise ValueError('scores changed')
    decisions={}
    for name in BRANCHES:
        passed=name in final and records[name]['adapter']!=records['first']['adapter'] and improves(final[name],final['first'])
        decisions[name]=dict(valid=name in final,improved=passed,eligible=accepted and passed,
            unchanged=name in final and records[name]['adapter']==records['first']['adapter'])
    incumbent=sha if accepted else ANCHOR
    if decisions['self2']['eligible']: incumbent=read(d/'self2.json')['checkpoint']
    return dict(scores=final,decisions=decisions,self_incumbent=incumbent,release=False)

if __name__=='__main__':
    d=Path(sys.argv[1]).resolve()
    os.environ['OMP_NUM_THREADS']='5'
    try:
        result=run(d,sys.argv[2:]==['--prepared-controls'])
        if read(d/'design.json')['code']!=sources(): raise ValueError('source drift')
        save(d/'summary.json',result)
        print(json.dumps(result))
    except Exception as error:
        if d.is_dir() and not (d/'summary.json').exists() and not (d/'blocker.json').exists():
            save(d/'blocker.json',dict(error=str(error)))
        raise
