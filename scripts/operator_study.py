"""Compare a fixed solver with matched Qwen and Astra selection of group operators."""
from pathlib import Path
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from operator_panel import CONTROL, validate
import recursive_inference as editor
from recursive_eval import read, audit
from recursive_panel import ROOT, IDS, simulate
from wsp.common import digest

ARMS = ('fixed','base','self2','astra2','astra')
PROMPT = """Edit the S LoRA adapter for a pi0.5 LIBERO robot picking a black bowl and placing it on a plate after a position swap. Maximize success on new layouts and retain old spatial and other skills. Select independently for attention, feedforward, time from keep (unchanged S), remove (zero S), balance (fit S on new, suppress prior equally), spatial (emphasize old spatial tier), preserve (quarter prior penalty). Last three solve for A with B fixed, ridge 0.01. Action projections fixed. Rows give median normalized squared response [new deviation from S, residual all prior, residual old spatial]. Lower is better for all three. These are module measurements, not rollout rewards. Return only JSON with exactly three keys attention, feedforward, time mapping to operation names. No tools. Measurements """


def parse(raw, outer):
    def pairs(items):
        if len(dict(items)) != len(items):
            raise ValueError('duplicate')
        return dict(items)
    try:
        obj = json.loads(raw, object_pairs_hook=pairs)
        validate(obj)
        return obj
    except ValueError:
        return None


def design(d, dev):
    arms = {'base': (str(editor.BASE), editor.ANCHOR)}
    for k in ('self2', 'astra2'):
        r = read(dev/(k+'.weights.manifest.json'))
        if r['original_sha256'] != editor.ANCHOR:
            raise ValueError(k)
        arms[k] = (r['candidate_path'],r['candidate_sha256'])
    files = ['scripts/'+s+'.py' for s in ('recursive_inference','alter_editor_pilot','operator_panel',
             'recursive_robot','operator_study','recursive_eval','recursive_panel','alter_rollout','recursive_audit')]
    return dict(checkpoints=arms,scope='ss0 development reused panel, no promotion',ids=IDS,
                arms=ARMS, fixed=CONTROL, prompt=PROMPT+json.dumps(read(d/'stats.json'),sort_keys=True),
                files={p:digest(ROOT/p) for p in files},max_episodes=30,subscription_requests=1)


def inference(d, name):
    spec = read(d/'design.json')
    prompt = spec['prompt']
    out = d/(name+'.json')
    with patch.object(editor,'parse',parse), patch.object(editor,'PROMPT',prompt):
        if name=='fixed':
            editor.save(out,dict(program=CONTROL))
        elif name=='astra':
            editor.astra(prompt,out,False)
        else:
            editor.generate(*spec['checkpoints'][name],prompt,out)


def compile_arm(d, name):
    program = read(d/(name+'.json'))['program']
    if program is None:
        return False
    src = d/(name+'.program.json')
    editor.save(src,program)
    subprocess.run([ROOT/'.venv-alter/bin/python',ROOT/'scripts/operator_panel.py',d/(name+'.adapter'),src],
                   env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),timeout=240,check=True)
    return True


def run(d, stage, dev):
    if stage=='prepare':
        d.mkdir(exist_ok=False)
        subprocess.run([ROOT/'.venv-alter/bin/python',ROOT/'scripts/operator_panel.py',d/'stats.json'],
                       env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),timeout=300,check=True)
    if stage in ('prepare','register'):
        editor.save(d/'design.json',design(d,dev))
        return
    if read(d/'design.json') != json.loads(json.dumps(design(d,dev))):
        raise ValueError('protocol drift')
    if stage=='infer':
        for name in ARMS:
            with (d/(name+'.infer.log')).open('x') as f:
                subprocess.run([sys.executable,__file__,d,name,dev],check=True,timeout=360,stdout=f,stderr=f)
    elif stage=='compile':
        for name in ARMS:
            compile_arm(d,name)
    elif stage=='simulate':
        names=[n for n in ARMS if read(d/(n+'.json'))['program'] is not None]
        with ThreadPoolExecutor(2) as pool:
            list(pool.map(lambda n: simulate(d,n,d/(n+'.adapter')), names))
        rows=audit(d,'final',[dev/'original',dev/'trained',*names])
        for name in names:
            adapter=d/(name+'.adapter')
            if (digest(adapter/'adapter_model.safetensors')!=rows[name]['adapter'] or
                read(adapter/'wsp_edit.json')['params']!=read(d/(name+'.json'))['program']):
                raise ValueError(name)
        from recursive_study import counts
        editor.save(d/'summary.json',dict(scores={k:counts(r) for k,r in rows.items()},
                    invalid=sorted(set(ARMS)-set(names))))
    elif stage in ARMS:
        inference(d,stage)
    else:
        raise ValueError(stage)


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve(),sys.argv[2],Path(sys.argv[3]).resolve())
