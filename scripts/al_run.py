"""Fresh autonomous Lift traces. Two proposals, then one sealed paired test."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from unittest.mock import patch
import numpy as np
import torch
import recursive_inference as engine
from lift_editor import wrap, apply, load_model, sha, save, read, ROOT
import al_tensor as tensor

FROZEN = ROOT/'artifacts/rw-001'
PIN = '56177d3592a1b1382b1dad113756e292bd3512680ce866cfdebc26ee3059dbc3'
ACTOR = ROOT/'artifacts/simrepair-001/original.npz'
CASES = ('sensor','motor')
ARMS = ('base','q1','self','teacher','noise','random_gains','astra')
CPU = ROOT/'.venv-simrepair/bin/python'
FORMAT = """Policy repair for a simulated Panda arm lifting a cube. A successful episode ends with cube z above 0.84 m after 100 steps. Maximize the smaller of source and target successes, breaking ties by total successes. You have four practice pairs with identical starting states. A hidden fault affects the target system. A single edited policy will be evaluated on both systems.
Network: x = (observed cube minus gripper XYZ displacement in metres divided by 0.05, step>=40, step>=60). Two tanh layers h=tanh(W @ input + b), then clip(W2 @ h + b2,-1,1). Outputs are XYZ motion, three rotation commands, grip. Logs show averages of x before action, command 'action', actual 'applied', and cube z after action. No retraining, controller changes or external tools. Only fixed tensor edits.
Use zero-based tensor names like W1[5,:] for row 5, W1[:,3] for column 3, W1[2,3] or b1[0] for scalars, b1 or W1 for entire tensors. Shapes and actual values are supplied below.
"""
READ = """Inspection step. Choose 1 to 4 slices to examine, each at most 256 numbers. Return only a JSON array of selector strings. You will receive the values before proposing edits."""
WRITE = """Return only a JSON array of up to 12 sequential instructions. Allowed instructions are ["add",destination,number], ["set",destination,number], ["scale",destination,number] or ["axpy",destination,source,number] meaning destination += number * source for equal shapes. Select any layer. Use literal numbers in [-10,10], no arithmetic expressions. Absolute weight after each instruction <=4. Final maximum absolute change <=2 and global L2 change <=20. Empty array means unchanged. Each proposal starts from original weights. No markdown or explanation."""


def design():
    if sha(ACTOR)!='dd766ff48bf1ab2292224998eca402616ba026216e71051f0c72f8f99f08349c' or sha(FROZEN/'freeze.json')!=PIN:
        raise ValueError('immutable inputs')
    f = read(FROZEN/'freeze.json')
    for k,h in f['hashes'].items():
        if sha(FROZEN/k)!=h:
            raise ValueError(k)
    files = ('al_run','al_tensor','al_sim','lift_cases','simrepair_lift','lift_editor','recursive_inference','alter_editor_pilot')
    return dict(actor=sha(ACTOR),freeze=PIN,files={k:sha(Path(__file__).with_name(k+'.py')) for k in files},
                arms={a:f['arms'].get('random' if a=='random_gains' else a) for a in ARMS},cases=list(CASES),astra_budget=6,
                practice_pairs=4,test_pairs=12,selection='last proposal only, invalid excluded',
                tokens=[160,384,384],random_seed=1701,scope='controlled adaptation, no promotion')


def run_batch(d, name, policies):
    b = d/name
    b.mkdir()
    (b/'split.txt').write_text('test' if name=='test' else 'practice')
    save(b/'inputs.json',{case:{k:os.path.relpath(v,b) for k,v in arms.items()} for case,arms in policies.items()})
    with (b/'sim.log').open('x') as log:
        subprocess.run([CPU,ROOT/'scripts/al_sim.py',b],check=True,timeout=600,stdout=log,stderr=log)
    report = read(b/'report.json')
    print(name,{k:{a:[x['target']['success'],x['source']['success']] for a,x in arms.items()}
                for k,arms in report.items()},flush=True)
    return report


def context(original, baseline):
    descriptor = {k:dict(shape=list(v.shape),rms=float(np.sqrt(np.mean(v*v))),
                          first=v.flatten()[:5].astype(float).round(6).tolist()) for k,v in original.items()}
    return FORMAT+json.dumps(descriptor)+'\nOriginal practice results '+logs(baseline)+'\n'


def logs(row):
    return json.dumps({k:row[k] for k in ('source','target')},separators=(',',':'))


def request(d, arm, stage, text, m,t):
    out = d/(stage+'.json')
    save(d/(stage+'-prompt.json'),dict(text=text))
    if arm=='astra':
        with patch.object(engine,'parse',tensor.parse):
            return engine.astra(text,out,stage=='inspect')
    inputs = t(wrap(t,text),return_tensors='pt').to('cuda')
    n = inputs.input_ids.shape[1]
    y = m.generate(**inputs,do_sample=False,max_new_tokens=160 if stage=='inspect' else 384)[0,n:]
    result = tensor.parse(t.decode(y,skip_special_tokens=True),stage=='inspect')
    save(out,dict(program=result,input_tokens=n,output_tokens=len(y)))
    return result


def store_actor(path,actor):
    with path.open('xb') as f:
        np.savez(f,**actor)
    return path


def propose(d,case,arm,stage,m,t,original,baseline,prior):
    folder = d/case/arm
    start = context(original,baseline)
    if stage=='first':
        folder.mkdir(parents=True)
        selectors = request(folder,arm,'inspect',start+READ,m,t)
        try:
            inspection = tensor.inspect(original,selectors)
        except ValueError as e:
            inspection = dict(error=str(e))
        save(folder/'slices.json',inspection)
    prompt = start+'Inspection '+json.dumps(read(folder/'slices.json'))+'\n'
    if stage=='second':
        old = read(folder/'first.json')['program']
        previous = logs(prior[arm]) if arm in prior else json.dumps(read(folder/'first-state.json'))
        prompt += 'Previous proposal '+json.dumps(old)+'\nPractice result '+previous+'\nFinal attempt. Revise or repeat the complete program. '
    program = request(folder,arm,stage,prompt+WRITE,m,t)
    try:
        out,metrics = tensor.compile_patch(original,program)
    except ValueError as e:
        save(folder/(stage+'-state.json'),dict(invalid=str(e)))
        return None
    path = store_actor(folder/(stage+'.npz'),out)
    save(folder/(stage+'-state.json'),dict(**metrics,weights=sha(path)))
    return path


def controls(d,case,original,baseline,arms):
    folder = d/case
    arms['original'] = ACTOR
    source,target = [baseline[k] for k in ('source','target')]
    dx = np.array(source['initial_x'][:3])-target['initial_x'][:3]
    a = target['snapshots']['39']
    du = np.array(a['action'])-a['applied']
    for name,f in [('full',1.),('half',.5)]:
        out = {k:v.copy() for k,v in original.items()}
        out['b0'] += f*(original['W0'][:,:3]@dx)
        out['b2'] += f*du
        arms[name] = store_actor(folder/(name+'.npz'),out)
    if 'self' in arms:
        out,meta = tensor.randomize(original,dict(np.load(arms['self'])),1701+CASES.index(case))
        save(folder/'random.json',meta)
        arms['random'] = store_actor(folder/'random.npz',out)


@torch.inference_mode()
def run(d):
    start = time.monotonic()
    spec = design()
    d.mkdir()
    save(d/'design.json',spec)
    original = dict(np.load(ACTOR,allow_pickle=False))
    baseline = run_batch(d,'baseline',{k:{'original':ACTOR} for k in CASES})
    m,t = load_model()
    previous = {k:{} for k in CASES}
    for stage in ('first','second'):
        policies = {k:{} for k in CASES}
        for a,path in spec['arms'].items():
            if path:
                param,orig = apply(m,FROZEN/path)
            try:
                for k in CASES:
                    p = propose(d,k,a,stage,m,t,original,baseline[k]['original'],previous[k])
                    if p:
                        policies[k][a] = p
                    print(stage,k,a,read(d/k/a/(stage+'-state.json')),flush=True)
            finally:
                if path:
                    param.copy_(orig)
                    if not torch.equal(param,orig):
                        raise ValueError('restore')
        if spec!=design():
            raise ValueError('drift')
        previous = run_batch(d,stage,policies)
    for k in CASES:
        controls(d,k,original,baseline[k]['original'],policies[k])
    save(d/'lock.json',dict(design=sha(d/'design.json'),
         inputs={str(p.relative_to(d)):sha(p) for p in d.rglob('*') if p.is_file() and p.suffix in ('.json','.npz')},
         test={k:{a:sha(p) for a,p in v.items()} for k,v in policies.items()}))
    run_batch(d,'test',policies)
    save(d/'elapsed.json',dict(seconds=time.monotonic()-start))


if __name__=='__main__':
    run(Path(sys.argv[1]).resolve())
