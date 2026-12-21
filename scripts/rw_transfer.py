"""Frozen Lift editors on six reused ALTER ss0 practice scenarios."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
STATS = ROOT/'artifacts/operator-001/stats.json'
STATS_PIN = '8a0f24bc1692e1ffa252484d60318abc1849c0a25513f2218c074bf5f3be4cd7'


def simulator():
    # Legacy drivers set both devices to 0 in a single environment update.
    import alter_rollout
    import recursive_audit
    update = os.environ.update

    def select(*args, **kwargs):
        if 'CUDA_VISIBLE_DEVICES' in kwargs:
            kwargs.update(CUDA_VISIBLE_DEVICES='1', MUJOCO_EGL_DEVICE_ID='1')
        update(*args, **kwargs)

    driver = {'simulate': alter_rollout, 'audit': recursive_audit}[sys.argv.pop(1)]
    with patch.object(os.environ, 'update', select):
        driver.main()


if __name__ == '__main__' and sys.argv[1] in ('simulate', 'audit'):
    simulator()
    sys.exit(0)

import lift_editor as lift
import operator_study as op
from recursive_study import counts
from rw_protocol import ARMS
from wsp.common import digest

read, save = lift.read, lift.save


def frozen(source):
    lock = read(source/'freeze.json')
    arms, hashes = lock['arms'], lock['hashes']
    if ('base' not in arms or arms['base'] is not None or len(arms) < 2
            or any(not re.fullmatch('[a-zA-Z][a-zA-Z0-9_-]{0,40}', a) or
                   a in ('astra', 'solver', 'original', 'trained', 'design', 'summary', 'decisions')
                   for a in arms)):
        raise ValueError('arm names')
    for f, pin in hashes.items():
        if not (source/f).resolve().is_relative_to(source.resolve()) or digest(source/f) != pin:
            raise ValueError('frozen input '+f)
    for f in arms.values():
        if f is not None and (f not in hashes or not f.endswith('.safetensors')
                              or str(Path(f).with_suffix('.json')) not in hashes):
            raise ValueError('unbound checkpoint')
    return arms


def design(source):
    if digest(STATS) != STATS_PIN:
        raise ValueError('practice prompt drift')
    drivers = ['rw_transfer', 'rw_protocol', 'operator_study', 'operator_panel', 'lift_editor', 'recursive_robot',
               'recursive_panel', 'recursive_study', 'alter_rollout', 'recursive_audit',
               'recursive_eval', 'recursive_inference', 'alter_editor_pilot']
    arms = frozen(source)
    if set(arms) != set(ARMS):
        raise ValueError('missing or extra frozen editors')
    return dict(scope='reused ss0 operator practice, unique adapter execution, no promotion',
                freeze=digest(source/'freeze.json'), arms=arms, base=lift.ANCHOR,
                files={n:digest(ROOT/'scripts'/(n+'.py')) for n in drivers},
                ids=op.IDS, solver=op.CONTROL, subscription_requests=1, max_new_tokens=160,
                max_episodes=6*(2+len(arms)), prompt=op.PROMPT+json.dumps(read(STATS),sort_keys=True))


def infer(d, source, spec):
    import torch
    prompt = spec['prompt']
    save(d/'solver.json', dict(program=op.CONTROL))
    with patch.object(op.editor, 'parse', op.parse):
        op.editor.astra(prompt, d/'astra.json', False)
    m, tok = lift.load_model()
    inputs = tok(lift.wrap(tok,prompt), return_tensors='pt').to('cuda')
    for arm, filename in spec['arms'].items():
        if filename:
            param, original = lift.apply(m, source/filename)
        try:
            with torch.inference_mode():
                ids = m.generate(**inputs, do_sample=False, max_new_tokens=spec['max_new_tokens'])
                n = inputs.input_ids.shape[1]
                answer = ids[0,n:]
                program = op.parse(tok.decode(answer,skip_special_tokens=True),False)
            save(d/(arm+'.json'), dict(program=program, input_tokens=n, generated_tokens=len(answer),
                 base=lift.ANCHOR, patch=digest(source/filename) if filename else None))
        finally:
            if filename:
                with torch.no_grad():
                    param.copy_(original)
                    if not torch.equal(param,original):
                        raise ValueError('restore failed')


def identity(d, arm, program):
    folder = d/(arm+'.adapter')
    meta = read(folder/'wsp_edit.json')
    model = digest(folder/'adapter_model.safetensors')
    if (meta['params'] != program or meta['sha256'] != model or
            meta['compiler_sha256'] != digest(ROOT/'scripts/operator_panel.py')):
        raise ValueError('compiled adapter mismatch')
    return (model, tuple(sorted((p.name,digest(p)) for p in folder.iterdir()
                                 if p.name not in ('wsp_edit.json','adapter_model.safetensors'))))


def replay(d, arm):
    args = ['--output',d/arm,'--arm',arm,'--adapter',d/(arm+'.adapter')]
    for case in op.IDS:
        args.extend(['--episode-id',case])
    dispatch(d, arm, 'simulate', args)


def dispatch(d, name, stage, args):
    with (d/(name+'.log')).open('x') as f:
        subprocess.run([ROOT/'.venv-sim/bin/python', __file__, stage, *args],
                       cwd=ROOT, check=True, timeout=750, stdout=f, stderr=f)


def run(d, source):
    start = time.monotonic()
    spec = design(source)
    d.mkdir(exist_ok=False)
    save(d/'design.json',spec)
    subprocess.run([sys.executable,__file__,'infer',d,source], check=True, timeout=480)
    names = ['solver','astra',*spec['arms']]
    decisions = {a:read(d/(a+'.json')) for a in names}
    save(d/'decisions.json',decisions)
    valid = {a:v['program'] for a,v in decisions.items() if v['program'] is not None}
    unique, aliases = {}, {}
    with ThreadPoolExecutor(3) as pool:
        for arm, ok in zip(valid,pool.map(lambda a: op.compile_arm(d,a), valid),strict=True):
            if not ok:
                raise ValueError(arm)
            aliases[arm] = unique.setdefault(identity(d,arm,valid[arm]),arm)
    print('fresh arms and aliases',aliases,flush=True)
    receipt = dict(aliases=aliases, decisions=digest(d/'decisions.json'),
         design=digest(d/'design.json'), adapters={a:key[0] for key,a in unique.items()})
    save(d/'rollouts.json',receipt)
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(lambda a: replay(d,a), unique.values()))
    report = d/'audit.json'
    dispatch(d,'audit','audit',[report,*(d/a for a in unique.values())])
    rows = read(report)['arms']
    if read(d/'rollouts.json') != receipt or read(d/'decisions.json') != decisions:
        raise ValueError('receipt drift')
    if set(rows)!=set(unique.values()) or spec != design(source) or read(d/'design.json')!=spec:
        raise ValueError('coverage or protocol drift')
    for a, representative in aliases.items():
        if (read(d/(a+'.json'))!=decisions[a] or
                identity(d,a,valid[a])!=identity(d,representative,valid[representative]) or
                rows[representative]['adapter']!=identity(d,a,valid[a])[0]):
            raise ValueError(a)
    results = dict(freeze=spec['freeze'], decisions=decisions, representatives=aliases,
                   scores={a:counts(rows[r]) for a,r in aliases.items()}, audit=digest(report),
                   invalid=sorted(set(names)-set(valid)), episodes=len(rows)*6,
                   seconds=time.monotonic()-start, lock=digest(d/'rollouts.json'))
    save(d/'summary.json',results)
    print(json.dumps(results,indent=2))


if __name__ == '__main__':
    os.environ.update(CUDA_VISIBLE_DEVICES='1',MUJOCO_EGL_DEVICE_ID='1',OMP_NUM_THREADS='5',
                      OPENBLAS_NUM_THREADS='1')
    stage, d, source = sys.argv[1], Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve()
    if stage=='infer' and design(source)==read(d/'design.json'):
        infer(d,source,read(d/'design.json'))
    elif stage=='run':
        run(d,source)
    else:
        raise ValueError(stage)
