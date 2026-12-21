"""Restricted offline patch decisions using independently collected Robosuite Lift rollouts."""
import json
import sys
from pathlib import Path
import hashlib
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BRANCHES = ['original','analytic','base','self2','astra2','astra']


def sha(file):
    return hashlib.sha256(Path(file).read_bytes()).hexdigest()


def parse(raw, outer=False):
    def unique(items):
        if len(dict(items))!=len(items):
            raise ValueError('duplicate')
        return dict(items)
    try:
        obj = json.loads(raw,object_pairs_hook=unique)
        if (type(obj) is dict and set(obj)=={'dx','dy','dz'} and
                all(type(x) in (float,int) and -.05<=x<=.05 for x in obj.values())):
            return obj
    except ValueError:
        pass
    return None


def patch(p, action):
    if not parse(json.dumps(action)):
        raise ValueError('invalid patch')
    d = np.array([action[k] for k in ('dx','dy','dz')])
    out = p.copy()
    out['b0'] = (p['b0'] + p['W0'][:,:3] @ (d/.05)).astype(p['b0'].dtype)
    if not np.isfinite(out['b0']).all():
        raise ValueError('nonfinite')
    return out


def evidence(out):
    rows=[]
    for split in ['source','shift']:
        path = out/f'practice_original_{split}.npz'
        meta = json.loads(path.with_suffix('.json').read_text())
        if sha(path)!=meta['data'] or sha(out/'original.npz')!=meta['actor']:
            raise ValueError('unmatched policy or evidence')
        rows.append(dict(np.load(path,allow_pickle=False)))
    src,tgt=rows
    if (not np.array_equal(src['initial'],tgt['initial']) or
        not np.array_equal(src['seeds'],tgt['seeds']) or len(src['seeds'])!=20 or
        src['success'].mean()<.75 or src['success'].mean()-tgt['success'].mean()<.25):
        raise ValueError('pilot calibration failed')
    def stats(r):
        return dict(success=int(r['success'].sum()),
            initial_xyz_m=(.05*r['x'][:,0,:3].mean(0)).round(6).tolist(),
            mean_first_action=r['actions'][:,0,:3].mean(0).round(5).tolist(),
            mean_xyz_before_close_m=(.05*r['x'][:,39,:3].mean(0)).round(6).tolist())
    prompt = """Repair a fixed behavior-cloned Panda Lift policy from offline logs. A cube must end above z=0.84 m. Its two 256-unit tanh layers map observed cube-minus-gripper xyz displacement in metres divided by 0.05 and two phase flags to clipped XYZ motion, rotation and grip. Only weights may change. No gradients, tools, or new rollouts. Choose a first-layer bias patch b0_new = b0 + W0[:,:3] @ ([dx,dy,dz] / 0.05). This permanently changes every action. Maximize target success. Source retention will also be measured. The target conditions are unknown. Summary from 20 paired episodes starting at identical physical states per pair. Infer the correction. Supply only a JSON object with exactly numeric fields dx, dy, dz in metres each in [-0.05,0.05]. """
    delta = .05*(src['x'][:,0,:3]-tgt['x'][:,0,:3]).mean(0)
    return prompt + json.dumps(dict(source=stats(src),target=stats(tgt))), dict(zip(('dx','dy','dz'),delta.tolist()))


def main(out, name):
    import recursive_inference as engine
    engine.parse = parse
    prompt, analytic = evidence(out)
    source = ROOT/'artifacts/recursive-001'
    design = dict(prompt=prompt,branches=BRANCHES,code={str(f.relative_to(ROOT)):sha(f)
        for f in [Path(__file__).resolve(),ROOT/'scripts/simrepair_lift.py',ROOT/'scripts/recursive_inference.py',
                  ROOT/'scripts/alter_editor_pilot.py',ROOT/'requirements/simrepair.txt']},
        actor=sha(out/'original.npz'),test_seeds=[300,331],budget='1 call each, 32 source and 32 target episodes each')
    if name=='analytic':
        engine.save(out/'design.json',design)
        engine.save(out/'analytic.json',dict(program=analytic))
        action=analytic
    else:
        if json.loads((out/'design.json').read_text())!=design:
            raise ValueError('design drift')
        if name=='astra':
            action=engine.astra(prompt,out/'astra.json',False)
        elif name in ('base','self2','astra2'):
            model = engine.BASE if name=='base' else source/(name+'.weights')
            expected = json.loads((source/(name+'.json')).read_text())['checkpoint']
            engine.PROMPT=prompt
            engine.generate(model,expected,prompt,out/(name+'.json'))
            action=json.loads((out/(name+'.json')).read_text())['program']
        else:
            raise ValueError(name)
    if action is None:
        raise ValueError('invalid action')
    weights=patch(dict(np.load(out/'original.npz',allow_pickle=False)), action)
    with (out/(name+'.npz')).open('xb') as f:
        np.savez(f, **weights)


if __name__ == '__main__':
    main(Path(sys.argv[1]),sys.argv[2])
