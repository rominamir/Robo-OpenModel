"""Fixed Lift cohorts for full-program teaching. One batch per directory."""
import argparse
from contextlib import contextmanager
from pathlib import Path
import os
from unittest.mock import patch
import al_sim as sim
from lift_cases import load, save, actor, ACTOR, sha, np

CASES = {
    'd1': ('sensor', 0, .03), 'd2': ('sensor', 0, -.03),
    'd3': ('motor', 0, .52), 'd4': ('motor', 0, -.52),
    'h1': ('sensor', 1, .029), 'h2': ('sensor', 1, -.029),
    'h3': ('motor', 1, .48), 'h4': ('motor', 1, -.48),
    'h5': ('healthy', 0, 0.)
}
legacy_episode, legacy_verify, legacy_design = sim.episode, sim.verify, sim.design


def seeds(case, split):
    if case not in CASES or split not in ('practice','test'):
        raise ValueError('unknown case or split')
    start = 5000+40*list(CASES).index(case)
    size = 6 if case.startswith('d') else 12
    return list(range(start,start+4) if split=='practice' else range(start+20,start+20+size))


@contextmanager
def configure(case):
    kind, axis, delta = CASES[case]
    sensor = np.zeros(3)
    motor = np.zeros(7)
    if kind=='sensor':
        sensor[axis] = delta
    if kind=='motor':
        motor[axis] = delta
    with patch.multiple(sim,SENSOR=sensor,MOTOR=motor):
        yield kind


def episode(task):
    case,role,seed,weights = task
    with configure(case) as kind:
        return legacy_episode((kind,role,seed,weights))


def verify(row, weights, case, role, ids):
    with configure(case) as kind:
        return legacy_verify(row,weights,kind,role,ids)


def design(d):
    spec = legacy_design(d)
    spec['files']['pt_sim.py'] = sha(__file__)
    spec['cases'] = {case:list(CASES[case]) for case in spec['actors']}
    if spec['split'] != ('practice' if d.name=='practice' else 'test'):
        raise ValueError('wrong split')
    if d.name=='practice' and (set(spec['actors'])!=set(CASES) or
            any(arms!={'original':sha(ACTOR)} for arms in spec['actors'].values())):
        raise ValueError('non-original practice')
    return spec


def main(root, name, audit=False):
    if not name.isascii() or not name.replace('-','').replace('_','').isalnum():
        raise ValueError('batch name')
    d = root/name
    actor()
    if not audit:
        if name=='practice':
            d.mkdir(parents=True)
            save(d/'inputs.json',{case:{'original':os.path.relpath(ACTOR,d)} for case in CASES})
        with (d/'split.txt').open('x') as stream:
            stream.write('practice' if name=='practice' else 'test')
    with patch.multiple(sim,seeds=seeds,episode=episode,verify=verify,design=design):
        if not audit:
            sim.execute(d)
        report = sim.audit(d)
        if load(d/'report.json')!=report:
            raise ValueError('report mismatch')
    print({k:{n:[v['target']['success'],v['source']['success']] for n,v in arms.items()}
           for k,arms in report.items()})


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('name')
    parser.add_argument('--audit',action='store_true')
    main(**vars(parser.parse_args()))
