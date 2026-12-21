"""Independent paired Lift cohorts for the recursive editor pilot."""
import sys
from pathlib import Path
import random
import math
import lift_cases as lc
import lift_cases_eval as ev

PANELS = {
    'train': dict(d5=[21, 14, 1], d6=[-18, 20, -2], d7=[15, -24, 3], d8=[-24, -13, -1]),
    'gate': dict(g1=[-19, 16, 3], g2=[20, -16, -2], g3=[23, 15, 2], g4=[0, 0, 0]),
    'probe': dict(p1=[-17, -19, 1], p2=[13, 22, -3], p3=[-25, 15, -2], p4=[0, 0, 0])
}
IDS = [k for panel in PANELS.values() for k in panel]


def seeds(case, test=False):
    start = 1500 + 16 * IDS.index(case) + 8 * int(test)
    return list(range(start, start + 8))


def counterfactuals(d):
    rng = random.Random(845)
    actions = {k: {} for k in ('half', 'reverse', 'random_robot')}
    for row in lc.load(d/'cases.json'):
        v = row['correction']
        draw = [rng.gauss(0, 1) for _ in v]
        scale = math.hypot(*v.values()) / math.hypot(*draw)
        for name, factor in [('half', .5), ('reverse', -1)]:
            actions[name][row['id']] = {k: factor*x for k, x in v.items()}
        actions['random_robot'][row['id']] = dict(zip(v, (x*scale for x in draw)))
    lc.save(d/'contrasts.json', actions)
    ev.evaluate(d, d/'contrasts.json', d/'feedback', 'dev')


def main(root, stage):
    root.mkdir(exist_ok=True)
    lc.seeds = ev.seeds = seeds
    panels = PANELS if stage == 'prepare' else [stage]
    for name in panels:
        lc.SHIFTS = PANELS[name]
        d = root/name
        if stage == 'prepare':
            lc.prepare(d)
            if name == 'train':
                counterfactuals(d)
        else:
            if name == 'train':
                raise ValueError('development evidence is immutable')
            ev.evaluate(d, d/'actions.json', d/'evaluation', 'transfer')


if __name__ == '__main__':
    main(Path(sys.argv[1]), sys.argv[2])
