"""Read-only paired Lift audit. Replays actor inference, not simulator dynamics."""
from pathlib import Path
import sys
import json
import math
import random
from rw_cases import PANELS, seeds
import lift_cases as lc
import lift_cases_eval as ev
from lift_cases import np, load, sha


def require(ok, label):
    if not ok:
        raise ValueError(str(label))


def separation():
    seen_seeds, shifts, cases = set(), set(), set()
    for panel in PANELS.values():
        for case, shift in panel.items():
            require(case not in cases and (not any(shift) or tuple(shift) not in shifts), case)
            cases.add(case)
            shifts.add(tuple(shift))
            for test in (False, True):
                ids = seeds(case, test)
                require(len(set(ids)) == len(ids) == 8 and not seen_seeds.intersection(ids), ids)
                seen_seeds.update(ids)


def trajectory(row, weights, ids):
    shapes = {'initial': (8, 32), 'x': (8, 100, 5), 'actions': (8, 100, 7),
              'z': (8, 100), 'success': (8,), 'seeds': (8,)}
    require(set(row) == set(shapes), 'trajectory schema')
    for key, shape in shapes.items():
        require(row[key].shape == shape and np.isfinite(row[key]).all(), key)
    require(row['seeds'].dtype.kind in 'iu' and np.array_equal(row['seeds'], ids), 'seeds')
    require(row['success'].dtype == bool and
            np.array_equal(row['success'], row['z'][:, -1] > .84), 'success')
    x = row['x']
    for i, step in [(3, 40), (4, 60)]:
        require((x[:, :, i] == (np.arange(100) >= step)).all(), 'phase')
    for i in range(3):
        x = x @ weights[f'W{i}'].T + weights[f'b{i}']
        x = np.tanh(x) if i < 2 else np.clip(x, -1, 1)
    require(np.allclose(row['actions'], x, rtol=0, atol=1e-11), 'action replay')


def paired(folder, weights, ids, shift):
    rows = {}
    for role in ('source', 'target'):
        with np.load(folder/(role+'.npz'), allow_pickle=False) as src:
            rows[role] = dict(src)
        trajectory(rows[role], weights, ids)
    a, b = rows.values()
    require(np.array_equal(a['initial'], b['initial']), folder)
    diff = .05 * (b['x'][:, 0, :3] - a['x'][:, 0, :3])
    expected = np.zeros_like(diff)
    if any(shift):
        for i, seed in enumerate(ids):
            expected[i] = np.array(shift) / 1000 + np.random.default_rng(seed+5000).normal(0, .001, 3)
    require(np.allclose(diff, expected, rtol=0, atol=1e-12), 'sensor shift')
    return rows


def check_contrasts(actions, cases):
    require(set(actions) == {'half', 'reverse', 'random_robot'}, 'contrast coverage')
    rng = random.Random(845)
    for case, row in cases.items():
        v = row['correction']
        draw = [rng.gauss(0, 1) for _ in v]
        scale = math.hypot(*v.values()) / math.hypot(*draw)
        require(actions['random_robot'][case] == dict(zip(v, (z*scale for z in draw))), 'random')
        for name, factor in [('half', .5), ('reverse', -1)]:
            require(actions[name][case] == {k: factor*x for k, x in v.items()}, name)


def audit(root, name):
    separation()
    panel = PANELS[name]
    train = name == 'train'
    d = root/name
    dest = d/('feedback' if train else 'evaluation')
    inputs = d/('contrasts.json' if train else 'actions.json')
    split = 'dev' if train else 'transfer'
    base = lc.actor()
    design = dict(lc.design(), shifts_mm=panel, practice={c: seeds(c) for c in panel},
                  evaluation={c: seeds(c, True) for c in panel})
    require(load(d/'design.json') == design, 'panel design')
    paths = ['cases.json', 'design.json'] + [f'{c}/{r}.npz' for c in panel for r in ('source','target')]
    require(load(d/'manifest.json') == {p: sha(d/p) for p in paths}, 'practice manifest')
    data = load(d/'cases.json')
    require([r['id'] for r in data] == list(panel), 'case coverage')
    cases = {r['id']: r for r in data}
    prefix = load(lc.SOURCE/'design.json')['prompt'].split('{"source":')[0].replace('20 paired','8 paired')
    for case, row in cases.items():
        logs = paired(d/case, base, seeds(case), panel[case])
        xyz = .05 * (logs['source']['x'][:, 0, :3] - logs['target']['x'][:, 0, :3]).mean(0)
        require(row['split'] == split and row['correction'] == dict(zip(('dx','dy','dz'), xyz)), case)
        require(row['prompt'] == prefix + json.dumps({r: lc.stats(v) for r, v in logs.items()}), 'prompt')
    actions = load(inputs)
    programs = ev.programs(cases, actions)
    if train:
        check_contrasts(actions, cases)
    expected = dict(source=sha(d/'manifest.json'), inputs=sha(inputs), split=split,
                    programs=programs, code=sha(ev.__file__),
                    compiler=sha(Path(ev.__file__).with_name('simrepair_edit.py')),
                    seeds=design['evaluation'])
    require(load(dest/'lock.json') == expected, 'input lock')
    report = load(dest/'report.json')
    require(report['lock'] == sha(dest/'lock.json') and report['n'] == 8 and
            report['split'] == split and set(report['arms']) == set(programs), 'report header')
    ref = {}
    total = 0
    for arm, programs_by_id in programs.items():
        rows = report['arms'][arm]
        require(set(rows) == set(panel), arm)
        for case, program in programs_by_id.items():
            folder = dest/arm/case
            row = rows[case]
            if program is None:
                require(row is None and not folder.exists(), 'invalid program handling')
                continue
            weights = ev.patch(base, program)
            path = folder/'weights.npz'
            with np.load(path, allow_pickle=False) as stored:
                require(sha(path) == row['weights'] and set(stored) == set(weights), 'policy digest')
                for k, w in weights.items():
                    require(stored[k].dtype == w.dtype and np.array_equal(stored[k], w), k)
            logs = paired(folder, weights, seeds(case, True), panel[case])
            for role, values in logs.items():
                initial = values['initial']
                require(np.array_equal(ref.setdefault(case, initial), initial), 'unpaired arm')
                flags = values['success'].tolist()
                require(row['files'][role] == sha(folder/(role+'.npz')) and
                        all(type(b) is bool for b in row['successes'][role]) and
                        flags == row['successes'][role] and type(row[role]) is int and
                        sum(flags) == row[role], folder)
                total += len(flags)
    require(total == report['episodes'], 'episode count')
    return dict(report_sha256=sha(dest/'report.json'), evaluation=total, practice=16*len(panel))


if __name__ == '__main__':
    root = Path(sys.argv[1])
    print(json.dumps({k: audit(root, k) for k in sys.argv[2:] or PANELS}, indent=2))
