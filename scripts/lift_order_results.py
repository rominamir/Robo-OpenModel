"""Verify saved decisions and paired rollout files for withheld option orders."""
import json
import sys
from pathlib import Path
from lift_editor import sha, read, save, execute
from lift_contrast import convert


def summarize(d):
    sim = d / 'simulation'
    design = read(d/'design-order.json')
    patch = read(d/'balanced.json')
    report = read(sim/'report.json')
    lock = read(sim/'lock.json')
    actions = read(d/'actions.json')
    replies = read(d/'responses.json')
    prompts = {r['id']: r['prompt'] for r in read(d/'cases.json')}
    if (report['lock'] != sha(sim/'lock.json') or lock['inputs'] != sha(d/'actions.json')
            or report['n'] != 8 or report['split'] != 'transfer'
            or design['panel'] != sha(d/'cases.json') or patch['design'] != sha(d/'design-order.json')
            or patch['sha256'] != sha(d/'balanced.safetensors')
            or design['test'] != [1, 3] or design['train'] != [0, 2, 4, 5]
            or len(prompts) != 4):
        raise ValueError('inconsistent experiment')
    for f, h in read(d/'manifest.json').items():
        if sha(d/f) != h:
            raise ValueError(f)
    editors = ('base', 'dual', 'balanced')
    expected = {f'{e}_{i}_{s}' for e in editors for i in design['test'] for s in ('plus', 'minus')}
    if set(actions) != expected or set(replies) != expected or set(report['arms']) != expected | {'original', 'analytic'}:
        raise ValueError('incomplete arms')
    rows = {}
    for name, cases in report['arms'].items():
        if cases.keys() != prompts.keys():
            raise ValueError(name)
        scores = dict(target=0, source=0, correct=0, invalid=0)
        for k, row in cases.items():
            if name in actions:
                op = replies[name][k]['op']
                neg = name.endswith('minus')
                program = execute(prompts[k], op) if op else None
                if neg:
                    program = convert(program)
                if actions[name][k] != program or program != lock['programs'][name][k]:
                    raise ValueError('action mismatch')
                scores['correct'] += int(op == ('target-source' if neg else 'source-target'))
                if program is None:
                    if row is not None:
                        raise ValueError('unexpected rollout')
                    scores['invalid'] += 1
                    continue
            for role in ('target', 'source'):
                flags = row['successes'][role]
                if (len(flags) != 8 or sum(flags) != row[role] or
                        sha(sim/name/k/(role+'.npz')) != row['files'][role]):
                    raise ValueError('outcome mismatch')
                scores[role] += row[role]
        rows[name] = scores if name in actions else {k: scores[k] for k in ('target','source')}
    totals = {e: {k: sum(rows[a][k] for a in expected if a.startswith(e+'_'))
                  for k in ('target','source','correct','invalid')} for e in editors}
    if report['episodes'] != 16 * (4 * len(rows) - sum(v['invalid'] for v in totals.values())):
        raise ValueError('episode mismatch')
    return dict(episodes=report['episodes'], report_hash=sha(sim/'report.json'), totals=totals,
                variants=rows, decisions=replies, design=design, patch=patch)


if __name__ == '__main__':
    result = summarize(Path(sys.argv[1]))
    save(Path(sys.argv[2]), result)
    print(json.dumps([result['totals'], result['variants']]))
