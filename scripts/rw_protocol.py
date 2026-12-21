"""Pure protocol for the Lift counterfactual pilot."""
import json
import random

LEVELS = (-1, -.5, 0, .5, 1)
LETTERS = 'ABCDE'
KEYS = ('d5', 'd6', 'd7', 'd8')
ARMS = ('base', 'q1', 'self', 'parent', 'teacher', 'blind', 'fixed', 'random', 'noise')
TRAIN = (0, 1, 2, 3)
GATE = (4, 5, 6, 7)
PROBE = (8, 9, 10, 11)
# Distinct permutations chosen independently from any model outputs.
import itertools
ORDERS = random.Random(719).sample(list(itertools.permutations(LEVELS)), 12)


def question(prompt, i):
    header, data = prompt.split('Supply only', 1)
    if i % 2:
        header = header.replace('b0_new = b0 + W0', 'b0_new = b0 - W0')
    return (header.split('Maximize target')[0] +
            'Maximize the lesser of target and source success. On a tie prefer smaller edits. '
            'If already healthy, do nothing. Choose a multiplier m for [dx,dy,dz] = '
            'm * (source initial_xyz_m minus target initial_xyz_m). '
            'The compiler does the arithmetic. Answer only one letter. ' +
            json.dumps(dict(zip(LETTERS, ORDERS[i]))) + ' Logs ' + data[data.index('{'):])


def letter(i, physical):
    return LETTERS[ORDERS[i].index((-1 if i % 2 else 1)*physical)]


def action(prompt, i, choice):
    if choice is None:
        return None
    if choice not in tuple(LETTERS):
        raise ValueError('invalid operator')
    data = json.loads(prompt[prompt.index('{'):])
    m = ORDERS[i][LETTERS.index(choice)] * (-1 if i % 2 else 1)
    a, b = (data[k]['initial_xyz_m'] for k in ('source', 'target'))
    return {k: m*(s-t) for k, s, t in zip(('dx','dy','dz'), a, b, strict=True)}


def parse(raw, outer):
    if not outer:
        return raw.strip() if raw.strip() in tuple(LETTERS) else None
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError('duplicate')
        return dict(items)
    try:
        obj = json.loads(raw, object_pairs_hook=unique)
    except ValueError:
        return None
    if (type(obj) is dict and set(obj) == set(KEYS) and
            all(type(v) in (int,float) and .25 <= v <= 1.5 for v in obj.values())):
        return obj
    return None


def evidence(report):
    if report['split'] != 'dev' or report['n'] != 8:
        raise ValueError('training evidence only')
    out = {}
    for k in KEYS:
        scores = {}
        for arm in ('half','analytic','original','reverse','random_robot'):
            r = report['arms'][arm][k]
            scores[arm] = [r['target'], r['source']]
        if min(scores['half']) <= max(min(scores[a]) for a in scores if a != 'half'):
            raise ValueError('half not uniquely supported')
        out[k] = scores
    return out


def decision(child, parent):
    # A necessary development screen only. Never promotes a scientific checkpoint.
    return (child['valid'] == 4 and child['abstain'] and child['source'] >= parent['source']
            and child['target'] > parent['target'])
