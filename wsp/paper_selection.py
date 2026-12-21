"""Training-only selection and question-paired evaluation from Self-WSP, Apps B-C."""
import argparse
import json
from pathlib import Path

import numpy as np

from .common import digest

DATASETS = {'gsm8k': (3559, 1319, 2), 'math': (5737, 500, 4)}
LEVELS = (1, 4, 16, 64, 256, 1024, 4096, 16384, 65536, 131072)
SCALES = (0, .2, -.2, .5, -.5, -1, 2, -2, 3, -3, None)


def schedule(dataset):
    pool, test, samples = DATASETS[dataset]
    stages = {'shuffled': (48 if dataset=='math' else 24, [4, 6, 12], 1), 'ordered': (24, [8]*4, 1)}
    if dataset == 'math':
        stages['continued4'] = (24, [8]*4, 6)
    stages['continued8' if dataset == 'gsm8k' else 'continued12'] = (12, [8]*8, 3)
    return dict(dataset=dataset, practice_pool=pool, held_out_training=1536,
                test_questions=test, samples=samples, test_token_limit=32768,
                screen=dict(operations=11, per_operation=32, questions=128, tokens=8192,
                            rescore_top=8, rescore_questions=512),
                stages={k:dict(runs=r, budgets=b, parents=p, proposals_per_round=24,
                               n=32 if k=='shuffled' else 128, validation=256 if k=='shuffled' else 512,
                               gain=1 if k=='shuffled' else 3, streak=8 if k=='shuffled' else 6)
                        for k,(r,b,p) in stages.items()})


def _read(path):
    return json.loads(path.read_text())


def correct(rows, size):
    if len(rows)!=size or any(type(x['correct']) is not bool for x in rows):
        raise ValueError('invalid coverage')
    return sum(r['correct'] for r in rows)


def select(dirs, arm='self', top=3):
    """Rank one changed state per independent search run by validation gain only."""
    if top < 1 or arm not in ('self','random'):
        raise ValueError('selection request')
    selected, seeds, setting = [], set(), None
    for d in map(Path, dirs):
        plan=_read(d/'plan.json')
        seed=plan['seed']
        comparable={k:v for k,v in plan.items() if k not in ('seed','start','start_sha256')}
        if seed in seeds or (setting is not None and setting!=comparable):
            raise ValueError('duplicate seed or incompatible plans')
        seeds.add(seed)
        setting=comparable
        n=plan['validation']
        base=correct(_read(d/'baseline.json'),n)
        history=_read(d/'summary.json')[arm]
        if len(history)!=len(plan['budgets']):
            raise ValueError('incomplete run')
        best=None
        for i,row in enumerate(history):
            path=d/f'{arm}-{i}.safetensors'
            gain=correct(_read(d/f'{arm}-{i}-validation.json'),n)-base
            # Continued runs can carry the starting sparse state through a rejected round.
            if gain!=row['gain'] or (not row['changed'] and path.exists()):
                raise ValueError('state mismatch')
            if not path.exists() and row['changed'] and not (plan.get('start_sha256') and gain==0):
                raise ValueError('state mismatch')
            if path.is_file() and (best is None or gain>best['gain']):
                best=dict(seed=seed,round=i,gain=gain,path=str(path),sha256=digest(path))
        if best:
            selected.append(best)
    return sorted(selected,key=lambda r:(-r['gain'],r['seed']))[:top]


def paired(base, child, family, seed=11, draws=20000):
    """Rows are questions, columns are paired decoding samples. Input is binary correctness."""
    a,b=np.asarray(base),np.asarray(child)
    if (a.shape!=b.shape or a.ndim!=2 or min(a.shape)<1 or
        any(x.dtype.kind not in 'biu' or not np.isin(x,[0,1]).all() for x in (a,b)) or
        type(family) is not int or family<1 or draws<1000):
        raise ValueError('need paired binary matrices and a prespecified family size')
    diff=b.mean(1)-a.mean(1)
    rng=np.random.default_rng(seed)
    resampled=np.concatenate([rng.choice(diff,(min(256,draws-i),len(diff))).mean(1)
                              for i in range(0,draws,256)])
    q=.025/family
    return dict(n=len(diff),base=float(a.mean()),child=float(b.mean()),gain=float(diff.mean()),
                family=family,simultaneous_interval=np.quantile(resampled,[q,1-q]).tolist())


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('dirs',nargs='*')
    parser.add_argument('--arm',choices=['self','random'],default='self')
    parser.add_argument('--top',type=int,default=3)
    args=parser.parse_args()
    report=select(args.dirs,args.arm,args.top) if args.dirs else {k:schedule(k) for k in DATASETS}
    print(json.dumps(report,indent=2))
