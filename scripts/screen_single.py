"""Self-WSP single-edit screen. Uses training data exclusively, no test selection."""
import argparse
import random
import sys
from pathlib import Path
import numpy as np

from selfwsp_editor import tensors, patch, restore, unit
from selfwsp_solver import load, questions, solve, sha, save
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wsp.paper_selection import SCALES, LEVELS, DATASETS


def draw(rng, params, scale):
    k = rng.choice(sorted(params))
    x = params[k]
    layout = rng.choice(['flat', 'columns', 'rows']) if x.ndim == 2 else 'flat'
    size = unit(x.shape, layout)
    op = 'normal' if scale is None else 'zero' if scale == 0 else 'scale'
    return dict(tensor=k, layout=layout, start=rng.randrange(size),
                count=min(size, rng.choice(LEVELS)), operation=op,
                value=1 if scale is None else scale)


def run(d, dataset, seed, batch, pilot):
    d.mkdir(exist_ok=False)
    per_op, size, limit, noise_draws, rescore, finalists = (
        (1,4,512,2,4,1) if pilot else (32,128,8192,46,512,8))
    start = DATASETS[dataset][0]
    data = questions(dataset)
    screen, more = data[start:start+size], data[:rescore]
    if len(screen)!=size or len(more)!=rescore:
        raise ValueError('missing examples')
    save(d/'plan.json', dict(dataset=dataset, seed=seed, per_op=per_op, questions=size,
         limit=limit, noise_draws=noise_draws, rescore=rescore, finalists=finalists, pilot=pilot,
         code={f:sha(Path(__file__).parent/f) for f in
               ['selfwsp_solver.py','selfwsp_editor.py','screen_single.py','../wsp/paper_selection.py']}))
    model,tok = load()
    params = tensors(model)
    original = {k:x.detach().clone() for k,x in params.items()}
    rng = random.Random(seed)
    def score(rows, s):
        results = solve(model,tok,rows,s,limit,batch)
        return dict(correct=sum(x['correct'] for x in results),
                    parsed=sum(x['prediction'] is not None for x in results),
                    unfinished=sum(x['unfinished'] for x in results))
    baseline = score(screen,seed)
    noise = [score(screen,seed+i+1) for i in range(noise_draws)]
    band = np.percentile([x['correct']-baseline['correct'] for x in noise],[5,95]).tolist()
    save(d/'baseline.json',dict(base=baseline, noise=noise, noise_interval_counts=band))
    candidates = []
    seen = set()
    for scale in SCALES:
        for _ in range(per_op):
            for _ in range(100):
                edit = draw(rng,params,scale)
                key = tuple(edit.values())
                if key in seen:
                    continue
                seen.add(key)
                s = rng.randrange(2**31)
                try:
                    before,delta = patch(params,original,[edit],s)
                except ValueError:
                    continue
                break
            else:
                raise RuntimeError('no valid perturbation')
            try:
                result = score(screen,seed)
            finally:
                restore(params,before)
            row = dict(edit=edit,seed=s,changed=delta,score=result,
                       gain=result['correct']-baseline['correct'])
            save(d/f'edit-{len(candidates):03d}.json',row)
            candidates.append(row)
    top = sorted(candidates,key=lambda x:-x['gain'])[:finalists]
    for row in top:
        before,_ = patch(params,original,[row['edit']],row['seed'])
        try:
            row['rescore'] = score(more,seed)
        finally:
            restore(params,before)
    save(d/'summary.json',dict(total=len(candidates),noise_interval_counts=band,
         above=sum(x['gain']>band[1] for x in candidates),
         below=sum(x['gain']<band[0] for x in candidates),
         finalists=sorted(top,key=lambda x:-x['rescore']['correct']),test_evaluations=0))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('out',type=Path)
    parser.add_argument('--dataset',choices=list(DATASETS),default='gsm8k')
    parser.add_argument('--seed',type=int,default=11)
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    run(args.out,args.dataset,args.seed,args.batch,args.pilot)
