"""Post hoc crossover of option orders on development observations only."""
from pathlib import Path
import sys
import torch
from rw_eval import check, apply, load_model, rp, read, save, sha, call


@torch.inference_mode()
def run(d):
    arms = check(d)
    prompts = {r['id']:r['prompt'] for r in read(d/'train/cases.json')}
    if set(prompts) != set(rp.KEYS):
        raise ValueError('development prompts only')
    m,t = load_model()
    report = {}
    for arm in ('base','q1','self','teacher'):
        if arms[arm]:
            param,original = apply(m,d/arms[arm])
        try:
            results = {}
            for k,p in prompts.items():
                results[k] = [call(m,t,rp.question(p,i))['program'] for i in range(12)]
            counts = {group:sum(out[i]==rp.letter(i,.5) for out in results.values() for i in indices)
                      for group,indices in [('seen',rp.TRAIN),('unseen',rp.GATE+rp.PROBE)]}
            report[arm] = dict(half=counts,choices=results)
            print(arm,counts,flush=True)
        finally:
            if arms[arm]:
                param.copy_(original)
    check(d)
    save(d/'order-check.json',dict(freeze=sha(d/'freeze.json'),code=sha(Path(__file__)),
           orders=rp.ORDERS,report=report,scope='exploratory prompts only, no new robot episodes'))


if __name__=='__main__':
    run(Path(sys.argv[1]))
