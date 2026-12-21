"""GSM8K or MATH train-only search. Reduced budgets are diagnostics."""
import argparse,json,random
from pathlib import Path
import torch
from selfwsp_solver import load,questions,solve,sha,save,MODEL,DATA
from selfwsp_editor import Editor,tensors,patch,restore,random_edit

def summarize(rows,results,examples):
    n=len(rows)
    return dict(correct=sum(r['correct'] for r in results),size=n,
                accuracy=sum(r['correct'] for r in results)/n,
                **{k:sum(r[k] for r in results)/n for k in ('length','unfinished','repeat')},
                examples=[dict(question=r['question'],reference=r['answer'].split('#### ')[-1],prediction=s['prediction'])
                          for r,s in zip(rows[:examples],results[:examples])])

def gains(old,new,n):
    return [sum(s['correct'] for s in new[j:j+n])-sum(s['correct'] for s in old[j:j+n]) for j in (0,n)]

def run(args):
    if args.random_budget and (args.interface!='shuffled' or args.frozen_author or args.start):
        raise ValueError('standalone random uses the original checkpoint')
    d=args.out
    d.mkdir(exist_ok=False)
    ordered=args.interface=='ordered'
    n=args.n or (128 if ordered else 32)
    budgets=args.budgets or ([8]*4 if ordered else [4,6,12])
    validation=args.validation or (512 if ordered else 256)
    if min(n,validation,args.limit,args.batch,*budgets)<1 or validation>1536 or n*2*len(budgets)>(3559 if args.dataset=='gsm8k' else 5737):
        raise ValueError('split or budget')
    rows=questions(args.dataset)
    pool=rows[:-1536] if args.dataset=='math' else rows[:3559]
    val=rows[-validation:]
    random.Random(args.seed).shuffle(pool)
    save(d/'plan.json',dict(interface=args.interface,seed=args.seed,n=n,budgets=budgets,
         validation=validation,limit=args.limit,batch=args.batch,paired_random=not ordered and not args.random_budget,random_budget=args.random_budget,
         model={f.name:sha(f) for f in MODEL.iterdir() if f.is_file()},
         code={p.name:sha(p) for p in Path(__file__).parent.glob('selfwsp*.py')},dataset=args.dataset,validation_seed=11,
         frozen_author=args.frozen_author,start_sha256=sha(args.start) if args.start else None,
         data={f:sha(DATA/f) for f in (['train.jsonl'] if args.dataset=='gsm8k' else ['math_train.jsonl','math500.jsonl'])}))
    m,t=load()
    params=tensors(m)
    original={k:p.detach().clone() for k,p in params.items()}
    start={}
    if args.start:
        from safetensors.torch import load_file
        start=load_file(str(args.start),device='cuda:0')
        if not start or any(k not in params or v.shape!=params[k].shape or v.dtype!=torch.bfloat16 or
            not torch.isfinite(v).all() for k,v in start.items()): raise ValueError('bad starting checkpoint')
        if sum(int(torch.count_nonzero(v!=original[k])) for k,v in start.items())>8000000:
            raise ValueError('invalid starting displacement')
        restore(params,start)
    author=load()[0] if args.frozen_author else m
    editor=None if args.random_budget else Editor(author,t,params,args.seed,ordered)
    def score(part,seed): return solve(m,t,part,seed,args.limit,args.batch)
    val0=score(val,11)
    save(d/'baseline.json',val0)
    counts=[]
    history={}
    for arm in (['random'] if args.random_budget else ['self'] if ordered else ['self','random']):
        restore(params,original)
        restore(params,start)
        records=[]
        seen=set()
        rng=random.Random(args.seed)
        history[arm]=[]
        best=None
        for idx,budget in enumerate(budgets):
            if arm=='random' and not args.random_budget: budget=counts[idx]
            part=pool[idx*2*n:(idx+1)*2*n]
            current=score(part,args.seed+idx+1)
            save(d/f'{arm}-{idx}-start.json',current)
            valid=0
            rejects=0
            for attempt in range(24):
                if valid>=budget or (arm=='self' and rejects>=(6 if ordered else 8)): break
                seed=args.seed*10000+idx*100+attempt
                feedback=dict(A=summarize(part[:n],current[:n],4),B=summarize(part[n:],current[n:],0),
                              recent=records[-3:])
                row=dict(round=idx,attempt=attempt,seed=seed)
                try:
                    edits=(editor.propose(feedback,seed) if arm=='self' else
                           [random_edit(params,rng) for _ in range(1+int(rng.random()<.2))])
                    if args.random_budget=='extended':
                        for edit in edits:
                            if edit['operation']=='scale':
                                edit['value']=rng.choice([0,.2,-.2,.5,-.5,1,-1,2,-2,3,-3])
                    row['edits']=edits
                    key=json.dumps([{k:v for k,v in e.items() if k not in ('expression','direction') or
                        (k=='expression' and e['operation']=='expression') or (k=='direction' and e['operation']=='project')}
                        for e in edits],sort_keys=True)
                    if key in seen: raise ValueError('duplicate')
                    before,delta=patch(params,original,edits,seed)
                    seen.add(key)
                except (ValueError,KeyError) as err:
                    row['invalid']=str(err)[:120]
                else:
                    valid+=1
                    trial=score(part,args.seed+idx+1)
                    save(d/f'{arm}-{idx}-{attempt}-trial.json',trial)
                    g=gains(current,trial,n)
                    keep=min(g)>=0 and sum(g)>=(3 if ordered else 1)
                    row.update(gain=g,keep=keep,cumulative=delta)
                    if keep:
                        current=trial
                        rejects=0
                    else:
                        restore(params,before)
                        rejects+=1
                save(d/f'{arm}-{idx}-{attempt}.json',row)
                print(arm,row,flush=True)
                records.append(row)
            if arm=='self': counts.append(valid)
            elif valid!=budget: raise RuntimeError('unmatched budget')
            changed={k:p.detach().clone() for k,p in params.items() if not torch.equal(p,original[k])}
            evaluated=score(val,11) if changed or start else val0
            gain=sum(r['correct'] for r in evaluated)-sum(r['correct'] for r in val0)
            if changed and (set(changed)!=set(start) or any(not torch.equal(v,start[k]) for k,v in changed.items())):
                from safetensors.torch import save_file
                save_file(changed,str(d/f'{arm}-{idx}.safetensors'))
                if best is None or gain>best['gain']: best=dict(round=idx,gain=gain)
            save(d/f'{arm}-{idx}-validation.json',evaluated)
            history[arm].append(dict(valid=valid,changed=list(changed),gain=gain))
        save(d/f'{arm}-selection.json',dict(best=best))
    save(d/'summary.json',history)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('out',type=Path)
    p.add_argument('--interface',choices=['ordered','shuffled'],default='shuffled')
    p.add_argument('--start',type=Path)
    p.add_argument('--random-budget',choices=['fixed','extended'])
    p.add_argument('--frozen-author',action='store_true')
    p.add_argument('--dataset',choices=['gsm8k','math'],default='gsm8k')
    p.add_argument('--seed',type=int,default=11)
    p.add_argument('--budgets',nargs='+',type=int)
    p.add_argument('--n',type=int)
    p.add_argument('--validation',type=int)
    p.add_argument('--batch',type=int,default=8)
    p.add_argument('--limit',type=int,default=32768)
    run(p.parse_args())
