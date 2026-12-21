"""Orchestrate Self-WSP training stages and a separate, locked paired test."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from wsp.common import digest
from wsp.paper_selection import schedule, select, paired


def save(path, obj):
    with path.open('x') as f:
        json.dump(obj,f,indent=2,allow_nan=False)


def read(path):
    return json.loads(path.read_text())


def selection(d,arm):
    spec=read(d/'design.json')
    cfg=schedule(spec['dataset'])['stages'][spec['stage']]
    if cfg!=spec['settings'] or len(spec['seeds'])!=cfg['runs']:
        raise ValueError('incorrect run settings')
    runs=[d/f'run-{s}' for s in spec['seeds']]
    spots=[]
    for i,(seed,path) in enumerate(zip(spec['seeds'],runs)):
        plan=read(path/'plan.json')
        parent=spec['sources'][i//(cfg['runs']//len(spec['sources']))]
        if (plan['seed']!=seed or plan['dataset']!=spec['dataset'] or
            plan['start_sha256']!=(parent['sha256'] if parent else None) or
            plan.get('random_budget')!=spec.get('random_budget') or plan['frozen_author']!=spec['frozen_author'] or plan['limit']!=32768 or
            plan['interface']!=('shuffled' if spec['stage']=='shuffled' else 'ordered') or
            any(plan[k]!=cfg[k] for k in ('budgets','n','validation'))):
            raise ValueError('incompatible run')
        if arm=='self' and seed in spec['spot_checks']:
            for idx in ([3,7] if len(cfg['budgets'])==8 else [3]):
                state=path/f'self-{idx}.safetensors'
                if state.is_file():
                    target=dict(path=str(state),sha256=digest(state))
                elif read(path/'summary.json')['self'][idx]['changed']:
                    if not parent:
                        raise ValueError('missing changed state')
                    target=dict(path=parent['path'],sha256=parent['sha256'])
                else:
                    target=dict(path=None,sha256=None)
                spots.append(dict(seed=seed,round=idx,**target))
    selected=[]
    for offset in range(0,len(runs),24):
        selected.extend(select(runs[offset:offset+24],arm,3))
    return dict(dataset=spec['dataset'],stage=spec['stage'],arm=arm,selected=selected,
                spot_checks=spots,design=digest(d/'design.json'))


def verified(path):
    lock=read(path)
    if lock!=selection(path.parent,lock['arm']):
        raise ValueError('selection disagrees with training records')
    return lock


def launch(d,dataset,stage,batch,parents,frozen,random_budget=None):
    """Every stage has an independent directory. Cross-stage seeds are separated."""
    if random_budget and (frozen or stage!='shuffled'):
        raise ValueError('standalone random requires shuffled settings')
    settings=schedule(dataset)['stages']
    cfg=settings[stage]
    if stage.startswith('continued'):
        if not parents:
            raise ValueError('need a training-only parent selection')
        lock=verified(parents)
        previous='continued4' if stage=='continued12' else 'shuffled'
        if (lock['dataset']!=dataset or lock['stage']!=previous or
                len(lock['selected'])<cfg['parents']):
            raise ValueError('wrong or insufficient training parents')
        sources=lock['selected'][:cfg['parents']]
        for item in sources:
            if item['path'] and digest(item['path'])!=item['sha256']:
                raise ValueError('parent changed')
    else:
        if parents:
            raise ValueError('unexpected parent')
        sources=[None]
    d.mkdir(exist_ok=False)
    seeds=[11+1000*list(settings).index(stage)+i for i in range(cfg['runs'])]
    spots=sorted(seeds,key=lambda i:hashlib.sha256(str(i).encode()).hexdigest())[:6] if stage=='ordered' else []
    if stage in ('continued8','continued12'):
        spots=seeds[::4]
    save(d/'design.json',dict(dataset=dataset,stage=stage,settings=cfg,seeds=seeds,spot_checks=spots,
                              sources=sources,frozen_author=frozen,random_budget=random_budget,batch=batch,driver=digest(__file__)))
    runs=[]
    for i,seed in enumerate(seeds):
        path=d/f'run-{seed}'
        parent=sources[i//(len(seeds)//len(sources))]
        cmd=[sys.executable,ROOT/'scripts/selfwsp_search.py',path,'--dataset',dataset,
             '--interface','shuffled' if stage=='shuffled' else 'ordered','--seed',str(seed),
             '--batch',str(batch),'--budgets',*map(str,cfg['budgets'])]
        if parent:
            cmd.extend(['--start',parent['path']])
        if random_budget:
            cmd.extend(['--random-budget',random_budget])
        if frozen:
            cmd.append('--frozen-author')
        subprocess.run(cmd,cwd=ROOT,check=True)
        runs.append(path)
    for arm in (['random'] if random_budget else ['self','random'] if stage=='shuffled' else ['self']):
        save(d/(arm+'.lock.json'),selection(d,arm))


def evaluate(d,lockfile,batch):
    from selfwsp_solver import load, solve, DATA
    from selfwsp_editor import tensors, restore
    import torch
    from safetensors.torch import load_file
    lock=verified(lockfile)
    dataset=lock['dataset']
    config=schedule(dataset)
    finalists=lock['selected']+lock['spot_checks']
    if not finalists or digest(lockfile.parent/'design.json')!=lock['design']:
        raise ValueError('missing or changed selection')
    for item in finalists:
        if item['path'] and digest(item['path'])!=item['sha256']:
            raise ValueError('checkpoint changed')
    path,pin=(('test.jsonl','3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14')
              if dataset=='gsm8k' else ('math500.jsonl','35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132'))
    if digest(DATA/path)!=pin:
        raise ValueError('test file')
    rows=[json.loads(l) for l in (DATA/path).read_text().splitlines()]
    if dataset=='math':
        rows=[dict(question=r['problem'],answer=r['answer'],math=True) for r in rows]
    if len(rows)!=config['test_questions']:
        raise ValueError('test coverage')
    d.mkdir(exist_ok=False)
    save(d/'test-lock.json',dict(source=digest(lockfile),finalists=finalists,
                                 test=pin,decoder=config,batch=batch,driver=digest(__file__)))
    m,tok=load()
    params=tensors(m)
    original={k:p.detach().clone() for k,p in params.items()}
    def evaluate_one(label):
        values=[]
        for i in range(config['samples']):
            result=solve(m,tok,rows,101+i,config['test_token_limit'],batch)
            values.append([r['correct'] for r in result])
            save(d/f'{label}-{i}.json',[{k:v for k,v in r.items() if k!='prediction'} for r in result])
        return np.array(values).T
    base=evaluate_one('base')
    reports=[]
    for i,item in enumerate(finalists):
        restore(params,original)
        changes=load_file(item['path'],device='cuda:0') if item['path'] else {}
        if any(k not in params or x.shape!=params[k].shape or x.dtype!=torch.bfloat16 or
               not torch.isfinite(x).all() for k,x in changes.items()):
            raise ValueError('invalid sparse state')
        restore(params,changes)
        reports.append(paired(base,evaluate_one(f'child-{i}'),len(finalists)))
    save(d/'paired.json',reports)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('output',type=Path)
    parser.add_argument('--batch',type=int,default=8)
    sub=parser.add_subparsers(dest='action',required=True)
    train=sub.add_parser('train')
    train.add_argument('dataset',choices=['gsm8k','math'])
    train.add_argument('stage',choices=['shuffled','ordered','continued4','continued8','continued12'])
    train.add_argument('--parents',type=Path)
    train.add_argument('--random-budget',choices=['fixed','extended'])
    train.add_argument('--frozen-author',action='store_true')
    test=sub.add_parser('test')
    test.add_argument('lock',type=Path)
    args=parser.parse_args()
    if args.batch<1:
        raise ValueError('batch must be positive')
    if args.action=='train':
        launch(args.output.resolve(),args.dataset,args.stage,args.batch,args.parents,args.frozen_author,args.random_budget)
    else:
        evaluate(args.output.resolve(),args.lock,args.batch)
