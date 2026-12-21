"""Frozen evaluation. Model-facing contexts contain practice observations only."""
import sys
import time
from pathlib import Path
from unittest.mock import patch
import torch
from rw_edit import call, read, save, sha, engine, load_model, apply, rp


def check(d):
    lock = read(d/'freeze.json')
    spec = read(d/'design.json')
    if set(lock['arms']) != set(rp.ARMS):
        raise ValueError('coverage')
    for k,h in lock['hashes'].items():
        if sha(d/k)!=h:
            raise ValueError(k)
    for k,h in spec['code'].items():
        if sha(Path(__file__).with_name(k+'.py'))!=h:
            raise ValueError('code '+k)
    for name,h in spec['panels'].items():
        if sha(d/name/'manifest.json')!=h:
            raise ValueError('panel')
        for k,pin in read(d/name/'manifest.json').items():
            if sha(d/name/k)!=pin:
                raise ValueError('panel data')
    return lock['arms']


@torch.inference_mode()
def evaluate(d):
    start = time.monotonic()
    arms = check(d)
    m,t = load_model()
    for panel,orders in [('gate',rp.GATE),('probe',rp.PROBE)]:
        folder = d/panel
        prompts = {r['id']:r['prompt'] for r in read(folder/'cases.json')}
        layout = dict(zip(prompts,orders,strict=True))
        requests = {k:rp.question(p,layout[k]) for k,p in prompts.items()}
        save(folder/'questions.json',requests)
        rows = {}
        for arm,path in arms.items():
            if path:
                param,original = apply(m,d/path)
            try:
                rows[arm] = {k:call(m,t,q) for k,q in requests.items()}
            finally:
                if path:
                    param.copy_(original)
        reverted = {k:call(m,t,q) for k,q in requests.items()}
        if reverted!=rows['base']:
            raise ValueError('revert mismatch')
        rows['astra'] = {}
        with patch.object(engine,'parse',rp.parse):
            for k,q in requests.items():
                f = folder/(k+'.json')
                engine.astra(q,f,False)
                rows['astra'][k] = read(f)
        rows['half_rule'] = {k:dict(program=rp.letter(i,.5)) for k,i in layout.items()}
        actions = {a:{k:rp.action(prompts[k],layout[k],x['program']) for k,x in r.items()}
                   for a,r in rows.items()}
        check(d)
        save(folder/'decisions.json',dict(rows=rows,layout=layout,reverted=reverted,
             freeze=sha(d/'freeze.json'),seconds_since_start=time.monotonic()-start))
        save(folder/'actions.json',actions)
        print(panel,flush=True)


def summarize(d):
    arms = check(d)
    report = dict(freeze=sha(d/'freeze.json'),authors=read(d/'authors.json'),
                  checkpoints={k:sha(d/p) if p else engine.ANCHOR for k,p in arms.items()})
    for panel in ('gate','probe'):
        f = d/panel
        result = read(f/'evaluation/report.json')
        dec = read(f/'decisions.json')
        inputs = read(f/'actions.json')
        prompts = {r['id']:r['prompt'] for r in read(f/'cases.json')}
        if dec['freeze']!=report['freeze'] or set(result['arms']) != set(arms)|{'astra','half_rule','analytic','original'}:
            raise ValueError('arm mismatch')
        table = {}
        for arm,cases in result['arms'].items():
            target = source = valid = 0
            choices = {}
            for k,row in cases.items():
                i = dec['layout'][k]
                if arm in dec['rows']:
                    choice = dec['rows'][arm][k]['program']
                    if inputs[arm][k]!=rp.action(prompts[k],i,choice):
                        raise ValueError('mismatch')
                    choices[k] = None if choice is None else rp.ORDERS[i][rp.LETTERS.index(choice)]*(-1 if i%2 else 1)
                else:
                    choices[k] = int(arm=='analytic')
                if row:
                    valid += 1
                    if not k.endswith('4'):
                        target += row['target']
                        source += row['source']
            healthy = cases[panel[0]+'4']
            table[arm] = dict(valid=valid,target=target,source=source,choices=choices,
                    healthy=healthy['target'] if healthy else None,abstain=choices[panel[0]+'4']==0)
        report[panel] = dict(table=table,episodes=result['episodes'],evidence=sha(f/'evaluation/report.json'))
    gate = report['gate']['table']
    report['screen'] = {a:rp.decision(gate[a],gate['base' if a=='q1' else 'q1']) for a in arms if a!='base'}
    report['diagnostic_only'] = True
    save(d/'summary.json',report)


if __name__=='__main__':
    {'infer':evaluate,'summary':summarize}[sys.argv[2]](Path(sys.argv[1]))
