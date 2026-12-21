"""Verify Lift transcripts and test identities in addition to numerical trajectory replay."""
from contextlib import nullcontext
from pathlib import Path
import subprocess
import sys
import tempfile
import numpy as np
import al_run as r
import al_active as follow
from al_run import read, save, sha, tensor


def require(ok,key):
    if not ok:
        raise ValueError(key)


def audit(d,active,simulator=None):
    design = read(d/'design.json')
    lock = read(d/'lock.json')
    require(design==r.design() and lock['design']==sha(d/'design.json'),'study drift')
    for rel,pin in lock['inputs'].items():
        require(sha(d/rel)==pin,rel)
    original = dict(np.load(r.ACTOR))
    reports, seeds, pins = {},{},{}
    count = 0
    for stage in ('baseline','first','second','test'):
        folder = d/stage
        subprocess.run([r.CPU,simulator or (follow.SIM if active else Path(r.__file__).with_name('al_sim.py')),
                        folder,'--audit'],check=True)
        settings = read(folder/'simulation-lock.json')
        pins[stage] = sha(folder/'report.json')
        reports[stage] = read(folder/'report.json')
        for k,arms in reports[stage].items():
            ids = settings['seeds'][k]
            require(len(ids)==(12 if stage=='test' else 4),stage)
            if stage=='test':
                require(not set(ids)&set(seeds[k]),'overlap')
                require(lock['test'][k]==settings['actors'][k],'test lock')
            else:
                require(seeds.setdefault(k,ids)==ids,'practice seeds')
            count += 2*len(ids)*len(arms)
    result = {}
    for k in r.CASES:
        base = reports['baseline'][k]['original']
        require(base['weights']==design['actor'],'baseline')
        prefix = r.context(original,base)
        rows = {}
        for a in r.ARMS:
            f = d/k/a
            inspect = read(f/'inspect.json')
            require(read(f/'inspect-prompt.json')['text']==prefix+r.READ,'inspection prompt')
            try:
                values = tensor.inspect(original,inspect['program'])
            except ValueError as exc:
                values = dict(error=str(exc))
            require(values==read(f/'slices.json'),'read values')
            row = dict(inspection=inspect,read_ok='error' not in values)
            prompt = prefix+'Inspection '+r.json.dumps(values)+'\n'
            for s in ('first','second'):
                if s=='second':
                    old = row['first']['call']['program']
                    previous = reports['first'][k].get(a)
                    evidence = r.logs(previous) if previous else r.json.dumps(row['first']['state'])
                    prompt += 'Previous proposal '+r.json.dumps(old)+'\nPractice result '+evidence+'\nFinal attempt. Revise or repeat the complete program. '
                require(read(f/(s+'-prompt.json'))['text']==prompt+r.WRITE,'prompt')
                call = read(f/(s+'.json'))
                state = read(f/(s+'-state.json'))
                try:
                    if active and not row['read_ok']:
                        raise ValueError('invalid inspection')
                    out,stats = tensor.compile_patch(original,call['program'])
                    if active and not stats['changed']:
                        raise ValueError('unchanged')
                except ValueError as exc:
                    require(state==dict(invalid=str(exc)) and a not in reports[s][k], 'invalid')
                    if s=='second':
                        require(a not in reports['test'][k],'excluded')
                else:
                    actor = f/(s+'.npz')
                    stored = dict(np.load(actor))
                    require(set(stored)==set(out) and all(np.array_equal(stored[n],v) for n,v in out.items()),a)
                    require(dict(**stats,weights=sha(actor))==state and state['weights']==reports[s][k][a]['weights'],'stored')
                    if s=='second':
                        require(state['weights']==lock['test'][k][a],'selected')
                row[s] = dict(call=call,state=state)
            rows[a] = row
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/k).mkdir()
            policies = {a:d/k/a/'second.npz' for a in rows if a in reports['second'][k]}
            r.controls(folder,k,original,base,policies)
            require({a:sha(p) for a,p in policies.items()}==lock['test'][k],'controls')
        scores = {s:{a:[row['target']['success'],row['source']['success']] for a,row in rep[k].items()}
                  for s,rep in reports.items()}
        result[k] = dict(calls=rows,scores=scores,actors=lock['test'][k])
    return dict(design=design,seconds=read(d/'elapsed.json')['seconds'],lock=sha(d/'lock.json'),
                reports=pins,episodes=count,cases=result)


if __name__=='__main__':
    active = sys.argv[3]=='active'
    with follow.active() if active else nullcontext():
        result = audit(Path(sys.argv[1]),active)
    save(Path(sys.argv[2]),result)
    print(result['episodes'],{k:v['scores']['test'] for k,v in result['cases'].items()})
