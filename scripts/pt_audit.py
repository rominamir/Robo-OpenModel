"""Read-only robot program, stored-policy and cross-batch episode audit."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import pt_sim as pt
from pt_sim import load, sha, np
from al_tensor import compile_patch


def require(ok,key):
    if not ok:
        raise ValueError(key)


def bind_initial(seen, case, seed, state, truth):
    key = (case, int(seed))
    ref = seen.setdefault(key,(state.copy(),truth.copy()))
    require(np.array_equal(ref[0],state) and np.array_equal(ref[1],truth),('unpaired',key))


def recompile(base, folder, case, name, item, inputs, report):
    ops = item['program']
    stem = case+'-'+name+'.npz'
    try:
        expected, metrics = compile_patch(base,ops)
    except ValueError as exc:
        require(item==dict(invalid=str(exc),program=ops),'invalid status')
        require(name not in inputs and name not in report and not (folder/case/name).exists()
                and not (folder/stem).exists(),'invalid rollout')
        return False
    require(inputs.get(name)==stem and name in report,'missing valid rollout')
    file = folder/stem
    stored = pt.sim.read_actor(file)
    h = sha(file)
    # BLAS reduction order can produce last-bit differences across environments.
    require(np.isclose(item['l2'],metrics['l2'],atol=0,rtol=1e-13),'norm')
    metrics['l2'] = item['l2']
    require(item==dict(program=ops,sha=h,**metrics) and report[name]['weights']==h,'policy record')
    require(set(stored)==set(expected) and all(stored[k].dtype==v.dtype and
             np.array_equal(stored[k],v) for k,v in expected.items()),'compiled actor')
    return True


def audit(root, names):
    require(names and len(set(names))==len(names),'empty or duplicate batches')
    seen, stages, cohorts = {}, {}, {}
    base = pt.actor()
    for name in names:
        driver = 'pt_screen.py' if name=='screen' else 'pt_sim.py'
        subprocess.run([sys.executable,Path(__file__).with_name(driver),root,name,'--audit'],
                       check=True,stdout=subprocess.DEVNULL)
        folder = root/name
        practice = name=='practice'
        inputs = load(folder/'inputs.json')
        compiled = None if practice else load(folder/'compiled.json')
        report = load(folder/'report.json')
        lock = load(folder/'simulation-lock.json')
        require(set(inputs)==set(report) and (practice or set(compiled)==set(inputs)),name)
        valid = invalid = episodes = 0
        for case,arms in inputs.items():
            if name in ('baseline','demo','review','revision','screen'):
                require(case.startswith('d'),'held-out leakage')
            if name=='transfer':
                require(case.startswith('h'),'development leakage')
            ids = lock['seeds'][case]
            for seed in ids:
                cohort = (case,'practice' if practice else 'screen' if name=='screen' else 'evaluation')
                require(cohorts.setdefault(seed,cohort)==cohort,'seed collision')
            require(set(arms)==set(report[case]),'score coverage')
            if not practice:
                require(set(arms)<=set(compiled[case]),'unknown program')
                for arm,item in compiled[case].items():
                    if not recompile(base,folder,case,arm,item,arms,report[case]):
                        invalid += 1
            for arm in arms:
                valid += 1
                for role in pt.sim.ROLES:
                    with np.load(folder/case/arm/(role+'.npz'),allow_pickle=False) as raw:
                        require(np.array_equal(raw['seeds'],ids),'seed mismatch')
                        for seed,state,truth in zip(ids,raw['initial'],raw['truth'][:,0],strict=True):
                            bind_initial(seen,case,seed,state,truth)
                        episodes += len(ids)
        files = ['inputs.json','report.json','simulation-lock.json']
        if not practice:
            files.append('compiled.json')
        stages[name] = dict(valid=valid,invalid=invalid,episodes=episodes,hashes={k:sha(folder/k) for k in files})
    return dict(batches=stages,episodes=sum(v['episodes'] for v in stages.values()),
                unique_starts=len(seen),code=sha(__file__))


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root',type=Path)
    parser.add_argument('names',nargs='+')
    print(json.dumps(audit(**vars(parser.parse_args())),indent=2))
