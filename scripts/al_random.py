"""Independent directional control for nonzero Astra edits on further paired scenes."""
import sys
from pathlib import Path
import al_sim as sim
from al_tensor import compile_patch, metrics, randomize
from lift_cases import actor, np, load, save, sha

seeds_before = sim.seeds


def seeds(case,split):
    return [x+1200 for x in seeds_before(case,split)]


def run(d,receipt):
    d.mkdir()
    spec = load(receipt)
    baseline = actor()
    inputs = {}
    changes = {}
    for i,k in enumerate(('sensor','motor')):
        row = spec['cases'][k]['calls']['astra']['second']
        expected = row['state']['weights']
        out,_ = compile_patch(baseline,row['call']['program'])
        weights = {'original':baseline,'astra':out}
        for j in range(3):
            weights['shuffle'+str(j)] = randomize(baseline,out,4100+i*10+j)[0]
        inputs[k] = {}
        changes[k] = {}
        for name,v in weights.items():
            p = d/(k+'-'+name+'.npz')
            with p.open('xb') as f:
                np.savez(f,**v)
            inputs[k][name] = p.name
            changes[k][name] = metrics(baseline,v)
            if name=='astra' and (sha(p)!=expected or expected!=spec['cases'][k]['actors'][name]):
                raise ValueError('program mismatch')
            if name.startswith('shuffle') and not np.isclose(changes[k][name]['l2'],changes[k]['astra']['l2'],rtol=1e-6):
                raise ValueError('magnitude mismatch')
    (d/'split.txt').write_text('test')
    save(d/'inputs.json',inputs)
    save(d/'design.json',dict(code=sha(__file__),source=sha(receipt),changes=changes,
            scope='post hoc shuffled Astra deltas on fresh seeds, no model calls'))
    sim.seeds = seeds
    sim.execute(d)
    result = sim.audit(d)
    if result!=load(d/'report.json'):
        raise ValueError('audit')
    scores = {k:{a:[v['target']['success'],v['source']['success']] for a,v in arms.items()} for k,arms in result.items()}
    save(d/'summary.json',dict(design=load(d/'design.json'),simulation=load(d/'simulation-lock.json'),
                              scores=scores,report=sha(d/'report.json'),episodes=240))
    print(scores)


if __name__=='__main__':
    run(Path(sys.argv[1]),Path(sys.argv[2]))
