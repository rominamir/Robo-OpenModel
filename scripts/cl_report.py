"""Rebuild candidate tensors, replay the logged actor and calculate paired results."""
import sys
from pathlib import Path
import rw_protocol as rp
from cl_sim import sim, actor, np, sha, load, save, GROUPS, REF, ROOT, seeds, compile_patch, effects


def require(ok,where):
    if not ok:
        raise ValueError(where)


def contrasts():
    pairs=[(rp.letter(i,.5),rp.letter(i,-1)) for i in rp.TRAIN]
    basis=np.array([[int(c==win)-int(c==lose) for c in rp.LETTERS] for win,lose in pairs])
    return dict(pairs=pairs,rank_bound=int(np.linalg.matrix_rank(basis)))


def check(d):
    model=d/'models'
    spec=load(model/'design.json')
    protocol=load(d/'protocol.json')
    require(sha(d/'protocol.json')==spec['protocol'] and sha(REF)==protocol['reference'],'controls')
    for s,pin in spec['code'].items():
        require(sha(Path(__file__).with_name(s+'.py'))==pin,s)
    require(sha(model/'prompts.json')==spec['prompts'] and
            sha(d/'prepare/report.json')==spec['practice'],'prompts')
    for name,pin in load(model/'lock.json').items():
        require(sha(model/name)==pin,name)
    parent=ROOT/'artifacts/rw-001'
    require(sha(parent/'freeze.json')==spec['freeze'],'freeze')
    freeze=load(parent/'freeze.json')
    for name,pin in freeze['hashes'].items():
        require(sha(parent/name)==pin,name)
    sim.seeds=seeds
    reports={}
    count=0
    for stage in ('prepare','factorial','models'):
        folder=d/stage
        raw=sim.audit(folder)
        require(raw==load(folder/'report.json'),stage)
        paired=load(folder/'paired.json')
        require(paired['report']==sha(folder/'report.json') and paired['lock']==sim.design(folder),stage)
        for case,arms in raw.items():
            for a,item in arms.items():
                row=paired['cases'][case]['rows'][a]
                require(row['weights']==item['weights'],a)
                for role in sim.ROLES:
                    with np.load(folder/case/a/(role+'.npz')) as data:
                        require(row[role]==data['success'].astype(int).tolist(),role)
                        count+=len(row[role])
                        if stage=='models':
                            with np.load(d/'factorial'/case/'none'/(role+'.npz')) as ref:
                                require(np.array_equal(data['initial'],ref['initial']),case)
        reports[stage]=paired
    original=actor()
    results={a:load(model/(a+'.json')) for a in spec['arms']}
    for case,groups in GROUPS.items():
        ref=load(REF)['cases'][case]
        programs=reports['models']['cases'][case]['rows']
        controls=reports['factorial']['cases'][case]
        require(controls['rows']['both']['weights']==ref['actors']['astra'] and
                controls['rows']['none']['weights']==spec['actor'],case)
        for role in sim.ROLES:
            require(controls['effects'][role]==effects(controls['rows'],role),role)
        seen=set()
        for name,item in results.items():
            require(set(item[case])==set(spec['mode']),name)
            for mode,row in item[case].items():
                try:
                    out,delta=compile_patch(original,row['program'])
                    if not delta['changed']:
                        raise ValueError('unchanged')
                except ValueError as exc:
                    require(row.get('invalid')==str(exc) and 'weights' not in row,mode)
                    continue
                rep=row['representative']
                seen.add(rep)
                record=programs[rep]
                dest=model/(case+'-'+name+'-'+mode+'.npz')
                stored=sim.read_actor(dest)
                require(sha(dest)==row['weights']==record['weights'] and
                        all(np.array_equal(out[k],stored[k]) for k in out),name)
                row['successes']={r:sum(record[r]) for r in sim.ROLES}
                row['overlap_with_astra_tensors']=sorted(set(row['tensors'])&set(groups))
                if row['exact']:
                    require(row['weights']==ref['actors']['astra'],'copy')
        require(seen==set(programs),case)
    return dict(episodes=count,protocol=protocol,design=spec,contrasts=contrasts(),results=results,
                receipt=sha(model/'lock.json'),evidence=reports,
                teacher=load(parent/'teacher.json'),q1=load(parent/'q1.json'))


if __name__=='__main__':
    report=check(Path(sys.argv[1]))
    save(Path(sys.argv[2]),report)
    print(report['episodes'])
    for a,v in report['results'].items():
        print(a,v['train_top1'],v['reference_nll'])
        for c in GROUPS:
            print(c,[(m,tuple(x['successes'].values()) if 'successes' in x else 'invalid')
                     for m,x in v[c].items()])
