"""Paired Panda Lift execution and independent action replay for autonomous editing."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import re
from pathlib import Path
import simrepair_lift as lift
from lift_cases import np, load, save, sha

SENSOR = np.array([.023, -.016, .002])
MOTOR = np.array([.52, 0, 0, 0, 0, 0, 0])
FIELDS = ('initial', 'truth', 'x', 'action', 'applied', 'z')
ROLES = ('source','target')


def seeds(case, split):
    if split not in ('practice','test'):
        raise ValueError('split')
    start = {'sensor':2500, 'motor':2600}[case]
    return list(range(start,start+4) if split=='practice' else range(start+20,start+32))


def episode(task):
    import robosuite as suite
    case, role, seed, actor = task
    np.random.seed(seed)
    noise = np.random.default_rng(seed + 5000)
    env = suite.make('Lift', robots='Panda', has_renderer=False, has_offscreen_renderer=False,
                     use_camera_obs=False, horizon=lift.HORIZON, reward_shaping=True,
                     hard_reset=False, seed=seed)
    try:
        obs = env.reset()
        initial = env.sim.get_state().flatten()
        records = []
        for t in range(lift.HORIZON):
            truth = obs['cube_pos'] - obs['robot0_eef_pos']
            displacement = truth
            if case == 'sensor' and role == 'target':
                displacement = truth + SENSOR + noise.normal(0.,lift.SIGMA,size=3)
            x = np.r_[displacement/.05, float(t>=40), float(t>=60)]
            action = lift.forward(actor,x)
            applied = np.clip(action+MOTOR,-1,1) if case=='motor' and role=='target' else action
            obs, _, _, _ = env.step(applied.copy())
            records.append((truth,x,action,applied,float(obs['cube_pos'][2])))
        return (initial,*map(np.asarray,zip(*records)))
    finally:
        env.close()


def read_actor(path):
    shapes = dict(W0=(256,5), b0=(256,), W1=(256,256), b1=(256,), W2=(7,256), b2=(7,))
    with np.load(path,allow_pickle=False) as f:
        if sorted(f.files)!=sorted(shapes):
            raise ValueError('actor fields')
        a = dict(f)
    for k, shape in shapes.items():
        if a[k].shape!=shape or a[k].dtype!=np.float32 or not np.isfinite(a[k]).all():
            raise ValueError(k)
    return a


def design(d):
    split = (d/'split.txt').read_text().strip()
    inputs = load(d/'inputs.json')
    if not inputs:
        raise ValueError('no cases')
    actors = {}
    for case,arms in inputs.items():
        if any(not re.fullmatch('[A-Za-z0-9_-]{1,80}',name) or Path(p).is_absolute()
               for name,p in arms.items()):
            raise ValueError('input names')
        actors[case] = {k:sha(d/p) for k,p in arms.items()}
    return dict(inputs=sha(d/'inputs.json'), split=split, actors=actors,
                seeds={k:seeds(k,split) for k in inputs},
                files={p:sha(Path(__file__).with_name(p)) for p in
                       ('al_sim.py','simrepair_lift.py','lift_cases.py')},
                environment=sha(lift.ROOT/'requirements/simrepair.txt'))


def execute(d):
    lock = design(d)
    save(d/'simulation-lock.json',lock)
    with ProcessPoolExecutor(max_workers=12) as pool:
        for case,arms in load(d/'inputs.json').items():
            ids = lock['seeds'][case]
            for name,path in arms.items():
                actor = read_actor(d/path)
                folder = d/case/name
                folder.mkdir(parents=True,exist_ok=False)
                tasks = [(case,r,s,actor) for r in ROLES for s in ids]
                results = list(pool.map(episode,tasks))
                for j,r in enumerate(ROLES):
                    runs = results[j*len(ids):(j+1)*len(ids)]
                    arrays = dict(zip(FIELDS,map(np.asarray,zip(*runs)),strict=True))
                    with (folder/(r+'.npz')).open('xb') as f:
                        np.savez(f,**arrays,seeds=ids,success=arrays['z'][:,-1]>.84)
    save(d/'report.json',audit(d))


def verify(row, actor, case, role, ids):
    n = len(ids)
    if (set(row)!=set(FIELDS)|{'success','seeds'} or not np.array_equal(row['seeds'],ids)
            or any(not np.isfinite(v).all() for v in row.values())
            or row['initial'].ndim!=2 or len(row['initial'])!=n
            or row['success'].dtype!=np.bool_):
        raise ValueError('bad trajectory')
    for k,dims in dict(truth=(3,),x=(5,),action=(7,),applied=(7,),z=()).items():
        if row[k].shape!=(n,100,*dims):
            raise ValueError(k)
    expected = row['truth'].copy()
    if case=='sensor' and role=='target':
        expected += SENSOR
        for a,s in zip(expected,ids):
            a += np.random.default_rng(s+5000).normal(0.,lift.SIGMA,size=(100,3))
    x = np.zeros_like(row['x'])
    x[:,:,:3] = expected/.05
    x[:,40:,3] = x[:,60:,4] = 1.
    commands = np.array([[lift.forward(actor,v) for v in trial] for trial in x])
    applied = np.clip(commands + (MOTOR if case=='motor' and role=='target' else 0),-1,1)
    for key,value in [('x',x),('action',commands),('applied',applied),('success',row['z'][:,-1]>.84)]:
        if not np.array_equal(row[key],value):
            raise ValueError('replay mismatch '+key)
    means = {k:row[k].mean(axis=0).round(6) for k in ('x','action','applied','z')}
    return dict(success=int(row['success'].sum()),initial_x=means['x'][0].tolist(),
                snapshots={str(t):{k:v[t].tolist() for k,v in means.items()} for t in (0,39,75,99)})


def audit(d):
    lock = load(d/'simulation-lock.json')
    if design(d)!=lock:
        raise ValueError('changed inputs')
    result = {}
    for case,arms in load(d/'inputs.json').items():
        result[case] = {}
        initial = {}
        for name,path in arms.items():
            actor = read_actor(d/path)
            item = dict(weights=sha(d/path),files={})
            for role in ROLES:
                src = d/case/name/(role+'.npz')
                with np.load(src,allow_pickle=False) as f:
                    row = dict(f)
                item['files'][role] = sha(src)
                item[role] = verify(row,actor,case,role,lock['seeds'][case])
                for k,v in [('initial',row['initial']),('truth',row['truth'][:,0])]:
                    if not np.array_equal(initial.setdefault(k,v),v):
                        raise ValueError('unpaired initial states')
            result[case][name] = item
    return result


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('batch',type=Path)
    parser.add_argument('--audit',action='store_true')
    args = parser.parse_args()
    if not args.audit:
        execute(args.batch)
    if audit(args.batch)!=load(args.batch/'report.json'):
        raise ValueError('report mismatch')
