"""One fresh CPU policy per scene, with matched placement and flow seeds."""
import hashlib
import json
import sys
import random
import subprocess
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch
from so101_edit import D, ARMS, ROOT, SEEDS, read, sha


def gains(arm):
    if arm == "source":
        return [1.0]*6
    if arm not in ARMS:
        raise ValueError(arm)
    values = read(D/(arm+".json"))["program"]
    if values is not None and (len(values)!=6 or any(type(x) not in (int,float) or not .9<=x<=1.1 for x in values)):
        raise ValueError(values)
    return values


def scene(seed):
    if seed not in SEEDS:
        raise ValueError(seed)
    rng = random.Random(seed)
    return [[v+rng.uniform(-.025,.025) for v in xy] for xy in ((.35,.2),(.1,.35))]


def episode(root,arm,seed):
    import so101_rollout as sim
    if read(D/"prompt.json")["rollout"] != sha(Path(sim.__file__)):
        raise ValueError("runner drift")
    sys.path.insert(0,str(root.resolve()))
    import lerobot_robot_so101_mujoco as native
    cfg = native.So101MujocoRobotConfig
    box,tray = scene(seed)

    def placement(**kw):
        kw.update(box_pos_base=(*box,.03),tray_pos_base=(*tray,.01))
        return cfg(**kw)

    original = sim.load_policy
    def edited():
        policy,pre,post = original()
        weight = policy.get_parameter("model.action_out_proj.weight")
        if tuple(weight.shape) != (32,720):
            raise ValueError("unexpected projection")
        def digest():
            return hashlib.sha256(weight.detach().cpu().numpy().tobytes()).hexdigest()
        before = digest()
        weight[:6].mul_(weight.new_tensor(gains(arm)).reshape(6,1))
        print(json.dumps(dict(arm=arm,before=before,after=digest(),seed=seed)))
        return policy,pre,post

    with patch.object(native,"So101MujocoRobotConfig",placement),patch.object(sim,"load_policy",edited):
        sim.run(root,seed,None)


def launch(job):
    root,arm,seed = job
    with (D/f"{arm}-{seed}.log").open("x") as f:
        subprocess.run([sys.executable,"-B",__file__,"episode",str(root),arm,str(seed)],
                       stdout=f,stderr=subprocess.STDOUT,check=True)


if __name__ == "__main__":
    cmd,root,*args = sys.argv[1:]
    if cmd=="episode":
        episode(Path(root),args[0],int(args[1]))
    elif cmd=="batch":
        jobs = [(root,k,s) for k in args if gains(k) is not None for s in SEEDS]
        with ThreadPoolExecutor(12) as pool:
            list(pool.map(launch,jobs))
    else:
        raise ValueError(cmd)
