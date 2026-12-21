"""Bind every record to this run and expose only the original policy in prompts."""
from pathlib import Path
from unittest.mock import patch
from rewrite_cases import D,OLD,NEW,ROOT,TASKS,MODELS,read,save,sha,schedule,collect,jobs,split,eligible
from libpatch_review import compare
from grasp_tensor import LANGUAGE


def checked(files):
    with patch.object(jobs,"D",D):
        return collect(files)


def check_training():
    design=read(D/"plan.json")
    train=read(D/"training.json")
    if train["plan"]!=sha(D/"plan.json"):
        raise ValueError("training plan")
    for k,digest in design["hashes"].items():
        if sha(ROOT/f"scripts/{k}.py")!=digest:
            raise ValueError(k)
    for k,digest in design["pins"].items():
        if sha(OLD/k)!=digest:
            raise ValueError(k)
    verified=[]
    for m,rows in train["rows"].items():
        programs=design["programs"][m]
        for name,code in programs.items():
            actual=checked(schedule(m,"fit",name,code))
            if actual!=rows[name] or actual["model"]!=rows["source"]["model"]:
                raise ValueError(name)
            compare(rows["source"]["episodes"],actual["episodes"])
        for suite,_ in TASKS:
            panels={k:split(row,suite) for k,row in rows.items()}
            options=[k for k,r in panels.items() if k not in ("source","low","high","state")
                     and eligible(panels["source"],r)]
            if options:
                best=min(options,key=lambda k:(-panels[k]["wins"],panels[k]["jitter"],k))
                verified.append(dict(m=m,suite=suite,arm=best,code=programs[best],options=options))
    if not verified or verified!=train["cases"]:
        raise ValueError("no verified teaching evidence or changed results")
    return train


def question(row,m):
    eps=row["episodes"]
    if len(set(e["instruction"] for e in eps))!=1:
        raise ValueError("multiple tasks")
    metrics="success steps jitter travel_m min_aperture_m grip_switches close_fraction".split()
    table=[[round(e[k],5) if isinstance(e[k],float) else e[k] for k in metrics] for e in eps]
    width={"hf":480,"lerobot":720}[m]
    return f"""Write a persistent SmolVLA weight edit for LIBERO task "{eps[0]['instruction']}". Improve completion while preserving successful behavior and reducing action jitter. No gradients. Robot checkpoint {m}. Each query produces a 50-step action chunk with one flow step. Ten actions are executed before replanning. The first 7 channels represent XYZ deltas, rotation deltas, and gripper. Commands clip to [-1,1]. Observation rollouts of the original robot:
{metrics}
{table}
Tensor inventory includes model.action_in_proj.weight [{width},32], model.action_out_proj.weight [32,{width}], model.action_out_proj.bias [32], model.state_proj.weight [960,32], model.state_proj.bias [960].
{LANGUAGE}
Return only the executable program. Start with W[ and use exact tensor names. Keep the change minimal. No comments, prose or markdown."""


def examples(train):
    return [(question(split(train["rows"][x["m"]]["source"],x["suite"]),x["m"]),x["code"])
            for x in train["cases"]]


def verify_freeze():
    freeze=read(D/"freeze.json")
    for k,digest in freeze["pins"].items():
        if sha(D/k)!=digest:
            raise ValueError(k)
    for k,digest in freeze["scripts"].items():
        if sha(ROOT/f"scripts/{k}.py")!=digest:
            raise ValueError(k)
    return freeze
