"""Independent training-task interventions and disjoint transfer panels."""
import os
from pathlib import Path
from unittest.mock import patch
import libpatch_jobs as jobs
from libpatch_jobs import ROOT, save, read, sha, MODELS, TASKS, CONTROL, collect
from libpatch_review import compare

D=ROOT/"artifacts"/os.getenv("REWRITE_RUN","rewrite-001")
OLD=ROOT/"artifacts/libpatch-001"
NEW=(("goal",2),("object",2),("spatial",2))
SPLITS={"fit":[4,5,6],"observe":[7,8],"score":[21,22,23,24,25,26]}
OUTPUT="W['model.action_out_proj.weight'] *= "
PROGRAMS=dict(source=None,padding=CONTROL,low=OUTPUT+"0.3",high=OUTPUT+"3.333333333333333",
              state="W['model.state_proj.weight'] *= 0.8")
ARMS=("base","edited","context","astra")


def schedule(m,stage,name,code):
    if stage!="fit" and not (D/"freeze.json").exists():
        raise ValueError("freeze editor first")
    with patch.multiple(jobs,D=D,TASKS=TASKS if stage=="fit" else NEW,SPLITS=SPLITS):
        jobspec=jobs.submit(m,stage,name,code)
    return jobspec


def init():
    D.mkdir()
    programs={}
    pins={}
    for m in MODELS:
        (D/m).mkdir()
        programs[m]=dict(PROGRAMS)
        for arm in ("astra1","astra2","base1"):
            p=OLD/m/(arm+".json")
            pins[m+"/"+p.name]=sha(p)
            code=read(p)["program"]
            programs[m][arm]="\n".join(l for l in code.splitlines() if l.startswith("W["))
        programs[m]["attenuate"]=programs[m]["astra2"].splitlines()[0]
        programs[m]["bias"]="\n".join(programs[m]["astra2"].splitlines()[1:])
    save(D/"plan.json",dict(fit=TASKS,transfer=NEW,splits=SPLITS,programs=programs,pins=pins,
        authors=ARMS,controls=["source","padding"],rule="Per training checkpoint/task admit programs "
        "with at least one success and no lost successes, gaining successes or reducing jitter by >=5%. "
        "Choose most successes then lowest jitter. Do not teach low, high or state stress controls. "
        "One frozen Qwen checkpoint for all transfer tasks. Single proposal per task and policy on "
        "observation starts, no retries or test selection. Report invalid and repeated programs.",
        hashes={k:sha(ROOT/f"scripts/{k}.py") for k in
                ("libpatch_sim","libpatch_jobs","grasp_tensor","yellow_worker","rewrite_cases")}))
    for m in MODELS:
        for name,code in programs[m].items():
            schedule(m,"fit",name,code)


def split(row,suite):
    eps=[e for e in row["episodes"] if e["suite"]=="libero_"+suite]
    return dict(episodes=eps,wins=sum(e["success"] for e in eps),
                jitter=sum(e["jitter"] for e in eps)/len(eps))


def eligible(source,row):
    comp=compare(source["episodes"],row["episodes"])
    return (row["wins"]>0 and not comp["lost"] and
            (comp["gained"]>0 or row["jitter"]<=.95*source["jitter"]))


def training():
    plan=read(D/"plan.json")
    results={}
    cases=[]
    for m,programs in plan["programs"].items():
        results[m]=panel={k:collect(schedule(m,"fit",k,v)) for k,v in programs.items()}
        for suite,_ in TASKS:
            rows={k:split(row,suite) for k,row in panel.items()}
            options=[k for k,v in rows.items() if k not in ("source","low","high","state")
                     and eligible(rows["source"],v)]
            if options:
                best=min(options,key=lambda k:(-rows[k]["wins"],rows[k]["jitter"],k))
                cases.append(dict(m=m,suite=suite,arm=best,code=programs[best],options=options))
    save(D/"training.json",dict(rows=results,cases=cases,plan=sha(D/"plan.json")))
    print(cases)


if __name__=="__main__":
    init()
    training()
