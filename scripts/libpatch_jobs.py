"""Shared protocol and matched robot rollout queue for the LIBERO patch experiment."""
import os
import sys
import time
import json
import traceback
from gs1_blocks import ROOT, save, read, sha

D = ROOT/"artifacts"/os.getenv("LIBPATCH_RUN","libpatch-001")
MODELS = ("hf","lerobot")
TASKS = (("goal",1),("object",0),("spatial",0))
SPLITS = {"dev":[1,2], "test":[11,12,13,14]}
ARMS = ("astra","base","teacher","self")
CONTROL = "W['model.action_in_proj.weight'][:,7:] = 0"


def submit(model,stage,arm,code):
    q = D/model
    files = []
    for suite,task in TASKS:
        for i in SPLITS[stage]:
            path = q/f"{stage}-{arm}-{suite}-{i}.json"
            req = dict(suite=suite,task=task,index=i,seed=6000+i,code=code,
                       probe=stage=="dev" and suite=="goal" and i==1)
            if not any(path.with_suffix(x).exists() for x in (".json",".job",".active")):
                save(path.with_suffix(".new"),req)
                path.with_suffix(".new").rename(path.with_suffix(".job"))
            files.append((path,req))
    return files


def init():
    D.mkdir()
    save(D/"plan.json",dict(models=MODELS,tasks=TASKS,splits=SPLITS,arms=ARMS,rounds=2,
        control=CONTROL,policy="Require at least one success on dev before editing. One patch per model across tasks. "
        "Select each editor's valid program by dev successes, then lower jitter then earlier round. "
        "Compare all selected proposals and both controls on independent paired test starts. "
        "No promotion or test feedback. Report invalid proposals separately.",
        hashes={f:sha(ROOT/f"scripts/{f}.py") for f in
                ("libpatch_jobs","libpatch_sim","yellow_worker","grasp_tensor")}))
    for model in MODELS:
        (D/model).mkdir()
        submit(model,"dev","source",None)


def collect(files):
    results=[]
    for path,req in files:
        end=time.monotonic()+1200
        while not path.exists():
            if time.monotonic()>end:
                raise TimeoutError(path)
            time.sleep(.25)
        r=read(path)
        if "error" in r:
            raise RuntimeError(r["error"])
        if r["request"]!=req or (results and any(r.get(k)!=results[0].get(k)
                for k in ("model","patch","invalid","driver"))):
            raise ValueError(path)
        if r["driver"]!=read(D/"plan.json")["hashes"]["libpatch_sim"]:
            raise ValueError("runtime drift")
        results.append(r)
    first=results[0]
    if "invalid" in first:
        return {"invalid":first["invalid"]}
    eps=[r["episode"] for r in results]
    for e,(_,req) in zip(eps,files,strict=True):
        if (e["suite"]!="libero_"+req["suite"] or
             any(e[k]!=req[k] for k in ("task","index","seed"))):
            raise ValueError("incorrect task binding")
    return dict(model=first["model"],patch=first["patch"],probe=first.get("probe"),
                wins=sum(e["success"] for e in eps),jitter=sum(e["jitter"] for e in eps)/len(eps),
                episodes=eps)


def worker(model):
    os.environ["LIBPATCH_MODEL"]=model
    from yellow_worker import probe,catalog
    import libpatch_sim as sim
    from grasp_tensor import apply
    q=D/model
    driver=sha(ROOT/"scripts/libpatch_sim.py")
    p,pre,post=sim.load()
    params=dict(p.named_parameters())
    pristine={k:v.detach().cpu().clone() for k,v in params.items()}
    touched=set()
    while not (D/"stop").exists():
        tasks=sorted(q.glob("*.job"))
        if not tasks:
            time.sleep(.25)
            continue
        path=tasks[0]
        active=path.with_suffix(".active")
        try:
            path.rename(active)
        except FileNotFoundError:
            continue
        req=read(active)
        out=dict(request=req,driver=driver,model=dict(revision=sim.REV,files=sim.PINS),patch=None)
        handles=[]
        try:
            with sim.torch.no_grad():
                for k in touched:
                    params[k].copy_(pristine[k])
                    if not sim.torch.equal(params[k].cpu(),pristine[k]):
                        raise ValueError("restore failed")
            touched.clear()
            if req["code"] is not None:
                try:
                    out["patch"]=apply(p,req["code"])
                    touched.update(out["patch"]["tensors"])
                except ValueError as err:
                    out["invalid"]=str(err)[:200]
            if "invalid" not in out:
                if req["probe"]:
                    out["catalog"]=catalog(p)
                    handles,out["probe"]=probe(p)
                out["episode"]=sim.run(p,pre,post,req["suite"],req["task"],req["index"],req["seed"])
        except Exception:
            out["error"]=traceback.format_exc()
        finally:
            for h in handles:
                h.remove()
        tmp=path.with_suffix(".tmp")
        save(tmp,out)
        tmp.rename(path.with_suffix(".json"))


if __name__=="__main__":
    if len(sys.argv)==1:
        init()
    else:
        worker(sys.argv[1])
