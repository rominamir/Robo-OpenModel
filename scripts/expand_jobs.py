"""A new paired panel, without changing either frozen Qwen tensor or robot driver."""
import os
from pathlib import Path
from unittest.mock import patch
from libpatch_jobs import ROOT, MODELS, CONTROL, save, read, sha
import libpatch_jobs as jobs

D=ROOT/"artifacts"/os.getenv("EXPAND_RUN","expand-001")
FREEZE="3c1e5c2dad761fed65f36113af5a1969a13ae68090eef87889d81b78bad6724d"
TASKS=(("goal",5),("goal",7),("object",5),("object",8),("spatial",6),("spatial",9))
SPLITS={"observe":[7,8],"score":[21,22,23,24,25,26]}
ARMS=("astra","base","context","edited")


def cases():
    for m in MODELS:
        for suite,task in TASKS:
            yield m,suite,task


def key(m,suite,task):
    return f"{m}-{suite}-{task}"


def requests(case,stage,arm,code):
    m,suite,task=case
    for i in SPLITS[stage]:
        path=D/m/f"{stage}-{arm}-{suite}-{task}-{i}.json"
        yield path,dict(suite=suite,task=task,index=i,seed=6000+i,code=code,probe=False)


def submit(case,stage,arm,code):
    for path,req in requests(case,stage,arm,code):
        if not any(path.with_suffix(x).exists() for x in (".json",".job",".active")):
            save(path.with_suffix(".new"),req)
            path.with_suffix(".new").rename(path.with_suffix(".job"))


def collect(case,stage,arm,code):
    with patch.object(jobs,"D",D):
        return jobs.collect(list(requests(case,stage,arm,code)))


def design():
    parent=ROOT/"artifacts/rewrite-002/freeze.json"
    if sha(parent)!=FREEZE:
        raise ValueError("editor drift")
    old=read(ROOT/"artifacts/rewrite-001/plan.json")
    used=old["fit"]+old["transfer"]+read(parent.with_name("plan.json"))["transfer"]
    if set(map(tuple,used)).intersection(TASKS):
        raise ValueError("reused task")
    return dict(freeze=FREEZE,tasks=list(map(list,TASKS)),excluded=used,models=list(MODELS),
        arms=list(ARMS),control=CONTROL,splits=SPLITS,
        rule="Same one-shot interface. No retries or tuning. Compare program validity, conditional "
             "success, paired changes versus unchanged and padding, and reproduction of prior programs. "
             "Post-generation sensitivity check only: swap observation metrics between the two tasks "
             "in each suite at fixed instruction and robot. No deployment of those outputs.",
        hashes={k:sha(ROOT/f"scripts/{k}.py") for k in ("expand_jobs","libpatch_sim","libpatch_jobs",
        "rewrite_io","rewrite_fit","rewrite_readout","rewrite_confirm","grasp_tensor","yellow_editors")})


def init():
    D.mkdir()
    save(D/"plan.json",design())
    for m in MODELS:
        (D/m).mkdir()
    for case in cases():
        submit(case,"observe","source",None)
        submit(case,"score","source",None)
        submit(case,"score","padding",CONTROL)


if __name__=="__main__":
    init()
