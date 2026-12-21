import json
import os
import time
from pathlib import Path
from gs1_blocks import ROOT, save, read, sha

D = ROOT/"artifacts"/os.getenv("YELLOW_RUN","yellow-001")
QUEUE = D/"queue"
ARMS = ["astra","base","teacher","self"]
PANELS = {"dev":list(range(201,205)), "check":list(range(301,305)), "eval":list(range(401,431))}
PADDING = "W['model.action_in_proj.weight'][:,6:] = 0"


def init():
    QUEUE.mkdir(parents=True)
    save(D/"design.json",dict(panels=PANELS,arms=ARMS,rounds=2,shadow=[False,True],
        scope="Independent reconstruction on bendca61 checkpoint",paper_control=PADDING,
        rule="Dev ranking by successes then lower jitter. Fresh checker requires more successes, "
             "no loss of previous successes and lower jitter versus source. Only confirmed patches "
             "advance. Evaluate source and padding control regardless. Never select on eval.",
        scripts={k:sha(ROOT/f"scripts/{k}.py") for k in
                 ("yellow_jobs","yellow_worker","yellow_sim","grasp_tensor","so101_rollout")},
        checkpoint=sha(ROOT/"data/hf-grasp/alternative/model/model.safetensors")))


def submit(stage,name,chain):
    paths = []
    for i in PANELS[stage]:
        for shadow in (False,True):
            path = QUEUE/f"{stage}-{name}-{i}-{int(shadow)}.json"
            job = dict(seed=i,shadow=shadow,chain=chain,probe=stage=="dev" and i==201 and not shadow)
            if not any(path.with_suffix(s).exists() for s in (".active",".job",".json")):
                save(path.with_suffix(".new"),job)
                path.with_suffix(".new").rename(path.with_suffix(".job"))
            paths.append((path,job))
    return paths


def collect(paths):
    rows = []
    for path,job in paths:
        deadline = time.time()+900
        while not path.exists():
            if time.time()>deadline:
                raise TimeoutError(path)
            time.sleep(.3)
        row = read(path)
        if row["job"]!=job or "error" in row:
            raise ValueError(row)
        if rows and rows[0]["patches"]!=row["patches"]:
            raise ValueError("different weights")
        rows.append(row)
    if any("rejected" in r for r in rows):
        if not all("rejected" in r for r in rows):
            raise ValueError("inconsistent rejection")
        return {"rejected":rows[0]["rejected"]}
    eps = [r["episode"] for r in rows]
    for a,b in zip(eps[::2],eps[1::2]):
        if a["xy"]!=b["xy"] or a["image_sha256"]==b["image_sha256"]:
            raise ValueError("lighting pair")
    return dict(patches=rows[0]["patches"],episodes=eps,probe=rows[0].get("probe"),
                wins=sum(e["success"] for e in eps),jitter=sum(e["jitter"] for e in eps)/len(eps))


if __name__=="__main__":
    init()
    print(collect(submit("dev","source",[])))
