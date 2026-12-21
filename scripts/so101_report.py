"""Verify paired physical placements, tensor identities and strict outcomes."""
import sys
from pathlib import Path
import hashlib
import json
import math
from so101_panel import D, ARMS, ROOT, SEEDS, read, sha, scene, gains
from gs1_blocks import save


def parse_log(path,arm,seed):
    rows = [json.loads(x) for x in path.read_text().splitlines() if x.startswith("{")]
    change, start, *chunks, result = rows
    if (change["arm"] != arm or any(r["seed"]!=seed for r in (change,start,result)) or
            [r["step"] for r in chunks] != list(range(0,750,50)) or
            result["steps"]!=750 or result["hold_steps"]!=30 or
            result["success"] != (result["terminal_supported_steps"]>=30)):
        raise ValueError(path)
    for expected,key,z in zip(scene(seed),["start","tray"],[.03,.01]):
        if math.dist(expected+[z],start[key])>1e-6:
            raise ValueError("placement")
    if (change["before"] == change["after"]) != (gains(arm)==[1]*6):
        raise ValueError("weight change")
    return dict(start=start,change=change,result=result,log_sha256=sha(path))


def expected_hash(arm):
    import numpy as np
    from safetensors import safe_open
    path = ROOT/"data/hf-grasp/alternative/model/model.safetensors"
    with safe_open(str(path), framework="numpy") as f:
        w = f.get_tensor("model.action_out_proj.weight").copy()
    if w.shape != (32,720) or w.dtype != np.float32:
        raise ValueError("readout type")
    w[:6] *= np.array(gains(arm),dtype=w.dtype)[:,None]
    return hashlib.sha256(w.tobytes()).hexdigest()


def main():
    design = read(D/"prompt.json")
    if ARMS != design["arms"] or SEEDS != design["seeds"]:
        raise ValueError("design changed")
    calls = {k:read(D/f"{k}.json") for k in ARMS}
    rows = {}
    summary = {}
    for k in ["source",*ARMS]:
        if gains(k) is None:
            continue
        records = [parse_log(D/f"{k}-{s}.log",k,s) for s in SEEDS]
        if {r["change"]["after"] for r in records}!={expected_hash(k)}:
            raise ValueError("unstable policy")
        rows[k] = records
        if [r["start"] for r in records]!=[r["start"] for r in rows["source"]]:
            raise ValueError("unpaired")
        summary[k] = {metric:sum(r["result"][metric] for r in records)
                      for metric in ("success","remained_released_on_tray")}
    if len({r["change"]["before"] for group in rows.values() for r in group})!=1:
        raise ValueError("policy source changed")
    save(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"docs/so101-edit.json",dict(design=design,calls=calls,rows=rows,summary=summary,
        model=read(ROOT/"scripts/hf_grasp_files.json")["model"]["model.safetensors"],
        scripts={k:sha(ROOT/"scripts"/(k+".py")) for k in
                 ("so101_rollout","so101_panel","so101_edit","so101_report","gs1_transfer")}))
    print(summary)


if __name__ == "__main__":
    main()
