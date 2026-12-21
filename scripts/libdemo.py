"""Stage a small pinned set of LIBERO demonstrations and check processor compatibility."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from safetensors.numpy import load_file

D = Path(__file__).resolve().parents[1]/"data/libdemo"
PINS = json.loads(Path(__file__).with_name("libdemo_files.json").read_text())
V21 = "affa19c0de0f6bce2a7edd26dddef8a532e7e6f6"
V30 = "86958911c0f959db2bbbdb107eb3e17c5f9c798e"
MODEL = "6721902bc4d61e50a3bfdb11dfb4cb626f05d102"
TASKS = {"libero_goal:0":19, "libero_goal:1":17, "libero_object:0":24, "libero_spatial:0":34}


def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()


def fetch(key):
    dest = D/key
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        rev = V21 if key.startswith("v21/") else V30
        url = "https://huggingface.co/datasets/HuggingFaceVLA/libero/resolve/"+rev+"/"+key.removeprefix("v21/")
        with TemporaryDirectory(dir=dest.parent) as folder:
            tmp = Path(folder)/"file"
            subprocess.run(["curl","-fsSL","--retry","2",url,"-o",str(tmp)],check=True)
            if sha(tmp)!=PINS[key]:
                raise ValueError(key)
            dest.hardlink_to(tmp)
    if sha(dest)!=PINS[key]:
        raise ValueError(key)


def summarize(task_id,task,episodes):
    actions,closes,ids = [],[],[]
    for e in [e for e in episodes if e["tasks"]==[task]][:3]:
        i = e["episode_index"]
        path = f"v21/data/chunk-{i//1000:03}/episode_{i:06}.parquet"
        if path not in PINS:
            raise ValueError(path)
        x = pq.read_table(D/path)
        if (len(x)!=e["length"] or x["frame_index"].to_pylist()!=list(range(len(x)))
            or set(x["episode_index"].to_pylist())!={i} or set(x["task_index"].to_pylist())!={task_id}):
            raise ValueError(i)
        for camera in ("observation.images.image","observation.images.image2"):
            if x[camera].null_count:
                raise ValueError(camera)
            with Image.open(io.BytesIO(x[camera][0].as_py()["bytes"])) as img:
                if img.mode!="RGB" or img.size!=(256,256):
                    raise ValueError(camera)
                img.verify()
        a = np.stack(x["action"].to_numpy()).astype(float)
        s = np.stack(x["observation.state"].to_numpy())
        if (s.shape!=(len(x),8) or a.shape!=(len(x),7) or not np.isfinite(s).all()
            or not np.isfinite(a).all() or not np.isin(a[:,6],[-1,1]).all()):
            raise ValueError(i)
        close = np.flatnonzero(a[:,6]>0)
        if len(close):
            closes.append(close[0]/len(a))
        actions.append(a)
        ids.append(i)
    all_a = np.concatenate(actions)
    return dict(task=task,episode_ids=ids,frames=len(all_a),
                action_mean=all_a.mean(0).round(4).tolist(),action_std=all_a.std(0).round(4).tolist(),
                action_min=all_a.min(0).round(4).tolist(),action_max=all_a.max(0).round(4).tolist(),
                jitter=round(float(np.mean([np.abs(np.diff(a,n=2,axis=0)).mean() for a in actions])),5),
                first_close_fraction=round(float(np.mean(closes)),4) if closes else None)


def main():
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch,PINS))
    stats=json.loads((D/"meta/stats.json").read_text())
    model=Path.home()/".cache/huggingface/hub/models--HuggingFaceVLA--smolvla_libero/snapshots"/MODEL
    checks={}
    for path in sorted(model.glob("policy_*processor_step*.safetensors")):
        stored=load_file(path)
        errors=[np.max(np.abs(stored[k+"."+stat]-stats[k][stat])) for k in ("action","observation.state") for stat in ("mean","std")]
        if not max(errors)<1e-6:
            raise ValueError(path)
        checks[path.name]=dict(sha256=sha(path),max_abs_error=float(max(errors)))
    if len(checks)!=2:
        raise ValueError("expected two processor snapshots")
    names={r["task_index"]:r["task"] for r in map(json.loads,(D/"v21/meta/tasks.jsonl").read_text().splitlines())}
    episodes=list(map(json.loads,(D/"v21/meta/episodes.jsonl").read_text().splitlines()))
    result=dict(dataset="HuggingFaceVLA/libero",episodes_revision=V21,stats_revision=V30,
                model="HuggingFaceVLA/smolvla_libero",model_revision=MODEL,processors=checks,
                files=PINS,sampling="first three episodes per task, train split",
                metrics="Pooled frame moments. Mean within-episode absolute second difference over seven actions. Mean relative time of first +1 gripper command over episodes with +1.",
                tasks={k:summarize(t,names[t],episodes) for k,t in TASKS.items()})
    out=D/"summary.json"
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(out,sha(out))


if __name__=="__main__":
    main()
