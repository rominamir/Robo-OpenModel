"""Verify trajectory equality between the public LIBERO releases, excluding images."""
import json
from pathlib import Path
import subprocess
from concurrent.futures import ThreadPoolExecutor
from tempfile import TemporaryDirectory

import numpy as np
import pyarrow.parquet as pq
from safetensors.numpy import load_file
from libdemo import D, PINS, sha

REV = "a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4"
MODEL = "1611e7bf8e0769ca05e39c7604fdee32a96dd82d"
FILES = json.loads(Path(__file__).with_name("libdemo_mirror_files.json").read_text())


def fetch(key):
    dest = D/"mirror"/key
    if not dest.exists():
        dest.parent.mkdir(parents=True,exist_ok=True)
        url = "https://huggingface.co/datasets/lerobot/libero/resolve/"+REV+"/"+key
        with TemporaryDirectory(dir=dest.parent) as folder:
            tmp = Path(folder)/"file"
            subprocess.run(["curl","-fsSL","--retry","2",url,"-o",str(tmp)],check=True)
            if sha(tmp)!=FILES[key]:
                raise ValueError(key)
            dest.hardlink_to(tmp)
    if sha(dest)!=FILES[key]:
        raise ValueError(key)


def main():
    with ThreadPoolExecutor(5) as pool:
        list(pool.map(fetch,FILES))
    if FILES["meta/stats.json"]!=PINS["meta/stats.json"]:
        raise ValueError("global stats")
    stats=json.loads((D/"mirror/meta/stats.json").read_text())
    model=Path.home()/".cache/huggingface/hub/models--lerobot--smolvla_libero/snapshots"/MODEL
    checks={}
    for path in sorted(model.glob("policy_*processor_step*.safetensors")):
        stored=load_file(path)
        errors=[np.max(np.abs(stored[k+"."+stat]-stats[k][stat])) for k in ("action","observation.state") for stat in ("mean","std")]
        if not max(errors)<1e-6:
            raise ValueError(path)
        checks[path.name]=dict(sha256=sha(path),max_abs_error=float(max(errors)))
    if len(checks)!=2:
        raise ValueError("expected two processors")
    tasks={r["task_index"]:r["__index_level_0__"] for r in pq.read_table(D/"mirror/meta/tasks.parquet").to_pylist()}
    if sha(D/"v21/meta/tasks.jsonl")!=PINS["v21/meta/tasks.jsonl"]:
        raise ValueError("task manifest")
    names={r["task_index"]:r["task"] for r in map(json.loads,(D/"v21/meta/tasks.jsonl").read_text().splitlines())}
    if tasks!=names:
        raise ValueError("task names")
    data=pq.read_table([D/"mirror"/k for k in FILES if k.startswith("data/")])
    lengths={}
    for k in PINS:
        if not k.endswith(".parquet"):
            continue
        if sha(D/k)!=PINS[k]:
            raise ValueError(k)
        source=pq.read_table(D/k,columns=data.column_names)
        i=source["episode_index"][0].as_py()
        sample=data.filter(data["episode_index"].to_numpy()==i)
        for col in data.column_names:
            if not np.array_equal(np.stack(source[col].to_numpy()),np.stack(sample[col].to_numpy())):
                raise ValueError((i,col))
        lengths[i]=len(sample)
    report=dict(dataset="lerobot/libero",revision=REV,model="lerobot/smolvla_libero",model_revision=MODEL,
                processors=checks,files=FILES,reference_manifest_sha256=sha(Path(__file__).with_name("libdemo_files.json")),
                matching_task_names=len(names),matching_numeric_columns=data.column_names,
                matching_episodes=lengths,matching_frames=sum(lengths.values()),images_compared=False)
    path=D/"mirror-check.json"
    path.write_text(json.dumps(report,indent=2,allow_nan=False)+"\n")
    print(path,sha(path))


if __name__=="__main__":
    main()
