"""Record native ss0 moments and run only the reviewed fixed ALTER session_s0.5 program."""
import argparse, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "external/ALTER"
DATA = ROOT / "data/alter"
ACTS = DATA / "moments"
PROBES = DATA / "moments-probes"
ADAPTERS = DATA / "runtime/adapters/ss0"
ROLES = ["newtask", "guard_practice", "guard_practice_a"]

def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--gpu", default="1")
    p.add_argument("--record-only", action="store_true")
    args = p.parse_args()
    out = args.out.resolve()
    out.mkdir(parents=True,exist_ok=False)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=args.gpu, PYTHONPATH=os.pathsep.join(filter(None,[str(REPO),os.environ.get("PYTHONPATH")])),
               WSP_PROBES=str(PROBES), WSP_BASE_POLICY=str(DATA/'base'),
               WSP_ARTIFACTS=str(DATA/'runtime'), WSP_DATA_ROOT=str(DATA),
               HF_HUB_CACHE=str(DATA/'tokenizer-cache'), HF_HUB_OFFLINE="1",
               OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8", PYTHONUNBUFFERED="1")
    config = json.loads((ROOT/"configs/alter-baseline.json").read_text())
    commit = subprocess.check_output(["git","rev-parse","HEAD"], cwd=REPO,text=True).strip()
    if commit != config["source"]["commit"] or subprocess.check_output(["git","status","--porcelain","--untracked-files=no"],cwd=REPO):
        raise ValueError("Expected unchanged ALTER checkout")
    PROBES.mkdir(exist_ok=True)
    for name in ("guard","newtask"):
        for ext in ("json","npz"):
            src = DATA/"release/probes"/f"{name}_probe_set.{ext}"
            dest = PROBES/src.name
            if not dest.exists():
                shutil.copyfile(src,dest)
            if sha(src)!=sha(dest):
                raise ValueError(f"Probe mismatch {src}")
    receipt = dict(source_commit=commit, driver_sha256=sha(Path(__file__)),
                   base_sha256=sha(DATA/"base/model.safetensors"),
                   tokenizer=json.loads((DATA/"tokenizer-cache/manifest.json").read_text()),
                   kind="fixed_program_replay",editor_sessions=0,robot_episodes=0,
                   gpu=args.gpu,commands=[],roles={})
    def run(argv, log):
        receipt["commands"].append(argv)
        with (out/log).open("x") as f:
            subprocess.run(argv,cwd=REPO,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    todo=[role for role in ROLES if not (ACTS/role/"meta.json").is_file()]
    if todo:
        run([sys.executable,"scripts/moments/record_acts.py","--out-dir",str(ACTS),
             *[arg for role in todo for arg in ("--role",role)]],"record.log")
    for role in ROLES:
        meta=ACTS/role/"meta.json"
        info=json.loads(meta.read_text())
        if not info["reference_checked"] or len(info["modules"]) != 130 or info["policy"]["adapter"] is not None:
            raise ValueError("Invalid recording")
        for key,desc in info["modules"].items():
            if sha(meta.parent/f"{key}.npz")!=desc["sha256"]:
                raise ValueError(f"Invalid recording for {key}")
        receipt["roles"][role]={"meta_sha256":sha(meta),"samples":info["samples"],"modules":len(info["modules"])}
    if not args.record_only:
        starting=ADAPTERS/"lora_s1000"
        program=REPO/"programs/session_s0.5/program.py"
        run([str(ROOT/".venv-alter/bin/python"),"-m","wsp_cl.program_env","--program",str(program),
             "--s-dir",str(starting),"--stats",str(ACTS),"--out",str(out/"adapter")],"program.log")
        import numpy as np
        from safetensors.numpy import load_file
        reference=ADAPTERS/"edits/agent/session_s0.5/adapter_model.safetensors"
        rebuilt=out/"adapter/adapter_model.safetensors"
        a,b=load_file(str(reference)),load_file(str(rebuilt))
        if a.keys()!=b.keys() or any(a[k].shape!=b[k].shape or a[k].dtype!=b[k].dtype for k in a):
            raise ValueError("Released and generated adapter layouts differ")
        deltas={k:float(np.max(np.abs(a[k].astype(float)-b[k]))) for k in a}
        receipt.update(starting_sha256=sha(starting/"adapter_model.safetensors"),program_sha256=sha(program),
                       reference_sha256=sha(reference),replay_sha256=sha(rebuilt),
                       max_abs_delta=max(deltas.values()),different_tensors=sum(v!=0 for v in deltas.values()),
                       tensor_count=len(a),identical_file=sha(reference)==sha(rebuilt))
        (out/"tensor_deltas.json").write_text(json.dumps(deltas,allow_nan=False,indent=2))
    (out/"receipt.json").write_text(json.dumps(receipt,allow_nan=False,indent=2))
    print(json.dumps(receipt["roles"]))
if __name__=="__main__":
    main()
