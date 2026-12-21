"""Local CPU preflight for exploratory transfer. Never opens records or a final plan."""
from collections import Counter
import json
from pathlib import Path
import subprocess
import sys

from gs1_stage import adapter, plan, release, root, runtime, sha, source, stage

repo = Path("external/ALTER")
sys.path.insert(0, str(repo.resolve()))
from wsp_eval import evalrun


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def main():
    inputs = json.loads((stage/"inputs.json").read_text())
    require(inputs["revision"] == release and len(inputs["files"]) == 15, "Bad receipt")
    for row in inputs["files"]:
        path = Path(row["path"])
        require(path.resolve().is_relative_to(source.resolve()) and sha(path) == row["sha256"], path)
    for name, digest in inputs["localized"].items():
        require(sha(runtime/name) == digest, name)
    require(sha(runtime/adapter/"adapter_model.safetensors") == sha(source/adapter/"adapter_model.safetensors"), "S")
    new = evalrun.load_plan(source/plan)
    old = evalrun.load_plan(root/"release/plans/ss0_practice.json")
    require(new["split"] == "practice" and new["new_task"] == "libero_goal_swap:1", "Wrong plan")
    cases = new["episodes"]
    require(all(e["split"] == "practice" for e in cases), "Contaminated plan")
    counts = Counter(e["tier"] for e in cases)
    require(counts == {"new": 100, "a": 50, "anchor": 50}, "Wrong coverage")
    prior = {e["episode_id"] for e in old["episodes"]}
    shared = Counter(e["tier"] for e in cases if e["episode_id"] in prior)
    require(shared == {"anchor": 50}, "Unexpected overlap")
    probes = source/"probes/gs1"
    guard = json.loads((probes/"guard_probe_set.json").read_text())
    require(guard["a_leak_check"]["task"] == "libero_goal:1" and guard["a_leak_check"]["episodes"] == [], "Tier a leakage")
    for name, spec in json.loads((probes/"manifest.json").read_text()).items():
        require(sha(probes/(name+"_probe_set.npz")) == spec["sha256"], name)
    layouts = {e["suite"] for e in cases if e["tier"] == "new"}
    files = json.loads((root/"asset-manifest.json").read_text())
    common = {r["path"]: r["sha256"] for r in files if r["path"].startswith(str(root/"base")+"/")
              or any(r["path"].startswith(str(root/"release/layouts/farm"/s)+"/") for s in layouts)}
    require(str(root/"base/model.safetensors") in common, "Missing robot base")
    for suite in layouts:
        require(any(Path(p).parent.name == suite and p.endswith(".pruned_init") for p in common), suite)
    for path, digest in common.items():
        require(sha(Path(path)) == digest, path)
    commit = subprocess.check_output(["git","rev-parse","HEAD"],cwd=repo,text=True).strip()
    require(commit == json.loads(Path("configs/alter-baseline.json").read_text())["source"]["commit"]
            and not subprocess.check_output(["git","status","--porcelain","--untracked-files=no"], cwd=repo), "Checkout changed")
    print(json.dumps(dict(inputs_verified=True, transfer_ready=False, episodes_run=0, source=commit,
                          inputs_sha256=sha(stage/"inputs.json"), driver_sha256=sha(Path(__file__)),
                          shared_input_manifest_sha256=sha(root/"asset-manifest.json"),
                          layout_suites=sorted(layouts), counts=counts, shared_with_ss0=shared), indent=2))


if __name__ == "__main__":
    main()
