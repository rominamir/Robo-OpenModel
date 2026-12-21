"""Run a paired subset of the official ALTER practice plan, one policy per process."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/alter"
SIM = DATA / "sim"
BASE = DATA / "base"
RELEASE = DATA / "release"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", required=True)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--episode-id", action="append", default=[])
    args = parser.parse_args()
    os.environ.update(WSP_DATA_ROOT=str(SIM), WSP_BASE_POLICY=str(BASE),
                      WSP_ARTIFACTS=str(RELEASE), LIBERO_CONFIG_PATH=str(SIM/"libero/config"),
                      HF_HUB_CACHE=str(DATA/"tokenizer-cache"), HF_HUB_OFFLINE="1",
                      MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl", OMP_NUM_THREADS="8",
                      CUDA_VISIBLE_DEVICES="0", MUJOCO_EGL_DEVICE_ID="0")
    sys.path.insert(0, str(ROOT / "external/ALTER"))
    from wsp_eval import evalrun as ev
    ev.check_name(args.arm)
    parent = ev.load_plan(RELEASE / "plans/ss0_practice.json")
    if parent["split"] != "practice":
        raise ValueError("Expected practice plan")
    ids = args.episode_id or [next(e["episode_id"] for e in parent["episodes"] if e["tier"] == "new")]
    episodes = [e for e in parent["episodes"] if e["episode_id"] in ids]
    if len(episodes) != len(ids):
        raise ValueError("Unknown or duplicate practice ID")
    plan = ev.build_plan("paired_practice", "practice", parent["new_task"], episodes,
                         {"of_sha256": parent["episodes_sha256"]}, parent["render"])
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    plan_path = out / "subset.json"
    ev.write_plan(plan, plan_path)
    adapter = None
    if args.adapter:
        source = args.adapter.resolve()
        adapter = out / "adapter"
        shutil.copytree(source, adapter)
        cfg = adapter / "adapter_config.json"
        text = cfg.read_text().replace("${WSP_BASE_POLICY}", str(BASE))
        cfg.write_text(text)
        adapter = str(adapter)
    opts = dict(adapter=adapter, base=str(BASE), out_root=out/"eval")
    run = ev.prepare(args.arm, plan_path, **opts)
    ev.run_shard(args.arm, plan_path, run_id=run["run_id"], **opts)
    ev.finalize(args.arm, "practice", out_root=opts["out_root"])
    records, dropped = ev.read_parts(Path(run["out"]))
    if dropped or sorted(r["episode_id"] for r in records) != sorted(ids):
        raise RuntimeError("Episode coverage mismatch")
    receipt = {"evidence": "fresh ALTER practice subset", "editor_sessions": 0,
               "script_sha256": ev.sha256_file(__file__), "plan_sha256": plan["episodes_sha256"],
               "arm": args.arm, "episodes": [{k: r[k] for k in ("episode_id","success","steps","adapter_sha256")} for r in records]}
    ev.write_json(out / "receipt.json", receipt)
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
