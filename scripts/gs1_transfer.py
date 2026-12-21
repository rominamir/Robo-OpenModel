"""Run frozen editors once on paired GS1 interventions and evaluate their programs."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from gs1_blocks import (ARMS, D, FREEZE, GROUPS, ROOT, S, check, compile_arm,
                        read, save, sha, validate)

PT = ROOT/"artifacts/pt-001"
TIERS = ["new", "a", "anchor"]


def parse(raw, outer=False):
    try:
        return validate(json.loads(raw))
    except (TypeError, ValueError):
        return None


def collect(stage, expected):
    from gs1_local_sim import panel
    merged = {}
    identity = None
    for path in sorted(D.glob(stage+"*/audit.json")):
        data = read(path)
        if identity is not None and identity != data["identity"]:
            raise ValueError("unpaired episodes")
        identity = data["identity"]
        for arm, row in data["arms"].items():
            if arm in merged or row["adapter"] != expected[arm]:
                raise ValueError(arm)
            if set(row["results"]) != set(panel(stage)):
                raise ValueError("panel mismatch")
            merged[arm] = row
    if merged.keys() != expected.keys():
        raise ValueError("incomplete results")
    return dict(identity=identity, arms=merged)


def outcomes(row):
    return [[r["strict"] for _, r in sorted(row["results"].items()) if r["tier"] == tier]
            for tier in TIERS]


def prepare():
    check()
    controls = read(D/"controls.json")
    del controls["uniform"]
    dev = collect("dev", dict(source=sha(S/"adapter_model.safetensors"), **controls))
    evidence = {"unchanged":outcomes(dev["arms"]["source"])}
    for i, group in enumerate(GROUPS):
        evidence["remove_"+group] = outcomes(dev["arms"]["drop"+str(i)])
    prompt = f"""Edit a pi0.5 robot policy for LIBERO. The trained rank-32 LoRA S learned to put the bowl on the stove after a position swap. It may interfere with the old layout and other tasks. Choose six continuous gains for the LoRA weight deltas. Each gain multiplies B in B @ A across the specified expert layers, inclusive. 0 removes that update, 1 retains S, 1.5 amplifies it. Action and time projections stay unchanged.
Paired simulator evidence for unchanged S and removing one group at a time. Each row has three lists of binary strict successes, in order [new swap, original goal, one unrelated object task]. Each list contains the same two scenes across rows. Maximize the equal-weight mean across the three tiers on unseen scenes. Small samples and interacting edits make simple extrapolation uncertain.
{json.dumps(evidence)}
Return ONLY a JSON array of six numbers in [0,1.5] in this order {json.dumps(GROUPS)}. No tools or explanation."""
    save(D/"prompt.json", dict(prompt=prompt, dev=dev))


def qwen():
    import torch
    from lift_editor import apply, load_model, wrap
    if sha(PT/"freeze.json") != FREEZE:
        raise ValueError("checkpoint freeze")
    pins = read(PT/"freeze.json")["pins"]
    prompt = read(D/"prompt.json")["prompt"]
    model, tok = load_model()
    inputs = tok(wrap(tok, prompt), return_tensors="pt").to("cuda")
    for arm in ARMS:
        if arm == "astra":
            continue
        if arm != "base":
            for suffix in (".json", ".safetensors"):
                if sha(PT/(arm+suffix)) != pins[arm+suffix]:
                    raise ValueError(arm)
            param, original = apply(model, PT/(arm+".safetensors"))
        with torch.inference_mode():
            y = model.generate(**inputs, max_new_tokens=160, do_sample=False)[0,inputs.input_ids.shape[1]:]
            raw = tok.decode(y, skip_special_tokens=True)
            if arm != "base":
                param.copy_(original)
                if not torch.equal(param, original):
                    raise ValueError("restore")
        save(D/(arm+".json"), dict(program=parse(raw), tokens=len(y),
             patch=pins.get(arm+".safetensors"), model=read(PT/"freeze.json")["base"]))


def astra():
    import recursive_inference as engine
    engine.parse = parse
    engine.astra(read(D/"prompt.json")["prompt"], D/"astra.json", False)


def simulate(job):
    stage, gpu, arms = job
    out = D/(stage+str(gpu))
    args = [str(ROOT/".venv-sim/bin/python"), "scripts/gs1_local_sim.py", str(out), str(gpu), stage]
    with out.with_suffix(".log").open("x") as f:
        subprocess.run(args+[k+"="+str(S if k=="source" else D/k) for k in arms],
                       cwd=ROOT, check=True, stdout=f, stderr=subprocess.STDOUT)


def run(stage):
    if stage == "dev":
        arms = ["source"]+["drop"+str(i) for i in range(6)]
        jobs = [(stage, 0, arms[:4]), (stage, 1, arms[4:])]
    else:
        hashes = dict(source=sha(S/"adapter_model.safetensors"), uniform=read(D/"controls.json")["uniform"])
        unique = {}
        for arm in ARMS:
            x = read(D/(arm+".json"))["program"]
            if x is not None:
                hashes[arm] = compile_arm(arm, x)
        for name, digest in hashes.items():
            unique.setdefault(digest, name)
        save(D/"policies.json", dict(hashes=hashes, unique=unique))
        jobs = [(stage,i,list(unique.values())[i::2]) for i in range(2)]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(simulate, jobs))


def editors():
    prepare()
    with ThreadPoolExecutor(2) as pool:
        tasks = [pool.submit(subprocess.run, [str(ROOT/".venv-train/bin/python"), __file__, cmd],
                 cwd=ROOT, check=True, env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
                 for cmd in ("astra","qwen")]
        for task in tasks:
            task.result()


if __name__ == "__main__":
    for step in sys.argv[1:]:
        {"dev":lambda:run("dev"), "probe":lambda:run("probe"), "editors":editors,
         "astra":astra, "qwen":qwen}[step]()
