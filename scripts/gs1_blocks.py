"""Causal interventions on six disjoint groups of the actual GS1 expert."""
import json
import sys
from collections import Counter
from pathlib import Path

from gs1_run import ROOT, STAGE, INPUTS, S, PLAN, sha

D = ROOT / "artifacts/gs1-blocks"
GROUPS = ["attention_0_5", "mlp_0_5", "attention_6_11", "mlp_6_11",
          "attention_12_17", "mlp_12_17"]
ARMS = ["base", "q1", "teacher", "self", "parent", "noise", "astra"]
FREEZE = "a0c45a9dfa1d045348b628945260c77f6207b0307c8a81bf3656dc290a716977"


def save(path, obj):
    with path.open("x") as f:
        json.dump(obj, f, indent=2, allow_nan=False)


def read(path):
    return json.loads(path.read_text())


def validate(x):
    if (type(x) is not list or len(x) != 6 or
            any(type(v) not in (float, int) or not 0 <= v <= 1.5 for v in x)):
        raise ValueError("expected six gains in [0,1.5]")
    return x


def index(key):
    if ".layers." not in key:
        if key in ("model.action_in_proj", "model.action_out_proj",
                   "model.time_mlp_in", "model.time_mlp_out"):
            return None
        raise ValueError(key)
    layer, kind, _ = key.split(".layers.")[1].split(".")
    return 2 * (int(layer) // 6) + {"mlp": 1, "self_attn": 0}[kind]


def check():
    if sha(STAGE/"inputs.json") != INPUTS:
        raise ValueError("inputs")
    manifest = read(STAGE/"inputs.json")
    if sha(PLAN) != next(r["sha256"] for r in manifest["files"] if ROOT/r["path"] == PLAN):
        raise ValueError("plan")
    for f in ("adapter_model.safetensors", "adapter_config.json"):
        if sha(S/f) != manifest["localized"]["adapters/gs1/lora_s1000/"+f]:
            raise ValueError(f)


def compile_arm(name, gains):
    import numpy as np
    sys.path.insert(0, str(ROOT/"external/ALTER"))
    from wsp_cl.lora import load_adapter, save_adapter
    validate(gains)
    check()
    dest = D/name
    if dest.exists():
        raise FileExistsError(dest)
    _, src = load_adapter(S)
    counts = Counter(index(k) for k in src)
    if counts != {0:24, 1:18, 2:24, 3:18, 4:24, 5:18, None:4}:
        raise ValueError(counts)
    edits = {}
    for k, (a, b, scale) in src.items():
        if scale != 1:
            raise ValueError(k)
        i = index(k)
        edits[k] = a, b if i is None else b * gains[i]
    save_adapter(edits, dest, S, dict(operator="depth_family_gain", params=dict(zip(GROUPS, gains)),
                 base_adapter=str(S), source_hash=sha(S/"adapter_model.safetensors")))
    _, stored = load_adapter(dest)
    for k, (a, b) in edits.items():
        x, y, s = stored[k]
        if s != 1 or not np.array_equal(a, x) or not np.array_equal(b.astype("float32"), y):
            raise ValueError(k)
    return sha(dest/"adapter_model.safetensors")


def init():
    check()
    D.mkdir()
    controls = {f"drop{i}":[int(i != j) for j in range(6)] for i in range(6)}
    controls["uniform"] = [0.8]*6
    save(D/"design.json", dict(inputs=INPUTS, plan=sha(PLAN), editor_freeze=FREEZE,
        arms=ARMS, groups=GROUPS, controls=controls, source=sha(S/"adapter_model.safetensors"),
        compiler=sha(Path(__file__)), scope="practice only",
        panel="exclude gs1_run.IDS, first 2 per tier dev, next 6 per tier probe",
        metric="strict successes by tier, equal tier mean, paired wins and losses vs S and base",
        rule="one program per editor given S and six ablations on dev, no retries or selection. "
             "Invalid programs reported separately. Probe S, uniform and every valid unique policy."))
    save(D/"controls.json", {name:compile_arm(name, x) for name,x in controls.items()})


if __name__ == "__main__":
    init()
