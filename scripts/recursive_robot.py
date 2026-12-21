"""Compile a bounded program into a fresh ALTER ss0 adapter from clean S.

For each editable module with S = BA, choose X minimizing
  tr((X-A)(N+ridge I)(X-A)^T) + guard tr(X G X^T).
N and G are practice input second moments normalized to mean eigenvalue one.
G interpolates the entire practice guard pool and its tier-a subset. The
solution also minimizes the analogous output loss after multiplying by B.
Group gains are applied to B after this solve. Action projections stay fixed.
"""
import io
import sys
import os
import hashlib
import json
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collections import Counter

if __name__ == "__main__":
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "data/alter/runtime/adapters/ss0/lora_s1000"
MOMENTS = ROOT / "data/alter/moments"
PINS = {
    "newtask": "3931db1333fb9109615dce1038a50281230d91dd5a5bab4b6b5424f78565f942",
    "guard_practice": "d2ab0b3ce7ebf9f64f79503cbcb9432306d332cccec50b049b198f78e3dab5e8",
    "guard_practice_a": "1ff2553fc9ab4973d0e613a2f41c10dc22438cc2d017c189d5a520903e2b2dc5",
}
SOURCE_PINS = {
    "adapter_model.safetensors": "56c50232907b104f6761be458707eeb4cf0af6f70ca82cde76a1ec38ba3a7436",
    "adapter_config.json": "94adb8b7bc3025ff619afc2db3776d9142379242e12a175acbc88d34b1ac87db",
}


def validate(program):
    if type(program) is not dict or set(program) != {
        "attention", "feedforward", "time", "guard", "tier_a", "ridge"
    }:
        raise ValueError("Invalid program fields")
    for key, value in program.items():
        low = 0.001 if key == "ridge" else 0
        if type(value) not in (int, float) or not low <= value <= 1:
            raise ValueError(key)


def checked(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Hash mismatch for {path}")
    return data


def normalized(c):
    scale = c.trace() / len(c)
    if not np.isfinite(scale) or scale <= 0:
        raise ValueError("Invalid practice moment")
    return c / scale


def solve(a, new, prior, spatial, p):
    if p["guard"] == 0:
        return a.copy()
    h = normalized(new)
    h.flat[::len(h)+1] += p["ridge"]
    rhs = h @ a.T
    h += (p["guard"] * (1 - p["tier_a"])) * normalized(prior)
    h += (p["guard"] * p["tier_a"]) * normalized(spatial)
    return np.linalg.solve(h, rhs).T


def group(name):
    if ".self_attn." in name:
        return "attention"
    if ".mlp." in name:
        return "feedforward"
    if name.startswith("model.time_mlp_"):
        return "time"
    if name in {"model.action_in_proj", "model.action_out_proj"}:
        return "fixed"
    raise ValueError(name)


def compile_adapter(dest, p):
    validate(p)
    if dest.exists():
        raise FileExistsError(dest)
    sys.path.insert(0, str(ROOT / "external/ALTER"))
    from wsp_cl.lora import load_adapter, save_adapter
    for filename, digest in SOURCE_PINS.items():
        checked(SOURCE / filename, digest)
    _, factors = load_adapter(SOURCE)
    if Counter(map(group, factors)) != dict(attention=72, feedforward=54, time=2, fixed=2):
        raise ValueError("Unexpected architecture")
    meta = {role: json.loads(checked(MOMENTS / role / "meta.json", digest))["modules"]
            for role, digest in PINS.items()}

    def edit(name):
        a, b, scale = factors[name]
        if scale != 1:
            raise ValueError(name)
        kind = group(name)
        if kind == "fixed":
            return a, b
        matrices = []
        for role, modules in meta.items():
            data = checked(MOMENTS / role / (name + ".npz"), modules[name]["sha256"])
            with np.load(io.BytesIO(data), allow_pickle=False) as f:
                matrices.append(f["second"])
        return solve(a, *matrices, p), b * p[kind]

    with ThreadPoolExecutor(max_workers=6) as pool:
        result = dict(zip(factors, pool.map(edit, factors), strict=True))
    save_adapter(result, dest, SOURCE, dict(
        operator="practice_moment_ridge", params=p, base_adapter=str(SOURCE),
        moment_manifest_sha256=PINS, source_sha256=SOURCE_PINS,
        compiler_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
    ))
    _, stored = load_adapter(dest)
    for name, (a, b) in result.items():
        x, y, scale = stored[name]
        if (scale != 1 or not np.isfinite(x).all() or not np.isfinite(y).all()
                or not np.array_equal(x, a.astype("float32"))
                or not np.array_equal(y, b.astype("float32"))):
            raise ValueError(name)


if __name__ == "__main__":
    output, program_path = map(Path, sys.argv[1:])
    compile_adapter(output.resolve(), json.loads(program_path.read_text()))
