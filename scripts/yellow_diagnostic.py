"""Retrospective 2x2 development-only input intervention. No policy editing."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from gs1_blocks import ROOT, read, save, sha

D = ROOT / "artifacts/yellow-001"
TASKS = {"pickup": "Pick up the yellow block", "tray": "Put the cube on the tray"}
COLORS = {"yellow": (1, 1, 0, 1), "black": (0.1, 0.1, 0.1, 1)}


def worker(args):
    seed, device = args
    import yellow_sim as sim
    from yellow_worker import probe

    os.environ["CUDA_VISIBLE_DEVICES"] = "1" if device == "cuda" else ""
    p, pre, post = sim.load_policy()
    p.to(device)

    def inputs(x):
        return {
            k: v.to(device) if isinstance(v, sim.torch.Tensor) else v
            for k, v in pre(x).items()
        }

    original = sim.scene
    rows = {}
    for color, rgba in COLORS.items():

        def colored_scene(s, rgba=rgba):
            env, cfg, names = original(s)
            env.model.geom("box_geom").rgba[:] = rgba
            return env, cfg, names

        for task, text in TASKS.items():
            key = f"{color}_{task}"
            rows[key] = []
            with (
                patch.object(sim, "TASK", text),
                patch.object(sim, "scene", colored_scene),
            ):
                for shadow in (False, True):
                    handles = probe(p)[0] if seed == 201 and not shadow else []
                    try:
                        ep = sim.run(p, inputs, post, seed, shadow)
                    finally:
                        for h in handles:
                            h.remove()
                    ref = read(D / "queue" / f"dev-source-{seed}-{int(shadow)}.json")[
                        "episode"
                    ]
                    if ep["xy"] != ref["xy"] or (
                        ep["image_sha256"] == ref["image_sha256"]
                    ) != (color == "yellow"):
                        raise ValueError("scene or color mismatch")
                    if key == "yellow_pickup" and device == "cuda" and ep != ref:
                        raise ValueError((ep, ref))
                    rows[key].append(ep)
                    print(
                        seed,
                        key,
                        shadow,
                        ep["success"],
                        ep["gripper_contact_ticks"],
                        ep["min_gripper_distance_m"],
                        flush=True,
                    )
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    device = parser.parse_args().device
    design = read(D / "design.json")
    seeds = design["panels"]["dev"]
    if seeds != list(range(201, 205)):
        raise ValueError("unexpected development panel")
    with ProcessPoolExecutor(4) as pool:
        data = list(pool.map(worker, [(seed, device) for seed in seeds]))
    cells = {}
    for key in data[0]:
        rows = [row for d in data for row in d[key]]
        cells[key] = {
            "episodes": rows,
            "successes": sum(r["success"] for r in rows),
            "touched": sum(r["gripper_contact_ticks"] > 0 for r in rows),
            "mean_distance_m": mean(r["min_gripper_distance_m"] for r in rows),
            "mean_jitter": mean(r["jitter"] for r in rows),
        }
    for color in COLORS:
        for a, b in zip(
            cells[color + "_pickup"]["episodes"],
            cells[color + "_tray"]["episodes"],
            strict=True,
        ):
            if a["image_sha256"] != b["image_sha256"]:
                raise ValueError("unpaired images")
    report = {
        "scope": "post hoc development diagnostic only, no tray in any scene",
        "device": device,
        "source_replay_checked": device == "cuda",
        "checkpoint": design["checkpoint"],
        "script": sha(Path(__file__)),
        "design": sha(D / "design.json"),
        "tasks": TASKS,
        "colors": COLORS,
        "cells": cells,
    }
    save(D / ("diagnostic.json" if device == "cuda" else "diagnostic-cpu.json"), report)
    for k, v in cells.items():
        print(k, {x: y for x, y in v.items() if x != "episodes"})


if __name__ == "__main__":
    main()
