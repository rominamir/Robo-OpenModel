"""Post hoc development-only tray restoration under both color and text conditions."""

import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import mean
from unittest.mock import patch

from yellow_diagnostic import COLORS, TASKS, D, read, save, sha

CENTER = (0.1, 0.35, 0.01)


def worker(seed):
    import yellow_sim as sim
    from yellow_worker import probe

    os.environ["CUDA_VISIBLE_DEVICES"] = "1"
    sys.path.insert(0, str(sim.ROOT))
    import lerobot_robot_so101_mujoco as native

    p, pre, post = sim.load_policy()
    p.to("cuda")

    def inputs(x):
        return {
            k: v.to("cuda") if isinstance(v, sim.torch.Tensor) else v
            for k, v in pre(x).items()
        }

    scene = sim.scene
    ctor = native.So101MujocoRobotConfig
    write = sim.ET.ElementTree.write
    tray = sim.ET.parse(
        sim.ROOT / "lerobot_robot_so101_mujoco/robotstudio_so101/so101_cube_on_tray.xml"
    ).find("worldbody/body[@name='tray']")

    def restore_tray(tree, *args, **kwargs):
        tree.find("worldbody").append(tray)
        return write(tree, *args, **kwargs)

    rows = {}
    for color, rgba in COLORS.items():

        def with_tray(s, rgba=rgba):
            with (
                patch.object(sim.ET.ElementTree, "write", restore_tray),
                patch.object(
                    native,
                    "So101MujocoRobotConfig",
                    lambda **kw: ctor(**kw, tray_pos_base=CENTER),
                ),
            ):
                env, cfg, names = scene(s)
            env.model.geom("box_geom").rgba[:] = rgba
            if not sim.np.allclose(env.data.geom("tray_geom").xpos, CENTER):
                raise ValueError("tray position")
            with sim.mj.Renderer(env.model, height=480, width=640) as rend:
                rend.update_scene(env.data, camera=cfg.camera_name)
                rend.enable_segmentation_rendering()
                seg = rend.render()
                mask = (seg[..., 0] == env.model.geom("tray_geom").id) & (
                    seg[..., 1] == int(sim.mj.mjtObj.mjOBJ_GEOM)
                )
                counts.append(int(mask.sum()))
                if not counts[-1]:
                    raise ValueError("tray invisible")
            return env, cfg, names

        for task, text in TASKS.items():
            key = color + "_" + task
            rows[key] = []
            with patch.object(sim, "scene", with_tray), patch.object(sim, "TASK", text):
                for shadow in (False, True):
                    counts = []
                    handles = probe(p)[0] if seed == 201 and not shadow else []
                    try:
                        ep = sim.run(p, inputs, post, seed, shadow)
                    finally:
                        for h in handles:
                            h.remove()
                    ep["tray_pixels"] = counts[0]
                    rows[key].append(ep)
                    print(seed, key, shadow, ep["success"], counts[0], flush=True)
    return rows


def main():
    previous = read(D / "diagnostic.json")
    with ProcessPoolExecutor(4) as pool:
        data = list(pool.map(worker, range(201, 205)))
    cells = {}
    for key, src in previous["cells"].items():
        rows = [r for d in data for r in d[key]]
        for a, b in zip(rows, src["episodes"], strict=True):
            if (
                any(a[x] != b[x] for x in ("seed", "shadow", "xy"))
                or a["image_sha256"] == b["image_sha256"]
            ):
                raise ValueError("unpaired images")
        cells[key] = {
            "episodes": rows,
            "successes": sum(r["success"] for r in rows),
            "touched": sum(r["gripper_contact_ticks"] > 0 for r in rows),
            "mean_distance_m": mean(r["min_gripper_distance_m"] for r in rows),
            "mean_jitter": mean(r["jitter"] for r in rows),
        }
        print(key, {x: v for x, v in cells[key].items() if x != "episodes"})
    for i in range(8):
        hashes = {k: v["episodes"][i]["image_sha256"] for k, v in cells.items()}
        if len(set(hashes.values())) != 2 or any(
            hashes[c + "_tray"] != hashes[c + "_pickup"] for c in COLORS
        ):
            raise ValueError("color mismatch")
    save(
        D / "tray-diagnostic.json",
        {
            "scope": "post hoc dev only with tray present",
            "device": "cuda",
            "center": CENTER,
            "checkpoint": previous["checkpoint"],
            "script": sha(Path(__file__)),
            "baseline": sha(D / "diagnostic.json"),
            "tasks": TASKS,
            "colors": COLORS,
            "cells": cells,
        },
    )


if __name__ == "__main__":
    main()
