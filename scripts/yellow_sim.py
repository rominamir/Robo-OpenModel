"""Yellow-block grasp reconstruction using a distinct SO101 policy and scene."""

import hashlib
import json
import os
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path
from tempfile import TemporaryDirectory

from so101_rollout import DEST, REV, load_policy, mj, np, pq, torch

ROOT = Path(
    os.getenv("YELLOW_SIM", Path(__file__).resolve().parents[1] / "data/yellow-sim")
).resolve()
SIZE = (0.0349 / 2, 0.0286 / 2, 0.03)
TASK = "Pick up the yellow block"


def scene(seed):
    if subprocess.check_output(
        ["git", "-C", ROOT, "rev-parse", "HEAD"], text=True
    ).strip() != REV or subprocess.check_output(
        ["git", "-C", ROOT, "status", "--porcelain"]
    ):
        raise ValueError("Simulator revision")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from lerobot_robot_so101_mujoco import So101MujocoRobotConfig
    from lerobot_robot_so101_mujoco.so101_sim import SO101Simulation

    xy = np.random.default_rng(seed).uniform([0.325, 0.175], [0.375, 0.225])
    cfg = So101MujocoRobotConfig(
        camera_pos_base=(0.5, 0.5, 0.6),
        camera_euler_base=(2.35619, 0, -0.78539),
        box_pos_base=(*xy, SIZE[2]),
        box_size_base=SIZE,
        box_color_base=(1.0, 1.0, 0.0, 1.0),
    )
    src = ROOT / "lerobot_robot_so101_mujoco/robotstudio_so101"
    xml = ET.parse(src / "so101_cube_on_tray.xml")
    world = xml.find("worldbody")
    world.remove(world.find("body[@name='tray']"))
    # Recompile to let MuJoCo recompute the block's inertia and collision bounds.
    world.find(".//geom[@name='box_geom']").set("size", " ".join(map(str, SIZE)))
    with TemporaryDirectory() as tmp:
        for name in ("assets", "realsense_d435i", "so101.xml"):
            (Path(tmp) / name).symlink_to(src / name)
        path = Path(tmp) / "yellow.xml"
        xml.write(path)
        sim = SO101Simulation(str(path), scene_config=cfg)
    m, d = sim.model, sim.data
    ds = DEST / "dataset"
    feat = json.loads((ds / "meta/info.json").read_text())["features"]
    names = [n.removesuffix(".pos") for n in feat["action"]["names"]]
    first = pq.read_table(
        min((ds / "data").glob("*/*.parquet")), columns=["index", "observation.state"]
    )
    if (
        first["index"][0].as_py() != 0
        or feat["observation.state"]["names"] != feat["action"]["names"]
    ):
        raise ValueError("initial state")
    for k, v in zip(names, first["observation.state"][0].as_py(), strict=True):
        d.joint(k).qpos[0] = d.actuator(k).ctrl[0] = v
    mj.mj_forward(m, d)
    if not np.allclose(m.geom("box_geom").size, SIZE) or not np.allclose(
        d.geom("box_geom").xpos[:2], xy
    ):
        raise ValueError("block geometry")
    return sim, cfg, names


@torch.inference_mode()
def run(policy, pre, post, seed, shadows):
    sim, cfg, names = scene(seed)
    m, d = sim.model, sim.data
    box = d.geom("box_geom")
    start = box.xpos.copy()
    bid = m.geom("box_geom").id
    fingers = {m.body(k).id for k in ("gripper", "moving_jaw_so101_v1")}
    bounds = np.array([m.actuator(k).ctrlrange for k in names]) * 50.0
    bounds = np.clip(bounds, -100, 100)
    policy.reset()
    torch.manual_seed(seed)
    cmds = []
    streak = best = contact_ticks = 0
    peak = 0.0
    nearest = float("inf")
    with mj.Renderer(m, height=480, width=640) as renderer:
        for tick in range(540):
            if tick % 50 == 0:
                obs = {
                    "task": TASK,
                    "observation.state": torch.tensor(
                        [d.joint(k).qpos[0] for k in names], dtype=torch.float32
                    ),
                }
                for key, cam in [
                    ("realsense", cfg.camera_name),
                    ("wrist_cam", cfg.wrist_camera_name),
                ]:
                    renderer.update_scene(d, camera=cam)
                    renderer.scene.flags[mj.mjtRndFlag.mjRND_SHADOW] = bool(shadows)
                    pixels = renderer.render()
                    if tick == 0 and key == "realsense":
                        image_hash = hashlib.sha256(pixels.tobytes()).hexdigest()
                    obs["observation.images." + key] = (
                        torch.from_numpy(pixels).permute(2, 0, 1).float() / 255
                    )
                actions = post(policy.predict_action_chunk(pre(obs))[0]).cpu().numpy()
                if actions.shape != (50, 6) or not np.isfinite(actions).all():
                    raise ValueError("invalid actions")
            a = np.clip(actions[tick % 50], bounds[:, 0], bounds[:, 1])
            cmds.append(a)
            sim.apply_commands(dict(zip(names, a / 50.0, strict=True)))
            while d.time < (tick + 1) / 30:
                mj.mj_step(m, d)
                mj.mj_forward(m, d)
            height = box.xpos[2] - start[2]
            peak = max(peak, height)
            touched = any(
                bid in c.geom and any(m.geom_bodyid[g] in fingers for g in c.geom)
                for c in d.contact
            )
            contact_ticks += int(touched)
            nearest = min(
                nearest, np.linalg.norm(d.site("gripperframe").xpos - box.xpos)
            )
            streak = streak + 1 if height >= 0.05 else 0
            best = max(streak, best)
    return {
        "seed": seed,
        "shadow": bool(shadows),
        "xy": start[:2].tolist(),
        "success": best >= 30,
        "jitter": float(np.abs(np.diff(cmds, n=2, axis=0)).mean()),
        "peak_m": float(peak),
        "hold_steps": best,
        "gripper_contact_ticks": contact_ticks,
        "min_gripper_distance_m": float(nearest),
        "image_sha256": image_hash,
        "commands_sha256": hashlib.sha256(np.array(cmds).tobytes()).hexdigest(),
    }


if __name__ == "__main__":
    print(json.dumps(run(*load_policy(), 101, bool(int(sys.argv[1])))))
