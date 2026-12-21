"""Closed-loop SO101 cube-on-tray diagnostic using the SinfonIA simulator."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.update(
    CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", TOKENIZERS_PARALLELISM="false"
)
os.environ.setdefault("MUJOCO_GL", "osmesa")
import mujoco as mj
import numpy as np
import pyarrow.parquet as pq
import torch
from hf_grasp import DEST, fetch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import make_pre_post_processors
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy

REV = "cc577ad7f35a7ad477f6bb7695390ec6da54d46f"


def load_policy():
    path = DEST / "model"
    hashes = json.loads(Path(__file__).with_name("hf_grasp_files.json").read_text())[
        "model"
    ]
    for name, entry in hashes.items():
        fetch(path / name, None, *entry, False)
    cfg = json.loads((path / "config.json").read_text())
    cfg.update(device="cpu", compile_model=False, use_amp=False)
    with TemporaryDirectory() as tmp:
        (Path(tmp) / "config.json").write_text(json.dumps(cfg))
        config = PreTrainedConfig.from_pretrained(tmp, local_files_only=True)
    policy = SmolVLAPolicy.from_pretrained(
        str(path), config=config, local_files_only=True
    )
    pre, post = make_pre_post_processors(
        config,
        pretrained_path=str(path),
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    return policy.eval(), pre, post


@torch.inference_mode()
def run(root, seed, preview):
    rev = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if rev != REV or subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain"]
    ):
        raise ValueError("Need clean simulator checkout at " + REV)
    sys.path.insert(0, str(root.resolve()))
    from lerobot_robot_so101_mujoco import So101MujocoRobotConfig
    from lerobot_robot_so101_mujoco.so101_sim import SO101Simulation

    np.random.seed(seed)
    torch.manual_seed(seed)
    cfg = So101MujocoRobotConfig(
        camera_pos_base=(0.5, 0.5, 0.6),
        camera_euler_base=(2.35619, 0, -0.78539),
        box_pos_base=(0.35, 0.2, 0.03),
        tray_pos_base=(0.1, 0.35, 0.01),
    )
    xml = root / "lerobot_robot_so101_mujoco/robotstudio_so101/so101_cube_on_tray.xml"
    sim = SO101Simulation(str(xml), scene_config=cfg)
    m, d = sim.model, sim.data
    ds = DEST / "dataset"
    features = json.loads((ds / "meta/info.json").read_text())["features"]
    names = [n.removesuffix(".pos") for n in features["action"]["names"]]
    assert features["action"]["names"] == features["observation.state"]["names"]
    first = pq.read_table(min((ds / "data").glob("*/*.parquet")))
    assert first["index"][0].as_py() == 0
    for name, val in zip(names, first["observation.state"][0].as_py(), strict=True):
        d.joint(name).qpos[0] = d.actuator(name).ctrl[0] = val
    mj.mj_forward(m, d)
    policy, pre, post = load_policy()
    policy.reset()
    box, tray = d.geom("box_geom"), d.geom("tray_geom")
    ids = {m.geom("box_geom").id, m.geom("tray_geom").id}
    start = box.xpos.copy()
    peak = start[2]
    stable = 0
    print(
        json.dumps({"seed": seed, "start": start.tolist(), "tray": tray.xpos.tolist()}),
        flush=True,
    )
    with mj.Renderer(m, height=480, width=640) as renderer:
        for step in range(780):
            if step < 750 and step % policy.config.n_action_steps == 0:
                obs = {
                    "task": "Put the cube on the tray",
                    "observation.state": torch.tensor(
                        [d.joint(k).qpos[0] for k in names], dtype=torch.float32
                    ),
                }
                for key, cam in [
                    ("realsense", cfg.camera_name),
                    ("wrist_cam", cfg.wrist_camera_name),
                ]:
                    renderer.update_scene(d, camera=cam)
                    obs["observation.images." + key] = (
                        torch.from_numpy(renderer.render()).permute(2, 0, 1).float()
                        / 255
                    )
                if preview and step == 0:
                    from PIL import Image

                    preview.mkdir(parents=True, exist_ok=True)
                    for key in ("realsense", "wrist_cam"):
                        pixels = (
                            obs["observation.images." + key].permute(1, 2, 0).numpy()
                        )
                        Image.fromarray((pixels * 255).astype(np.uint8)).save(
                            preview / (key + ".png")
                        )
                actions = post(policy.predict_action_chunk(pre(obs))[0]).cpu().numpy()
                if actions.shape != (50, 6) or not np.isfinite(actions).all():
                    raise ValueError("invalid actions")
                print(
                    json.dumps(
                        {
                            "step": step,
                            "box": box.xpos.tolist(),
                            "action": actions[0].tolist(),
                        }
                    ),
                    flush=True,
                )
            if step < 750:
                sim.apply_commands(
                    dict(zip(names, actions[step % 50] / 50.0, strict=True))
                )
            while d.time < (step + 1) / 30:
                mj.mj_step(m, d)
                mj.mj_forward(m, d)
            peak = max(peak, box.xpos[2])
            contacts = [set(c.geom.tolist()) for c in d.contact]
            extent = np.abs(box.xmat.reshape(3, 3)) @ m.geom("box_geom").size
            inside = np.all(
                np.abs(box.xpos[:2] - tray.xpos[:2]) + extent[:2]
                <= m.geom("tray_geom").size[:2]
            )
            released = all(
                m.geom("box_geom").id not in pair or pair == ids for pair in contacts
            )
            stable = stable + 1 if inside and released and ids in contacts else 0
            if step == 749:
                terminal = box.xpos.copy()
                summary = {
                    "seed": seed,
                    "steps": 750,
                    "final": terminal.tolist(),
                    "peak_z": float(peak),
                    "terminal_supported_steps": stable,
                    "success": stable >= 30,
                }
                drift = 0.0
            elif step > 749:
                drift = max(drift, float(np.linalg.norm(box.xpos - terminal)))
    summary.update(
        hold_steps=30,
        held_final=box.xpos.tolist(),
        hold_max_drift_m=drift,
        remained_released_on_tray=stable > 30,
    )
    print(json.dumps(summary))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("simulator", type=Path)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--preview", type=Path)
    args = parser.parse_args()
    run(args.simulator, args.seed, args.preview)
