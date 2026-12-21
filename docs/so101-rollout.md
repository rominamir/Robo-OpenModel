# SO-101 cube-to-tray diagnostic

The [staged checkpoint and demonstrations](hf-grasp.md) can now run in a related native simulator. The [collector](https://github.com/dcuevasa/scripts_lerobot/blob/04bef9d203948b1185833bb0dac4f8a21814e78b/record/leader_record_cube_on_tray.sh) names the original dataset, and the [conversion script](https://github.com/dcuevasa/scripts_lerobot/blob/04bef9d203948b1185833bb0dac4f8a21814e78b/datasets/prune_dataset_act.sh) names its VLA derivative. The [released simulator](https://github.com/SinfonIAUniandes/lerobot_robot_so101_mujoco/tree/cc577ad7f35a7ad477f6bb7695390ec6da54d46f) includes the dedicated cube-on-tray scene. The [team's evaluation script](https://github.com/dcuevasa/scripts_lerobot/blob/04bef9d203948b1185833bb0dac4f8a21814e78b/evaluate/smolvla/run_smolvla_cube_on_tray.ps1) uses a different merged policy with one camera. Here the bendca61 checkpoint requires both cameras. The exact historical collector revision remains unverified.

This is a separate diagnostic. [Patch, Don't Retrain](https://arxiv.org/html/2612.10458v1) investigates a different checkpoint and task. A recheck of the paper links and title search on GitHub did not verify an author bundle. Its study gate stays closed.

## Reproduce

From the project root, follow [staging](hf-grasp.md) first. This run used the existing offline SmolVLM2 cache and Python 3.12 environment with LeRobot 0.6.1, Transformers 5.5.4, PyTorch 2.11.0 and MuJoCo 3.8.1. These versions describe this run separately from the earlier load check.

```bash
set -eu
work=$(mktemp -d)
git clone https://github.com/SinfonIAUniandes/lerobot_robot_so101_mujoco "$work/sim"
git -C "$work/sim" checkout cc577ad7f35a7ad477f6bb7695390ec6da54d46f
uv pip install --target "$work/deps" num2words==0.5.14
# Ubuntu 24.04 amd64 without system OSMesa
(cd "$work" && apt download libosmesa6 && dpkg-deb -x libosmesa6*.deb .)
export LD_LIBRARY_PATH="$work/usr/lib/x86_64-linux-gnu:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$work/deps" OMP_NUM_THREADS=4 LP_NUM_THREADS=4 MUJOCO_GL=osmesa
for seed in 0 1 2; do
  time .venv-sim/bin/python -B scripts/so101_rollout.py "$work/sim" --seed "$seed" --preview "$work/preview" > "$work/$seed.log"
  tail -1 "$work/$seed.log"
done
```

## Protocol

- Use the simulator's dedicated XML with a fixed 4 × 4 × 6 cm block at (0.35, 0.20, 0.03) m and fixed tray at (0.10, 0.35, 0.01) m. The random seed varies policy noise only. The arm starts at the first demonstration's measured joints. No further demonstration observations or actions enter inference.
- Camera position and Euler angles follow the leader collector. Side-by-side review of both initial renders against the first demonstration confirmed matching grid and arm viewpoints. Mean absolute RGB differences were 9.04/255 for RealSense and 2.58/255 for wrist. Object placements and colors differ. This checks orientation and registration only.
- Use native joint order and radians for the state, both 640 × 480 RGB images and the task string “Put the cube on the tray”. Run the released processors with CPU device override. The [native adapter](https://github.com/SinfonIAUniandes/lerobot_robot_so101_mujoco/blob/cc577ad7f35a7ad477f6bb7695390ec6da54d46f/lerobot_robot_so101_mujoco/so101_mujoco_robot.py) divides each predicted command by 50. Each of 15 policy calls uses live observations, ten flow steps and a 50-action chunk. Simulated control is 30 Hz for 25 s, decoupled from wall time.
- Before the first rollout we required full projected block containment, contact with the tray and no other block contact at all 30 final control samples. This is a local diagnostic criterion. After inspecting seed 0, we added a separate one-second test holding final motor targets fixed. It checks whether the placement remains released and supported from the terminal sample through the entire hold. Neither the extra second nor the retrospective check changes the primary score.

## Results

Three policy noise seeds share the same initial configuration. The original seed 0 trace and the repeat with the hold agree on the final pose and score through action 750. Repeats are excluded from the count.

| Seed | Peak block center z (m) | Final xyz (m) | Final qualifying samples | Primary pass | Remained fully supported and released during hold | Wall time (s) |
| --- | ---: | --- | ---: | --- | --- | ---: |
| 0 | 0.12295 | 0.13520, 0.38050, 0.04000 | 8 | No | Yes | 45.38 |
| 1 | 0.08803 | 0.35419, 0.26121, 0.01997 | 0 | No | No | 45.22 |
| 2 | 0.09473 | 0.15103, 0.40759, 0.04000 | 0 | No | No | 45.10 |

Seed 0 delivered and released the block late. Its maximum center drift in the one-second hold was 0.133 mm. Seed 1 missed the tray. The primary score was 0/3. The separate hold result was 1/3. These three processes ran concurrently, using about six combined CPU minutes including model loading. There were 45 model calls in the three scored rollouts and no paid API calls.

A separate seed 2 replay with additional terminal logging reproduced the original output. MuJoCo returned six contacts, all between the tray and the released block. The center was over the tray and the block did not drift during the hold. Its projected half-widths (33.219, 25.273) mm plus center offsets (51.029, 57.586) mm exceeded the tray's 80 mm half-width by 4.25 and 2.86 mm respectively. This was a stable overhang. The field `remained_released_on_tray` requires full containment as well as release and contact. Reporting only its Boolean value conceals this distinction.

## Editing implications

The checkpoint contains a 16-layer action expert. Actual tensor examples include `model.vlm_with_expert.lm_expert.layers.15.mlp.down_proj.weight` (720 × 2048), `model.vlm_with_expert.lm_expert.layers.15.self_attn.o_proj.weight` (720 × 960), and `model.action_out_proj.weight` (32 × 720). The simulator consumes six channels. A padded projection’s remaining rows do not represent independent actuators. An intervention here changes the robot policy, while an intervention on Qwen changes the editor. No model weights changed in this diagnostic.

Use these traces to test the measurement pipeline only. Generalization needs separate object placements, independent policy seeds, matched randomness and a locked scoring rule before comparing editors.
