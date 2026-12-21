# Hugging Face SO-101 checkpoint and demonstrations

A [SmolVLA checkpoint](https://huggingface.co/bendca61/smolvla-mujoco-so101-cube_on_tray/tree/d9da3285e866aa6464ea1c6e71363d03d4c85682) and its [linked dataset](https://huggingface.co/datasets/bendca61/vla-mujoco-so101-cube_on_tray-leader-v1/tree/e0317f174c5be66e406658874f837c3633018c74) were downloaded into `data/hf-grasp/alternative`. Both cards list Apache 2.0. This is a separate candidate for an independent benchmark.

| Feature | [Patch, Don't Retrain](https://arxiv.org/html/2612.10458v1) | Staged checkpoint |
|---|---|---|
| Task | Pick up a yellow block | Put the cube on the tray |
| Robot and simulator | SO-101, MuJoCo | SO-101, MuJoCo |
| Actions | Six commands per step, 50-step chunks, ten flow steps | Six commands per step, 50-step chunks, ten flow steps |
| Training | 20 demonstrations, 6,000 steps | 54 episodes in the linked dataset, 20,000 configured training steps |
| Evaluation | 30 held-out placements with and without shadows | No corresponding evaluation split or simulator bundle in these two repositories |

The [config](https://huggingface.co/bendca61/smolvla-mujoco-so101-cube_on_tray/blob/d9da3285e866aa6464ea1c6e71363d03d4c85682/config.json) uses wrist and RealSense images. The padded 32-output projection is compatible with a six-channel action processor. Both normalization files have six-element action statistics. Dataset metadata specifies 30 Hz and we verified 40,334 rows across the data parquet files. The [training config](https://huggingface.co/bendca61/smolvla-mujoco-so101-cube_on_tray/blob/d9da3285e866aa6464ea1c6e71363d03d4c85682/train_config.json) links the checkpoint to that dataset.

Searches via the Hugging Face models and datasets APIs included Koterov, AnukritiSingh, Torshizi, Tokekar, SO101 MuJoCo, grasp, cube, yellow and SmolVLA variants. No verified author-linked checkpoint emerged. The paper's actual pre-edit weights and processors, exact simulator and camera calibration, placements and lighting, success checks and editing harness remain unverified. Replacing the original weights would change the failures under investigation.

## Recheck

```bash
python3 scripts/hf_grasp.py stage
python3 scripts/hf_grasp.py check
OMP_NUM_THREADS=4 python3 scripts/hf_grasp_cpu.py
```

The stage command downloads approximately 2.22 GB. All 62 files matched the pinned Hub blob IDs or LFS SHA256 fingerprints and the independent local check reproduced their SHA256 report. The offline load uses LeRobot 0.7.1 with the SmolVLM2 backbone assets already cached, with compilation and mixed precision disabled for CPU. All 500 loaded tensor entries matched the source after dtype conversion, totaling 450,046,176 parameters. No rollouts were run. A closed-loop test requires recreating the collector's scene, cameras, control conventions and success predicate and validating them against demonstrations.
