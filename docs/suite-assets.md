# Robotics weight editing release audit

Checked on 20 December 2026. These three paper families require separate adapters. This audit staged primary sources and public simulator infrastructure. It collected zero episodes.

| Paper | Published setup | What remains unverified |
|---|---|---|
| [Patch, Don't Retrain](https://arxiv.org/html/2612.10458v1) | Claude Opus 5.5 builders and checkers directly edit a trained SmolVLA policy for SO-101 grasps. Keep the calibration repair, out-of-workspace reach and cup-handle tests separate. | Original six-action policy, processor, calibration and camera setup, practice and evaluation layouts, patch tools, builder/checker prompts and initial strategy library. The unrelated cached LIBERO model would change both task and policy. |
| [WISP](https://arxiv.org/html/2612.29333v1) | Synthesize a network from scratch with at most 32 simulation rollouts. Allow camera and sensor feedback. Withhold reward and success labels. Evaluate the last policy. | The [official site](https://um-arm-lab.github.io/wisp/) marked code as forthcoming. The [repository snapshot](https://github.com/UM-ARM-Lab/wisp/tree/3aa4ab13a8c507953173201a2883a11e9d727440) contains the website, paper and media. The exact hand environment, observations, perturbations and agent tools remain unverified. |
| [Targeted Repair](https://arxiv.org/pdf/2611.31715v2) | Claude Opus 5.5 inspects activations and edits a pi0.5 action expert in RoboTwin 2.0. Preserve hammer, bell, can, switch and specialized basket conditions, including unsuccessful tasks. | The [official simulator snapshot](https://github.com/RoboTwin-Platform/RoboTwin/tree/13c3c47ff4312dd62484bcd51be034af55c062d1) has hammer, bell, can and switch tasks and pi05 deployment source. It lacks the exact place_mixed_objects_basket task. The original pi0.5 weights, 30k-step basket weights, asset configuration, split seeds and editing harness remain unverified. |

The release search covered paper links, the WISP project, GitHub repository search by title and Hugging Face model search using Koterov and RoboTwin pi0.5 name variants. Similar public checkpoints lack established identity with the papers. This search cannot rule out additional releases.

## Random controls

[Targeted Repair, page 4 and Figure 4](https://arxiv.org/pdf/2611.31715v2) reports same-size random robot-policy edits without a consistent effect. Reversing the bell edit dropped success from 91 to 64 in the first 100 test scenes. This tests direction specificity. The paper does not specify enough detail to infer a full randomization distribution. The inspected Patch and WISP texts discuss randomized scenes, seeds or perturbation timing. Neither reported a random-weight arm in the inspected versions.

[Self-WSP](https://arxiv.org/abs/2611.28833) reports sometimes competitive random search on language models. That concerns edit search in the editor. A single random channel draw only checks sensitivity to location. A replication of random search must match proposal and evaluation budgets and selection rules. For a robotics editor study use separately reported controls for editor parameters and robot parameters. Keep the learned robot and the same fixed operator with no model-selected settings as baselines.

## Reproduce the inventory

Run from the project root with Python 3 and Git.

```bash
python3 scripts/suite_assets.py stage
python3 scripts/suite_assets.py doctor
python3 -m unittest discover -s tests -p 'test_suite_assets.py'
```

Staging verifies versioned PDF and project-site hashes under `data/suite-evidence` and a clean checkout in `external/RoboTwin`. The source checkout has an MIT root license and an Apache 2.0 license in policy/pi05. No redistribution rights for separate assets are inferred. Staging downloads no policy weights and executes no upstream code. Doctor reads local evidence offline, returns exit 2 for the unresolved dependencies and does not infer native readiness from filenames. Update pins and adapter review separately after verified releases become available.
