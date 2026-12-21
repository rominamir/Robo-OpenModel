# WISP and Targeted Repair release check

Checked 20 December 2026. Neither paper is ready for an exact run. This check staged source code only and collected zero episodes. The original [asset inventory](suite-assets.md) and its simulator pin remain unchanged.

## WISP

The [official website](https://um-arm-lab.github.io/wisp/) still lists code as forthcoming. The [public repository](https://github.com/UM-ARM-Lab/wisp/tree/3aa4ab13a8c507953173201a2883a11e9d727440) exposed only the main branch and no release tags. Its tree contains the website, paper and presentation assets. I found no runnable hand environment, perturbation specification or agent toolkit there.

The [paper](https://arxiv.org/abs/2612.29333) evaluates policy synthesis from scratch. Keep this separate from repair of a trained policy. A reproduction needs the original observation and feedback interface, the 32-rollout limit, no reward or success labels during development and evaluation of the final policy.

## Targeted Repair

I staged [RoboTwin](https://github.com/RoboTwin-Platform/RoboTwin/tree/11702113eb0ef07d57222e2de88770d020b925c5) and its pinned [XPolicyLab π0.5 adapter](https://github.com/XPolicyLab/XPolicyLab/tree/e17e8b0934d193374a1aa16d90c9f0c64ca46d2e/policy/Pi_05). Both checkouts are clean. The four environment files for beat_block_hammer, click_bell, move_can_pot and turn_switch are byte-identical to the original local pin. Keep the unsuccessful switch condition. Neither checkout includes a task file named place_mixed_objects_basket. The adapter describes training and loading checkpoints.

The [paper](https://arxiv.org/pdf/2611.31715v2) does not identify immutable weight revisions for the original RoboTwin π0.5 policy or the separate 30,000-step basket model. A [public RoboTwin π0.5 model](https://huggingface.co/SidneyXie/pi05_robotwin) describes a LeRobot fine-tune. I could not establish a match to either study checkpoint. A [model search for the exact basket identifier](https://huggingface.co/models?search=place_mixed_objects_basket) returned no hits. This leaves checkpoints, preprocessing, simulator assets, scene selection and the custom basket environment to verify. A run with a different public model would be an independent transfer experiment.

## Local verification

Run from the project root. The existing doctor checks the original inventory only. It returned exit code 2 with evidence staged and execution blocked. The additional source checks below require no GPU and execute no upstream code.

```bash
set -e
source_dir=data/suite-evidence/recheck/RoboTwin-11702113eb0ef07d57222e2de88770d020b925c5
test "$(git -C "$source_dir" rev-parse HEAD)" = 11702113eb0ef07d57222e2de88770d020b925c5
test "$(git -C "$source_dir/XPolicyLab" rev-parse HEAD)" = e17e8b0934d193374a1aa16d90c9f0c64ca46d2e
test -f "$source_dir/XPolicyLab/policy/Pi_05/deploy.py"
for task in beat_block_hammer click_bell move_can_pot turn_switch
do
  cmp "external/RoboTwin/envs/$task.py" "$source_dir/envs/$task.py"
done
```
