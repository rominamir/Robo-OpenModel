# Release audit for Patch, Don’t Retrain

Checked 20 December 2026. We located and staged two repositories from first author Denis Koterov. Neither supplies the original robot checkpoint, demonstration bundle, or runnable yellow-block experiment. **Exact reproduction remains blocked.** Any separately trained policy or reconstructed scene needs its own label and scores.

## What is available

- The [paper companion](https://github.com/godbrigero/smolvla-llm-programming/tree/9655a06dba696f1c3bc7acb7bb72f664763f891c) links back to [the paper](https://arxiv.org/abs/2612.10458). Its [README](https://github.com/godbrigero/smolvla-llm-programming/blob/9655a06dba696f1c3bc7acb7bb72f664763f891c/README.md) identifies illustrative exercises, Figure 1 frames and the Figure 4 outcome map. The map contains outcome labels. Do not reconstruct editor inputs or selection placements from it. The repository listed one branch and [no releases](https://github.com/godbrigero/smolvla-llm-programming/releases).
- [Editstack](https://github.com/godbrigero/editstack/tree/8f6091b3f5f7af50197073edcb6a3a340620c9c5) provides a generic framework for editing weights, tracking variants and documenting evidence. Its [SmolVLA notes](https://github.com/godbrigero/editstack/blob/8f6091b3f5f7af50197073edcb6a3a340620c9c5/src/editstack/template/stack/docs/LESSONS.md) summarize several experiments. Its [adapter template](https://github.com/godbrigero/editstack/blob/8f6091b3f5f7af50197073edcb6a3a340620c9c5/src/editstack/template/stack/env/adapter.py) requires model and environment integration. Only a toy preset is bundled. Exclude the retrospective guides and published solutions from independent editor and checker contexts.
- Searches for `godbrigero`, `koterov`, `smolvla-llm-programming` and `2612.10458` returned no matching Hugging Face [models](https://huggingface.co/models?search=godbrigero) or [datasets](https://huggingface.co/datasets?search=godbrigero). Broader yellow-block searches returned other projects. For example, the [yangfengzzz training config](https://huggingface.co/yangfengzzz/yellow_block_grasp_vary_smolvla/blob/main/train_config.json) specifies 20,000 steps and [its dataset](https://huggingface.co/datasets/yangfengzzz/yellow_block_grasp_vary/blob/main/meta/info.json) lists 100 episodes. The [local cube-to-tray model](hf-grasp.md) also differs. These searches cannot exclude an unindexed release under a different name.

## Matching the paper

[Section IV of the preprint](https://arxiv.org/html/2612.10458v1) describes a 450M SmolVLA policy trained on 20 demonstrations for 6,000 steps while keeping the vision-language backbone frozen. The SO-101 must raise a yellow block by 5 cm and maintain that lift for one second. Each 18-second rollout spans 540 ticks at 30 Hz. Jitter averages the absolute second differences of the six clipped commands over the full episode.

Selection uses the training placements with shadows enabled and disabled plus 40 fresh placements without shadows. Evaluation uses 30 separate placements in both lighting conditions. The authors describe 11 rounds, 66 candidate patches, five promotions and ten edits in the final policy. A short pilot with different weights, placements or budgets cannot support a direct comparison with their reported 15/60 and 49/60.

To reproduce the historical run we still need verified starting weights and processors, training and evaluation poses, simulator files and calibration, action and clipping conventions, seeds, success implementation and the study-specific editing and evaluation harness. This check inspected files only. No simulation or model execution was attributed to these repositories.

## Staged source

Both clones were clean at inspection. Check from the project root.

```bash
test "$(git -C data/hf-grasp/author-companion rev-parse HEAD)" = 9655a06dba696f1c3bc7acb7bb72f664763f891c
test "$(git -C data/hf-grasp/author-editstack rev-parse HEAD)" = 8f6091b3f5f7af50197073edcb6a3a340620c9c5
```
