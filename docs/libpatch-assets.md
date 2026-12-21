# SmolVLA and public LIBERO demonstrations

## Checkpoint identity

| Checkpoint | Weight SHA-256 | Source evidence |
|---|---|---|
| [HuggingFaceVLA/smolvla_libero](https://huggingface.co/HuggingFaceVLA/smolvla_libero/tree/6721902bc4d61e50a3bfdb11dfb4cb626f05d102) | `71d9563c8295284acba8fc2d5c19de000d6fe9ba58a406832af7ef3d221ed52f` | Model card lists unknown training data. The released processor matches LIBERO statistics to numerical precision. Exact training attribution is unverified. |
| [lerobot/smolvla_libero](https://huggingface.co/lerobot/smolvla_libero/tree/1611e7bf8e0769ca05e39c7604fdee32a96dd82d) | `9a9f6413e42c0f332fccbce9a0dc796af2790f82cf002f791cdbf7e01e1afca8` | The model card names [lerobot/libero](https://huggingface.co/datasets/lerobot/libero/tree/a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4). The release does not identify an exact training split. |

The two files contain distinct policies from the same family. Their shared task domain and likely overlap in demonstrations limit conclusions about independent generalization. New simulation starts can be withheld from the editor without establishing that the policies never saw those starts.

The [yk0205 candidate](https://huggingface.co/yk0205/smolvla_libero_finetune_test_20251003/tree/e1aed2e6fe9ea6182daf99df8231afb1570a678d) failed the processor check. Its training configuration names HuggingFaceVLA/libero, but the shipped normalizer tensors carry SO-100 statistics for six action channels. The policy expects seven. We excluded that checkpoint.

## Demonstration integrity

The [HuggingFaceVLA collection](https://huggingface.co/datasets/HuggingFaceVLA/libero/tree/86958911c0f959db2bbbdb107eb3e17c5f9c798e) and the linked LeRobot dataset have identical `meta/stats.json` bytes (SHA-256 `d4e03a22ef5d89a910e32c233a509465ad0d265381a06745917d69fd8924a635`). At float32 precision, both policy preprocessors match all seven action means and standard deviations and all eight state means. The maximum absolute difference from the source state standard deviations is below 0.000000281 for HuggingFaceVLA and below 0.000000015 for LeRobot.

We also compared [the original shards](https://huggingface.co/datasets/HuggingFaceVLA/libero/tree/86958911c0f959db2bbbdb107eb3e17c5f9c798e/data/chunk-000) with [the corresponding LeRobot shards](https://huggingface.co/datasets/lerobot/libero/tree/a1aaacb7f6cd6ee5fb43120f673cebb0cfea7dd4/data/chunk-000). PyArrow column equality passed across all 2,263 rows for state, action, timestamp, frame index, episode index, row index and task index. The original Parquet includes images and the LeRobot Parquet omits them. This comparison covers the seven shared columns only. The counts describe entire shards, including other tasks.

| File number | Rows | LeRobot shard SHA-256 |
|---|---:|---|
| 025 | 679 | `3522feaf53ac60201a810c40636021d6178a2644c6f5eb411a98a6a04876e1a7` |
| 037 | 761 | `10a49a9f39d98810c9880dc73dcc63cc7e74c0a6f2f92108b8e2b287c9664e0e` |
| 055 | 823 | `0db71ebf36b9882974c007b1dc746d73aa3822d8d575195aa554149342237d30` |

## Inference conventions

The [simulator adapter](../scripts/libpatch_sim.py) uses relative LIBERO control, 256-pixel RGB views and the environment processor's single 180-degree image rotation. Agent view maps to image and wrist view to image2. The LeRobot checkpoint's processor renames those keys to camera1 and camera2. The eight state values encode position, axis-angle orientation and two gripper joints. Each policy uses its own tokenizer, normalizer and action unnormalizer.

The 50-action chunk is sampled with one flow step. The controller executes ten actions before reading new images. A [community study of the HuggingFaceVLA checkpoint](https://huggingface.co/blog/zuoxingdong/smolvla-libero-spatial-eval) evaluated that setting on LIBERO-Spatial. Its performance on other tasks or checkpoints must be measured separately. The pinned HuggingFaceVLA configuration specifies one executed action and ten flow steps. The pinned LeRobot configuration specifies ten executed actions and ten flow steps. Keep the inference overrides fixed across all edits and controls.
