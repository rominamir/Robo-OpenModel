# SmolVLA readiness audit — 2026-12-20

**Result:** A cached, independently trained LIBERO SmolVLA loads successfully offline on CPU. This is infrastructure readiness evidence, not a robotics baseline result or a reproduction of *Patch, Don't Retrain*. Zero robot episodes were executed and no PolicyAtlas outcomes were used.

## Paper release status

Rechecked the [official abstract](https://arxiv.org/abs/2612.10458) and [v1 HTML](https://arxiv.org/html/2612.10458v1). No own implementation/checkpoint release link was located. This is a scoped search result, not proof that no release exists elsewhere.

The paper uses a 450M SmolVLA fine-tuned for a simulated SO101 grasping task, 50-action chunks, six executed action channels and ten flow steps. Claude Opus 5.5 builders/checkers edit weights without gradients. Its initial strategy library, task checkpoint, simulator setup and exact patch chain remain reproduction dependencies. The available local checkpoint instead targets LIBERO with seven action channels and eight-action chunks. It cannot stand in for those assets. The current text-only Qwen interface also differs from the paper's agent interface. The paper's successive policy patches do not establish recursive training of the editor itself; our editor-update extension needs its own controls and evidence.

## What is available locally

- Interpreter: `/home/rmir/Projects/PolicyAtlas/tracks/02_task_structure/lighting_retrieval/.venv/bin/python`.
- Installed versions verified by package metadata: torch 2.11.0+cu128, transformers 5.22.2, lerobot 0.7.1, hf-libero 0.1.6, mujoco 3.3.7, robosuite 1.4.0, safetensors 0.8.0.
- Checkpoint: `/home/rmir/.cache/huggingface/hub/models--godnpeter--smolvla_libero_combined_chunk8_first9_frozen_0926/snapshots/49af3bfd93957f5baa3449a2509af94fed9eb550`.
- Backbone: `HuggingFaceTB/SmolVLM2-500M-Video-Instruct`; the cached `main` used for this offline load resolves to `4cde9d208e19519c36917aa170fffc7e381aa0ad`. Explicitly pin this dependency in a registered adapter.
- Existing evaluator source, inspected only: `/home/rmir/Projects/PolicyAtlas/tracks/02_task_structure/lighting_retrieval/P0/scripts/run_eval.py`.
- Existing simulator configuration: `/home/rmir/Projects/PolicyAtlas/tracks/02_task_structure/lighting_retrieval/libero_config`; its `env.sh` sets `LIBERO_CONFIG_PATH`, `MUJOCO_GL=egl`, and `PYOPENGL_PLATFORM=egl`.

The sibling project's source contains useful compatibility logic. Its task, seeds, episode records, evaluator amendments and reported results are not part of this project. A new adapter must register its own protocol and produce new evidence. Do not invoke that project's run entry point as this campaign's runner.

## Fresh checks and compatibility findings

The bounded [probe](../artifacts/smolvla-readiness/probe.py) used offline Hugging Face mode and an empty `CUDA_VISIBLE_DEVICES`. It loaded 450,046,176 parameters on CPU without a simulator or inference call. See [log](../artifacts/smolvla-readiness/probe.log) and [manifest](../artifacts/smolvla-readiness/manifest.json) for exact file hashes, all tensor shapes/dtypes, stored normalization vectors, configuration and load result.

Checkpoint inventory: **474 BF16 tensors and 32 F32 tensors**. The model has 474 BF16 and 26 F32 tensors; the other six are legacy normalization buffers. A successful permissive model load does not establish complete inference readiness: it explicitly warns that these six buffers are unexpected. They must be moved into preprocessing/postprocessing and verified, not discarded.

The action input projection is F32 `[720,32]`, action output projection F32 `[32,720]`, state projection F32 `[960,32]`. Config declares seven executed actions, eight state coordinates, maximum padded dimensions 32, ten denoising steps, chunk size eight and execution horizon eight. Inputs are two RGB views (`observation.images.image`, `observation.images.wrist_image`) recorded as `[256,256,3]`, resized/padded to512x512. The adapter must explicitly reconcile HWC checkpoint metadata with the installed evaluator's image layout. Do not copy a separate project's horizon override without registering it.

Four legacy keys were omitted only in the probe's derived configuration: `normalize_action`, `normalize_state`, `normalize_visual`, `use_proprio`. The explicit `normalization_mapping` remains VISUAL=IDENTITY and STATE/ACTION=MEAN_STD. Original cached files were not modified. Normalization migration uses LeRobot's `extract_normalization_stats`; the manifest records whether reconstructed processor statistics match exactly. The gripper action's mean≈0.525 and std≈0.499 suggest a binary convention, but an actual adapter must validate its documented mapping to LIBERO actuator commands before any rollout claim.

## Immediate implementation gates

1. Keep the original paper benchmark blocked until its task assets can be verified. If starting the available checkpoint now, separately register a **SmolVLA-LIBERO independent pilot**, with explicit task IDs, checkpoint/backbone revisions, licenses, scene splits, success/preservation metrics, control horizon and resource limits. Do not report it as the second reproduced paper.
2. Implement a new adapter inside this repository against `docs/adapter-contract.md`. Read sibling source only for compatibility details. Reconstruct and compare normalization, validate camera mapping/layout and gripper conversion, and record all derived configuration changes. Capture package/source hashes and simulator asset revisions.
3. Resolve BF16 transport before edits. The current NumPy checkpoint path cannot load this mixed-dtype checkpoint unchanged. Prefer a typed path preserving untouched BF16 values and file metadata, with explicit rounding checks for edited BF16 tensors. A full F32 conversion would instead create a distinct derived baseline that needs its own registered comparison.
4. Run registered, fresh unedited baseline episodes with deterministic reset records before any editor call. Cache practice observations; keep selection and final-test material inaccessible to training. Verify patch replay, original-file immutability and evaluator parity before a candidate rollout.
5. Only then compare frozen Qwen against recursively updated Qwen at matched proposal, rollout and compute budgets. Successive robot weight patches and Qwen's own adapter updates are separate interventions. Neither model load nor migrated statistics demonstrate editing efficacy or novelty.

No GPU contention was introduced. No other project's files were changed. Paper asset availability, license review, simulator rollout compatibility and closed-loop performance remain unresolved.
