# Proposed weightsmith integration

Status: actionable alternative, **not integrated or run**. This plan does not change existing campaign configurations. See the [asset audit](benchmark-audit.md#e-additional-alternative-weightsmith--robolab-pi05) for verified pins, the checkpoint spot-check, and publication status.

## Target amendment

Propose replacing the currently blocked BC target with the author-released **Distilling Instructions into Weights: Closed-Form Edits Fix a Robot Policy's Misreading** study, using pi0.5 on RoboLab. Commit the amendment only after the compatibility and adapter gates below pass. Preserve the original configuration as a versioned record; identify the new study as `weightsmith-robolab`, not `bc-repair`.

This leaves the second target gap intact: the selected SmolVLA paper's exact assets are still missing. One working RoboLab study cannot be counted as two papers. Running two RoboLab tasks from the same manuscript also does not satisfy that requirement.

Primary materials:

- [Author repository](https://github.com/adeeb10abbas/weightsmith)
- [Paper manuscript](https://github.com/adeeb10abbas/weightsmith/blob/main/paper/main.pdf) and [citation metadata](https://github.com/adeeb10abbas/weightsmith/blob/main/CITATION.cff)
- [Installation and GPU configuration](https://github.com/adeeb10abbas/weightsmith/blob/main/docs/SETUP.md)
- [Benchmark rules](https://github.com/adeeb10abbas/weightsmith/blob/main/BENCHMARK.md)
- [Checkpoint hash manifest](https://github.com/adeeb10abbas/weightsmith/blob/main/third_party/pi05_droid_jointpos.sha256)
- [Setup script](https://github.com/adeeb10abbas/weightsmith/blob/main/scripts/setup_deps.sh)

The manuscript is author-hosted; the inspected citation metadata describes an arXiv submission as forthcoming. Record that distinction in study reports.

## Integration gates

1. **Pin and inspect source without large downloads.** Record a full weightsmith commit SHA, its subdependency pins/patches, and model/software terms. Fetch source with LFS asset downloads disabled. Inspect setup scripts before execution; do not reuse commands that alter an existing checkout. Save the resolved dependency graph and a disk estimate in the asset manifest.
2. **Prove RTX 5090 compatibility in an isolated environment.** The repository's reference stack differs from this machine. Test basic CUDA kernels, JAX/OpenPI loading, and Isaac rendering before allocating long jobs. If compatible wheel/runtime changes are required, record exact replacements and test policy numerical equivalence. A hardware-motivated dependency change is a reproduction deviation until validated; preserve the working Qwen environments.
3. **Download and verify the full checkpoint and simulator assets.** The audit verified only a small normalization file, not the policy. Verify every published checkpoint hash after retrieval, pin the simulator asset revisions, and preserve normalization/configuration. Use immutable original assets. Abort if the pinned sources or required licenses cannot be resolved.
4. **Run the upstream smoke test and unedited policy.** Execute the source's documented installation/smoke workflow in its own environment. Record videos, per-episode successes, simulator failures, and memory/time usage. Repeat unchanged-policy evaluations to estimate nondeterminism; paired seeds alone do not guarantee identical robot trajectories.
5. **Implement and test the project adapter.** Complete the contract below; test identity patches, activation capture, reloading edited weights, and regression measurements before an editor run.
6. **Amend the study.** Freeze a new benchmark manifest with paper version, fidelity label, all deviations, tensor scope, data partitions, and budgets. Retain the unresolved second-study blocker. A small pilot on the new target may proceed independently, but the two-study campaign remains incomplete.

Do not run these commands as a blind all-in-one installer. The upstream entry points to inspect and then execute in the isolated checkout are `scripts/setup_deps.sh`, `scripts/prepare_workspace.sh`, and `scripts/smoke_test.sh`; their documented output and exact flags are linked above. This plan intentionally does not allocate storage or start those downloads.

## Adapter contract and differences from the current harness

The [current adapter contract](adapter-contract.md) expects explicit seeded target/retention episodes and immutable checkpoints. Implement a dedicated bridge to weightsmith's candidate workspace and policy server rather than pretending its native export is a compatible single-file checkpoint.

- Map one registered candidate ID to a complete workspace and hash manifest, including BF16 representation, normalization, and edited layers. The current NumPy sparse-patch engine must not silently cast these tensors.
- Implement `evaluate` by running the pinned simulator on specified scenes and emitting the exact requested target/retention episode coverage. Track all environment episodes, subprocess failures, sampling seeds, and elapsed/GPU time. Do not infer success from logs or an editor explanation.
- Implement `observe` from recorded practice data only. Expose relevant activation slices, tensor indices/shapes, and diagnostics through bounded queries. Keep source task solutions and released repair scripts out of blind worker prompts.
- Extend checkpoint editing with tested typed operations for the chosen experiment. If restricting the original tool interface to sparse flat-index edits, label that an additional common-harness pilot rather than a reproduction of the full upstream editor method.
- Keep upstream baseline/selection criteria and the project's regression gate separately reported. Document any changed retention tasks, statistical criterion, edit scope, or rollout allowance; never retroactively choose the rule that makes a patch pass.
- Use an evaluator service/container that can access final scenes while model-facing tools cannot. Existing unrestricted adapter access is a trusted integration boundary, not a guarantee against leakage.

Schedule Qwen serving and robot evaluation so their measured memory footprints fit. Activation capture may need a separate policy load; explicitly serialize work when necessary. Record hardware/runtime deviations instead of increasing budgets silently.

## Experiments after integration

First compare unmodified Qwen with the source editor under the same upstream-compatible interface, plus unchanged-policy and random controls. Retain failed attempts. For editor training, use separate tasks/checkpoints/failure instances and keep the runtime reviewer fixed between before/after evaluations. Feed the updated Qwen the same initial robot checkpoint and observation access as its baseline.

If the second target remains SmolVLA, the former BC↔VLA claim must change: this becomes **pi0.5↔SmolVLA editor transfer**, and both targets are VLAs. Do not reuse the BC configuration names or imply transfer from a small BC head. Distinguish transfer of a trained editor from transferring one published robot patch or translating an analytical recipe into a prompt.

Readiness requires actual original-policy episodes and an adapter test report; source availability and one matching small asset hash do not certify execution. The project remains a two-paper research workflow only after a second genuine study is integrated and both before/after experiment sets are completed.
