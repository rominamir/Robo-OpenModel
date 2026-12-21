# Robo-OpenModel

Can one frozen Qwen checkpoint diagnose a robot failure, edit another network's weights and retain existing skills? The main intervention directly modifies pretrained Qwen weights without gradients. At deployment the robot editor runs locally with no teacher. The shifted and original conditions must both be reported, since a repair can break a previously working policy.

## Current evidence

[Six more LIBERO tasks](docs/expanded.md) brought the same frozen Qwen to 18/18 executable programs across nine tasks and two policies. Frozen Qwen and unchanged SmolVLA each scored 92/108. Direct Astra scored 96/108. Swapping feedback changed four of twelve new Qwen proposals. [Paired records](docs/expanded-results.json)

[Causal localization and frozen Qwen transfer](docs/rewrite.md) found that the new editor generated six valid programs on six task and policy pairs with no examples in its prompt. It scored 33/36, compared with 34/36 unchanged and 35/36 for direct Astra. [Confirmation evidence](docs/rewrite-confirm.json)

[SmolVLA repair on public LIBERO demonstrations](docs/libpatch.md) ran 204 episodes on three tasks and two checkpoints. A fixed padding edit scored 23/24 on paired tests. The original policies, direct Astra and base Qwen each scored 22/24. Neither revised Qwen checkpoint passed. [Programs and paired outcomes](docs/libpatch-results.json)

[Yellow-block grasp reconstruction](docs/yellow-grasp.md) compares Astra and frozen Qwen editors with architecture-wide tensor programs, feedback and independent placement checks. No edit passed. The alternative SmolVLA checkpoint rarely reached the block. [Release audit](docs/grasp-release.md) · [Per-episode records](docs/yellow-results.json)

[Robot policy transfer on ALTER and SmolVLA](docs/robot-transfer.md) tests the same frozen Qwen revisions in two simulators. On ALTER the self and parent revisions recovered prior skills but solved only 1/6 swaps. Direct Astra retained 3/6. The [paired records](docs/gs1-blocks.json) and [teacher revision check](docs/teacher-transfer-check.json) separate robot outcomes from program validity.

[Teaching complete robot-edit programs](docs/program-teaching.md) improved the revised editor to 24/24 on familiar X-axis faults. It reused X-axis edits on withheld Y faults and scored 21/48 against 39/48 for the unchanged robot. No checkpoint was promoted.

[Which weight changes mattered?](docs/causal.md) Paired ablations isolate the effects of Astra’s robot repairs and compare Qwen with and without location hints. The Qwen update improved fitted letter choices but did not improve unhinted robot success.

[Autonomous robot weight editing](docs/autonomous.md) tests whether each author can inspect tensors, write a numerical program and revise it using simulator feedback. The [ALTER experiments](docs/autoalter.md) test editing of real pi0.5 adapter factors. The Qwen interventions did not demonstrate a repair advantage.

[Learning to Edit Robot Policies Through Recursive Weight-Space Programming](docs/rw-pilot.md) reports the two-generation pilot. Self and frozen-parent Qwen authored identical updates. No edited checkpoint passed the Lift development screen. A simple half correction won the Lift probe. [Frozen transfer to ALTER](docs/rw-transfer.md) used the same editors.

[Direct Qwen edits on Lift](docs/lift-direct.md) improved numerical repairs from 1/64 to 25/64 on eight additional shifts. Direct Astra scored 64/64. All three lost nominal performance. The [SO-101 SmolVLA asset audit](docs/hf-grasp.md) records a verified alternative for an independent experiment.

**No promoted editor.** The controlled runs below find differences between model decisions. They do not establish that edited Qwen beats the original or a frontier model.

| Study | Experiment | Finding |
|---|---|---|
| [Robosuite Lift](docs/simrepair-lift.md) | 384 fresh simulator evaluations of an independently trained policy under a perception shift | All three Qwen versions proposed no change. Astra and the analytical correction repaired 32/32 shifted cases but lost 32/32 nominal cases. |
| [Lift decoding](docs/simrepair-reason.md) | 384 frozen-control replays on new seeds | Same tradeoff. Three reasoning-enabled calls failed to finish in 2,048 tokens. No simulator result is imputed for invalid calls. |
| [ALTER operator choice](docs/operator-panel.md) | 30 fresh evaluations on six reused practice cases | A fixed solver and all Qwen versions scored 3/6. Direct Astra scored 6/6. |
| [Recursive ALTER](docs/recursive-results.md) | Earlier 108 evaluations across two practice tasks | Self and frozen-parent edits coincided. No observed improvement transferred. |
| [Self-WSP](docs/selfwsp.md) | Reduced Qwen3.5-0.8B search on GSM8K and MATH | One MATH edit passed the practice gate with no validation gain. Recursive and frozen continuations were rejected. |

Read the [scientific review](docs/robot-editor-methods.md), [paper asset audit](docs/suite-assets.md) and [Self-WSP campaign scope](docs/selfwsp-stages.md). The Lift adaptation uses a separately trained policy. The full ALTER agent, exact SmolVLA, WISP and Targeted Repair experiments remain unverified.

## Getting started

Use Python 3.12. The checkout contains source, tests, configurations and selected compact evidence. Large checkpoints, third-party sources, private work directories and episode logs are excluded. Benchmark commands require separate environments and verified assets. Paths pointing to local artifacts in older experiment reports refer to the execution server.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e .
.venv/bin/python -m unittest discover -s tests -v
.venv/bin/python -m wsp.paper_selection
.venv/bin/python scripts/suite_assets.py stage
```

Tests with optional dependencies may skip in the base environment. Follow the linked experiment pages for GPU and simulator requirements. Historical Qwen configs pin the execution server's checkpoint path. Prepare a separate local config when moving the models. Retain the registered files and their hashes for audit.

## Original protocol and historical notes


**Current user-approved study:** directly edit Qwen's pretrained weights without gradient training, then test whether the modified Qwen becomes a better robotics weight-space programmer. Compare **OpenAI Astra, unmodified Qwen and directly edited Qwen** using matched benchmark-native tools and budgets. Freeze the selected Qwen across new tasks. SFT/LoRA and preference training are comparison methods, not substitutes for this direct-edit arm.

The first setting is **SmolVLA repair / Patch, Don't Retrain**; the second is **WISP policy synthesis**. They require different native interfaces. WISP needs images/sensor traces, architecture construction, no explicit success/reward feedback to the editor and last-policy selection. Our current numerical repair runner does not implement that loop.

**Additional user-approved baseline: ALTER / Learn, Then Edit.** Setup validation passed: 12 upstream CPU tests and reanalysis of 4,200 released episode records, independently reviewed. Fresh constrained Astra and Qwen sessions are reported separately. The full seven-tool reproduction remains blocked. Its official source is pinned under `external/ALTER`, with a separate `configs/alter-baseline.json` and [ALTER protocol](docs/alter-baseline-protocol.md). Reproducing published programs/results is separate from testing fresh Astra, base-Qwen and directly edited-Qwen sessions. ALTER edits a robot-policy LoRA update; our main intervention still directly changes Qwen's pretrained weights. See [ALTER reproduction evidence](docs/alter-reproduction.md) and [independent review](docs/alter-review.md).

Read the [current direct-editor protocol](docs/direct-editor-protocol.md), [novelty audit](docs/novelty-audit-2026-12-20.md), [Astra access audit](docs/astra-reference-readiness.md), and [study operations](docs/direct-study-operations.md). The new manifest is `configs/direct-qwen-study.json`; its plan and doctor commands are setup/readiness tools, not an implemented unattended research executor.

## Recursive Qwen experiments

[Results from 108 simulator episodes](docs/recursive-results.md) cover two ALTER tasks. The self-editor and its frozen parent chose the same second edit. No checkpoint was promoted.

The [recursive Qwen method and runbook](docs/recursive-qwen.md) separates a checkpoint editing itself from a frozen parent or Astra editing that same checkpoint. It introduces a moment-based ALTER robot editor, activation previews, matched random channels, exact checkpoint receipts, simulator feedback and rollback. These exploratory practice runs are separate from the native two-paper campaign. See the [gs1 transfer setup](docs/gs1-transfer.md) for the second ALTER task.

## Earlier practice experiment

[Fresh ALTER execution report](docs/alter-practice-execution.md) covers a 3-case, 7-condition simulator pilot. All three fresh editors used the same restricted numerical interface. Both Qwen checkpoints generated byte-identical robot adapters. None of the three fresh edits solved the position swap. Results are practice-only. The report documents how to reproduce the pilot and how it differs from the full agent protocol.

## Earlier setup status

The latest executed setup is documented in [setup execution](docs/setup-execution-report.md). A real pretrained-Qwen copy with one controlled BF16 scalar edit has passed separate original/candidate GPU load and forward checks, independently reviewed. This is a loading test, not an improved robotics editor. [Paired analysis](docs/comparison-analysis.md) now provides strict evidence validation and task-group uncertainty for the future three-arm comparison.

Repeat local validation in a new artifact directory with `.venv-train/bin/python scripts/run_direct_setup.py --output artifacts/direct-setup-NEW`. The command records tests, source hashes, configuration, plan and readiness. Exit 2 means validation passed while the scientific campaign remains blocked; it does not launch experiments.

This folder is already on the GPU server: **2 × RTX 5090, approximately 32 GB each**. Qwen3.5-9B revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a` is cached. No additional SSH destination is needed.

Direct pretrained-checkpoint patching and study-readiness checks passed independent review. All 202 tests passed in `.venv-train`; the pinned original Qwen manifest covers 16 files and 775 tensors. A bounded Astra subscription access probe succeeded. These checks establish infrastructure behavior, not robotics performance. The existing repair runner, SFT trainer, adapter-generation registry, paired preference-data exporter and engineering supervisor are useful components, but do not together constitute a complete direct-Qwen outer loop. Exact paper assets/native adapters, real development tasks, candidate serving, nested evaluation and the final comparison still require integration. Do not describe a successful synthetic test as a robotics experiment or novel result.

Astra has separate roles: a fixed offline proposer can help discover Qwen edits; a fresh Astra instance directly performs robotics tasks as the reference. Edited-Qwen deployment must be free of Astra assistance in the main open-editor condition. Reference access, exact model identity, tool compatibility and request/cost limits must be recorded before execution.

## Evidence and legacy components

Before this direct-model setup, all 144 tests passed in the training environment. Real cached-Qwen exercises verified synthetic inference, LoRA training/continuation, adapter save/load/serve and replay; no promoted repairs or real robotics improvements were demonstrated. A distinct cached SmolVLA-LIBERO checkpoint passed CPU load/normalization and BF16 identity-copy checks; it is not the SO-101 paper asset and has not been substituted into the study. See [validation evidence](docs/validation-report.md).

`configs/campaign.json`, BC-transfer variants and `configs/smolvla-pilot.json` remain legacy blocked SFT/control scaffolds. The training-first design is retained in [reusable-editor-method.md](docs/reusable-editor-method.md), and the LoRA-only self-edit registry is documented in [editor-generations.md](docs/editor-generations.md). Neither is the current primary intervention. Paired preference data is a standard-training comparator candidate, not required to directly patch pretrained Qwen.

The commands below describe those existing components. Use the new direct-study plan/doctor for current research readiness; do not run a legacy training campaign and report it as direct-Qwen editing.

## Legacy SFT/control commands

Run from this directory. Core setup and checks:

```bash
bash scripts/bootstrap.sh
.venv/bin/python -m wsp.campaign plan --config configs/smolvla-pilot.json
.venv/bin/python -m wsp.campaign doctor --config configs/smolvla-pilot.json
.venv/bin/python -m wsp.smoke --output artifacts/smoke-new
```

The doctor currently exits **2 (blocked)** because paper assets are missing. This is expected. Smoke uses a scripted editor on a tiny synthetic controller unless `--agent-config` supplies a real inference endpoint; neither mode counts as a paper run.

Once the SmolVLA adapter, checkpoint and task families are verified:

```bash
# Separate environment; never upgrades the existing vLLM environment.
bash scripts/bootstrap.sh --training

# Base -> train-only collection -> Qwen update -> fresh before/after tests.
.venv/bin/python -m wsp.campaign run \
  --config configs/smolvla-pilot.json --output artifacts/smolvla-pilot-001

# Same workflow with bounded engineering worker/reviewer remediation.
.venv/bin/python -m wsp.supervisor \
  --config configs/smolvla-pilot.json --output artifacts/smolvla-supervised-001 --max-repairs 3
```

`supervisor` invokes the installed/authenticated `codex exec` for engineering work; it does not use a proprietary model as the experimental robot-policy editor. This distinction must appear in reports. The runtime Qwen worker/reviewer communicate with local OpenAI-compatible inference endpoints. Managed services bind only to `127.0.0.1` and are stopped when their campaign exits.

Default placement is base Qwen/reviewer on GPU 0, Qwen training then updated serving on GPU 1. Simulator GPU use must be explicitly assigned by each adapter; do not assume a 16K-token training run fits without profiling. Text-only summaries are a declared observation-interface limitation. No model downloads or full training jobs are implied by `doctor`.

## Historical SFT/control study design

Multi-agent checking and WSP itself already exist. The candidate contribution is **learning a transferable open-model editing policy**, measured on fresh tasks after teacher removal. No priority claim is established by this repository.

The pilot precedes four configurations for the broader comparisons:

| Configuration | Training data | Evaluation |
|---|---|---|
| `configs/smolvla-pilot.json` (default) | Reviewed SmolVLA actions | Fresh SmolVLA tasks; first-stage pilot |
| `configs/campaign.json` | Reviewed actions from both benchmarks | Fresh tasks in both |
| `configs/bc-to-smolvla.json` | BC benchmark only | Both; SmolVLA is architecture-held-out for editor training |
| `configs/smolvla-to-bc.json` | SmolVLA benchmark only | Both; BC is architecture-held-out for editor training |
| `configs/deterministic-review-training.json` | Deterministically accepted actions, no LLM reviewer during collection | Same fixed LLM runtime reviewer as other conditions |

The last comparison is **reviewer-assisted collection**, because changing promotion decisions can change later trajectories. It is not a pure offline filtering ablation. For that causal question, collect a common candidate pool first and sample equal-sized filtered/unfiltered datasets; see the protocol. Data volume, teacher costs and adapter engineering effort must be reported, and cross-architecture claims are conditional on the provided architecture adapters.

The SmolVLA-first profile uses three editing seeds; the broader profiles retain five. These are pilot choices, not power calculations. The summary is descriptive; episode-level and editing-run uncertainty, baseline comparisons, and meaningful regression margins must be settled before confirmatory claims. Failure and negative results are legitimate outcomes.

## Integration and evidence

- [Adapter contract](docs/adapter-contract.md): exact simulator requests, episode evidence, required assets and fidelity checks.
- [Patch schema](docs/patch-schema.md): bounded sparse operations and checkpoint constraints.
- [Training](docs/training.md): evidence-bound actions, assistant-only loss and Qwen provenance.
- [Research protocol](docs/research-protocol.md): complete scientific study and controls.
- [Review log](docs/review-log.md): independent review findings and fixes.
- [Validation report](docs/validation-report.md): what actually ran, including negative results.

Each campaign records the frozen config, code hashes, robot checkpoint hashes, per-proposal patch/review/evaluation artifacts, token/HTTP-attempt accounting, training data provenance, adapter identity, and locked final results. Tokens from failed API retries may be unreported and are not silently treated as zero-cost. Output directories are immutable: choose a new name on each attempt. Interrupted-run resume is not yet implemented.

The current patch engine supports single-file, NumPy-compatible safetensors tensors. BF16, quantized, sharded, or native policy checkpoint formats need an explicitly validated adapter path; silent dtype conversion would invalidate a reproduction. Existing project environments and the original brief have been preserved.

## Historical LoRA recursive-editor preparation

Cumulative Qwen LoRA training now accepts a hash-pinned parent adapter instead of restarting from the base each round. A real one-step continuation on synthetic data preserved the parent and produced a finite, changed child; this is infrastructure evidence, not robotics improvement. The proposed direct self-edit arm changes only language-MLP LoRA B matrices, with frozen A/base/reviewer and independent fresh-task evaluation. See [recursive protocol](docs/recursive-editor-protocol.md) and [generation registry](docs/editor-generations.md). The registry is a standalone promotion primitive; an automatic recursive experiment scheduler and trusted evaluator export are still required.

SmolVLA preparation includes an offline CPU load and normalization audit of a separately identified cached LIBERO checkpoint, plus a standalone BF16-preserving patch backend. This checkpoint is not the SO-101 paper asset and has not been substituted into the pilot. See [readiness evidence](docs/smolvla-readiness.md) and [BF16 support](docs/bf16-checkpoints.md). The backend still needs runner integration before research use.
