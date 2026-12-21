# OpenModel Robotics — Setup, Methodology and Recursive Qwen Editing

## Main study update — 2026-12-20

The main deliverable is now an open Qwen editor trained offline and frozen across new robotics tasks. The intended two settings are SmolVLA repair (*Patch, Don't Retrain*) and WISP policy synthesis. Direct Qwen self-patching is a secondary experiment; the recursive sections below describe that optional extension, not a prerequisite for the main comparison.

Ordinary successful-action fine-tuning is the baseline. The candidate method adds preferences between independently measured competing robot-weight edits made from the same parent and pre-action context, with target improvement and retention constraints. It must beat SFT using the same collected pool and comparable training/collection budgets. This is a standard preference-learning tool applied to a testable robotics hypothesis, not a claimed new optimizer or guaranteed novelty. See `docs/reusable-editor-method.md` and `docs/novelty-audit-2026-12-20.md` for the updated design and prior-art boundaries.

WISP needs its own multimodal synthesis loop: architecture changes are allowed, explicit success/reward labels are not supplied to the editor, and the last policy is returned. The existing numerical repair runner cannot stand in for it. Older BC/campaign descriptions below record the legacy scaffold; the SmolVLA pilot remains first and exact assets remain blocked.

## Updated requirement: one reusable off-the-shelf editor

Train and select Qwen offline, then freeze one editor checkpoint across new evaluation tasks. New tasks receive fresh context and task-specific robot-policy patches, but no per-task Qwen training, Qwen self-edits, or task-specific adapter selection. Recursive Qwen updates belong to offline development before release sealing.

The training distribution can specialize the editor even though its weights are not intrinsically tied to one task. Generalization must be measured on unseen failure families, robot checkpoints and, separately, policy architectures excluded from training and tuning. The SmolVLA-first pilot is an initial within-family experiment, not proof of general robotics readiness. The existing synthetic adapter is only an infrastructure fixture.

The target deliverable is a pinned base-plus-adapter package, tokenizer, fixed prompts/reviewer, serving recipe, supported robot integration contract, and documented held-out results and limitations. Task-specific robot repairs remain allowed within the fixed rollout budget; the deployed Qwen weights stay unchanged. See `docs/research-protocol.md` for the transfer-study requirements.

**Project record · 20 December 2026**

We are building an agent-driven experiment to test whether an open Qwen model can repair robot policies through direct weight edits, improve its editing ability from verified experience, and eventually improve through bounded edits to its own adapter weights.

**Immediate priority: SmolVLA first**, for faster experimental turnaround. The eventual objective remains evaluation on at least two robotics paper families. This page records the setup, proposed methodology, implemented components, verification evidence, and remaining dependencies.

**Current result:** 128 tests pass in the training environment; live Qwen inference, synthetic LoRA training and parent-adapter continuation have been exercised. No real SmolVLA repair study, two-paper reproduction, or recursive robotics improvement has been demonstrated. Exact paper assets and the real benchmark adapter remain blockers.

# Research question and contribution

The primary question is whether an updated Qwen editor produces more successful, regression-constrained repairs on unseen robot failure instances than unmodified Qwen under the same information, proposal and rollout budgets.

A second question asks whether direct edits to Qwen’s own parameters improve its ability to make subsequent robot repairs—and whether changing the proposer helps beyond random search, a frozen proposer, or ordinary supervised training.

The candidate contribution is a controlled study of open-editor improvement in robotics, with independently evaluated repair experience, explicit editor lineage, retention checks and transfer across policy families. **Novelty is a research hypothesis, not an established result.** Agents, reviewers, reversible patches and direct parameter editing already have precedents. A broader literature review and comparative experiments are required before claiming priority or superiority.

A successful robot patch establishes a repaired policy instance. It does not, by itself, establish a better editor.

# Three different interventions

**Robot-policy weight-space programming:** Qwen directly changes permitted SmolVLA tensors through numerical patches. No robot-policy optimizer runs in this condition.

**Cumulative editor training:** an optimizer updates Qwen’s LoRA adapter using independently verified repair actions from training tasks. Subsequent generations continue from the promoted adapter. This is iterative supervised training.

**Direct editor self-editing:** the current Qwen proposes a numerical patch to a copy of its own learned LoRA adapter. No optimizer runs in this arm. If the candidate passes evaluation, that edited Qwen becomes the next proposer. This is the proposed recursive weight-editing intervention.

SmolVLA is the robot policy; Qwen is the editor. Choosing a smaller robot policy does not mean we changed the editor to a smaller Qwen model.

# Baseline works and study scope

**Active first target — Patch, Don’t Retrain.** This work studies gradient-free editing of a trained SmolVLA policy for simulated SO-101 grasping, with builder/checker agents and tracked weight patches. It is directly relevant to repairing an existing VLA. Our exact author checkpoint, simulator variant and full harness are not yet available in this project. Our bounded JSON actions and text diagnostics differ from the original interface, so the initial study is labeled a controlled reimplementation. [Paper](https://arxiv.org/abs/2612.10458)

**Existing second target in the full configuration — Repairing Robot Policies with Weight Space Programming.** The author’s report describes repairing vision behavior-cloning policies in an OCBench-derived cube pick-and-place environment. Its modified environment, original policy and complete integration still need verification. This target is deferred while the SmolVLA pilot is completed. [Author report](https://jstranghoener.github.io/blog/robotic-weight-space-programming/)

**Preferred second-study candidate under discussion — WISP.** WISP synthesizes small dexterous manipulation networks from scratch, using visual and sensor feedback between rollouts. Its stated feedback regime excludes gradients, demonstrations, rewards and success labels. It is therefore a distinct synthesis experiment, not a drop-in SmolVLA repair baseline. It needs its own architecture/action interface, observation access and scoring protocol. No WISP integration or substitution into the current configuration has been completed. [Paper](https://arxiv.org/abs/2612.29333)

**Methodological precedent — Self-WSP.** This paper lets Qwen3.5-0.8B edit its own weights and continue as solver/editor. Its findings that random search can be competitive and explanations may not reliably explain the gains motivate our controls. Its mathematical benchmarks do not establish robotics editing competence, and our constrained LoRA experiment is not an exact reproduction. [Paper](https://arxiv.org/abs/2611.28833)

**Reserve integration:** Weightsmith/π0.5 remains documented as an alternative asset/integration route, not an active replacement. Its local plan is in `docs/weightsmith-integration.md`.

The active configuration is `configs/smolvla-pilot.json`; the existing two-target configuration is `configs/campaign.json`. A later change of second benchmark requires a documented study amendment. Published scores will remain separate from locally measured results.

# Compute and software setup

The workspace is already on the accessible GPU server; another SSH destination is not needed.

- Project directory: `/home/rmir/Projects/OpenModels-robotics`.
- Hardware inspected for this work: two NVIDIA RTX 5090 GPUs, approximately 32 GB VRAM each; approximately 251 GiB system RAM. Their GPU memory is not automatically pooled.
- Core environment: project `.venv`, Python 3.11, NumPy 2.4.6 and safetensors 0.8.0.
- Training environment: project `.venv-train`, Python 3.12, PyTorch 2.14.0, Transformers 5.22.2, PEFT 0.22.0 and Accelerate 1.16.0. The dependency lock is `requirements/training.lock`.
- Existing serving environment: `/home/rmir/.venvs/vllm`, vLLM 0.34.0. This environment is kept separate from project dependencies.
- Editor: `Qwen/Qwen3.5-9B`, pinned revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`.
- The corresponding Hugging Face snapshot is cached locally.

These are the recorded setup versions for this project, not claims that these are the latest releases. Runtime availability, free memory and loaded model identity must be checked before each campaign.

# Serving and GPU allocation

The current pilot configuration defines a base service at `127.0.0.1:8017` on GPU 0 and an updated-adapter service at `127.0.0.1:8018` on GPU 1. Configured maximum model length is 16,384 tokens, with eager execution and a GPU-memory utilization setting of 0.75. The updated service enables LoRA, permits rank up to 16, and names the exact adapter directory.

The editor uses temperature 0.2 and at most 2,048 output tokens per call. The reviewer uses temperature 0.0 and the same output limit. Both request structured responses with thinking disabled. Only public concise hypotheses, actions and outcomes are used as training material.

**These service definitions are not a validated concurrent robotics schedule.** Two editor services plus policy inference/simulation can contend for the same devices. Real integration must measure memory and latency, then serialize or allocate services explicitly. During editor training, pause rollout workers; after export, reload and verify the candidate’s actual served adapter identity. A running endpoint with the right display name is insufficient evidence that it loaded the intended weights.

# SmolVLA asset readiness

The exact SO-101 paper policy and experiment bundle remain unresolved. A separate cached SmolVLA-LIBERO checkpoint has been inspected only for compatibility:

- Checkpoint revision: `49af3bfd93957f5baa3449a2509af94fed9eb550`.
- Offline CPU load: 450,046,176 parameters.
- Stored checkpoint: 506 tensors, comprising 474 BF16 and 32 FP32 tensors.
- Six legacy normalization buffers require migration into preprocessing/postprocessing; they cannot simply be ignored because model loading succeeds.
- The available checkpoint uses seven action channels and eight-action chunks, unlike the paper’s six executed action channels and 50-action chunks.
- Camera layout, normalization, gripper convention, action horizon, backbone revision and simulator settings must be registered and checked before rollouts.

A standalone typed patch backend preserved every tensor’s bytes, dtype and shape, metadata, and even the exact file hash in an identity round-trip of this cached checkpoint. It has **not** yet been connected to the campaign runner or its cumulative-budget checks.

This is infrastructure evidence. No fresh robot episodes were executed in the readiness check. No sibling project’s prior outcomes were imported as our experiment. Using this checkpoint would require a separately registered SmolVLA-LIBERO independent pilot; it cannot silently replace the SO-101 target or count as reproducing that paper.

Evidence: `docs/smolvla-readiness.md`, `docs/bf16-checkpoints.md`, and `artifacts/smolvla-readiness/`.

# Experiment flow

The diagram shows the intended study, including steps whose integration is still pending. Final testing occurs after editor selection; it is not a source of feedback for the recursive loop.

```mermaid
flowchart TD
    A[Verify robot assets and register task splits] --> B[Run unchanged robot and control baselines]
    B --> C[Evaluate unmodified Qwen repairs]
    C --> D[Collect verified repairs on training families]
    D --> E[Train initial Qwen adapter]
    E --> F[Create candidate editor]
    F --> G[Reload exact candidate and compare on fresh development tasks]
    G --> H{Fixed promotion gate}
    H -->|Pass| I[Promote candidate]
    H -->|Fail| J[Keep parent and log rejection]
    I --> K{Candidate budget remains}
    J --> K
    K -->|Yes| F
    K -->|No| L[Seal selected editor and protocol]
    L --> M[Once-only held-out comparison and report]
```

# Inner loop: repairing a robot policy

Every editor comparison starts from the same untouched robot checkpoint for that task, not a robot already repaired by another editor.

1. Verify the original checkpoint, environment, eligible tensors, protocol and task partition.
2. Run the unchanged policy in target and preservation conditions. Preservation cases represent behavior that should remain working.
3. Give the Qwen worker permitted tensor summaries and recorded practice observations. Do not expose selection or final-test material in its prompt.
4. Ask for a bounded JSON patch containing the exact parent hash, a concise hypothesis, tensor names, flat indices, an operation and numeric values.
5. Apply the patch to a new checkpoint. Reject malformed, out-of-bounds, nonfinite, unauthorized or over-budget edits.
6. Evaluate practice behavior. A separate reviewer context inspects actual before/after evidence and can reject or request revision within the shared budget.
7. If reviewer admission passes, use selection episodes for the deterministic improvement and retention gate. Reviewer confidence cannot override failed numerical evidence.
8. Retain accepted patches, record rejected attempts, and preserve immutable parent and candidate artifacts.
9. After the edit procedure is fixed, evaluate the selected robot policy on final scenes. Final results do not enter revision prompts or Qwen training.

The current action interface supports `add`, `set` and `scale` operations on explicitly allowed tensor indices. It gives the editor no arbitrary code execution or permission to alter the simulator, reward, success rule or evaluator.

# Current pilot settings

These values come from `configs/smolvla-pilot.json`. They are engineering-pilot defaults, not demonstrated optimal settings or evidence of statistical power.

- Editor seeds: 11, 23 and 37.
- Maximum proposals per repair trial: 8.
- Scenes per condition: 8 practice, 16 selection and 32 final.
- Trial ceiling: 560 episodes, accounting for both target and preservation conditions and the configured baseline/candidate/final calls.
- Robot-patch limits: at most 4,096 changed parameters, maximum absolute stored delta 2.0 and L2 delta 25.0.
- Random robot-edit setting: 16 changed parameters; this existing simple control does not replace a properly matched random Qwen-adapter control.
- Selection gate: minimum target improvement 0.05 and maximum preservation regression 0.02.
- Minimum admitted training examples per benchmark: 20.
- Adapter timeout: 1,800 seconds.
- Configured training timeout: 14,400 seconds.

The 560-episode ceiling is a cap, not a measured cost per trial or a guarantee of throughput. Nested editor evaluation multiplies repair-trial costs across candidates, comparators, tasks and seeds.

Task descriptions, failure families, checkpoint paths and tensor allowlists are still placeholders. Actual robot-specific limits and task assignments must be frozen before research execution. In particular, robot-patch limits are **not** the limits for editing Qwen’s own adapter.

# Agent roles and authority

**Coordinator / experiment scheduler:** manages dependencies, task partitions, seeds, budgets, artifacts and stage transitions. Missing assets cause a blocker, not fabricated progress.

**Qwen repair worker:** inspects allowed evidence and proposes structured robot-weight patches. It can revise from budgeted practice feedback but cannot alter the harness or access hidden final outcomes.

**Frozen runtime reviewer:** uses a fresh context to challenge a patch using actual practice evidence. It stays identical across editor versions. Separate contexts using the same underlying model do not imply statistically independent errors.

**Deterministic evaluator:** checks patch integrity, rollout coverage, target improvement, retained behavior and constraints. This is the promotion authority.

**Training worker:** validates train-only evidence, deduplicates exact repeated conversations, trains the adapter and records provenance.

**Engineering worker:** repairs implementation bugs within the project. It cannot relax registered scientific thresholds or invent benchmark evidence.

**Engineering reviewer:** independently checks fixes and verification evidence before launch or relaunch. The supervisor has bounded repair attempts and blocks automatic repair after final-test lock.

**Artifact and data checks:** verify parent identities, immutable originals, saved/served adapter consistency, partition separation and complete cost logs.

The infrastructure includes worker/reviewer orchestration and bounded engineering repair. It does not establish that agents can autonomously solve every integration failure. External asset blockers still require resolution.

# Training data and cumulative Qwen updates

The default source is Qwen’s own accepted training-task attempts. An optional teacher-assisted condition can use a separately configured reference model, but it must be labeled and the teacher removed from final Qwen-only comparisons.

Admit only examples tied to the exact task, proposed action, parent checkpoint, candidate, rollout evidence and reviewer outcome. Deduplicate exact successful conversations for training while preserving raw attempts for audit. Keep failures and rejections in the experiment record; a failure only becomes a supervised target through a separately verified correction or abstention.

Training uses assistant-target loss masking and language-MLP LoRA modules, leaving the base model and vision modules frozen. The pilot config requests 100 steps, rank 8, seed 42 and maximum length 16,384. Trainer defaults, where not overridden, include learning rate 2e-5 and gradient accumulation 8; a new adapter uses alpha twice its rank and dropout 0.05. Actual full-length memory/throughput needs profiling—the completed one-step smoke used a shorter sequence limit.

For continuation, `--init-adapter` and `--init-adapter-sha256` must be supplied together. The trainer loads the existing adapter as trainable rather than starting a new one or stacking adapters. It checks matching base/revision and parent provenance, verifies loaded values and allowed trainable tensors, writes a separate child, and records lineage. Optimizer state restarts each generation; this is parameter continuation, not exact optimizer-state resumption.

The intended repeated-training condition uses new accepted training actions plus a preregistered replay sample from earlier training experience. That data schedule still needs outer-loop integration. Validation and final-test repairs never become training examples.

# Direct recursive Qwen weight edits

The proposed first self-edit experiment begins from an adapter trained on real, verified robot-repair experience. The existing synthetic adapter is only a fixture and cannot serve as the research starting editor.

The editable surface is initially **FP32 language-MLP LoRA B matrices**. LoRA A, Qwen base weights, rank, scaling configuration, tokenizer, prompts, reviewer and evaluator stay fixed. This is adapter self-editing, not unrestricted full-model self-modification.

For each candidate attempt:

1. The current Qwen receives a bounded catalog of permitted adapter tensors and allowed evidence about its editing failures.
2. It proposes one structured numerical self-patch and a concise testable hypothesis.
3. The harness applies the patch offline to a new adapter directory and checks scope, parent identity, finite values and actual stored changes.
4. Registration replays the patch under fixed limits and checks that it reproduces the submitted weights. A caller-written parent hash is not sufficient.
5. Reload the exact candidate and verify that the serving process uses it.
6. Candidate, parent and starting-adapter anchor each repair matched fresh development instances from identical original robot checkpoints.
7. Apply the independent numerical gate. If the candidate passes, it becomes the next proposer. Otherwise, keep the parent and log the failed attempt.

The current registry supports **up to three candidate attempts total, including rejected attempts**. This is not a guarantee of three promoted generations. Limits, cohorts and seeds must be registered before execution; the documentation’s example values are illustrative, not approved experimental hyperparameters.

# Bounding the actual model change

LoRA represents a layer update through two factors. A small numerical change to one factor can still produce a large effective change to the model, so raw adapter norms alone are insufficient.

With A frozen, the effective change is:

```math
\Delta W = s\,(B_{\mathrm{candidate}}-B_{\mathrm{parent}})A
```

The scale s is alpha/rank for ordinary LoRA or alpha divided by the square root of rank for supported rank-stabilized LoRA. The implementation bounds changed-parameter count, maximum absolute delta, raw L2 delta and effective Frobenius delta.

It checks displacement relative to both the immediate parent and the starting adapter. This prevents a chain of individually small patches from exceeding the registered cumulative bound. A matrices and all other frozen tensors must stay unchanged. DoRA and per-layer rank/scaling overrides are outside the current prototype.

The direct-editor backend currently uses FP32 adapter tensors. The new BF16 robot-checkpoint bridge is a separate component and does not imply support for editing a sharded, full-size BF16 Qwen base.

# Comparison arms

For the main robot-repair comparison, evaluate unchanged robot behavior, a no-op integrity check, random robot edits, unmodified Qwen and the updated Qwen. An original/reference frontier editor is optional when its actual configuration and access are available. Published results are contextual evidence, not substitute local runs.

For the recursive editor experiment, start all post-bootstrap arms from the same learned adapter:

- **Frozen editor, no update:** measures cohort variation, simulator noise and repeated evaluation effects.
- **Continued LoRA training:** tests the value of ordinary learning from verified experience.
- **Direct self-editing:** lets the promoted editor itself propose the next adapter patch.
- **Frozen proposer editing candidate adapters:** isolates whether changing the proposer helps beyond searching over candidate weights.
- **Matched random adapter edits:** measures search/selection effects with matched tensor scope, sparsity, effective magnitude and evaluation budget.
- **No-op and reverted self-patches:** check reload identity and whether an observed effect follows the edit.

Random edits to SmolVLA and random edits to Qwen answer different questions. They are not interchangeable controls.

The full scientific study also needs simple output/calibration correction and gradient-based robot repair controls. Their adapters are not implemented yet. If they require demonstrations or labels unavailable to WSP, report the extra information and cost explicitly.

# Splits, leakage prevention and promotion

Split entire related failure families, checkpoint lineages and trajectory provenance groups before assigning training, development and final-test partitions. A different task string or random seed alone does not establish independence.

Within each repair task, keep practice, selection and final scenes separate. Across recursive attempts, preregister fresh development cohorts. The final task family remains outside training and promotion decisions. On final tasks, the fixed repair procedure may use that task’s permitted practice/selection scenes; final outcomes are revealed only after adaptation finishes.

The standalone registry binds development evidence to the editor manifest, protocol, task, seed and original robot hash. It checks complete registered task/seed coverage, strict validation-only fields, immutable adapter snapshots and historical evidence hashes.

Its implemented gate requires target improvement over the parent, preservation within the registered tolerance of both parent and starting anchor, no increase in mean violations relative to either, and an acceptable invalid-action rate.

**Important limits of this gate:** it uses cohort means; it does not enforce per-task retention or statistical confidence. Target gain is parent-relative only, so a candidate can improve its parent yet remain below the starting adapter on a fresh cohort. Stronger scientific gates must be preregistered before confirmatory claims.

Invalid or incomplete evidence leaves a candidate pending for investigation. A valid but failing performance evaluation consumes the attempt and retains the parent. Sealing prevents further registry promotion, but the registry itself does not launch or police external final evaluation.

# Metrics and analysis

Primary outcomes are target success, preservation success and the probability that an independent editing run produces a qualifying repair. Report paired before/after differences, not only the best selected patch.

Record proposal counts, invalid-action rate, rollouts to qualifying repair, violations, changed parameters, raw/effective weight norms, all accepted and rejected attempts, inference tokens, training tokens, GPU/CPU time, elapsed time and human interventions. Count reviewer calls, retries and failed infrastructure attempts. Unknown usage remains unknown rather than being recorded as zero.

Use the same original checkpoints, paired scenes and controlled seeds across editor comparisons. Freeze the reviewer and information access. Equal rollout counts do not imply equal compute, so report both.

The confirmatory analysis should use task/run-aware paired or hierarchical uncertainty estimates, with clustered bootstrap or another preregistered method. Do not pool dependent episodes as independent editor trials. Report task-stratified effects and distinguish exploratory multiple comparisons.

The small pilot’s discrete success counts and three editing seeds are intended for engineering turnaround. Passing a deterministic threshold is not a statistical significance claim. Negative results are valid experiment outcomes and must remain visible.

# Automation already implemented and integration still required

**Implemented components**

- `wsp.patches`: bounded NumPy/safetensors patching, immutable outputs and stored-delta checks.
- `wsp.torch_patches`: standalone optional CPU BF16/FP32-preserving patch bridge.
- `wsp.agents`: structured OpenAI-compatible worker/reviewer calls, response limits and usage/retry records.
- `wsp.runner`: practice/reviewer/selection repair loop, cumulative robot-edit checks and evidence-bound training exports.
- `wsp.training`: data admission, assistant masking, initial LoRA training and verified parent-adapter continuation.
- `wsp.campaign`: preflight, artifact freezing, base/training/updated stages and locked comparison orchestration.
- `wsp.supervisor`: bounded engineering worker/reviewer repair and pre-final relaunch controls.
- `wsp.editor_generations`: standalone lineage, direct-patch replay, cumulative adapter limits, promotion/rejection and sealing.
- `wsp.smoke_adapter`: synthetic point-controller fixture only.

**Not yet connected**

The recursive registry does not generate Qwen self-edit prompts, prove which served Qwen authored a patch, start/reload candidate services, allocate fresh robot tasks, execute anchor/parent/candidate comparisons, export trusted evaluator artifacts, schedule all control arms, or conduct the once-only final evaluation.

Its episode checks occur when evidence is admitted. They do not reserve compute before launch or prevent an external process from overspending. The outer scheduler must add reservations, failed-run accounting and explicit resource control.

Do not implement recursion by repeatedly running the existing complete campaign: that would expose final-test outcomes between candidate generations. A development-only outer runner is required.

# Verification evidence so far

**Tests:** all 128 tests passed in `.venv-train`. The lightweight `.venv` run completed the same suite with 14 optional-dependency skips and no failures. The 20 generation-registry tests use tiny synthetic adapters and evaluator records. The 12 typed-checkpoint tests cover stored-dtype rounding, integrity, budgets and publication failure behavior.

**Live Qwen plumbing:** base worker/reviewer calls, an initial one-step synthetic LoRA update, exact adapter serving and an updated-model replay were exercised. Short live synthetic trials produced no promoted repairs; target success remained zero. These are negative fixture outcomes, not robotics measurements.

**Cumulative training:** a real one-step Qwen continuation loaded the prior synthetic adapter and produced a separate child. All 192 adapter tensors changed; all stored values were finite; the parent remained unchanged. Independent review verified the pinned base revision, child hashes and recorded parent lineage. This proves continuation mechanics, not improved editing competence.

**SmolVLA preparation:** offline CPU model load and normalization reconstruction were checked. Identity serialization preserved all 506 tensors and metadata, with the same file hash before and after. No robot episodes were run.

**Review fixes:** independent review exposed direct-registration trust in caller provenance. The implementation now replays declared patches, checks cumulative starting-adapter displacement, preserves frozen files, rejects additional evaluation fields and rechecks historical evidence. The BF16 bridge also received independent read-only review and a separate passing test run.

No evidence here establishes two-paper reproduction, a robotics-trained editor, scientific superiority or successful recursive self-improvement.

# Artifact provenance and reproducibility

Parent and candidate weights, adapter configuration, tokenizer files, task data, protocol, code and evaluator assets must be versioned or hashed. A hash binds an artifact to recorded bytes; it does not prove trustworthy authorship or measurement. The trusted evaluator and its outputs must remain outside the editor’s write permissions.

Key current evidence locations, relative to the project root:

- `artifacts/training-smoke-001/`: initial synthetic training fixture and adapter.
- `artifacts/training-continuation-smoke-001/`: child adapter and completed continuation provenance.
- `artifacts/smolvla-readiness/manifest.json`: checkpoint, environment and normalization audit.
- `artifacts/smolvla-readiness/bf16-copy/verification.json`: complete typed identity-round-trip checks.
- `artifacts/recursive-full-tests.log`: full 128-test run.
- `artifacts/recursive-core-tests.log`: lightweight test run with optional skips.

Parent synthetic adapter SHA256: `74048342952260c943f25a728b16dc6b0e51f664eed448270ae14d2bdd11dc64`.

Continuation child SHA256: `66d6df5710d2bf6eb53eea5973c31eaf28078ea28deed77bce370191be3e3642`.

Cached SmolVLA identity-copy SHA256: `9bdd0480e8baada69058ea9515ee4c757a885eb310f03e589e7d3690b1ca34cf`.

These paths refer to server-local evidence; the files themselves are not attached to this Page. Recorded hashes and completed checks should be reverified before reuse in a new campaign.

# Execution order and completion criteria

1. **Resolve and verify SmolVLA assets.** Obtain the intended paper checkpoint, environment and preprocessing bundle, or explicitly register a separate independent pilot. Confirm licensing and exact source/configuration identities.
2. **Implement the real benchmark adapter.** Check camera layout, normalization, gripper mapping, action conventions, horizon, rendering and deterministic reset behavior.
3. **Integrate typed patching.** Connect the BF16 bridge to inspection, application and cumulative-budget checks without silently changing the baseline dtype.
4. **Run fresh unchanged-policy episodes.** Establish nominal and failure behavior and measure real resource use before any editor intervention.
5. **Freeze real tasks and budgets.** Replace placeholders, audit whole-family isolation and preregister the relevant thresholds and controls.
6. **Run base Qwen and collect training experience.** Keep all failures. If too few accepted examples are available, add training tasks or use an explicitly labeled teacher condition.
7. **Train and compare the updated editor.** Verify saved and served identities; compare from untouched original robot checkpoints.
8. **Connect the recursive outer loop.** Add self-edit proposals, serving, fresh development comparisons, trusted exports, budget reservations, controls and rollback.
9. **Seal and run final evaluation.** Produce paired outcomes, uncertainty and complete costs after all editor selection is finished.
10. **Add the second robotics study.** Resolve WISP or the existing BC target through an explicit scope decision and validated integration.

The first SmolVLA pilot is complete only when real baseline, editor update and fresh comparison evidence exist. The broader objective is complete only after equivalent work on at least two genuine robotics paper families. A scientifically negative outcome can still be a completed experiment; infrastructure tests alone cannot.

# Operational commands and source map

Run commands from `/home/rmir/Projects/OpenModels-robotics`. The doctor command is expected to report unresolved research dependencies until assets and task definitions are supplied.

```bash
.venv/bin/python -m wsp.campaign plan --config configs/smolvla-pilot.json
.venv/bin/python -m wsp.campaign doctor --config configs/smolvla-pilot.json
.venv/bin/python -m unittest discover -s tests -v
.venv-train/bin/python -m unittest discover -s tests -v
```

Use new output directories for new experiments. Do not overwrite parent adapters or reuse partially completed final evaluations as a fresh protocol.

The repository remains the detailed implementation record:

- `README.md`: executable scope and entry points.
- `AGENTS.md`: worker/reviewer authority and data-integrity rules.
- `configs/smolvla-pilot.json`: current first-study settings.
- `docs/research-protocol.md`: scientific design and required controls.
- `docs/recursive-editor-protocol.md`: cumulative-training and direct-self-edit arms.
- `docs/editor-generations.md`: implemented registry API, evidence schema and limitations.
- `docs/adapter-contract.md`: trusted simulator adapter inputs, outputs and fidelity requirements.
- `docs/training.md`: training admission and continuation behavior.
- `docs/patch-schema.md` and `docs/bf16-checkpoints.md`: patch formats and dtype support.
- `docs/benchmark-audit.md` and `docs/smolvla-readiness.md`: benchmark provenance and unresolved assets.
- `docs/validation-report.md` and `docs/review-log.md`: checks, outcomes and review findings.
- `docs/NEXT-STEPS.md`: implementation handoff.

This Page is a dated project record. It does not schedule experiments or automatically refresh itself.

