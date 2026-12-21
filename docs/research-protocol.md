# Research protocol: training an open editor for robotics weight repair

## Latest clarification: direct pretrained Qwen edits are primary

The authoritative current design is [direct-editor-protocol.md](direct-editor-protocol.md): directly edit pretrained Qwen weights without conventional gradient training, assess the edited model as a robotics weight-space programmer, and compare with OpenAI Astra and unmodified Qwen. SFT/LoRA/preference methods remain controls. The training-first amendments below are historical context and do not override this clarification. Native SmolVLA and WISP integrations remain separate; no existing experiment artifacts or frozen thresholds have been rewritten.


## Main-method amendment — 2026-12-20

The primary study now targets one offline-trained, frozen-at-deployment Qwen editor across **SmolVLA repair and WISP policy synthesis**. Successful-action SFT is the training baseline; the proposed additional ingredient is preference supervision from independently evaluated edits made from an identical parent policy and pre-action context. See [reusable-editor-method.md](reusable-editor-method.md) for the current design, controls, limitations and implementation sequence, and [novelty-audit-2026-12-20.md](novelty-audit-2026-12-20.md) for attribution and overlap. Direct Qwen self-editing is secondary.

WISP requires a benchmark-native loop with visual/sensor feedback, architecture construction, no explicit success/reward feedback to the editor, and last-policy selection. The fixed-tensor repair runner and scalar promotion rule below apply to repair studies only. Shared tool/evaluation limits must be matched between base and updated Qwen within each setting, not imposed identically across two incompatible papers. WISP target outcomes must not train or tune the repair-to-synthesis transfer editor.

The BC second-target and transfer descriptions retained below document the original scaffold; they are superseded for the main study by the SmolVLA/WISP amendment. Existing configuration files retain their actual legacy identities until a verified WISP integration is implemented. No existing frozen experiment, thresholds or result records have been changed.

## Off-the-shelf editor requirement — user clarification

The intended deliverable is one reusable Qwen editor checkpoint/adapter with a pinned runtime and repair interface. Freeze that same editor across new evaluation tasks: no per-task Qwen fine-tuning, self-patching, adapter selection, or persistent cross-task learning during final evaluation. Each task may receive fresh context, permitted observations, and its own robot-policy patches under the registered repair budget. The robot patch is task-specific; the deployed Qwen weights remain fixed.

Editor updates, including recursive self-edits, occur in an offline development stage before the release is sealed. A future updated release is evaluated as a new version. The current synthetic adapter is not a trained robotics release, and the SmolVLA-only pilot cannot establish general-purpose transfer.

Build training experience across distinct failure families, tasks and original checkpoint lineages. Evaluate the same frozen editor on unseen families/checkpoints, then on a policy family excluded from editor training. Keep within-family generalization and cross-policy transfer as separate reported results. With two benchmark families, an A-to-B transfer study must exclude B from editor training and tuning; a separate reverse-direction study uses its own lineage. A pooled multi-family release requires additional untouched test families. Do not select a different best adapter for each test task and call the result one off-the-shelf editor.

The release package should include the pinned Qwen base and adapter, tokenizer, fixed prompts and reviewer settings, supported patch schema and tensor/dtype constraints, environment integration contract, reproducible serving command, and measured competence/limitations. Reusable does not mean zero task context, zero robot rollouts, or universal architecture support. Claims of off-the-shelf readiness require actual held-out results under this frozen-weight protocol.

Prepared 2026-12-20. This document specifies the intended experiments. It does not certify that the implementation supports every condition below. Consult the implementation README and campaign preflight report for executable capabilities. The exact assets for both paper reproductions remain unresolved; see [benchmark audit](benchmark-audit.md).

## Staging amendment: SmolVLA first

The user prioritized SmolVLA for faster turnaround. The active initial campaign is `configs/smolvla-pilot.json`, explicitly marked `single_benchmark_pilot`. It runs the full base-editor → training → updated-editor sequence on SmolVLA alone; integration of BC and the π0.5 alternative is deferred. The two-paper objective and transfer claims below remain later milestones, not completion claims for this pilot.

Pilot budget: 3 independent editing seeds, at most 8 proposals per trial, 8 practice scenes, 16 selection scenes and 32 final scenes, each evaluated in target and preservation conditions. Worst-case charged episodes per trial are `2 × (1 + 8) × (8 + 16) + 4 × 32 = 560`. Keep the Qwen checkpoint, runtime reviewer, edit limits, promotion thresholds and minimum accepted training-data gate unchanged. Small samples impose coarse success-rate increments and do not establish statistically reliable improvement. If accepted training data are insufficient, collect additional **training** tasks; do not lower the evidence gate or use held-out tasks to force the loop through training.

The exact SmolVLA paper assets remain a prerequisite. Any alternative SmolVLA environment must have its own documented provenance and reimplementation label; the change in priority does not turn a cached generic checkpoint into a paper reproduction.

## Objective and bounded claims

Run an unmodified Qwen editing agent on two robotics policy families, update that same Qwen model using training-only repair experience, and repeat the comparison from identical original robot checkpoints. Robot policy repair remains gradient-free in the WSP conditions. Updating the Qwen editor itself may use supervised gradient training.

Primary hypothesis: the updated editor improves the probability of a useful, regression-constrained repair on unseen task/failure/checkpoint instances at a fixed experimental budget. Secondary hypotheses concern proposals needed, rollout efficiency, invalid edits, and transfer to a policy family excluded from editor training. A repaired robot checkpoint alone does not show improvement of the editor.

This is a candidate contribution, not an established novelty claim. Team-based repair, reviewers, memory, and reversible patches already appear in prior work. The proposed contribution is a controlled test of learned open-editor competence, reviewer-filtered training, and transfer after teacher removal. A broader dated literature review is required before claiming priority.

## Two required benchmark targets

| Target | Intended comparison | Current qualification |
|---|---|---|
| BC visual manipulation | Stranghöner et al. repair setting; original frontier editor versus Qwen | Exact modified environment, policy, prompts, and harness not verified available |
| SmolVLA grasping | Koterov et al. SO-101 repair setting; original frontier editor versus Qwen | Exact trained policy, miscalibrated scene, strategy library, and experiment bundle not verified available |

Use the source-specific observations, eligible tensors, and tool rules in each reproduction. Maintain two labels: `paper_reproduction` only when exact assets and material protocol details match, and `independent_reimplementation` otherwise. Matching a paper's headline success rate is neither sufficient nor required to establish faithful execution; provenance and protocol match matter. Discrepancies require investigation and reporting.

Do not substitute a generic SmolVLA checkpoint, a toy MLP, or unmodified upstream OCBench and count it as running these two papers. Synthetic adapters are infrastructure tests only. A reserve paper may replace a blocked target only with a documented study amendment preserving the requirement for two genuine robotics benchmarks.

## Agent roles and authority

| Agent/service | Responsibility | Prohibited change during a frozen experiment |
|---|---|---|
| Coordinator | Schedule jobs, reserve resources, enforce stage dependencies and budgets | Inventing success, bypassing failed gates |
| Integration worker | Install adapters, reproduce policy behavior, repair engineering failures | Relabeling a changed benchmark as an exact reproduction |
| Integration reviewer | Independently inspect assets, loading, action conventions, and baseline evidence | Approving based only on worker prose |
| Qwen editor | Inspect allowed evidence; propose a structured weight patch and predicted effect | Reading final-test assets; editing simulator, scoring, or policy architecture |
| Patch reviewer | Challenge evidence, check patch scope, request budgeted confirmation | Rewriting a weak Qwen patch invisibly; changing the acceptance threshold |
| Deterministic evaluator | Apply patches to copies, run paired episodes, calculate metrics | Asking an LLM to decide numerical success |
| Trainer | Construct training-only examples, train Qwen, export versioned checkpoints | Consuming validation/test repair labels as training examples |
| Data/release reviewer | Check split provenance, artifact integrity, and whether claims match runs | Treating mock outputs or literature numbers as measured results |

Review is a separate context and recorded verdict, not a promise of independent statistical evidence. For the main comparison, keep the reviewer model, prompt, allowed evidence, and budget identical across base and updated Qwen. Use a frozen Qwen reviewer or deterministic checks for the teacher-free condition. If a frontier reviewer remains active, label the condition teacher-assisted and report its cost.

Issue repair loop: worker emits failure record → reviewer classifies infrastructure error versus scientific failure → worker makes a bounded fix → tests and reviewer recheck → resume from a validated artifact. Cap repair attempts and stop with actionable blockers. Infrastructure repair must not silently retune prompts, change task seeds, adjust metrics, extend budgets, or improve the candidate patch after seeing evaluation outcomes. Such changes create a new campaign version and invalidate dependent comparison runs. A failed repair hypothesis is a valid result, not an infrastructure issue to hide.

## Split isolation at two levels

Partition by the complete repair-instance identity: policy-training lineage, task/failure family, shift setting, and checkpoint. Do not randomly split messages or episodes from the same repair trajectory between editor training and evaluation. Store immutable split manifests before teacher collection.

1. **Editor-training tasks:** teacher collection, Qwen self-generated attempts, reviewer labels, and supervised training examples may come only from this set. Deduplicate exact/near-identical trajectories and keep related checkpoints in one partition.
2. **Editor-validation tasks:** use to select editor checkpoints, prompts, training hyperparameters, and budgets. No examples from this set enter training. Repeated use creates selection bias, so limit model selection and document every candidate considered.
3. **Locked final-test tasks:** sealed until editor versions, prompts, thresholds, random controls, and analysis are frozen. Neither training nor method development may use results. Once inspected, they cannot remain a reusable hidden development benchmark.

Within each repair instance, divide scenes independently:

- `practice`: the editor sees rollouts, activations, and results and may adapt its patches.
- `selection`: the harness/reviewer may use these to choose a final robot patch. Any feedback, including accept/reject, makes this an adaptive selection set; it is not the final test.
- `final`: evaluate only the chosen patch and its frozen baseline after selection. Results are not fed back to editing or training.
- `retention`: nominal and previously successful conditions for regression checks, with practice/selection/final subpartitions matching the same isolation rules.

An editor must receive allowed practice evidence even on a final-test repair task. That is the task it is solving; the hidden component is its final evaluation scenes. Keep policy checkpoints and permitted practice evidence accessible while restricting evaluator-only files with separate process/container permissions. A Python flag alone is not an access boundary. The model receives no unrestricted filesystem or shell access to hidden assets.

Use the same paired final scenes and stochastic-policy noise seeds for all methods where technically possible. Scene seeds, editor sampling seeds, policy-training seeds, and training-run seeds are distinct manifest fields. Avoid exposing final seed values through logs sent to the editor. Existing published repairs are potential contamination: reserve new shift settings and checkpoints for the stronger generalization claim.

## Sequential campaign

**Stage 0 — audit and register.** Resolve every required asset and license, pin repository revisions and model identifiers, record allowed tensors and tool rules, define budgets and outcomes, freeze task/scene split manifests. A missing exact asset blocks reproduction; a documented reimplementation can proceed under its own label.

**Stage 1 — validate each simulator/policy adapter.** Verify model loading, observation order, action normalization, inference mode, reset behavior, success checker, and deterministic replay. Evaluate the original robot policy in nominal and shifted conditions. Retain videos and per-episode outcomes. Test patch identity, rejection of invalid/nonfinite/out-of-bounds values, baseline immutability, and rollback. Ensure patching changes the weights actually used by inference.

**Stage 2 — unmodified-Qwen pilot on both targets.** Use five independent editing seeds per configured task/method as a practical pilot default. Run baseline controls concurrently within the same total resource allocation. The pilot establishes feasibility and estimates variability; it is not a confirmatory novelty result. Preserve the original editor checkpoint and freeze a campaign version before teacher training.

**Stage 3 — collect training-only experience.** On separate training tasks, collect teacher and Qwen inspection/action/patch/outcome trajectories. Store concise externally expressed hypotheses, predicted behavioral effects, tool inputs/outputs, patch provenance, and deterministic evidence. Do not request or train on private reasoning traces. Include failed attempts and explicit abstention/no-edit examples; distinguish technical failures from valid unsuccessful experiments.

**Stage 4 — update Qwen.** Train a supervised adapter or full editor checkpoint, starting from the exact baseline Qwen revision. Record tokenizer/chat template, visual-input processing if applicable, precision, optimizer, seed, data hashes, and checkpoints. Mask non-target tokens appropriately. Do not train the model to output rejected patches as if they were preferred actions: represent failures as feedback followed by a verified correction or an abstention target. Select the editor version using editor-validation tasks only. Export and reload it into the inference runtime; verify that the intended adapter is active.

**Stage 5 — repeat both benchmarks.** Base and updated Qwen each start every repair attempt from the same unedited robot checkpoint, with fresh agent memory and identical evidence, tools, reviewer, and budgets. Re-evaluate base Qwen if implementation changes could affect comparability. Teacher assistance is removed in the primary updated-Qwen condition. Do not compare a fresh baseline attempt with an updated agent continuing an already repaired policy.

**Stage 6 — confirmatory study.** Freeze the study, then run at least ten independent editing seeds per task/method as a configurable minimum starting point. Select the actual number using pilot variance, a meaningful effect size, and available resources; ten is not a guarantee of power. Final evaluation is run once per frozen selected patch. Report all seeds and failed runs according to a predefined missing-run rule.

**Stage 7 — transfer and ablations.** Train on BC training tasks only and evaluate on SmolVLA held-out tasks, then reverse the direction in a separately trained condition. Keep the target family absent from editor training. Architecture adapters may expose tensor metadata and operations, but not encode the known successful repair. Training on both families demonstrates multitask specialization, not held-out-architecture transfer.

## Required conditions and comparisons

| Condition | Purpose |
|---|---|
| Original robot policy | Measures the actual failure baseline |
| No-op patch | Checks pipeline identity and evaluator noise |
| Random edits/search | Tests whether improvement is explained by generic parameter perturbation and selection |
| Simple output correction | Tests whether a calibrated affine offset/gain or small residual correction suffices |
| Gradient repair baseline | Full/LoRA fine-tuning where appropriate; report demonstrations and expert labels separately |
| Original/reference frontier editor | Reproduces the paper's model if available; otherwise explicitly a replacement-reference condition |
| Unmodified Qwen | Main before-training baseline |
| Updated Qwen, teacher removed | Main after-training condition |
| Updated Qwen plus frontier reviewer | Optional assisted condition; not evidence of independence |

Random controls must match eligible modules, perturbation scale/sparsity, candidate count, and rollout selection budget; an unstructured global-noise baseline alone is weak. Include matched sign reversals or localized ablations for explanatory claims where meaningful. Output corrections are labeled non-WSP controls because their implementation differs. Fine-tuning may need labels unavailable to WSP; report this extra information instead of asserting perfectly identical data access.

Training ablations: same base Qwen and same training token budget with (a) all eligible successful trajectories, (b) reviewer-filtered successful trajectories, and (c) reviewer-filtered successes plus explicit failure/recovery examples. Control teacher source and task mix; add a random-filter/data-volume control when reviewer filtering reduces the dataset. If data are insufficient, mark the ablation unrun rather than reusing evaluation tasks.

## Acceptance, statistics, and accounting

Predeclare patch acceptance thresholds on selection scenes: minimum target improvement, maximum retention regression, valid edit limits, and optional task-specific constraints. Example planning values are +5 percentage points target success and no more than 2 percentage points nominal regression, but these require sufficient episodes and task-specific justification; they are not universal defaults. At small sample sizes, deterministic threshold checks are operational filters, not reliable statistical conclusions.

Primary reporting: target success difference and retention difference per independent repair run; probability that a run produces a qualifying final patch; proposals/rollouts to qualifying repair; invalid-patch fraction; changed-parameter count including zeroing; edit norm; API tokens/cost; GPU/CPU time; human interventions. Report task-stratified results and confidence intervals. Separate uncertainty from scene sampling from variability across editor runs. Use paired scene outcomes and a cluster/hierarchical bootstrap or other prespecified analysis that respects task/run clustering; do not pool all episodes as independent editor trials. Correct or clearly label exploratory multiple comparisons.

Count every builder, reviewer, rejected proposal, rollout, selection evaluation, and retry. A patch reviewer requesting a simulator check consumes the same shared rollout budget. Match information and episode budgets for the primary comparison; separately plot performance against tokens, elapsed time, and cost. Equal rollouts do not imply equal compute.

## Operational plan for two RTX 5090 GPUs

Treat the two requested GPUs as two separate resources; their memory is not automatically pooled. Preflight confirms actual devices, free memory, drivers, rendering, available disk, and model-loading footprints. Select Qwen size/precision from measured fit and tool competence rather than assuming the smallest model is adequate. Preserve model and precision across before/after inference comparisons.

Initial scheduling: GPU 0 serves the editor; GPU 1 serves the robot policy/simulator when supported. Run one pilot job first and measure throughput/peak memory. Serialize reviewer requests on the editor server or provision a separately budgeted reviewer; do not silently oversubscribe memory. During Qwen training, pause rollout workers; use one GPU or a verified distributed recipe after measuring fit. Resume evaluation only after export/reload validation. Simulator CPU/RAM/rendering needs may dominate and must also be measured.

Use separate environments for simulator, policy runtime, and editor training when dependencies conflict. Configure maximum turns, proposals, episodes, wall time, tokens, repair retries, and disk retention before unattended execution. Remote paid API calls and new infrastructure provisioning require an explicit configured budget; local infrastructure tests do not imply permission to spend without limit.

## Completion gates versus scientific conclusions

| Gate | Required evidence | What it does not establish |
|---|---|---|
| Infrastructure smoke | Tests, example schemas, mock orchestration complete | Robotics results or a paper reproduction |
| Benchmark ready | Provenance, real checkpoint/environment, replay and original-policy episodes | That Qwen can repair it |
| Two baseline runs complete | Real Qwen trials on both targets, controls, per-run artifacts | A reliably positive effect |
| Qwen update complete | Training-only dataset, trained/reloaded editor artifact | Improved editing ability |
| Re-run complete | Both editor versions, same originals, identical protocol | Statistical significance or novelty |
| Research claim supported | Held-out results, uncertainty, controls, ablations, and scoped literature review | General-purpose self-improvement |

The unattended system must stop on missing assets, unavailable endpoints, exhausted budgets, or failed integrity checks and emit a blocker report. It must never manufacture benchmark outputs to complete the graph. Scientific failure, no improvement, or worse performance still counts as a completed experiment when honestly measured and reported.
