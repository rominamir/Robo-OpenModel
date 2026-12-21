**Latest update** — [Fresh ALTER simulator runs and direct-Qwen intervention](alter-practice-execution.md). The 21 fresh practice outcomes supersede earlier setup-only status for this restricted pilot. The full seven-tool study is still open.

# Directly editing Qwen into a reusable robotics weight programmer

Current main study, 2026-12-20. User clarification makes **direct, non-gradient modification of Qwen's own pretrained weights** the primary intervention. Conventional SFT, LoRA training and preference training are comparators, not substitutes. This document supersedes the earlier training-first method as the main direction. The paired-data and LoRA infrastructure remains useful for those comparisons.

## Objective and novelty boundary

Test whether direct parameter edits improve Qwen's ability to write or repair robot policies, and measure the remaining gap to an OpenAI Astra reference under matched deployment tools and budgets. Freeze one edited Qwen release across new evaluation tasks; robot-policy edits remain task-specific.

The two levels are: an outer editor proposes a change to Qwen; the changed Qwen is then evaluated as an inner editor of robot policies. The outer objective is downstream robot performance after Qwen's edits, not Qwen's mathematics score or the quality of its explanation.

Direct Qwen editing already exists in *Sparks of Weight-Space Programming*, and *Self-WSP* evaluates Qwen self-edits on mathematics. Neither establishes the proposed downstream robotics-editor capability in the inspected material. This is a plausible, narrowly scoped research gap, not a verified first or a guaranteed novel result. Search and attribution must be updated before publication. [Sparks](https://rikiyat.github.io/blog/weight-space-programming/), [Self-WSP](https://arxiv.org/html/2611.28833v1).

The candidate claim is: **direct weight edits to an open editor improve its held-out robotics weight-programming performance and reduce its gap to a fixed frontier reference, without per-task editor training.** Whether the claim is true remains unmeasured.

## Roles of OpenAI Astra and Qwen

1. **Astra as offline outer proposer:** a fixed, identified Astra model inspects permitted Qwen tensor information and development failures, and proposes bounded Qwen patches. This is a declared closed-model-assisted development condition, not fully open-source discovery.
2. **Astra as robotics reference:** a fresh independent instance directly performs each robot-policy editing/synthesis task with the same benchmark-native tools, observations and evaluation budgets available to Qwen. It does not receive our Qwen-development transcripts or other methods' final results.
3. **Unmodified Qwen:** the pinned original Qwen checkpoint performs the same robotics job.
4. **Directly edited Qwen:** the selected modified checkpoint performs the same job, with Astra absent from its deployed worker/reviewer loop.

Astra's two roles must have separate contexts, logs and cost accounting. A better Astra-assisted Qwen development process does not establish that Qwen can improve itself. A fixed open outer proposer or recursive self-proposer can be later ablations. The first design fixes the outer proposer to isolate the effect of changing Qwen from changes in proposal quality over generations.

The target base remains `Qwen/Qwen3.5-9B`, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`. A no-training direct arm starts from that pretrained base, not the prior synthetic LoRA adapter or a hidden SFT warm start.

"Astra" is a reference label until a real backend, exact model/snapshot, request schema, authentication route and budgets are verified. Do not invent an API identifier or use the current coding assistant's model name as proof of a reproducible research endpoint. The author-reported WISP Astra model and an accessible alternative must be distinguished if they differ.

## Benchmark fidelity

**SmolVLA / Patch, Don't Retrain first:** repair the trained SO-101 policy with its architecture fixed. Implement the paper's inspection/editing tools and retention checks, or explicitly label a common-interface reimplementation. Its original Claude editor is a separate optional reference, not identical to our Astra condition. Exact author assets remain blocked locally. [Paper](https://arxiv.org/html/2612.10458v1).

**WISP second:** support network construction and architecture revision, visual recordings, sensor traces and the permitted numerical sandbox. The inner editor receives no explicit success/reward label and returns the last policy when it stops or exhausts its budget. Do not introduce best-score reranking or the repair runner's scalar-feedback promotion rule. Astra/base-Qwen/edited-Qwen use the same native loop. [Paper](https://arxiv.org/html/2612.29333v1).

These are two native interfaces around one editor checkpoint, not one artificial tool restriction imposed on both papers. A text-only, fixed-tensor JSON repair prototype cannot support a faithful WISP claim. All changes to prompts, tools, modalities, reviewer roles, budgets and stopping rules must be declared.

## Direct Qwen patch lifecycle

1. Pin the original checkpoint file manifest, architecture configuration, tokenizer, runtime settings and eligible tensor list. Keep the original immutable.
2. Collect failures on permitted development tasks. Give the outer proposer only permitted task observations and Qwen diagnostics. It cannot read locked final tasks, modify scoring or change the model architecture.
3. Produce a bounded numerical patch against the exact current-parent manifest. Initially restrict edits to explicit pretrained language-MLP tensors; the actual allowlist and numerical limits must be selected and frozen before research runs.
4. Apply the patch to a distinct full-model checkpoint directory, preserving tensor dtype, index mappings, metadata and all unmodified model/configuration files. Handle multiple safetensors shards explicitly. Do not silently cast the baseline or substitute a trained LoRA factor edit.
5. Check finite stored values, actual changed-parameter count, maximum absolute delta and L2 delta, both relative to the parent and cumulatively relative to the untouched Qwen base. Dtype rounding counts: a proposed change that vanishes in BF16 is not an effective edit.
6. Reload the candidate in isolation and verify the exact served checkpoint identity. A patched file that inference never loads is not a tested intervention.
7. Evaluate candidate, parent and immutable Qwen anchor as robot-weight editors on matched, fresh development cases. Each inner repair starts from the same original robot checkpoint; each WISP synthesis starts from the same permitted initial task information.
8. A fixed external evaluator accepts or rejects the Qwen candidate under preregistered target/retention/validity criteria and charged budgets. A textual reviewer verdict cannot overrule measurements. Record rejection and preserve the parent when the gate fails.
9. After the bounded candidate search, freeze the selected checkpoint, serving recipe and editor settings. Run final paired Astra/base/edited comparisons once under the sealed protocol.

No gradient optimizer updates Qwen in the direct arm. An external model may propose the edits; that does not make the result recursive self-editing. A later recursive arm requires the modified Qwen to author subsequent changes to itself and must be compared with a frozen proposer.

## Evaluation split and transfer

Group complete failure families, robot checkpoint lineages and related trajectories before making development and final splits. Candidate search receives development feedback only. Register fresh cohorts and the number of candidates before evaluating; repeatedly selecting on a small reused cohort risks overfitting.

For within-family generalization, evaluate on disjoint SmolVLA tasks/checkpoints. For the stronger **repair-to-synthesis transfer** claim, all outer Qwen-edit selection and tuning must use source-family evidence only, with WISP outcomes excluded. Tools may be integrated against a frozen public contract, but target-task performance cannot tune the editor or prompt under a zero-target-tuning claim.

A pooled development condition using both families can be useful, but its result is held-out-instance generalization, not transfer to an unseen policy family. Do not choose a different Qwen checkpoint per final task and describe it as one off-the-shelf editor.

The outer evaluator may score development robot outcomes. That does not grant the inner WISP agent explicit reward labels; preserve its native feedback boundary. The trusted evaluator, its files and hidden scenes remain outside model write access.

## Required comparisons and attribution

Primary final comparisons use **Astra, base Qwen and directly edited Qwen**. Keep the actual repair/synthesis tool interface and deployment rollout budget fixed across these methods. Preserve the reviewer configuration across model-comparison arms where the benchmark has reviewers; use a frozen open reviewer for the main Qwen deployment condition. A paper-native full multi-agent reproduction with different models is reported separately.

Controls:

- Random Qwen parameter edits, matched for eligible tensors, sparsity, stored magnitude and outer selection budget. Random robot edits are a different control.
- Conventional Qwen SFT/LoRA specialization with declared data and compute budgets, to test whether direct editing adds value beyond ordinary adaptation.
- No-op and reverted Qwen patches, to check loading and whether the measured effect follows the edit.
- Fixed prompts/parser/tool validation across base and edited Qwen. Report valid-program rate and success conditional on validity, so a formatting fix is not mislabeled as stronger weight reasoning.
- Unchanged robot, simple output correction and gradient-based robot repair where applicable. State extra labels/demonstrations those methods receive.

Report all candidate attempts, failures and seeds, not only the selected best run. Distinguish discovery cost from deployment cost. An edit that improves the chosen task but loses other capabilities must report the tradeoff and any preregistered retention failure.

## Measuring distance to Astra

Let `S_A`, `S_B` and `S_E` be success rates for Astra, base Qwen and edited Qwen on the same registered evaluation task set and weights.

- Base gap in percentage points: `100 * (S_A - S_B)`.
- Edited gap in percentage points: `100 * (S_A - S_E)`.
- Improvement over base in percentage points: `100 * (S_E - S_B)`.
- Fraction of the Astra gap closed: `(S_E - S_B) / (S_A - S_B)`, **only when the base Astra gap is positive**. If zero/negative, report absolute differences instead. Do not clip negative or greater-than-one estimates; report uncertainty and avoid unstable ratios near zero.

Compute paired task/seed differences and task-aware uncertainty. Do not treat dependent episodes as independent editor trials or average incomparable paper headline scores. Report each benchmark separately before any preregistered aggregate. Include preservation, violations, program validity, robot episodes, inference tokens, wall time and monetary cost. No noninferiority or "matches Astra" claim without a prespecified margin and sufficient evaluation precision.

## Worker/reviewer execution structure

- Asset/integration worker plus independent reviewer: verify source/license, native tools, modalities, reset behavior and unchanged-policy episodes.
- Qwen patch worker plus independent integrity reviewer: validate immutable artifacts, shard/index preservation and step/cumulative limits.
- Runtime outer proposer: produces Qwen patches only; cannot change the evaluation question.
- Nested evaluation worker plus measurement reviewer: load exact candidates, run budgeted development trials, check coverage, fresh tasks and matched contexts.
- Release worker plus held-out reviewer: freeze editor/protocol, run final Astra/base/edited trials and assemble complete paired reporting.
- Engineering supervisor: bounded pre-final repairs, test/review/restart on code changes; no silent repairs or retuning after the final lock.

Coding agents building the harness are not measured runtime Astra/Qwen subjects. Their conclusions are not benchmark scores. Multiple agents improve implementation review but do not create statistical independence.

## Readiness and current limits

The new study manifest and plan/doctor command are separate from legacy SFT campaigns. Unset asset identities, model/backend evidence, budgets, task cohorts and adapters must remain explicit blockers. Native benchmark integration, candidate serving and the nested execution loop must be verified before an unattended scientific run can start.

The pretrained-checkpoint patch module is a standalone primitive, tested on tiny synthetic checkpoints. It does not choose useful Qwen edits or establish model quality. The older `editor_generations` module manages LoRA adapters and must not be presented as a registry for full-model checkpoints without further integration.

No paid API generation calls should begin until the exact accessible route and a registered spend/request budget are in place. Credential values never belong in manifests or logs. A local coding subscription and a metered API key are different execution routes; verify rather than assume equivalence.

Current benchmark availability still blocks real paper runs. WISP's official project page labels code as forthcoming as of the latest inspection; that status can change and must be rechecked. No paper assets are to be invented or replaced silently. [Official WISP project](https://um-arm-lab.github.io/wisp/).


## Local setup and evidence map

Project: `/home/rmir/Projects/OpenModels-robotics`, already on the accessible server. Two RTX 5090 GPUs provide approximately 32 GB each; recorded RAM is 251 GiB. The cached Qwen3.5-9B revision is pinned above. Model inference, robot simulation and checkpoint evaluation need an explicit memory/serialization schedule; the two GPU memories are not one pool.

Recorded environments: core `.venv` Python 3.11, NumPy 2.4.6 and safetensors 0.8.0; `.venv-train` Python 3.12, PyTorch 2.14.0, Transformers 5.22.2, PEFT 0.22.0 and Accelerate 1.16.0; existing `/home/rmir/.venvs/vllm` vLLM 0.34.0. These are project records, not claims about latest packages. Do not modify other projects' environments.

A single bounded subscription probe requested `gpt-6.3-astra` and received valid JSON successfully. Its receipt is `artifacts/astra-access-probe-001/receipt.json`. This confirms one successful access request, not native robotics integration, complete tool isolation, a pinned immutable provider snapshot, or benchmark performance. No metered OpenAI API key was used.

The earlier synthetic Qwen LoRA update and continuation demonstrate control-method infrastructure only; they are not the primary direct-weight intervention and are not robotics-trained releases. Live synthetic repair attempts produced no accepted repairs. Cached SmolVLA-LIBERO passed CPU loading/normalization and BF16 identity-copy checks, but is not the SO-101 paper asset. Exact study results remain unmeasured.

Current implementation and records:

- `wsp/model_patches.py`, `docs/direct-model-patches.md`: full pretrained checkpoint patch primitive and integrity contract.
- `wsp/direct_study.py`, `configs/direct-qwen-study.json`, `docs/direct-study-operations.md`: study plan/readiness and Astra-gap definitions; no unattended research executor yet.
- `docs/astra-reference-readiness.md`: actual model/backend access audit and outstanding interface requirements.
- `docs/novelty-audit-2026-12-20.md`: scoped prior-art review, attribution and uncertainty.
- `docs/adapter-contract.md`, `docs/smolvla-readiness.md`: current repair adapter contract and asset compatibility evidence; WISP needs a different native loop.
- `wsp/agents.py`, `wsp/runner.py`: current structured repair worker/reviewer components; not native WISP.
- `wsp/training.py`, `docs/training.md`: conventional LoRA comparator and parent continuation.
- `wsp/paired_edits.py`, `docs/paired-edits.md`: standalone standard preference-comparator data contract; not direct Qwen editing.
- `wsp/editor_generations.py`, `docs/editor-generations.md`: legacy LoRA-only generation registry; not full-model checkpoint orchestration.
- `wsp/supervisor.py`: bounded engineering worker/reviewer supervisor for the existing campaign path.
- `docs/validation-report.md`, `docs/review-log.md`: tested behavior and independent review findings.

The previous training-focused page is preserved as `docs/project-setup-and-methodology-training-design-archive.md`. That archive is historical and does not override the present direct-edit objective. No Page auto-update or future experiment schedule is implied by this record.

## Latest setup validation — 20 December 2026

All 172 tests passed in `.venv-train` (no skips), including 15 pretrained-checkpoint patch tests and 13 direct-study tests. Independent reviewers reran both focused suites. The original Qwen checkpoint manifest verifies 16 files and 775 tensors. No real Qwen weights were modified by these setup checks.

The saved plan and doctor report are in `artifacts/direct-study-readiness-001/`. Doctor exits 2 with `execution_ready: false`, 29 configuration/integration issues and two executor integration blockers. Required work includes native paper assets/adapters, candidate serving, nested evaluation, task cohorts, edit limits and enforceable trial budgets. Worker/reviewer roles are specified; an unattended robotics campaign is not running. No Astra performance gap has been measured.

## Executed setup follow-up — 20 December 2026

Setup execution with workers and independent review completed: all 190 tests passed (no skips), a real Qwen copy with exactly one controlled BF16 scalar edit loaded successfully, and both original/candidate GPU forward checks passed. Original files remained separate. The analysis CLI passed an explicitly synthetic check. These are infrastructure results, not an improved robotics editor.

The paired analyzer now enforces matched three-arm evidence and reports benchmark/condition-specific gaps with task-group uncertainty. Scientific execution remains blocked by native assets, integration, nested execution and registrations; no robot episodes ran and the Astra gap is unmeasured. See [complete execution report](setup-execution-report.md) for artifacts, review findings and remaining work. This updates the earlier 172-test setup snapshot.

## ALTER baseline setup and released-results reproduction — 20 December 2026

ALTER is now registered separately in `configs/alter-baseline.json`; its official repository and release are pinned. All 202 project tests and 12 upstream CPU tests passed. Seven published conditions (4,200 historical episode records) were reanalyzed with the native 10,000-draw paired cluster bootstrap, preserving original records and separately reporting strict-success sensitivity. An independent reviewer verified pairing/hashes and reran both analyses with identical output.

For the selected seed-1000 ALTER-R condition versus its starting robot LoRA, the author-native retention difference is +56.25 percentage points (95% interval [49.00, 63.25]); new-task success difference is -1.67 points ([-9.33, 6.00]). This is secondary analysis of the authors' data, not a new experiment or evidence of equivalence. It is not a Qwen result, a full frontier reproduction or evidence of cross-family transfer.

The actual readiness audit verifies source and recorded setup evidence but retains 20 missing registration/asset/integration checks and explicitly blocks fresh sessions. Native pi0.5 assets, runtime/harness components, isolation, new-session registration and direct-Qwen development integration remain necessary. No fresh robot episodes or editor sessions ran.

See [reproduction report](alter-reproduction.md), [baseline protocol](alter-baseline-protocol.md), [independent review](alter-review.md), and [setup receipt](../artifacts/alter-setup-validation-001/receipt.json).
