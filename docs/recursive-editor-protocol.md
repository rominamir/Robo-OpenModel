# Recursive Qwen editor improvement: three distinct experiments

**Scope amendment, 2026-12-20:** direct Qwen self-patching is a secondary experiment. The main user-approved deliverable is a reusable open editor updated offline through training and frozen across new tasks. See [reusable-editor-method.md](reusable-editor-method.md). The registry and direct-patch infrastructure below remain available for later ablations; they are not prerequisites for the first SmolVLA base-versus-trained comparison.

Prepared 2026-12-20. SmolVLA remains the first robot-policy target. This document specifies the recursive experiment; it does not claim that a recursive campaign, a real SmolVLA repair, or improved Qwen editing competence has been demonstrated.

## What is actually being updated?

| Mechanism | Object changed | How it changes | Appropriate claim |
|---|---|---|---|
| Robot-policy WSP | SmolVLA policy tensors | Qwen proposes direct bounded numerical patches | Iterative robot repair |
| Cumulative editor training | Qwen's LoRA parameters | An optimizer learns from independently verified repair actions | Iterative training of an editing agent |
| Direct editor self-editing | Qwen's own inference parameters, initially its LoRA tensors | Current Qwen proposes a numerical patch to a copy of its own adapter; no optimizer in this arm | Direct parameter self-editing, if the edited instance becomes the next proposer |

Calling supervised LoRA training “recursive weight-space self-editing” would conflate mechanisms. A trained Qwen that creates better *new* robot repairs demonstrates improved editing ability. A better robot checkpoint, lower training loss, more valid JSON, or improved math score alone does not.

The relevant precedent, [Self-WSP](https://arxiv.org/html/2611.28833v1), lets a small Qwen model propose edits to its own weights. It finds that random search can be competitive, explanations can be unreliable, and typical continued runs can stall. It also compares against a frozen editor. Those observations motivate controls here; they do not establish recursive improvement in robotics.

## Versioned starting points

- **Q0:** immutable original Qwen base revision, tokenizer, prompt and inference settings. Keep it as an evaluation anchor and the fixed runtime reviewer.
- **Q1:** an optional initial editor adapter trained only on verified *real training-task* repair actions. Verify its base identity, weights, tokenizer and actual served adapter path. The existing one-step synthetic adapter is an infrastructure fixture and cannot be Q1 for this study.
- **Qn candidate:** a separately stored adapter derived from the current promoted Qn. Record parent hashes, mechanism, data/patch hashes, effective weight change, evaluation artifacts, decision and consumed budgets. Rejection preserves Qn; promotion changes the current pointer only after all gates pass.

All comparison arms must start from the same Q1 when studying post-bootstrap self-improvement. A neutral zero-output LoRA adapter could be a separate no-bootstrap arm, with a fixed seeded initialization, but it is not equivalent to starting from a learned adapter. Do not mix these starting points in one before/after comparison.

## Arm A: cumulative training, the first operational loop

1. Qn attempts repairs on training tasks, starting every attempt from its original SmolVLA checkpoint with fresh agent memory.
2. The fixed reviewer and deterministic rollout gates admit evidence-bound actions. Retain failures as audit evidence; supervise a failure only through a separately verified correction or abstention.
3. Construct a deduplicated training set from new accepted actions and a preregistered replay sample of earlier accepted actions. Preserve provenance and keep entire related failure/checkpoint families in the same partition. Use equal data/token budgets for comparisons.
4. Continue training **the existing adapter** to create a candidate. Do not silently initialize another adapter or stack a new adapter each round. Keep the base frozen, pin optimizer/hyperparameters, and record whether optimizer state is restarted or resumed. Restarting optimizer state is permissible if declared and consistent across arms; it is not the same as fully resuming a training job.
5. Reload and independently assess the candidate's ability to repair fresh development tasks. Promote or retain the parent according to the fixed gate.
6. If promoted, the candidate becomes the next experience-generating editor. Repeat within the outer-round budget. Do not force training when the evidence gate yields too few records.

This is a practical self-training experiment with an external evaluator. It is not direct self-patching.

## Arm B: direct edits to Qwen's own weights

Begin with the learned Q1 adapter and restrict the first experiment to a documented whitelist of its language-MLP **LoRA B matrices**, keeping LoRA A, the base weights, rank, scale, tokenizer and all non-weight files fixed. This limits the search and avoids changing both factors' parameterization at once. Verify actual stored dtype; use the existing FP32-compatible safetensors route only when the artifact is genuinely supported. Never silently cast the pretrained base.

For each outer round:

1. **Inspect:** Qn receives a bounded catalog of its permitted adapter tensors plus training/development evidence of its robot-editing failures. It sees neither final-test tasks nor success patches from those tasks.
2. **Propose:** Qn outputs one structured numerical self-patch and a concise testable hypothesis, such as reducing a measured failure to honor the patch protocol. No arbitrary code or edits to prompts, acceptance rules, rewards, environment files, reviewer weights or dataset partitions are permitted.
3. **Apply offline:** the harness applies the patch to a new adapter directory. Check syntax, finite values, exact parent identity, whitelist, dtype, cumulative changed-parameter and magnitude limits, and preserved adapter configuration.
4. **Measure the effective change:** for each LoRA layer, check `ΔW = scale × (B_candidate − B_parent) × A` as well as raw adapter changes. Small raw A/B edits need not mean small effective model edits; LoRA factor scaling makes raw norms insufficient. Maintain cumulative effective-change limits against the arm's initial Q1 as well as the immediate parent.
5. **Reload:** serve the candidate separately and verify the loaded adapter identity. Protocol checks can reject an unusable candidate cheaply, but cannot establish that it is a better editor.
6. **Evaluate as an editor:** candidate and parent each attempt fresh SmolVLA repair instances from identical original robot checkpoints, with the same frozen reviewer, observations, repair tools, proposal/rollout budgets and paired seeds. Compare the resulting robot-policy outcomes and retained behavior.
7. **Promote or reject:** an independent deterministic gate commits the candidate or leaves the parent current. The proposing Qn never certifies its own success. If promoted, the edited Qn+1 itself proposes the next self-patch; this is the recursive part.

This tests direct adapter self-editing, not full-base self-editing. Any later full-Qwen experiment needs separate tensor/dtype/sharding support and a new registered scope. More generations or improved selected scores alone do not prove that Qwen learned to make better self-edits.

## Essential controls

| Control | What it isolates |
|---|---|
| Frozen Q1 across rounds, no update | Change caused by different tasks, simulator noise or repeated evaluation |
| Continued LoRA training (Arm A) | Whether direct self-patching adds value beyond ordinary editor training |
| Frozen Q1 proposer edits candidate adapters | Whether allowing the proposer itself to change helps, rather than merely searching for better adapters |
| Random direct adapter edits | Search/selection effects, matched by eligible tensors, sparsity, effective change magnitude and candidate/evaluation budgets |
| No-op and reverted self-patches | Loading identity, evaluation noise and whether the claimed effect follows the patch |

Use separate generation lineages for each arm. Do not treat a random perturbation of SmolVLA as the random control for perturbing Qwen; these alter different objects. Keep the runtime reviewer frozen in every arm, including after editor promotion. Use training seeds as a separate source of variation from editor inference and simulator seeds.

## Promotion, leakage and rollback

Preregister the repair-quality metric, required improvement, allowed preservation regression, protocol-validity floor, dataset eligibility and full budget. The principal score is the rate or magnitude of **qualifying fresh robot repairs**, with retention and failure rates reported separately. An LLM opinion is not the acceptance score.

For each round, allocate fresh development repair families and scenes before candidate evaluation. Once an accept/reject result can influence later proposals, that batch is adaptive development data, even if the numerical scores are hidden. Consume the batch after its registered use; repeating it indefinitely is not a hidden validation scheme. Candidate and parent are paired on that batch; task difficulty differences across batches mean round scores should not be naively compared as a single learning curve.

Keep a separate sealed final task bank for a once-only comparison after all generations, variants and stopping rules are frozen. Final evaluation must include Q0/Q1 and all preregistered selected endpoints; it is not feedback for another round. Evaluate the previous best on retention tasks as well as the candidate so cumulative drift is visible. Runtime source, reviewer identity, tensor scopes, prompts and metric thresholds are immutable within a lineage.

The registry's authoritative transition is `registered candidate → independently evaluated → promoted/rejected`. Store the exact evidence IDs and hashes. A rejection or failed integrity check must not advance the generation pointer. Never overwrite the original, the current best, rejected candidates or their results. Rollback restores a previously verified adapter reference, not a manually reconstructed mixture of weights.

Small pilot thresholds are operational filters, not proof of significance. Use paired outcomes and analysis respecting editing-run/task clustering for scientific conclusions. Report every proposal, rejection and invalid generation, not only selected winners. A candidate may have no measurable improvement; retaining the parent is a valid outcome.

## First budget and compute schedule

The initial registry permits **at most three candidate attempts in total**, consuming a fresh cohort and a round even on rejection. A later expanded study could preregister up to three promoted generations with at most two candidates per generation, but that six-attempt design is not supported by the initial registry and requires a new protocol. Keep the current inner SmolVLA pilot limits fixed: three editing seeds and at most eight robot-policy proposals per trial, with all baseline/selection/final episode charges included. These are upper bounds, not an instruction to spend them before the SmolVLA baseline is ready.

The two loops multiply cost. For example, evaluating candidate and parent over one repair task with three editor seeds can cost up to `2 × 3 × 560 = 3,360` episodes under the current trial cap; two candidates across three generations can therefore reach 20,160 episodes **before** extra reference, multi-task or final-study runs. Batch-screening for protocol validity may reject candidates early, but all measured rollouts must count. Expand only from measured throughput and variance, not the small number of Qwen parameters being edited.

Serialize Qwen training/self-patch loading and SmolVLA evaluation as needed. Keep the base/reviewer on GPU 0 and use GPU 1 for the candidate or robot runtime only after measuring their combined footprint. Two 32 GB cards are not one 64 GB allocation. Do not promise speedups from the compact adapter without measuring loading and rollout cost.

## Implementation status and next gates

Already exercised: direct robot-tensor patch infrastructure; Qwen worker/reviewer calls; one-step synthetic LoRA training; exact adapter serving and replay; deterministic acceptance and dataset checks. None establishes real SmolVLA repair competence.

The current work adds cumulative-parent training and [an evidence-bound editor-generation registry](editor-generations.md). Synthetic registry tests cover parent lineage, promotion/rejection, strict validation evidence, frozen-A direct edits, replay verification, and parent-relative plus cumulative effective LoRA-change limits. A registry alone does not execute the nested evaluation loop. Direct-Qwen patch proposal prompts, frozen-proposer/random control generation, actual fresh per-round task allocation, full outer-loop scheduling and end-to-end candidate promotion still need integration and tests before Arm B runs.

The immediate research dependency remains a real SmolVLA checkpoint/environment adapter and auditable task families. Finish unmodified-Qwen repair trials and a real-data Q1 update first. Then run Arm A as the operational baseline and Arm B as the explicit experimental self-editing branch. Neither arm should be advertised as demonstrated recursive self-improvement without improved held-out editing ability and the matched controls above.
