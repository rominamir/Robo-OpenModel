# Prior-art and contribution audit — 20 December 2026

## Current question after user clarification

The main intervention is now **direct non-gradient edits to Qwen pretrained weights, selected by downstream robotics weight-programming performance**, with Astra as a reference and optional fixed offline patch proposer. Conventional training is a comparator. The earlier training/preference discussion below is retained as related work and a control design, not the primary objective. Sparks and Self-WSP establish direct LLM weight edits, but the inspected material does not demonstrate this exact downstream robotics-editor objective. The scoped search supports a plausible gap, not a first claim. See `direct-editor-protocol.md` and `astra-reference-readiness.md`.


## Decision

The defensible main objective is to **train an open Qwen editor offline, freeze its weights, and measure whether it produces better robot weight programs on unseen tasks and policy families**. Direct self-patching of Qwen is a separate optional experiment. Updating the editor, updating a robot policy, and training a robot policy to become easier to edit are different interventions.

This bounded review found substantial prior art for every generic ingredient: robotics WSP, neural-policy synthesis, learned editors, agent-trajectory fine-tuning, learning from failures, and self-directed model updates. **Replacing a frontier editor with Qwen and applying ordinary LoRA is not, by itself, a new learning algorithm.** The reviewed sources do not establish the exact proposed combination of a frozen, trained open editor evaluated across SmolVLA repair and WISP-style synthesis. That is an open empirical opportunity, not proof of priority or absence of competing work.

**Closest direct training precedent:** Hatami, Aalishah and Monosov's author report, [Weight space programming may not be what you think](https://www.alphaxiv.org/abs/2612.can-an-ai-model-learn-to-write-the-weights-of-another-ai-model), submitted 8 December 2026, trains Qwen2.5-1.5B on matched network descriptions and weights, comparing shuffled pairs and the base model. It reports generalization on simple tasks but failure on harder WEBench tasks. Thus training Qwen to write weights is already studied. Its description/target-weight pairs differ from our proposed alternative-program preference pairs evaluated from the same parent policy. The latter distinction still needs empirical and literature validation.

The implementation currently provides infrastructure and synthetic verification, not the empirical evidence needed to substantiate this contribution. This document does not change runtime gates, mark any benchmark ready, or claim an exact reproduction.

## Search scope and limitations

Search date: 20 December 2026. The review used primary arXiv manuscripts, a conference paper, an ACL publication, author-owned repositories and the linked alphaXiv author report/thread. The latter is an author report, not a conventional arXiv identifier or verified peer-reviewed paper. General web searches located papers; secondary commentary and mirrors were not used to establish technical conclusions. The inspected set is listed below. An abstract-level entry supports only the stated high-level distinction; it is not a complete implementation audit.

Queries used included:

- `"WeightBench" "Weight-Space Programmers" training`
- `"weight-space programming" "fine-tuning" editor trained`
- `"robotics" "weight-space" "editor" training Qwen`
- `"weight-space programming" "training" "editor"`
- `"weight-space" "distillation" LLM editor`
- `"weight-space programming" "reinforcement learning" train`
- `"weight-space programming" "train the editor" OR "trained editor" OR "fine-tune the editor"`
- `"SEAL" "Self-Adapting Language Models" arxiv`
- `Text-to-LoRA Instant Transformer Adaption arxiv 2025`
- `MEND Fast Model Editing at Scale arxiv`
- `Agent distillation fine tuning open source model tool use trajectory successful rejected AgentTuning arxiv`

Search indexing can miss very recent preprints, workshops, code-only projects, unpublished submissions and differently named methods. No comprehensive citation-graph review, systematic review or legal originality analysis was performed. Repeat the search before submission and archive the exact manuscript versions used in the final comparison.

## Closest robotics and WSP work

| Prior work and inspected source | What is learned or edited | Overlap and boundary for this project |
| --- | --- | --- |
| [Patch, Don't Retrain, 2612.10458v1](https://arxiv.org/html/2612.10458v1), full HTML | A frontier agent directly changes trained SmolVLA weights; architecture is fixed. | Robot repair, branches/checkers, retained behavior and persistent experience are already present. Our distinct question concerns training the open editor itself and evaluating its frozen competence on new instances. The baseline must preserve the paper's tools and information or be labeled a controlled reimplementation. |
| [WISP, 2612.29333v1](https://arxiv.org/html/2612.29333v1), full HTML | A VLM writes and revises both architecture and weights of a small neural controller using rollout images and sensor traces. | Neural-policy synthesis and iterative visual feedback already exist. This is a complementary evaluation family, not a fixed-architecture repair task. Its feedback restrictions and multimodal interface must survive the Qwen substitution. |
| [ALTER: Learn, Then Edit, 2612.16706v1](https://arxiv.org/html/2612.16706v1), HTML method/overview | Robot-policy LoRA training learns a new task; a GPT-6 Astra editor programs the low-rank update to recover retention. | Combining training, WSP and retention is already present. The trained object is the robot policy, not an open LLM editor. Avoid claiming novelty for that combination without identifying which model is trained. |
| [Sim-to-Real Policy Repair, 2612.17806v1](https://arxiv.org/html/2612.17806v1), HTML overview/method structure | Prompted LLMs use logged training/deployment rollouts to edit robot policies under dynamics shifts. | Deployment-shift repair, trajectory diagnosis and rollout-matched comparison with fine-tuning already exist. Its inspected setup does not establish offline training of a reusable robotics editor LLM. |
| [Targeted Repair of Robot Foundation Models, 2611.31715v2](https://arxiv.org/abs/2611.31715v2), abstract | Sparse weight edits to a pi0.5 action expert trigger corrective behavior, including on an already fine-tuned policy. | Targeted repair, retained behavior and reversed/random edit controls are precedents. Do not market these controls or sparse robot edits as a new method. |
| [WeightBench, 2611.18553v1](https://arxiv.org/html/2611.18553v1), HTML framework/overview | Benchmarks existing editors on reading, fixing, synthesis, infeasibility and compression tasks. | Evaluating different LLMs as weight programmers and testing multiple operation types already exist. A new robotics transfer benchmark needs new instances, leakage controls and a trained-editor question, not merely a new editor name. |
| [Training Vision Models for LLM-Driven WSP, 2611.26408v1](https://arxiv.org/abs/2611.26408v1), abstract | Edit-Ready Training prepares the target vision networks for subsequent LLM edits. | Training for editability is prior art, but the target network is trained, rather than the editor LLM. Our baseline robot checkpoints should stay identical across editor conditions to isolate editor learning. |
| [Self-WSP, 2611.28833v1](https://arxiv.org/abs/2611.28833v1), abstract | Qwen3.5-0.8B proposes edits to itself and continues as solver/editor on mathematical tasks. | Direct recursive parameter self-editing is already studied. Reported random-search competitiveness motivates controls. A robotics extension would require downstream editing evidence, not a generic claim of inventing recursive self-improvement. |

The descriptions above identify the method in the inspected sources; “not established” is not a claim that no later version or related release contains the missing component.

## Earlier learning methods that constrain the claim

| Prior work and inspected source | Established idea | Consequence for our comparison |
| --- | --- | --- |
| Hatami et al., alphaXiv author report (linked above), full displayed author thread | Train Qwen on description-to-weight mappings; compare matched data with shuffled pairs and an unmodified model. | Direct precedent against claiming that training an open Qwen weight writer itself is new. |
| [AgentTuning, 2310.12823v2](https://arxiv.org/abs/2310.12823v2), abstract; [author repository](https://github.com/THUDM/AgentTuning) | Fine-tune open LLMs on high-quality interaction trajectories and test generalized agent abilities on unseen tasks. | Tool-trajectory distillation into open models is not new. Ordinary verified-success SFT is an essential baseline, not the claimed technical novelty. |
| [Re-ReST, 2406.01495v3](https://arxiv.org/abs/2406.01495v3), abstract | An external-feedback reflector improves lower-quality agent samples for subsequent self-training. | A worker/reviewer that turns failures into training examples is established. Robotics evidence and benchmark transfer must supply the incremental contribution. |
| [Direct Preference Optimization, 2305.18290v3](https://arxiv.org/abs/2305.18290v3), abstract | Train a language model from preference comparisons using a direct classification objective. | A paired preference trainer should use and credit established algorithms; claim neither preference learning nor its loss as our invention. |
| [Learning From Failure, 2402.11651v2](https://arxiv.org/abs/2402.11651v2), abstract | Incorporate failed agent trajectories with quality control and outcome conditioning. | Adding negative outcomes or failure/recovery examples alone does not establish novelty. Any new outcome-based supervision needs an explicit distinction and ablation. |
| [SEAL: Self-Adapting Language Models](https://arxiv.org/abs/2506.10943v2), abstract; [conference method](https://papers.nips.cc/paper_files/paper/2025/file/6b41e04c41726e2a60e456d0a2b961ab-Paper-Conference.pdf) | Generate adaptation data/directives and optimize their usefulness using downstream performance; the method includes ReSTEM-style learning from successful self-edits. | Nested generate-update-evaluate loops and training on successful updates are established. Here the intended deployment object is a frozen editor writing robot-policy parameters, not a language model adapting itself on each test input. |
| [MEND: Fast Model Editing at Scale, 2110.11309v2](https://arxiv.org/abs/2110.11309v2), abstract | Train small auxiliary editor networks to transform gradient factors into localized parameter changes. | Learning a reusable weight editor predates LLM WSP. Our distinction is an autoregressive tool-using robotics editor with gradient-free robot edits, not the broad concept of learning to edit. |
| [Text-to-LoRA, 2506.06105v2](https://arxiv.org/abs/2506.06105v2), abstract | Train a hypernetwork to construct task-conditioned adapters from text, including unseen-task generalization. | Text-conditioned weight generation and transfer are established. A robotics contribution must specify the additional closed-loop observation, intervention and synthesis/repair requirements. |
| [Learning to Edit, ACL 2024](https://aclanthology.org/2024.acl-long.258/), publication abstract | Align an LLM to apply updated knowledge with in-scope reliability and out-of-scope preservation, using retrieval during inference. | Even training an LLM for edit generalization and locality is not new in the broad sense. Knowledge application is different from writing robot policy weights, but both belong in the related-work discussion. |

As a methodological warning, [Can WSP Replace GRPO?, 2612.25872v1](https://arxiv.org/abs/2612.25872v1) separates formatting/termination gains from content gains on reasoning benchmarks. Its findings are not evidence that robotics editing cannot improve. They do motivate a format/tool-validity control here: report success conditional on valid programs as well as overall success, so improved JSON or tool syntax is not mislabeled as improved intervention selection.

## Credible contribution to test

A narrow research statement is:

> We study whether an open multimodal editor trained on independently measured robotics weight-editing experience can transfer useful intervention selection to unseen robot-policy instances and from policy repair to policy synthesis, while its own deployed weights remain frozen.

This statement defines a study, not a result or “first” claim. Its value must come from a new, well-specified training/data design and evidence rather than renamed standard components.

One promising method hypothesis is to augment plain successful-trajectory training with **comparisons between programs evaluated from the same parent policy under paired conditions**. Supervision would teach the editor to distinguish target improvement from retention regressions, invalid operations and ineffective edits. A successful program alone can hide the rejected alternatives and the observations that made an intervention appropriate. Shared-parent, matched-evidence comparisons could test that distinction. This proposal is not implemented by the existing accepted-action SFT exporter, and contrastive/preference training itself is standard prior art.

For any such method, define the training target, pairing rules, numerical labels, allowable evidence and auxiliary losses before collecting final results. Do not call it a causal model merely because pairs share a parent; causal attribution requires valid interventions and control of all relevant differences. Do not invent an acronym and treat it as evidence of novelty.

## Experiments needed to distinguish the contribution

1. **Unmodified Qwen versus ordinary success-only SFT versus the proposed method.** Match initial model, training tokens, accepted-data access, compute where feasible, reviewer and inference budgets. Otherwise additional data or capacity can explain the gain.
2. **Same-data ablations.** If using paired outcomes, compare against simple success filtering on the same collection pool and separately report extra counterfactual rollout cost. Outcome-label shuffling or removal is a diagnostic control, not a deployable method. Failure examples must not be positively supervised as preferred edits.
3. **Transfer with target-family exclusion.** For repair-to-synthesis transfer, WISP tasks/outcomes must be absent from editor training, hyperparameter selection and prompt tuning. A pooled model trained on both families can be tested on held-out tasks, but that is not held-out-family transfer.
4. **One deployed checkpoint.** No choosing a different trained adapter per test task, self-updating from test outcomes, or reusing task-specific memories. Fresh task context and budgeted robot edits remain allowed.
5. **Separate content from compliance.** Check valid-program rate, valid-program conditional repair performance, retained behavior and rollout efficiency. Compare with a base model given the same robust parser and tool validation.
6. **Paper-faithful information access.** WISP requires images/sensor traces and architecture creation; its editor must not receive extra success labels through a reviewer or promotion API. If offline editor training uses numerical outcomes, disclose this added training resource while preserving the evaluation-time interface.
7. **Real task and checkpoint diversity.** Checkpoint/failure families must be grouped before splitting. Known published patches, copied solutions and sibling-project outcomes cannot be hidden evaluation instances. A single calibration defect is too narrow to support general editing competence.
8. **Statistical and resource evidence.** Report all attempts/seeds, clustered uncertainty, total training/rollout costs and limitations. Superior selected scores without matched search budgets do not establish an improved editor.

## What can be reused and what must be original

Using the two papers' environments, prompts and tools with attribution is deliberate baseline reproduction, not a claim to invent those components. Record the exact source revision, license and local changes. Do not copy prose, present released successful patches as newly discovered, or use published repairs as unseen evaluation data.

LoRA, SFT, data filtering, preference objectives, paired evaluation, reviewers, sandboxing and artifact hashes should be credited as established tools. Original contributions may instead be a documented training corpus with independently verified program effects, a concrete additional learning objective that beats its controls, and a rigorous transfer study across these two different robotics WSP regimes. Dataset/evaluation contributions can be valuable even if the learning algorithm is standard; say so plainly.

## Open questions before a novelty claim

- Has any indexed or not-yet-indexed work already trained an open multimodal WSP agent specifically on robotics intervention programs? The present search did not settle this exhaustively.
- Does a shared-parent outcome comparison improve more than equally budgeted successful-trajectory training? No result yet answers this.
- Can enough verified examples be collected without baking in a handcrafted repair library? Keep the role of seeded strategies explicit.
- Does repair training transfer to architecture synthesis, or does the model only learn the fixed JSON schema and calibration conventions?
- Can the same Qwen model and observation processor support both faithful tool interfaces within the available hardware budget?
- Are the exact paper assets released and usable, and are new independent task families available? Current local readiness remains blocked.
- How much of any improvement comes from better program validity, better rollout diagnosis, better weight intervention selection, or extra search?
- Can a future release retain performance without test-task editor updates or task-specific adapter choice?

Until those questions are resolved, use “proposed transferable robotics editor” and “candidate contribution.” Do not use “first,” “novel algorithm,” “general-purpose off-the-shelf editor,” or “demonstrated recursive improvement” as established descriptions.
