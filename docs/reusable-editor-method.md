# Reusable open-model weight-space programming for robotics

**Superseded as the main intervention by user clarification:** the primary study directly edits pretrained Qwen weights without gradient training. See [direct-editor-protocol.md](direct-editor-protocol.md). This document is retained as the SFT/preference-comparator design, not the main method.


Design amendment, 2026-12-20. This is the main study direction approved by the user. It supersedes making recursive Qwen self-patching the central objective. The concrete training extension below is a candidate method to test, not a demonstrated novel algorithm or a completed experiment.

## Research claim to test

Can an open Qwen editor, updated offline using measured robot-policy editing outcomes, outperform its unmodified version and ordinary successful-trajectory fine-tuning on new robotics weight-space programming tasks, while keeping the editor weights fixed at deployment?

The intended deliverable is one pinned Qwen base-plus-adapter package per release, with documented tools, prompts, input modalities, supported policy interfaces and held-out performance. The editor creates task-specific robot policies or repairs; its own weights are not updated or selected separately for each evaluation task.

Model substitution, agent orchestration, LoRA, successful-trajectory training, preference optimization, learned editors and failure-feedback training are established techniques. We will credit and reuse them. The possible contribution is a rigorously tested robotics training signal and its transfer across repair and policy synthesis, together with a reproducible dataset and evaluation. There is no basis yet for a "first" claim. See the dated novelty audit.

A particularly close author report already fine-tunes Qwen2.5-1.5B on task descriptions paired with target network weights. It compares correct pairings, shuffled pairings and the original model, with gains on simple unseen tasks and failures on harder tasks. Thus training Qwen to generate weights is explicitly prior art. Our proposed pairs instead compare alternative robot interventions from one decision state, with observed closed-loop effects; whether this difference helps remains to be tested. [Hatami et al., author report, 8 December 2026](https://www.alphaxiv.org/abs/2612.can-an-ai-model-learn-to-write-the-weights-of-another-ai-model)

## Two benchmark roles, not one interchangeable loop

**SmolVLA repair first:** use *Patch, Don't Retrain* as the target setting for editing a pretrained policy while retaining its architecture and designated working behavior. Preserve the paper's editing tools, allowable observations and resource accounting as closely as possible. Missing exact assets keep reproduction blocked. [Primary paper](https://arxiv.org/html/2612.10458v1)

**WISP synthesis second:** an editor constructs and revises a small policy network, including architecture, using image and sensor feedback. The agent receives no explicit reward/success labels; it stops itself or reaches its budget and returns its last policy. Do not substitute our repair runner's scalar-feedback selection gate or best-policy selection. A separate native WISP integration is necessary. [Primary paper, Section IV-A](https://arxiv.org/html/2612.29333v1)

The shared item is the Qwen editor checkpoint. Benchmark-specific tool schemas and prompts can differ, but must be frozen and identical across base and updated Qwen within each benchmark. Real visual inputs and network-construction tools are required for the WISP fidelity claim. The current text-only JSON patch interface is only a repair prototype, not a faithful implementation of either complete agent interface.

BC/OCBench and Weightsmith remain reserve studies. Existing `configs/campaign.json` and BC-transfer JSON files are legacy scaffolds; they do not become WISP configs merely because this study design changed. `configs/smolvla-pilot.json` remains the active first integration, still blocked on real assets. No WISP campaign is executable yet.

## Proposed training ingredient: compare edits from the same state

The plain baseline trains Qwen on verified successful action sequences. The candidate extension adds **execution-derived preference pairs** for competing edits evaluated from the same robot-policy and agent-context state. Use a standard preference-training objective; do not present that optimizer as our invention. [Direct Preference Optimization](https://arxiv.org/abs/2305.18290)

For an allowed training-task state:

1. Freeze the parent robot checkpoint, task specification, pre-action observation history, editor/tool configuration and candidate-generation policy. Store their hashes and record collection costs.
2. Generate at least two distinct valid edits from exactly that same context. For a clean first study, use a fixed source editor and collection recipe; record any teacher use separately. Successive edits from a running trajectory generally have different parents and observations and are not automatically a pair.
3. Evaluate the unchanged parent and both candidates using the same registered training-only target and preservation scenes, policy randomness and evaluator. Each candidate is applied independently to the same parent. Charge every evaluation; paired collection is not free.
4. Use a preregistered deterministic rule to identify a preferred edit from measured success, retained behavior and constraint violations. Require an admissible improvement over the parent and evidence of preference over the alternative. Do not let an LLM's explanation or a hand-entered label determine the training preference.
5. Exclude ties, missing results and unresolved tradeoffs rather than inventing a ranking. Keep excluded data and reasons for audit. A finite sample preference is an operational label, not proof of the underlying causal mechanism or statistical superiority.
6. Export the pre-action context and the two candidate actions. Post-action scores, evaluation seeds, preferred/rejected labels and privileged evaluator fields stay in separate provenance, not in the input the deployed editor is expected to see.
7. Warm-start from the same SFT adapter, then compare continued SFT with preference training using a shared source pool and declared token/compute budgets. Freeze the resulting release before held-out evaluation.

Initially, the paired-data format supports our existing numerical repair-patch schema. It does not yet supervise arbitrary inspection calls, Python programs, images or WISP architecture creation. Extending it requires a separately verified action/observation schema; our final research claim cannot exceed that implemented scope.

The first extension should add only this paired training signal. Auxiliary outcome-prediction heads, learned probe selection and direct Qwen self-patching are deferred until a simpler comparison demonstrates value.

## Why the comparison can be informative

The hypothesis is that pairs expose edits which improve a target while damaging retained behavior, as well as edits that are valid but ineffective. Ordinary successful-example training does not directly contrast those alternatives at a matched decision state. We test whether that information improves the frozen editor's subsequent proposals.

This does not make preference learning or failure training novel. Agent trajectory fine-tuning, negative examples and learned weight editors have substantial prior art. [AgentTuning](https://arxiv.org/abs/2310.12823), [Learning From Failure](https://arxiv.org/abs/2402.11651), [MEND](https://arxiv.org/abs/2110.11309).

The method is useful only if the data and control experiments isolate the extra information. A gain caused by more robot rollouts, more model tokens, a stronger teacher, different tools or benchmark-specific manual fixes is not evidence that paired preferences caused the improvement.

## Minimum experimental conditions

| Condition | Purpose |
|---|---|
| Base Qwen | Measures the unmodified open editor in the same benchmark harness |
| Successful-example SFT | Tests ordinary editor specialization; existing training implementation |
| Continued SFT on the preferred examples from the paired pool | Controls for additional collection, data selection and update compute |
| SFT followed by paired preference training | Candidate method, using the same initial SFT checkpoint and paired pool |
| Preference training without the preservation component | Tests whether retention-aware labels explain retained-behavior gains; same pool, offline relabeling |
| Original/reference editor | Measures the model-replacement gap when actual access and matching settings are available |

Use a shared collected pool for training-method comparisons, match supervised token exposure where possible, and report total forward/backward compute and data reuse. Equal steps do not imply equal compute for SFT and preference training. Register collection and optimization budgets before comparing runs; do not silently buy a larger training set for the proposed method.

A larger-budget ordinary-SFT comparison is useful if strict token/compute matching is impractical. An inexpensive shuffled-pair-label diagnostic can test whether extra training alone explains gains, but it is an ablation, not deployment data. Random robot-weight search, no-op, simple output correction and gradient-based robot repair remain important task-level controls and do not replace editor-training controls.

Removing the preservation term can change pair admission as well as labels. To isolate the information effect, preregister fixed pair IDs from a common subset on which both rules produce rankings, or report admission changes and use matched-size sampling. "Same collected pool" alone does not equal the same training data volume.

## Generalization and off-the-shelf evaluation

**Within-family:** train on source training families; tune on disjoint source development families; evaluate on unseen tasks, failure settings and original checkpoints. Group related checkpoints and near-duplicate trajectories before splitting. Fresh RNG seeds alone are insufficient.

**Repair-to-synthesis transfer:** train and choose the Qwen release using SmolVLA/source-family evidence only, then run the frozen model in WISP. Do not use WISP outcomes to tune prompts, choose an adapter, adjust hyperparameters or select the reported seed. Test native tool and visual compatibility without using target-task performance to select the method. Record necessary interface engineering separately.

**Mixed-family release:** training on both SmolVLA and WISP could support one useful reusable editor, but results then establish multitask generalization on unseen instances, not transfer to a never-seen policy family. A stronger architecture-transfer claim needs an additional held-out family. Reverse-direction transfer is a separate study with its own source-only selection and model lineage.

The main comparison freezes Qwen across tasks. Task-specific robot edits, permitted practice interaction and fresh task context remain allowed. Neither persistent target-task memory nor per-task Qwen adapter selection is allowed in the off-the-shelf condition.

## Information and contamination boundaries

Paper methods and benchmark interfaces are legitimately reused and cited. Known published successful patches may inform replication checks, but must not be copied into held-out editor training or counted as newly discovered repairs. Separate any teacher-generated data from editor self-generated data and report both collection cost and license/provenance.

Robot-policy editing at evaluation remains gradient-free in the WSP conditions. Training Qwen offline with gradients is explicitly part of our method and must not be hidden behind a blanket "no training" claim.

For the WISP transfer condition, target evaluation outcomes are used only for final reporting, never as editor input, reranking, stopping feedback or training data. Offline source-family success/retention labels are additional training supervision: disclose that data budget. We can match deployment interfaces while still having different prior training experience; we cannot claim identical total supervision to the original model.

The numerical labeler and evidence storage are trusted infrastructure outside editor write access. File hashes establish integrity relative to a record, not the truth of a recorded outcome. Independent replay/integration review is required before admitting real data.

## Decision rules for claims

- If updated Qwen fails to beat base Qwen, report a negative specialization result.
- If paired preference training fails to beat shared-pool SFT, do not claim the new supervision ingredient adds value.
- If preservation improves only at large target-performance cost, report the tradeoff rather than a universal gain.
- If WISP transfer fails while SmolVLA improves, restrict the claim to within-family specialization.
- If data/tool/manual-help advantages explain the result, report them as confounds and redesign the comparison.
- If the closest prior art already demonstrates the same method and transfer setting, revise the contribution or present a replication/extension; do not rename the same method to imply originality.

Scientific claims require repeated independent editing runs, paired scene comparisons, task-aware uncertainty, complete negative/rejected-run reporting and a prespecified final analysis. The existing small pilot provides engineering measurements only.

## Implementation sequence and honest status

1. Finish the exact SmolVLA asset/adapter integration or explicitly register a different independent pilot; retain blocked status until verified.
2. Establish unmodified Qwen and ordinary SFT as working baselines, with native tool access or an explicit common-interface deviation.
3. Add trusted same-context branching and paired rollouts on training families only. The existing sequential accepted-action exports do not provide those data automatically.
4. Validate/export paired data with a standalone evidence gate; tests on synthetic artifacts establish schema correctness only.
5. Add a reviewed standard preference trainer with source-only checkpoint selection, exact artifact identity and data/token accounting. This trainer is not currently implemented.
6. Compare base, ordinary SFT and proposed update on disjoint source tasks. Freeze the selected editor.
7. Implement WISP's multimodal network-synthesis tools and last-policy selection behavior; run the unchanged frozen editor on unseen target tasks.
8. Revisit novelty against newly released work before drafting conclusions or publishing.

No author contacts, paid reference-model calls, hardware experiments, model publication or benchmark substitution are implied by this document. Existing permissions and registered experiment boundaries apply.

The initial evidence exporter uses a threshold-defined preference if exactly one candidate is admissible, and a minimum target margin plus no worse retention/violations if both are admissible. Near-threshold feasibility labels can be noisy; the pair margin is not a guaranteed effect size for the first case. More reliable labels require a preregistered sampling/uncertainty protocol before real collection. Patch replay, actual eligible-tensor/norm checks, permission enforcement, truthful scene identity and pre-action prompt chronology remain duties of the trusted collector. A schema cannot prove that free-text observations contain no leaked outcomes.
