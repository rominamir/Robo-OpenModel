# Learning to Edit Robot Policies Through Recursive Weight-Space Programming

Exploratory pilot on two controlled adaptations. The working title describes the research question. No model has been promoted. [Compact Lift evidence](rw-results.json) and [ALTER decisions and scores](rw-transfer-results.json) record the observed outcomes.

## Pilot results

The logged Lift run includes 192 practice, 320 counterfactual and 1,664 gate and probe episodes. An independent script checked simulator outputs against the seeds, sensor shifts, weights, recomputed actor actions and success criteria. It did not rerun physics. There are just three shifted cases per evaluation panel. All methods returned valid decisions. Each pair in this table gives shifted and original successes out of 24 each. The final column sums the smaller of the two success counts for each probe shift, matching the stated objective more closely than pooled results.

| Intervention | Gate shifted / original | Probe shifted / original | Probe sum of minima /24 |
|---|---:|---:|---:|
| Unchanged robot | 11 / 24 | 12 / 24 | 12 |
| Analytical full correction | 24 / 17 | 24 / 11 | 11 |
| Half correction rule | 24 / 24 | 24 / 24 | 24 |
| Base Qwen | 7 / 23 | 16 / 13 | 6 |
| First Qwen edit, Q1 | 13 / 19 | 16 / 14 | 6 |
| Self, parent, Astra-authored, score-blind and random gains | 16 / 19 | 16 / 14 | 6 |
| Uniform gains | 16 / 18 | 16 / 14 | 6 |
| Permuted self update | 13 / 19 | 16 / 14 | 6 |
| Direct Astra | 11 / 24 | 20 / 24 | 20 |

Q1 lost four nominal successes relative to base at the gate. Self retained Q1's 19 but failed explicit abstention. Every arm still physically executed a zero patch on the healthy case and scored 8/8. No candidate passed the gate. Direct Astra selected no change on the first two probe shifts and half on the third. The half rule was chosen from development outcomes and works for this narrow range of shifts. This cannot establish that it will generalize to larger shifts.

The self and frozen-parent authors independently returned gains [0.75, 1.2, 0.9, 1.1]. Both produced the same SHA-256 digest. The self step changed 27,711,018 BF16 entries relative to Q1 and 30,758,890 cumulatively relative to Q0. The Astra author chose [0.35, 0.30, 1.1, 0.65]. Changes in gains did not change probe performance. The score-blind and random-gain results also leave no evidence of a feedback advantage in this comparison.

### Cross-family probe

On [ALTER](rw-transfer.md), all nine Qwen conditions produced identical pi0.5 adapter weights and shared six paired episodes. Both that adapter and the fixed solver scored 3/6. Direct Astra scored 5/6. All three adapters received fresh simulation and strict goal checks for 18 total episodes. A single decision on reused practice cases cannot support a general transfer estimate.

### Did Qwen learn option positions?

The self arm chose D on all three shifted probe prompts. Since the menu changed, the resulting physical multipliers were +1, −0.5 and +1. On the development examples the winning letters were D, D, B and C. This skew makes transfer hard to interpret. The following additional diagnostic kept the four development observations fixed and varied the menu. It counts choices of the winning half correction. It added no robot episodes.

| Model | Four fitted menus /16 | Eight other menus /32 |
|---|---:|---:|
| Base | 0 | 0 |
| Q1 | 15 | 5 |
| Self | 16 | 8 |
| Astra-authored | 16 | 7 |

Each set balances the two sign conventions, but each specific ordering has only one sign. Option and sign effects cannot be separately estimated. The self arm produced exactly the same sequence of 12 letters for all four observation sets. The development cases also share the same best action. The result supports a menu-specific shortcut and gives no evidence the model learned to infer different repairs from different logs.

### What to change in the next study

Use training failures with different verified winners, including cases where a nonzero estimate should be ignored. Balance correct answer positions and evaluate the same cases under both signs for each order. Compare against explicit numerical program generation, using held-out robot lineages. Generate fresh evidence after each accepted update and retain a frozen-proposer control. Require a first-generation pass before a continuation can count as recursive improvement. Keep the deterministic baseline and report results even if it wins.

## What the independent review changed

The reviewer identified a closed-form solution to Lift calibration, the risk of destroying nominal behavior, and the possibility of mistaking a change in answer formatting for weight-editing expertise. The experiment therefore includes an unchanged actor, full and half corrections, healthy prompts, a matched frozen parent and randomized controls. A second audit checks raw paired episode data and a separate worker tested the same frozen checkpoints on a different policy family. We use the second family only as a diagnostic because its practice scenarios were seen in earlier project work.

## What the editor actually controls

1. **Robot counterfactuals.** Start each trial with the original behavior-cloned Panda Lift actor. For each of four development sensor shifts, eight practice pairs provide the mean difference between source and shifted perceptions. For eight further paired initial states per shift, compare no patch, full, half, reverse and a random direction with the same input correction norm as full. Each correction is compiled into the first-layer bias. No custom controller is added. Columns below count successes out of 32 per condition.

| Robot weight intervention | Shifted | Original |
|---|---:|---:|
| None | 15 | 32 |
| Full | 32 | 18 |
| Half | 32 | 32 |
| Reverse | 0 | 13 |
| Random direction | 16 | 17 |

2. **Candidate supervision.** We examined these development results before specifying the contrast. Half was the unique winner on the lesser of shifted and original scores for each development shift. Reverse failed every shifted trial. Code requires half to win strictly and stops on a tie. The winner and loser are researcher-selected. Qwen did not discover them. The robot editor sees five options from −1 to +1 in half steps. The −0.5 alternative had no development rollout in this comparison. The compiler does the arithmetic. Training trials use unrounded averages, while deployed editors see and use rounded summaries. The full analytical control uses unrounded data.
3. **Direct Qwen edit.** The author sets four real gains in [0.25, 1.5], one per development case. For each of four menu permutations per case, take the MLP input at the first answer position in layer 31 of Qwen3.5-9B. The desired residual shift points along the difference between output rows for the winning and losing letters, adjusted by final normalization gains. Scale it for a four-logit increase times the case gain under a frozen RMS approximation. Stack keys and targets as rows K and V. Add the following correction to the MLP down projection, then round to BF16.

       ΔW = Vᵀ (K Kᵀ + λI)⁻¹ K
       λ = 0.003 × mean(diag(K Kᵀ))

   Each step and the cumulative displacement must stay within L2 12 and maximum absolute change 0.25. No gradients, optimizer training or LoRA updates are used on Qwen. The stored file replaces one tensor on a pinned base. The solver fixes the layer, directions and procedure. This is constrained authorship of the gains.
4. **Two generations.** Q0 sees its own practice decisions and the counterfactual table and sets gains for Q1. Reload Q1 and measure its practice choices again. For the second update, Q1 (self), Q0 (parent) and Astra (teacher) see the same Q1 decisions and the same table. All second updates start at Q1 using its recomputed keys. The table is reused, with no new second-round robot feedback. The score-blind proposer sees Q1 decisions and no scores, while its solver still receives outcome-derived directions. The other controls use all ones, one random gain vector, and a random permutation of the self update within identical BF16 parent values. The permutation matches the actual second-step displacement distribution and count exactly. This is a single draw per control.
5. **Freeze and compare.** All arms freeze before either evaluation. Gate and probe each use three new shifts and one healthy condition, each with eight practice and eight evaluation pairs. Shifted and nominal results apply the same robot patch to the two conditions. Healthy prompts test explicit zero choice separately. Every multiplier produces a zero vector on the healthy case. The gate requires four valid decisions, explicit abstention, improved aggregate shifted success and no aggregate retention loss against the parent. It is a development screen. Probe performance never selects a checkpoint. Descendants of a failed checkpoint remain diagnostic. The screen differs from the per-case objective in the prompt, so we also report the sum of per-shift minima. All candidates ran regardless of screen outcome.
6. **Comparison scope.** A direct Astra subscription call uses the same problem and output interface as Qwen for each case. Qwen generation is greedy with thinking disabled and a 16-token answer limit for Lift. Astra uses a separate no-tool service with different internal budgets. We compare decisions under common observations. Token counts and service costs are not interchangeable. The solver and half rule are deterministic. The second policy task uses a different operator vocabulary and allows 160 Qwen output tokens.

## Relationship to competing methods

| Work | What is tested here | Remaining distinction |
|---|---|---|
| [Self-WSP](https://arxiv.org/abs/2611.28833) | Edited Qwen can propose the next coefficients, compared with its parent and random controls | One constrained continuation, no unrestricted self-written code or repeated search |
| [Sim-to-Real Policy Repair](https://arxiv.org/abs/2612.17806) | Offline perception-shift diagnosis and direct bias changes | Independent Lift actor in simulation, restricted repair vocabulary |
| [ALTER](https://arxiv.org/abs/2612.16706) | LLM-selected operators applied to real pi0.5 LoRA factors | One reused six-scenario panel, no full agent tool loop |
| [MEMIT](https://arxiv.org/abs/2210.07229) | Associative matrix update as methodological precedent | Single-layer token contrast, no reproduction of factual editing |
| [Patch, Don't Retrain](https://arxiv.org/abs/2612.10458) | [SmolVLA asset audit](hf-grasp.md) | Exact checkpoint and simulator still unverified |
| [WISP](https://arxiv.org/abs/2612.29333) | [Separate synthesis protocol](direct-editor-protocol.md) | Native visual and sensor loop unavailable. Its inner editor cannot be given these outcome labels |

The two controlled robotics comparisons do not establish priority, cross-task generalization or superiority to a published paper. We did not run conventional Qwen fine-tuning or a full random-search campaign here.

## Reproduction

Use the pinned local Qwen and Lift assets and the [ALTER setup](rw-transfer.md) on the two-GPU server. A fresh run uses up to ten Astra subscription calls. Source trajectories, model tensors and third-party checkpoints remain local. The driver stops on errors and uses exclusive writes. The original run used separate commands to run the two frozen panels concurrently. The wrapper runs them sequentially.

```bash
d=artifacts/rw-NEW
bash scripts/rw_run.sh "$d"
.venv-train/bin/python scripts/rw_order_check.py "$d"
.venv-train/bin/python scripts/rw_receipt.py "$d" "$d-transfer" "$d/results.json"
```
