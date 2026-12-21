# Teaching Qwen to write robot weight edits

**Qwen learned the four X-axis repairs and reused them on the wrong axis.** On fresh scenes with the same X faults, the revised Astra-assisted Qwen went from 10/24 to 24/24. With previously withheld Y faults, that checkpoint scored 21/48. Leaving the robot unchanged scored 39/48. No editor was promoted.

The [full result file](program-results.json) contains generated programs, accepted examples, authorship records, per-case outcomes, model identities and simulator audit digests. The run used 2,352 simulated Panda Lift episodes, including 600 for development and practice, 432 on fresh development scenes and 1,320 for transfer. A separate 12-episode setup check is excluded. Repeated trials and policy copies are dependent. The transfer panel contains four faults on one actor, plus a healthy case.

## Which comparisons matter?

Each editor starts from the same original robot. X and Y report shifted successes. Original measures the Y-task patches applied to unshifted inputs. Healthy asks the editor for a separate program when there is no fault. Invalid means no valid submission and no robot evaluation. A dash indicates an arm outside the screen.

| Method | X screen /24 | Y sensor /24 | Y motor /24 | Y total /48 | Original /48 | Healthy /12 |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged robot | 4 | 16 | 23 | 39 | 48 | 12 |
| Half correction from logs | 22 | 24 | 24 | 48 | 48 | 12 |
| Base Qwen | Invalid | Invalid | Invalid | Invalid | Invalid | Invalid |
| Earlier letter-edited Qwen | — | Invalid | Invalid | Invalid | Invalid | Invalid |
| First program update Q1 | 10 | 12 | 21 | 33 | 48 | 12 |
| Revised by Astra | 24 | 4 | 17 | 21 | 48 | 12 |
| Revised by Q1 itself | 7 | 12 | 0 | 12 | 24 | 0 |
| Revised by frozen Q0 | 7 | 12 | 0 | 12 | 24 | 12 |
| Unit strengths with contrasts | 24 | 11 | 17 | 28 | 48 | 12 |
| Unit strengths without explicit contrasts | 24 | 11 | 17 | 28 | 48 | 12 |
| Shuffled second step | 10 | 12 | 21 | 33 | 48 | 12 |
| Base Qwen with four demonstrations in context | — | 13 | 23 | 36 | 48 | 12 |
| Direct Astra | — | 23 | 24 | 47 | 48 | 12 |

All 24 original X scenes succeeded for each scored arm except self and parent, which each retained 12/24. The analytical control adds half the measured initial source-minus-target displacement through the first-layer columns and half the commanded-minus-applied motion at step 39 through the output bias. It has an explicit fault model. These results apply only to this regime.

- **Teacher examples.** Q1 wrote the same patch in every case. After revision, Astra-assisted Qwen wrote all four verified development programs exactly. Two unit-strength controls did too. This gain coincided with expanding from one to four accepted cases and two additional solver passes. The experiment does not isolate those factors.
- **Teacher strengths.** Holding Q1, the examples and contrast rule fixed, unit strengths beat the revised Astra strengths by seven Y successes. Adding explicit failure contrasts to the unit-strength arm left the generated programs identical. The study provides no evidence of an advantage from Astra's gain choices or those extra contrast penalties.
- **Axis choice.** The Astra-assisted checkpoint used `["axpy","b0","W0[:,0]",0.26]` for both Y sensor directions. Its two motor repairs also referred to index 0. In contrast, direct Astra used input column 1 on the positive Y sensor fault and achieved 12/12 there. On the healthy prompt, Astra-assisted Qwen edited the policy despite 12/12 success. Only direct Astra and the few-shot editor explicitly abstained among the valid language-model arms.
- **Validity.** Base Qwen and the earlier letter-based editor failed to return the required object on all five transfer cases. [Independent greedy replay](program-replay.json) matched the parsed decisions and token counts. The four fault responses per arm were invalid JSON or had duplicate keys. The healthy responses were bare empty arrays. Original free text was discarded, so this is not proof of byte identity. No model's invalid submission is credited with unchanged-policy performance.

## What would distinguish axis reasoning from memorization?

Use development examples spanning multiple axes, both signs and no-change decisions. Hold out combinations of fault, magnitude and robot lineage. Compare a model that selects the axis and intervention with a calculator that computes coefficients against a model that directly writes every number. Test coordinate permutations with the same physical trial and verify equivariance of the transformed program. That is a proposal for a separate study. These Y outcomes must stay outside the current fit.

## How teaching worked

1. **Observe the failure.** The task is to raise a cube above 0.84 m in 100 steps with a single fixed Panda Lift policy. Every editor gets the same architecture, representative weights and observation and control summaries of four paired practice scenes. The output must be a JSON object with an `ops` array. Its commands can change any element, row, column, vector or matrix by setting, adding, scaling or adding a scaled source. Invalid calls are charged and excluded from simulation. Only `{"ops":[]}` is a valid abstention. A bare array violates the interface.
2. **Verify Astra's teaching programs.** We gave Astra Qwen's rejection records and the unchanged policy's logs and outcomes. All initial Qwen programs failed validation, so there was no executed Qwen failure trace in round one. Astra provided four candidate programs. A positive example required at least 5/6 shifted successes, improvement over the original robot, no original-skill loss and a strictly worse minimum score on a minimally modified alternative. The first pass flipped the largest additive coefficient, or removed the last operation if there was no such coefficient. Only the positive X sensor fault qualified. The opposite direction lost original performance. On both motor faults, reversing the bias still worked.
3. **Edit Qwen directly.** Starting with a clean Qwen3.5-9B, the solver captures layer 31 MLP input keys before every answer token under the correct preceding program. Each target residual moves the desired token above its strongest alternative by a margin of five under a local RMS approximation. We add a two-logit contrast against each distinct inferior next token at the first point where the token sequences diverge. Tokens from different prefixes are never aligned by index. An author controls strengths for operation, tensor, number and syntax tokens. The sign is included in numbers. Tokens spanning several categories are assigned to the first matching category in that order. The solver makes two direct ridge updates (factor 0.001) to the MLP down projection with refreshed keys, bounding both step and cumulative BF16 displacement. No gradient optimizer or Qwen adapter is involved.
4. **Let the teacher revise.** Q1 emitted the one accepted program on every development case. Astra saw its previous teaching program, mutation and outcomes, plus Q1's actual program and new outcomes for that case. It revised four demonstrations. We expanded verification to include single-operation removals and scale reversals. All four gave 6/6 shifted and 6/6 nominal successes and had at least one inferior alternative. We retained distinct worse mutations and inferior Q1 attempts. Equivalent edits exist. For example, one motor repair could lose its output scaling without losing any success. Neither that step nor its exact magnitude is established as necessary.
5. **Compare authors.** From the same Q1, the revised examples yield 11 explicit first-divergence contrasts per pass. Five correspond to numbers, three to syntax, two to operations and one to a tensor. Three syntax contrasts discourage an empty program. There is no healthy teaching example. Astra, the updated Q1 itself and frozen Q0 independently received identical development feedback and chose strengths. These arms share Astra demonstrations. The self arm tests limited recursive authorship of the update, with an external solver and continuing teacher assistance. The unit arm uses all ones. The positive-only arm uses the same unit gains and removes only the explicit inferior-program penalty. The noise arm shuffles Astra's stored second step among entries with identical parent BF16 values.
6. **Freeze before evaluation.** A fresh development screen uses different seeds for the same four prompts. The axis transfer uses four previously withheld Y faults and a healthy case, 12 evaluation pairs each. X development offsets were ±30 mm for the sensor and ±0.52 for motor motion. Y test offsets were ±29 mm and ±0.48. Both motor practice conditions already succeeded on 4/4 trials, limiting sensitivity. Actual evaluation outcomes were unavailable until every editor answer was frozen. Every valid program ran from the original actor. No retries or selection on these outcomes occurred.

The authors chose the following gains. Each of the three second-round authors controls the same four categories. These gains affect token-level corrections throughout complete programs, unlike the earlier answer-letter update.

| Author | Operation | Tensor | Number | Syntax |
|---|---:|---:|---:|---:|
| Astra, first pass | 1.15 | 1.00 | 0.80 | 1.40 |
| Astra, revision | 1.45 | 1.20 | 1.65 | 0.60 |
| Frozen parent | 1.20 | 1.80 | 0.25 | 1.00 |
| Q1 self | 1.30 | 1.80 | 0.30 | 1.50 |

## Reproduce and verify

The run uses the original Lift actor, the old letter-patch control, pinned local Qwen weights and the project training and simulator environments. Checkpoints stay on the server. Run `bash scripts/pt_run.sh artifacts/pt-NEW` in a fresh directory. The wrapper invokes a maximum of 15 GPT-6.3 Astra subscription requests, including five independent direct reference calls. Do not rerun on an existing directory. A different service response can prevent reaching the demonstration acceptance threshold. The recorded execution ran these stages individually. The wrapper also includes intermediate audits.

The [robot audit](../scripts/pt_audit.py) recompiles all programs, checks tensor digests and invalid exclusions, verifies actual starting states and reconstructs actions from stored observations. It verifies the recorded success rule rather than rerunning physics. [The report builder](../scripts/pt_report.py) checks prompts, calls, demonstration sources, author decisions, stored patch identities and evaluation coverage. Subscription costs in dollars are unavailable. Qwen runs greedily with thinking disabled and up to 256 output tokens per repair. Astra uses one no-tool subscription call per case with different internal budgets. The few-shot arm receives longer contexts. This is an exploratory same-actor comparison, with no full-paper reproduction or claim of statistical superiority.
