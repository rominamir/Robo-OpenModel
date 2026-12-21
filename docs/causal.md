# What did Astra teach Qwen, and which robot weights matter?

**The Astra-assisted Qwen edit improved a multiple-choice training score. We found no advantage over a constant-gain update in autonomous repair.** The experiment separated the Qwen update, the robot patch, and the effect of giving Qwen more information. This is a follow-up on two previously studied faults of one simulated Panda Lift policy. [Exact prompts](causal-prompts.json) and [programs, per-seed outcomes and hashes](causal-results.json) accompany the report.

## The Qwen intervention

In the [previous experiment](rw-pilot.md), Qwen had to select a multiplier by letter. A separate calculator did the arithmetic. The practice data supported half correction in every case. Before the second update, Q1 already selected half in 15 of 16 prompts. The four cases had four different menus each. The Astra author received scores and Q1 decisions in one call. It returned gains of 0.35, 0.30, 1.10 and 0.65. It had no input for choosing the layer, training target or correction method, saw no motor fault and received no subsequent trial of its own candidate to revise.

The [solver](../scripts/rw_edit.py) used those gains on the first answer token only. It increased the relative scores of the letters representing half correction versus reversed correction. The four differences are D−E, D−C, B−A and C−E. The first equals the sum of the second and fourth. Applying the shared normalization gains, multiplying each target by a scalar and solving the joint ridge system therefore produce an update of rank at most three **before BF16 rounding**. The 24,508,449 changed entries relative to Q1 count stored differences, not independent choices. This bound applies to this step and does not bound the complexity of behavior the model can express. The one remaining error was full correction. Its letter was different from the reverse-correction loser used by the solver.

We reloaded four frozen checkpoints. The training columns measure top-choice accuracy and mean logit gap between the winning and losing letters. The next two columns give mean negative log probability per token of the earlier Astra programs under the unhinted prompt, using each correct preceding token. Lower is better. This checks two particular reference strings and cannot establish general coding skill.

| Editor | Fitted choices | Letter gap | Sensor program loss | Motor program loss | Unhinted shifted successes |
|---|---:|---:|---:|---:|---:|
| Base Qwen | 0/16 | −0.45 | 1.067 | 1.097 | 3/24 |
| Q1 | 15/16 | 2.48 | 1.055 | 1.103 | 3/24 |
| Q1 plus Astra gains | 16/16 | 4.54 | 1.047 | 1.106 | 3/24 |
| Q1 plus unit gains | 16/16 | 5.97 | 1.052 | 1.120 | 3/24 |

All four retained 24/24 original successes unhinted. The unit-gain arm uses the same Q1 keys and teacher-defined directions. This isolates the incremental contribution of the chosen gains. The training questions are reused. There was no fresh Astra request or Qwen weight update in this diagnostic.

## Causal interventions on the robot

Both faults are external. A sensor shift changes observations and an actuation shift changes the executed X motion. There is no known corrupted weight inside the original controller. We can identify which components of [Astra's earlier successful repairs](autonomous.md) causally affect success. Other repairs may work too. This question differs from localizing the origin of a fault, or finding an internal Qwen layer to edit.

We reconstructed the original Astra programs and checked the resulting tensor hashes. We then independently restored the original matrix or bias while leaving the other stored values unchanged. Each subset ran on the same 12 paired initial scenes per fault. Every subset retained 12/12 original successes for each fault.

| Shifted success | Unchanged | Matrix alone | Bias alone | Both |
|---|---:|---:|---:|---:|
| Sensor, first layer W0 and b0 | 3/12 | 9/12 | 11/12 | 12/12 |
| Motor, X output row W2 and b2 entry | 0/12 | 12/12 | 12/12 | 12/12 |

Adding the matrix change to the sensor bias change rescued one further scene. Adding the bias change to the matrix change rescued three. On the motor panel either change sufficed. Removing either from the combined patch alone would miss this redundancy. Saturated scores cap the possible joint effect. The sample is too small to infer universal necessity.

## Does giving Qwen the location help?

Every model received the same architecture, tensor summaries, numerical instruction grammar and four paired practice observations per fault. We used one greedy generation per prompt with thinking disabled and a 384-token limit. The test scenes were separate from practice. This isolates one-shot generation, without the earlier interactive inspection and revision steps. We suggested candidate locations without forcing compliance. In the swapped control we suggested the locations from the other fault. The recipe named both a site and a half-correction calculation. The copy control gave away the complete working solution. None of the hints represent unassisted performance.

For the Astra-assisted Qwen checkpoint, each cell gives (shifted successes, original successes) out of 12 each.

| Prompt | Sensor | Motor |
|---|---:|---:|
| No hint | (3, 12) | (0, 12) |
| Other fault's locations | (4, 12) | (0, 12) |
| Locations from successful patch | (4, 12) | (0, 0) |
| Locations and calculation recipe | Invalid | (0, 12) |
| Complete Astra program supplied | (12, 12) | (12, 12) |

The site hint moved the sensor edit from W2 to W0. Its one-scene gain also appeared with the swapped hint. For the motor fault the model set b2[0] to +0.84. Astra had set it to −0.1636864 and increased the corresponding row gain. The recipe instead called for adding −0.26, while Qwen added +0.006473. Correct tensor choice alone was insufficient. Every editor reproduced both complete programs. None returned a valid sensor recipe under the strict parser. Only the copy condition included the exact numeric answers.

One program per condition limits interpretation. The 544 simulation episodes comprise 16 practice episodes, 192 matrix and bias trials and 336 tests of 14 distinct generated policies across the two faults. Equal policy bytes within a fault share paired results. Four invalid replies across 40 prompts received no simulator scores. This is exploratory, with familiar fault types, new seeds, no independent robot lineage and no statistical claim of superiority.

## Research implications

[ROME](https://arxiv.org/abs/2202.05262) motivated testing causal interventions. [Hase et al.](https://arxiv.org/abs/2301.04213) found that causal tracing of factual representations was a poor guide to the most effective edit layer. Our robot experiment directly tests parameter subsets in closed loop. [Sim-to-Real Policy Repair](https://arxiv.org/abs/2612.17806) and [Targeted Repair](https://arxiv.org/abs/2611.31715) already study localized robotics interventions. This pilot establishes no priority claim.

For a stronger teacher comparison, give Astra development-only logs, the failed Qwen program, and measured counterfactual outcomes. Ask it to supply a repair and a minimally different failure, verify both, then directly edit Qwen at the tokens for tensor, operation, sign and value. Compare against unedited Qwen, uniform gains and an example in the prompt. Test on held-out axes, magnitudes and robot checkpoints with healthy no-op cases. Keep numerical execution separate from locating the target by additionally testing a fixed calculator. This is a proposed new experiment.

## Reproduction

Use the prepared server environments and frozen rw-001 files. The simulation script is CPU-only. The editor uses GPU 0. All writes require fresh output locations.

```bash
set -e
d=artifacts/cl-NEW
s=.venv-simrepair/bin/python
"$s" scripts/cl_sim.py "$d" prepare
"$s" scripts/cl_sim.py "$d" factorial
.venv-train/bin/python scripts/cl_editor.py "$d"
"$s" scripts/cl_sim.py "$d" models
"$s" scripts/cl_report.py "$d" "$d/results.json"
```
