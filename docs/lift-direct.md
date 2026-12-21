# Can a direct edit teach Qwen to repair a sensor shift?

## What Astra did in the earlier run

Astra saw a position-swap description and a small menu of activation previews from Q1 on ALTER. It saw the parent's two target successes and three preservation successes, plus the previous patch, but no Lift examples. There were six allowed layer and scale combinations. They produced three distinct candidate programs. The outer model could choose a combination without writing arbitrary weights. Its choice multiplied 16 preselected columns of layer 23's MLP down projection by 0.25. Independent comparison against Q1 confirmed every one of the 65,536 changed BF16 values. The change affected only the ridge coefficient of the proposed robot program, from 0.15 to 0.05, on that prompt.

It is misleading to describe that experiment as Astra teaching Qwen to repair Lift. It measured transfer from an unrelated development task. Direct Astra solved the earlier Lift shifts by estimating the sensor bias. The Qwen versions emitted zero. See the [previous authorship comparison](recursive-results.md) and [initial Lift study](simrepair-lift.md).

## What changed here

Start with the untouched Qwen3.5-9B editor. Keep the same independent Robosuite Lift robot actor and a narrow first-layer bias intervention. All physical interaction is simulated. Four development shifts have paired, initially identical source and target scenes. An isolated Astra subscription call per case receives only summaries of eight practice pairs and returns a bounded numerical vector. Each vector must equal the difference of the two displayed initial XYZ averages and produce 8/8 shifted successes with improvement over the unedited actor. All four passed. Nominal retention was 2/32. This target-only supervision can reward destructive overcorrection. It is used in exploratory experiments only.

Astra supplies verified examples. A deterministic solver computes the Qwen parameter update. This differs from having Astra author a Qwen patch. The formula arms use a human-defined operation vocabulary and analytically derived supervision checked against the same actions. They get the benefit of external arithmetic. No gradient optimizer, LoRA training on Qwen or online teacher is used.

### Direct update

For each answer token, feed the unedited prompt and only the preceding answer tokens. Capture a key k at the input to the final layer 31 MLP down projection. Let y be the teacher token and j the highest-scoring alternative. The desired residual shift is along the corresponding difference of output head rows, multiplied by Qwen's final RMSNorm gains. With the residual scale temporarily held fixed, choose its magnitude to close the logit gap plus a margin of five. Positions already above this margin receive a zero target shift. Prefixes are teacher-forced during construction. Free generation on a fresh prompt is the deployment test.

With keys K and desired shifts V stacked as rows, solve the following regularized regression in example space.

    ΔW = Vᵀ (K Kᵀ + λ I)⁻¹ K
    λ = ridge × average squared key norm

The implementation uses a linear solve. The step is added to one pretrained tensor, rounded to BF16 and checked against the original for L2 displacement at most 12 and maximum absolute change at most 0.25. Everything else stays frozen. Low rank describes the floating-point correction before rounding. A low-rank update can change tens of millions of stored entries. This family has its own limits, distinct from the earlier sparse experiment. The saved safetensors file contains the complete replacement tensor. Loading requires the identical original checkpoint.

The method draws on the idea of associative matrix updates in [MEMIT](https://arxiv.org/abs/2210.07229). The local output contrast and robot evaluation here are independent choices. No novelty or exact reproduction claim is made.

| Intervention | What it isolates |
|---|---|
| Raw, hint | Unmodified model with and without an explicit subtraction instruction |
| Joint | One solve with a 0.03 ridge factor on four Astra programs |
| Rank one | Leading singular component of that update |
| Shuffled | Opposite-shift labels paired with each input |
| Iterated | Three solves at ridge 0.001 with refreshed keys and logits. The ridge and pass count change together. |
| Formula, reversed label | Select an operation using correct or inverted supervision |
| Dual | Three solves on both positive and negative bias conventions, using a fixed order of options |
| Balanced | Follow-up after discovering order sensitivity, using four option orders in development |

The iterated numeric arm changes 43,820,477 BF16 scalars with L2 displacement 4.815. This is iterative fitting to the teacher's demonstrations. It does not constitute recursive self-authorship.

## First transfer panel

New shifts, same actor and prompt template. The three shifted cases each use eight fresh paired trials. A fourth case has no shift or noise. Nominal measures performance applying each shift-specific robot patch back in the original condition. The no-shift case asks the editor to generate a fresh correction for a healthy policy.

| Method | Shifted /24 | Nominal /24 | No shift /8 |
|---|---:|---:|---:|
| Original robot | 5 | 24 | 8 |
| Base Qwen numeric | 5 | 16 | 8 |
| Base with hint | 0 | 5 | 8 |
| Rank one | 1 | 24 | 8 |
| Shuffled | 0 | 5 | 0 |
| Joint | 10 | 5 | 0 |
| Iterated numeric | 24 | 8 | 5 |
| Base formula, plus equation | 0 | 5 | 8 |
| Dual formula, plus equation | 24 | 8 | 8 |
| Direct Astra | 24 | 8 | 8 |
| Analytical | 24 | 8 | 8 |

[Full initial evidence](lift-edit-results.json) includes 1,120 evaluations across all controls. Two invalid decisions in the single-convention formula arm on the healthy case produced no evaluations. The original parser could also accept a list containing one field pair. A stricter independent JSON-object replay agreed with all symbolic decisions, including invalid decisions. The first replay checker incorrectly treated matching invalid outputs as disagreements. The corrected checker compares invalidity as well as validity.

A score of 24/24 can conceal a wrong component. On the first new shift the iterated editor gave +12.088 mm on the y-axis where Astra prescribed −12.088 mm. Its response to a healthy case included a spurious 17.322 mm component also present in a development example. These are reasons to test more situations instead of declaring a transferable skill.

## Equation and prompt controls

In the ordinary interface the actor bias update adds W times the correction. In the minus interface it subtracts that term. Both refer to the same physical shift. The evaluator negates the chosen correction in the minus condition so the compiler always applies the same physical convention. For nonzero shifts the correct operation must therefore switch between source minus target and target minus source. A program can choose zero when appropriate.

On the original option order, dual chose all six correct operations over three nonzero shifts and two conventions. Base chose three. Reversing the menu order dropped dual to three correct. A constant choice would also score three. The observations motivate the independent follow-up below. One case tested twice is still one case.

## Eight additional shifts

The [challenge](lift-challenge-results.json) reused the frozen editors on eight additional shifts. Each had eight paired scenes. These are exploratory within-task results. The numeric arms output the three corrections directly. Formula selection uses an external calculator and has an easier output space.

| Editor | Shifted /64 | Nominal /64 | Mean correction error, mm |
|---|---:|---:|---:|
| Original robot | 1 | 64 | 40.18 |
| Base Qwen numeric | 1 | 32 | 57.60 |
| Iterated numeric | 25 | 4 | 35.59 |
| Direct Astra | 64 | 1 | 0.11 |
| Analytical | 64 | 1 | 0 |
| Base Qwen formula | 0 | 1 | 80.36 |
| Dual formula | 64 | 1 | <0.001 |
| Dual with reordered options | 0 | 1 | 80.36 |

Changing only the menu order flipped all eight dual decisions. The initial perfect numeric result also failed to extend to this panel. The analytical control solves the shift using the supplied pairs, so there is little evidence here of a need for an LLM for this particular calculation.

## Withheld option orders

For the [order experiment](lift-order-results.json) the balanced patch started from the untouched model. It used the same four development shifts, four menu permutations and both sign conventions, yielding 32 supervised prompts. Three solves changed 38,190,248 BF16 values with L2 displacement 6.551. We tested two withheld orders on four further shifts. Both orders place zero in the middle. The table gives correct decisions out of four per column. The last columns count successes across all four variants of the same 32 scenes. There are only four distinct shifts.

| Editor | Order 1 + | Order 1 − | Order 3 + | Order 3 − | Correct /16 | Shifted /128 | Nominal /128 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 0 | 4 | 4 | 0 | 8 | 64 | 0 |
| Dual | 4 | 0 | 4 | 1 | 9 | 72 | 0 |
| Balanced | 4 | 1 | 3 | 4 | 12 | 96 | 0 |

No invalid programs occurred. The original robot scored 2/32 shifted and 32/32 nominal. The analytical correction scored 32/32 shifted and 0/32 nominal. Even a perfect unconditional inverse shift can damage an unshifted input. The editor and the permitted robot intervention both need controls. These results do not qualify any checkpoint for deployment.

## Next decision

Prioritize Qwen editing. Compare the current final-layer solve with a multi-layer update using preservation prompts that penalize changes to healthy decisions. Vary ridge and pass count separately. Include no-op cases, alternate representations, equivalent equations and wrong-label controls. Freeze all choices before testing a second actor and task family. Score exact editor decisions and worst-order performance alongside paired robot success. Separately compare a fixed robot patch with a gated correction only when an observable calibration signal is available at deployment. Give the same signal to every method and include a deterministic gate. Keep that distinct from the fixed-weight benchmark. A self-editing arm would require Qwen itself to propose its next editor update, with independent acceptance on development cases and a fixed budget.

## Reproduction

The [Lift environment](simrepair-lift.md) and original local actor are prerequisites. The study is pinned to the exact original practice-file hashes, model revision, prompts and simulator. Restore its actor and config before running the commands. First-stage files are exclusive writes. Keep original evidence intact. Use an isolated checkout with prepared inputs. Separate Astra calls require subscription access. Checkpoints, logs and source trajectories remain local.

```bash
set -e
p=.venv-train/bin/python
s=.venv-simrepair/bin/python
c=artifacts/lift-cases-001
d=artifacts/lift-edit-001
mkdir "$d"
"$s" scripts/lift_cases.py "$c"
"$p" scripts/lift_teacher.py "$c/cases.json" "$d/teacher" dev
"$s" scripts/lift_cases_eval.py "$c" "$d/teacher/programs.json" "$d/verified" --split dev
"$p" scripts/lift_editor.py "$d" dev
"$p" scripts/lift_patch.py "$d"
"$p" scripts/lift_contrast.py "$d"
"$p" scripts/lift_transfer.py "$d"
"$p" scripts/lift_teacher.py "$c/cases.json" "$d/reference" transfer
"$p" -c 'import json,sys,pathlib; d=pathlib.Path(sys.argv[1]); json.dump({**json.load(open(d/"transfer-programs.json")), **json.load(open(d/"reference/programs.json"))},open(d/"programs.json","x"))' "$d"
"$s" scripts/lift_cases_eval.py "$c" "$d/programs.json" "$d/evaluated" --split transfer
"$p" scripts/lift_verify.py "$d"
"$p" scripts/lift_results.py "$d" "$d/results.json"
```

Run the additional panels after the initial study.

```bash
ch=artifacts/lift-challenge-001
"$s" scripts/lift_challenge.py "$ch" prepare
"$p" scripts/lift_challenge_model.py "$ch" reference
"$p" scripts/lift_challenge_model.py "$ch" models
"$s" scripts/lift_challenge.py "$ch" evaluate
"$p" scripts/lift_challenge_results.py "$ch" "$ch/report.json"
o=artifacts/lift-order-001
"$s" scripts/lift_order_cases.py "$o" prepare
"$p" scripts/lift_order.py "$o" "$d" edit
"$p" scripts/lift_order.py "$o" "$d" test
"$s" scripts/lift_order_cases.py "$o" evaluate
"$p" scripts/lift_order_results.py "$o" "$o/report.json"
```
