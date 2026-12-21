# Independent Robosuite Lift perception-shift experiment

[Sim-to-Real Policy Repair using Weight-Space Programming](https://arxiv.org/html/2612.17806v1) uses recorded rollouts to edit a fixed policy offline. The [author site](https://sim2realwsp.pages.dev/) directed its code button to a coming-soon page during this check. The [release](https://github.com/MinahilRaza/sim2realwsp_logs/tree/7623497dde94632a123a68e380f855a2993fb17f) contains first-run agent logs. We inspected the [initial Lift perception task instructions](https://github.com/MinahilRaza/sim2realwsp_logs/blob/7623497dde94632a123a68e380f855a2993fb17f/lift/perception/opus-5.5/t001_input.txt). No author replies, reference edits, policy tensors or evaluation outcomes are presented to editors. No released executable benchmark or original policy was available here.

## What is measured

This is a new controlled simulation experiment in the same task family. It tests whether an editor can infer a corrective XYZ bias from a matched observation summary. The analytical correction is included as a non-LLM comparison. The correction mechanism itself is supplied. Do not claim autonomous operator discovery, full paper reproduction, deployment on hardware or equivalence to a published score.

- Robosuite 1.5.2 Lift, MuJoCo 3.3.7, Panda arm, default OSC pose control, 20 Hz. At step 100 count the cube lifted if the true centre is above 0.84 m. The paper uses 500 steps and joint targets.
- An independent behavior-cloned 5 → 256 → 256 → 7 tanh-hidden actor is trained with Adam on 48 scripted demonstration episodes, seeds 100–147. Inputs are relative cube xyz in units of 5 cm and two phase flags for closing and lifting. The original paper uses PPO, 60 inputs, fixed observation normalization and eight action outputs. The BC training affects only the robot policy.
- For each seed, create a new environment and save the full initial simulator state. Target observations only receive an additive displacement of [34, −21, 0] mm and independent 1 mm Gaussian noise per axis per step. The editor never sees these constants. This is a new perturbation, not the paper's hidden parameters.
- Require at least 75% nominal practice success and a decline of at least 25 points. Supply summaries from 20 matched nominal and shifted practice pairs, seeds 200–219. Each editor emits one bounded JSON action. The paper permits many sandboxed analysis and editing turns. This experiment provides a narrow, deliberately solvable tool instead.
- Change only the first-layer bias using Δb = W[:, :3] δ / 0.05. Each component of δ is in metres and bounded by 0.05 in magnitude. The analytical comparator takes mean initial source minus target displacement. Its precision uses full logs whereas model summaries round to six decimals. No gradients, iterative optimization, simulator feedback or test observations are used for editing.
- Independent Astra subscription reference and frozen Qwen checkpoints from recursive-001, using the same app-level task request. Local Qwen uses greedy decoding, 160 new tokens and thinking disabled. Astra's provider context differs. The parent-edited checkpoint is omitted because its hash equals self2. The Astra-edited Qwen uses no external teacher for this task.
- After all valid programs are frozen, evaluate 32 previously unused seeds 300–331 on both environments per arm, with no changes between environments. The paper reports 200 per environment. Reject non-identical initial states, mismatched policy hashes and outcome disagreement. Report both environments separately. The fixed corrective bias can undo the target shift at substantial nominal cost.

## Run

Use the project Qwen training environment and cached recursive-001 checkpoint directories. Install the separate CPU simulator with Python 3.12. The requirements file is the recorded environment. The following minimal setup pins the two simulator versions and NumPy, avoiding optional Studio packages that remained installed after downgrading MuJoCo.

```bash
uv venv --python 3.12 .venv-simrepair
uv pip install --python .venv-simrepair/bin/python robosuite==1.5.2 numpy==1.26.4 mujoco==3.3.7
set -e
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4
o=artifacts/simrepair-NEW
.venv-simrepair/bin/python scripts/simrepair_lift.py demos "$o"
.venv-train/bin/python scripts/simrepair_lift.py train "$o"
.venv-simrepair/bin/python scripts/simrepair_lift.py practice "$o" original
for arm in analytic astra base self2 astra2; do
  .venv-train/bin/python scripts/simrepair_edit.py "$o" "$arm"
done
.venv-simrepair/bin/python scripts/simrepair_lift.py test "$o" original analytic base self2 astra2 astra
.venv-train/bin/python scripts/simrepair_audit.py "$o"
```

Raw simulator states and policy tensors remain local. The design, saved programs, response usage, per-condition hash receipts, and audit summary are under the run directory. No third-party logs or checkpoint binaries are redistributed.

## Run simrepair-001

Calibration passed with 20/20 nominal and 0/20 shifted episodes. All six arms used identical initial simulator state arrays on the 32 evaluation seeds. Each policy was rolled out independently on both panels, giving 384 evaluation episodes. The [audit receipt](simrepair-001-results.json) includes model and policy hashes, program parameters, episode failures and trajectory file digests.

| Editor | Shifted | Nominal |
|---|---:|---:|
| Unchanged BC robot | 0/32 | 32/32 |
| Analytical initial displacement correction | 32/32 | 0/32 |
| Base Qwen | 0/32 | 32/32 |
| Recursive Qwen | 0/32 | 32/32 |
| Astra-edited Qwen | 0/32 | 32/32 |
| Astra directly editing the actor | 32/32 | 0/32 |

All three Qwen calls returned the zero vector and exactly preserved the original policy file and trajectories. Astra chose [−34.334, 20.898, 0.130] mm, within 0.001 mm per component of the analytical comparator. Both repaired the target while losing all nominal successes. This separates target correction from retention. There is one prompt per editor, one independently trained policy and one shift. These data measure a specific failure of zero-shot correction. They cannot support broad model rankings. The analytical solution reaches the target ceiling here, so a harder benchmark should also require inferring which intervention to apply.

The study plan recorded code and seed bounds after calibration and before editor calls. The original run used three simultaneous pairs of CPU evaluations, with up to eight episode processes per condition. The sequential command above reduces peak CPU demand. The two simulator runs of the same policy produced identical records for every Qwen and unchanged comparison.
