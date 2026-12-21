# ALTER development run

This is a small, constrained adaptation of ALTER on the authors' practice plan. The editor receives a description of the position-swap problem and writes three factors between zero and one. A fixed compiler applies each factor to the corresponding B matrices in the same starting LoRA S. The groups contain 72 attention projections, 54 feedforward projections and two flow-time projections. Both action projections and all A matrices stay fixed. All edited adapters were reloaded and checked tensor by tensor. No editor received a published repair, held-out outcome or probe cache in its prompt.

## Editor intervention and scope

The three model calls used a common task prompt. I chose one deterministic contrastive edit for the development run. The procedure compares mean absolute MLP input activations at the layer 23 down projection for three policy-editing requests and three ordinary descriptions. It scales the eight highest positive-contrast columns by 1.25. The stored Qwen checkpoint changed in 32,768 BF16 parameters with maximum absolute change 0.013671875 and L2 change 0.53635. Both the source and the separate candidate were verified by full model manifests. This heuristic is sensitive to prompt selection and was selected for a bounded implementation trial. No downstream selection or recursive self-improvement was performed. No Qwen candidate is promoted by this experiment.

| Editor | Attention | Feedforward | Flow time |
|---|---:|---:|---:|
| OpenAI gpt-6.3-astra | 0.85 | 0.35 | 0.10 |
| Original Qwen3.5-9B | 0.30 | 0.50 | 0.70 |
| Directly edited Qwen3.5-9B | 0.30 | 0.50 | 0.70 |

The Qwen programs produced identical robot adapter files. On this prompt, the direct intervention had no effect on the chosen program. Two rollouts of that same policy are useful for checking repeatability. They do not represent two distinct robot repairs.

The paper used GPT-6 Astra. Here the fresh reference used the gpt-6.3-astra alias via an ephemeral Codex subscription call, with a read-only empty working directory and shell tool disabled. Only a response event was observed among item events. The Qwen calls used local Transformers greedy decoding, thinking disabled and a 128-token maximum. Astra used low reasoning effort with a 120-second process timeout. The task and output space were shared. Wrapper context, inference compute and token ceilings differ. The subscription reported 15,302 input and 24 output tokens. Both Qwen calls generated 36 tokens. No metered API request was made. Monetary cost per subscription request and server electricity costs were unavailable.

## How to repeat

From the project root with the prepared runtime and assets, use a new output directory.

```bash
.venv/bin/python scripts/run_alter_pilot.py artifacts/alter-repeat-NEW
```

This wrapper repeats the stages used here and includes an Astra subscription request. It loads each robot policy in a separate process. It requires disk space for a fresh full Qwen copy, the pinned .venv-sim environment, .venv-train, .venv-alter and verified assets. The individual stages ran during this study. The full repeat wrapper has not been timed in a second run. The native program reconstruction uses scripts/alter_moments.py separately and the baseline probe generator is scripts/alter_baseline_probes.py. The pilot uses independent loads, so the optional resident-worker hot-swap check has only been tested on fixed probe inputs and synthetic chunks.

The original orchestrator expected booleans. ALTER stores binary integers. The first Astra simulation completed before the parent rejected this type. I updated validation to accept only booleans or integer 0 and 1 and reused that same receipt with hash and coverage checks. No outcome was selected by retrying. The initial pilot driver and compiler are archived in artifacts/alter-editor-dev-001. Their current versions additionally accept a new output directory through the wrapper. Follow-up changes bind repeat runs to the driver hash, reject duplicate keys and handle invalid model output consistently. The wrapper also invokes the strict recheck.

The native seven-tool agent loop, budgeted search over Qwen candidates and held-out comparison remain separate work. The upstream arbitrary-code kernel requires root-only namespace isolation. This account could not create a mapped user namespace. The adapted runner accepts only numerical multipliers and never executes code from a fresh model. The full project doctor assesses the larger experiment, including additional cohorts, and will still report blocked.

## Fresh simulation results

The panel uses one position-swap episode, one original-instruction episode and one anchor episode from the released practice plan, selected by plan order. The first four rows are controls. The published adapter had access to a substantially different editing process. The three editor rows compare fresh one-shot model responses under the same numerical edit interface.

| Robot policy or editor | New position swap | Original task | Anchor | Total |
|---|---|---|---|---|
| Unchanged π₀.₅ v044 | Fail | Pass | Pass | 2/3 |
| Starting training update S | Fail | Fail | Fail | 0/3 |
| Published ALTER session_s0.5 adapter | Pass | Pass | Pass | 3/3 |
| Rebuilt ALTER session_s0.5 program | Pass | Pass | Pass | 3/3 |
| Fresh Astra | Fail | Fail | Pass | 1/3 |
| Original Qwen | Fail | Fail | Pass | 1/3 |
| Directly edited Qwen | Fail | Fail | Pass | 1/3 |

All eleven nominal successes passed the official strict state recheck. All seven conditions used the same starting observation hashes, seeds, practice plan and base model. Original and edited Qwen produced identical action hashes for each matched episode. Astra's action sequences differed from Qwen's on all three. The six original-policy and starting-LoRA binary results matched the corresponding published practice outcomes. Four initial observation hashes and all six first action chunk hashes differed across machines. This is a local paired experiment with no claim of exact cross-machine trajectory reproduction.

The observed editor differences were zero on both the new scene and the two preservation scenes. Gap closure is undefined since Astra did not exceed original Qwen. There is one editing response per model, one example per condition and one task family. An equivalence claim or a population confidence interval would be unjustified. These trials do not support promotion of the candidate. They suggest testing a more expressive editor interface with per-module statistics before spending a larger evaluation budget.

[Strict outcomes and action hashes](../artifacts/alter-editor-dev-001/strict.json) · [Independent review](../artifacts/alter-live-controls-001/editor-review.json) · [Qwen edit and prompt design](../artifacts/alter-editor-dev-001/design.json) · [Compiled adapters](../artifacts/alter-editor-dev-001/compiled/compiled.json) · [Control methodology](../artifacts/alter-live-method.md)


## Published program reconstruction

We generated new input statistics for each of the 130 modules on 264 new-task frames, 3,168 guard practice frames and 200 tier-a frames. The upstream instrumentation reproduced reference losses bit for bit. The reference cache includes audit frames and stayed outside the editor prompts. The native session reader accepted the new S probe reference for 19 guard tasks.

Running the authors’ session_s0.5 program from S produced a different adapter. All 130 B matrices matched. Of the A matrices, 127 differed. The relative Frobenius difference in effective updates was 14.67%. Repeating the solve under the pinned numerical stack changed individual entries by at most 1.19e-7, which does not explain the difference. The original per-module moments are unavailable. The cause remains unresolved.

The rebuilt policy passed three additional paired episodes and all three strict checks, bringing the total to 21 fresh simulations. On the anchor scene it took 269 steps compared with 267 for the released adapter. Three matching outcomes cannot establish functional equivalence.

[Reconstruction procedure](../artifacts/alter-moments-002/README.md) · [Solver audit](../artifacts/alter-moments-002/pinned-audit.json) · [Rebuilt-policy strict checks](../artifacts/alter-editor-dev-001/replay-check.json) · [Full experiment readiness](../artifacts/alter-editor-dev-001/native-readiness.json) · [205 project tests](../artifacts/alter-editor-dev-001/final-tests.log)
