# Which methods test whether Qwen can edit robot weights?

## Research question

Can a frozen, locally deployable Qwen read robot-policy evidence, select and parameterize a weight intervention, and improve deployment success without unacceptable losses on earlier conditions? Test any claim of beating a proprietary editor at matched observation access, robot interaction limits and numerical tools. Report language inference latency, generated tokens, GPU time, paid calls and training cost separately. Local inference avoids per-call provider dependence but still consumes compute.

The small pilot used an external program to choose candidate channels, solve matrix systems, validate programs, apply patches, run the simulator and enforce promotion. The model chose parameters or operators inside that interface. Neither a good numerical solution nor a Qwen checkpoint with changed weights by itself establishes editor competence. Include a fixed solver and an analytical correction wherever possible.

## Recommended experimental order

| Priority | Intervention | What a win would mean | Required control |
|---|---|---|---|
| 1 | Let the frozen editor inspect paired practice trajectories, tensor summaries and responses to reversible test interventions. Give every model identical numerical tools for diagnosis, direct bias correction, projections, low-rank updates and rollback. | Better attribution of failures and choice of operations | Same solver with fixed constants, plus observation-only and tool ablations |
| 2 | Train an open Qwen comparator on simulator-verified tool actions, then compare successful and unsuccessful edits from identical policy states. Include preservation failures, invalid programs and cases where doing nothing is correct. | Learned selection among repairs, beyond copying a scheme | Base Qwen with identical tools, supervised-only comparator, shuffled preferences, untouched task lineages |
| 3 | Test direct edits to pretrained Qwen. Compare current self, frozen parent and Astra choosing bounded residual or channel changes to the same target. Evaluate each candidate on complete, fresh robot repairs. | A downstream gain attributable to changes in the editor | Equal-budget random proposals, parent-conditioned identical prompts, unchanged checkpoint and activation-only intervention |
| 4 | Use verifiable rollout rewards for policy optimization of the editor only after validating the evaluator. Add matched decoding and termination controls. | A further improvement over action imitation | Equal tool, seed and simulator budgets, held-out tasks and policy families |
| 5 | Freeze all editor weights, runtime, prompts and tools. Compare on unfamiliar robot checkpoints without persistent learning. | Evidence of deployment transfer | Matched original Qwen and proprietary references, no teacher call during open deployment |

Priority reflects the value of each comparison for diagnosing the current failures. Direct, gradient-free Qwen editing remains the main intervention. Supervised learning, preference optimization and RL would require separate training runs. They have not been shown to work in this robotics study. Ranking models by a single pooled score across heterogeneous settings would conceal failure modes.

[Tool Use and Reasoning are Key to Weight Space Programming](https://arxiv.org/abs/2612.27474) supports testing numerical tools and inference budgets in open models, though its models were larger than our Qwen. [Can WSP Replace GRPO?](https://arxiv.org/abs/2612.25872) cautions that apparent reasoning gains can reflect improved completion and parsing. Track valid edits, successful edits conditional on validity, and unconditional success per assigned trial. [OpenWSP](https://arxiv.org/abs/2611.36676) already names a benchmark for LLM-weight tasks. We keep Robo-OpenModel as this repository's name. [EDIT](https://arxiv.org/abs/2612.14417) demonstrates fault correction on locomotion policies and motivates a future out-of-family test.

## Why keep random edits?

[Self-WSP §5 and Appendix C](https://arxiv.org/html/2611.28833v1) compared both random search with acceptance and many individual perturbations. Matched search was competitive on GSM8K and weaker on MATH500. [Targeted Repair, page 4](https://arxiv.org/pdf/2611.31715v2) tried random and sign-reversed edits to the robot itself. The former did not consistently help. Those are different interventions on different networks. We found no comparable random-weight comparison in [ALTER](https://arxiv.org/html/2612.16706v1), [Patch](https://arxiv.org/html/2612.10458v1), [Sim-to-Real](https://arxiv.org/html/2612.17806v1) or [WISP](https://arxiv.org/html/2612.29333v1). Randomized initial states, perturbation times or dynamics do not constitute a weight-edit control.

Use random search as a falsification test only. Sample the same allowed tensors and operators, match the number of valid proposals, scoring queries, selection rule and cumulative budgets, and report realized norms. For each selected mechanistic edit, also test equal-size alternative channels and sign reversal with identical observations. The earlier random2 trial randomized only channels at the same layer and scale. It cannot answer whether full random search would match recursive search.

## Suite boundaries

- [ALTER](recursive-results.md) supplies two tasks in one policy family. Its original agent had seven tools. Our restricted experiments test narrower decisions.
- [Sim-to-Real repair](simrepair-lift.md) inspired a separate simulator experiment. It uses an independently trained behavior-cloned actor. No real robot, exact author checkpoint or published headline comparison is implied.
- [SmolVLA repair, WISP, Targeted Repair](suite-assets.md) require further assets. WISP synthesizes a network from scratch with no reward feedback to the editor. Keep it as a separate transfer test. Count one family per independently implemented setting.

## Future promotion and analysis

Before a new experiment, assign disjoint training, selection and final families and declare tolerances. Use paired new-skill and source-preservation outcomes. For exploratory selection, require a strict gain in one objective and no regression in the others. Include all failures, apply an independent confirmation gate, and report uncertainty by task and independent editor run. Do not retroactively change the previous strict target-gain rule. Permit a noninferiority claim only with explicit margins, adequate sample sizes and uncertainty estimates. Distinguish an open deployment from a development process using Astra. Release readiness requires passing this protocol on unseen families. No current checkpoint qualifies.
