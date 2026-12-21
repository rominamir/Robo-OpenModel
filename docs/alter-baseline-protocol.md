# ALTER baseline registration and execution boundary

ALTER (*Learn, Then Edit*, arXiv:2612.16706) is now a separately authorized baseline setting. It supplements the SmolVLA/WISP study; this registration does not rewrite an existing frozen experiment. Its official source is pinned to commit `770e482888011db216801645a3971f4627831254`, with a digest of all 114 tracked file contents in `configs/alter-baseline.json`. Readiness is audited with:

```bash
.venv/bin/python -m wsp.alter_baseline plan
.venv/bin/python -m wsp.alter_baseline doctor
```

The commands read local configuration and source/artifact hashes. They never run downloaded Python, start a model or simulator, call an API or launch an experiment. Doctor exits 2 and reports `fresh_execution_ready: false` while the execution layer is absent, even when declarations are populated. File presence and matching hashes do not authenticate outcomes, prove asset completeness or verify a sandbox. The source identity inventories tracked files only; untracked code and installed dependencies need a separate runtime audit. Reported setup-evidence hashes describe already recorded artifacts, not a fresh run.

## What each evidence track can support

1. **Official CPU toy checks:** verify numerical library behavior on synthetic matrices. These establish implementation checks, not robotics results.
2. **Released-record analysis:** recompute statistics from the authors' published per-episode records. This is secondary analysis of existing evidence, not fresh rollouts and not a Qwen result.
3. **Published-program replay:** apply the released fixed programs to the prescribed robot policy and evaluate newly generated episodes. This tests reproduction of fixed repairs, not an LLM's ability to discover a repair.
4. **Fresh editor comparison:** run isolated new Astra, original-Qwen and directly edited-Qwen sessions through the native tools and evaluate their submissions on matched held-out episodes. Only this track measures the proposed editor comparison.

The original paper editor is GPT-6 Astra. Our available `gpt-6.3-astra` route is a different version and must be labeled a reference adaptation. Replaying an original program invokes no Astra model. The existing one-scalar Qwen load-smoke checkpoint is not a useful selected editor release and must not enter the research arm.

## Separate the two weight changes

ALTER begins with a pi0.5 base policy and robot LoRA S learned for a new task. The editor changes that robot update without gradient fitting to improve retention. Our intervention separately modifies the **pretrained Qwen editor's own weights** without gradient training, selected on development evidence. The same resulting Qwen is frozen across final tasks. Robot LoRA learning is a baseline asset-production step, not a substitute for the direct-Qwen intervention.

Use the official native constraints: seven tools (`kernel_exec`, `probe`, `rollout`, `notes_append`, `notes_read`, `budget`, `submit`), admissible edits to the prescribed 130 robot modules, rank limits and special time-MLP rules. Preserve the submitted-policy selection rule and native single-editor interaction. Do not silently add the SmolVLA advisory-Qwen reviewer to ALTER. Engineering workers/reviewers remain separate from experimental agents.

The upstream author limits are 200 practice episodes, 15 probes, 150 kernel runs, 120 tool calls and four hours. These are recorded reference limits, not a complete new-study resource registration. Native charging excludes schema/refusal and infrastructure failures from some practice charges; actual resource consumption and retries must still be recorded separately. Register overall model-call/token/time limits, repetitions, failure handling and discovery costs before fresh execution. Matched native limits do not imply equal compute.

## Isolation and valid comparisons

Every fresh editor receives the same robot starting checkpoint/adapter, allowed observations, tools, practice pool and budget. Preserve the native permitted S/O4 starting references and practice-frontier information from the original brief. Hide the published solution programs, selected solution hyperparameters, author session transcripts, final records and other arms' results. Public source contains answers; fresh agents must not browse the checkout README or programs directory. The original brief is allowed input, not unrestricted repository access.

The outer Qwen editor also cannot inspect final outcomes or select a checkpoint using them. Separate development, selection and final cohorts by task/failure family and policy lineage. The engineering team's familiarity with released tasks means replay on those tasks is replication, not strong unseen-family transfer. A transfer claim requires independent tasks not used in outer selection or prompt development.

Fix editor identities, prompts, baseline assets, simulator/normalization, rollout seeds, stopping and submission rules before final evaluation. Publish all attempts, invalid submissions and infrastructure failures. Never replace missing model output with a known paper program and count it as a model-discovered repair. Apply any fallback only when registered and matched across arms.

## Native scientific analysis

Preserve ALTER's native estimand: learning gain **L** on the new task relative to base policy v044; guarded retention **R** as the equal-weight mean of tiers a, b1, b2 and c; tier d separately. For native frontier comparisons, freeze the reference arms before fresh editor outcomes and retain the prescribed frontier construction. Use paired layout/initial-state clusters **within each task**, recomputing the paired estimates/frontier in bootstrap draws.

The generic `wsp.comparison_analysis` equal-task/target-preservation estimator is not a drop-in reproduction of these native statistics. Any conversion needs an explicitly labeled analysis adaptation. Before using the upstream analysis, independently require complete matched episode coverage: its statistics module can pair an intersection and report unpaired counts, which must not silently permit selective missingness in our fresh comparison.

Report fresh Astra-minus-base, Astra-minus-edited and edited-minus-base differences using consistent native outcomes and uncertainty. Keep new-task success and old-task retention separate; a single averaged score may conceal forgetting. Report valid-program rates, all costs and confidence intervals. No equivalence, novelty or off-the-shelf competence claim follows from setup, synthetic checks or secondary analysis.

## Required assets and missing integration

`ARTIFACTS.md` defines the needed native bundle: pi0.5 v044 base; a pinned robot starting adapter; LIBERO-PRO perturbations; practice/held-out plans and layouts; practice baseline outcomes; probe sets and generated per-module input moments; kernel inputs; native environment lock; and independently reviewed policy/action normalization and adapter. Some inputs, including per-module moments, must be regenerated; not every runtime dependency is hosted.

The upstream harness explicitly omits four real-session pieces: a hot-swap equivalence check, worker launcher/supervisor, the job producing S's baseline probe records, and the isolated model driver enforcing session wall time. These must be implemented and verified rather than replaced by fake clients. Our direct-Qwen outer development/evaluation loop is an additional integration requirement. The current plan/doctor is not that executor.

Use isolated environments; the source's documented full setup uses a 40 GB GPU, while this server has separate approximately 32 GB GPUs. Profile a bounded native policy load and simulation worker before choosing concurrency. Two GPU memories cannot simply be added. No root sandbox deployment or global dependency replacement is implied by the CPU checks.

Primary sources: [paper](https://arxiv.org/abs/2612.16706), [official code](https://github.com/lzrbit/ALTER), [asset contract](https://github.com/lzrbit/ALTER/blob/main/ARTIFACTS.md), [harness contract](https://github.com/lzrbit/ALTER/blob/main/harness/README.md), [released files](https://huggingface.co/datasets/lzrbit/ALTER).

## Recorded setup evidence

The separate manifest pins the actual CPU-test/example logs and secondary-analysis receipt/download manifest from `artifacts/alter-reproduction-001`. It pins release revision `34349f603323864809f3b44d037432250d21ef9c`. Doctor reports these artifact hashes separately from fresh-session readiness. The underlying report retains the secondary-analysis evidence label and zero fresh robot/editor runs; no published result is reassigned to Qwen.
