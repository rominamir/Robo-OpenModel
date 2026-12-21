# Independent ALTER baseline review — 20 December 2026

Scope: source, scientific design and local asset readiness. The user explicitly approved ALTER as an additional baseline; the earlier π₀.₅ deferral does not prevent this work. This review does not certify a completed robotics experiment.

## Source and fit

Reviewed official repository `external/ALTER`, commit `770e482888011db216801645a3971f4627831254`, including README, ARTIFACTS, harness README, native editor task brief, statistics module and paper-table driver. [Official code](https://github.com/lzrbit/ALTER), [paper](https://arxiv.org/abs/2612.16706), [release dataset](https://huggingface.co/datasets/lzrbit/ALTER).

ALTER is a suitable evaluation setting for the proposed open editor. Its robot policy first receives ordinary LoRA training; the LLM then writes a non-gradient program editing that robot LoRA. Our primary intervention directly changes Qwen's pretrained weights, and then freezes that editor. These are different parameter sets and stages. ALTER's training stage does not turn our Qwen intervention into SFT.

Three evidence levels must remain distinct: official synthetic software tests; secondary reanalysis/replay of published outputs; and fresh matched Astra/base-Qwen/edited-Qwen editor sessions followed by new robot evaluations. Published program replay cannot measure Qwen's ability to discover a useful edit. Published Astra results cannot substitute for a new matched Astra reference if tools, budgets, versions or tasks differ.

## Scientific requirements

Keep native inputs and restrictions: S and the O4 baseline, permitted input statistics, the practice pool and original seven tools. The native budget is 200 practice episodes, 15 probes, 150 kernel runs, 120 tool calls and four hours. A different pilot budget is allowed only as a separately labeled adaptation, fixed across compared editors. Equal budgets are not equal inference compute.

The native main outcomes are new-task learning L relative to v044 and tier-balanced retention R across a, b1, b2 and c; tier d is separate. The practice objective and held-out outcome definitions are different and must not be conflated. Native analysis also measures frontier gain against fixed reference arms. Its joint bootstrap resamples layout/init-state clusters within each task with matched multiplicities across arms. Our generic equal-task target/preserve analyzer does not automatically reproduce this estimand or resampling scheme. Retain the native analysis for reproduction and add paired editor contrasts with their assumptions stated.

Use multiple fresh editor sessions, identical initial robot checkpoints and matched episode plans. Separate Qwen development feedback from sealed final evaluation. A single edited Qwen must serve every final task; selecting a different editor per task does not establish a reusable editor. Retention and learning must both be reported, with incomplete/failed runs accounted for. Large episode counts on one new task do not establish transfer across independent task families.

Public README and submitted programs reveal the solution. Fresh runtime editors must receive only the registered native brief and permitted inputs, without repository README, published programs, held-out records or Qwen-development transcripts. The native brief itself intentionally contains S/O4 and practice frontier information; those are permitted baseline inputs. Research agents reviewing code are not fresh benchmark subjects. File/context isolation cannot prove absence of pretraining contamination; acknowledge public-benchmark familiarity.

## Runnable scope and missing integration

The official repository explicitly says real sessions still need four omitted pieces: (1) hot-swap versus fresh-load correctness check, (2) resident-worker launcher/supervisor, (3) producer of S's baseline probe records, and (4) agent driver enforcing segment and wall-clock limits. Fake gateway mode is an infrastructure test, not a robotics session. The harness also needs Linux root functionality for namespaces, chroot and seccomp; tool isolation must actually pass its canary checks.

README describes a 40 GB GPU setup, with approximately 12.3 GB per evaluation process and three processes per arm. This server has two separate 32 GB cards: the default three-process placement must not be presumed to fit one card. Sequential evaluation or a profiled placement can be declared, preserving episode budgets and noting timing differences. Published memory numbers are not local measurements.

Read-only cache inspection found no pi05 model directories in the top-level Hugging Face hub cache, including the required v044 model. The inspected langskill-tokens third_party directory contains LIBERO but not LIBERO-PRO. This is a scoped search, not proof that assets are absent everywhere. Sibling-project outcome files were not read or reused. The pinned base, exact perturbation/layout assets, released robot adapters/probes and runtime environment must be independently verified before new rollouts.

Code is MIT, with a noted Apache-2.0-derived LeRobot hook; third-party policy/data/assets retain separate licenses. Preserve unmodified official sources and license notices. The release's fix_after_download utility rewrites placeholder paths in metadata: retain original downloaded hashes and a separate local derivation record rather than calling normalized copies byte-identical release artifacts. Do not load historical agent reasoning logs into research prompts or datasets.

## Implementation and execution review

Independent review of the downloaded seven-arm subset verified 4,200 released rows, 600 unique and identical paired `(task_key, cluster, noise, episode_seed)` units per arm. Every strict-recheck row matches the raw record's episode ID, task, tier, cluster, seed, noise and arm. Strict reports cover exactly the raw-success rows, contain no reported errors, and their accepted counts match their summaries. No new episode was generated by this check.

The raw `success` field and stricter recheck outcome differ: for example ALTER-R has 469 raw successes versus 457 strict acceptances. They must be analyzed separately using the same rule in every arm. Native task/tier-weighted means independently recomputed from the released rows were:

| Released arm | Raw L (pp) | Raw R (pp) | Strict L (pp) | Strict R (pp) |
|---|---:|---:|---:|---:|
| Starting LoRA S | 53.6667 | -71.50 | 54.6667 | -70.00 |
| ALTER-R(0.3) | 52.0000 | -15.25 | 52.6667 | -14.75 |
| Session s0.5 | 50.6667 | -8.25 | 51.0000 | -6.50 |
| Session s3 | 30.6667 | -8.00 | 32.3333 | -6.25 |
| Session s4_a | 26.6667 | -4.00 | 27.3333 | -2.75 |
| Session s4_b | 29.3333 | -4.25 | 31.0000 | -2.75 |

These differences are relative to v044 within the same outcome convention. They are secondary estimates from authors' records, not our fresh Astra/Qwen comparison and not a full replication of every paper table. The seven-arm subset omits the full frozen frontier; it cannot establish the paper's frontier-gain claim. New-task and retention means are task/tier-weighted, not pooled 600-episode proportions. The reviewer independently reran both native 10,000-replicate bootstrap analyses from the receipt commands and obtained identical JSON outputs. Every saved artifact hash and the reproduction-driver hash matched the receipt. The raw ALTER-R-versus-S contrast is +56.25 pp retention (95% interval [49.00, 63.25]) with -1.6667 pp new-task change ([-9.3333, 6.00]); this is a secondary released-record contrast, not a Qwen result or proof of equivalence.

The final baseline doctor/config distinguishes evidence tracks and permanently reports fresh execution unavailable. Requested validation of native single-editor behavior, submitted-policy selection, permitted inputs, solution isolation and final-feedback isolation was implemented. Independently ran all 12 baseline unit tests: passed. Actual doctor verified the tracked source and both setup-evidence groups, reporting 20 unresolved configuration requirements and fresh_execution_ready false.

**Approved for the stated baseline inventory, CPU checks and secondary released-record analysis scope; no blocking findings for that scope.** Neither approval nor published evidence establishes readiness for fresh Astra/Qwen sessions, a new robot experiment, an improved open editor or a full-frontier reproduction. The reproduction script pins downloaded evidence and official source; its checks are not an authentication system for arbitrary hostile artifacts. Future scope extension requires native integration and renewed scientific review.
