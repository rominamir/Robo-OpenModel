# Setup asset audit — 20 December 2026

An independent setup worker rechecked primary sources and local configuration. **Neither selected paper currently has a verified runnable asset bundle in this project.** This finding blocks exact paper experiments, but not checkpoint-integrity tests, serving checks or analysis validation. It is a scoped availability finding, not proof that an unindexed release does not exist.

## Primary-source checks

| Study | Verified identity | Release finding |
|---|---|---|
| SmolVLA repair | Denis Koterov, Anukriti Singh, Kasra Torshizi and Pratap Tokekar, *Patch, Don't Retrain: Can LLM Agents Program the Weights of a Complex Robot Policy?*, submitted 7 December 2026, arXiv:2612.10458 | No author implementation/checkpoint bundle link located in the official abstract, v1 HTML or targeted title/author searches. |
| WISP synthesis | Ziqian Wang, Haoyang Wu, Fan Yang and Dmitry Berenson, *WISP: Dexterous Manipulation Policies from Scratch via Weight Space Programming*, submitted 17 December 2026, arXiv:2612.29333 | Official project page still labels code “Coming soon.” |

Sources: [SmolVLA paper metadata](https://arxiv.org/abs/2612.10458), [SmolVLA full text](https://arxiv.org/html/2612.10458v1), [WISP paper metadata](https://arxiv.org/abs/2612.29333), [WISP official project](https://um-arm-lab.github.io/wisp/).

The SmolVLA paper uses Claude Opus 5.5 in a builder/checker process. It repairs a fixed policy architecture and evaluates target behavior and preservation. Our Astra condition therefore is an added reference, not that paper's original editor. Required external artifacts remain the exact trained SO-101 checkpoint, simulator/scene configuration, normalization, flow-noise controls, prompts and tool implementation, strategy assets, and placement splits. Their identities and licenses must be recorded before a reproduction. [Paper, sections III–IV](https://arxiv.org/html/2612.10458v1).

WISP writes policy architecture and weights from scratch using visual and sensor evidence; its native procedure returns the last policy. It must not inherit the repair runner's reward feedback or best-score selection. Its project describes Astra 6.3 as the editor. Required external artifacts include the modified simulator, robot/object assets, network serialization and numerical sandbox, camera/sensor interface, trial reset distribution, original prompts and evaluation definitions. [WISP method](https://arxiv.org/html/2612.29333v1), [official interface description](https://um-arm-lab.github.io/wisp/).

## Local checks

Inspected `configs/direct-qwen-study.json`, the project file list, relevant Hugging Face cache directory names, and previous benchmark/SmolVLA readiness evidence. Both selected benchmark entries have `status: blocked`, an empty `assets` list and an empty `adapter_command`. No verified SO-101/WISP bundle appeared in that scope. This was not an exhaustive search of every server directory.

The cache contains many independently trained SmolVLA-LIBERO model directories. The previously loaded LIBERO checkpoint is explicitly different from the selected paper model; neither its existence nor prior CPU loading supplies a native SO-101 baseline. Directory names alone do not prove complete usable weights. No unrelated cached model or sibling-project result was substituted.

The available original-Qwen checkpoint manifest and Astra access receipt support local infrastructure checks only. They cannot establish robotics success, improvement from edited Qwen, or a measured Astra gap. No robot episodes, external author contacts, large downloads or model modifications were performed by this asset audit.

## Run gate and next action

The setup runner should preserve these external blockers rather than fabricate placeholder assets. Once an actual release or user-provided bundle is available, pin its hashes, source revision and licenses; validate action/observation conventions; run fresh unchanged-policy episodes; independently review the native adapter; then register task splits and trial budgets before editor comparisons.

A separately declared SmolVLA-LIBERO reimplementation could answer a different engineering question, but it would require a new explicit study identity and fresh evidence. It would not complete either requested paper baseline. This audit does not amend the selected benchmarks.
