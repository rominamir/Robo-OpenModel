# Robotics WSP benchmark audit

Checked 2026-12-20. This is a source and asset audit, not an experimental reproduction. The project directory initially contained only the supplied brief. No paper checkpoint or robotics environment was present there.

## Decision

Use **Stranghöner BC repair** and **Koterov SmolVLA repair** as the two intended studies. Both are currently **blocked for exact reproduction**: a complete author-linked checkpoint/environment/harness bundle was not located in the inspected primary sources or targeted searches. Do not replace missing assets with toy policies and label the output a paper reproduction. An independently reconstructed task must be labelled `independent_reimplementation`, with deviations recorded before running agents.

Absence from this search is not proof that the assets do not exist. Paper licenses do not establish checkpoint, dataset, or software redistribution/training rights.

## A. BC repair: Stranghöner et al.

Primary source: [Repairing Robot Policies with Weight Space Programming](https://jstranghoener.github.io/blog/robotic-weight-space-programming/), research blog, 2026-11-11.

Verified protocol: frozen visual backbone, editable 335,111-parameter MLP; three cameras; 200 existing demonstrations accessible to the editor; 25 evaluation rounds of the same 100 practice episodes; final paired evaluation on 500 unseen episodes. The blog includes GPT-6 Astra and other frontier editors. It reports one editing run per model/experiment and success-metric exploits. No new demonstrations is not equivalent to no demonstrations.

Required integration assets still unverified: exact pretrained checkpoint and observation normalization; modified tray environment; original prompts/tool budgets; practice/test seeds; complete original editing harness. Preserve the original score for reproduction and add a separately reported stricter physical success measure for the new study.

The upstream [OCBench repository](https://github.com/seohongpark/ocbench) is public and identifies an MIT license. It provides Gymnasium-style CPU and GPU environments, pixel variants, data generation, and training implementations. Its default branch is `master`. This is underlying infrastructure, not the modified WSP experiment. [Repository license](https://github.com/seohongpark/ocbench/blob/master/LICENSE).

Integration acceptance: checksum the author/reimplementation assets; verify observation/action conventions; reproduce nominal and shifted unedited-policy behavior; lock the environment before Qwen evaluation. Obtain or reconstruct the modified assets before declaring this adapter ready.

## B. SmolVLA repair: Koterov et al.

Primary source: [Patch, Don't Retrain](https://arxiv.org/html/2612.10458v1), 2026-12-07. The article identifies CC BY 4.0 for the paper.

Verified: Claude Opus 5.5 agents repair a SmolVLA SO-101 grasping policy. Branching builders, separate checkers, persistent experiment memory, and a library of 30 strategies already exist in this work. The reported 15/60 to 49/60 improvement uses one seed. Full/LoRA fine-tuning comparisons and broader architecture tests are planned validation, not established results.

Still unverified: official experiment repository; exact trained checkpoint; SO-101 MuJoCo scene and miscalibration; action normalization and flow-noise settings; strategy library; prompts; split seeds; runnable evaluation scripts; asset licenses. [LeRobot](https://github.com/huggingface/lerobot) alone does not supply this paper's trained policy and scene.

Integration acceptance: checkpoint and simulator provenance, equivalent baseline failure, deterministic replay with fixed flow noise, explicit editor permissions, and locked final placements. A single-agent Qwen implementation changes the harness; compare the same team structure for both base and updated Qwen and separately ablate reviewer contributions.

## C. Reserve: targeted pi0.5 repair

Primary source: [Weight-Space Programming for Targeted Repair of Robot Foundation Models](https://arxiv.org/abs/2611.31715), current v2 title; [full paper](https://arxiv.org/pdf/2611.31715).

Verified: Claude Opus 5.5 edits pi0.5 in RoboTwin 2.0; targeted near-silent action-expert units; paired held-out scenes and random/sign-reversed controls. Some tasks fail to improve. This is a valid later target, not a guaranteed easier fallback.

The upstream [RoboTwin repository](https://github.com/RoboTwin-Platform/RoboTwin) exists with an [MIT software license](https://raw.githubusercontent.com/RoboTwin-Platform/RoboTwin/main/LICENSE). Exact paper checkpoint/configuration, task-specific fine-tuned basket checkpoint, patches, prompts, and complete experiment harness remain unverified. A generic pi0.5 checkpoint is insufficient: embodiment, action conventions, normalization assets, and task training must match.

## D. Additional relevant study with released logs

[Sim-to-Real Policy Repair using Weight-Space Programming](https://arxiv.org/html/2612.17806v1), Raza et al., 2026-12-11, is relevant prior art omitted from the original brief. It tests frontier editors on Robosuite manipulation policies and real Spot tasks, using logged nominal/deployment trajectories. Its repair protocol prohibits additional environment rollouts during editing and caps code executions/turns. This differs materially from online edit-test loops and must not silently share that protocol.

The paper links [official agent logs](https://github.com/MinahilRaza/sim2realwsp_logs). The repository contains prompts and agent/tool transcripts, first run per setting; it does not establish availability of the trained checkpoints or runnable modified simulator. No repository license was visible in the inspected root listing. Treat logs as research evidence; do not automatically ingest them into a distributable training dataset without resolving usage rights. The [project page](https://sim2realwsp.pages.dev/) was inaccessible to the web tool in this audit.

This could become an alternative second benchmark if its assets become available, but it is not currently certified runnable.

## Novelty boundary

**Already demonstrated or proposed in the inspected literature:** direct robot weight repair; writing controllers into unused neurons; frontier-model builder/checker teams; persistent memory; structured reversible patches; random/sign-reversed controls; testing multiple architectures; offline rollout-based repair. These cannot alone support a novelty claim.

**Candidate contribution, to test:** train an open Qwen editor on verified repair trajectories, remove the frontier teacher, and measure whether its editing skill transfers between BC and VLA policy families under matched information and rollout budgets. Use architecture-held-out training as a distinct experiment, not a claim inferred from training on both families.

Further candidate: compare ordinary successful-trajectory training with reviewer-filtered training and with evidence that includes failed edits and controlled reversals. Hold teacher data volume, Qwen size, prompts, tools, reviewers, and budgets fixed. Evaluate on untouched robot checkpoints and failure instances. Improvement of a robot checkpoint within one run is not evidence that the editor learned.

This is a scoped novelty assessment, not proof of priority or a comprehensive literature search. Before publication, expand searches for open-editor distillation, learned weight programming, and cross-architecture robot repair. WSP is fast-moving; date and archive that review.

## What unblocks real runs

For each of at least two studies, record and verify: source revision; paper version; environment files; policy checkpoint checksum; normalization/configuration; legal use of assets; allowed observations; original/editor prompts; editable tensors; inference precision; split definitions; success checker; original policy evaluation; hardware requirements. Install the simulator and policy, run baseline smoke episodes, then use repeated Qwen editing trials. Failed preflight must stop the campaign with missing-asset details, never synthesize results.

## E. Additional alternative: weightsmith / RoboLab pi0.5

The author-owned [weightsmith repository](https://github.com/adeeb10abbas/weightsmith) is a stronger integration candidate than the asset-incomplete targets above. It contains editor tools, task configurations, evaluation code, prompts, edits, results, and a paper manuscript. Its associated work is **Distilling Instructions into Weights: Closed-Form Edits Fix a Robot Policy's Misreading**, Ali-Adeeb Abbas and Esmaeil Seraj. The [citation file](https://github.com/adeeb10abbas/weightsmith/blob/main/CITATION.cff) identifies an author preprint with arXiv forthcoming; no assigned arXiv ID was verified. The [repository PDF](https://github.com/adeeb10abbas/weightsmith/blob/main/paper/main.pdf) was downloaded and its title/authors checked. This is its own study, not the Coelho/Solowjow pi0.5 paper or either selected BC/SmolVLA study.

Its [setup instructions](https://github.com/adeeb10abbas/weightsmith/blob/main/docs/SETUP.md) specify pinned OpenPI/RoboLab, Isaac Sim 5.0 / Isaac Lab 2.2, a pi0.5 DROID joint-position checkpoint, and layer-split editable weights. Declared requirements are approximately 60 GB disk, at least 24 GB GPU memory, and roughly 22 GB for one evaluation lane. The reference configuration uses RTX 3090s and a CUDA 11.8 PyTorch build. Therefore compatibility with this project's RTX 5090s needs a separate verified environment change; do not blindly assume reference pins work. [PyTorch's Blackwell support announcement](https://pytorch.org/blog/pytorch-2.7/) identifies CUDA 12.8 builds for that architecture.

Concrete source pins from the [setup script](https://github.com/adeeb10abbas/weightsmith/blob/main/scripts/setup_deps.sh):

- OpenPI: `aa6420561529593114160d05e5ad155792b272f3`, plus the repository's patch.
- RoboLab: `0aef241fb088ca21bb4ebd24448940ed56620d17`, plus six repository patches.
- Checkpoint: `gs://openpi-assets-simeval/pi05_droid_jointpos`, with a [26-file hash manifest](https://github.com/adeeb10abbas/weightsmith/blob/main/third_party/pi05_droid_jointpos.sha256).

Asset spot-check: the 4,540-byte `assets/droid/norm_stats.json` was retrieved successfully from the checkpoint bucket and its SHA-256 matched the published manifest: `57ce9956f9e07d65f8a8205aabec72d436a2c8927f53edb40c7a77b14a5a90c7`. This verifies that small asset only. The full checkpoint, simulator assets, installation, and original-policy episodes were not downloaded/run in this audit. Repository software is MIT; dependencies and model weights have separate terms.

Assessment: **credible runnable alternative pending installation and validation**, not certified runnable here. Its BF16 layer export and rich inspection interface need a dedicated adapter; the present single-file NumPy patch path is not sufficient. A documented target amendment could select this as one robotics study, but it would not satisfy the requirement for two studies by itself. Existing targets/configurations were not changed. Keep transferred published edits out of blind Qwen baseline evidence.

## Additional novelty qualification: editor comparisons and strategy transfer

[From Diagnosis to Repair: An Empirical Study of Weight-Space Programming](https://arxiv.org/html/2612.14947v1), Schmeisser et al., already compares GPT-6 Astra with open-weight editors including Qwen3-VL-8B on classification repairs. It also tests giving Gemma an analytical strategy derived from another editor: success is limited and does not reliably transfer between datasets. This is prompted strategy guidance, not evidence of learned robotics-editor transfer through Qwen fine-tuning. Nevertheless, “use Qwen instead of a frontier editor” and “transfer an editor's strategy” are insufficient standalone novelty claims.

The weightsmith paper also evaluates robot edits across tasks and distinguishes autonomous editing from operator-assisted construction. Therefore cross-task robot-patch transfer is not itself new. The narrower candidate contribution remains **training the open editor's parameters, removing the teacher, and measuring its ability to create new repairs on held-out robotics tasks and policy families**, with fixed reviewer/tool access and appropriate controls. Whether that combination is novel remains unestablished; cite both additional works and distinguish editor-learning transfer from transfer of one fixed robot patch.
