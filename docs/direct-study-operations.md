# Direct-Qwen study operations

The primary intervention directly changes selected pretrained Qwen language-MLP weights with bounded non-gradient patches. There is no prerequisite trained LoRA adapter. The resulting frozen Qwen proposes robot-policy edits across tasks; it does not modify its own weights during final deployment. SFT is a separate optional comparison. A matched random-edit control is required before confirmatory final evaluation.

The primary design uses a fixed Astra model to propose offline Qwen patches. This closed-model assistance must be disclosed. Astra's separate direct robot-editing reference uses isolated context and its own cost ledger. A frozen base-Qwen reviewer is advisory in matched repair comparisons. Deterministic evaluation controls promotion. WISP retains its native feedback and last-policy selection instead of inheriting the repair reviewer.

## What is executable now

```bash
.venv/bin/python -m wsp.direct_study plan
.venv/bin/python -m wsp.direct_study doctor
.venv/bin/python -m wsp.direct_study doctor --phase final
.venv/bin/python -m unittest tests.test_direct_study -v
```

`plan` emits the staged worker/reviewer specification. `doctor` performs local read-only artifact and configuration checks, prints JSON, and exits 2 while execution integration is absent. It never starts jobs, an endpoint, a simulator, or an API request. Even a fully populated configuration reports `execution_ready: false`: this module is not a research scheduler. `configuration_ready` only describes these local checks. Synthetic unit-test artifacts demonstrate validation behavior and cannot substantiate research results.

Use `configs/direct-qwen-study.json`, separate from legacy SFT campaign configurations. The initial configuration intentionally leaves unavailable assets, protocols, budgets, candidate checkpoints, cohort registrations and native endpoint verification unset. Do not replace these with guessed values or rename synthetic tests as research runs.

## Worker and reviewer gates

1. The benchmark integration worker acquires and pins source, configuration, policy, simulator and evaluation assets. An independent reviewer checks native tooling and fresh baseline evidence. SmolVLA repair comes first; WISP synthesis follows as a separate interface.
2. The baseline runner evaluates Astra and unchanged Qwen with matched within-benchmark tools, modalities and budgets. The evidence reviewer checks paired task identities and complete failure accounting.
3. The fixed outer proposer creates a direct Qwen patch. An independent patch reviewer validates the exact parent, original checkpoint, language-MLP whitelist, dtype and separate per-step and cumulative limits.
4. The nested evaluator runs the candidate Qwen as robot editor on registered development tasks, starting each robot trial afresh. A deterministic promotion gate uses robot outcomes, retention and invalid-patch rate. Reviewer opinion cannot replace those outcomes. Selection data chooses among development-approved candidates.
5. The release worker freezes one Qwen checkpoint and benchmark/cohort protocol before final outcomes. The independent release reviewer checks the entire checkpoint manifest and direct-edit provenance.
6. The paired runner evaluates Astra, base Qwen, frozen edited Qwen and the random control on sealed held-out tasks. No final feedback reaches the outer proposer or changes Qwen.
7. The analyst reports success, retention, invalid patches, all costs and absolute Astra gaps. An independent statistics reviewer checks paired task/run-aware uncertainty and exclusions.

The specified roles are a workflow plan, not running background workers. Native benchmark integration, nested development evaluation, budget reservation and endpoint identity enforcement still need implementation before a full automated study can run.

## Registration and evidence

The configuration requires development, selection and final task/lineage cohorts. Task IDs cannot repeat; lineage groups cannot cross cohorts. Register meaningful task-family and policy-lineage groupings before selection rather than splitting only seeds of the same task. The checker cannot infer scientific independence from names. Final tasks must remain unavailable to the outer proposer.

Each benchmark needs pinned file hashes and provenance, an executable adapter command, a native protocol artifact and an independent integration review bound to the protocol, assets and command. The review references fresh native baseline episode evidence. SmolVLA exposes fixed-architecture repair and paired evaluation. WISP exposes architecture writing, visual/sensor feedback, no explicit reward or success feedback to the editor, and last-policy selection. Models need verified image and tool interfaces; a text response alone does not establish parity.

The local checker verifies hashes and structure; it does not authenticate scientific outcomes or execute adapters. A successful executable lookup is not a successful integration test. Independent review and subsequent runner integration remain necessary trust boundaries.

Generate base and candidate manifests with `wsp.model_patches.checkpoint_manifest(directory)`. Its `sha256` is the canonical digest of every file hash; it also checks safetensors/shard-index agreement. Store manifests outside checkpoint directories. The doctor compares the full manifest against the actual checkpoint, including unlisted extra files. A final release must reference actual candidate bytes and bind the benchmark/cohort configuration; a hash-shaped string is insufficient.

## Access and budgets

The Astra endpoint requests `gpt-6.3-astra` through the available Codex subscription route. A separate pinned access-probe receipt records the bounded successful text call. It is not baseline evidence or native adapter verification. `provider_alias_recorded` explicitly acknowledges that this provider identifier is not an immutable snapshot; retain dated receipts and returned model identities. Codex's tool isolation and image/tool protocol parity remain unverified for research use. Configured command arguments describe a planned route, not an integrated research adapter.

Local Qwen endpoints require identity-bound verification. The edited endpoint must ultimately identify the exact sealed checkpoint rather than reusing the base model label. An API route, if used later, needs credentials supplied through a named environment variable and a positive authorized API dollar cap. No secrets belong in configuration or receipts. Subscription calls still consume finite model-call/output-token/time budgets even though this scaffold classifies them separately from metered API billing.

Register both per-trial episode/editor-call budgets and outer totals for candidates, episodes, model calls, output tokens and wall time before launch. The future executor must reserve and enforce these totals across workers, retries and reviewers; the doctor only validates their declaration.

## Comparison metrics

`reference_gap(base, edited, astra)` accepts success fractions in `[0,1]` and returns percentage-point gaps and improvement. Gap closure is `(edited - base) / (astra - base)` only when Astra exceeds base. Otherwise it is undefined. Negative closure and closure above one remain visible. These descriptive metrics do not supply confidence intervals, significance, causal attribution or evidence of novelty.
