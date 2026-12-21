# Astra reference readiness and novelty boundaries

Audited 2026-12-20. This is an access and protocol audit, not a completed reference-model experiment. Initial review was read-only. The lead subsequently performed one bounded Codex subscription access probe; its sanitized receipt was independently inspected. No paid Platform API call, credential extraction, or authentication-file inspection was performed.

## Verified access versus missing evidence

| Item | Evidence and status |
|---|---|
| Documented reference model | OpenAI documents `gpt-6.3-astra`, with Responses and Chat Completions endpoints. This verifies a catalog identifier, not this account's entitlement. |
| Local CLI | `codex-cli 0.171.0`; help exposes model selection, image inputs, JSON events, output schema, ephemeral sessions, and sandbox controls. These flags do not establish a valid research harness. |
| Local authentication | Sanitized `codex login status` reports ChatGPT login. Its raw output was not retained in this report. |
| Public local configuration | Configured model is `gpt-6-astra`, reasoning effort `medium`. That is not the requested `gpt-6.3-astra` reference. |
| Public cached catalog | Local `models_cache.json` lists `gpt-6.3-astra` among its model slugs. Only top-level keys and Astra model names were inspected. A catalog entry is availability evidence, but is not a successful inference request. |
| Process environment | `OPENAI_API_KEY`, `OPENAI_BASE_URL`, `OPENAI_MODEL`, and `AZURE_OPENAI_API_KEY` were absent; only presence was checked. Other processes may have different environments. |
| Exact model access | One Codex subscription request selecting `gpt-6.3-astra` succeeded: exit 0, schema-valid response. This demonstrates that the selected route responded, but does not independently verify the provider's immutable model snapshot. |
| Existing integration | `wsp/agents.py` sends text-only Chat Completions requests with JSON response format, temperature, seed, and `max_tokens`. Astra parameter compatibility, multimodal observations, research tool parity, and complete usage capture are unverified. |
| Run budget and revision | No campaign spend cap or immutable Astra snapshot has been verified. Record the provider-returned model identifier and run window; do not invent a dated snapshot. |

Sources: [official Astra model reference](https://developers.openai.com/api/docs/models/gpt-6.3-astra), [official changelog](https://developers.openai.com/api/docs/changelog), and [official authentication guide](https://learn.chatgpt.com/docs/auth). The authentication guide distinguishes ChatGPT subscription access from Platform API usage; a subscription login is not a general-purpose API credential.

The available Codex subscription is a possible future execution route, subject to a separate validated research adapter. Do not reuse this engineering agent's conversation, repository access, or accumulated project knowledge as a scored benchmark trial. Do not extract cached credentials to turn subscription access into an API transport. A fair CLI experiment would need fresh isolated sessions, explicit model selection, identical allowed tools and observations, enforceable budgets, and auditable usage. API token prices cannot be treated as observed subscription cost. Report unavailable token or billing measurements as unavailable.

### Observed subscription access probe

The [sanitized receipt](../artifacts/astra-access-probe-001/receipt.json) records one request on 2026-12-20 at 23:27 UTC, with 15,868 input tokens, 15 output tokens, and zero reported reasoning-output tokens. Only `agent_message` item events were observed; this is not proof that tool access was technically disabled. The probe is explicitly marked `research_evidence: false`. It establishes a usable keyless subscription route for the requested alias, while benchmark isolation, matched tools, native robotics integration, and snapshot verification remain unresolved. Input overhead should be accounted for when comparing costs and budgets.

## Reference roles in the two baseline works

| Baseline | Original editor | Our Astra role |
|---|---|---|
| WISP | ChatGPT Astra 6.3; ASPIRE uses the same model and observations, but edits controller code. WISP edits a neural policy. | Original-family reference only after matching the native protocol and documenting model/version differences. |
| Patch, Don't Retrain | Claude Opus 5.5 in T3 Code for every agent; builders propose direct robot-weight edits and independent checkers review claims. | Additional reference editor under the common protocol; Astra is not this paper's original editor. |

Primary sources: [WISP, section V](https://arxiv.org/html/2612.29333v1), [Patch, Don't Retrain, section III](https://arxiv.org/html/2612.10458v1). WISP's architecture synthesis and image/sensor feedback differ from patching an existing SmolVLA policy. Consequently a SmolVLA adaptation must be labeled an adaptation, not an exact reproduction of WISP. Reward/success labels must not leak into the WISP editor's feedback if claiming its native protocol. Preserve each baseline's stopping and final-policy rules.

## What the study should compare

The inner operation is robot-policy weight programming. The outer operation directly changes Qwen's pretrained checkpoint weights, without gradients or a prerequisite trained adapter, to improve its ability to perform that inner operation. A checkpoint is promoted using downstream robotics editing results on development tasks. The final Qwen checkpoint is then frozen and evaluated on untouched tasks. Task-specific robot patches remain expected; the reusable artifact is the task-independent editor checkpoint.

The main editor arms are unchanged Qwen, direct-weight-edited Qwen, and Astra 6.3 under matched tools, observations, robot initial weights, episode budgets, and proposal budgets. Include budget-matched random Qwen edits and a frozen outer proposer control. Ordinary fine-tuning can be a separately labeled control. A single comparison to a closed model does not establish that direct edits improve Qwen; paired unchanged-versus-edited Qwen is essential.

Distinguish Astra as an evaluation reference from Astra as an outer patch proposer. If Astra proposes Qwen edits, disclose that supervision and its costs. Evaluate Qwen-proposed recursive updates separately before claiming autonomous self-improvement. The final evaluation must not update Qwen, tune prompts, select checkpoints, or return hidden evaluation outcomes to a proposer. Review-set reuse also requires a predeclared budget to limit adaptive overfitting.

For each trial retain model identity, checkpoint hashes, baseline commit/assets, prompt and tool protocol, observation modality, seeds, proposal/rollout counts, final policy identity, success and preservation metrics, latency, available token/cost measures, and failed or rejected proposals. Use repeated runs and paired uncertainty estimates. Report both equal-budget performance and actual resource use; token equality alone does not equalize capability or computational cost across model families.

## Novelty assessment

Directly editing an LLM's weights is established prior work. [Sparks of weight-space programming](https://rikiyat.github.io/blog/weight-space-programming/) reports a frontier model editing Qwen for mathematics. [Self-WSP](https://arxiv.org/html/2611.28833v1) studies Qwen proposing its own updates and solving mathematics with the updated model. Rebranding that recursive loop or replacing a closed editor with Qwen is not, by itself, a defensible novelty claim.

The narrower candidate contribution is directly editing a reusable open editor checkpoint to improve **downstream robot-policy weight programming**, with transfer across held-out tasks and both robotics protocols, independent review, and a measured frontier-reference gap. The inspected sources establish adjacent components; they do not establish that this exact downstream objective has already been demonstrated. This is a bounded literature finding, not proof of priority or a novelty guarantee. Recheck related work before a first/novel claim and require positive transfer evidence before claiming an off-the-shelf capable editor.

## Gates before calling the reference experiment ready

1. Use the observed Codex subscription route or separately validate another route; preserve the requested/returned model identity and disclose that no immutable provider snapshot was verified.
2. Validate request parameters, structured-output handling, images, tool execution, termination, retries, and usage records through the same research adapter used by the comparison arms.
3. Declare inference/spend limits and how unknown subscription costs are reported. No unbounded campaign should launch from a model name alone.
4. Acquire and verify baseline assets, evaluation environments, and task splits; mark adapted protocols explicitly.
5. Run fresh-context trials with independent promotion review and sealed final evaluation. Engineering worker/reviewer sessions are not experimental replications.
