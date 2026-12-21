# Execution handoff

**Latest direction:** [direct-editor-protocol.md](direct-editor-protocol.md) is authoritative. Directly patch pretrained Qwen; compare Astra/base/edited Qwen; conventional training is a control. Set up the current study with `configs/direct-qwen-study.json` and `wsp.direct_study` plan/doctor. Remaining priority is verified native robot assets, audited tool access, exact candidate serving and nested development/final execution. The training-first handoff below is historical comparator work.


**Current research design:** [reusable-editor-method.md](reusable-editor-method.md). Train Qwen offline, compare ordinary successful-action SFT with the proposed matched-state preference extension, then freeze each evaluated release. Intended settings: SmolVLA repair first, WISP synthesis second. Direct Qwen self-editing is deferred. The [novelty audit](novelty-audit-2026-12-20.md) explicitly credits prior agent training and learned editors; novelty depends on evidence, not the choice of Qwen/LoRA/reviewers.

New training groundwork is a standalone paired-evidence validator/exporter, not a connected collection or preference-training pipeline. Same-state branching, paired robot rollouts, preference training and WISP-native multimodal execution remain required. The legacy two-target JSON configs still name BC and SmolVLA and must not be described as WISP-ready.

**Current order: SmolVLA first.** Use `configs/smolvla-pilot.json` for the first real base-Qwen → update → rerun cycle. BC and π0.5 are deferred; their assets no longer block the SmolVLA pilot. Keep the full two-paper configuration for the later comparison.

## Ready

- Bounded tensor patching, deterministic promotion and cumulative edit budgets.
- Real OpenAI-compatible Qwen worker/reviewer calls and recorded feedback loops.
- Train-only action validation, assistant-target masking and a Qwen LoRA training command.
- Two-benchmark campaign scheduler, held-out task partitions, architecture-training folds and reviewer-assisted collection comparison.
- Bounded engineering worker/reviewer supervisor that refuses to manufacture missing assets.
- CPU tests and real cached-Qwen synthetic integration exercises.
- Isolated training environment installed; one-step synthetic Qwen LoRA save/load/serve/replay verified. This is not a robotics-trained editor.

## Blocking real paper experiments

1. Resolve the SmolVLA/SO-101 paper checkpoint, simulator and normalization assets first. Author-linked sources checked so far do not establish complete availability. See benchmark-audit.md. Defer BC and Weightsmith installation until the first SmolVLA cycle works.
2. Build the SmolVLA adapter using docs/adapter-contract.md. First reproduce unchanged-policy nominal and shifted behavior, and document deviations from the original method.
3. Replace placeholder task/failure families and grouping IDs in `configs/smolvla-pilot.json`. Supply the actual tensor whitelist, checkpoint digest, asset manifest and adapter command. Validate whole-family train/validation/test isolation. Other configurations may remain blocked during this pilot.
4. Profile a single real rollout and a single Qwen request. Choose context length, edit limits, episode budgets and GPU placement from measured memory/latency; the defaults are a pilot configuration, not demonstrated capacity requirements.
5. Run the base-Qwen and training-data phases. If self-generated accepted examples are insufficient, add more **training** tasks or a configured teacher; never borrow final evaluation data. Current synthetic Qwen smoke attempts did not produce an accepted action and are not training evidence for robotics.
6. Install the isolated training environment, train the editor, verify saved adapter identity and then run updated validation and the locked final comparison.

Exact original-editor reproduction additionally needs access to the original frontier editor configuration. Without that, report a common-harness Qwen substitution study and keep published numbers separate from locally measured controls.

## Confirmatory study beyond the core pilot

Implement simple output/calibration correction and gradient-based policy repair controls, measure effects across adequately powered independent editing runs, and perform preregistered clustered/paired inference. For a pure reviewer-filtering effect, use a common recorded candidate pool and equal-sized datasets; the implemented collection ablation changes later trajectories. Audit cross-architecture adapters and report any hand-coded architectural knowledge. No result establishes novelty or superiority merely because the code runs.

All campaign and supervisor output directories must be new. There is no automatic continuation of a partially completed research campaign. Failed pre-final runs may be repaired and restarted under a new frozen protocol; post-final repairs are blocked to protect evaluation integrity.

## Recursive-editor preparation amendment — 2026-12-20

Completed parent-adapter continuation support and a one-step real Qwen continuation using synthetic evidence. Prepared a standalone version/promotion registry and a bounded direct LoRA-B patch primitive; see `editor-generations.md` for their precise trust boundary. Neither is an autonomous recursive campaign yet. Next integration work must reserve budgets before launch, generate evaluator-bound development artifacts, serve each exact candidate, and wire proposal/rollback into a bounded outer scheduler. Final testing happens only after the outer loop is sealed; repeatedly invoking the existing full campaign is not a valid recursive scheduler.

The cached SmolVLA-LIBERO checkpoint passes CPU loading, normalization and BF16 identity-round-trip checks. Its provenance remains separate from the blocked SO-101 paper target. The optional typed patch engine is standalone and needs runner/preflight integration and cumulative-budget review before deployment.
