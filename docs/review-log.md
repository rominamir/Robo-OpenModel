# Independent implementation and method review

Reviewed 2026-12-20 by the benchmark/method reviewer, separate from the campaign implementation worker. Scope: `wsp/campaign.py`, `runner.py`, `agents.py`, `training.py`, patch validation, supervisor structure, and their relationship to the research protocol. This reviewer ran automated tests and inspected saved live-Qwen smoke artifacts. No robotics policy or Qwen training job was run by this reviewer.

**Final disposition:** R1–R5 and R9 have been corrected and reinspected. The common-harness implementation is suitable for continued integration work. Both paper benchmarks remain blocked on missing assets; no two-paper result or trained-editor improvement has been established. R6–R8 remain explicit scope/trust limitations rather than hidden claims of completeness.

## Findings at initial review

| ID | Severity | Finding | Required disposition |
|---|---|---|---|
| R1 | Critical | The trained adapter hash was recorded, but the updated endpoint was initially accepted by model name alone. A distinct name could still serve base or unrelated weights. | Bind the managed updated server to the exact exported adapter and pinned base, or require verified artifact attestation. A hash in a report alone does not establish what inference served. |
| R2 | High | Training admission initially accepted arbitrary JSON actions and arbitrary existing evidence files with caller-supplied success flags. | Validate patch syntax and bind acceptance evidence to task, benchmark, run, patch, parent, candidate, and reviewer. |
| R3 | Medium | Optional reference trials ran after final lock but were omitted from its methods list. | Lock every planned method before final evaluation. |
| R4 | Medium | HTTP retries were not counted separately; missing provider usage was recorded as zero; `extra_body` could override the configured output-token cap. | Track actual attempts and unknown usage, preserve configured caps, and avoid claiming complete token/cost accounting when unavailable. |
| R5 | Medium | Preflight/configuration exceptions occurred before the campaign error handler and could leave no status artifact. | Catch malformed-config/preflight failures and emit actionable blocked status when an output directory can be created. |
| R6 | Scope limitation | Common-harness actions are bounded flat-index patches with summaries and adapter-supplied evidence, not the papers' complete interactive code/inspection interfaces. | Declare a controlled bounded-action pilot and document interface/budget deviations; never claim exact paper reproduction from this alone. |
| R7 | Scope limitation | Output-correction and gradient repair baselines, norm-matched random edits, reviewer-training ablations, architecture-held-out training, inferential analysis, autonomous simulator code repair, and resume were not implemented at review time. | List them as planned capabilities in the protocol and status/README, not completed automation. |
| R8 | Trust boundary | Split isolation is enforced for supplied IDs/seeds, but valid lineage grouping and truthful adapter diagnostics remain the integration author's responsibility. The orchestrator and trusted adapter can access final data. | Restrict model-facing inputs; use a separate evaluator/container for stronger isolation; independently audit adapter and lineage manifests before research runs. |

## Resolution observed during review

R2 was repaired in the inspected code. Training now validates the action schema, requires an evidence hash, and checks task/benchmark/run identity plus patch/parent/candidate/reviewer bindings. This detects mismatched records; it does not authenticate evidence supplied by an untrusted third party or independently re-run simulator outcomes. Trusted generation and review of the evidence remain necessary.

R1 and R3 were repaired and reinspected: updated inference requires a managed LoRA server with the exported adapter path, matching base/revision arguments, and endpoint adapter-root metadata; training completion/data provenance is checked; optional reference is included in the final lock. Every adapter-directory file is now hashed, including configuration/tokenizer artifacts, and checked before final evaluation. This establishes the configured binding for a trusted local server, not adversarial remote-server attestation. Existing baseline/reference endpoints still require trusted deployment provenance.

R4 is corrected: inference records count HTTP attempts separately, mark responses with missing token usage, and restore the configured output cap after extra request-body merging. Reports explicitly warn that failed/retried requests can incur unreported usage; these are reported token totals, not complete billed-cost measurements.

R5 is corrected for campaign preflight exceptions: a newly created campaign directory receives a blocked status when preflight raises. Errors before campaign creation, such as a malformed CLI JSON file or an existing output path, remain ordinary command failures rather than fabricated campaign artifacts.

A later test identified R9 (high): `summarize()` initially aggregated final-test rows even when `research_evidence` was false or trial status was blocked. The repaired implementation requires completed status and explicit true research evidence. The original regression test now passes.

## Final executable scope

Architecture-fold configuration is implemented: `training_benchmarks` filters collection before training export, and minimum-example requirements apply only to selected training families. This enables a future BC-to-SmolVLA or reverse experiment once genuine assets are integrated; it is not evidence of successful transfer.

`training_review_mode` selects LLM review or deterministic-only gates during training collection, while validation/final runtime review remains fixed. This is a **reviewer-assisted collection** ablation: promotion changes subsequent trajectories. It is not pure offline filtering of a common candidate pool, which remains a distinct planned study.

A bounded engineering supervisor now runs implementation-worker and separate reviewer processes, tests fixes, protects registered files/success rules, starts a fresh campaign after repairs, and stops remediation after final-test lock. Its code was inspected here; supervisor-specific test hardening was being performed by the patch-engine reviewer and is not covered by this reviewer's 55-test snapshot below. It cannot manufacture unavailable paper assets or autonomously certify a scientific result.

Still unimplemented scientific/operational extensions include output-correction and gradient robot-repair adapters, norm-matched random controls, pure offline reviewer filtering, inferential/power analysis, arbitrary simulator integration, and interrupted-run resume. The README identifies the narrower executable pilot and the fuller intended study separately.

## Positive controls inspected

- Candidates are derived from the declared parent with bounded operations and tensor whitelists; actual stored changes and cumulative changes against the original checkpoint are checked.
- Original and candidate checkpoints are checked for mutation around adapter calls.
- Candidate promotion requires deterministic practice and selection gates plus reviewer approval for Qwen conditions.
- Final seeds are not included in worker/reviewer inputs constructed by the runner; evaluation-task attempts do not export training records.
- Episode accounting includes original/candidate and selection evaluations; adapter failures do not receive free simulator retries.
- Failed infrastructure raises a campaign blocker rather than generating fabricated results. Lack of improvement remains a valid trial outcome.
- Summary statistics are explicitly descriptive, with no significance or novelty claim.

## Validation actually run

Command: `.venv/bin/python -m unittest discover -s tests -v`.

Result at this review snapshot: **39 tests passed**. These cover patch constraints, immutable parents, reviewer rejection, episode budgets, final-seed withholding from model contexts, training provenance binding, held-out record rejection, and loss-mask boundaries. They use synthetic fixtures and do not establish simulator compatibility, actual Qwen competence, adapter loading, GPU fit, or reproduction of either paper.

After campaign tests were added, the same command ran **54 tests with one failure**, `test_blocked_or_smoke_rows_cannot_be_research_results`, identifying R9 above. Following its repair and a positive aggregation test, this reviewer reran the command: **55 tests passed**. Further supervisor tests added later should be reported separately with their own final run.

Saved live-Qwen evidence inspected: `artifacts/smoke-qwen-002/smoke-result.json` records two worker calls, two reviewer calls, two valid proposals, zero accepted patches, and 36 synthetic episodes. The original checkpoint was retained; target success remained 0.0. The artifact explicitly marks `research_evidence: false`. Reviewer prose contains numerical interpretation errors, reinforcing the need for deterministic gates. This verifies live endpoint/harness interaction, not successful repair, paper reproduction, or Qwen specialization. The earlier live smoke also had no accepted patches.

Final validation was subsequently expanded to **83 passing tests**, recorded in `artifacts/tests-final.log` and summarized in [validation-report.md](validation-report.md). This reviewer inspected the completed one-step Qwen LoRA provenance and updated replay artifact: training used one scripted synthetic example, saved an adapter, and the updated endpoint was served and replayed. Its two proposals again produced zero accepted repairs and no target-success improvement. This verifies training/export/serving plumbing only; it is not training on robotics repairs or a held-out generalization result.

`artifacts/paper-campaign-001/status.json` correctly records a preflight block for missing assets in both benchmark targets. No real paper trial is claimed.

## Release recommendation

Release as an auditable common-harness pilot with bounded engineering review and explicit asset blockers. Live Qwen interaction, one-step synthetic LoRA training, and updated serving/replay have been exercised; real paper evaluation and robotics-editor specialization remain unrun. Keep the full scientific workflow in `research-protocol.md` separate from the executable scope, and do not count synthetic fixtures as either required robotics benchmark. Novelty remains a hypothesis to assess through controlled experiments and a broader literature review.

## Recursive preparation review — 2026-12-20

Independent review found and fixed direct-editor admission trusting caller provenance: registration now replays the declared patch under fixed limits and compares candidate weight hashes. It also checks cumulative anchor displacement, frozen files, strict validation-only artifacts and historical artifact hashes. The reviewed implementation remains a standalone registry, not an autonomous recursive campaign.

An independent read-only reviewer found no blocker in the standalone BF16 bridge and reran its 12 tests successfully. Review covered stored-dtype rounding before budget checks, metadata/untouched tensor preservation, parent identity, exclusive publication and rollback on manifest publication failure. Runner integration remains outstanding. Root validation ran all 128 tests successfully in the training environment.

## Reusable editor and novelty review — 2026-12-20

Independent literature and methodology reviewers found substantial prior art for training open agents, learned editors, failure supervision and Qwen weight generation. The revised design credits those methods and treats ordinary successful-action SFT as a baseline. A proposed same-state intervention-preference extension must outperform data/compute-matched controls and demonstrate frozen-editor transfer; no novelty guarantee or empirical improvement is claimed.

The methodology review required explicit limits for threshold-defined preferences, trusted collector responsibility for truthful replay and pre-action context, and data-volume control when ablating retention labels. Those limitations are incorporated in the method and data-contract docs. WISP's no-success-label feedback and last-policy selection require a distinct native integration. Root ran all 144 tests successfully, including 16 new synthetic paired-data tests; real collection and preference training remain pending.

## Direct pretrained-Qwen study setup — 20 December 2026

Three delegated workers/reviewers implemented and reviewed full-checkpoint patching, study planning/readiness and Astra access. Independent review reran all 15 model-patch tests and all 13 study tests without failures. Root ran the complete suite: 172 tests passed in 3.168 seconds, no skips (`artifacts/direct-study-full-tests.log`).

The real cached Qwen manifest verifies 16 files and 775 tensors; no real checkpoint was patched. One bounded Astra subscription request returned valid JSON, explicitly recorded as access-only evidence (`artifacts/astra-access-probe-001/receipt.json`). Native image/tool parity and isolation remain unverified.

The saved direct-study doctor exits 2: 29 missing registrations/integrations plus two explicit executor blockers, with execution_ready false. Full model-byte binding and fail-closed readiness passed independent review. This is infrastructure validation, not a robotics baseline, learned improvement, novelty proof or running autonomous campaign.

## Executed setup follow-up — 20 December 2026

Setup execution with workers and independent review completed: all 190 tests passed (no skips), a real Qwen copy with exactly one controlled BF16 scalar edit loaded successfully, and both original/candidate GPU forward checks passed. Original files remained separate. The analysis CLI passed an explicitly synthetic check. These are infrastructure results, not an improved robotics editor.

The paired analyzer now enforces matched three-arm evidence and reports benchmark/condition-specific gaps with task-group uncertainty. Scientific execution remains blocked by native assets, integration, nested execution and registrations; no robot episodes ran and the Astra gap is unmeasured. See [complete execution report](setup-execution-report.md) for artifacts, review findings and remaining work. This updates the earlier 172-test setup snapshot.

## ALTER baseline setup and released-results reproduction — 20 December 2026

ALTER is now registered separately in `configs/alter-baseline.json`; its official repository and release are pinned. All 202 project tests and 12 upstream CPU tests passed. Seven published conditions (4,200 historical episode records) were reanalyzed with the native 10,000-draw paired cluster bootstrap, preserving original records and separately reporting strict-success sensitivity. An independent reviewer verified pairing/hashes and reran both analyses with identical output.

For the selected seed-1000 ALTER-R condition versus its starting robot LoRA, the author-native retention difference is +56.25 percentage points (95% interval [49.00, 63.25]); new-task success difference is -1.67 points ([-9.33, 6.00]). This is secondary analysis of the authors' data, not a new experiment or evidence of equivalence. It is not a Qwen result, a full frontier reproduction or evidence of cross-family transfer.

The actual readiness audit verifies source and recorded setup evidence but retains 20 missing registration/asset/integration checks and explicitly blocks fresh sessions. Native pi0.5 assets, runtime/harness components, isolation, new-session registration and direct-Qwen development integration remain necessary. No fresh robot episodes or editor sessions ran.

See [reproduction report](alter-reproduction.md), [baseline protocol](alter-baseline-protocol.md), [independent review](alter-review.md), and [setup receipt](../artifacts/alter-setup-validation-001/receipt.json).
