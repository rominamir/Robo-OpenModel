# Self-WSP benchmark implementation

This is an independent implementation of the search in [Ling et al., Self-WSP, Appendices A–C](https://arxiv.org/html/2611.28833v1). It tests a language model editing itself for math. Success on math alone would give no evidence that the edited model can edit robot policies.

## Replaying the diagnostic

Use Python 3.12 and a dedicated environment with CUDA. The tested interpreter is `~/.venvs/vllm/bin/python`. The script uses Transformers for inference. Only the compiler and tensor masking component of XGrammar are used for decoding. Run from the repository root. Inputs stay under data/selfwsp.

```bash
uv venv --python 3.12 .venv-selfwsp
uv pip install --python .venv-selfwsp/bin/python -r requirements/selfwsp.txt
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6
py=.venv-selfwsp/bin/python
"$py" scripts/selfwsp_fetch.py
"$py" scripts/selfwsp_search.py artifacts/selfwsp-shuffled-NEW --n 4 --validation 8 --limit 512 --budgets 1
"$py" scripts/selfwsp_search.py artifacts/selfwsp-ordered-NEW --interface ordered --n 4 --validation 8 --limit 2048 --budgets 1
"$py" scripts/selfwsp_search.py artifacts/selfwsp-math-NEW --dataset math --n 4 --validation 8 --limit 1024 --budgets 1
```

The download script checks SHA256 for the [Qwen3.5-0.8B checkpoint](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17), [official GSM8K training split](https://github.com/openai/grade-school-math), [Takehi et al. math practice set](https://github.com/RikiyaT/lm_understand-logs/tree/main/exp8_math/practice), and [MATH-500](https://huggingface.co/datasets/HuggingFaceH4/MATH-500). The search uses MATH-500 question strings solely for duplicate exclusion. It never scores test data. The search records hashes for local model inputs and code in each output plan. Each destination must be new. Keep one run per GPU or reserve memory explicitly. The long-context settings may need smaller solver batches.

## Search mechanics

- The current checkpoint acts as editor with thinking disabled and solver with thinking enabled. Solver sampling uses temperature 0.6, top-p 0.95, top-k 20 and presence penalty 1.5. The answer parser discards pre-answer thinking and no reasoning text is saved. In a separate teacher control, `--frozen-author` loads a second copy of the unmodified Qwen checkpoint to choose edits while the proposed changes target the current solver.
- There are 318 editable decoder tensors. Each run assigns fresh opaque IDs. Ordered runs choose a layer then identify one or two tensors. Shuffled runs directly choose one or two tensors. After receiving statistics, sampled values and norms, the editor selects one or two edits using shape-derived constrained JSON. Changes wrap across the end of flat arrays, rows or columns. Only the seven registered operations are available. Projection subtracts the component along a selected column. Numerical expressions are compiled from five fixed formulas with no interpreter.
- Atomic edits check actual BF16 changes, finite values, the cumulative eight-million-value budget, repetitions, uniform whole-tensor scaling and no-ops. Both practice batches are evaluated with matched seeds. Neither may regress. A combined gain of one answer is needed in shuffled search and three in ordered search. Accepted weights immediately serve as solver and proposal model for the next attempt. Rejection restores the exact predecessor. Each round ends after 24 proposals, the valid budget, or patience of 8 shuffled or 6 ordered rejections.
- Each shuffled run also executes a paired random search, using the same valid-edit count per round and practice questions. This is a negative control for whether proposal content matters. The paper also separately screens 352 individual random edits. These two experiments answer different questions.
- Validation uses fixed questions and seed 11 across runs. Validation never reaches the editor. Only round endpoints different from the start are eligible. Sparse safetensors store complete replacements of changed tensors keyed by decoder layer. Load such a file with `--start PATH` under the same pinned base. Recompute the cumulative displacement against that base. This enables continued ordered search after shuffled selection.

## Paper-scale settings and limits

One default shuffled search uses 32 questions per batch, three valid budgets 4, 6 and 12 and 256 validation questions. One ordered search uses 128 per batch, four rounds of eight and 512 validation questions. Set `--budgets 8 8 8 8 8 8 8 8` for eight continued rounds. Each command is one seed. Complete paper-scale evidence would require repeated runs, continued selection, spot checks, frozen evaluation on the full GSM8K and MATH500 tests, and the prespecified statistical comparison. Search defaults to a 32,768-token cap. That cap is specified in the paper for testing. The original practice decoding settings could not be verified independently.

The paper did not identify the 2,378 excluded GSM8K questions in the material inspected. We use a deterministic shuffled substitute with 3,559 practice items and 1,536 reserved items. The downloaded math pool contains 7,275 examples and no exact strings matching this MATH-500 copy. Dropping duplicate training problems after whitespace normalization leaves 7,273 questions. This matches the size but does not establish the authors' exact IDs. The split and catalog RNGs, solver prompt, numeric GSM8K scoring, exact whitespace-normalized boxed MATH scoring, random count clipping, system wording, sampling for the editor, and grammar are implementation choices. MATH scoring does not check symbolic equivalence. Norm vectors are subsampled. The editor receives answer predictions and scalar summaries without the original response tails or hypothesis field. Expressions use a smaller whitelist. Duplicate rejection compares normalized edit records and cannot detect every equivalent program. These limitations preclude an exact paper reproduction claim.

## Observed diagnostic evidence

These are training-split measurements. Each row evaluates one valid proposal with seed 11 and two practice groups of four. Each group is smaller than either paper setting. The eight separate validation questions never enter proposal prompts. A rejected edit keeps the original validation score. A heavily truncated trial cannot support a useful accuracy comparison.

| Run and interface | Token cap | Changed BF16 values | Practice before → trial | Unfinished trial answers | Decision |
|---|---:|---:|---|---:|---|
| 003 GSM8K shuffled self | 512 | 1,035 | 0/8 → 0/8 | 8 | Reject |
| 003 GSM8K matched random | 512 | 3,670,080 | 0/8 → 0/8 | 8 | Reject |
| 004 GSM8K ordered self | 2,048 | 2 | 0/8 → 1/8 | 7 | Reject |
| 006 MATH shuffled self | 1,024 | 1,035 | 0/8 → 1/8 | 7 | Keep for continuation |
| 006 MATH matched random | 1,024 | 3,670,080 | 0/8 → 0/8 | 8 | Reject |
| 009 MATH recursive continuation | 1,024 | 2,059 cumulative | 1/8 → 0/8 | 6 | Reject |
| 010 MATH frozen teacher | 1,024 | 2,055 cumulative | 1/8 → 1/8 | 6 | Reject |

The recursive proposal on attempt 15 cleared the first 1,024 entries of the layer 0 MLP down projection. Its paired gains were −1 and 0. The frozen author's tenth proposal modified a normalization vector and a forgetting parameter vector. Its paired gains were −1 and +1. Neither qualified. The recursive arm discarded 14 invalid proposals, including one malformed response. The frozen arm discarded nine. Most discarded actions produced no stored change or rescaled a whole tensor. The checkpoint retained after these searches remained the one created in 006. Counts of changed BF16 values refer to candidate displacement from the original model, before rollback.

For GSM8K ordered, the proposal modified two entries of the layer 22 input normalization vector. Its gain of one was below the threshold of three. Both shuffled arms used the same seed across datasets, and the proposed self-edit was identical for GSM8K and MATH. Neither the dataset nor token cap is independently isolated by that comparison.

In MATH run 006 the model replaced the layer 0 input normalization and linear attention dt_bias vectors with their own tensor means. Independent comparison of the saved tensors against the original checkpoint confirmed 1,019 and 16 BF16 differences. The one parsed answer equaled the reference. The practice gate accepted the edit, but validation remained at 0/8 with eight unfinished responses. The matched random branch first proposed an invalid uniform scale and then a valid two-tensor perturbation.

For the continuation, both proposals target the same 006 checkpoint, whose changed tensor file has SHA256 c09f26a91d32ac12b40fe0f81a7610e7f9051bf91b2ff079d62919de0ac9e830. The solver is identical in both arms. The recursive proposal model is the changed checkpoint. The frozen proposal model is the original checkpoint. Seed 12 samples eight practice questions distinct from the previous eight and from the fixed validation group. The solver's starting records match byte-for-byte between the two arms.

```bash
for role in recursive frozen; do
  extra=()
  if [ "$role" = frozen ]; then extra+=(--frozen-author); fi
  "$py" scripts/selfwsp_search.py "artifacts/selfwsp-NEW-$role" --interface ordered \
    --seed 12 --start artifacts/selfwsp-006/self-0.safetensors --dataset math \
    --n 4 --validation 8 --limit 1024 --budgets 1 "${extra[@]}"
done
```

These commands describe settings. The exact earlier script versions are archived locally under the corresponding artifacts/selfwsp-NNN directory, with hashes in plan.json. For replication use the matching source. Run 004 used lexicographic layer order, corrected to numeric order before the two MATH continuations. The original instruction described the same model as solver and editor. A neutral prompt was used for both continuations. Later GSM8K parsing explicitly handles simple fractions. No prior results were rescored. The initial device-map setup failed before inference, resolved by explicitly placing the model on the GPU. Memory contention interrupted launches 005, 007 and 008 before scoring. Separate fresh runs replaced them.

The validation and practice evidence is too small and too heavily truncated to infer model quality. No official test results are reported. The temporary environment holds local data, trial summaries and sparse weights. No chain-of-thought records are exported.
