# Self-WSP campaign scope

The [source study](https://arxiv.org/html/2611.28833v1) asks whether Qwen3.5-0.8B can alter its own performance on mathematics. Our robotics question uses Qwen3.5-9B to edit another network and evaluates that network in a simulator. Keep the two scoreboards separate.

## Implemented schedules

The stage runner builds from Tables 1 and 4–6. Run `python -m wsp.paper_selection` for a machine-readable plan. These are requested sample sizes for future runs. Consult [the reduced pilot](selfwsp.md) for actual results.

| Setting | Runs | Rounds | Practice per gate | Validation | Valid edit budget per round |
|---|---:|---:|---:|---:|---|
| GSM8K shuffled | 24 | 3 | 32 | 256 | 4, 6, 12 |
| MATH shuffled | 2 × 24 | 3 | 32 | 256 | 4, 6, 12 |
| Ordered, each dataset | 24 | 4 | 128 | 512 | 8 |
| GSM8K continuation | 3 × 4 | 8 | 128 | 512 | 8 |
| MATH first continuation | 6 × 4 | 4 | 128 | 512 | 8 |
| MATH second continuation | 3 × 4 | 8 | 128 | 512 | 8 |

Each stage selects the best changed state per run, then up to three runs per batch by validation gain. Ties use earliest round and then smallest seed. A shortage of eligible parents stops the next stage. Continuation parents are reloaded relative to the original full checkpoint. The ordered spot check uses six hash-selected runs at their final round. The eight-round continuation spot check uses the first run of each parent at rounds four and eight. Score selected states separately from these prespecified ordinary runs, including unchanged spot checks. Overlapping spot checks and winners are dependent.

The test command regenerates the training-only selection, verifies the sparse file digests and saves a lock before inference. It scores paired samples over 1,319 GSM8K or 500 MATH500 questions at two or four samples per question respectively, with a 32,768-token cap. The paired bootstrap resamples questions, preserving samples within questions. The reported percentile intervals use Bonferroni correction within one lock. Predefine a wider family if combining conclusions across locks. This path has been unit-tested on fixtures only. No benchmark test score is reported.

## Commands

Use the environment and verified input downloads in [the search notes](selfwsp.md). The large runs below can take substantial GPU time. Set a project-specific budget before launch. A changed input, incomplete stage or interrupted run requires investigation before attempting selection.

```bash
set -e
py=.venv-selfwsp/bin/python
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=6
"$py" -m wsp.paper_selection
"$py" scripts/paper_rounds.py artifacts/g-shuffle train gsm8k shuffled
"$py" scripts/paper_rounds.py artifacts/g-order train gsm8k ordered
"$py" scripts/paper_rounds.py artifacts/g-continue train gsm8k continued8 --parents artifacts/g-shuffle/self.lock.json
"$py" scripts/paper_rounds.py artifacts/m-shuffle train math shuffled
"$py" scripts/paper_rounds.py artifacts/m-order train math ordered
"$py" scripts/paper_rounds.py artifacts/m-four train math continued4 --parents artifacts/m-shuffle/self.lock.json
"$py" scripts/paper_rounds.py artifacts/m-twelve train math continued12 --parents artifacts/m-four/self.lock.json
"$py" scripts/paper_rounds.py artifacts/g-frozen train gsm8k shuffled --frozen-author
"$py" scripts/paper_rounds.py artifacts/g-random train gsm8k shuffled --random-budget extended
"$py" scripts/paper_rounds.py artifacts/m-random train math shuffled --random-budget fixed
"$py" scripts/paper_rounds.py artifacts/m-expanded train math shuffled --random-budget extended
"$py" scripts/screen_single.py artifacts/g-screen
"$py" scripts/screen_single.py artifacts/m-screen --dataset math
```

Example frozen test after completing and auditing the entire training stage, with a verified local copy of [GSM8K test](https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl) saved as `data/selfwsp/test.jsonl`. The scorer checks its digest. Never use a test score to select another patch.

```bash
"$py" scripts/paper_rounds.py artifacts/g-evaluation test artifacts/g-continue/self.lock.json
```

## What remains different

Search and evaluation code does not establish paper reproduction. The original excluded GSM8K IDs, exact prompts, sampling implementation and author seeds are unavailable here. Our independent split, safe expression subset, answer extraction and spot-check seed rule differ. We do not store private reasoning traces. The paper's response-tail feedback is omitted. The single-edit screen uses a count clipped to tensor size. It supports 32 perturbations for each of 11 operations, 128 screening questions, 46 noise draws, top-eight rescoring on 512 practice questions, and an 8,192-token cap. It stops before testing the winner. Published GPT-6 reference edits have not been replayed.

We executed `scripts/screen_single.py artifacts/screen-001 --pilot --batch 4` on GSM8K. It used one draw per operation, four questions, two noise draws, and a 512-token cap. No improvement above noise was observed. The unedited baseline failed to finish all four answers within the cap. This check exercises perturbation and reset paths only. It has no power to assess random search quality. The full sweep, full-budget frozen comparison, longer-budget random study and test-set runs have not been completed.
