# Qwen decoding ablation on the independent Lift experiment

This is an exploratory follow-up to [the initial run](simrepair-lift.md). We decided to test decoding after observing that all three Qwen checkpoints returned zero edits on the first panel. The same physical shift and actor are used with disjoint initial state seeds. This is no longer an unseen failure type.

The exact user-level task text, checkpoints, one-shot JSON validator, and greedy decoder remain fixed. The chat template enables reasoning and the total generation cap rises from 160 to 2,048 tokens. Any difference should be attributed to the combined decoding configuration. Only the parsed final action and token counts are recorded. A missing final delimiter or invalid JSON is a failed editor trial without a robot policy to simulate. No default no-op is substituted.

The original robot, analytic correction, Astra and three reasoning-disabled Qwen decisions from the first run are frozen and rolled out again. Every valid reasoning-enabled decision receives the same evaluation. Seeds 400 through 431 are paired across all actors and both environments. Each arm gets 32 nominal and 32 shifted episodes. Report decision validity separately from the conditional success of valid actors.

Run once with the initial evidence directory available. Select a local GPU with at least 20 GiB free.

```bash
set -e
src=artifacts/simrepair-001
out=artifacts/simrepair-reason-NEW
export CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4
for arm in setup base self2 astra2; do
  .venv-train/bin/python scripts/simrepair_reason.py "$src" "$out" "$arm"
done
.venv-simrepair/bin/python scripts/simrepair_reason_panel.py "$src" "$out"
```

## Results

All three reasoning-enabled calls hit the 2,048-token limit before reaching a final-answer delimiter. Validity was 0/3 across the three checkpoints. We recorded each failure. There are zero reasoning-enabled robot episodes, and conditional robot performance is undefined for this condition.

The [frozen-control audit](simrepair-reason-results.json) covers 384 additional episodes on 32 new paired seeds. The original and all three reasoning-disabled Qwen programs scored 32/32 nominal and 0/32 shifted. The analytical correction and plain Astra scored 0/32 nominal and 32/32 shifted. The replay establishes consistency on additional seeds, with one original model decision per arm.

After observing truncation, we registered one extra practice-only diagnostic on the original Qwen with an 8,192-token cap. No simulator outcomes or retries are allowed for this diagnostic. It can establish whether a final action was produced, not its task performance.

```bash
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=4 .venv-train/bin/python scripts/simrepair_reason_long.py "$src" "$out" artifacts/simrepair-long-NEW
```

The [extended base-only diagnostic](simrepair-long-result.json) also hit its cap. No final delimiter appeared in 8,192 generated tokens. Increasing the cap alone did not resolve the failure in this greedy configuration.
