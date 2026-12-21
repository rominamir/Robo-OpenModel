# Real pretrained-Qwen setup smoke

This setup check directly changes one stored BF16 scalar in a **copy of the real Qwen3.5-9B pretrained checkpoint**, then loads the original and candidate in separate GPU processes. It does not train an adapter, propose a useful edit, evaluate robot behavior or produce a research release.

The reproducible driver is `scripts/direct_setup_check.py`. Its `construct` command requires a new output directory and creates a full independent checkpoint with a receipt. The fixed tensor is `model.language_model.layers.14.mlp.down_proj.weight`, flattened offset zero. The new value is exactly the next representable BF16 value toward positive infinity. The allowed changed count is one; both parent-relative and original-relative maximum absolute and L2 budgets equal that actual scalar delta. This deliberately trivial loading check is not a proposed research edit policy or budget.

The `infer` command verifies the full checkpoint manifest before loading, checks that the loaded parameter equals the recorded scalar, and performs one seeded, evaluation-mode BF16 forward pass on the same short text. It uses the existing `.venv-train` Transformers environment without changing dependencies. No generated text or private reasoning is collected. Loading requests BF16 for both arms, which may cast any source FP32 tensors at runtime; this does not change checkpoint bytes. A matched seed does not guarantee deterministic GPU kernels. Token IDs and the final-position top-five logits are diagnostics only; they are not task scores or evidence of improvement. The worker process exits after writing its receipt, releasing its GPU memory.

Example construction from the cached original:

```bash
.venv-train/bin/python scripts/direct_setup_check.py construct \
  --original /home/rmir/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  --output artifacts/direct-setup-runtime-NEW
```

Run `infer` twice, once for each checkpoint, using the matching `original_sha256`/`old_value` or `candidate_sha256`/`new_value` from the setup receipt:

```bash
CUDA_VISIBLE_DEVICES=0 .venv-train/bin/python scripts/direct_setup_check.py infer \
  --checkpoint CHECKPOINT_DIRECTORY --expected-manifest SHA256 \
  --expected-value RECORDED_SCALAR --output NEW_RECEIPT_JSON
```

A hash-pinned full model and successful text forward pass do not verify an OpenAI-compatible serving endpoint, visual inputs, robot tools, simulation, comparative task performance or the nested optimization loop. Neither checkpoint is promoted by this check. Original cached model files are never written. Keep this smoke candidate outside research registration and retain its `research_evidence: false` receipts.

## Observed run — 20 December 2026

`artifacts/direct-setup-runtime-001/completion.json` records successful construction and both real model loads/forward passes. Original manifest: `df77b4be88cb5401d49137ad1833107a10fb72436fbdaacf46d764fcf244289f`; candidate manifest: `2ae78a97fc1b7ff446c8893a0287f8842514df8fb79ada1c95adba0c1dd2b759`.

Exactly one stored scalar changed from `0.0014190673828125` to `0.00142669677734375`, a delta of `7.62939453125e-06`. Both loaded scalar checks passed. Both forward passes received identical nine-token inputs and produced finite logits. The recorded top-five diagnostics were equal; this limited observation neither demonstrates a benefit nor establishes that the edit has no behavioral effect.

Each process used approximately 18.88 GB peak allocated GPU memory on GPU 0. After both exited, GPU usage returned to the initial 277 MiB / 220 MiB. No inference server or training process remains. Transformers reported reference PyTorch fallbacks for causal-convolution and gated-delta kernels; the environment was left unchanged. This is adequate for the tiny loading check and does not establish acceptable campaign throughput.

The smoke candidate remains a full independent copy under the artifact directory, explicitly excluded from research-release status. The original cache is unchanged according to construction-time before/after manifests. These outputs do not unblock the missing native robotics assets or implement the outer evaluation executor.
