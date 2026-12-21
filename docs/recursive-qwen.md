# Recursive Qwen as a robotics weight editor

This development study asks whether changing the author of a second Qwen weight edit changes the robot policy produced downstream. The paper setting is ALTER, using pi0.5 and practice scenes. This is a restricted reimplementation. Both tasks share a robot base. No final evaluation data is used to select an editor.

## Authorship

Let Q0 be the immutable Qwen3.5-9B checkpoint and Q1 the result of Q0 choosing its own first edit. Q0 and Q1 refer to complete checkpoints. The first decision cannot distinguish a frozen original teacher from a self-editor. The next decision can.

| Branch | Who chooses the second edit | Whose parameters change | Who edits the robot |
|---|---|---|---|
| self2 | Q1 | Q1 | its child |
| teacher2 | Q0, the frozen parent of Q1 | Q1 | its child |
| astra2 | fresh Astra | Q1 | its child |
| random2 | seeded random channels, same layer, sign, scale and count as self2 | Q1 | its child |
| base | no second edit | none | Q0 |
| first | no second edit | none | Q1 |
| astra | no Qwen edit | none | separate fresh Astra |

All second-round authors receive the same target-specific evidence and request. Each branch starts from Q1. The child acts in a fresh context with only the inner task request. A fixed parent that writes a patch for its descendant is teacher editing. A model that writes a patch for the very checkpoint running the proposal is self-editing. An external program enforces constraints, applies the edit and evaluates the result in both cases. This is bounded self-authorship. The models choose among six interventions, so the result has no bearing on autonomous discovery of arbitrary update algorithms.

## How the weights change

1. Run the current Qwen editor on the common robot task and evaluate its robot program. Return only strict practice success counts for the target and each retention tier, plus the prior action history where available.
2. At each of layers 15, 23 and 31, rank MLP channels by the difference in mean absolute input to the down projection on three editing prompts versus three ordinary prompts. These hand-written contrasts are heuristic. They may track domain vocabulary.
3. Run six temporary activation interventions on the same inner prompt. Multiply the highest 16 channels at each layer by 0.25 or 1.75. Return the resulting programs to the proposer. These are behavioral previews with no simulator rewards. A hook and a saved BF16 edit can give different results due to rounding.
4. The proposer returns a layer and multiplier. Multiply those columns of the stored down projection by that factor, a matrix update of rank at most 16 per step. Freeze other tensors and tokenizer. No optimizer, gradients or LoRA training on Qwen. Check actual stored changes against parent and Q0, hash the complete child, reload it and generate a fresh robot program. Equal choices can yield identical descendants.
5. Per step the limits are 65,536 changed scalars, maximum absolute change 1 and L2 norm 10. Relative to Q0 they are 131,072, 1.5 and 18. An independent check before proposal found the preliminary 0.25 absolute cap would exclude some advertised layer-23 edits. The larger bounds were set before Qwen chose any patch. They apply only to this experiment. Random control norms may differ.

## Robot editing

Each fresh invocation starts with the original task-specific trained adapter S. The model chooses six numbers. For each editable module with low-rank factors B and A, solve

    X = A (N + r I) (N + r I + g G)^(-1)
    G = (1 - t) G_all + t G_a
    updated module delta = m B X

N is the new-task input second moment. G_all and G_a are the practice guard pool and its tier-a subset. Each is normalized to mean eigenvalue one. The model chooses g, t and r plus one m for each of attention, feedforward and time. Two action projections remain fixed. The computation uses a linear solve. The model may choose parameters only. No generated code runs. The human-designed solver supplies much of the method, so a strong result may be due to the solver. Inspect sensitivity to fixed solver settings before attributing gains to the language model.

## Decision and transfer rules

For ss0, each arm gets the same two new position swaps, two old spatial layouts and two other anchors. A new candidate needs a different robot adapter, strictly more target successes and no decline in either preservation count. Compare with the immediate parent. A failed first step retains Q0 and bars all descendants from promotion. The rejected checkpoint may still write a second edit in a separate diagnostic branch, which allows an authorship comparison. Never present this as two accepted generations. On a two-case target, two promotions require the sequence 0, 1, 2. The strict criterion cannot measure retention-only gains at ceiling.

The gs1 goal swap is a separate exploratory transfer check. Its robot inputs may be prepared independently while the development run proceeds. Freeze all valid branches before observing transfer outcomes. Keep negative branches visible. No gs1 results return to the development loop. The selected six IDs are disjoint from the ss0 panel. The complete practice pools share 50 anchors. Both tasks use v044. No claim of independent policy-family generalization follows.

Each success receives an upstream strict state recheck. Pair on initial observations, episode seeds, instruction, noise, robot base and plan. Report target, tier a and anchor separately. One greedy session per model and two layouts per tier cannot identify statistical superiority. Astra uses a subscription alias in a tool-disabled temporary working directory. Its system context, decoding and token accounting differ from local greedy Qwen. No metered API key is used. The app-level request is matched.

## Reproduction

Use the prepared three virtual environments and assets from the project root. The experiment uses about 100 GB for five full checkpoint copies. On this server Qwen uses GPU 1 and simulations use GPU 0.

```bash
.venv-train/bin/python scripts/recursive_study.py artifacts/recursive-NEW
```

The initial development run started the four control arms separately and supplied them through the prepared-controls option. Their strict audit was rerun before feedback. The first experiment is exploratory. It was not prospectively registered as a single frozen study before the controls ran.

See [gs1 setup](gs1-transfer.md) for generating the task input moments once. The [transfer runner](../scripts/transfer_panel.py) requires a fresh plan directory containing plan.txt and inputs.sha256. Preserve the prior evidence.

```bash
mkdir artifacts/recursive-gs1-NEW
cp artifacts/recursive-gs1-001/plan.txt artifacts/recursive-gs1-NEW/
sha256sum scripts/gs1*.py scripts/recursive*.py artifacts/recursive-NEW/design.json > artifacts/recursive-gs1-NEW/inputs.sha256
.venv-train/bin/python scripts/transfer_panel.py artifacts/recursive-NEW artifacts/recursive-gs1-NEW
```

This experiment is separate from the locked two-paper study. It does not reproduce the full ALTER agent harness, provide an SFT comparator, or evaluate native SmolVLA or WISP. See the [direct-editor protocol](direct-editor-protocol.md) for scope and prior work.
