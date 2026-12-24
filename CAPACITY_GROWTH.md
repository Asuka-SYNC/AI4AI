# Capacity growth and continual skill acquisition

## Short answer

There is **no proof** that "add trainable parameters while preserving old
parameters, without adding depth" is the key to AGI.  It is, however, a real and
well-studied research direction: dynamic-capacity networks, progressive
networks, network morphisms, parameter-efficient adapters and mixture-of-experts
growth.  Existing work supports pieces of the idea, not the AGI claim.

## Evidence from the literature

- **Net2Net / network morphism** (Chen et al., 2016; Wei et al., 2016) grow a
  network while preserving its function: new width is initialized so that the
  old function is unchanged before further training.
- **Progressive Neural Networks** (Rusu et al., 2016) create a new column for a
  new task, freeze previous columns and transfer with lateral connections.  This
  protects old skills but adds parameters roughly linearly with new tasks.
- **Dynamically Expandable Networks** (Yoon et al., 2017/2018) select old
  weights, add new units, and selectively retrain for lifelong learning.
- **The Neuron Addition Problem: A Survey on Growing Neural Networks**
  (2026) surveys growth methods and explicitly asks how, where, when and when to
  stop growing; it discusses continual learning and transformer growth.  This is
  the closest existing survey to the present hypothesis.
- **LoRA / adapters** (Hu et al., 2021) add task-specific parameters while
  freezing a base model.  Sequential naive LoRA can still suffer forgetting;
  **Stacked LoRA (SLoRA)** keeps isolated frozen task adapters and composes them
  additively, improving retention.
- **Mixture-of-experts and recursive dynamic expansion** add experts and reuse
  old representations, but routing, load balance and forgetting remain open.
- **Scaling laws** (Kaplan et al., 2020; Hoffmann et al., 2022) show that
  parameters, data and compute must scale together.  More parameters alone are
  not enough; a data/optimization bottleneck can look like a capacity problem.

## Our local evidence

`src/hjepa_lab/models/growth.py` implements function-preserving width expansion
(32 -> 128 -> 256).  It preserved the old cooperative policy's behaviour exactly,
but did **not** solve the Stage-2 right-target problem.  Thus growth preserves
capacity/behaviour but does not automatically create a new capability.

## Proposed experiment

Use two Allegro Hands as the typing platform.  Train a base fast policy, then
compare:

1. fixed base fine-tuning;
2. PNN-style new expert columns (old parameters frozen);
3. LoRA / isolated stacked adapters;
4. zero-initialized new experts with learned routing;
5. full retraining / from-scratch same budget;
6. a parameter ladder (e.g. 5M, 20M, 50M, 100M).

Metrics: old-skill retention, new-skill learning speed, final success, parameter
count, latency and memory.  Sequence skills: press A, press S, press D, press F,
then two-hand press and short strings.

The key research question is not merely "how many parameters?" but **when to
grow, where to grow, what to freeze, how to route/compose, and how to consolidate
the new capacity back into reusable skill modules**.
