# Architecture and equations

**Important boundary:** JEPA is a *prediction service* (future latents/rollouts),
not a controller.  The fast policy, slow planner/workspace, gate/arbiter and
memory are separate modules that may query JEPA.  Feedback error is a control
signal, not the JEPA prediction loss.  See `FINAL_ARCHITECTURE.md` for the
component contracts; `StereoJEPA`'s object-position head is a probe/readout, not
a feedback controller.

## State and observation

For each frame `t`:

- `o_t`: RGB observation, `H x W x 3`.
- `p_t`: proprioceptive vector (agent and block velocities), 4-D.  This is
  available on a real robot; in the simulator it is part of the state.
- `s_t`: simulator state used only for auxiliary state supervision/diagnostics
  (not available as an oracle at planning time).  The state probe is a learned
  readout from the JEPA latent.

The level-1 latent is

```
z1_t = E1(o_t, p_t)
```

where `E1` is a small CNN (or optional ViT).  `z1_t` contains an image embedding
plus a learned proprioceptive embedding.

## JEPA objective

For a clip of `T` frames and actions `a_0..a_{T-2}`:

```
z_t       = E(o_t, p_t)                    (online encoder)
z_tgt_t   = E(o_t, p_t).detach()           (online stop-gradient target)
pred_t    = P(z_t, a_t)                    (causal transformer predictor)
L_pred    = || pred_t - z_tgt_{t+1} ||^2
L_vicreg  = variance + covariance regularizer on z_t
L_state   = || state_probe(z_t) - s_t ||^2  (auxiliary grounding, weight λ_s)
L_rollout = || P_rollout(z_t, a_t..a_{t+k}) - z_tgt_{t+k} ||^2
L         = L_pred + λ_v L_vicreg + λ_s L_state + λ_r L_rollout
```

The target is the online encoder with stop-gradient (the H-JEPA/LeWM style),
not an EMA target; an EMA target encoder is still available via
`model.use_ema_target` but is not used in the smoke config.  Anti-collapse uses
VICReg variance/covariance terms.  `L_rollout` is a multi-step autoregressive
loss from a single current latent.

## Hierarchy

Let `s` be the temporal stride (4 in the smoke config) and `L` the number of
coarse frames.

```
z1_t          = E1(o_t, p_t)
z1_tgt_t      = target(z1_t)
z2_T          = E2(z1_{T*s})                 (level-2 encoder over level-1)
macro_T       = chunk(a_{T*s} .. a_{(T+1)*s-1})  (s primitive actions)
z2_Tgt_T      = target(z1_tgt_{T*s}) -> E2_t
pred2_T       = P2(z2_T, macro_T)
```

Level 2 has its own latent space, predictor and action encoder.  `E2` is a
pointwise latent encoder; its input is the level-1 latent, so the hierarchy is
compositional.  Training sums the level-1 and level-2 JEPA losses.

### Top-down planning

```
goal_z1, goal_z2 = encode(goal image)
subgoal_z2       = plan_level2(current_z2, goal_z2)   # CEM in level-2 space
actions          = plan_level1(z1_history, subgoal_z2) # CEM in level-1 space
```

The low-level planner's cost is evaluated **in the upper latent space**:

```
cost_level1 = || E2( rollout_level1(z1, actions) ) - subgoal_z2 ||^2
```

This follows the H-JEPA idea that a lower-level prediction should be judged by
how well it serves the next level.

## Inverse dynamics (IDM-JEPA)

```
code_t = I(z1_t, z1_{t+1})
a_used_t = a_t if label_mask_t else code_t
pred_t = P(z1_t, a_used_t)
L_idm = || code_t - a_t ||^2   (on labeled transitions only)
```

`code_t` and real actions pass through the same action encoder, so inferred
codes can be used in the planner and the predictor.  A batch contains only a
small fraction of labeled transitions (`label_frac`).

## Fast policy

The goal-conditioned policy is an ensemble of MLPs:

```
a_{t:t+H} = pi(z_current, z_goal)
```

In the smoke config `current_level=1`, `goal_level=2`, `H=4`: the policy maps a
level-1 current latent and an abstract level-2 goal latent to a chunk of four
primitive actions.  It is trained by behavior cloning from expert action
chunks.  This is the amortized "habit" path.

## Token system

```
z1_t  -> VQ -> k tokens (k=4 in the smoke config)
prompt = [BOS] + state_tokens + [SEP] + goal_tokens + [THINK]
target = macro_action_classes (8 directions + stop)
```

A causal transformer predicts the target token sequence.  This is a tiny
symbolic slow controller over a learned discrete codebook, not a language model.
The current implementation overfits the small training set; it is a placeholder
for a richer event-driven workspace/token stream.

## Metacognitive gate

Features at an episode start:

```
[goal_dist_z1, goal_dist_z2, policy_std, policy_action_norm,
 agent_block_dist, block_target_dist, agent_target_dist,
 latent_cur_norm, latent_goal_norm]
```

**Target revision (Round 10):** the slow system is a persistent workspace, and
the gate is a fast admission/retrieval controller rather than an on/off switch.
It selects cache slots/events, schedules background vs burst computation, and
can be interrupted.  The implementation below is the older early prototype.

The current gate is an MLP trained with binary cross-entropy where label 1 means
the fast policy failed.  The three distance features currently come from simulator
state in the testbed; in a real system they must be estimated from perception.
The gate's label is a risk proxy: it says "fast failed", not "slow would have
helped".  At inference, `p_need_slow > threshold` invokes the slow
planner.  This is a risk monitor, not a counterfactual "slow would help" model.
The small number of positives in the reach smoke set makes calibration weak; a
conservative threshold (0.7) makes the gate abstain entirely.

## What a real system would add

- Counterfactual labels for the gate: run both fast and slow in simulation and
  label whether slow improves the outcome.
- Planner distillation into the fast policy (H-JEPA amortization) instead of
  behavior cloning only.
- Uncertainty estimates in the latent world model and a verifier before commit.
- Long-term memory/workspace, not just a context window.
- A larger, harder OOD task distribution for gate research.

## JEPA vs. the reasoning layer

JEPA is the world model: it predicts latent consequences and supplies representations.
It is not the reasoning controller.  Reasoning needs a separate dynamic attention
mechanism over an activation/working memory, with event scheduling, interruption,
and top-down queries back into the world model.  See `MANUAL.md` Round 12 for the
current design discussion.
