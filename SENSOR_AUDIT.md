# Sensor / embodiment / forward-inverse audit

This is a read-only audit of the current simulations.  It is intended to separate
"the agent actually perceives and acts" from "the agent is given privileged
symbolic state and a small action menu".

## 1. Current worlds: observation and action contract

| World | Raw observation | Policy observation | Action | Privileged state | Notes |
|---|---|---|---|---|---|
| `PushWorld` reach/push | 48×48×3 RGB, top-down | RGB + 4 proprio (agent/block velocities) | 2-D continuous | 10-D state (agent, block, target, velocities) | State is used by expert/diagnostics and state probe; no touch/force/body sensors |
| `EcoWorld` default | 32×32×3 RGB (JEPA only) | **69-D hand-crafted** features | 3-D continuous (`dx,dy,use`) | Full positions/velocities/traits | Policy does not see pixels; entities/relative positions are given |
| Eco kill task | 32×32×3 RGB (JEPA only) | 41-D hand-crafted | 3-D continuous | Full positions/velocities | JEPA is trained online but not used by the policy |
| `EcoLanguage` | same + 2-D one-hot word | 55-D features + word | 3-D continuous | Full state + word | Word is a one-hot symbol, not learned language |
| `CoopGrid` Stage 1A | global 6×6 height map | 108-D: heights + food + own position | 9 discrete moves/pushes/wait | Full height map | No vision, proprio, touch, or local/egocentric view |
| `CoopMulti` Stage 2 | global 7×5 height map | 121-D: heights + own/other positions + role + private goal + received messages | 9 discrete + 12 messages | Full positions, roles, target | No pixels, proprio, touch, body, or occlusion |

The policy observation counts are not the same as sensory richness: the coop/eco
policies receive exact global object coordinates, so perception is mostly
bypassed rather than learned.

## 2. Forward / inverse models

| World | Forward model | Inverse model | Used for control? |
|---|---|---|---|
| Reach | H-JEPA L1/L2 latent predictor | IDM-JEPA (5% action labels by default) | JEPA planner / reranker; causal test showed no control gain |
| Eco | online pixel JEPA on elite trajectories | none | no; policy is separate evolution |
| Coop Stage 1A | none | none | no (evolution of reactive MLP) |
| Coop Stage 2 | none | none | no (evolution / teacher imitation) |
| Imitation | none | none | no |
| Grounded language | none | none | no |

There is no single large experiment in which a rich-bodied agent simultaneously
learns a forward model and an inverse model and uses them in a closed loop.  The
closest is the reach pipeline, but it is small (2-D top-down, 2-D actions, ~240
episodes), and its JEPA causal test was negative.

## 3. Concrete gaps

1. **Privileged state:** eco/coop policies receive exact global entity positions
   and heights; they do not need to learn perception, occlusion, or object
   permanence.
2. **Tiny action/body space:** 2-D continuous or 9 discrete actions; no limbs,
   joints, forces, contact dynamics, or body schema.
3. **No tactile/force/contact sensors:** contact is resolved internally by the
   simulator; policies do not feel contact or object mass.
4. **No egocentric view:** all worlds are global top-down/height maps.  No local
   3-D view, head direction, field of view, or partial observability (except the
   Stage-2 hidden goal bit).
5. **Weaker forward-inverse coupling:** IDM only exists in reach; eco/coop have
   no inverse-dynamics model; JEPA predictions are trained but not reliably used
   to choose actions.
6. **Small scale:** reach data is ~240 episodes; coop/language demos are 320
   teacher demonstrations; online JEPA is trained on a few elite trajectories.
7. **No sensorimotor stream:** current stages are generated offline or per
   generation; there is no continuous, rich, closed-loop experience stream.

## 4. What a larger forward/inverse embodied experiment should contain

A single vertical slice, before adding multi-agent complexity:

- one 3-D world with local, occluded or at least egocentric sensing;
- multi-modal sensors: local visual/depth, proprioception, contact/touch/force,
  body height, energy/health, efference copy/previous action;
- a continuous or physically meaningful action space with contact dynamics;
- a joint forward/inverse objective: forward latent prediction + inverse action
  inference from consecutive observations;
- closed-loop use of the forward model for planning/curiosity, not just an
  auxiliary training loss;
- streaming data and held-out environments to measure prediction and adaptation.

Only after this vertical slice works should multi-agent communication, 12
channels, role distinction, and cooperation be overlaid.
