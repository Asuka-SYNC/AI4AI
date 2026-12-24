# 个人娱乐项目，不涉及任何科研与跑分

**hjepa-lab: a hierarchical JEPA + inverse dynamics + metacognitive-gate testbed**

[![figure](artifacts/figures/reach_rollout.png)](artifacts/figures/reach_rollout.png)

A self-contained personal exploratory pipeline for the architecture discussed in this
session:

> **token stream as the slow/control plane, JEPA latent dynamics as the fast/data
> plane, inverse dynamics as the action mapper, amortized policy as the habit,
> and an admission/retrieval controller that decides what enters a persistent
> slow workspace and when an external event should inject or preempt it.**

The world is a custom 2-D pixel simulator (no MuJoCo/Gym dependency).  The
implementation runs on CPU and was also trained on two GPUs with PyTorch DDP.

**Current status (2026-12-24)**

- Both a CPU smoke run and a full **dual-GPU** run completed.  CPU results are in
  [`artifacts/runs/reach/eval/metrics.json`](artifacts/runs/reach/eval/metrics.json);
  GPU results are in
  [`artifacts/runs/reach_gpu2/eval/metrics.json`](artifacts/runs/reach_gpu2/eval/metrics.json)
  with log [`artifacts/run_gpu2.log`](artifacts/run_gpu2.log).
- DDP was verified on two CPU ranks (gloo) and then on two real GPUs (NCCL) for
  the JEPA, H-JEPA and IDM stages.
- A first activation/attention reasoning prototype is implemented in
  `src/hjepa_lab/reasoning/`; see the Round 13 section below.
- The host reports two **NVIDIA RTX A6000** GPUs (48 GB each), not two 3090s.
  The default agent sandbox hides `/dev/nvidia*`, which is why an early check
  looked like "no GPU".  With full sandbox permission (or the user's normal
  shell) `nvidia-smi` and `torch.cuda.is_available()` work; see
  [GPU access](#gpu-access).

## What is implemented

| Piece | Where | What it does |
|---|---|---|
| Pixel world | `src/hjepa_lab/envs/push_world.py` | 48x48 RGB, 2-D continuous control; `reach` and `push` tasks; scripted expert; state reset for evaluation |
| Trajectory data | `src/hjepa_lab/data/collect.py` | expert + random exploration, `.npz` episodes, random clip/policy samplers |
| JEPA | `src/hjepa_lab/models/jepa.py` | image encoder + causal latent predictor + action encoder; online stop-grad targets; VICReg anti-collapse; multi-step rollout loss |
| IDM-JEPA | `src/hjepa_lab/models/idm.py` | inverse dynamics predicts action codes from consecutive latents; codes share the real-action encoder; semi-supervised masks |
| H-JEPA | `src/hjepa_lab/models/hierarchy.py` | two levels; level 2 encodes a temporal subsample of level-1 latents; macro-action chunks; top-down subgoals |
| Planning | `src/hjepa_lab/eval/planning.py` | hierarchical CEM planner; low-level cost is evaluated in the upper-level latent space |
| Fast policy | `src/hjepa_lab/models/policy.py` | goal-conditioned MLP ensemble mapping (current latent, abstract goal latent) to an action chunk |
| Planner distillation | `scripts/distill_planner.py` | optional single-level H-JEPA amortization: sample states, run latent CEM, train the fast policy to reproduce planner action chunks |
| Token slow system | `src/hjepa_lab/models/token_controller.py` | VQ tokenizes JEPA latents into 4 codes; a causal transformer predicts macro-action token sequences |
| Admission/retrieval controller | `src/hjepa_lab/models/gate.py` | current early version: small MLP over latent distances, policy uncertainty and task distances; target design is a fast selector for a persistent slow workspace |
| Dynamic reasoning prototype | `src/hjepa_lab/reasoning/` | activation memory, fast attention, event queue, interruptible workspace, JEPA query/readout; demo in `scripts/reasoning_demo.py` |
| Ecology / online learning | `src/hjepa_lab/envs/eco_world.py`, `scripts/evolve_eco.py` | forest clearing with food, typed predators, stones, evolved policies, and online JEPA training from streamed elite trajectories |
| JEPA causal utility test | `scripts/jepa_rerank_demo.py` | compares fast policy vs JEPA action reranking; current result: no control gain |
| Grounded language pilot | `src/hjepa_lab/envs/eco_language.py`, `scripts/evolve_eco_language.py` | teacher says kill red / kill purple; language token enters observation and fitness |
| 3-D cooperative world (Stage 1A) | `src/hjepa_lab/envs/coop_grid.py`, `scripts/evolve_coop_stage1.py` | height-map room, push/climb, platform food, larger evolutionary policy |
| 3-D cooperative Stage 2 | `src/hjepa_lab/envs/coop_multi.py`, `scripts/evolve_coop_stage2.py` | two agents, heavy stone, hidden goal, 12 message channels, partial left-only success |
| Imitation / social learning | `scripts/imitate_coop_stage2.py` | scripted teacher; shared student learns both target sides and both leader roles; message ablation fails |
| Progressive expansion | `src/hjepa_lab/models/growth.py`, `scripts/progressive_coop_stage2.py` | function-preserving width growth 32→128→256; retains habit but does not solve new target |
| Stereo object permanence | `src/hjepa_lab/models/stereo_jepa.py`, `scripts/train_stereo_jepa.py` | two 64×64 MuJoCo cameras; shared encoder + fusion + causal transformer + position probe; stereo halves occluded error |
| Training / eval | `scripts/` | one script per stage, plus `run_smoke.sh` and `run_gpu2.sh` |

### Architecture

```
L3  慢 token / 工作空间：目标、约束、审计、提交（事件驱动）
        │  goal latent / subgoal
        ▼
L2  抽象 JEPA：长时程、慢 latent、顶层规划
        │  subgoal
        ▼
L1  快 JEPA：短时程、动作条件预测 + 逆动力学 / action decoder
        │  action chunk
        ▼
L0  反射 / 连续控制：安全、阻抗、实时闭环
        ▲
        └─ 元认知门控：预测误差 / 冲突 / 不确定性 → 唤醒 L3；
           慢系统把解编译回快系统
```

**Target revision (Round 10):** the slow system is a *persistent* workspace, not an
episode-level on/off switch.  The "gate" becomes a fast **admission/retrieval
controller**: it selects cache slots/events for the slow workspace, schedules
background vs burst computation, and can be interrupted.  The current code still
implements the older risk-classifier prototype; see `MANUAL.md`.

In this implementation:

- **L1** is the image encoder plus the level-1 JEPA predictor.  It receives RGB
  plus a 4-D proprioceptive velocity vector and predicts the next latent.
- **L2** is the level-2 JEPA.  It consumes subsampled L1 latents and macro-action
  chunks (4 primitive actions per coarse step).
- **L3** is represented by the VQ tokenizer + token transformer and by the CEM
  planner; the gate decides whether to call the slow planner.
- The **fast policy** is the amortized (habit) path: it maps an abstract goal
  latent directly to an action chunk.  It is trained by behavior cloning from the
  expert demonstrations in this version, not by planner distillation (see
  limitations).

For equations and design notes, see [`ARCHITECTURE.md`](ARCHITECTURE.md).

## Quick start (CPU)

The project-local venv already contains the dependencies used here:

```bash
cd /home/Jingbo/ai/jepa
source .venv/bin/activate          # or use .venv/bin/python directly
export PYTHONPATH=src
export MPLCONFIGDIR=$PWD/.cache/mpl
```

Run the complete reach smoke pipeline (all eight stages, from scratch):

```bash
bash scripts/run_smoke.sh
```

The reach config is `configs/smoke_reach.yaml`.  A harder push config is
`configs/smoke.yaml`; it uses the same pipeline, but the contact-rich push task
is much harder and is not the headline smoke result.

Run an individual stage, for example:

```bash
python scripts/train_jepa.py --config configs/smoke_reach.yaml \
  --override mode=action_conditioned
```

Collect data or run tests:

```bash
python scripts/collect_data.py --out artifacts/data/reach_train.npz \
  --num-expert 192 --num-random 48 --task reach --seed 41

python -m unittest discover -s tests -v
```

## Results (CPU smoke, reach task)

Data: 240 training episodes (192 expert + 48 random) and 40 validation episodes;
the scripted reach expert succeeds on 100% of expert episodes.  Evaluation uses
8 held-out successful tasks.

![metrics](artifacts/figures/reach_metrics.png)

| Item | Value |
|---|---|
| Fast goal-conditioned policy success | **1.00** |
| Slow hierarchical CEM planner success | 0.00 |
| Gate-selected success (threshold 0.5) | 0.875 |
| Gate trigger rate (threshold 0.5) | 0.125 |
| Gate val AUC (fast-failure labels, best checkpoint) | 0.509 |
| Token controller macro-action accuracy (train / val) | 0.773 / 0.148 |
| Token controller accuracy in `evaluate.py` | 0.156 |
| IDM action MSE (5% action labels) | 0.0664 |
| Fast policy action-chunk MSE | 0.0559 |

Interpretation:

- The **fast system works**: a small goal-conditioned MLP ensemble reaches
  100% on the easy reach tasks.  This is the "subconscious" path.
- The **slow planner is not competitive yet**.  The world model was trained for
  only 200 steps per stage; CEM on the latent cost does not reliably solve even
  reach.  The final evaluation used 8 tasks; the planner solved none of them.  It is a module to improve, not a result to celebrate.
- The **gate is under-calibrated** because fast-policy failures are rare (only 4
  positives in the validation rollouts).  At threshold 0.5 it makes one false
  positive; at a conservative threshold of 0.7 it abstains on all 8 tasks and
  gives 1.0.  That abstention is a valid behavior when the slow planner is worse,
  but it is not evidence that the gate can identify useful slow interventions.
  Hard/OOD tasks are the next experiment.
- The **token controller overfits** the training episodes (77% train vs 15% val).
  A larger, more diverse dataset and a less aggressive token model should help.
- The **IDM-JEPA** head learns to infer actions from consecutive latents with
  only 5% action labels; the validation action MSE is 0.0664.  A matched
  no-label baseline is a natural next ablation.

Full-pipeline log: [`artifacts/run_smoke_final.log`](artifacts/run_smoke_final.log).  The gate was later retrained with an additional `agent_target_dist` feature; its log is [`artifacts/train_gate_final2.log`](artifacts/train_gate_final2.log), and the final evaluation is [`artifacts/eval_final2.log`](artifacts/eval_final2.log).  Final metrics: [`artifacts/runs/reach/eval/metrics.json`](artifacts/runs/reach/eval/metrics.json).

## Results (dual-GPU run, reach task)

The same pipeline was then run on the two GPUs with
[`configs/gpu2.yaml`](configs/gpu2.yaml): larger models (5.4–6.8M parameters),
DDP x2 for JEPA/H-JEPA/IDM, 2000 steps per JEPA/IDM stage, 1000 policy steps,
and 20 held-out evaluation tasks.  The full log is
[`artifacts/run_gpu2.log`](artifacts/run_gpu2.log).

![gpu metrics](artifacts/figures/reach_gpu2_metrics.png)

| Item | GPU run |
|---|---|
| Fast policy success (20 tasks) | 0.45 |
| Slow planner success | 0.05 |
| Gate-selected success (threshold 0.5) | 0.35 |
| Gate trigger rate | 0.30 |
| Gate val AUC | 0.434 |
| Token macro-action accuracy (eval) | 0.258 |
| IDM action MSE (5% labels) | 0.0463 |
| Fast policy val action-chunk MSE | 0.0799 |

The GPU run trained and evaluated successfully, but the larger models and
longer schedule **overfit the tiny 240-episode reach dataset**: policy
validation loss is 0.080 (CPU: 0.056), and fast-policy success drops to 45%.
The CPU smoke configuration is currently the better model for this data size.
The GPU run is a validation of the dual-GPU engineering path, not a better
research result.  The GPU policy still beats the slow planner (45% vs 5%), and
the gate at 0.5 is harmful (35%); the gate's validation AUC remains near chance.

## Activation reasoning prototype (Round 13)

A first implementation of the "persistent slow workspace" is in
`src/hjepa_lab/reasoning/` with a demo at `scripts/reasoning_demo.py`:

```bash
PYTHONPATH=src .venv/bin/python scripts/reasoning_demo.py \
  --config configs/smoke_reach.yaml --override device=cpu
```

It caches 128 JEPA goal latents, retrieves them via fast activation/attention,
verifies candidate goals with a JEPA latent readout, and supports
interrupt → checkpoint → resume → commit.

![reasoning metrics](artifacts/figures/reasoning_metrics.png)

| Metric | Result |
|---|---|
| top-1 goal retrieval (100 noisy instructions) | 0.91 |
| interrupt switch success (17 valid switches) | 1.00 |
| resume success after interrupt | 1.00 |
| mean reasoning steps | 3.22 |

This is an interface prototype: the instruction is coordinate features rather
than natural language, and the JEPA query is currently a state readout rather
than a full planner/rollout.  It validates the control path, not full reasoning.

Two follow-up pieces are now implemented:

- `scripts/train_attention.py`: trains the fast attention weights on noisy
  goal-retrieval.  Attention-only top-1 at noise 0.01 goes from 0.697 to 0.717;
  at noise 0.03 from 0.217 to 0.223 (modest; the JEPA readout verifier still does
  most of the work in the workspace).  Joint attention/verifier training is the
  next step.
- `scripts/closed_loop_demo.py`: instruction A → interrupt with B → workspace
  commits B → fast policy moves to B → resume A → fast policy moves to A.  Goal
  switching and resume accuracy are 1.00; fast-policy execution success is
  0.57 / 0.50 on 14 trials, showing that the current action policy generalizes
  worse across goal changes than the reasoning/commit layer.
- `scripts/train_policy_switch.py`: fine-tunes the fast policy on cross-episode
  (current state, other episode's goal) pairs with expert action chunks.  On 31
  valid closed-loop trials, switch success goes from 0.55 → 0.68 and resume
  success from 0.48 → 0.55; original-val success stays 18/20.  This addresses part
  of the policy-generalization bottleneck, but not all of it.

![policy switch comparison](artifacts/figures/policy_switch_comparison.png)

The JEPA action-query interface (`JEPAQuery.score_action_candidates`) is also in
place for future planner/proposal use; the current closed-loop demo uses the
learned fast policy as executor.

## Ecology and online world-model learning (Round 16)

A simple forest-clearing environment was added for testing **continual learning +
evolution**.  The agent must find food, avoid two predator types (fast red vs
slower purple), and can pick up and throw stones to kill a predator.  Predators
use a small chase/wander AI.  A population of tiny policies is evaluated on the
environment, selected by fitness, and mutated over generations.

Crucially, the rendered pixel stream is not a fixed dataset: after every
generation the top elites' trajectories are added to a replay buffer and a small
pixel JEPA is trained online.

```bash
PYTHONPATH=src .venv/bin/python scripts/evolve_eco.py --config configs/eco.yaml
```

Results from the 12-generation prototype (population 24, two training layouts,
three held-out layouts):

| Metric | Result |
|---|---|
| best training fitness | 1.62 → 2.66 |
| mean training fitness | 0.97 → 1.21 |
| final held-out fitness | 2.02 |
| final food eaten / survival | 1.00 / 0.97 |
| online JEPA held-out loss | 0.57 → ~0.05 |
| final kills | 0.0 (stone-kill mechanic exists; not yet reliably learned) |

![eco learning](artifacts/figures/eco_learning.png)

![eco world](artifacts/figures/eco_world.png)

This is a first separation between two loops: evolution learns a compact
sensor-feature policy, while JEPA learns a visual dynamics model from the same
experience stream.  The next step is to couple them (e.g. use JEPA prediction
error as intrinsic reward and/or evolve policies over JEPA latents), and to run
more generations/layouts.


### Kill curriculum: can evolution discover stone use?

The first ecology run rarely killed predators, so a controlled curriculum was
added: one stone, one stationary predator, no food, fixed layout, high kill
reward.  The policy observation now includes **projectile positions, facing,
last action, last reward, last hit and kill count**, so the agent can perceive
the action → stone-in-flight → hit → predator-dead consequence chain.

```bash
PYTHONPATH=src .venv/bin/python scripts/evolve_eco.py --config configs/eco_kill.yaml
PYTHONPATH=src .venv/bin/python scripts/evolve_eco.py --config configs/eco_kill_blind.yaml
```

| Condition | Result |
|---|---|
| observed events, fixed kill layout | first kill at generation 4; final kills 1.0; best fitness 10.2 |
| `observe_events=false` (projectiles/hits/rewards hidden), 30 generations | **0 kills**; best fitness 0.2 |
| observed, randomized layout, 10 generations | 0 kills (harder; not yet learned) |

The observed and blind runs are shown below.  In this controlled task, removing
the projectile/hit/outcome observation prevents the kill behavior from emerging;
this supports the "observation and trial loop" hypothesis.  The randomized
layout is a harder test and is not yet solved.

![kill curriculum](artifacts/figures/eco_kill_learning.png)


## JEPA causal utility test (Round 19)

We tested whether JEPA prediction improves control by reranking fast-policy
action chunks with JEPA latent rollouts to the goal.  On 20 reach validation
episodes:

| Controller | Success | Mean steps |
|---|---|---|
| fast policy only | 0.90 | 19.0 |
| JEPA reranker | 0.85 | 22.25 |

JEPA did **not** improve control; it slightly hurt.  This is an important negative
result: the current JEPA is a useful representation in the pipeline, but it is
not yet a reasoning/planning component.  We should not add JEPA modules whose
predictions never change behavior.

![jepa rerank](artifacts/figures/jepa_rerank.png)

## Grounded language pilot (Round 20)

A first language-conditioned task was added: the teacher says "kill red" or
"kill purple", and the word is appended to the agent observation.  Evolution
must learn to ground the word in which predator to kill.

After 30 generations of evolution:

| Instruction | Target kill rate |
|---|---|
| kill red | 1.00 |
| kill purple | 0.00 |

The policy learned to kill red and to avoid killing red when told "purple", but
it never learned to kill purple.  So language has a partial causal effect, but
there is no full instruction following or composition yet.  The bottleneck may
be the motor skill (aiming at the purple target) as much as the word mapping.

![language](artifacts/figures/eco_language_metrics.png)

This is a grounded instruction experiment, not natural language acquisition.
The next step should be teacher demonstrations / cross-situational grounding and
a curriculum that makes both targets physically learnable before testing
composition.

## Cooperative 3-D world (Stage 1A, Round 20)

A height-map gridworld was added for the cooperative curriculum:

- 6×6 room with z heights 0/1/2;
- height-1 stones can be pushed one cell; height-2 platforms are static;
- the agent can climb if height difference ≤ 1;
- Stage 1A: push a height-1 stone next to a height-2 platform, climb both, eat food;
- policy: 256-wide × 2-layer MLP (larger than earlier 32-wide policies);
- evolution: 64 policies, 60 generations.

The fixed Stage 1A task is solved by generation 2 (food=1, stone_moves=1,
max_height=2, final fitness 13.96).

![coop stage1](/home/Jingbo/ai/jepa/artifacts/figures/coop_stage1_learning.png)

A first Stage 2 was also implemented: two agents, a heavy stone requiring a
synchronised two-agent push, a hidden food side known only to the leader, and 12
continuous communication channels.  A shared 128×2 MLP was evolved for 40
generations (48 policies).

Partial result: the team learns the left-target route (success, 44 steps,
max_height=2), but not the right-target route; message ablation breaks the left
success; role swapping breaks it; the policy is reactive rather than recurrent.
The 12 channels have not become a full protocol or language.

![stage2 learning](artifacts/figures/coop_stage2_learning.png)
![stage2 probes](artifacts/figures/coop_stage2_probes.png)

Not yet implemented: larger/random rooms, the random mover (Stage 1B), a fully
symmetric self/other policy, a recurrent/attention or MAPPO Stage 2 learner, and
message-content analysis.

## Imitation / social learning (Round 22)

A teacher-student imitation experiment was added for Stage 2.  A scripted
teacher sends the target side on channel 0, both agents push the heavy stone,
then the leader climbs to the food.  A shared torch actor (256×2) was trained by
behavior cloning on both target sides and both leader roles.

| Condition | With messages | Messages zeroed |
|---|---|---|
| target left, leader 0 | success | fail |
| target left, leader 1 | success | fail |
| target right, leader 0 | success | fail |
| target right, leader 1 | success | fail |

Unlike the pure-evolution Stage 2 run (left target only), imitation learns all
four target/leader combinations and makes the role assignment transferable.
The message ablation also shows the student actually uses the learned 12-channel
protocol.  The teacher is scripted, so this is teacher-student imitation, not
peer imitation yet.

![imitation](artifacts/figures/coop_imitation_metrics.png)

## Progressive expansion (Round 24)

`expand_policy_genome` performs function-preserving hidden-width growth for the
numpy cooperative actor (old units copied, new units zero-initialised).  A
progressive Stage 2 run evolved 32 → 128 → 256 hidden units, 20 generations
each.  Behaviour was exactly preserved after each expansion, but team success
stayed at 0.50 (the left-target route): width alone did not solve the right
target/role/communication bottleneck.

![progressive](artifacts/figures/coop_progressive_expansion.png)

This is the first concrete test of "expand the model while retaining evolved
weights".  The next expansion should be modular/recurrent/attention-based, and
should use imitation as an inner loop rather than relying only on wider MLPs.

## Stereo object-permanence probe (Round 25)

The first binocular experiment uses a MuJoCo scene with two synchronized 64×64
cameras, a red sphere moving in 3-D, and an occluder.  A shared CNN encodes each
view, a fusion MLP produces a latent per frame, a causal transformer builds the
temporal context, an object-position probe reads (x, y, z), and a JEPA-style
head predicts the next latent.  No food, reward, actions, or policy are used.

| Model | RMSE all | RMSE visible | RMSE occluded |
|---|---:|---:|---:|
| stereo | **0.0129** | **0.0127** | **0.0139** |
| monocular | 0.0220 | 0.0196 | 0.0296 |

Stereo roughly halves occluded-frame 3-D error.  See
[`STEREO_EXPERIMENT.md`](STEREO_EXPERIMENT.md) for architecture and limitations.

A 3-frame future-window probe compared causal, oracle-future and predicted-future
slots.  Real future frames are an upper bound only; predicted future frames use a
forward latent predictor.  Occluded-frame RMSE: causal 0.0281, oracle 0.0109,
predicted 0.0273.  The current forward predictor is still too weak.  See
[`FINAL_ARCHITECTURE.md`](FINAL_ARCHITECTURE.md) for the target fast/slow
architecture.

![stereo occlusion](artifacts/figures/stereo_occlusion.png)

## MuJoCo arm sensorimotor testbed

A P0/P1 scaffold now exposes an arm with stereo vision, proprioception,
touch/force, gravity/accelerometer/gyro and contact audio; see
[`ARM_TESTBED.md`](ARM_TESTBED.md).  It is a sensor/actuator testbed, not yet the
full learned fast/slow controller; a P1 force-reflex / P2 slow scheduler skeleton
is in `src/hjepa_lab/control/arm_reflex.py` (probe:
`scripts/arm_fast_slow_probe.py`).

## What is borrowed from existing research code

The repositories below were cloned into [`references/`](references/) and used
as design references (all MIT licensed):

- [H-JEPA](https://github.com/kevinghst/H-JEPA) — temporal hierarchy, level-2
  encoders over level-1 embeddings, top-down planning, low-level cost in the
  upper latent space.
- [IDM-JEPA](https://github.com/ludperrier/IDM-JEPA) — inverse dynamics head,
  inferred action codes sharing the real-action encoder, semi-supervised action
  labels.
- [LeWorldModel](https://github.com/lucas-maes/le-wm) — compact JEPA latent
  prediction and the idea of online/latent targets with anti-collapse
  regularization.

This repository is a **compact reimplementation** designed for a custom 2-D
pixel world.  It does not import `stable-worldmodel`, Hydra or the original
MuJoCo/OGBench environments.  See [`REFERENCES.md`](REFERENCES.md) for details.

For the complete conversation record, architecture review and phased plan, see
[`MANUAL.md`](MANUAL.md) and [`ROADMAP.md`](ROADMAP.md).  Branch and release
conventions are in [`VERSION_CONTROL.md`](VERSION_CONTROL.md).  The current synthesis of the target
architecture is in [`FINAL_ARCHITECTURE.md`](FINAL_ARCHITECTURE.md).  The installed RL/simulation
stack and environment split are documented in [`RL_STACK.md`](RL_STACK.md).  The bridge between JEPA and a slow LLM such as
DeepSeek is outlined in [`JEPA_LLM_BRIDGE.md`](JEPA_LLM_BRIDGE.md).  Notes on capacity growth and
continual skill acquisition are in [`CAPACITY_GROWTH.md`](CAPACITY_GROWTH.md).  The two-hand Allegro typing
testbed is documented in [`ALLEGRO_TYPING.md`](ALLEGRO_TYPING.md); the HD ALOHA version is in
[`ALLEGRO_TYPING_HD.md`](ALLEGRO_TYPING_HD.md).  The current
perception/embodiment and forward/inverse audit is in
[`SENSOR_AUDIT.md`](SENSOR_AUDIT.md).  A small MuJoCo/PyBullet feasibility
probe is in [`SIM_BACKEND_PROBE.md`](SIM_BACKEND_PROBE.md).

## GPU access

The first GPU check in this session ran inside the default restricted agent
sandbox and failed:

```
$ nvidia-smi
NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.
$ ls /dev/nvidia*
ls: cannot access '/dev/nvidia*': No such file or directory
$ python -c "import torch; print(torch.cuda.is_available())"
False
```

The user's normal shell could run `nvidia-smi`; the difference was the sandbox,
not the host.  Under full sandbox permission the device nodes are present and
the same commands give:

```
$ nvidia-smi
NVIDIA-SMI 620.70.06 ... two NVIDIA RTX A6000 (49,140 MiB each)
$ python -c "import torch; print(torch.cuda.is_available(), torch.cuda.device_count())"
True 2
```

The prepared dual-GPU pipeline was then executed successfully:

```bash
cd /home/Jingbo/ai/jepa
bash scripts/run_gpu2.sh
```

`run_gpu2.sh` launches the JEPA / H-JEPA / IDM stages with
`python -m torch.distributed.run --standalone --nproc_per_node=2`, and the
small policy/token/gate stages on GPU 0.  The config is
[`configs/gpu2.yaml`](configs/gpu2.yaml).  If running through an agent sandbox,
use full sandbox permission so `/dev/nvidia*` is mounted; from the user's own
shell no extra step is needed.

## Known limitations / next steps

1. **Planning quality.**  CEM on the latent cost is weak.  Improve the world
   model (longer training, better hierarchy, more rollout loss), add uncertainty,
   warm-start/gradient MPC, or use the token controller as a proposal
   distribution.  This is the clearest research gap.
2. **Gate calibration.**  Need hard/OOD tasks with more fast failures and
   counterfactual labels ("would slow planning have helped?"), not just "did
   fast fail?".  The current gate labels are a risk proxy.
3. **Planner distillation.**  The fast policy is currently behavior cloning from
   expert demonstrations.  `scripts/distill_planner.py` implements a compact
   single-level version (sample states, run latent CEM, train the policy on
   planner labels); it was smoke-tested but is not yet the headline policy
   because the current planner is weak.  Full two-level amortization is the next
   step.
4. **Token bottleneck.**  Four VQ codes per latent is very coarse; the token
   controller overfits.  Try more tokens, larger data, dropout/early stopping,
   continuous tokens, or query-driven sparse pointers instead of full
   serialization.
5. **Pure pixel-only ablation.**  The current fast system gets 4-D proprioceptive
   velocities as input and uses an auxiliary state probe for grounding.  The
   probe is trained from simulator state labels; it is not used as an oracle in
   the policy/planner path.  The **gate feature vector does include simulator
   state distances** (`agent_block_dist`, `block_target_dist`,
   `agent_target_dist`) as stand-ins for perceived spatial relations; a real
   system must replace them with estimates.  Remove proprio, the state probe and
   these features to test the strict JEPA-only hypothesis.
6. **Push task.**  The contact-rich push task is much harder; the reach task is
   used as the smoke sanity check.  A stronger world model and hierarchy are
   needed before push planning is meaningful.
7. **Scale.**  The CPU smoke models are ~1.5–2M parameters trained for 200–300
   steps; the GPU run uses 5.4–6.8M parameters and 2000 steps.  The GPU run
   overfits the 240-episode reach dataset (fast policy 45% vs 100% CPU).  More
   data, regularization and early stopping are needed before scaling helps.
8. **Not yet wired end-to-end.**  The gate currently invokes the CEM planner as
   its slow path; the token controller is evaluated separately and is not yet
   used as the planner's proposal distribution or as an executable policy.  The
   architecture diagram is the target; this is the implementable skeleton.

## Repository layout

```
configs/                 smoke_reach.yaml, smoke.yaml, gpu2.yaml, eco.yaml, eco_kill.yaml, eco_kill_blind.yaml, eco_language.yaml, coop_stage1.yaml, coop_stage2.yaml, coop_stage2_progressive.yaml, imitate_coop_stage2.yaml, stereo_occlusion.yaml
MANUAL.md                conversation record, architecture review, phase plan
ROADMAP.md               actionable checklist
scripts/                 collect_data.py, train_*.py, evaluate.py, reasoning_demo.py, train_attention.py, closed_loop_demo.py, train_policy_switch.py, evolve_eco.py, evolve_eco_language.py, jepa_rerank_demo.py, evolve_coop_stage1.py, evolve_coop_stage2.py, progressive_coop_stage2.py, imitate_coop_stage2.py, generate_stereo_occlusion.py, train_stereo_jepa.py, run_*.sh
src/hjepa_lab/
  envs/push_world.py     2-D pixel world
  envs/eco_world.py      forest ecology with food, predators, stones
  envs/eco_language.py   grounded kill-red / kill-purple instruction wrapper
  envs/coop_grid.py      3-D height-map cooperative-world scaffold
  envs/coop_multi.py     two-agent heavy-stone signalling world
  data/collect.py        dataset + samplers
  models/                encoders, predictor, JEPA, IDM, hierarchy, policy, tokens, gate, eco_policy, coop_policy, coop_comm_policy, coop_comm_actor, growth, stereo_jepa
  reasoning/             activation memory, attention, event queue, workspace, JEPA query
  eval/                  planning + fast-policy rollout + gate features
  training/common.py     runtime, DDP, EMA, checkpoint/log helpers
  utils/                 seeding, tensor conversion, logging
tests/                   unittest suite
references/              cloned H-JEPA / IDM-JEPA / LeWM repositories (MIT)
artifacts/
  runs/reach/            trained checkpoints, metrics, configs
  runs/eco/              ecology evolution checkpoints and metrics
  figures/               reach rollout and metrics
  data/                  reach and push datasets
```

## Citations

- H-JEPA: W. Zhang, B. Terver, M. Rabbat, Y. LeCun, R. Balestriero.
  *H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning.*
  [arXiv:2610.06805](https://arxiv.org/abs/2610.06805).
- IDM-JEPA: L. Perrier, G. Marceau Caron. *IDM-JEPA: Semi-Supervised Action
  Inference via Inverse Dynamics in Joint-Embedding Predictive Architectures.*
  NeurIPS 2026 workshop. [Project page](https://ludperrier.github.io/IDM-JEPA/).
- LeWorldModel: L. Maes, Q. Le Lidec, D. Scieur, Y. LeCun, R. Balestriero.
  *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from
  Pixels.* NeurIPS 2026. [Project page](https://neurips.cc/virtual/2026/loc/paris/poster/150076).

This testbed is for research exploration; it is not a claim about AGI.
