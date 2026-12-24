# JEPA ↔ DeepSeek bridge

**Status:** design note, not yet wired to a live API.

## 1. The interface boundary

A public LLM API accepts **text and, depending on the model, images**; it does
not accept raw JEPA latent vectors.  So there is no direct `z -> DeepSeek`
connection through an API.

The useful connection is a **translation / control bridge**:

```
local fast loop (always on)
  vision + proprio + force/audio
        │
        ├── JEPA encoder / action-conditioned predictor
        │        │
        │        ├── fast feedback (short horizon, high rate)
        │        └── probe / event summary
        │                   │
        │                   ▼
        │           text or rendered image
        │                   │
        │                   ▼
        └────────── DeepSeek slow planner (seconds, async)
                            │
                            ▼
                 goal / option / constraint / interrupt
                            │
                            ▼
                 local goal encoder → fast skill policy
                            │
                            ▼
                         action chunk
```

The slow model never sits inside the 100–500 Hz arm loop.  It is an
event-triggered consultant and, during training, a teacher.

## 2. Four possible bridges

### A. State/event verbalizer (recommended first)

JEPA or its probe heads produce a compact structured summary, e.g.:

```json
{
  "hand": [0.48, 0.0, 0.23],
  "object_visible": true,
  "predicted_contact_in": 0.12,
  "predicted_contact_force": 18.4,
  "uncertainty": 0.21,
  "goal_progress": 0.7
}
```

The slow model consumes this text.  This loses detail but is compatible with
any text-only API and is enough for high-level choices.

### B. Image bridge

Send current stereo frames (and optionally rendered predicted frames) to a
multimodal API.  This preserves spatial information, but:

- JEPA latent futures need an image decoder to become frames;
- rendering a predicted latent is not the same as receiving an actual future;
- image/video tokens are expensive and slow.

### C. Offline teacher / distillation

Use DeepSeek to generate plans, subgoal labels, event descriptions or option
sequences on recorded observations.  Then train a **local** slow workspace and
the fast skill policy by imitation/distillation.  This is the best use of an
API when latency matters, because the API is not needed at test time.

### D. Latent injection into an open-weight model

If we run an open DeepSeek checkpoint locally, we can add a cross-attention /
prefix adapter that consumes JEPA tokens (soft prompts, memory tokens).  This is
not possible with the public API.  It is a long-term option, not the first
experiment.

## 3. What "a thought recompiles into a complex action" means

The slow system emits a **compressed goal/option**, not a motor trajectory:

```
thought = "pick up the red block"
  -> option token: PICK(target=red)
  -> local goal encoder -> goal latent g
  -> fast skill policy: a_chunk = π_skill(obs, g)
  -> fast feedback: JEPA/proprio/force corrects the chunk
```

The "compilation" is in learned weights, not in the LLM:

- DeepSeek selects a skill, target, constraint or subgoal;
- a local **skill compiler / goal-conditioned policy** expands it into actions;
- the fast loop handles tactile/visual feedback and timing;
- slow system monitors surprise/error and may interrupt.

This is why a single thought can produce a long action sequence: the sequence
has been compiled into a fast skill during training.  If every step required a
new DeepSeek call, it would be slow and fragile.

## 4. Skydive analogy

If you mean OpenAI Skydive, it is a continuous computer-use agent: it streams
desktop frames instead of doing a screenshot/think/click loop, and separates a
fast execution path from a slower reasoning path sharing context.  That pattern
is relevant to our **scheduling**, not proof that an LLM can be our controller.

The useful lessons are:

- continuous observation stream;
- shared context between fast and slow paths;
- slow reasoning on demand / after an action burst or surprise;
- avoid paying an LLM reasoning call for every low-level step.

Our fast path is still different: we want a local action controller/JEPA loop,
not a language model producing every control token.

References: [MiniSkydive: System 1–2 coordination with shared context](https://arxiv.org/html/2612.35593#2),
[Open-Skydive](https://github.com/AidenNovak/open-skydive#1).

## 5. Training sequence

1. **Fast skill policy** on a standard simulator: MetaWorld reach/push, later
   RoboSuite Lift.  Train a goal-conditioned policy (PPO/BC).
2. **Option-conditioned fast policy**: input a slow token / skill ID + parameters;
   output action chunks.
3. **Slow scheduler** first scripted, then DeepSeek API asynchronous and
   event-triggered; compare scripted vs LLM.
4. **JEPA action-conditioned predictor**: train on rollouts; use it in the fast
   loop and as a slow-system mental simulator; test causal control benefit.
5. **Distillation/consolidation**: DeepSeek plans and repeated slow decisions are
   compiled into fast skills.
6. **Complex composition**: multiple options in sequence; measure whether a
   single high-level thought invokes a long, correct skill sequence.

## 6. DeepSeek API configuration

Local secrets live in `.env` (ignored by git; `chmod 600`):

```bash
cp .env.example .env
# edit .env, set DEEPSEEK_API_KEY
```

The short slow-planner context is in `configs/deepseek_slow.yaml`; it asks for
one compact JSON object with `goal`, `option`, `target` and `confidence`, with
temperature 0 and a small token budget.  A smoke test is:

```bash
PYTHONPATH=src .venv/bin/python scripts/check_deepseek.py
```

The API key is never logged or committed.  The current key was provided in
chat, so rotate it when convenient.

## 7. What is needed to start the live API part

- `DEEPSEEK_API_KEY` in the environment (not committed to git);
- model name and whether the chosen API accepts images;
- first task: MetaWorld reach/push, RoboSuite Lift, or the custom arm;
- an agreement that DeepSeek is the **slow consultant**, not the high-frequency
  controller.
