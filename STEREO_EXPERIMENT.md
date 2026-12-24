# Stereo object-permanence probe (Round 25)

## Question

Does binocular stereo help a temporal world model maintain an object's 3-D
position while it passes behind an occluder?

This is deliberately small: one red sphere, one occluder, two fixed cameras, no
food, no reward, no actions.  It tests **object position persistence**, not full
object abstraction.  `StereoJEPA` is a prediction service: the object-position
head is a readout/probe, not a feedback controller; there is no action loop in
this experiment.

## Data

- MuJoCo scene: floor, occluder, red sphere moving in x and depth y, z fixed;
- two cameras with baseline 0.16 m, 64×64 RGB, synchronized;
- 100 episodes × 32 frames; 80% of frames have the object visible;
- labels: object 3-D world position; visibility derived from red-pixel count.

## Architecture

```
left RGB ─┐
          ├─ shared ConvEncoder ─┐
right RGB ┘                      ├─ concat + MLP fusion → z_t
                                 │
                         causal transformer (2 layers)
                                 │
                   ┌─────────────┴─────────────┐
              object-position probe       next-latent head
                   (3-D position)          (JEPA-style target)
```

- shared CNN for both views: width 16, embed 64;
- fusion MLP: 128 → 64 → 64;
- causal transformer: d_model 64, 2 layers, 4 heads;
- object probe: 64 → 64 → 3 (normalized x,y,z);
- JEPA head predicts z_{t+1}; VICReg on z;
- no action input, no policy, no reward;
- monocular baseline uses the same architecture with the right view zeroed.

## Results

Raw 3-D position RMSE on held-out episodes (world units):

| Model | All frames | Visible | Occluded |
|---|---:|---:|---:|
| Stereo | **0.0129** | **0.0127** | **0.0139** |
| Monocular | 0.0220 | 0.0196 | 0.0296 |

Stereo roughly halves the occluded-frame 3-D error.  This is a first positive
signal for dual cameras on a small temporal object-permanence task.

![stereo occlusion](artifacts/figures/stereo_occlusion.png)

## Limitations

- One object, one occluder, fixed cameras; no object identity or two-object
  individuation;
- position labels are supervised; this is not unsupervised object discovery;
- no action, no active head motion, no touch/force;
- object is a single colored sphere; no shape/part/affordance abstraction;
- object-permanence evaluation is position regression, not a full object-concept
  benchmark.
