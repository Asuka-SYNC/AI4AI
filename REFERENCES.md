# References and code provenance

The following repositories were cloned into `references/` (all MIT):

| Repository | Used for |
|---|---|
| [kevinghst/H-JEPA](https://github.com/kevinghst/H-JEPA) | Hierarchical JEPA design: level-2 encoder over level-1 embeddings, temporal stride, top-down planning, upper-level cost for lower-level planning, rollout training. |
| [ludperrier/IDM-JEPA](https://github.com/ludperrier/IDM-JEPA) | Inverse dynamics model, shared action encoder for inferred/real actions, semi-supervised action masking, LeWorldModel-based training loop. |
| [lucas-maes/le-wm](https://github.com/lucas-maes/le-wm) | Compact JEPA implementation and latent prediction training; SIGReg/anti-collapse inspiration. |

Our implementation is a compact reimplementation for a custom 2-D pixel world.
It does not import those repositories at runtime because they depend on
`stable-worldmodel`, Hydra, MuJoCo/OGBench and their own datasets.  The design
choices are attributed above.  No code from those repositories is vendored into
`src/`; they remain intact for inspection and comparison.

Relevant papers:

- H-JEPA: W. Zhang, B. Terver, M. Rabbat, Y. LeCun, R. Balestriero.
  *H-JEPA: End-to-End Learning of Hierarchical World Models for Visual Planning.*
  arXiv:2610.06805, 2026.
- IDM-JEPA: L. Perrier, G. Marceau Caron. *IDM-JEPA: Semi-Supervised Action
  Inference via Inverse Dynamics in Joint-Embedding Predictive Architectures.*
  NeurIPS 2026 workshop.
- LeWorldModel: L. Maes, Q. Le Lidec, D. Scieur, Y. LeCun, R. Balestriero.
  *LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture from
  Pixels.* NeurIPS 2026.
- V-JEPA 2: M. Assran et al. *V-JEPA 2: Self-Supervised Video Models Enable
  Understanding, Prediction and Planning.* arXiv:2506.09985, 2025.
