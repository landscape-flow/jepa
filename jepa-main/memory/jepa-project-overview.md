---
name: jepa-project-overview
description: What the jepa project is — minimal single-file PyTorch reimplementations of JEPA-family self-supervised learning methods
metadata: 
  node_type: memory
  type: project
  originSessionId: 47e85be3-08a5-48d1-bedb-9345ad0f6bb7
---

The project at `/home/flow/code/jepa/jepa-main/` is a collection of minimal, single-file PyTorch reimplementations of the JEPA (Joint Embedding Predictive Architecture) family, authored by Keon Kim (github.com/keon/jepa).

Each algorithm file is standalone (only depends on torch and torchvision) with a paired `<algo>_extras.py` for visualization and a `<algo>_tutorial.md`:

| File | Method | Dataset | LOC |
|---|---|---|---|
| `ijepa.py` | I-JEPA | CIFAR-10 | 165 |
| `vjepa.py` | V-JEPA | Moving MNIST | 194 |
| `vjepa2.py` | V-JEPA 2 + V-JEPA 2-AC | synthetic moving digits | 314 |
| `vjepa2_1.py` | V-JEPA 2.1 | MNIST + Moving MNIST | 401 |
| `cjepa.py` | C-JEPA | 3-digit bouncing video | 162 |
| `leworldmodel.py` | LeWorldModel | synthetic moving digit | 223 |

Requirements: Python >= 3.10, torch==2.11.0, torchvision==0.26.0, matplotlib==3.10.9, scikit-learn==1.8.0, numpy==2.4.4, pillow==12.2.0.

Runs on CUDA, MPS, or CPU. Datasets auto-download to `./data/`.

See [[user-wants-context-persistence]] for user preferences.
