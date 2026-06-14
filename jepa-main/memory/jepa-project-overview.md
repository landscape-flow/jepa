---
name: jepa-project-overview
description: "JEPA project structure — all algorithms, sub-projects, and file layout"
metadata: 
  node_type: memory
  type: project
  originSessionId: 47e85be3-08a5-48d1-bedb-9345ad0f6bb7
---

# JEPA 项目总览

## 原项目 (keon/jepa)
Minimal single-file PyTorch reimplementations of the JEPA family:

| File | Method | Dataset | LOC |
|---|---|---|---|
| `ijepa.py` | I-JEPA | CIFAR-10 | 165 |
| `vjepa.py` | V-JEPA | Moving MNIST | 194 |
| `vjepa2.py` | V-JEPA 2 + V-JEPA 2-AC | synthetic moving digits | 314 |
| `vjepa2_1.py` | V-JEPA 2.1 | MNIST + Moving MNIST | 401 |
| `cjepa.py` | C-JEPA | 3-digit bouncing video | 162 |
| `leworldmodel.py` | LeWorldModel | synthetic moving digit | 223 |

Requirements: Python >= 3.10, torch==2.11.0, torchvision==0.26.0

## 子项目

### lewm-jepa/
逐步从零复现 LeWorldModel 的 toy 版本（纯 PyTorch，无 Lightning/Hydra）。
- `lewm.py` — 完整复现，750 行，6 sections

### lewm-lightning/
使用 Lightning + Hydra 框架，基于官方 `lucas-maes/le-wm` 架构的 PushT 实验。

### le-wm-main/
官方源码 (unzipped from `le-wm-main.zip`).

## 依赖安装备忘
Tsinghua mirror 可通过代理问题:
```bash
uv pip install <pkg> -i https://mirrors.tuna.tsinghua.edu.cn/pypi/web/simple --trusted-host mirrors.tuna.tsinghua.edu.cn
```

See also: [[leworldmodel-comprehensive]], [[lewm-architecture-ideas]]
