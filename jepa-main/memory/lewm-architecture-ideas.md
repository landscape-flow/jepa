---
name: lewm-architecture-ideas
description: "Architecture improvement directions discussed — dataset limitations, language integration, high-dim action encoding"
metadata: 
  node_type: memory
  type: project
  originSessionId: 47e85be3-08a5-48d1-bedb-9345ad0f6bb7
---

# LeWM 架构改进思路

## Toy Dataset 的局限与改进方向

当前 `ActionedMovingDigit` 的简化：

| 局限 | 具体表现 | 改进方向 |
|---|---|---|
| 一阶动力学 | `p += v`，action 直接是速度 | 改为 `v += a; p += v`，加速度驱动 |
| 单物体 | 一个数字，无交互 | 多数字、碰撞检测 |
| 无噪声 | 完美渲染，无模糊 | 运动模糊、高斯噪声 |
| 确定性 | 同输入必同输出 | 引入环境随机性 |
| 低维 action | 2D 速度向量 | 高维关节控制 |

真实世界 → toy 的核心落差：toy 的预测退化成线性外推，真实环境需要学接触力学、惯性、遮挡推理。

## 语言指令集成 (三个方案)

**方案 A: Language as Goal Encoder（最自然，不改架构）**
```
z_goal = text_encoder("把方块推到右边")  
# 替代 image_goal，进入相同的 MPC planning 流程
# 需要对比学习对齐 text embedding 和 image embedding 空间
```

**方案 B: Language as Predictor Context（task token prepend）**
```
task_emb = text_encoder("推方块，别碰红色区域")
z_with_context = [task_emb, z0, z1, z2, ...]
predictor(z_with_context, actions)  
# 语言影响每步的动力学预测，约束"怎么走"
# 因果注意力让所有 token 都能看到 task_emb
```

**方案 C: Language Conditions Encoder（cross-attention）**
```
z_t = encoder(image_t, text_emb)  
# 文本引导编码器关注图像特定区域
# 在小型 ViT 上意义不大，多物体场景才有价值
```

**推荐**: A + B 组合 — 语言既提供 goal 又提供 task context，贴合 LeWM task-agnostic 的设计哲学。

## 高维 Action 处理

**当前 act_proj 本身就是一个 encoder**:
```python
self.act_proj = nn.Sequential(
    nn.Linear(action_dim, dim), nn.SiLU(), nn.Linear(dim, dim))
```

**判断标准**:
- `action_dim < latent_dim` → 简单 MLP 足够（现状）
- `action_dim >> latent_dim` → 需要更深/更宽的 MLP 压缩
- action 有时序冗余 → 可加 causal transformer 做时序编码
- action 多模态 → 各自 encode 后融合

**AdaLN-zero 的容错性**: 初始化时 weight=0, bias=0，预测器初始忽略所有 action。即使 action encoder 设计不够好，模型不会崩溃，只是收敛慢或 action 利用率低。

**真正必要的**:
- action 和 latent 维度对齐（`act_proj` 输出 = dim）
- 时间对齐（`a_t` 对应 `z_t → z_{t+1}`）
- AdaLN 瓶颈（每层 6×dim 调制参数，防过拟合）

**不必过度的**:
- 很深的 action encoder（MLP 已够）
- 把 action 当 token 塞序列（AdaLN 区分"状态"和"干预"更优）
- 对 action 因果 masking（teacher forcing 时未来 action 已知）

## 设计哲学

LeWM 之美在模块化 — 三个组件职责清晰且相互独立：
1. **SIGReg** → 表征不坍缩
2. **AdaLN** → action 条件注入
3. **Goal embedding** → planning 目标

加语言/高维 action/声音/触觉 = 在框架上加新"条件源"，核心三件套不动。

See also: [[leworldmodel-comprehensive]], [[lewm-subproject]]
