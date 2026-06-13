---
name: leworldmodel-comprehensive
description: "Complete understanding of LeWorldModel — architecture, loss, SIGReg, training dynamics, paper findings, and implementation details"
metadata: 
  node_type: memory
  type: project
  originSessionId: 47e85be3-08a5-48d1-bedb-9345ad0f6bb7
---

# LeWorldModel (LeWM) — 全面理解

## 概述
LeWM 是第一个无需 EMA、stop-grad、masking 的端到端 JEPA 世界模型。仅用两个损失项（预测 MSE + SIGReg 高斯正则化）实现稳定训练。论文 arXiv:2603.19312，作者 Lucas Maes, Quentin Le Lidec 等。

## 核心创新
1. **扔掉 EMA 和 stop-grad**：这两个是过去 JEPA 防止表征坍缩的权宜之计。SIGReg 直接正则化嵌入分布，无需不对称架构
2. **仅两个损失项**：预测损失 + SIGReg，只有一个可调超参数 λ（默认为 0.1 in paper, 1.0 in tutorial）
3. **端到端联合训练**：编码器和预测器一起训练，梯度同时从预测损失和 SIGReg 流入
4. **无 masking**：与 I-JEPA/V-JEPA/C-JEPA 不同，LeWM 的归纳偏置来自正则化器而非 pretext task

## 架构（本 repo 的小型复现）

### 编码器 (TinyViT, ~5K params)
```python
class TinyViT(nn.Module):
    # 64x64 灰度图, patch_size=8 -> 8x8 grid = 64 patches
    # dim=128, depth=4, heads=4
    # Conv2d patch embedding + sincos_2d position encoding
    # 4层 transformer (_Block: attn + MLP)
    # mean-pool (非CLS token) -> LayerNorm -> Projector
```
- 每帧独立编码，输出 (B, T, 128)
- Projector = Linear + BatchNorm1d（对 SIGReg 很重要）

### 预测器 (ARPredictor)
```python
class ARPredictor(nn.Module):
    # dim=128, depth=4, heads=4, action_dim=2
    # 输入: z (B, T, D) + a (B, T, 2)
    # 加 sincos_1d time positional encoding
    # action 通过 MLP 投影到 dim，用作 CondBlock 的 AdaLN 调制
    # 4层 CondBlock（causal self-attention）
    # LayerNorm -> Projector
```
- 因果注意力 (`is_causal=True`)：t 只看到 ≤t
- 单次前向传播输出所有位置的 next-step prediction（teacher forcing 训练）
- AdaLN-zero 初始化：`weight=0, bias=0`，预测器初始忽略 action
- `rollout()` 方法：给定 z0 和 action 序列，自回归展开

### CondBlock（核心 predictor block）
- AdaLN-zero 来自 DiT：action 产生 6 个调制参数 (shift_attn, scale_attn, gate_attn, shift_mlp, scale_mlp, gate_mlp)
- 调制公式: `x = x + gate * attn(LayerNorm(x) * (1+scale) + shift)`

### SIGReg (无参数，纯数学)
```python
class SIGReg(nn.Module):
    # knots=17 (在 [0,3] 区间), num_proj=1024
    # 17个t点 + 梯形积分权重 * exp(-t²/2)
    # 每步生成随机单位投影向量 A (1024个)
    # 对每个投影方向，计算经验特征函数 vs N(0,1) 特征函数
    # 返回加权积分差异
```
原理：
1. Cramér-Wold 定理：匹配所有一维边缘分布 ⟺ 匹配联合分布
2. Epps-Pulley 检验：用特征函数而非密度函数，处处可微
3. 随机投影使高维计算降为廉价的一维统计量
4. 每次迭代重新采样投影向量（"sketch"），避免过拟合到固定基

## 损失函数
```python
emb = encoder(frames)                                # (B, T, D)
pred = predictor(emb[:, :-1], actions[:, :-1])       # predicted z_{t+1}
tgt = emb[:, 1:]                                     # NOT detached! 端到端
pred_loss = (pred - tgt).pow(2).mean()               # L_pred
sr = sigreg(emb.transpose(0, 1))                     # L_sigreg on (T, B, D)
loss = pred_loss + sigreg_w * sr                     # λ=1.0 in demo
```

## 数据
- ActionedMovingDigit: MNIST digit 在 64×64 canvas 上移动
- 8000 clips, 10 frames each
- 每帧 velocity action ∈ [-1, +1]², V_MAX=5 px/frame
- 边界反弹
- 输出 frames - 0.5（零中心化）

## 训练配置
- AdamW, lr=3e-4, weight_decay=0.05 (仅 2D+ 参数)
- batch_size=32, 4 epochs
- ~5-8 分钟 on M-series Mac

## 论文中的原版 vs 本 repo 差异(FAITHFULNESS.md)
**忠实效仿的：**
- 端到端编码器/预测器训练
- 无 EMA，无 stop-grad，无 masking
- Next-embedding MSE + SIGReg
- 动作条件因果预测器 with zero-init AdaLN

**简化的：**
- 合成移动数字数据（非 PushT/Reacher/Cube/TwoRoom）
- 小型 mean-pool ViT（非 CLS-token ViT）
- 无 MPC/控制评估

## 论文评估结果
- 4个环境: PushT, OGBench-Cube, TwoRoom, Reacher
- LeWM 15M 参数，单 GPU 训练数小时
- 规划速度比 DINO-WM 快 48×
- 性能超越 PLDM，与 DINO-WM 竞争
- 嵌入空间编码物理结构（通过 probing 验证）
- Surprise 检测：对物理违规（瞬移）敏感，对视觉变化（颜色）不敏感
- 时间路径直线化自发出现在训练中（无显式正则化）

## Visualization tools (leworldmodel_extras.py)
- `save_loss_curves()` — 双轴 loss 曲线
- `save_gaussianity()` — 6 个随机方向的投影直方图 vs N(0,1)
- `save_rollout()` — rollout误差曲线 with/without action
- `save_surprise_gif()` — 瞬移实验，error spike 可视化
- `save_input_gif()` — 输入数据带 action 箭头

See also: [[jepa-project-overview]], [[user-wants-context-persistence]]
