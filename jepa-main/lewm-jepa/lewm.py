"""LeWorldModel from scratch — step-by-step reproduction.

论文: Maes et al., "LeWorldModel: Stable End-to-End Joint-Embedding
      Predictive Architecture from Pixels" (arXiv 2603.19312)

我们一步步复现，每个组件的理论和实现都会在注释中说明。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from torchvision.datasets import MNIST


# ============================================================================
# Section 1: 基础设施
# ============================================================================

def pick_device():
    """自动选择可用设备: CUDA > MPS (Apple Silicon) > CPU"""
    return "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"


def param_groups(modules, wd):
    """将模块列表中的参数分为 decay 组 和 no-decay 组"""
    np_ = [(n, p) for m in modules for n, p in m.named_parameters() if p.requires_grad]
    nd = [p for n, p in np_ if p.ndim < 2 or n.endswith("bias")]
    d  = [p for n, p in np_ if p.ndim >= 2 and not n.endswith("bias")]
    return [{"params": d, "weight_decay": wd}, {"params": nd, "weight_decay": 0.0}]


def sincos_1d(n, dim):
    """返回 (n, dim) 的一维 sinusoidal 位置编码"""
    pos = torch.arange(n).unsqueeze(1).float()
    div = torch.exp(torch.arange(0, dim, 2).float() * (-math.log(10000.) / dim))
    pe = torch.zeros(n, dim)
    pe[:, 0::2] = torch.sin(pos * div)
    pe[:, 1::2] = torch.cos(pos * div)
    return pe


def sincos_2d(h, w, dim):
    """返回 (h*w, dim) 的二维 sinusoidal 位置编码"""
    assert dim % 4 == 0, "dim 必须能被 4 整除"
    sub = dim // 4
    yy, xx = [t.reshape(-1).float() for t in
              torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")]
    div = torch.exp(torch.arange(0, sub * 2, 2).float() * (-math.log(10000.) / (sub * 2)))
    return torch.cat([
        torch.sin(yy[:, None] * div),
        torch.cos(yy[:, None] * div),
        torch.sin(xx[:, None] * div),
        torch.cos(xx[:, None] * div),
    ], dim=-1)


# ============================================================================
# Section 2: 数据集 — ActionedMovingDigit
# ============================================================================

class ActionedMovingDigit(Dataset):
    """合成移动 MNIST 数字数据集, 每帧有速度 action

    每次 __getitem__ 渲染一个完整的 10 帧 clip:
      - 随机选一个 MNIST 数字, resize 到 20×20
      - 放在 64×64 黑色画布上的随机位置
      - 每帧按照 action (dx, dy) 移动, 碰壁反弹
      - 返回: (10, 1, 64, 64) 零中心化帧 + (10, 2) action 序列
    """

    V_MAX = 5.0

    def __init__(self, root="./data", n_samples=8000, n_frames=10,
                 img_size=64, digit_size=20, seed=0):
        super().__init__()
        mnist = MNIST(root=root, train=True, download=True)
        self.imgs = mnist.data.float() / 255.0             # (60000, 28, 28) → [0, 1]
        self.n_samples  = n_samples
        self.n_frames   = n_frames
        self.img_size   = img_size
        self.digit_size = digit_size

        g = torch.Generator().manual_seed(seed)
        s = img_size - digit_size                           # 数字左上角的移动边界

        self.choices = torch.randint(0, len(self.imgs), (n_samples,), generator=g)
        self.starts  = torch.stack([
            torch.randint(0, s + 1, (n_samples,), generator=g),
            torch.randint(0, s + 1, (n_samples,), generator=g),
        ], dim=1).float()                                   # (n_samples, 2) 初始 (x, y)
        self.actions = torch.rand(n_samples, n_frames, 2, generator=g) * 2 - 1  # [-1, +1]

    def __len__(self):
        return self.n_samples

    def __getitem__(self, i):
        # 取出并 resize 数字
        d = F.interpolate(
            self.imgs[self.choices[i]][None, None],
            (self.digit_size, self.digit_size), mode="bilinear", align_corners=False
        )[0, 0]                                            # → (20, 20)

        p  = self.starts[i].clone()                        # 当前 (x, y)
        mp = self.img_size - self.digit_size               # 最大偏移 (44)
        frames = torch.zeros(self.n_frames, 1, self.img_size, self.img_size)

        for t in range(self.n_frames):
            v = self.actions[i, t] * self.V_MAX            # 实际像素速度
            xi = max(0, min(mp, int(round(p[0].item()))))
            yi = max(0, min(mp, int(round(p[1].item()))))
            frames[t, 0, yi:yi + self.digit_size, xi:xi + self.digit_size] = d

            np_ = p + v                                     # 新位置
            if np_[0] < 0 or np_[0] > mp:                  # 水平反弹
                v[0] = -v[0]; np_[0] = p[0] + v[0]
            if np_[1] < 0 or np_[1] > mp:                  # 垂直反弹
                v[1] = -v[1]; np_[1] = p[1] + v[1]
            p = np_

        return frames - 0.5, self.actions[i]               # 零中心化


# ============================================================================
# Section 3: 编码器 — TinyViT
# ============================================================================
#
# 编码器的作用: 把一帧图像 (1, 64, 64) 压缩成一个 128 维向量 z_t.
#
# 数据流:
#   frame (B*T, 1, 64, 64)
#     → Conv2d patch embedding: 把 8×8 像素块 → 128 维 token
#     → 展平 → (B*T, 64, 128)  其中 64 = (64/8)² 是 patch 数量
#     → 加上 2D 位置编码
#     → 4 层 transformer (_Block)
#     → LayerNorm
#     → mean-pool 所有 patch token → (B*T, 128)  每帧一个向量
#     → Projector (Linear + BatchNorm) → (B*T, 128)
#     → reshape → (B, T, 128)
#
# 三个子组件: _Block, Projector, 以及拼装起来的 TinyViT


# ---------------------------------------------------------------------------
# 3.1 _Block — 标准 Pre-Norm Transformer 块
# ---------------------------------------------------------------------------
# 每个块 = MultiheadAttention + MLP, 都带残差连接和 LayerNorm.
#
# "Pre-Norm" 意味着 LayerNorm 在 attention/MLP 之前, 而不是之后.
# Post-Norm:  x + Attn(LN(x))     ← 原始 Transformer 用的
# Pre-Norm:   LN → Attn → + x     ← 现代 ViT 标配, 训练更稳定
#
# MLP 的隐藏层宽度 = dim * mlp_ratio (默认 4×)

class _Block(nn.Module):
    """标准 Transformer 块: attn + MLP, pre-norm, 残差连接"""

    def __init__(self, dim, heads, mlp_ratio=4.0):
        super().__init__()
        # 两个 LayerNorm: 一个给 attention, 一个给 MLP
        self.n1 = nn.LayerNorm(dim, eps=1e-6)
        self.n2 = nn.LayerNorm(dim, eps=1e-6)

        # nn.MultiheadAttention(dim, heads, batch_first=True)
        # batch_first=True: 输入 shape 是 (B, T, D) 而非 (T, B, D)
        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True)

        # MLP: dim → 4*dim → dim, 中间用 GELU 激活
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(self, x):
        # x: (B, T, D)  其中 T = patch 数量
        h = self.n1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]   # self-attention + 残差
        x = x + self.mlp(self.n2(x))                         # MLP + 残差
        return x


# ---------------------------------------------------------------------------
# 3.2 Projector — 投影头
# ---------------------------------------------------------------------------
# 论文中编码器和预测器后面各有一个 projector.
# 结构: Linear(D, D) + BatchNorm1d(D)
#
# 为什么需要 BatchNorm?
#   ViT 最后一层是 LayerNorm — 它把每个 token 的 D 维做归一化,
#   让所有 token 的 L2 范数相似. 这对 SIGReg 是致命的:
#   SIGReg 需要 embedding 的分布是 N(0, I), 但如果所有 token
#   都在单位球面上(因为 LayerNorm), SIGReg 无法区分"高斯球面"
#   和"退化球面". BatchNorm 打破这种约束, 让不同维度的 scale
#   可以自由变化.
#
# 为什么是 BatchNorm 而非 LayerNorm?
#   BatchNorm 给每个维度独立学习 scale/shift, 让各维度的方差
#   可以不同 — 这正是高斯分布的特征. LayerNorm 则强制各维度
#   方差相同.

class Projector(nn.Module):
    """Linear + BatchNorm1d 投影头"""

    def __init__(self, dim):
        super().__init__()
        self.linear = nn.Linear(dim, dim)
        self.bn = nn.BatchNorm1d(dim)

    def forward(self, x):
        # x: (*, D)  任意前导维度
        shape = x.shape
        y = self.linear(x.reshape(-1, shape[-1]))          # 展平 → (N, D)

        # 当 batch_size=1 时, BatchNorm1d 在训练模式下会崩溃
        # (因为方差是 0). 这时用 running_mean/var 做 inference.
        if self.training and y.size(0) == 1:
            y = F.batch_norm(y, self.bn.running_mean, self.bn.running_var,
                             self.bn.weight, self.bn.bias, training=False)
        else:
            y = self.bn(y)

        return y.view(shape)


# ---------------------------------------------------------------------------
# 3.3 TinyViT — 小型的 Vision Transformer 编码器
# ---------------------------------------------------------------------------
# 把以上组件拼装起来.
#
# 参数:
#   img_size=64   — 输入图像大小
#   patch_size=8  — 每个 patch 是 8×8, 总共 (64/8)² = 64 个 patch
#   in_chans=1    — 灰度图, 单通道
#   dim=128       — 嵌入维度
#   depth=4       — transformer 层数
#   heads=4       — 注意力头数
#
# 论文原版是 ViT-Tiny (12 layers, dim=192, 5M params).
# 这里用 depth=4, dim=128 — 更小的版本, 更快训练.

class TinyViT(nn.Module):
    """小型 ViT: patch embed → pos enc → transformer blocks → pool → project"""

    def __init__(self, img_size=64, patch_size=8, in_chans=1, dim=128, depth=4, heads=4):
        super().__init__()
        self.s_grid = img_size // patch_size               # 8, 每边的 patch 数
        self.dim    = dim

        # 1) Patch embedding: Conv2d(stride=patch_size) 一次完成切块+投影
        #    (B*T, 1, 64, 64) → (B*T, 128, 8, 8)
        self.proj = nn.Conv2d(in_chans, dim,
                              kernel_size=patch_size, stride=patch_size)

        # 2) 位置编码: register_buffer = 不是参数, 但随模型迁移和保存
        #    维度: (8*8, 128) = (64, 128)
        self.register_buffer("pos", sincos_2d(self.s_grid, self.s_grid, dim))

        # 3) Transformer 层
        self.blocks = nn.ModuleList([_Block(dim, heads) for _ in range(depth)])

        # 4) 最后一层 LayerNorm + 投影头
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.projector = Projector(dim)

    def forward(self, frames):
        # frames: (B, T, 1, 64, 64)  — batch, 时间, 通道, H, W
        B, T = frames.size(0), frames.size(1)

        # --- Step 1: Patch embedding ---
        # 把所有帧 flatten 成一个大 batch: (B*T, 1, 64, 64)
        # 通过 Conv2d: (B*T, 128, 8, 8)
        # flatten + transpose: (B*T, 64, 128)  其中 64 = 8×8 个 patch
        x = self.proj(frames.reshape(B * T, *frames.shape[2:]))
        x = x.flatten(2).transpose(1, 2)        # (B*T, num_patches, dim)

        # --- Step 2: 加位置编码 ---
        # pos: (64, 128) → 广播到 (B*T, 64, 128)
        x = x + self.pos[None]

        # --- Step 3: 过 transformer ---
        for blk in self.blocks:
            x = blk(x)

        # --- Step 4: 池化 + 投影 ---
        # mean(1): 把 64 个 patch token 取平均 → (B*T, 128)
        # view: (B*T, 128) → (B, T, 128)
        # projector: (BT, D) → batch_norm → (B, T, D)
        x = self.norm(x).mean(1).view(B, T, self.dim)
        return self.projector(x)
