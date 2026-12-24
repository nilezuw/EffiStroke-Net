"""图 B 的 PyTorch 复现，输入和输出均为 [B, C, H, W]。

HVA 是三阶段编码器，HVABlock 可单独插入现有网络并保持形状。
结构参考
    横纵条带分头 https://github.com/microsoft/CSWin-Transformer
    AFT-simple 公式 (5) https://arxiv.org/abs/2105.14103
    相关 PyTorch 项目 https://github.com/rish-16/aft-pytorch

按图在每条条带内独立执行 AFT-simple。图中没有指定通道数、头数、
条带宽度、MLP 扩展倍数和对齐目标，下面的默认值均为实现选择。
"""

from typing import Optional, Sequence, Tuple

import torch
from torch import Tensor, nn
import torch.nn.functional as F

__all__ = ["HVA", "HVABlock"]


def _pool_stripes(qkv: Tensor, rows: int) -> Tensor:
    """同时计算若干等高条带。输入 [B, heads, H, W, 3, D]，H 是 rows 的倍数。"""
    b, heads, h, w, _, d = qkv.shape
    # T = rows * W。每个头的每个通道在条带内独立归一化。
    q, k, v = qkv.reshape(b, heads, h // rows, rows * w, 3, d).unbind(dim=-2)
    dtype = torch.float32 if k.dtype in (torch.float16, torch.bfloat16) else k.dtype
    weights = F.softmax(k, dim=-2, dtype=dtype)
    context = (weights * v).sum(dim=-2, keepdim=True)
    y = q.sigmoid() * context.to(q.dtype)
    return y.reshape(b, heads, h, w, d)


def _attend_rows(qkv: Tensor, stripe_size: int) -> Tensor:
    """单独处理末尾不足一条的部分，避免补零影响 softmax 分母。"""
    height = qkv.size(2)
    rows = min(stripe_size, height)
    tail = height % rows
    if tail == 0:
        return _pool_stripes(qkv, rows)
    full = _pool_stripes(qkv[:, :, :-tail], rows)
    last = _pool_stripes(qkv[:, :, -tail:], tail)
    return torch.cat((full, last), dim=2)


class HVABlock(nn.Module):
    """等尺寸的横纵注意力块，stripe_size 为水平条带的高度和垂直条带的宽度。"""

    def __init__(
        self,
        dim: int,
        num_heads: int = 4,
        stripe_size: int = 2,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        if num_heads < 2 or num_heads % 2 or dim <= 0 or dim % num_heads:
            raise ValueError("num_heads 必须为正偶数，dim 必须为其正整数倍")
        if not isinstance(stripe_size, int) or stripe_size < 1:
            raise ValueError("stripe_size 必须是正整数")
        hidden = int(dim * mlp_ratio)
        if hidden < 1:
            raise ValueError("MLP 隐藏层的通道数必须至少为 1")
        self.num_heads = num_heads
        self.stripe_size = stripe_size
        self.norm1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim))

    def forward(self, x: Tensor) -> Tensor:
        b, c, h, w = x.shape
        tokens = x.permute(0, 2, 3, 1)
        qkv = self.qkv(self.norm1(tokens))
        qkv = qkv.reshape(b, h, w, 3, self.num_heads, c // self.num_heads)
        horizontal, vertical = qkv.permute(0, 4, 1, 2, 3, 5).chunk(2, dim=1)
        y_h = _attend_rows(horizontal, self.stripe_size)
        # 转置空间轴后复用同一运算，垂直条带覆盖整列方向。
        y_v = _attend_rows(vertical.transpose(2, 3), self.stripe_size).transpose(2, 3)
        fused = torch.cat((y_h, y_v), dim=1).permute(0, 2, 3, 1, 4)
        tokens = tokens + self.proj(fused.reshape(b, h, w, c))
        tokens = tokens + self.mlp(self.norm2(tokens))
        return tokens.permute(0, 3, 1, 2).contiguous()


class HVA(nn.Module):
    """7×7 重叠嵌入 → 三阶段注意力 → 1×1 投影和可选空间对齐。

    每个阶段默认 2 个块。阶段之间选择 3×3、步长 2 的卷积。
    默认输出 [B, out_channels, ceil(H/16), ceil(W/16)]。
    与其他特征对齐时可调用 model(x, output_size=other.shape[-2:])。
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 128,
        *,
        dims: Sequence[int] = (32, 64, 128),
        num_heads: Sequence[int] = (2, 4, 8),
        stripe_sizes: Sequence[int] = (2, 2, 2),
        depths: Sequence[int] = (2, 2, 2),
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        if any(len(seq) != 3 for seq in (dims, num_heads, stripe_sizes, depths)):
            raise ValueError("dims、num_heads、stripe_sizes、depths 均需包含 3 个值")
        if min(in_channels, out_channels, *dims, *depths) < 1:
            raise ValueError("通道数和各阶段深度必须为正数")

        self.embed = nn.Conv2d(in_channels, dims[0], 7, stride=4, padding=3)
        self.stages = nn.ModuleList()
        for i, (dim, heads, size, depth) in enumerate(zip(dims, num_heads, stripe_sizes, depths)):
            layers = []
            if i > 0:
                layers.append(nn.Conv2d(dims[i - 1], dim, 3, stride=2, padding=1))
            layers.extend(HVABlock(dim, heads, size, mlp_ratio) for _ in range(depth))
            self.stages.append(nn.Sequential(*layers))
        self.project = nn.Conv2d(dims[-1], out_channels, 1)

    def forward(self, x: Tensor, output_size: Optional[Tuple[int, int]] = None) -> Tensor:
        x = self.embed(x)
        for stage in self.stages:
            x = stage(x)
        x = self.project(x)
        if output_size is not None and x.shape[-2:] != output_size:
            x = F.interpolate(x, size=output_size, mode="bilinear", align_corners=False)
        return x


if __name__ == "__main__":
    model = HVA(in_channels=3, out_channels=128)
    x = torch.randn(1, 3, 255, 319, requires_grad=True)
    y = model(x)
    assert y.shape == (1, 128, 16, 20)
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    print("HVA OK", tuple(x.shape), "->", tuple(y.shape))
