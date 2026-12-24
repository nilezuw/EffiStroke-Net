"""图 C 的五分支多尺度特征聚合，输入和输出均为 [B, C, H, W]。

参考 MMSegmentation 中的深度可分离 ASPP 结构
https://github.com/open-mmlab/mmsegmentation/blob/main/mmseg/models/decode_heads/sep_aspp_head.py

按图保留直接的全局平均池化分支，拼接后使用 1×1 卷积混合通道。
图中未标出归一化和激活层，本实现也未额外加入。
"""

from typing import Optional, Sequence

import torch
from torch import Tensor, nn
import torch.nn.functional as F

__all__ = ["MFA"]


class MFA(nn.Module):
    """并联 1×1 卷积、三路空洞深度可分离卷积和全局平均池化。

    默认保持输入通道数和空间尺寸。branch_channels 控制前四路各自的
    输出通道数，默认取输出通道数的 1/4（向下取整，最小为 1）。
    全局池化分支保留输入的全部通道。
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: Optional[int] = None,
        *,
        branch_channels: Optional[int] = None,
        dilations: Sequence[int] = (2, 3, 4),
    ) -> None:
        super().__init__()
        if out_channels is None:
            out_channels = in_channels
        if branch_channels is None:
            branch_channels = max(1, out_channels // 4)
        if min(in_channels, out_channels, branch_channels) < 1:
            raise ValueError("通道数必须为正数")
        if len(dilations) != 3 or any(not isinstance(r, int) or r < 1 for r in dilations):
            raise ValueError("dilations 需包含 3 个正整数")

        self.pointwise = nn.Conv2d(in_channels, branch_channels, 1)
        self.atrous = nn.ModuleList(
            nn.Sequential(
                nn.Conv2d(
                    in_channels, in_channels, kernel_size=3,
                    padding=r, dilation=r, groups=in_channels, bias=False,
                ),
                nn.Conv2d(in_channels, branch_channels, 1),
            )
            for r in dilations
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.mix = nn.Conv2d(4 * branch_channels + in_channels, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        features = [self.pointwise(x)]
        features.extend(branch(x) for branch in self.atrous)
        # 将 1×1 池化结果复制到每个空间位置。
        features.append(F.interpolate(self.pool(x), size=x.shape[-2:], mode="nearest"))
        return self.mix(torch.cat(features, dim=1))


if __name__ == "__main__":
    model = MFA(in_channels=128, out_channels=64)
    x = torch.randn(1, 128, 17, 21, requires_grad=True)
    y = model(x)
    assert y.shape == (1, 64, 17, 21)
    y.square().mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()
    print("MFA OK", tuple(x.shape), "->", tuple(y.shape))
