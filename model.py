"""单通道前景 logits。推理时先对齐输入网格再 sigmoid。"""
import torch
from torch import nn
import torch.nn.functional as F

from hardnet import Encoder, HarDBlock, conv
from HVA import HVA
from MFA import MFA


class HVASkip(nn.Module):
    """图中未规定四路 HVA 是否共享。这里每级独立，可关闭局部残差。"""
    def __init__(self, cin, cout, width, local):
        super().__init__()
        self.context = HVA(cin, cout, dims=(width, width * 2, width * 4),
                           num_heads=(2, 4, 8), depths=(2, 2, 2))
        self.local = nn.Conv2d(cin, cout, 1) if local else None

    def forward(self, x):
        y = self.context(x, output_size=x.shape[-2:])
        return y if self.local is None else y + self.local(x)


class HarDNetMed(nn.Module):
    """输入 [B,C,H,W]，输出 [B,1,H,W]。输入边长至少 32。"""
    def __init__(self, in_channels=1, width=16, local=True):
        super().__init__()
        if width < 8 or width % 8 or in_channels < 1:
            raise ValueError("width 应为 8 的正整数倍，in_channels 必须大于 0")
        self.encoder = Encoder(in_channels, width)
        channels = self.encoder.channels
        c = width * 8
        self.mfa = MFA(channels[-1], c)
        self.skips = nn.ModuleList()
        self.decoder = nn.ModuleList()
        for level in (3, 2, 1, 0):
            skip_c = (1, 2, 3, 4)[level] * width
            self.skips.append(HVASkip(channels[level], skip_c, width, local))
            refine = HarDBlock(skip_c, self.encoder.growth[level])
            self.decoder.append(nn.Sequential(conv(c + skip_c, skip_c, 1), refine))
            c = refine.out_channels
        self.head = nn.Conv2d(c, 1, 1)

    def forward(self, x):
        size = x.shape[-2:]
        if min(size) < 32:
            raise ValueError("输入图像的两边至少需要 32 个像素")
        features = self.encoder(x)
        y = self.mfa(features[-1])
        for feat, skip, refine in zip(reversed(features[:-1]), self.skips, self.decoder):
            y = F.interpolate(y, size=feat.shape[-2:], mode="bilinear", align_corners=False)
            y = refine(torch.cat([y, skip(feat)], dim=1))
        return self.head(F.interpolate(y, size=size, mode="bilinear", align_corners=False))


if __name__ == "__main__":
    net = HarDNetMed()
    x = torch.randn(1, 1, 255, 321)
    y = net(x)
    assert y.shape == x.shape
    y.mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
    print("Shape", tuple(y.shape), "Parameters", sum(p.numel() for p in net.parameters()))
