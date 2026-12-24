"""图 A/D 的调和密集连接。按二进制整除关系直接计算前驱和输出宽度。
参考 https://github.com/PingoLH/Pytorch-HarDNet/blob/master/hardnet.py
以及 https://github.com/PingoLH/FCHarDNet/blob/master/ptsemseg/models/hardnet.py
"""
import torch
from torch import nn


def conv(cin, cout, kernel=3, stride=1):
    # 每组至少 2 个通道，即使 batch=1、空间尺寸=1×1 也能训练。
    groups = next(g for g in (8, 4, 2, 1) if cout % g == 0 and cout // g >= 2)
    return nn.Sequential(
        nn.Conv2d(cin, cout, kernel, stride, kernel // 2, bias=False),
        nn.GroupNorm(groups, cout), nn.ReLU(inplace=True),
    )


class HarDBlock(nn.Module):
    """第 i 层连接 i-2^k，其中 2^k 整除 i。输出奇数层与最后一层。"""
    def __init__(self, cin, growth, depth=8, multiplier=1.7):
        super().__init__()
        widths = [cin]
        self.links = []
        self.layers = nn.ModuleList()
        for i in range(1, depth + 1):
            exponent = (i & -i).bit_length() - 1
            parents = tuple(i - (1 << k) for k in range(exponent + 1))
            width = 2 * int((growth * multiplier ** exponent + 1) // 2)
            self.layers.append(conv(sum(widths[j] for j in parents), width))
            widths.append(width)
            self.links.append(parents)
        self.selected = tuple(j for j in range(1, depth + 1) if j % 2 or j == depth)
        self.out_channels = sum(widths[j] for j in self.selected)

    def forward(self, x):
        nodes = [x]
        for parents, op in zip(self.links, self.layers):
            z = nodes[parents[0]] if len(parents) == 1 else torch.cat([nodes[j] for j in parents], 1)
            nodes.append(op(z))
        return torch.cat([nodes[j] for j in self.selected], 1)


class Encoder(nn.Module):
    def __init__(self, in_channels, width):
        super().__init__()
        self.stem = conv(in_channels, width, stride=2)
        self.blocks = nn.ModuleList()
        self.transitions = nn.ModuleList()
        self.channels = []
        self.growth = [width // 4, 3 * width // 8, width // 2, 3 * width // 4, width]
        c = width
        for i, growth in enumerate(self.growth):
            block = HarDBlock(c, growth)
            self.blocks.append(block)
            self.channels.append(block.out_channels)
            if i < 4:
                c = (2, 3, 4, 6)[i] * width
                self.transitions.append(nn.Sequential(
                    conv(block.out_channels, c, 1), nn.AvgPool2d(2, 2, ceil_mode=True)
                ))

    def forward(self, x):
        features = []
        x = self.stem(x)
        for i, block in enumerate(self.blocks):
            x = block(x)
            features.append(x)
            if i < 4:
                x = self.transitions[i](x)
        return features
