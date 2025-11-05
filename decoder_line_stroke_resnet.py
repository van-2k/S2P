# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class ColorSpatialStripeAttention(nn.Module):
    """通道注意力 + 竖直条带注意力。
    先做通道注意力(CA)，再做沿高度的条带注意力(SA_h)，最后做宽度压缩(SqueezeW)。
    """
    def __init__(self, in_channels: int):
        super().__init__()
        # 通道注意力 (SE-like)
        self.ca = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, in_channels // 8, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels // 8, in_channels, 1, bias=False),
            nn.Sigmoid(),
        )
        # 竖直条带注意力: 沿宽度做池化, 保留 H 维结构
        self.sa_h = nn.Sequential(
            nn.Conv2d(in_channels, 1, kernel_size=(7, 1), padding=(3, 0), bias=False),
            nn.Sigmoid(),
        )


    def forward(self, x):
        # CA
        w = self.ca(x)
        x = x * w
        # 竖直条带注意力: 先压缩通道到1，再作为门控
        attn = self.sa_h(x) # (B,1,H,W)
        x = x * attn
        return x


class WatermarkDecoderV2(nn.Module):
    def __init__(self, wm_bits: int = 8, use_pretrained: bool = False):
        super().__init__()
        # ResNet18 主干 (不强制预训练, 避免下载)
        weights = models.ResNet18_Weights.DEFAULT if use_pretrained else None
        resnet = models.resnet18(weights=weights)
        self.feature_extractor = nn.Sequential(*list(resnet.children())[:-2]) # 去掉 pool+fc
        self.attn = ColorSpatialStripeAttention(in_channels=512)
        # 宽度压缩: 对 W 做自适应平均到 1, 保留 H 纹理
        self.squeeze_w = nn.AdaptiveAvgPool2d((None, 1)) # 输出 (H,1)
        # 高度全局池化
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 256), nn.ReLU(inplace=True),
            nn.Linear(256, wm_bits),
        )
        self._init_fc()


    def _init_fc(self):
        for m in self.fc:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)


    def forward(self, image: torch.Tensor) -> torch.Tensor:
        # image: (B,3,H,W)
        feat = self.feature_extractor(image)        # (B,512,H/32,W/32)
        feat = self.attn(feat)                      # 条带注意力
        feat = self.squeeze_w(feat)                 # (B,512,H/32,1)
        feat = self.gap(feat)                       # (B,512,1,1)
        out = self.fc(feat)                         # (B,wm_bits)
        return out

