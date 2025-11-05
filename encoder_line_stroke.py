# -*- coding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F


class ColorWatermarkEncoderV2(nn.Module):
    """
    适配“按段承载”的颜色编码器：
    - 输入: watermark (B, wm_bits), orig_colors (B, num_points, 3)
    - 输出: embedded_colors (B, num_points, 3)
    特点:
    * 残差式扰动 + 可控幅度 eps
    * 逐段条件化: 将全局水印特征与每段原始颜色拼接, 逐段预测增量
    """
    def __init__(self, wm_bits=8, num_points=60,
                 eps=1.0,
                 min_mag_8bit=25,     # 最小通道改动：50/255
                 safe_lo=0.20, safe_hi=0.80,   # 原色安全区间
                 enforce_min_mag=True, enforce_safe_dir=True):
        super().__init__()
        self.wm_bits = wm_bits
        self.num_points = num_points   
        self.eps = eps
        self.min_mag = float(min_mag_8bit) / 255.0
        self.safe_lo, self.safe_hi = safe_lo, safe_hi
        self.enforce_min_mag = enforce_min_mag
        self.enforce_safe_dir = enforce_safe_dir


        # 全局水印编码
        self.wm_mlp = nn.Sequential(
        nn.Linear(wm_bits, 128), nn.ReLU(inplace=True),
        nn.Linear(128, 256), nn.ReLU(inplace=True)
        )


        # 逐段颜色扰动预测器（共享权重）
        # 输入: [color_rgb(3) + wm_feat(256)] -> 输出: delta_rgb(3)
        self.delta_head = nn.Sequential(
        nn.Linear(256 + 3, 128), nn.ReLU(inplace=True),
        nn.Linear(128, 64), nn.ReLU(inplace=True),
        nn.Linear(64, 3)
        )


        # 可选: 对输出通道做轻微缩放初始化，避免初期大扰动
        self._init_small()


    def _init_small(self):
        for m in self.delta_head:
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight, gain=0.5)
                nn.init.zeros_(m.bias)


    def forward(self, watermark: torch.Tensor, orig_colors: torch.Tensor) -> torch.Tensor:
        """
        watermark: (B, wm_bits)
        orig_colors: (B, num_points, 3), 值域 [0,1]
        return: (B, num_points, 3), 值域 [0,1]
        """
        B, N, C = orig_colors.shape
        assert N == self.num_points and C == 3, "orig_colors shape mismatch"


        wm_feat = self.wm_mlp(watermark) # (B,256)
        # 广播到每个点: (B,N,256)
        wm_feat_exp = wm_feat.unsqueeze(1).expand(-1, N, -1)


        # 拼接逐段输入: (B,N,259)
        cat = torch.cat([orig_colors, wm_feat_exp], dim=-1)
        # 逐段预测 delta: 先展平到 (B*N,259)
        delta = self.delta_head(cat.view(B * N, -1)) # (B*N,3)
        delta = delta.view(B, N, 3)


        # 控幅 + 残差
        delta = torch.tanh(self.delta_head(cat)) * self.eps    # [-eps, +eps]

        # —— 自适应方向：避免 clamp 吃掉幅度 ——
        if self.enforce_safe_dir:
            lo, hi = self.safe_lo, self.safe_hi
            # 在“危险区”（<lo 或 >hi）强制 delta 指向图像内部；安全区不干预
            dir_pref = torch.where(orig_colors < lo,  1.0, torch.where(orig_colors > hi, -1.0, 0.0))
            # 仅在有偏好时改成绝对值乘方向；无偏好保持网络学习到的符号
            delta = torch.where(dir_pref != 0.0, delta.abs() * dir_pref, delta)

        # —— 平滑最小幅度：保证 |Δ| >= min_mag（避免 sign 断梯度） ——
        if self.enforce_min_mag and self.min_mag > 0:
            mag = delta.abs() + 1e-6
            scale = (self.min_mag / mag).clamp_min(1.0)   # 只放大不足的分量
            delta = (delta * scale).clamp(-self.eps, self.eps)

        embedded = (orig_colors + delta).clamp(0.0, 1.0)
        return embedded


