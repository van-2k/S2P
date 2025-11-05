# -*- coding: utf-8 -*-
import torch
from typing import Optional

def render_line_strips(
    img: torch.Tensor,                # (B, C, H, W)
    coords_px: torch.Tensor,          # (B, N, 2)  每个为条带“中心”坐标 (x, y)
    colors: torch.Tensor,             # (B, N, 3)  对应的目标颜色 (R,G,B) ∈ [0,1]
    strip_len_px: int = 6,
    strip_half_w_px: float = 0.5,
    sigma: float = 1.0,
    core_half_w_px: int = 1,          # 中心硬核半宽（像素），保证中心 mask≈1
    core_gain: float = 12.0,          # 硬核的 Sigmoid 斜率（越大越接近硬矩形）
    valid_mask: Optional[torch.Tensor] = None  # (B, N) 可选；0 的位置不渲染
) -> torch.Tensor:
    """
    在批量图像上按 (x,y) 作为中心绘制竖直条带，并将对应颜色写入（软边缘 + 中心硬核）。
    Args:
      img: (B, C, H, W)
      coords_px: (B, N, 2)  每个 strip 的中心像素坐标 (x, y)
      colors: (B, N, 3)     strip 颜色（encoder 输出）
      strip_len_px:         条带长度（沿 y）
      strip_half_w_px:      条带半宽（沿 x），总宽约 2*half_w
      sigma:                边缘软化参数（越大边越软）
      core_half_w_px:       中心硬核半宽（保证中心像素 mask≈1）
      core_gain:            中心硬核 Sigmoid 斜率
      valid_mask:           (B, N) 可选，0 表示该条不渲染（用于 padding）
    Returns:
      out: (B, C, H, W)
    """
    assert img.dim() == 4 and coords_px.dim() == 3 and colors.dim() == 3, "shape mismatch"
    B, C, H, W = img.shape
    N = coords_px.shape[1]
    device = img.device
    dtype = img.dtype

    # 网格（广播到 B 维）
    ys = torch.arange(H, device=device, dtype=dtype).view(1, H, 1)  # (1,H,1)
    xs = torch.arange(W, device=device, dtype=dtype).view(1, 1, W)  # (1,1,W)

    out = img.clone()
    # 软窗斜率（sigma 越大越软，这里反比）
    soft = 10.0 / max(1e-6, float(sigma))

    # 若提供 valid_mask，准备成 (B,N,1,1) 参与广播
    if valid_mask is not None:
        valid_mask = valid_mask.to(device=device, dtype=dtype).view(B, N, 1, 1)

    for i in range(N):
        # (B,1,1) 中心
        x0 = coords_px[:, i, 0].to(dtype).view(B, 1, 1)
        y0 = coords_px[:, i, 1].to(dtype).view(B, 1, 1)

        # 沿 y 的上下边界（中心对称）
        y_top = y0 - (strip_len_px // 2)
        y_bot = y_top + strip_len_px

        # —— 软窗：原有 x_in / y_in（0~1）——
        x_in = torch.sigmoid((xs - (x0 - strip_half_w_px) + 0.5) * soft) * \
               (1.0 - torch.sigmoid((xs - (x0 + strip_half_w_px) + 0.5) * soft))    # (B,H,W)
        y_in = torch.sigmoid((ys - y_top + 0.5) * soft) * \
               (1.0 - torch.sigmoid((ys - y_bot + 0.5) * soft))                      # (B,H,W)
        mask_soft = (x_in * y_in).unsqueeze(1)                                        # (B,1,H,W)

        # —— 中心硬核：保证中心若干列像素的 mask≈1（不稀释 Δcolor）——
        # 用高斜率 sigmoid 逼近 |x-x0| <= core_half_w_px 的矩形窗
        if core_half_w_px > 0 and core_gain > 0:
            # —— 沿 x 的硬核 —— 
            dx = (xs - x0).abs()  # (B,H,W)
            core_x = torch.sigmoid(core_gain * ((core_half_w_px + 0.5) - dx))  # (B,H,W)

            # —— 沿 y 的硬核：让“中心硬核”只在条带纵向长度内生效 —— 
            # 假设已算好每条带的 y_top, y_bot（像你已有的 mask_soft 一样）
            core_y = torch.sigmoid(core_gain * (ys - y_top + 0.5)) * \
                    (1.0 - torch.sigmoid(core_gain * (ys - y_bot + 0.5)))     # (B,H,W)

            # 组合成二维硬核（矩形）
            core_mask = (core_x * core_y).unsqueeze(1)  # (B,1,H,W)

            # 融合：中心优先，边缘仍由软窗决定
            mask = core_mask + (1.0 - core_mask) * mask_soft                         # (B,1,H,W)
        else:
            mask = mask_soft

        # 若给了 valid_mask，屏蔽掉无效条
        if valid_mask is not None:
            mask = mask * valid_mask[:, i]  # (B,1,H,W) * (B,1,1)

        # 展开颜色到空间
        col = colors[:, i].to(dtype).view(B, 1, 1, 3).expand(-1, H, W, -1).permute(0, 3, 1, 2)  # (B,3,H,W)

        # 混合写入
        out = out * (1.0 - mask) + col * mask

    return out
