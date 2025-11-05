"""
Rewritten, device-safe, and consistent implementations of 6 noise/transforms
for 512x512 (and general HxW) tensor images.

Conventions (kept compatible with your pipeline):
- Gaussian_blur, Gaussian_Noise, Salt_and_Pepper: accept a single Tensor x of shape [B, C, H, W] and return a Tensor.
- Cropout, Dropout, JpegCompression: accept [noised, cover] and return [noised, cover].

All ops are device-aware (use input.device), avoid unnecessary copies,
and keep gradients where appropriate.
"""
from __future__ import annotations

import math
from typing import Tuple, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# -----------------------------
# Utils
# -----------------------------

def _random_float(low: float, high: float) -> float:
    return float(np.random.uniform(low, high))


def _get_random_rectangle_inside(image: torch.Tensor,
                                 height_ratio_range: Tuple[float, float],
                                 width_ratio_range: Tuple[float, float]):
    """
    image: Tensor [B, C, H, W]
    returns: h_start, h_end, w_start, w_end
    """
    H = int(image.shape[2])
    W = int(image.shape[3])

    remaining_h = int(np.rint(_random_float(height_ratio_range[0], height_ratio_range[1]) * H))
    remaining_w = int(np.rint(_random_float(width_ratio_range[0], width_ratio_range[1]) * W))

    h_start = 0 if remaining_h == H else np.random.randint(0, H - remaining_h)
    w_start = 0 if remaining_w == W else np.random.randint(0, W - remaining_w)
    return h_start, h_start + remaining_h, w_start, w_start + remaining_w


# -----------------------------
# Gaussian Blur
# -----------------------------

def _gaussian_kernel_2d(sigma: float, kernel: int, device: torch.device) -> torch.Tensor:
    # Build normalized 2D Gaussian, then renormalize to sum=1 for safety
    sigma2 = float(sigma) * float(sigma)
    r = kernel // 2
    yy, xx = torch.meshgrid(
        torch.arange(-r, r + 1, device=device, dtype=torch.float32),
        torch.arange(-r, r + 1, device=device, dtype=torch.float32),
        indexing="ij",
    )
    # Standard form (no need exact constant since we renormalize)
    w = torch.exp(-(xx * xx + yy * yy) / (2.0 * sigma2))
    w /= w.sum()
    return w


class Gaussian_blur(nn.Module):
    def __init__(self, kernel: int, sigma: float):
        super().__init__()
        k = int(kernel)
        if k % 2 == 0:
            k += 1  # force odd to keep "same" padding exact
        self.kernel = k
        self.sigma = float(sigma)

    def __str__(self):
        return f"Gaussian({self.sigma})"

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B, C, H, W = images.shape
        device = images.device
        kernel_2d = _gaussian_kernel_2d(self.sigma, self.kernel, device)
        kernel = kernel_2d.view(1, 1, self.kernel, self.kernel).expand(C, 1, self.kernel, self.kernel)
        pad = self.kernel // 2
        return F.conv2d(images, kernel, stride=1, padding=pad, groups=C)


# -----------------------------
# Gaussian Noise (channel-shared)
# -----------------------------
class Gaussian_Noise(nn.Module):
    def __init__(self, mean: float, sigma: float):
        super().__init__()
        self.mean = float(mean)
        self.sigma = float(sigma)

    def __str__(self):
        return f"GaussianNoise(mean={self.mean:.2f},sigma={self.sigma:.2f})"

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B, C, H, W = images.shape
        noise = torch.randn(B, 1, H, W, device=images.device) * self.sigma + self.mean
        noise = noise.expand(-1, C, -1, -1)
        return torch.clamp(images + noise, 0.0, 1.0)


# -----------------------------
# Salt & Pepper
# -----------------------------
class Salt_and_Pepper(nn.Module):
    def __init__(self, ratio: float):
        super().__init__()
        r = float(ratio)
        assert 0.0 <= r <= 0.5, "ratio must be in [0, 0.5]"
        self.ratio = r

    def __str__(self):
        return f"SaltPepper(ratio={self.ratio:.2f})"

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        B, C, H, W = images.shape
        # Use torch ops for device consistency
        probs = torch.rand(B, 1, H, W, device=images.device)
        # 0: pepper, 1: salt, else: keep
        pepper = (probs < self.ratio)
        salt = (probs >= self.ratio) & (probs < 2 * self.ratio)
        out = images.clone()
        out[pepper.expand_as(out)] = 0.0
        out[salt.expand_as(out)] = 1.0
        return out


# -----------------------------
# Cropout
# -----------------------------
class Cropout(nn.Module):
    def __init__(self, height_ratio_range: Tuple[float, float], width_ratio_range: Tuple[float, float]):
        super().__init__()
        # Keep compatibility with your sqrt behavior
        self.height_ratio_range = (float(np.sqrt(height_ratio_range[0])), float(np.sqrt(height_ratio_range[1])))
        self.width_ratio_range = (float(np.sqrt(width_ratio_range[0])), float(np.sqrt(width_ratio_range[1])))

    def __str__(self):
        hr = self.height_ratio_range
        wr = self.width_ratio_range
        return f"Cropout(height_ratio_range=({hr[0]:.2f},{hr[1]:.2f}), width_ratio_range=({wr[0]:.2f},{wr[1]:.2f}))"

    def forward(self, noised_image: torch.Tensor) -> torch.Tensor:
        # Only use the noised image, no cover image required
        assert noised_image.dim() == 4  # Ensure the input is of shape [B, C, H, W]

        h0, h1, w0, w1 = _get_random_rectangle_inside(
            noised_image, self.height_ratio_range, self.width_ratio_range
        )
        mask = torch.zeros_like(noised_image)
        mask[:, :, h0:h1, w0:w1] = 1.0

        # Crop out and mix the noised image with the mask applied
        mixed = noised_image * mask  # Apply the mask to the noised image

        return mixed



# -----------------------------
# Dropout (pixel-wise keep/drop from noised, fill with cover)
class Dropout(nn.Module):
    def __init__(self, keep_ratio_range: Tuple[float, float]):
        super().__init__()
        self.keep_min = float(np.sqrt(keep_ratio_range[0]))
        self.keep_max = float(np.sqrt(keep_ratio_range[1]))
        self.keep_ratio_range = keep_ratio_range

    def __str__(self):
        r0, r1 = self.keep_ratio_range
        return f"Dropout({r0:.2f},{r1:.2f})"

    def forward(self, noised_image: torch.Tensor) -> torch.Tensor:
        # Only use the noised image, no cover image required
        B, C, H, W = noised_image.shape
        keep = _random_float(self.keep_min, self.keep_max)
        # Use torch.rand for proper device and gradient safety
        mask = (torch.rand(B, 1, H, W, device=noised_image.device) < keep).float()
        mask = mask.expand_as(noised_image)

        # Apply dropout by keeping parts of the image and discarding others
        mixed = noised_image * mask  # Apply the mask to the noised image

        return mixed


# -----------------------------
# JPEG Compression surrogate (DCT keep-mask)
# -----------------------------

def _gen_filters(size_x: int, size_y: int, dct_or_idct_fun) -> np.ndarray:
    tile = 8
    filters = np.zeros((size_x * size_y, size_x, size_y), dtype=np.float32)
    for k_y in range(size_y):
        for k_x in range(size_x):
            for n_y in range(size_y):
                for n_x in range(size_x):
                    filters[k_y * tile + k_x, n_y, n_x] = (
                        dct_or_idct_fun(n_y, k_y, size_y) * dct_or_idct_fun(n_x, k_x, size_x)
                    )
    return filters


def _get_jpeg_yuv_filter_mask(image_shape: Tuple[int, int], window: int, keep_count: int) -> np.ndarray:
    H, W = image_shape
    mask = np.zeros((window, window), dtype=np.float32)
    # zig-zag order
    order = sorted(((x, y) for x in range(window) for y in range(window)),
                   key=lambda p: (p[0] + p[1], -p[1] if (p[0] + p[1]) % 2 else p[1]))
    for i, j in order[:keep_count]:
        mask[i, j] = 1.0
    tiled = np.tile(mask, (int(np.ceil(H / window)), int(np.ceil(W / window))))[:H, :W]
    return tiled.astype(np.float32)


def _dct_coeff(n, k, N):
    return np.cos(np.pi / N * (n + 0.5) * k)


def _idct_coeff(n, k, N):
    return (int(0 == n) * (-0.5) + np.cos(np.pi / N * (k + 0.5) * n)) * np.sqrt(1.0 / (2.0 * N))


def _rgb2yuv(x: torch.Tensor) -> torch.Tensor:
    y = 0.299 * x[:, 0:1] + 0.587 * x[:, 1:2] + 0.114 * x[:, 2:3]
    u = -0.14713 * x[:, 0:1] - 0.28886 * x[:, 1:2] + 0.436 * x[:, 2:3]
    v = 0.615 * x[:, 0:1] - 0.51499 * x[:, 1:2] - 0.10001 * x[:, 2:3]
    return torch.cat([y, u, v], dim=1)


def _yuv2rgb(x: torch.Tensor) -> torch.Tensor:
    r = x[:, 0:1] + 1.13983 * x[:, 2:3]
    g = x[:, 0:1] - 0.39465 * x[:, 1:2] - 0.58060 * x[:, 2:3]
    b = x[:, 0:1] + 2.03211 * x[:, 1:2]
    return torch.cat([r, g, b], dim=1)


class JpegCompression(nn.Module):
    def __init__(self, device: torch.device | str, yuv_keep_weights=(25, 9, 9)):
        super().__init__()
        self.device = torch.device(device) if isinstance(device, str) else device
        # Precompute DCT/IDCT filters
        self.register_buffer("dct_conv_weights", torch.tensor(_gen_filters(8, 8, _dct_coeff)).unsqueeze(1))
        self.register_buffer("idct_conv_weights", torch.tensor(_gen_filters(8, 8, _idct_coeff)).unsqueeze(1))
        self.yuv_keep_weighs = tuple(int(x) for x in yuv_keep_weights)
        self.jpeg_mask: torch.Tensor | None = None


    def _ensure_mask(self, shape_hw: Tuple[int, int]):
        H, W = shape_hw
        if self.jpeg_mask is None or self.jpeg_mask.shape[1] < H or self.jpeg_mask.shape[2] < W:
            mask = torch.empty((3, H, W), device=self.device)
            for ch, keep in enumerate(self.yuv_keep_weighs):
                m_np = _get_jpeg_yuv_filter_mask((H, W), 8, keep)
                mask[ch] = torch.from_numpy(m_np).to(self.device)
            self.jpeg_mask = mask

    def _apply_conv(self, image: torch.Tensor, which: str) -> torch.Tensor:
        weights = self.dct_conv_weights if which == "dct" else self.idct_conv_weights
        weights = weights.to(image.device)

        B, C, H, W = image.shape
        assert H % 8 == 0 and W % 8 == 0, "H and W must be multiples of 8 (pad beforehand otherwise)."

        outs = []
        for c in range(C):
            x = image[:, c:c + 1]  # [B,1,H,W]
            y = F.conv2d(x, weights, stride=8)  # [B,64,H/8,W/8]

            # ---- 把 [64, H/8, W/8] 的块，复原回 [H, W] ----
            y = y.permute(0, 2, 3, 1)  # [B,H/8,W/8,64]
            y = y.reshape(B, H // 8, W // 8, 8, 8)  # [B,H/8,W/8,8,8]
            y = y.permute(0, 1, 3, 2, 4).contiguous()  # [B,H/8,8,W/8,8]
            y = y.view(B, H, W)  # [B,H,W]
            # ------------------------------------------------

            outs.append(y.unsqueeze(1))  # [B,1,H,W]

        return torch.cat(outs, dim=1)  # [B,C,H,W]

    def forward(self, noised_image: torch.Tensor) -> torch.Tensor:
        x = noised_image
        B, C, H, W = x.shape
        pad_h = (8 - H % 8) % 8
        pad_w = (8 - W % 8) % 8
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        # Convert to YUV, apply DCT, mask, and then apply IDCT
        yuv = _rgb2yuv(x)
        dct = self._apply_conv(yuv, "dct")
        self._ensure_mask((dct.shape[2], dct.shape[3]))
        dct_masked = dct * self.jpeg_mask[None, ...]
        idct = self._apply_conv(dct_masked, "idct")
        rgb = _yuv2rgb(idct)

        # Remove padding if necessary
        if pad_h or pad_w:
            rgb = rgb[:, :, :H, :W]

        return rgb  # Return only the noised image
