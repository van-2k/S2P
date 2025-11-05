# -*- coding: utf-8 -*-
import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, random_split
from torchvision.utils import save_image
import time
import cv2


from svg_dataloader_carrier_paths import ImageDataCarrierPaths
from render_line_strips import render_line_strips


# 复用你现有的模型与噪声
from encoder_line_stroke import ColorWatermarkEncoderV2 as ColorWatermarkEncoder
from decoder_line_stroke_resnet import WatermarkDecoderV2 as WatermarkDecoder
from Noise_pipeline import apply_noise

SAVE_PATH = "save_stroke_pth_02"
os.makedirs(SAVE_PATH, exist_ok=True)


def svg_coords_to_png_int(coords: torch.Tensor,
                          viewbox: tuple,
                          out_w: int, out_h: int,
                          preserve_aspect_ratio: str = "xMidYMid meet") -> torch.Tensor:
    # 与你现有实现一致：SVG 用户坐标 → PNG 像素坐标（四舍五入+裁剪）
    assert coords.dim() == 2 or (coords.dim() == 3 and coords.size(-1) == 2)
    if coords.dim() == 2:
        coords = coords.unsqueeze(0)
    minx, miny, vw, vh = map(float, viewbox)
    device = coords.device
    x = coords[..., 0].to(torch.float32)
    y = coords[..., 1].to(torch.float32)
    vw_t = torch.tensor(vw, dtype=torch.float32, device=device)
    vh_t = torch.tensor(vh, dtype=torch.float32, device=device)
    minx_t = torch.tensor(minx, dtype=torch.float32, device=device)
    miny_t = torch.tensor(miny, dtype=torch.float32, device=device)
    outw_t = torch.tensor(float(out_w), dtype=torch.float32, device=device)
    outh_t = torch.tensor(float(out_h), dtype=torch.float32, device=device)


    sx = outw_t / vw_t
    sy = outh_t / vh_t
    s = torch.minimum(sx, sy)
    tx = (outw_t - s * vw_t) * 0.5 - s * minx_t
    ty = (outh_t - s * vh_t) * 0.5 - s * miny_t


    px = s * x + tx
    py = s * y + ty
    px = torch.clamp(torch.round(px), 0, out_w - 1).long()
    py = torch.clamp(torch.round(py), 0, out_h - 1).long()
    out = torch.stack([px, py], dim=-1)
    return out


def _ensure_num_points(t: torch.Tensor, target_n: int, pad_value: float = 0.0) -> torch.Tensor:
    """Ensure tensor has shape (B, target_n, D) by truncating or padding on dim=1.
    Accepts (B, N, D) or (N, D) and returns (B, target_n, D).
    """
    if t.dim() == 2:
        t = t.unsqueeze(0)
    if t.dim() != 3:
        return t
    B, N, D = t.shape
    if N == target_n:
        return t
    if N > target_n:
        return t[:, :target_n, :]
    pad = t.new_full((B, target_n - N, D), pad_value)
    return torch.cat([t, pad], dim=1)

def main():
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # 数据集（使用拆分后输出目录），并划分训练/验证
    folder = "dataset/train"
    dataset = ImageDataCarrierPaths(folder, num_points=60)
    total_len = len(dataset)
    val_len = max(1, int(0.1 * total_len))
    train_len = max(1, total_len - val_len)
    train_set, val_set = random_split(dataset, [train_len, val_len], generator=torch.Generator().manual_seed(42))
    dataloader = DataLoader(train_set, batch_size=6, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_set, batch_size=6, shuffle=False, drop_last=False)

    # 模型
    encoder = ColorWatermarkEncoder(wm_bits=8, num_points=60).to(device)
    decoder = WatermarkDecoder().to(device)

    # 优化与损失
    optimizer = torch.optim.Adam(list(encoder.parameters()) + list(decoder.parameters()), lr=1e-5)
    bce = nn.BCEWithLogitsLoss()
    l2 = nn.MSELoss()

    for epoch in range(1, 500):
        encoder.train(); decoder.train()
        epoch_start = time.time()
        running_loss = 0.0
        running_bits_loss = 0.0
        running_color_loss = 0.0
        num_batches = 0
        correct_bits = 0
        total_bits = 0
        for batch_idx, (image_tensor, binary_code, file_name, tensor_input, color_input) in enumerate(dataloader, start=1):
            image_tensor = image_tensor.to(device)
            target_bits = torch.squeeze(binary_code.to(device), dim=1)
            color_input = color_input.to(device)

            # Normalize variable point counts to encoder.num_points (pad/truncate)
            color_input = _ensure_num_points(color_input, encoder.num_points, pad_value=0.0)
            tensor_input = _ensure_num_points(tensor_input.to(device), encoder.num_points, pad_value=0.0)

            # 编码：颜色嵌入
            pred_colors = encoder(target_bits, color_input)

            # 坐标映射（假定 viewBox 统一为 0..100，可按需要改为解析 SVG 的真实 viewBox）
            coords_px = svg_coords_to_png_int(tensor_input, (0, 0, 100, 100), 1024, 1024)

            # 在 PNG 上渲染细条
            embedded = render_line_strips(image_tensor, coords_px, pred_colors,
                                          strip_len_px=6, strip_half_w_px=0.5)

            K = 10  # 例如前 5 个 epoch 不加噪
            if epoch <= K:
                noised = embedded
            else:
                # 加噪
                noised = apply_noise(
                    embedded, device=device, add_identity=True,
                    noise_specs=["Jpeg(16, 6, 6)", "Jpeg(20, 7, 7)", "Jpeg(25, 9, 9)",
                                "Gaussian_noise(0.0,0.15)", "dropout(0.5,0.5)",
                                "cropout((0.7,0.7),(0.7,0.7))", "gaussian(5,1.5)"])

            # 解码与损失
            pred_bits = decoder(noised)
            loss_bits = bce(pred_bits, target_bits)
            loss_color = l2(pred_colors, color_input)
            loss = loss_bits + 0.5 * loss_color

            optimizer.zero_grad(); loss.backward(); optimizer.step()

            running_loss += loss.item()
            running_bits_loss += loss_bits.item()
            running_color_loss += loss_color.item()
            
            with torch.no_grad():
                pred_bin = (torch.sigmoid(pred_bits) > 0.5).float()
                correct_bits += (pred_bin == target_bits).float().sum().item()
                total_bits += int(target_bits.numel())
                bit_acc_batch = (pred_bin == target_bits).float().mean().item()
                print(
                    f"[E{epoch:03d} B{batch_idx:04d}] loss={loss.item():.6f} | "
                    f"bits_loss={loss_bits.item():.6f} | color_loss={loss_color.item():.6f} | "
                    f"bit_acc={bit_acc_batch*100:.2f}%",
                    flush=True,
                )
            num_batches += 1

        # ---------------- Validation ----------------
        encoder.eval(); decoder.eval()
        val_running_loss = 0.0
        val_bits_loss = 0.0
        val_color_loss = 0.0
        val_correct_bits = 0
        val_total_bits = 0
        with torch.no_grad():
            for vbatch in val_loader:
                image_tensor, binary_code, file_name, tensor_input, color_input = vbatch
                image_tensor = image_tensor.to(device)
                target_bits = torch.squeeze(binary_code.to(device), dim=1)
                color_input = color_input.to(device)

                color_input = _ensure_num_points(color_input, encoder.num_points, pad_value=0.0)
                tensor_input = _ensure_num_points(tensor_input.to(device), encoder.num_points, pad_value=0.0)

                pred_colors = encoder(target_bits, color_input)
                coords_px = svg_coords_to_png_int(tensor_input, (0, 0, 100, 100), 1024, 1024)
                embedded_val = render_line_strips(image_tensor, coords_px, pred_colors,
                                                  strip_len_px=6, strip_half_w_px=0.5)
                noised_val = apply_noise(
                    embedded_val, device=device, add_identity=True,
                    noise_specs=["Jpeg(16, 6, 6)", "Jpeg(20, 7, 7)", "Jpeg(25, 9, 9)",
                                 "Gaussian_noise(0.0,0.15)", "dropout(0.5,0.5)",
                                 "cropout((0.7,0.7),(0.7,0.7))", "gaussian(5,1.5)"])

                pred_bits = decoder(noised_val)
                v_loss_bits = bce(pred_bits, target_bits)
                v_loss_color = l2(pred_colors, color_input)
                v_loss = v_loss_bits + 0.5 * v_loss_color

                val_running_loss += v_loss.item()
                val_bits_loss += v_loss_bits.item()
                val_color_loss += v_loss_color.item()
                pred_bin = (torch.sigmoid(pred_bits) > 0.5).float()
                val_correct_bits += (pred_bin == target_bits).float().sum().item()
                val_total_bits += int(target_bits.numel())

        # ---------------- Save per-epoch outputs ----------------
        epoch_dir = os.path.join(SAVE_PATH, f"epoch_{epoch:03d}")
        os.makedirs(epoch_dir, exist_ok=True)
        val_dir = os.path.join(epoch_dir, "val")
        os.makedirs(val_dir, exist_ok=True)

        # Save a few validation images
        with torch.no_grad():
            for vbatch in val_loader:
                image_tensor, binary_code, file_name, tensor_input, color_input = vbatch
                image_tensor = image_tensor.to(device)
                target_bits = torch.squeeze(binary_code.to(device), dim=1)
                color_input = color_input.to(device)
                color_input = _ensure_num_points(color_input, encoder.num_points, pad_value=0.0)
                tensor_input = _ensure_num_points(tensor_input.to(device), encoder.num_points, pad_value=0.0)
                pred_colors = encoder(target_bits, color_input)
                coords_px = svg_coords_to_png_int(tensor_input, (0, 0, 100, 100), 1024, 1024)
                embedded_val = render_line_strips(image_tensor, coords_px, pred_colors,
                                                  strip_len_px=6, strip_half_w_px=0.5)
                noised_val = apply_noise(
                    embedded_val, device=device, add_identity=True,
                    noise_specs=["Jpeg(16, 6, 6)", "Jpeg(20, 7, 7)", "Jpeg(25, 9, 9)",
                                 "Gaussian_noise(0.0,0.15)", "dropout(0.5,0.5)",
                                 "cropout((0.7,0.7),(0.7,0.7))", "gaussian(5,1.5)"])
                bsz = embedded_val.shape[0]
                take = min(4, bsz)
                for k in range(take):
                    emb_img = embedded_val[k].detach().cpu().permute(1, 2, 0).numpy()
                    emb_img = (emb_img * 255).clip(0, 255).astype('uint8')
                    noz_img = noised_val[k].detach().cpu().permute(1, 2, 0).numpy()
                    noz_img = (noz_img * 255).clip(0, 255).astype('uint8')
                    out_emb = os.path.join(val_dir, f"val_embedded_{k+1:03d}.png")
                    out_noz = os.path.join(val_dir, f"val_noised_{k+1:03d}.png")
                    cv2.imwrite(out_emb, cv2.cvtColor(emb_img, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(out_noz, cv2.cvtColor(noz_img, cv2.COLOR_RGB2BGR))
                break

        # Save weights to epoch-specific directory
        encoder_path = os.path.join(epoch_dir, "encoder.pth")
        decoder_path = os.path.join(epoch_dir, "decoder.pth")
        torch.save(encoder.state_dict(), encoder_path)
        torch.save(decoder.state_dict(), decoder_path)

        avg_loss = running_loss / max(1, num_batches)
        avg_bits_loss = running_bits_loss / max(1, num_batches)
        avg_color_loss = running_color_loss / max(1, num_batches)
        bit_acc = (correct_bits / total_bits) if total_bits > 0 else 0.0
        elapsed = time.time() - epoch_start
        print(
            f"[EPOCH {epoch:03d}] loss={avg_loss:.6f} | bits_loss={avg_bits_loss:.6f} | "
            f"color_loss={avg_color_loss:.6f} | bit_acc={bit_acc*100:.2f}% | "
            f"batches={num_batches} | time={elapsed:.2f}s",
            flush=True,
        )
        if val_total_bits > 0:
            v_avg_loss = val_running_loss / max(1, len(val_loader))
            v_bits = val_bits_loss / max(1, len(val_loader))
            v_color = val_color_loss / max(1, len(val_loader))
            v_acc = val_correct_bits / val_total_bits
            print(
                f"[VAL  {epoch:03d}] loss={v_avg_loss:.6f} | bits_loss={v_bits:.6f} | "
                f"color_loss={v_color:.6f} | bit_acc={v_acc*100:.2f}% | saved={os.path.join(epoch_dir, 'val')}",
                flush=True,
            )
        print(f"Epoch {epoch} done.")

        
if __name__ == "__main__":
    main()
