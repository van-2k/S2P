# -*- coding: utf-8 -*-
from torch.utils.data import Dataset, DataLoader
import os
import re
import cv2
import numpy as np
import torch
import xml.etree.ElementTree as ET


_FLOAT_RE = re.compile(r'^[\s]*([+-]?\d+(?:\.\d+)?)(?:[a-zA-Z%]+)?[\s]*$')




def _parse_float(s: str, default=None):
    if s is None:
        return default
    m = _FLOAT_RE.match(s)
    if not m:
        return default
    try:
        return float(m.group(1))
    except Exception:
        return default

def _style_to_dict(style_str: str):
    out = {}
    if not style_str:
        return out
    for pair in style_str.split(';'):
        if ':' in pair:
            k, v = pair.split(':', 1)
            out[k.strip().lower()] = v.strip()
    return out

def _get_attr_or_style(elem: ET.Element, key: str):
    if key in elem.attrib:
        return elem.attrib.get(key)
    style_map = _style_to_dict(elem.attrib.get('style'))
    return style_map.get(key.lower())




def _local_tag(elem: ET.Element):
    return elem.tag.split('}')[-1] if isinstance(elem.tag, str) else elem.tag

class ImageDataCarrierPaths(Dataset):
    def __init__(self, image_folder, num_points: int = 60):
        self.image_folder = image_folder
        self.image_files = sorted([f for f in os.listdir(image_folder) if f.lower().endswith('.png')])
        self.svg_files = [re.sub(r'\.png$', '.svg', f, flags=re.IGNORECASE) for f in self.image_files]
        self.num_points = num_points


    def __len__(self):
        return len(self.image_files)


    def __getitem__(self, idx):
        img_file = self.image_files[idx]
        svg_file = self.svg_files[idx]
        img_path = os.path.join(self.image_folder, img_file)
        svg_path = os.path.join(self.image_folder, svg_file)


        # 读取图像 -> [C,H,W]
        image = cv2.imread(img_path, cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Cannot read image: {img_path}")
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        image = np.transpose(image, (2, 0, 1))
        image_tensor = torch.from_numpy(image)


        coords = []
        colors = []

        try:
            tree = ET.parse(svg_path)
            root = tree.getroot()
        except Exception:
            tensor_input = torch.zeros((1, 2), dtype=torch.float32)
            color_input = torch.zeros((1, 3), dtype=torch.float32)
        else:
            # 收集所有 wm-carrier path，并按 data-idx 排序
            carriers = []
            for el in root.iter():
                if _local_tag(el) != 'path':
                    continue
                cls = el.attrib.get('class', '')
                if 'wm-carrier' not in cls:
                    continue
                carriers.append(el)


            def _idx(elem):
                try:
                    return int(elem.attrib.get('data-idx', '0'))
                except Exception:
                    return 0


            carriers_sorted = sorted(carriers, key=_idx)

            for e in carriers_sorted[: self.num_points]:
                d = e.attrib.get('d', '')
                ml = re.findall(r'([MLml])\s*([+-]?\d+(?:\.\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?)', d)
                if len(ml) != 2:
                    continue
                (_, xs, y0s), (_, xs2, y1s) = ml
                x = float(xs2)
                y_mid = 0.5 * (float(y0s) + float(y1s))
                stroke = _get_attr_or_style(e, 'stroke') or ''
                rgb01 = self._parse_color_to_rgb01(stroke)
                coords.append([x, y_mid])
                colors.append(rgb01.tolist())


            if len(coords) == 0:
                tensor_input = torch.zeros((1, 2), dtype=torch.float32)
                color_input = torch.zeros((1, 3), dtype=torch.float32)
            else:
                tensor_input = torch.tensor(coords, dtype=torch.float32)
                color_input = torch.tensor(colors, dtype=torch.float32)


        # 生成 8 位随机水印（可替换为真实比特流）
        binary_code = torch.tensor(np.random.choice([0, 1], (1, 8)), dtype=torch.float32)
        file_name = os.path.splitext(img_file)[0]
        return image_tensor, binary_code, file_name, tensor_input, color_input

    def _parse_color_to_rgb01(self, color: str) -> torch.Tensor:
        """ 将颜色字符串转换为 0-1 范围 RGB """
        color = (color or '').strip().lower()
        if color.startswith('rgb'):
            nums = re.findall(r'[\d.]+', color)
            if len(nums) >= 3:
                r, g, b = [float(nums[0]), float(nums[1]), float(nums[2])]
                if r <= 1 and g <= 1 and b <= 1:
                    return torch.tensor([r, g, b], dtype=torch.float32)
                else:
                    return torch.tensor([r/255.0, g/255.0, b/255.0], dtype=torch.float32)
        if color.startswith('#'):
            hex_color = color[1:]
            if len(hex_color) == 3:
                r, g, b = [int(hex_color[i]*2, 16) for i in range(3)]
            elif len(hex_color) == 6:
                r, g, b = [int(hex_color[i:i+2], 16) for i in range(0, 6, 2)]
            else:
                return torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)
            return torch.tensor([r/255.0, g/255.0, b/255.0], dtype=torch.float32)
        return torch.tensor([0.0, 0.0, 0.0], dtype=torch.float32)

if __name__ == "__main__":
    folder = "./out_split_paths"
    ds = ImageDataCarrierPaths(folder, num_points=60)
    dl = DataLoader(ds, batch_size=4, shuffle=True, drop_last=True)
    for batch in dl:
        image_tensor, binary_code, file_name, tensor_input, color_input = batch
        print(tensor_input.shape, color_input.shape)