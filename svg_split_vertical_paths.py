# -*- coding: utf-8 -*-
"""
svg_split_vertical_paths.py
将竖直 path 拆分为多个子 path（wm-carrier），用于后续 stroke 承载水印。
- 仅处理满足条件的竖线（只含一个 M、一个 L，且垂直，长度>阈值，颜色非黑，stroke-width 精确匹配）。
- 为每条合格竖线生成 sample_n 段子 path：<path class="wm-carrier" data-idx="i" ...>
- 子段轻微端点重叠，避免渲染出现缝。
- 输出 SVG 与 PNG（CairoSVG）。
"""
import os
import re
import math
import xml.etree.ElementTree as ET
from typing import List, Tuple, Optional
from copy import deepcopy


import cairosvg
import cv2


# ------------------ 基础解析工具 ------------------
_FLOAT_RE = re.compile(r'[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?')
SVG_NS = "http://www.w3.org/2000/svg"
INK_NS = "http://www.inkscape.org/namespaces/inkscape"
XLINK_NS = "http://www.w3.org/1999/xlink"

def _parse_float(s: str, default=None) -> Optional[float]:
    if s is None:
        return default
    m = _FLOAT_RE.search(s)
    if not m:
        return default
    try:
        return float(m.group(0))
    except Exception:
        return default




def _style_to_dict(style_str: str) -> dict:
    out = {}
    if not style_str:
        return out
    for pair in style_str.split(';'):
        if ':' in pair:
            k, v = pair.split(':', 1)
            out[k.strip().lower()] = v.strip()
    return out


def _get_attr_or_style(elem: ET.Element, key: str) -> Optional[str]:
    if key in elem.attrib:
        return elem.attrib.get(key)
    style_map = _style_to_dict(elem.attrib.get('style', ''))
    return style_map.get(key.lower())

def _local_tag(elem: ET.Element) -> str:
    return elem.tag.split('}')[-1] if isinstance(elem.tag, str) else elem.tag




def _parse_color_to_rgb255(s: Optional[str]):
    if not s:
        return None
    v = s.strip().lower()
    if v in ('none', ''):
        return None
    if v == 'black' or v in ('#000', '#000000'):
        return (0, 0, 0)
    if v == 'white' or v in ('#fff', '#ffffff'):
        return (255, 255, 255)
    if v.startswith('#'):
        hexv = v[1:]
        if len(hexv) == 3:
            r = int(hexv[0]*2, 16)
            g = int(hexv[1]*2, 16)
            b = int(hexv[2]*2, 16)
            return (r, g, b)
        if len(hexv) == 6:
            r = int(hexv[0:2], 16)
            g = int(hexv[2:4], 16)
            b = int(hexv[4:6], 16)
            return (r, g, b)
        return None
    if v.startswith('rgb'):
        nums = re.findall(r'[\d.]+', v)
        if len(nums) >= 3:
            r = float(nums[0]); g = float(nums[1]); b = float(nums[2])
            if r <= 1 and g <= 1 and b <= 1:
                r, g, b = int(round(r*255)), int(round(g*255)), int(round(b*255))
            else:
                r, g, b = int(round(r)), int(round(g)), int(round(b))
                return (max(0, min(255, r)), max(0, min(255, g)), max(0, min(255, b)))
    return None

def _path_has_only_one_M_one_L(d: str) -> bool:
    if not d:
        return False
    letters = re.findall(r'[A-Za-z]', d)
    if any(ch.upper() not in ('M', 'L') for ch in letters):
        return False
    cntM = sum(ch.upper() == 'M' for ch in letters)
    cntL = sum(ch.upper() == 'L' for ch in letters)
    return cntM == 1 and cntL == 1




def _extract_ML_points(d: str):
    tokens = re.findall(r'([MLml])\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*[,\s]\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)', d or '')
    if len(tokens) != 2:
        return None
    (c0, x0s, y0s), (c1, x1s, y1s) = tokens
    x0 = float(x0s); y0 = float(y0s)
    p0 = (x0, y0)
    x1 = float(x1s); y1 = float(y1s)
    if c1.islower(): # 相对 L
        p1 = (p0[0] + x1, p0[1] + y1)
    else:
        p1 = (x1, y1)
    return p0, p1




def _is_v_line(p0, p1) -> bool:
    return abs(p0[0]-p1[0]) < 1e-9

# ------------------ 拆分函数 ------------------


def split_vertical_path_into_segments(root: ET.Element,
                                      el: ET.Element,
                                      p0: Tuple[float, float],
                                      p1: Tuple[float, float],
                                      sample_n: int,
                                      color_rgb: Tuple[int, int, int]):
    """将竖直 path 拆为 sample_n 个子 path，标注 class 与 data-idx，并移除原 path。"""
    x = (p0[0] + p1[0]) / 2.0
    y0 = min(p0[1], p1[1])
    y1 = max(p0[1], p1[1])
    L = y1 - y0
    s = L / float(sample_n)
    eps = 0.01 * s # 轻微重叠，避免缝


    stroke_width = _get_attr_or_style(el, 'stroke-width') or "0.1"
    stroke_linecap = _get_attr_or_style(el, 'stroke-linecap') or "butt"
    stroke_str = f"rgb({color_rgb[0]},{color_rgb[1]},{color_rgb[2]})"


    group = ET.Element(f"{{{SVG_NS}}}g")
    group.set('id', 'wm-carrier-line')
    root.append(group)


    for i in range(sample_n):
        yi0 = y0 + i * s
        yi1 = yi0 + s
        if i > 0:
            yi0 -= eps
        if i < sample_n - 1:
            yi1 += eps


        seg = ET.Element(f"{{{SVG_NS}}}path")
        seg.set('d', f"M {x:.6f} {yi0:.6f} L {x:.6f} {yi1:.6f}")
        seg.set('fill', 'none')
        seg.set('stroke', stroke_str)
        seg.set('stroke-width', stroke_width)
        seg.set('stroke-linecap', stroke_linecap)
        seg.set('class', 'wm-carrier')
        seg.set('data-idx', str(i))
        seg.set('data-src', 'split-vert')
        group.append(seg)

    # 移除原 path，避免重复渲染
    parent = None
    try:
        import xml.etree.ElementTree as _ET
        # xml.etree 没有 getparent，退化为从 root 重建：
        for _p in list(root):
            if _p is el:
                parent = root
                break
    except Exception:
        parent = None
    try:
        (parent or root).remove(el)
    except Exception:
        pass

# ------------------ 主流程 ------------------


def process_svg_to_outdir(svg_path: str,
                          png_path_for_check: str,
                          out_dir: str,
                          img_size_px: int = 1024,
                          sample_n: int = 60,
                          stroke_width_required: float = 0.1,
                          length_thresh: float = 24.0) -> bool:
    os.makedirs(out_dir, exist_ok=True)
    if (not os.path.exists(svg_path)) or (not os.path.exists(png_path_for_check)):
        return False

    # 读取 PNG 以便统一分辨率（可选）
    img = cv2.imread(png_path_for_check, cv2.IMREAD_COLOR)
    if img is None:
        return False


    try:
        tree = ET.parse(svg_path)
        root = tree.getroot()
    except Exception:
        return False


    ET.register_namespace('', SVG_NS)
    ET.register_namespace('inkscape', INK_NS)
    ET.register_namespace('xlink', XLINK_NS)


    # 扫描 path，选择竖直路径并拆分
    chosen_count = 0
    for el in list(root.iter()):
        if _local_tag(el) != 'path':
            continue
        d = el.attrib.get('d', '')
        if not _path_has_only_one_M_one_L(d):
            continue
        pts = _extract_ML_points(d)
        if pts is None:
            continue
        p0, p1 = pts
        if not _is_v_line(p0, p1):
            continue
        L = math.hypot(p1[0] - p0[0], p1[1] - p0[1])
        if L <= length_thresh:
            continue
        sw = _parse_float(_get_attr_or_style(el, 'stroke-width'))
        if sw is None or abs(sw - stroke_width_required) > 1e-6:
            continue
        stroke = _get_attr_or_style(el, 'stroke')
        col = _parse_color_to_rgb255(stroke)
        if col is None:
            fill = _get_attr_or_style(el, 'fill')
            col = _parse_color_to_rgb255(fill)
        if col is None or col == (0, 0, 0):
            continue

        # 满足条件：拆分
        split_vertical_path_into_segments(root, el, p0, p1, sample_n=sample_n, color_rgb=col)
        chosen_count += 1

    if chosen_count == 0:
        return False

    base_name = os.path.splitext(os.path.basename(svg_path))[0]
    out_svg = os.path.join(out_dir, base_name + ".svg")
    out_png = os.path.join(out_dir, base_name + ".png")


    tree.write(out_svg, encoding='utf-8', xml_declaration=True, method='xml')
    cairosvg.svg2png(url=out_svg, write_to=out_png,
                     output_width=img_size_px, output_height=img_size_px,
                     background_color='black', dpi=1024)
    return True


def process_folder_to_outdir(in_folder: str,
                            out_folder: str,
                            img_size_px: int = 1024,
                            sample_n: int = 60,
                            stroke_width_required: float = 0.1,
                            length_thresh: float = 24.0) -> Tuple[int, int]:
    os.makedirs(out_folder, exist_ok=True)
    svg_files = [f for f in os.listdir(in_folder) if f.lower().endswith('.svg')]
    ok_cnt = 0
    for svg_name in svg_files:
        in_svg = os.path.join(in_folder, svg_name)
        in_png = os.path.splitext(in_svg)[0] + '.png'
        ok = process_svg_to_outdir(
            svg_path=in_svg,
            png_path_for_check=in_png,
            out_dir=out_folder,
            img_size_px=img_size_px,
            sample_n=sample_n,
            stroke_width_required=stroke_width_required,
            length_thresh=length_thresh,
        )
        ok_cnt += int(ok)
    return ok_cnt, len(svg_files)


if __name__ == "__main__":
    ok, total = process_folder_to_outdir(
        in_folder="dataset/prv_train",
        out_folder="dataset/train",
        img_size_px=1024,
        sample_n=60,
        stroke_width_required=0.1,
        length_thresh=24.0,
    )
    print(f"拆分成功：{ok}/{total}")