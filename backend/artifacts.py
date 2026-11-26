from io import BytesIO, StringIO
import csv
import json
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np
from PIL import Image, ImageDraw

from .models import Output, PressError
from .raster import cast_uint8, ink_mask_as_image, pil_bytes, to_pil

GRID_INK = (82, 93, 101)
PALETTE = ((49, 87, 158), (194, 74, 81), (86, 133, 93), (197, 126, 42), (111, 78, 143), (38, 146, 150))


def photo(key, label, array, role="detail"):
    image = array if isinstance(array, Image.Image) else to_pil(array)
    return Output(key, label, "image/png", pil_bytes(image), role, image.width, image.height)


def plate(key, label, coverage, *, white_means_ink=False):
    return photo(key, label, ink_mask_as_image(coverage, white_means_ink=white_means_ink), "plate")


def json_output(key, label, value):
    description = json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2).encode()
    return Output(key, label, "application/json", description, "report")


def csv_output(key, label, rows, columns=None):
    if columns is None:
        columns = tuple(rows[0].keys()) if rows else ("value",)
    text = StringIO(newline="")
    writer = csv.DictWriter(text, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        writer.writerow({key: safe_cell(value) for key, value in row.items()})
    return Output(key, label, "text/csv", ("\ufeff" + text.getvalue()).encode(), "report")


def safe_cell(value):
    if value is None:
        return ""
    if isinstance(value, str) and value[:1] in ("=", "+", "-", "@", "\t", "\r"):
        return "'" + value
    if isinstance(value, (list, dict, tuple)):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return value


def composite_preview(base, layers):
    colors = np.asarray(base, dtype=np.float32)
    if base.dtype == np.uint8:
        colors /= 255
    colors = colors[..., :3].copy()
    for mask, rgb, opacity in layers:
        alpha = np.asarray(mask, dtype=np.float32)[..., None] * opacity
        colors *= 1 - alpha
        colors += np.asarray(rgb, dtype=np.float32) / 255 * alpha
    return np.clip(colors, 0, 1)


def tile_panels(panels, *, columns=2, max_edge=1600, padding=12, caption_height=0, background=(230, 226, 214)):
    if not panels:
        raise RuntimeError("校样图板缺少图像")
    columns = min(columns, len(panels))
    rows = (len(panels) + columns - 1) // columns
    cell_x = (max_edge - (columns + 1) * padding) // columns
    cell_y = max(1, (max_edge - (rows + 1) * padding) // rows - caption_height)
    resized = []
    for label, panel in panels:
        panel = panel if isinstance(panel, Image.Image) else to_pil(panel)
        panel = panel.convert("RGBA")
        panel.thumbnail((cell_x, cell_y), Image.Resampling.LANCZOS)
        resized.append((label, panel))
    cell_x = max(panel.width for _, panel in resized)
    cell_y = max(panel.height for _, panel in resized)
    canvas = Image.new("RGB", (columns * (cell_x + padding) + padding, rows * (cell_y + caption_height + padding) + padding), background)
    draw = ImageDraw.Draw(canvas)
    for index, (label, panel) in enumerate(resized):
        row, column = divmod(index, columns)
        x = padding + column * (cell_x + padding)
        y = padding + row * (cell_y + caption_height + padding)
        canvas.paste(panel, (x + (cell_x - panel.width) // 2, y + (cell_y - panel.height) // 2), panel)
        if caption_height and label:
            draw.text((x + 3, y + cell_y + 3), label, fill=(37, 41, 40))
    return canvas


def histogram_image(histograms, *, width=780, height=322, bins_labels=True):
    histograms = [np.asarray(values, dtype=np.float32) for values in histograms]
    canvas, draw, box = graph_base(width, height)
    top, count = max(values.max() for values in histograms), max(len(values) for values in histograms)
    if top <= 0:
        return canvas
    left, y0, right, y1 = box
    for index, values in enumerate(histograms):
        y = y1 - (y1 - y0) * values / top
        x = np.linspace(left, right, len(values))
        hue = PALETTE[index % len(PALETTE)]
        draw.line(list(zip(x.tolist(), y.tolist())), fill=hue, width=2)
    if bins_labels:
        for n in range(5):
            x = left + round((right - left) * n / 4)
            draw.text((x - 5, y1 + 7), str(round(255 * n / 4)), fill=GRID_INK)
    draw.text((7, y0 - 3), str(int(top)), fill=GRID_INK)
    return canvas


def graph_base(width, height):
    canvas = Image.new("RGB", (width, height), (251, 249, 243))
    draw = ImageDraw.Draw(canvas)
    left, top, right, bottom = 44, 20, width - 18, height - 28
    for row in range(6):
        y = top + round((bottom - top) * row / 5)
        draw.line((left, y, right, y), fill=(222, 218, 207))
    for column in range(9):
        x = left + round((right - left) * column / 8)
        draw.line((x, top, x, bottom), fill=(232, 228, 218))
    draw.rectangle((left, top, right, bottom), outline=(62, 68, 67), width=1)
    return canvas, draw, (left, top, right, bottom)


def profile_graph(distance, curves, *, width=780, height=322, bounds=(0, 1), threshold=None):
    canvas, draw, (left, top, right, bottom) = graph_base(width, height)
    length = float(distance[-1])
    low, high = bounds
    x = left + (right - left) * distance / max(length, 1e-8)
    transform = lambda values: bottom - (bottom - top) * (np.clip(values, low, high) - low) / (high - low)
    for index, values in enumerate(curves):
        color = PALETTE[index % len(PALETTE)]
        y = transform(values)
        valid = np.isfinite(y)
        transitions = np.diff(np.r_[False, valid, False].astype(np.int8))
        runs = zip(np.flatnonzero(transitions == 1), np.flatnonzero(transitions == -1))
        for start, stop in runs:
            points = list(zip(x[start:stop].tolist(), y[start:stop].tolist()))
            if len(points) > 1:
                draw.line(points, fill=color, width=2)
            elif points:
                draw.point(points[0], fill=color)
    if threshold is not None and low <= threshold <= high:
        y = round(float(transform(threshold)))
        for mark in range(left, right, 14):
            draw.line((mark, y, min(mark + 6, right), y), fill=(86, 107, 97))
    for n in range(6):
        y = top + round((bottom - top) * n / 5)
        draw.text((5, y - 6), f"{high - (high - low) * n / 5:.1f}", fill=GRID_INK)
    for n in range(5):
        x0 = left + round((right - left) * n / 4)
        draw.text((x0 - 4, bottom + 5), f"{length * n / 4:.0f}", fill=GRID_INK)
    return canvas


def trace_overlay(image, points, *, markers=()):
    canvas = to_pil(image).convert("RGBA")
    overlay = Image.new("RGBA", canvas.size)
    draw = ImageDraw.Draw(overlay)
    for width, color in ((5, (255, 248, 228, 220)), (2, (37, 85, 172, 255))):
        draw.line(points, fill=color, width=width, joint="curve")
    for x, y in points:
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(27, 62, 116, 255), outline="white", width=1)
    for x, y in markers:
        draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=(222, 90, 66, 255), outline="white", width=1)
    return Image.alpha_composite(canvas, overlay)


def delta_heatmap(distance, ceiling, mask=None):
    values = np.clip(distance / max(ceiling, 1e-8), 0, 1)
    palette = np.array([[42, 60, 72], [34, 109, 135], [100, 164, 127], [236, 188, 79], [197, 68, 64]], dtype=np.float32)
    positions = values * (len(palette) - 1)
    low = np.floor(positions).astype(np.intp)
    high = np.minimum(low + 1, len(palette) - 1)
    fraction = (positions - low)[..., None]
    colors = palette[low] * (1 - fraction) + palette[high] * fraction
    if mask is not None:
        colors[~mask] = (233, 230, 222)
    return np.rint(colors).astype(np.uint8)


def render_swatch_row(colors, *, patch_width=124, height=134):
    if not colors:
        raise PressError("当前区域没有足以取样的颜色。")
    width = max(1, len(colors)) * patch_width
    sample = Image.new("RGB", (width, height), (245, 242, 231))
    draw = ImageDraw.Draw(sample)
    for index, color in enumerate(colors):
        left = index * patch_width
        draw.rectangle((left + 5, 8, left + patch_width - 5, height - 28), fill=tuple(color))
        draw.text((left + 8, height - 21), "#" + "".join(f"{channel:02X}" for channel in color), fill=(33, 49, 49))
    return sample


def write_package(files):
    output = BytesIO()
    names = set()
    with ZipFile(output, "w", compression=ZIP_DEFLATED, compresslevel=5) as bundle:
        for name, data in files:
            if name.startswith("/") or "\\" in name or ".." in name.split("/") or name in names:
                raise RuntimeError(f"包文件名无效：{name}")
            names.add(name)
            info = ZipInfo(name, (2024, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            bundle.writestr(info, data)
    return output.getvalue()
