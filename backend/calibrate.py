from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy import interpolate

from .artifacts import csv_output, json_output, photo, plate, profile_graph, trace_overlay
from .models import PressError, Result, choose, flag, format_ratio, integer, number, rounded, sequence, vector
from .press import PLATE_KINDS
from .raster import alpha_unit, plate_from_raster, sample_bilinear, tint_coverage
from .zones import allowed_mask, trace_points, walk_polyline


@dataclass(frozen=True)
class Patch:
    tone: float
    x: float
    y: float
    radius: float

    def sample(self, coverage, valid):
        height, width = coverage.shape
        cx, cy = self.x * (width - 1), self.y * (height - 1)
        scale = min(width, height)
        radius = max(1, self.radius * scale)
        x1, x2 = max(0, int(cx - radius)), min(width, int(cx + radius) + 2)
        y1, y2 = max(0, int(cy - radius)), min(height, int(cy + radius) + 2)
        yy, xx = np.ogrid[y1:y2, x1:x2]
        where = ((xx - cx) ** 2 + (yy - cy) ** 2 <= radius**2) & valid[y1:y2, x1:x2]
        return coverage[y1:y2, x1:x2][where], (cx, cy, radius)


def read_patches(data):
    values = sequence(data, "试墨阶梯点", 3, 24)
    patches = []
    for value in values:
        tone, x, y, radius = vector(value, "样点参数（目标、横坐标、纵坐标、半径）", 4, 0, 1)
        if not 0.002 <= radius <= 0.30:
            raise PressError("试墨点的半径比例须在 0.002–0.30。")
        patches.append(Patch(tone, x, y, radius))
    patches.sort(key=lambda patch: patch.tone)
    if len({patch.tone for patch in patches}) != len(patches):
        raise PressError("阶梯上目标墨量不能重复。")
    return patches


def axis_default_patch():
    return [[index / 6, 0.10 + 0.80 * index / 6, 0.78, 0.038] for index in range(7)]


def isotonic_mean(values, weights):
    # Pool adjacent decreases to describe a monotone press response with weighed samples.
    stacks = []
    for index, (value, count) in enumerate(zip(values, weights)):
        stacks.append([index, index + 1, value * count, count])
        while len(stacks) > 1 and stacks[-2][2] / stacks[-2][3] > stacks[-1][2] / stacks[-1][3]:
            start, _, sum_left, count_left = stacks[-2]
            _, end, sum_right, count_right = stacks.pop()
            stacks[-1] = [start, end, sum_left + sum_right, count_left + count_right]
    fitted = np.empty(len(values), dtype=np.float32)
    for start, stop, total, count in stacks:
        fitted[start:stop] = total / count
    return fitted


def invert_response(desired, fitted, nominal, interpolation):
    levels = np.unique(fitted)
    if len(levels) < 2:
        raise PressError("各阶梯响应近乎相同，不能生成补偿。请检查取样处。")
    settings = np.array([nominal[fitted == level].mean() for level in levels])
    if interpolation == "smooth" and len(levels) >= 3:
        model = interpolate.PchipInterpolator(levels, settings, extrapolate=False)
        return model(np.clip(desired, levels[0], levels[-1]))
    return np.interp(desired, levels, settings)


def draw_measurement_patches(image, locations):
    canvas = Image.fromarray(image).convert("RGBA")
    marks = Image.new("RGBA", canvas.size)
    pen = ImageDraw.Draw(marks)
    for index, (x, y, radius) in enumerate(locations, 1):
        pen.ellipse((x - radius, y - radius, x + radius, y + radius), outline=(240, 246, 237, 255), width=3)
        pen.ellipse((x - radius, y - radius, x + radius, y + radius), outline=(18, 81, 147, 255), width=1)
        pen.text((x - radius + 1, y - radius - 12), str(index), fill=(18, 81, 147, 255), stroke_width=1, stroke_fill="white")
    return Image.alpha_composite(canvas, marks)


def gain_test(job):
    settings = job.settings
    source = job.first.rgba
    method = choose(settings.get("interpolation", "linear"), {"linear", "smooth"}, "响应反查")
    kind = choose(settings.get("inkFrom", "dark"), PLATE_KINDS, "斑块读数")
    minimum = integer(settings.get("minimum", 5), "每样点最少像素", 1, 8000)
    coverage = plate_from_raster(source, kind)
    support = (alpha_unit(source) > 0) & allowed_mask(coverage.shape, job.project["zones"])
    patches = read_patches(settings.get("patches", axis_default_patch()))
    nominal = np.array([mark.tone for mark in patches])
    readings, counts, locations, dispersion = [], [], [], []
    for index, mark in enumerate(patches, 1):
        values, location = mark.sample(coverage, support)
        if len(values) < minimum:
            raise PressError(f"第 {index} 个样点缺少足够的有效像素。")
        readings.append(float(np.median(values)))
        counts.append(len(values))
        locations.append(location)
        dispersion.append(float(np.percentile(values, 90) - np.percentile(values, 10)))
    response = isotonic_mean(readings, counts)
    control = np.linspace(0, 1, 17)
    suggested = invert_response(control, response, nominal, method)
    rows = [{
        "样点": i, "设计墨量 %": format_ratio(target), "实读墨量 %": format_ratio(actual),
        "平衡响应 %": format_ratio(corrected), "样点灰度跨度 %": format_ratio(spread), "有效像素": count,
    } for i, (target, actual, corrected, spread, count) in enumerate(zip(nominal, readings, response, dispersion, counts), 1)]
    relative = response - nominal
    guess = np.interp(nominal, control, suggested)
    actual_range = (float(response.min()), float(response.max()))
    warnings = []
    if np.any(np.diff(readings) < 0):
        warnings.append("样点读数有逆序。已按有效面积拟合单调响应，建议复核样点位置。")
    if actual_range[0] > 0.03 or actual_range[1] < 0.97:
        warnings.append("样品响应未覆盖完整 0–100%，超出的请求仅能给端点。")
    summary = {
        "样点数": len(patches),
        "实读亮端 %": format_ratio(actual_range[0]),
        "实读暗端 %": format_ratio(actual_range[1]),
        "最大网点偏离 %": format_ratio(np.abs(relative).max()),
    }
    outputs = [
        photo("chart", "取样位置", draw_measurement_patches(source, locations), "primary"),
        photo("response", "试墨设计、读数和拟合", profile_graph(nominal, [nominal, np.asarray(readings), response])),
        photo("inverse", "调整后的出片墨量", profile_graph(control, [control, suggested])),
        csv_output("points", "样点测得墨量", rows),
        json_output("calibration", "墨量反查曲线", {"control": np.column_stack((control, suggested)).round(5).tolist(), "validRange": actual_range}),
    ]
    return Result(summary, outputs, rows, warnings)


def print_scale(settings):
    a_px = number(settings.get("pixelLength", 100), "实物刻度像素", 1, 1_000_000)
    a_mm = number(settings.get("lengthMm", 10), "实物刻度毫米", 0.005, 5000)
    unit = a_mm / a_px
    if not 0.0001 <= unit <= 500:
        raise PressError("给出的换算关系超出工作台量程。")
    return unit


def crossing_segments(values, flags, distances, limit):
    boundaries = []
    start = 0 if flags[0] else None
    for index in range(1, len(flags)):
        if flags[index] == flags[index - 1]:
            continue
        here, there = values[index - 1], values[index]
        if not np.isfinite(here) or not np.isfinite(there) or here == there:
            cross = distances[index] if flags[index] else distances[index - 1]
        else:
            ratio = float(np.clip((limit - here) / (there - here), 0, 1))
            cross = distances[index - 1] + (distances[index] - distances[index - 1]) * ratio
        if flags[index]:
            start = float(cross)
        elif start is not None:
            boundaries.append((start, float(cross)))
            start = None
    if start is not None:
        boundaries.append((float(start), float(distances[-1])))
    return boundaries


def line_gauge(job):
    settings = job.settings
    source = job.first.rgba
    pixel_mm = print_scale(settings)
    mode = choose(settings.get("measure", "dark"), {"dark", "alpha", "light"}, "量宽分量")
    limit = number(settings.get("threshold", 0.5), "量宽阈值", 0.005, 0.995)
    pitch = number(settings.get("step", 0.4), "取样间隔 px", 0.15, 6)
    index_simple = integer(settings.get("maxSegments", 100), "最多展示分段", 5, 300)
    points = trace_points(settings.get("points"), job.first.width, job.first.height, default=[(0.08, 0.4), (0.92, 0.4)])
    x, y, distance = walk_polyline(points, pitch)
    coverage = plate_from_raster(source, mode)
    valid_mask = (alpha_unit(source) > 0) & allowed_mask(coverage.shape, job.project["zones"])
    present = sample_bilinear(valid_mask.astype(np.float32), x, y) > 0.75
    samples = np.where(present, sample_bilinear(coverage, x, y), np.nan)
    if not present.any():
        raise PressError("走线没有穿过可测图像。")
    groups = crossing_segments(samples, samples >= limit, distance, limit)
    rows = []
    marks = []
    for i, (start, stop) in enumerate(groups[:index_simple], 1):
        marks.extend((float(np.interp(cross, distance, x)), float(np.interp(cross, distance, y))) for cross in (start, stop))
        rows.append({
            "线段": i, "起 px": rounded(start), "止 px": rounded(stop),
            "宽度 px": rounded(stop - start), "实宽 mm": rounded((stop - start) * pixel_mm),
        })
    tested = [stop - start for start, stop in groups]
    warnings = []
    if len(groups) > len(rows):
        warnings.append(f"有 {len(groups)} 段达到阈值，界面仅标注前 {len(rows)} 段。")
    if not present.all():
        warnings.append("走线中含无法采样部分，墨段在缺失处断开。")
    summary = {
        "量线长度 mm": rounded(distance[-1] * pixel_mm),
        "最长墨段 mm": rounded(max(tested, default=0) * pixel_mm),
        "预计墨段宽合计 mm": rounded(sum(tested) * pixel_mm),
        "可读点占比 %": format_ratio(present.mean()),
    }
    return Result(summary, [
        photo("gauge", "走线与跨阈标记", trace_overlay(source, points, markers=marks), "primary"),
        photo("trace", "墨段读数曲线", profile_graph(distance * pixel_mm, [samples], threshold=limit)),
        csv_output("measures", "墨段实物宽度", rows),
    ], rows, warnings)


def make_reference_strip(job):
    settings = job.settings
    count = integer(settings.get("count", 9), "阶梯步数", 3, 21)
    width = integer(settings.get("width", 660), "控制条宽 px", 160, 1700)
    height = integer(settings.get("height", 136), "控制条高 px", 45, 410)
    dpi = number(settings.get("dpi", 240), "控制条 DPI", 36, 900)
    invert = flag(settings.get("invert", False), "反向排列")
    margin = number(settings.get("margin", 0.08), "留白比例", 0.01, 0.25)
    fixed = choose(settings.get("tone", "linear"), {"linear", "light", "dark"}, "节点分布")
    ink = job.inks[integer(settings.get("inkIndex", 0), "预览专色", 0, len(job.inks) - 1)]
    t = np.linspace(0, 1, count, dtype=np.float32)
    if fixed == "light":
        t = t**2
    elif fixed == "dark":
        t = 1 - (1 - t)**2
    if invert:
        t = t[::-1]
    x1, x2 = round(width * margin), width - round(width * margin)
    y1, y2 = round(height * 0.16), round(height * 0.63)
    edges = np.linspace(x1, x2, count + 1).round().astype(int)
    gap = max(2, round(width / 420))
    coverage = np.zeros((height, width), dtype=np.float32)
    guide = Image.new("RGBA", (width, height))
    pen = ImageDraw.Draw(guide)
    rows = []
    patches = []
    for index, strength in enumerate(t):
        start, end = int(edges[index]), int(edges[index + 1] - gap)
        if end <= start:
            raise PressError("有阶梯窄到无法成片。增大宽度或减少步数。")
        coverage[y1:y2, start:end] = strength
        pen.text((start, y2 + 7), f"{strength * 100:.0f}", fill=(38, 44, 49, 255))
        x = (start + end - 1) / 2 / (width - 1)
        y = (y1 + y2 - 1) / 2 / (height - 1)
        radius = min(end - start, y2 - y1) * 0.33 / min(width, height)
        patches.append([rounded(strength, 6), rounded(x, 6), rounded(y, 6), rounded(radius, 6)])
        rows.append({"阶梯": index + 1, "墨量 %": format_ratio(strength), "左 px": start, "右界 px": end, "位宽 mm": rounded((end - start) * 25.4 / dpi)})
    colored = Image.fromarray(np.rint(tint_coverage(coverage, ink.unit_rgb, job.paper.unit_rgb) * 255).astype(np.uint8)).convert("RGBA")
    d = Image.alpha_composite(colored, guide)
    return Result({"步数": count, "控制条宽度 mm": rounded(width * 25.4 / dpi, 3), "专色": ink.name}, [
        photo("step-strip", "墨量控制条", d, "primary"),
        plate("film", "控制条灰阶片", coverage),
        csv_output("steps", "控制条步进", rows),
        json_output("patch-positions", "阶梯测量取样位置", {"size": [width, height], "dpi": dpi, "patches": patches}),
    ], rows)
