from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .artifacts import composite_preview, csv_output, delta_heatmap, json_output, photo, plate, profile_graph, trace_overlay
from .models import PressError, Result, choose, format_ratio, integer, number, rounded, sequence, vector
from .raster import alpha_unit, linear_to_srgb, luma, normalize_shape, plate_from_raster, sample_bilinear, srgb_to_linear
from .register import Transform, warp_plate
from .separation import ink_attenuation
from .zones import allowed_mask, trace_points, walk_polyline

PLATE_KINDS = {"alpha", "dark", "light", "chroma"}


@dataclass
class Impression:
    visual: np.ndarray
    layers: np.ndarray
    valid: np.ndarray
    ink_total: np.ndarray
    potential_blank: np.ndarray
    pressure: np.ndarray


def plane_options(job, *, start=0):
    settings = job.settings
    source_inputs = job.inputs[start:]
    map_kind = choose(settings.get("inkFrom", "dark"), PLATE_KINDS, "墨层取样")
    shape = job.inputs[0].height, job.inputs[0].width
    fit = choose(settings.get("fit", "equal"), {"equal", "fit", "crop", "stretch"}, "版面尺寸匹配")
    offsets = sequence(settings.get("offsets", [[0, 0] for _ in range(len(source_inputs))]), "套印版位", len(source_inputs), len(source_inputs))
    ink_map = sequence(settings.get("inkMap", [index % len(job.inks) for index in range(len(source_inputs))]), "套印墨序", len(source_inputs), len(source_inputs))
    planes = []
    for source, offset, ink_index in zip(source_inputs, offsets, ink_map):
        image = normalize_shape(source.rgba, shape[1], shape[0], fit)
        coverage = plate_from_raster(image, map_kind)
        source_alpha = alpha_unit(image)
        placement = Transform.translation(*vector(offset, "套印位移", 2, -1800, 1800))
        ink = job.inks[integer(ink_index, "着墨编号", 0, len(job.inks) - 1)]
        planes.append((coverage, source_alpha, placement, ink))
    return planes


def compensate_dot_gain(coverage, gain):
    mid = 4 * coverage * (1 - coverage)
    return np.clip(coverage + gain * mid, 0, 1)


def render_impression(planes, paper, method, *, dot_gain=None):
    if not planes:
        raise PressError("选择至少一张墨版。")
    shape = planes[0][0].shape
    layers = []
    footprints = []
    pressure = np.zeros(shape, dtype=np.float32)
    linear_paper = srgb_to_linear(paper.unit_rgb)
    visual = np.broadcast_to(linear_paper, shape + (3,)).copy()
    ink_list = [item[3] for item in planes]
    if method == "transparent":
        absorption = ink_attenuation(ink_list, paper)
    for index, (initial_coverage, footprint, placement, ink) in enumerate(planes):
        warped = warp_plate(initial_coverage, placement, shape)
        support = warp_plate(footprint, placement, shape)
        effective = compensate_dot_gain(warped, paper.dot_gain if dot_gain is None else dot_gain)
        pressure += ink.cost * effective
        layers.append(effective)
        footprints.append(support > 1 / 255)
        alpha = (effective * ink.opacity)[..., None]
        if method == "opaque":
            pigment = srgb_to_linear(ink.unit_rgb)
            visual = pigment * alpha + visual * (1 - alpha)
        else:
            visual *= np.exp(-alpha * absorption[index])
    weights = np.stack(layers, axis=-1)
    total = weights.sum(axis=-1)
    valid = np.logical_or.reduce(footprints)
    potential_blank = np.prod(1 - weights, axis=-1)
    return Impression(linear_to_srgb(visual), weights, valid, total, potential_blank, pressure)


def summarize_press(impression, paper, inks):
    rows = []
    for index, ink in enumerate(inks):
        source = impression.layers[..., index]
        rows.append({
            "墨序": index + 1,
            "墨色": ink.name,
            "着墨面积 %": format_ratio((source > 0.01).mean()),
            "等效实地 %": format_ratio(source.mean()),
            "含墨系数": rounded(ink.cost),
        })
    valid = impression.valid
    overload = (impression.ink_total > paper.ink_limit) & valid
    summary = {
        "墨版数": len(inks),
        "可取样面积 %": format_ratio(valid.mean()),
        "超墨面积 %": format_ratio(overload.mean()),
        "最高叠墨量": rounded(impression.ink_total.max()),
        "等效压力峰值": rounded(impression.pressure.max()),
    }
    return rows, summary, overload


def press_proof(job):
    settings = job.settings
    method = choose(settings.get("method", "opaque"), {"opaque", "transparent"}, "叠墨方式")
    dot_gain = number(settings.get("gain", job.paper.dot_gain), "网点扩张", -0.35, 0.5)
    planes = plane_options(job)
    impression = render_impression(planes, job.paper, method, dot_gain=dot_gain)
    rows, summary, overloaded = summarize_press(impression, job.paper, [plane[3] for plane in planes])
    coverage = delta_heatmap(impression.ink_total, max(1.0, job.paper.ink_limit), impression.valid)
    blank_map = delta_heatmap(impression.potential_blank, 1, impression.valid)
    alerts = composite_preview(impression.visual, [(overloaded, (210, 45, 67), 0.72)])
    outputs = [
        photo("proof", "叠印校样", impression.visual, "primary"),
        photo("total", "叠墨总量", coverage),
        photo("blank", "可见纸底概率示意", blank_map),
        photo("over-limit", "超墨区提示", alerts),
        csv_output("press-order", "印色顺序与墨量", rows),
        json_output("press-settings", "打样设置", {"method": method, "gain": dot_gain, "offsets": [list(plane[2].offset()) for plane in planes]}),
    ]
    for index, values in enumerate(impression.layers.transpose((2, 0, 1)), 1):
        outputs.append(plate(f"imprint-{index}", f"第 {index} 版 · 实印覆盖", values))
    warnings = []
    if overloaded.any():
        warnings.append("有区域超过纸张的设定墨层上限，可在超墨图查看位置。")
    if not impression.valid.any():
        warnings.append("墨版均落在参考幅面之外。")
    return Result(summary, outputs, rows, warnings)


def patch_summary(coverage, mask):
    if not mask.any():
        return {"像素": 0, "均值": None, "中位": None, "暗 5%": None, "亮 95%": None}
    region = coverage[mask]
    return {
        "像素": int(mask.sum()),
        "均值": rounded(region.mean(), 4),
        "中位": rounded(np.median(region), 4),
        "暗 5%": rounded(np.percentile(region, 5), 4),
        "亮 95%": rounded(np.percentile(region, 95), 4),
    }


def record_continuous_runs(flags, distance, step_tolerance=0):
    flags = np.array(flags, dtype=bool)
    if step_tolerance > 0:
        for start, stop in runs_1d(~flags):
            if start and stop != len(flags) and distance[stop - 1] - distance[start] <= step_tolerance:
                flags[start:stop] = True
    return [
        {
            "start": int(start), "stop": int(stop),
            "from": float(distance[start]), "to": float(distance[stop - 1]),
            "length": float(distance[stop - 1] - distance[start]),
        }
        for start, stop in runs_1d(flags)
    ]


def runs_1d(flags):
    changes = np.diff(np.concatenate([[0], flags.astype(np.int8), [0]]))
    return zip(np.flatnonzero(changes == 1), np.flatnonzero(changes == -1))


def inspection_fields(job, settings):
    image = job.first.rgba
    mode = choose(settings.get("reading", "density"), {"density", "alpha", "light"}, "读数方式")
    supported = alpha_unit(image) > 1 / 255
    if mode == "density":
        value = (1 - luma(image, linear=False)) * alpha_unit(image)
    elif mode == "light":
        value = luma(image, linear=True) * alpha_unit(image)
    else:
        value = alpha_unit(image)
    permitted = supported & allowed_mask(image.shape[:2], job.project["zones"])
    return value, permitted


def mark_test_band(image, points, x, y, failed, unknown):
    overlay = trace_overlay(image, points)
    highlighted = Image.new("RGBA", overlay.size)
    pen = ImageDraw.Draw(highlighted)
    for flags, color in ((failed, (221, 76, 53, 210)), (unknown, (107, 112, 121, 220))):
        for start, stop in runs_1d(flags):
            steps = list(zip(x[start:stop].tolist(), y[start:stop].tolist()))
            if len(steps) > 1:
                pen.line(steps, fill=color, width=4)
            else:
                a, b = steps[0]
                pen.ellipse((a - 2, b - 2, a + 2, b + 2), fill=color)
    return Image.alpha_composite(overlay, highlighted)


def press_check(job):
    settings = job.settings
    value, admissible = inspection_fields(job, settings)
    default = [(0.1, 0.5), (0.9, 0.5)]
    points = trace_points(settings.get("points"), job.first.width, job.first.height, default=default)
    low = number(settings.get("low", 0.15), "可接受下限", 0, 1)
    high = number(settings.get("high", 0.95), "可接受上限", low, 1)
    max_bad = number(settings.get("maxBad", 3), "允许连续越界长度", 0, 1800)
    pixel_mm = number(settings.get("pixelMm", 0.15), "读数步长 mm/px", 0.001, 50)
    x, y, distance = walk_polyline(points, 0.5)
    readings = sample_bilinear(value, x, y)
    actual_mask = sample_bilinear(admissible.astype(np.float32), x, y) >= 0.5
    failure = actual_mask & ((readings < low) | (readings > high))
    failed_groups = record_continuous_runs(failure, distance)
    invalid_groups = record_continuous_runs(~actual_mask, distance)
    peak = max((group["length"] for group in failed_groups), default=0)
    rows = []
    for category, groups in (("越界", failed_groups), ("缺证", invalid_groups)):
        for group in groups:
            rows.append({
                "类型": category,
                "起点 px": rounded(group["from"]),
                "终点 px": rounded(group["to"]),
                "长度 mm": rounded(group["length"] * pixel_mm),
                "取样点": group["stop"] - group["start"],
            })
    status = "缺证" if invalid_groups else "通过" if peak <= max_bad else "须检查"
    graph_values = np.where(actual_mask, readings, np.nan)
    summary = {
        "放行结果": status,
        "测试长 mm": rounded(float(distance[-1]) * pixel_mm),
        "最长越界 mm": rounded(peak * pixel_mm),
        "可判读 %": format_ratio(actual_mask.mean()),
        "越界段数": len(failed_groups),
    }
    variation = trace_overlay(job.first.rgba, points)
    graph = profile_graph(distance * pixel_mm, [graph_values, np.full(len(distance), low), np.full(len(distance), high)])
    rendered = mark_test_band(job.first.rgba, points, x, y, failure, ~actual_mask)
    field_csv = [
        {
            "距离 px": rounded(d),
            "图像 x": rounded(xv), "图像 y": rounded(yv),
            "读数": rounded(reading, 4) if valid else None, "有效": bool(valid),
        }
        for d, xv, yv, reading, valid in zip(distance, x, y, readings, actual_mask)
    ]
    return Result(summary, [
        photo("inspection", "放行量线", rendered, "primary"),
        photo("profile", "读数和界限", graph),
        photo("path", "走线路径", variation),
        csv_output("samples", "逐点读数", field_csv),
        csv_output("sections", "区间记录", rows),
    ], rows)


def swatch_measure(job):
    settings = job.settings
    reading, available = inspection_fields(job, settings)
    selected = [zone for zone in job.project["zones"] if zone.role not in {"exclude", "anchor"}]
    rows = []
    masks = []
    for zone in selected:
        mask = zone.pixel_mask(job.first.width, job.first.height) & available
        rows.append({"区域": zone.name, "用途": zone.role, **patch_summary(reading, mask)})
        masks.append(mask)
    if not rows:
        rows.append({"区域": "可判读画幅", "用途": "全部", **patch_summary(reading, available)})
        masks.append(available)
    if not np.logical_or.reduce(masks).any():
        raise PressError("所选区域内没有有效图像。")
    preview = delta_heatmap(reading, 1.0, np.logical_or.reduce(masks))
    return Result({"区域数": len(rows), "有效像素": int(np.logical_or.reduce(masks).sum())}, [
        photo("patches", "区域墨密示意", preview, "primary"),
        csv_output("density", "区域统计", rows),
    ], rows)
