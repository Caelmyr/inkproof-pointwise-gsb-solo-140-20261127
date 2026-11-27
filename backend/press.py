from dataclasses import dataclass
import json

import numpy as np
from PIL import Image, ImageDraw

from .artifacts import composite_preview, csv_output, delta_heatmap, json_output, photo, plate, profile_graph, trace_overlay
from .barfit import (
    bar_window,
    choose_single_position,
    drift_vectors,
    numeric_setting,
    review_drift_scenarios,
    PositionScore,
)
from .models import PressError, Result, choose, format_ratio, integer, number, rounded, sequence, vector
from .raster import alpha_unit, linear_to_srgb, luma, normalize_shape, plate_from_raster, sample_bilinear, srgb_to_linear
from .register import Transform, warp_plate
from .separation import ink_attenuation
from .zones import allowed_mask, trace_points, walk_polyline

PLATE_KINDS = {"alpha", "dark", "light", "chroma"}
LINE_MARK_KEYS = (
    "lineMarks", "lineZones", "thinLines", "lineAreas", "inkLines", "lines",
    "细线标记", "要压实的细线", "压实细线", "细线",
)
BLANK_MARK_KEYS = (
    "blankMarks", "blankZones", "blankAreas", "blanks", "clearAreas", "whitespace",
    "留白标记", "要留白的位置", "留白区域", "留白",
)
BAR_WINDOW_KEYS = (
    "barEnds", "barRange", "barBounds", "barLimits", "barSpan", "barWindow", "bar",
    "横杆两端", "横杆范围", "横杆可调两端", "版位范围",
)


@dataclass
class Impression:
    visual: np.ndarray
    layers: np.ndarray
    valid: np.ndarray
    ink_total: np.ndarray
    potential_blank: np.ndarray
    pressure: np.ndarray


def plane_options(job, settings=None, *, start=0):
    settings = job.settings if settings is None else settings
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


def _is_number_pair(value):
    return (
        isinstance(value, (list, tuple)) and len(value) == 2
        and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value)
    )


def _mark_items(value):
    if value is None:
        return []
    if isinstance(value, str):
        return [{"zone": value}]
    if isinstance(value, dict):
        return [value]
    if not isinstance(value, (list, tuple)):
        raise PressError("标线/留白标记应为坐标数组或标记对象数组。")
    if not value:
        return []
    if all(isinstance(item, str) for item in value):
        return [{"zone": item} for item in value]
    if len(value) == 4 and all(isinstance(item, (int, float)) and not isinstance(item, bool) for item in value):
        return [{"points": [[value[0], value[1]], [value[2], value[3]]]}]
    if all(_is_number_pair(item) for item in value):
        return [{"points": value}]
    return list(value)


def mark_mask(shape, value, *, default_kind, width=2.0):
    """Rasterize normalized line/polygon/rectangle markers."""
    height, width_px = shape
    canvas = Image.new("L", (width_px, height), 0)
    draw = ImageDraw.Draw(canvas)
    paths = []
    for raw in _mark_items(value):
        if isinstance(raw, str):
            raw = {"zone": raw}
        if not isinstance(raw, dict):
            raw = {"points": raw}
        kind = str(raw.get("kind", default_kind))
        points = raw.get("points", raw.get("path", raw.get("coords")))
        if points is None and {"x1", "y1", "x2", "y2"} <= set(raw):
            points = [[raw["x1"], raw["y1"]], [raw["x2"], raw["y2"]]]
        if isinstance(points, (list, tuple)) and len(points) == 4 and all(
            isinstance(item, (int, float)) and not isinstance(item, bool) for item in points
        ):
            points = [[points[0], points[1]], [points[2], points[3]]]
        if not isinstance(points, (list, tuple)) or len(points) < 1:
            continue
        pixel_space = raw.get("space") == "px" or raw.get("coordinates") == "pixels"
        coords = []
        for point in points:
            if isinstance(point, dict):
                x = number(point.get("x"), "标记横坐标", -1e6, 1e6)
                y = number(point.get("y"), "标记纵坐标", -1e6, 1e6)
            else:
                x, y = vector(point, "标记坐标", 2, -1e6, 1e6)
            if not pixel_space:
                x *= width_px - 1
                y *= height - 1
            coords.append((
                max(0, min(width_px - 1, x)),
                max(0, min(height - 1, y)),
            ))
        stroke = number(raw.get("width", raw.get("strokeWidth", width)), "标线宽度", 0.1, 120)
        stroke_px = max(1, int(round(stroke)))
        if kind in {"line", "polyline", "path"}:
            if len(coords) == 1:
                x, y = coords[0]
                radius = max(0.5, stroke / 2)
                draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=255)
            else:
                draw.line(coords, fill=255, width=stroke_px, joint="curve")
            paths.append([(x / (width_px - 1), y / (height - 1)) for x, y in coords])
        elif kind == "ellipse":
            draw.ellipse(coords[:2], fill=255)
        elif kind == "polygon" or (default_kind != "rect" and len(coords) >= 3):
            draw.polygon(coords, fill=255)
        else:
            if len(coords) >= 2:
                draw.rectangle((coords[0][0], coords[0][1], coords[1][0], coords[1][1]), fill=255)
    return np.asarray(canvas) > 0, paths


def _mark_value_present(value):
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    if isinstance(value, (list, tuple, dict)):
        return len(value) > 0
    return True


def constraint_masks(job, settings, shape):
    line_value = numeric_setting(settings, LINE_MARK_KEYS)
    blank_value = numeric_setting(settings, BLANK_MARK_KEYS)
    line_width = number(settings.get("lineWidth", 2.0), "细线标定宽度", 0.1, 120)
    line_mask, line_paths = mark_mask(shape, line_value, default_kind="line", width=line_width)
    blank_mask, blank_paths = mark_mask(shape, blank_value, default_kind="rect")

    named_line = set(numeric_setting(settings, ("lineZoneNames", "lineNames"), []) or [])
    named_blank = set(numeric_setting(settings, ("blankZoneNames", "blankNames"), []) or [])
    for zone in job.project["zones"]:
        mask = zone.pixel_mask(shape[1], shape[0])
        if zone.role == "line" or zone.name in named_line:
            line_mask |= mask
        if zone.role == "blank" or zone.name in named_blank:
            blank_mask |= mask
    if not blank_mask.any():
        # Existing “保护” regions are the compatible fallback for keep-clear /
        # blank markers created before the dedicated blank role existed.
        for zone in job.project["zones"]:
            if zone.role == "protect":
                blank_mask |= zone.pixel_mask(shape[1], shape[0])
    if not line_mask.any():
        raise PressError("先标出至少一条要压实的细线（或把工作区用途设为“压实细线”）。")
    if not blank_mask.any():
        raise PressError("先标出至少一块要留白的位置（或把工作区用途设为“留白”）。")
    return line_mask, blank_mask, line_paths, blank_paths


def threshold_pair(settings):
    limits = settings.get("limits") if isinstance(settings.get("limits"), dict) else {}
    thresholds = settings.get("thresholds") if isinstance(settings.get("thresholds"), dict) else {}

    def pick(keys, default):
        value = numeric_setting(settings, keys)
        if value is None:
            value = numeric_setting(limits, keys)
        if value is None:
            value = numeric_setting(thresholds, keys)
        return default if value is None else value

    line_min = number(pick((
        "lineMin", "lineMinInk", "minLineInk", "minimumInk", "minInk", "lineThreshold", "lower",
        "细线最低着墨", "最低着墨", "最低着墨量",
    ), 0.6), "细线最低着墨", 0, 1)
    blank_max = number(pick((
        "blankMax", "blankMaxInk", "maxBlankInk", "maximumStain", "maxStain", "maxInk", "blankThreshold", "upper",
        "留白最高沾墨", "最高沾墨", "最高沾墨量",
    ), 0.12), "留白最高沾墨", 0, 1)
    return line_min, blank_max


def select_review_path(paths, mask):
    """Pick the longest marked line, or a principal axis through a line mask."""
    if paths:
        def length(path):
            return sum(np.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path, path[1:]))
        return [list(point) for point in max(paths, key=length)]
    ys, xs = np.where(mask)
    if not len(xs):
        return [[0.1, 0.5], [0.9, 0.5]]
    height, width = mask.shape
    left, right = float(xs.min()), float(xs.max())
    top, bottom = float(ys.min()), float(ys.max())
    nx = lambda value: value / max(1, width - 1)
    ny = lambda value: value / max(1, height - 1)
    if bottom - top >= right - left:
        center_x = nx((left + right) / 2)
        return [[round(center_x, 5), ny(top)], [round(center_x, 5), ny(bottom)]]
    center_y = ny((top + bottom) / 2)
    return [[nx(left), round(center_y, 5)], [nx(right), round(center_y, 5)]]


def flatten_choice_settings(settings):
    """Accept a few nested compatibility shapes without changing stored jobs."""
    merged = dict(settings)
    for container_name in ("bar", "barFit", "robust", "choice", "optimization", "optimize", "constraints", "targets"):
        container = settings.get(container_name)
        if not isinstance(container, dict):
            continue
        for key, value in container.items():
            merged.setdefault(key, value)
        for target, source in (("barEnds", "ends"), ("barEnds", "range"), ("barEnds", "window"),
                               ("drifts", "drifts"), ("play", "play"), ("play", "clearance")):
            if source in container and target not in merged:
                merged[target] = container[source]
    return merged


def plan_bar_placement(job, settings, planes, shape, *, method, gain):
    """Find one common bar position robust across all clearance drifts."""
    left, right = bar_window(settings)
    bar_settings = dict(settings)
    has_drift_spec = numeric_setting(settings, (
        "drifts", "driftOffsets", "shifts", "wander", "走偏量", "同次走偏",
        "driftWindow", "driftRange", "playRange", "clearanceRange",
        "play", "clearance", "slop", "gap", "wiggle", "压印游隙", "游隙",
    )) is not None
    if not has_drift_spec:
        bar_settings["play"] = 1.2
    drifts = drift_vectors(
        bar_settings,
        default_step=number(settings.get("driftStep", 0.1), "游隙步长", 0.01, 100),
    )
    line_min, blank_max = threshold_pair(settings)
    line_mask, blank_mask, line_paths, _ = constraint_masks(job, settings, shape)
    line_y, line_x = np.where(line_mask)
    blank_y, blank_x = np.where(blank_mask)
    line_x = line_x.astype(np.float32)
    line_y = line_y.astype(np.float32)
    blank_x = blank_x.astype(np.float32)
    blank_y = blank_y.astype(np.float32)

    base_offsets = [plane[2].offset() for plane in planes]
    base_x = base_offsets[0][0]
    relative = [(ox - base_x, oy) for ox, oy in base_offsets]

    metric_cache = {}

    def point_metrics(name, xs, ys, absolute_x, dy):
        ink = np.zeros(xs.shape, dtype=np.float32)
        supported = np.zeros(xs.shape, dtype=bool)
        for (coverage, footprint, _transform, _ink), (rel_xi, yi) in zip(planes, relative):
            sample_x = xs - (absolute_x + rel_xi)
            sample_y = ys - (yi + dy)
            layer = sample_bilinear(coverage, sample_x, sample_y)
            layer = compensate_dot_gain(layer, gain)
            alpha = sample_bilinear(footprint, sample_x, sample_y)
            ink = 1.0 - (1.0 - ink) * (1.0 - np.clip(layer, 0, 1))
            supported |= alpha > 1 / 255
        return ink, supported

    def shift_metrics(absolute_x, dy):
        cache_key = ("shift", round(float(absolute_x), 5), round(float(dy), 5))
        if cache_key in metric_cache:
            return metric_cache[cache_key]
        line_ink, line_support = point_metrics("line", line_x, line_y, absolute_x, dy)
        blank_ink, blank_support = point_metrics("blank", blank_x, blank_y, absolute_x, dy)
        result = (
            float(line_ink.min()), float(blank_ink.max()),
            float(line_support.mean()), float(blank_support.mean()),
            bool(line_support.all() and blank_support.all()),
        )
        metric_cache[cache_key] = result
        return result

    def score(position):
        line_worst = 1.0
        blank_worst = 0.0
        line_evidence = 1.0
        blank_evidence = 1.0
        evidence_complete = True
        nominal_offsets = tuple((position + rel_x, y) for rel_x, y in relative)
        for dx, dy in drifts:
            line_value, blank_value, line_support_value, blank_support_value, supported = shift_metrics(position + dx, dy)
            line_worst = min(line_worst, line_value)
            blank_worst = max(blank_worst, blank_value)
            line_evidence = min(line_evidence, line_support_value)
            blank_evidence = min(blank_evidence, blank_support_value)
            evidence_complete = evidence_complete and supported
        return PositionScore(
            position=position,
            line_ink=line_worst,
            blank_ink=blank_worst,
            line_margin=line_worst - line_min,
            blank_margin=blank_max - blank_worst,
            bottleneck=min(line_worst - line_min, blank_max - blank_worst),
            evidence_complete=evidence_complete,
            line_evidence=line_evidence,
            blank_evidence=blank_evidence,
            offsets=nominal_offsets,
        )

    step = settings.get("positionStep", settings.get("searchStep"))
    best, attempt = choose_single_position(score, left, right, step=step)
    chosen = best or attempt
    offsets = [[rounded(x, 4), rounded(y, 4)] for x, y in chosen.offsets]
    adopt_offsets = [[rounded(x, 4), rounded(y, 4)] for x, y in best.offsets] if best is not None else None
    drift_xs = [drift[0] for drift in drifts]
    pixel_mm = number(settings.get("pixelMm", 0.15), "复查比例 mm/px", 0.001, 50)
    inspect_request = None
    if best is not None:
        inspect_settings = {
            "reading": "coverage",
            "fit": settings.get("fit", "equal"),
            "inkFrom": settings.get("inkFrom", "dark"),
            "gain": gain,
            "offsets": adopt_offsets,
            "points": select_review_path(line_paths, line_mask),
            "low": line_min,
            "high": 1.0,
            "maxBad": 0,
            "pixelMm": pixel_mm,
            "drifts": [[rounded(dx, 4), rounded(dy, 4)] for dx, dy in drifts],
        }
        inspect_request = {
            "operation": "inspect",
            "inputIds": [item.asset.id for item in job.inputs[:2]],
            "settings": inspect_settings,
        }
    choice = {
        "available": best is not None,
        "status": "可采用" if best is not None else "无可用位置",
        "barPosition": rounded(best.position, 4) if best is not None else None,
        "barEnds": [left, right],
        "driftWindow": [rounded(min(drift_xs), 4), rounded(max(drift_xs), 4)],
        "driftCount": len(drifts),
        "lineMin": line_min,
        "blankMax": blank_max,
        "choice": best.public() if best is not None else None,
        "bestAttempt": None if best is not None else attempt.public(),
        "offsets": adopt_offsets,
        "inspectRequest": inspect_request,
    }

    recommended_planes = [
        (coverage, footprint, Transform.translation(offset_x, offset_y), ink)
        for (coverage, footprint, _transform, ink), (offset_x, offset_y) in zip(planes, offsets)
    ]
    recommended = render_impression(recommended_planes, job.paper, method, dot_gain=gain)
    fit_map = composite_preview(recommended.visual, [
        (line_mask, (43, 145, 101), 0.34),
        (blank_mask, (214, 145, 45), 0.30),
    ])
    summary = {
        "横杆选位": choice["status"],
        "建议版位 px": rounded(chosen.position, 3) if best is not None else "无",
        "横杆范围 px": f"[{rounded(left, 2)}, {rounded(right, 2)}]",
        "游隙范围 px": choice["driftWindow"],
        "细线最低着墨": rounded(chosen.line_ink, 4),
        "最低着墨要求": line_min,
        "细线离底线": rounded(chosen.line_margin, 4),
        "留白最高沾墨": rounded(chosen.blank_ink, 4),
        "最高沾墨要求": blank_max,
        "留白离底线": rounded(chosen.blank_margin, 4),
        "标线源版可证 %": format_ratio(min(chosen.line_evidence, chosen.blank_evidence)),
    }
    warning = None
    if best is None:
        warning = (
            "无可用位置：整段游隙内不能同时守住细线最低着墨和留白最高沾墨。"
            f"最接近设置的细线余量为 {rounded(attempt.line_margin, 4)}，"
            f"留白余量为 {rounded(attempt.blank_margin, 4)}。"
        )
    elif not chosen.evidence_complete:
        warning = "建议位置仍有源版覆盖不到的标线，已在选位图中按缺证处理。"
    outputs = [
        photo("bar-fit", "横杆选位与标线", fit_map),
        json_output("bar-choice", "唯一可采用版位", choice),
        csv_output("bar-adopt", "采用设置", [{
            "状态": choice["status"],
            "版位 px": choice["barPosition"] if best is not None else "无可用位置",
            "细线离底线": rounded(best.line_margin, 5) if best is not None else rounded(attempt.line_margin, 5),
            "留白离底线": rounded(best.blank_margin, 5) if best is not None else rounded(attempt.blank_margin, 5),
            "版位设置": json.dumps(adopt_offsets, ensure_ascii=False) if adopt_offsets is not None else "",
        }]),
    ]
    return choice, summary, warning, outputs


def press_proof(job):
    settings = flatten_choice_settings(job.settings)
    method = choose(settings.get("method", "opaque"), {"opaque", "transparent"}, "叠墨方式")
    dot_gain = number(settings.get("gain", job.paper.dot_gain), "网点扩张", -0.35, 0.5)
    planes = plane_options(job, settings)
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
    optimize_flag = numeric_setting(settings, ("barOptimize", "optimize", "robust", "solveBar"))
    has_line_marks = _mark_value_present(numeric_setting(settings, LINE_MARK_KEYS)) or any(
        zone.role == "line" for zone in job.project["zones"]
    )
    has_blank_marks = _mark_value_present(numeric_setting(settings, BLANK_MARK_KEYS)) or any(
        zone.role in {"blank", "protect"} for zone in job.project["zones"]
    )
    if optimize_flag is False:
        bar_active = False
    elif optimize_flag is True:
        bar_active = True
    else:
        bar_active = has_line_marks and has_blank_marks and any(
            numeric_setting(settings, (key,)) is not None for key in BAR_WINDOW_KEYS
        )
    if bar_active:
        _choice, bar_summary, bar_warning, bar_outputs = plan_bar_placement(
            job, settings, planes, impression.visual.shape[:2], method=method, gain=dot_gain,
        )
        summary.update(bar_summary)
        outputs.extend(bar_outputs)
        if bar_warning:
            warnings.append(bar_warning)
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
    mode = choose(settings.get("reading", "density"), {"density", "alpha", "light", "coverage", "plates", "union", "drift"}, "读数方式")
    supported = alpha_unit(image) > 1 / 255
    if mode == "density":
        value = (1 - luma(image, linear=False)) * alpha_unit(image)
    elif mode == "light":
        value = luma(image, linear=True) * alpha_unit(image)
    elif mode in {"coverage", "plates", "union", "drift"}:
        value = plate_from_raster(image, settings.get("inkFrom", "alpha"))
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


def drift_path_readings(job, settings, x, y, _admissible=None):
    """Union coverage of all plates, translated by one shared drift each run."""
    planes = plane_options(job, settings)
    gain = number(settings.get("gain", job.paper.dot_gain), "网点扩张", -0.35, 0.5)
    drifts = drift_vectors(settings)
    zone_mask = allowed_mask(job.first.rgba.shape[:2], job.project["zones"])
    zone_valid = sample_bilinear(zone_mask.astype(np.float32), x, y) >= 0.5
    coverage_rows = []
    valid_rows = []
    for dx, dy in drifts:
        coverage = np.zeros(x.shape, dtype=np.float32)
        source_support = np.zeros(x.shape, dtype=bool)
        for plate_coverage, footprint, placement, _ink in planes:
            ox, oy = placement.offset()
            sample_x = x - ox - dx
            sample_y = y - oy - dy
            layer = sample_bilinear(plate_coverage, sample_x, sample_y)
            layer = compensate_dot_gain(layer, gain)
            alpha = sample_bilinear(footprint, sample_x, sample_y)
            coverage = 1.0 - (1.0 - coverage) * (1.0 - np.clip(layer, 0, 1))
            source_support |= alpha > 1 / 255
        coverage_rows.append(coverage)
        valid_rows.append(zone_valid & source_support)
    return np.stack(coverage_rows), np.stack(valid_rows), drifts, gain


def drift_value_readings(value, admissible, settings, x, y):
    """Drift a single existing inspection image while preserving its reading."""
    drifts = drift_vectors(settings)
    offsets = settings.get("offsets") or [[0, 0]]
    ox, oy = vector(offsets[0], "第一版套印位移", 2, -1800, 1800) if isinstance(offsets, (list, tuple)) and offsets else (0.0, 0.0)
    coverage_rows = []
    valid_rows = []
    for dx, dy in drifts:
        sample_x = x - ox - dx
        sample_y = y - oy - dy
        coverage_rows.append(sample_bilinear(value, sample_x, sample_y))
        valid_rows.append(sample_bilinear(admissible.astype(np.float32), sample_x, sample_y) >= 0.5)
    return np.stack(coverage_rows), np.stack(valid_rows), drifts


def press_check(job):
    settings = flatten_choice_settings(job.settings)
    value, admissible = inspection_fields(job, settings)
    default = [(0.1, 0.5), (0.9, 0.5)]
    points = trace_points(settings.get("points"), job.first.width, job.first.height, default=default)
    low = number(settings.get("low", 0.15), "可接受下限", 0, 1)
    high = number(settings.get("high", 0.95), "可接受上限", low, 1)
    max_bad = number(settings.get("maxBad", 3), "允许连续越界长度", 0, 1800)
    pixel_mm = number(settings.get("pixelMm", 0.15), "读数步长 mm/px", 0.001, 50)
    x, y, distance = walk_polyline(points, 0.5)
    drift_keys = {
        "drifts", "driftOffsets", "driftWindow", "driftRange", "play", "clearance", "slop",
        "shifts", "wander", "走偏量", "同次走偏", "走偏方案", "压印游隙", "游隙",
    }
    drift_mode = (
        len(job.inputs) >= 2
        or settings.get("reading") in {"coverage", "plates", "union", "drift"}
        or any(key in settings for key in drift_keys)
    )
    if drift_mode:
        use_plate_coverage = len(job.inputs) >= 2 or settings.get("reading") in {"coverage", "plates", "union", "drift"}
        if use_plate_coverage:
            coverage_rows, valid_rows, drifts, _gain = drift_path_readings(job, settings, x, y, admissible)
        else:
            coverage_rows, valid_rows, drifts = drift_value_readings(value, admissible, settings, x, y)
        drift_report = review_drift_scenarios(
            coverage_rows, valid_rows, distance, drifts, threshold=low, pixel_mm=pixel_mm,
        )
        worst = drift_report["worst"]
        worst_index = worst["index"]
        readings = coverage_rows[worst_index]
        actual_mask = valid_rows[worst_index]
        missing = actual_mask & (readings < low)
        over_high = actual_mask & (readings > high)
        failure = missing | over_high
        failed_groups = record_continuous_runs(missing, distance)
        invalid_groups = record_continuous_runs(~actual_mask, distance)
        peak = worst["longestPx"]
        rows = []
        for scenario in drift_report["scenarios"]:
            for group in scenario["leakRuns"]:
                rows.append({
                    "类型": "漏墨",
                    "走偏 x px": scenario["driftX"],
                    "走偏 y px": scenario["driftY"],
                    "起点 px": rounded(group["from"]),
                    "终点 px": rounded(group["to"]),
                    "长度 mm": rounded(group["length"] * pixel_mm),
                    "取样点": group["samples"],
                })
            for group in scenario["evidenceRuns"]:
                rows.append({
                    "类型": "缺证",
                    "走偏 x px": scenario["driftX"],
                    "走偏 y px": scenario["driftY"],
                    "起点 px": rounded(group["from"]),
                    "终点 px": rounded(group["to"]),
                    "长度 mm": rounded(group["length"] * pixel_mm),
                    "取样点": group["samples"],
                })
        any_unknown = any(scenario["unknownSamples"] for scenario in drift_report["scenarios"])
        minimum_evidence = min(scenario["evidenceCoverage"] for scenario in drift_report["scenarios"])
        status = "缺证" if any_unknown else "通过" if peak <= max_bad else "须检查"
        graph_values = np.where(actual_mask, readings, np.nan)
        worst_drift_mm = float(np.hypot(worst["driftX"], worst["driftY"]) * pixel_mm)
        summary = {
            "放行结果": status,
            "测试长 mm": rounded(float(distance[-1]) * pixel_mm),
            "最长连续漏墨 mm": rounded(peak * pixel_mm),
            "造成它的走偏量 px": worst["driftX"] if worst["driftY"] == 0 else worst["drift"],
            "造成它的走偏量 mm": rounded(worst_drift_mm),
            "最长漏墨对应走偏 x px": worst["driftX"],
            "最长漏墨对应走偏 y px": worst["driftY"],
            "最长越界 mm": rounded(peak * pixel_mm),
            "可判读 %": format_ratio(actual_mask.mean()),
            "最低可判读 %": format_ratio(minimum_evidence),
            "越界段数": len(failed_groups),
            "走偏方案数": len(drifts),
            "并列最长走偏": json.dumps(drift_report["tiedDrifts"], ensure_ascii=False),
        }
        graph = profile_graph(distance * pixel_mm, [
            graph_values, np.full(len(distance), low), np.full(len(distance), high),
        ])
        rendered = mark_test_band(job.first.rgba, points, x, y, missing, ~actual_mask)
        field_csv = [
            {
                "距离 px": rounded(d),
                "图像 x": rounded(xv), "图像 y": rounded(yv),
                "覆盖": rounded(reading, 4) if valid else None,
                "读数": rounded(reading, 4) if valid else None,
                "有效": bool(valid),
                "走偏 x px": worst["driftX"],
            }
            for d, xv, yv, reading, valid in zip(distance, x, y, readings, actual_mask)
        ]
        return Result(summary, [
            photo("inspection", "放行量线 · 同次走偏最长漏墨", rendered, "primary"),
            photo("profile", "最差走偏的覆盖和界限", graph),
            photo("path", "走线路径", trace_overlay(job.first.rgba, points)),
            csv_output("samples", "逐点覆盖（致偏方案）", field_csv),
            csv_output("sections", "按走偏分列的区间记录", rows),
            json_output("drift-review", "同次走偏复查", drift_report),
        ], rows)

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
