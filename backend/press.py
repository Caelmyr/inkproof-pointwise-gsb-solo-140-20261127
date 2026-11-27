from dataclasses import dataclass
from itertools import permutations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from . import wetstack
from .artifacts import composite_preview, csv_output, delta_heatmap, json_output, photo, plate, profile_graph, trace_overlay
from .models import PressError, Result, choose, format_ratio, integer, number, rounded, sequence, vector
from .raster import alpha_unit, linear_to_srgb, luma, normalize_shape, plate_from_raster, sample_bilinear, srgb_to_linear, to_lab
from .register import Transform, warp_plate
from .separation import ink_attenuation
from .zones import allowed_mask, trace_points, walk_polyline

PLATE_KINDS = {"alpha", "dark", "light", "chroma"}

#: 排布枚举时用于成色/湿底估算的缩略边长，全幅结果仍按原图计算。
PLAN_EDGE = 168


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
    wet = read_wet_config(job, planes)
    plan_view = None
    if wet["active"]:
        plan_view = build_wet_plan(job, planes, impression, method, dot_gain, wet)
        primary_visual = plan_view["visual"]
    else:
        primary_visual = impression.visual
    rows, summary, overloaded = summarize_press(impression, job.paper, [plane[3] for plane in planes])
    if plan_view is not None:
        summary.update(plan_view["summary"])
    coverage = delta_heatmap(impression.ink_total, max(1.0, job.paper.ink_limit), impression.valid)
    blank_map = delta_heatmap(impression.potential_blank, 1, impression.valid)
    alerts = composite_preview(impression.visual, [(overloaded, (210, 45, 67), 0.72)])
    settings_json = {"method": method, "gain": dot_gain, "offsets": [list(plane[2].offset()) for plane in planes]}
    outputs = [
        photo("proof", "叠印校样", primary_visual, "primary"),
        photo("total", "叠墨总量", coverage),
        photo("blank", "可见纸底概率示意", blank_map),
        photo("over-limit", "超墨区提示", alerts),
        csv_output("press-order", "印色顺序与墨量", rows),
        json_output("press-settings", "打样设置", settings_json),
    ]
    table_rows = rows
    warnings = []
    if overloaded.any():
        warnings.append("有区域超过纸张的设定墨层上限，可在超墨图查看位置。")
    if not impression.valid.any():
        warnings.append("墨版均落在参考幅面之外。")
    if plan_view is not None:
        outputs = [item for item in outputs if item.key != "press-settings"]
        outputs.append(json_output("press-settings", "打样设置", plan_view["settings_json"]))
        outputs.extend(plan_view["outputs"])
        table_rows = plan_view["table_rows"]
        warnings = plan_view["warnings"] + warnings
    for index, values in enumerate(impression.layers.transpose((2, 0, 1)), 1):
        outputs.append(plate(f"imprint-{index}", f"第 {index} 版 · 实印覆盖", values))
    return Result(summary, outputs, table_rows, warnings)


# ---------------------------------------------------------------------------
# 湿叠排布：禁配墨对 / 湿底露出 / 等干次数 / 带墨上限
# ---------------------------------------------------------------------------

def read_wet_config(job, planes):
    """从工单设置解析湿叠参数，把命名/取值错误统一成 PressError。"""
    ink_names = [ink.name for ink in job.inks]
    defaults = [getattr(ink, "pickup", wetstack.DEFAULT_PICKUP_CAP) for ink in job.inks]
    try:
        wet = wetstack.resolve_wet_settings(
            job.settings, ink_count=len(job.inks), ink_names=ink_names, ink_pickup_defaults=defaults,
        )
    except (ValueError, TypeError) as error:
        raise PressError(str(error)) from None
    wet["inkIds"] = plane_ink_ids(planes, job)
    return wet


def plane_ink_ids(planes, job):
    return tuple(job.inks.index(plane[3]) for plane in planes)


def describe_stops(order, stops, planes):
    """把停机布尔点说成“第几手（某色版）印完后等干”。"""
    marks = wetstack.stop_positions(stops)
    if not marks:
        return "不停机（全程湿叠）"
    parts = []
    for one_based_hand in marks:
        plane_index = order[one_based_hand - 1]
        parts.append(f"第 {one_based_hand} 手·{planes[plane_index][3].name}后")
    return "、".join(parts) + " 等干"


def _zoom_layers(layers, edge=PLAN_EDGE):
    height, width = layers.shape[:2]
    scale = min(1.0, edge / max(height, width))
    if scale >= 1.0:
        return layers.astype(np.float32, copy=False)
    zoomed = ndimage.zoom(layers, (scale, scale, 1.0), order=1, prefilter=False)
    return np.clip(zoomed, 0, 1).astype(np.float32)


def _composite_thumb(layers_small, order, planes, paper, method):
    height, width = layers_small.shape[:2]
    visual = np.broadcast_to(srgb_to_linear(paper.unit_rgb), (height, width, 3)).copy()
    ordered_inks = [planes[plane][3] for plane in order]
    absorption = ink_attenuation(ordered_inks, paper) if method == "transparent" else None
    for position, plane_index in enumerate(order):
        ink = ordered_inks[position]
        coverage = layers_small[..., plane_index]
        alpha = np.clip(coverage * ink.opacity, 0, 1)[..., None]
        if method == "opaque":
            pigment = srgb_to_linear(ink.unit_rgb)
            visual = pigment * alpha + visual * (1 - alpha)
        else:
            visual *= np.exp(-alpha * absorption[position])
    return linear_to_srgb(np.clip(visual, 0, 1))


def candidate_color_scores(impression, planes, paper, method, layers_small):
    """每个版序相对“你给的版序直印成色”的感知色差（Lab/100 均值）。"""
    height, width = impression.visual.shape[:2]
    thumb_h, thumb_w = layers_small.shape[:2]
    target = ndimage.zoom(impression.visual, (thumb_h / height, thumb_w / width, 1), order=1, prefilter=False)
    target_lab = to_lab(np.clip(target, 0, 1))
    scores = {}
    count = len(planes)
    for order in permutations(range(count)):
        candidate = _composite_thumb(layers_small, order, planes, paper, method)
        delta = np.linalg.norm(to_lab(candidate) - target_lab, axis=-1)
        scores[tuple(order)] = float(delta.mean() / 100.0)
    # 你给的版序直印就是成色基准；缩略重算的微小数值差归零，也让同分取舍稳定。
    scores[tuple(range(count))] = 0.0
    return scores


def render_order_impression(layers, order, planes, paper, method):
    """用已对位/已做网点扩张的覆盖层按指定版序重建成色。"""
    flat = [
        (layers[..., plane], planes[plane][1], Transform.translation(0, 0), planes[plane][3])
        for plane in order
    ]
    return render_impression(flat, paper, method, dot_gain=0)


def plan_tradeoff_graph(candidates, adopted_order, adopted_stops, *, width=860, height=380):
    """画“停机次数—成色误差”取舍图；文字用数字，避免环境无中文字体。"""
    canvas = Image.new("RGB", (width, height), (251, 249, 243))
    draw = ImageDraw.Draw(canvas)
    left, top, right, bottom = 58, 26, width - 24, height - 52
    max_stops = max((item["stopCount"] for item in candidates), default=1)
    max_color = max((item["colorError"] for item in candidates), default=0.0)
    max_color = max(max_color, 1e-4)
    draw.rectangle((left, top, right, bottom), outline=(62, 68, 67), width=1)
    for fraction in range(6):
        y = bottom - (bottom - top) * fraction / 5
        value = max_color * fraction / 5
        draw.line((left, y, right, y), fill=(226, 222, 211))
        draw.text((6, y - 6), f"{value:.4f}", fill=(82, 93, 101))
    for stops in range(max_stops + 1):
        x = left + (right - left) * stops / max(1, max_stops)
        draw.line((x, top, x, bottom), fill=(236, 232, 222))
        draw.text((x - 14, bottom + 8), f"stop {stops}", fill=(82, 93, 101))
    draw.text((left, 6), "color error (Lab/100) vs given order", fill=(62, 68, 67))
    groups = {}
    for item in candidates:
        groups.setdefault(item["stopCount"], []).append(item)
    best_by_stops = {}
    for item in candidates:
        key = item["stopCount"]
        if key not in best_by_stops or item["colorError"] < best_by_stops[key]["colorError"]:
            best_by_stops[key] = item
    for stops, group in groups.items():
        base_x = left + (right - left) * stops / max(1, max_stops)
        for index, item in enumerate(group):
            jitter = 0.0 if len(group) == 1 else (index - (len(group) - 1) / 2) * 9
            x = base_x + jitter
            y = bottom - (bottom - top) * item["colorError"] / max_color
            color = (150, 158, 160) if item.get("feasible") else (214, 178, 168)
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color)
    frontier = [best_by_stops[key] for key in sorted(best_by_stops)]
    if len(frontier) > 1:
        points = []
        for item in frontier:
            x = left + (right - left) * item["stopCount"] / max(1, max_stops)
            y = bottom - (bottom - top) * item["colorError"] / max_color
            points.append((x, y))
        draw.line(points, fill=(43, 117, 143), width=2)
    adopted_item = next((item for item in candidates if item["order"] == tuple(adopted_order)
                         and item["stops"] == tuple(adopted_stops)), None)
    if adopted_item is not None:
        group = groups.get(adopted_item["stopCount"], [adopted_item])
        try:
            adopted_index = group.index(adopted_item)
        except ValueError:
            adopted_index = 0
        jitter = 0.0 if len(group) == 1 else (adopted_index - (len(group) - 1) / 2) * 9
        x = left + (right - left) * adopted_item["stopCount"] / max(1, max_stops) + jitter
        y = bottom - (bottom - top) * adopted_item["colorError"] / max_color
        draw.ellipse((x - 8, y - 8, x + 8, y + 8), outline=(197, 68, 64), width=3)
        draw.text((x + 11, y - 8), "ADOPT", fill=(197, 68, 64))
    return canvas


def plan_sequence_panel(planes, order, stops, *, width=860, height=168):
    """用墨色方块与停机标记画出唯一采用的一套顺序和停机点。"""
    canvas = Image.new("RGB", (width, height), (251, 249, 243))
    draw = ImageDraw.Draw(canvas)
    flags = wetstack.normalise_stops(stops, len(order))
    chip = 84
    gap = 26
    stop_w = 34
    total = len(order) * chip + (len(order) - 1) * gap + sum(stop_w for flag in flags if flag)
    x = max(16, (width - total) // 2)
    y = 46
    for position, plane_index in enumerate(order):
        ink = planes[plane_index][3]
        rgb = ink.rgb
        draw.rectangle((x, y, x + chip, y + chip), fill=tuple(rgb), outline=(40, 44, 44), width=2)
        label = str(plane_index + 1)
        bbox = draw.textbbox((0, 0), label)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        draw.text((x + (chip - tw) / 2, y + (chip - th) / 2 - 4), label, fill=(255, 255, 255))
        draw.text((x + 4, y + chip + 6), f"hand {position + 1}", fill=(82, 93, 101))
        x += chip
        if position < len(order) - 1:
            if flags[position]:
                draw.rectangle((x + 2, y - 8, x + 8, y + chip + 8), fill=(197, 68, 64))
                draw.rectangle((x + 14, y - 8, x + 20, y + chip + 8), fill=(197, 68, 64))
                draw.text((x - 2, y - 26), "DRY/WAIT", fill=(197, 68, 64))
                x += stop_w
            else:
                ay = y + chip // 2
                draw.line((x + 2, ay, x + gap - 4, ay), fill=(90, 98, 100), width=3)
                draw.polygon([(x + gap - 4, ay - 6), (x + gap + 4, ay), (x + gap - 4, ay + 6)], fill=(90, 98, 100))
                x += gap
    draw.text((16, 12), "adopted print order (bottom -> face), plate numbers shown", fill=(62, 68, 67))
    return canvas


def build_wet_plan(job, planes, impression, method, dot_gain, wet):
    """枚举方案、选一套，并准备校样输出/表格/摘要。"""
    layers = impression.layers
    count = len(planes)
    ink_ids = plane_ink_ids(planes, job)
    caps = wet["caps"]
    pairs = wet["pairs"]
    expose = wet["expose"]
    max_dries = wet["maxDries"] if wet["maxDries"] is not None else max(0, count - 1)

    # 允许直接指定顺序/停机点（复作或接口测试）；否则枚举择优。
    forced_order = first_present(job.settings, ("order", "planOrder", "printOrder", "adoptedOrder"))
    forced_stops = wet["stopsInput"]
    layers_small = _zoom_layers(layers)
    color_scores = candidate_color_scores(impression, planes, job.paper, method, layers_small)
    if forced_order is not None:
        order = [integer(item, "版序", 0, count - 1) for item in sequence(forced_order, "版序", count, count)]
        if len(set(order)) != count:
            raise PressError("指定版序须每版出现一次。")
        if forced_stops is not None:
            flags = wetstack.normalise_stops(forced_stops, count)
            metrics = wetstack.simulate_plan(layers, order, flags, ink_ids, caps, expose=expose)
            conflict = wetstack.forbidden_conflicts(layers, order, flags, pairs, ink_ids)
            adopted = {
                "order": tuple(order), "stops": flags, "stopCount": sum(flags),
                "wetPeak": metrics["wetPeak"], "conflictAmount": conflict["amount"],
                "conflictRatio": conflict["ratio"], "overExposeRatio": metrics["overExposeRatio"],
                "colorError": color_scores.get(tuple(order), 0.0),
                "feasible": conflict["amount"] <= wetstack.PAIR_EPS and metrics["overExposeRatio"] <= 0,
                "withinDryBudget": sum(flags) <= max_dries,
            }
            plan = {"adopted": adopted, "goal": wet["goal"], "maxDries": max_dries}
            all_candidates = [adopted]
        else:
            info = wetstack.minimum_stops_for_order(
                layers_small, order, ink_ids=ink_ids, caps=caps, pairs=pairs, expose=expose,
            )
            flags = info["stops"]
            full = wetstack.simulate_plan(layers, order, flags, ink_ids, caps, expose=expose)
            conflict = wetstack.forbidden_conflicts(layers, order, flags, pairs, ink_ids)
            adopted = {
                **info, "wetPeak": full["wetPeak"], "conflictAmount": conflict["amount"],
                "conflictRatio": conflict["ratio"], "overExposeRatio": full["overExposeRatio"],
                "colorError": color_scores.get(tuple(order), 0.0), "withinDryBudget": info["stopCount"] <= max_dries,
            }
            plan = {"adopted": adopted, "goal": wet["goal"], "maxDries": max_dries}
            all_candidates = [adopted]
    else:
        plan = wetstack.plan_wet_stack(
            layers_small, ink_ids=ink_ids, caps=caps, pairs=pairs, expose=expose,
            max_dries=max_dries, color_scores=color_scores, goal=wet["goal"],
        )
        adopted = plan["adopted"]
        # 用全幅结果替换缩略估算的关键指标。
        full = wetstack.simulate_plan(layers, adopted["order"], adopted["stops"], ink_ids, caps, expose=expose)
        conflict = wetstack.forbidden_conflicts(layers, adopted["order"], adopted["stops"], pairs, ink_ids)
        adopted = {
            **adopted, "wetPeak": full["wetPeak"], "conflictAmount": conflict["amount"],
            "conflictRatio": conflict["ratio"], "overExposeRatio": full["overExposeRatio"],
        }
        plan["adopted"] = adopted
        all_candidates = plan["candidates"]
        for index, item in enumerate(all_candidates):
            if item["order"] == adopted["order"] and item["stops"] == adopted["stops"]:
                all_candidates[index] = adopted
                break

    adopted_order = list(adopted["order"])
    adopted_stops = tuple(adopted["stops"])
    if tuple(adopted_order) == tuple(range(count)):
        visual = impression.visual
        adopted_impression = impression
    else:
        adopted_impression = render_order_impression(layers, adopted_order, planes, job.paper, method)
        visual = adopted_impression.visual

    # 全幅湿底图。
    sim = wetstack.simulate_plan(layers, adopted_order, adopted_stops, ink_ids, caps, expose=expose)
    peak_map = np.maximum.reduce(sim["exposed"]) if sim["exposed"] else np.zeros_like(layers[..., 0])
    lift_map = sim["liftTotal"]
    wet_heat = delta_heatmap(peak_map, max(0.5, float(expose or 0.5)), impression.valid)
    lift_heat = delta_heatmap(lift_map, max(0.5, float(max(caps.values()) if caps else 0.5)), impression.valid)
    sequence_image = plan_sequence_panel(planes, adopted_order, adopted_stops)
    graph_image = plan_tradeoff_graph(all_candidates, adopted_order, adopted_stops)

    ink_names = [ink.name for ink in job.inks]
    order_text = " → ".join(planes[p][3].name for p in adopted_order)
    stop_text = describe_stops(adopted_order, adopted_stops, planes)
    table_rows = candidate_rows(plan, all_candidates, planes, adopted)
    frontier_best = {}
    for item in all_candidates:
        key = item["stopCount"]
        if key not in frontier_best or item["colorError"] < frontier_best[key]["colorError"]:
            frontier_best[key] = item
    min_stop = min((item["stopCount"] for item in all_candidates), default=0)
    color_best = min(all_candidates, key=lambda item: item["colorError"], default=adopted)
    summary = {
        "采用版序（底→面）": order_text,
        "停机点": stop_text,
        "停机次数": adopted["stopCount"],
        "方案成色误差": rounded(adopted["colorError"], 4),
        "湿底露出峰值": rounded(adopted["wetPeak"], 3),
        "禁配相碰量": rounded(adopted.get("conflictAmount", 0.0), 5),
        "可排方案": f"{len(plan.get('feasible', [adopted]))}/{len(all_candidates)}",
    }
    warnings_list = []
    if not plan.get("anyFeasible", adopted.get("feasible", True)):
        warnings_list.append(
            f"最多等干 {max_dries} 次内没有完全满足禁配/湿底上限的顺序；已采用违规最少的一套，建议放宽等干次数或调整版序。"
        )
    elif not adopted.get("withinDryBudget", True):
        warnings_list.append("采用方案超过设定的最多等干次数，请注意。")
    tradeoff_note = (
        f"取舍：最少 {min_stop} 次停机即可排（该档最佳成色误差 "
        f"{rounded(frontier_best.get(min_stop, adopted)['colorError'], 4)}）；"
        f"最贴稿的顺序需 {color_best['stopCount']} 次停机（误差 {rounded(color_best['colorError'], 4)}）。"
        f"当前采用 {adopted['stopCount']} 次停机、误差 {rounded(adopted['colorError'], 4)} 的一套。"
    )
    warnings_list.append(tradeoff_note)

    def _plain(item):
        return {
            "order": list(item["order"]), "stops": list(item["stops"]),
            "stopPositions": wetstack.stop_positions(item["stops"]),
            "stopCount": int(item["stopCount"]), "colorError": rounded(item["colorError"], 5),
            "wetPeak": rounded(item.get("wetPeak", 0.0), 4),
            "conflictAmount": rounded(item.get("conflictAmount", 0.0), 6),
            "feasible": bool(item.get("feasible", True)),
            "withinDryBudget": bool(item.get("withinDryBudget", item["stopCount"] <= max_dries)),
        }

    ranked = sorted(all_candidates, key=lambda item: (
        item["stopCount"], item["colorError"], wetstack._order_bias(item["order"]), item["order"]))
    plan_doc = {
        "adopted": _plain(adopted),
        "goal": wet["goal"],
        "maxDries": max_dries,
        "anyFeasible": bool(plan.get("anyFeasible", adopted.get("feasible", True))),
        "adoptedOrder": adopted_order,
        "adoptedStops": list(adopted_stops),
        "stopPositions": wetstack.stop_positions(adopted_stops),
        "frontier": [_plain(item) for item in plan.get("frontier", [])],
        "candidates": [_plain(item) for item in ranked[:200]],
    }
    outputs = [
        photo("wet-sequence", "采用顺序与停机点", sequence_image),
        photo("wet-tradeoff", "停机—成色取舍图", graph_image),
        photo("wet-exposure", "湿底露出峰值", wet_heat),
        photo("wet-lift", "累计带起量", lift_heat),
        csv_output("wet-plans", "顺序停机取舍", table_rows),
        json_output("wet-plan", "湿叠排布方案（机读）", plan_doc),
    ]
    settings_json = {
        "method": method, "gain": dot_gain,
        "offsets": [list(plane[2].offset()) for plane in planes],
        "wet": {
            "order": adopted_order,
            "stops": list(adopted_stops),
            "stopPositions": wetstack.stop_positions(adopted_stops),
            "pairs": [sorted(pair) for pair in pairs],
            "wetExpose": expose, "maxDries": max_dries, "goal": wet["goal"],
            "caps": {str(k): v for k, v in sorted(caps.items())},
        },
    }
    return {
        "visual": visual, "outputs": outputs, "summary": summary, "warnings": warnings_list,
        "table_rows": table_rows, "settings_json": settings_json, "simulation": sim,
    }


def first_present(settings, keys):
    for key in keys:
        if key in settings and settings[key] is not None:
            return settings[key]
    return None


def candidate_rows(plan, candidates, planes, adopted):
    adopted_key = (tuple(adopted["order"]), tuple(adopted["stops"]))
    ordered = sorted(
        candidates,
        key=lambda item: (item["stopCount"], item["colorError"], wetstack._order_bias(item["order"]), item["order"]),
    )
    rows = []
    for item in ordered[:120]:
        order = item["order"]
        stops = tuple(item.get("stops", (False,) * (len(order) - 1)))
        key = (tuple(order), stops)
        stop_desc = "、".join(f"第{p}手后" for p in wetstack.stop_positions(stops)) or "不停机"
        rows.append({
            "采用": "★" if key == adopted_key else "",
            "原版号顺序": "→".join(str(p + 1) for p in order),
            "墨色顺序": "→".join(planes[p][3].name for p in order),
            "停机次数": item["stopCount"],
            "停机点": stop_desc,
            "成色误差": rounded(item["colorError"], 4),
            "湿底峰值": rounded(item.get("wetPeak", 0.0), 3),
            "禁配相碰量": rounded(item.get("conflictAmount", 0.0), 5),
            "可排": "是" if item.get("feasible") and item.get("withinDryBudget", True) else "否",
        })
    return rows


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


# --- 湿叠规划常用名再导出，方便不同调用习惯 ---
plan_wet_stack = wetstack.plan_wet_stack
plan_wet_order = wetstack.plan_wet_order
plan_wet_overprint = wetstack.plan_wet_overprint
plan_overprint = wetstack.plan_overprint
wet_overprint_plan = wetstack.wet_overprint_plan
best_sequence = wetstack.best_sequence
choose_order = wetstack.choose_order
arrange_wet_stack = wetstack.arrange_wet_stack
choose_wet_plan = wetstack.choose_plan
wet_pickup = wetstack.wet_pickup
wet_pickup_scalar = wetstack.wet_pickup_scalar
wet_lift = wetstack.wet_lift
ink_pickup = wetstack.ink_pickup
pickup_amount = wetstack.pickup_amount
minimum_stops_for_order = wetstack.minimum_stops_for_order
simulate_wet_stack = wetstack.simulate_plan
parse_wet_pairs = wetstack.parse_wet_pairs
parse_pickup_caps = wetstack.parse_pickup_caps
resolve_wet_settings = wetstack.resolve_wet_settings
wet_segments = wetstack.wet_segments
normalise_stops = wetstack.normalise_stops
