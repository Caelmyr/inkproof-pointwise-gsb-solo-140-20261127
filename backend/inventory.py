from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .artifacts import composite_preview, csv_output, delta_heatmap, json_output, photo, plate, tile_panels
from .models import PressError, Result, choose, format_ratio, integer, number, rounded
from .press import PLATE_KINDS, plane_options, render_impression
from .raster import normalize_shape, plate_from_raster, tint_coverage
from .zones import allowed_mask, component_bounds


def physical_volume(coats, areas, deposit, waste, copies):
    volume = coats * areas * deposit * copies / 1000
    return volume, volume * (1 + waste)


def supply_plan(job):
    settings = job.settings
    count = integer(settings.get("copies", 50), "本次印量", 1, 100_000)
    margin = number(settings.get("waste", 0.12), "准备损耗", 0, 0.95)
    ml_m2 = number(settings.get("supply", 13.8), "实地上墨毫升/平方米", 0.03, 300)
    paper_width = number(settings.get("width", job.paper.width_mm), "墨版可印宽 mm", 1, 1500)
    paper_height = number(settings.get("height", job.paper.height_mm), "墨版可印高 mm", 1, 1500)
    physical_area = paper_width * paper_height / 1_000_000
    threshold = number(settings.get("floor", 0.001), "低墨量忽略下限", 0, 0.2)
    use = plane_options(job)
    gain = number(settings.get("gain", job.paper.dot_gain), "斑点增益", -0.35, 0.5)
    press = render_impression(use, job.paper, "opaque", dot_gain=gain)
    mask = allowed_mask(press.valid.shape, job.project["zones"])
    stack = np.where(mask[..., None], press.layers, 0)
    stack = np.where(stack < threshold, 0, stack)
    unit = 0
    need = 0
    rows = []
    for index, (_, _, _, ink) in enumerate(use):
        layer = stack[..., index]
        coverage = float(layer.mean())
        usage, total = physical_volume(coverage, physical_area, ml_m2 * 1000 * ink.cost, margin, count)
        unit += usage
        need += total
        rows.append({
            "墨序": index + 1,
            "墨名": ink.name,
            "实际涂布面积 cm²": rounded(physical_area * 10_000 * coverage, 3),
            "每张估算 ml": rounded(usage / count, 4),
            "整批实耗 ml": rounded(usage, 3),
            "备料 ml": rounded(total, 3),
        })
    heat = np.sum(stack * np.array([info[3].cost for info in use]), axis=-1)
    warnings = ["估计按覆盖分数与墨系数积分。丝网残墨、批间清洗及实际吸收需自行计入准备损耗。"]
    return Result({
        "印次": count, "估算耗墨 ml": rounded(unit), "含损耗备料 ml": rounded(need),
        "图样面积 cm²": rounded(physical_area * 10_000),
    }, [
        photo("loads", "用墨集中图", delta_heatmap(heat, max(1, job.paper.ink_limit), mask), "primary"),
        csv_output("consumption", "墨层备料表", rows),
        json_output("batch", "估算输入", {"copies": count, "preparedWaste": margin, "depositMlPerM2": ml_m2, "printSizeMm": [paper_width, paper_height], "paper": job.paper.public()}),
    ], rows, warnings)


def portrait_overlap(a, b, threshold):
    ma = a >= threshold
    mb = b >= threshold
    intersects = ma & mb
    union = ma | mb
    return int(ma.sum()), int(mb.sum()), intersects, union


def draw_matrix(records, amount, threshold):
    size = 62
    padding = 40
    canvas = Image.new("RGB", (size * amount + padding * 2, size * amount + padding * 2), (245, 241, 233))
    draw = ImageDraw.Draw(canvas)
    color = np.array((223, 237, 232), dtype=float)
    accent = np.array((55, 120, 110), dtype=float)
    for index in range(amount):
        offset = padding + size * index
        draw.text((offset + 20, padding - 20), str(index + 1), fill=(36, 45, 45))
        draw.text((padding - 22, offset + 22), str(index + 1), fill=(36, 45, 45))
    for index_a in range(amount):
        for index_b in range(amount):
            top = padding + size * index_a
            left = padding + size * index_b
            key = tuple(sorted((index_a, index_b)))
            strength = records.get(key, 0)
            filled = tuple((color + (accent - color) * min(strength, 1)).astype(int))
            draw.rectangle((left + 1, top + 1, left + size - 2, top + size - 2), fill=filled, outline=(226, 225, 216))
            label = "—" if index_a == index_b else f"{strength * 100:.0f}%"
            draw.text((left + 12, top + 23), label, fill=(255, 255, 255) if strength > 0.70 else (36, 45, 45))
    draw.text((7, canvas.height - 19), f"threshold {threshold:.2f}", fill=(36, 45, 45))
    return canvas


def overlap_report(job):
    settings = job.settings
    floor = number(settings.get("threshold", 0.3), "参与叠墨的墨层下限", 0.01, 1)
    use = plane_options(job)
    press = render_impression(use, job.paper, "opaque", dot_gain=0)
    mask = allowed_mask(press.valid.shape, job.project["zones"])
    layers = press.layers * mask[..., None]
    summary = {}
    rows = []
    outputs = []
    per_pixel = (layers >= floor).sum(axis=-1)
    for a, b in combinations(range(layers.shape[-1]), 2):
        ca, cb, common, union = portrait_overlap(layers[..., a], layers[..., b], floor)
        both = int(common.sum())
        amount = int(union.sum())
        proportion = both / amount if amount else 0
        summary[(a, b)] = proportion
        rows.append({
            "两张墨版": f"{a + 1} / {b + 1}",
            "第一版有效 px": ca,
            "第二版有效 px": cb,
            "重叠 px": both,
            "相对并集 %": format_ratio(proportion),
            "仅第一版 px": ca - both,
            "仅第二版 px": cb - both,
        })
        if both:
            outputs.append(plate(f"pair-{a+1}-{b+1}", f"第 {a+1} 与 {b+1} 版重叠墨层", common))
    outputs.insert(0, photo("pairs", "墨版重叠矩阵", draw_matrix(summary, layers.shape[-1], floor), "primary"))
    outputs += [
        photo("counts", "每个位置参与墨版数", delta_heatmap(per_pixel, layers.shape[-1], mask)),
        csv_output("overlaps", "两两叠合表", rows),
    ]
    return Result({
        "版数": layers.shape[-1], "叠合范围 px": int((per_pixel >= 2).sum()),
        "最高版数": int(per_pixel.max()), "最重叠比例 %": format_ratio(max(summary.values(), default=0)),
    }, outputs, rows)


def edge_risk(mask, short, long):
    padded = np.pad(mask, 1, constant_values=False)
    inner_distance = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
    too_fine = mask & (inner_distance <= short)
    if long <= short:
        return too_fine
    dependable = mask & (inner_distance >= long)
    if not dependable.any():
        return too_fine
    nearest = ndimage.distance_transform_edt(~dependable)
    long_range = long * 1.25
    return too_fine & (nearest > long_range)


def film_limits(job):
    settings = job.settings
    kind = choose(settings.get("inkFrom", "dark"), PLATE_KINDS, "色版覆盖取法")
    threshold = number(settings.get("threshold", 0.5), "读作实地门槛", 0.01, 1)
    widths = settings.get("lineWidths", [1.0, 2.5])
    from .models import vector
    small, big = vector(widths, "细线和实地宽", 2, 0.25, 100)
    if big < small:
        raise PressError("实地区参考直径须大于细线界限。")

    from . import routes
    ink_pair_value, white_pair_value = routes.resolve_pairs(settings)
    has_pairs = ink_pair_value is not None or white_pair_value is not None
    ink_min_width = number(routes.first_setting(settings, routes.INK_WIDTH_ALIASES, 2.0),
                            "墨桥最小宽 px", 0.25, 400)
    white_min_width = number(routes.first_setting(settings, routes.WHITE_WIDTH_ALIASES, 2.0),
                             "白槽最小宽 px", 0.25, 400)
    pair_snap = int(settings.get("snap", 4))

    height, width = job.first.rgba.shape[:2]
    permitted = allowed_mask((height, width), job.project["zones"])
    combined = []
    rows = []
    previews = []
    pair_panels = []
    pair_rows = []
    pair_warnings = []
    first_checks = []
    for i, image_input in enumerate(job.inputs, 1):
        rest = normalize_shape(image_input.rgba, width, height, "equal")
        sampled = plate_from_raster(rest, kind)
        raw_mask = sampled >= threshold
        mask = raw_mask & permitted
        # 白槽只认“不透明的白底”，版外透明处不能算作可通的白槽。
        from .raster import alpha_unit
        opaque = alpha_unit(rest) >= 0.5
        fine = edge_risk(mask, small / 2, big / 2)
        combined.append(fine)
        affected = int(fine.sum())
        rows.append({
            "版序": i, "墨版": image_input.label, "过细像素": affected,
            "通用实地像素": int(mask.sum()), "过细区数": len(component_bounds(fine, limit=120)),
        })
        tinted = tint_coverage(sampled, job.inks[(i - 1) % len(job.inks)].unit_rgb, job.paper.unit_rgb)
        previews.append(("", composite_preview(tinted, [(fine, (221, 86, 57), 0.8)])))

        if has_pairs:
            white_material = (~raw_mask) & permitted & opaque
            checks = []
            if ink_pair_value is not None:
                check = routes.analyze_width_pair(
                    mask, ink_pair_value, ink_min_width, snap=pair_snap, label=f"第{i}版墨桥")
                check["net"] = "ink"
                checks.append((check, (31, 95, 214)))
            if white_pair_value is not None:
                check = routes.analyze_width_pair(
                    white_material, white_pair_value, white_min_width, snap=pair_snap, label=f"第{i}版白槽")
                check["net"] = "white"
                checks.append((check, (224, 138, 24)))
            if i == 1:
                first_checks = [check for check, _ in checks]
            overlay = routes.render_width_overlay(tinted, checks)
            pair_panels.append((f"第 {i} 版", overlay))
            for check, _ in checks:
                failed = not check["widthConnected"]
                if failed and check.get("bottleneck"):
                    block_xy = f"x={check['bottleneck'][0]},y={check['bottleneck'][1]}"
                elif failed and check.get("breakPoint"):
                    block_xy = f"x={check['breakPoint'][0]},y={check['breakPoint'][1]}"
                else:
                    block_xy = ""
                pair_rows.append({
                    "版序": i,
                    "线路": check["label"],
                    "结论": check["verdict"],
                    "灰图四向相连": "是" if check["rawConnected"] else "否",
                    "够最小宽连通": "是" if check["widthConnected"] else "否",
                    "要求最小宽px": check["minWidth"],
                    "临界折算宽px": check.get("criticalWidth"),
                    "实测最窄断面px": check.get("bottleneckWidth"),
                    "卡断位置": block_xy,
                })
                if not check["widthConnected"]:
                    pair_warnings.append(f"第{i}版 {check['label']}：{check['reason']}")

    any_fine = np.logical_or.reduce(combined)
    all_rows = rows + pair_rows
    outputs = [
        photo("films", "细端校样合集", tile_panels(previews, columns=min(3, len(previews))),
              "detail" if has_pairs and pair_panels else "primary"),
        plate("limit", "任一印版的过细区", any_fine),
        csv_output("preflight", "各版细端与通路检查", all_rows),
    ]
    summary = {
        "墨版数": len(job.inputs), "建议复核像素": int(any_fine.sum()),
        "至少一处风险的版": sum(bool(entry.any()) for entry in combined),
    }
    if has_pairs:
        pair_image = tile_panels(pair_panels, columns=min(2, len(pair_panels)))
        outputs.insert(0, photo("pair-routes", "墨桥白槽最小宽通路复核", pair_image, "primary"))
        outputs.append(json_output("pair-check", "端点通路复核数据", [
            {k: v for k, v in check.items() if k != "widestPath"} for check in first_checks
        ]))
        for check in first_checks:
            short_name = "墨桥" if "墨桥" in check["label"] else "白槽"
            summary[f"{short_name}端点通路"] = check["verdict"]
        blocked = [c for c in first_checks if not c["widthConnected"]]
        if blocked:
            summary["放行结论"] = "不予放行：" + "；".join(
                f"{('墨桥' if '墨桥' in c['label'] else '白槽')}{c['verdict']}" for c in blocked)
        elif len(first_checks) == 2:
            summary["放行结论"] = "两对端点都有够宽的四向通路，可放行。"
        else:
            summary["放行结论"] = "所给端点都有够宽的四向通路，可放行。"
    return Result(summary, outputs, all_rows, pair_warnings)
