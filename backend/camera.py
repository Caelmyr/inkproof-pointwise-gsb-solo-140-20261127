from itertools import combinations

import numpy as np
from PIL import Image, ImageDraw

from .artifacts import GRID_INK, csv_output, graph_base, json_output, photo
from .models import PressError, Result, format_ratio, integer, number, rounded, sequence, vector
from .separation import extract_swatches, visible_colors

GRID_TOTAL = 10
MULTIPLIER_RANGE = (0.05, 8.0)
STATE_TEXT = {"pending": "待回件", "review": "留待核", "accepted": "已验收", "none": "无合格档"}


def grid_allocations(total=GRID_TOTAL):
    return [
        (red, green, total - red - green)
        for red in range(1, total - 1)
        for green in range(1, total - red)
    ]


def endpoint_grays(colors, multipliers, grids):
    weights = np.asarray(grids, dtype=np.float64) / GRID_TOTAL
    return (np.asarray(colors, dtype=np.float64) * np.asarray(multipliers, dtype=np.float64)) @ weights


def sweep_clearance(start, stop):
    # 灰码差随升温进度线性变化，全程最小绝对差只出现在两端；两端异号时中途归零。
    distance = None
    for a, b in combinations(range(len(start)), 2):
        first = start[a] - start[b]
        second = stop[a] - stop[b]
        if first == 0 or second == 0 or (first < 0) != (second < 0):
            span = 0.0
        else:
            span = min(abs(first), abs(second))
        distance = span if distance is None else min(distance, span)
    return float(distance)


def evaluate_plans(colors, verify, cold, warm, gap):
    plans = []
    for grids in grid_allocations():
        start = endpoint_grays(colors, cold, grids)
        stop = endpoint_grays(colors, warm, grids)
        distance = sweep_clearance(start, stop)
        plans.append({
            "grids": grids,
            "distance": distance,
            "signal": float(min(start[verify], stop[verify])),
            "mid": float((start[verify] + stop[verify]) / 2),
            "start": start,
            "stop": stop,
            "feasible": distance >= gap - 1e-9,
            "dominated": False,
        })
    return plans


def mark_dominated(plans):
    feasible = [plan for plan in plans if plan["feasible"]]
    for plan in feasible:
        plan["dominated"] = any(
            other is not plan
            and other["distance"] >= plan["distance"]
            and other["signal"] >= plan["signal"]
            and (other["distance"] > plan["distance"] or other["signal"] > plan["signal"])
            for other in feasible
        )
    return feasible


def sign_plan(plans):
    feasible = mark_dominated(plans)
    if not feasible:
        return None, max(plans, key=lambda plan: (plan["distance"], plan["signal"]))
    front = [plan for plan in feasible if not plan["dominated"]]
    signed = min(front, key=lambda plan: (-plan["distance"], -plan["signal"], plan["grids"]))
    return signed, None


def sweep_chart(plan, colors, verify, gap, qualified):
    canvas, draw, (left, top, right, bottom) = graph_base(780, 360)
    start, stop = plan["start"], plan["stop"]
    low = float(min(start.min(), stop.min()))
    high = float(max(start.max(), stop.max()))
    pad = max((high - low) * 0.12, 2.0)
    low, high = low - pad, high + pad

    def locate(progress, value):
        x = left + (right - left) * progress
        y = bottom - (bottom - top) * (value - low) / (high - low)
        return x, y

    mid_x = left + (right - left) / 2
    for mark in range(top, bottom, 12):
        draw.line((mid_x, mark, mid_x, min(mark + 6, bottom)), fill=(158, 154, 142))
    for index, rgb in enumerate(colors):
        color = tuple(int(channel) for channel in rgb)
        width = 4 if index == verify else 2
        line = [locate(0, start[index]), locate(1, stop[index])]
        draw.line(line, fill=(255, 255, 255), width=width + 2)
        draw.line(line, fill=color, width=width)
    dark_t = 0 if start[verify] <= stop[verify] else 1
    dark_value = min(start[verify], stop[verify])
    vx, vy = locate(dark_t, dark_value)
    draw.ellipse((vx - 5, vy - 5, vx + 5, vy + 5), fill=(255, 255, 255), outline=(38, 44, 49), width=2)
    mx, my = locate(0.5, plan["mid"])
    draw.ellipse((mx - 4, my - 4, mx + 4, my + 4), fill=(38, 44, 49))
    grids = plan["grids"]
    draw.text((left, top - 15), f"R{grids[0]} G{grids[1]} B{grids[2]}  min-gap {plan['distance']:.2f} / ask {gap:.2f}", fill=(38, 44, 49))
    if not qualified:
        draw.text((right - 88, top - 15), "NOT ISSUED", fill=(168, 60, 50))
    for n in range(6):
        value = high - (high - low) * n / 5
        y = top + round((bottom - top) * n / 5)
        draw.text((5, y - 6), f"{value:.0f}", fill=GRID_INK)
    draw.text((left, bottom + 6), "cold", fill=GRID_INK)
    draw.text((mid_x - 9, bottom + 6), "mid", fill=GRID_INK)
    draw.text((right - 28, bottom + 6), "warm", fill=GRID_INK)
    return canvas


def palette_board(swatches, picked, verify_row):
    cell = 118
    canvas = Image.new("RGB", (cell * len(swatches), 134), (245, 242, 231))
    draw = ImageDraw.Draw(canvas)
    for index, swatch in enumerate(swatches, 1):
        left = (index - 1) * cell
        draw.rectangle((left + 5, 20, left + cell - 5, 102), fill=tuple(swatch.rgb))
        if index in picked:
            draw.rectangle((left + 3, 18, left + cell - 3, 104), outline=(38, 44, 49), width=3)
        draw.text((left + 8, 5), str(index), fill=(33, 49, 49))
        if index == verify_row:
            draw.text((left + cell - 26, 5), "QC", fill=(168, 60, 50))
        draw.text((left + 8, 108), swatch.hex, fill=(33, 49, 49))
    return canvas


def mix_sheet(job):
    settings = job.settings
    count = integer(settings.get("count", 8), "高频色表色样数", 2, 12)
    alpha = number(settings.get("alpha", 0.3), "最低不透明度", 0, 1)
    gap = number(settings.get("gap", 8), "全程最小灰码差", 0, 255)
    tolerance = number(settings.get("tolerance", 6), "验收容差", 0, 255)
    cold = vector(settings.get("cold", [1, 1, 1]), "冷端三路倍率", 3, *MULTIPLIER_RANGE)
    warm = vector(settings.get("warm", [1, 1, 1]), "暖端三路倍率", 3, *MULTIPLIER_RANGE)
    picked = sequence(settings.get("inks", [1, 2, 3]), "选用色表编号", 2, 12)
    verify_row = integer(settings.get("verify", 1), "核机色块编号", 1, 12)

    colors, importance, visible = visible_colors(job.first.rgba, job.project["zones"], alpha)
    swatches = extract_swatches(colors, importance, count, "frequent")
    size = len(swatches)
    rows = [integer(item, "选用色表编号", 1, size) for item in picked]
    if len(set(rows)) != len(rows):
        raise PressError("选用色表编号不能重复。")
    if verify_row not in rows:
        raise PressError("核机色块编号须在所选墨色中。")

    selected = [swatches[row - 1].rgb for row in rows]
    verify = rows.index(verify_row)
    plans = evaluate_plans(selected, verify, cold, warm, gap)
    signed, closest = sign_plan(plans)
    qualified = signed is not None
    shown = signed if qualified else closest

    allocation_rows = [
        {
            "红格": plan["grids"][0],
            "绿格": plan["grids"][1],
            "蓝格": plan["grids"][2],
            "全程最小色距": rounded(plan["distance"], 2),
            "核机最低灰码": rounded(plan["signal"], 2),
            "合格": "是" if plan["feasible"] else "否",
            "被占优": ("是" if plan["dominated"] else "否") if plan["feasible"] else "",
            "签发": "是" if plan is signed else "",
        }
        for plan in plans
    ]
    color_rows = []
    for index, swatch in enumerate(swatches, 1):
        row = {
            "色号": index,
            "墨色": swatch.hex,
            "采样像素": swatch.population,
            "采样占比 %": format_ratio(swatch.population / len(colors)),
            "选用": "是" if index in rows else "",
            "核机色块": "是" if index == verify_row else "",
        }
        if qualified and index in rows:
            place = rows.index(index)
            row["冷端灰码"] = rounded(shown["start"][place], 2)
            row["暖端灰码"] = rounded(shown["stop"][place], 2)
            row["正中灰码"] = rounded((shown["start"][place] + shown["stop"][place]) / 2, 2)
        color_rows.append(row)

    sheet = {
        "format": 1,
        "feasible": qualified,
        "grids": list(signed["grids"]) if qualified else None,
        "inks": [{"row": row, "hex": swatches[row - 1].hex} for row in rows],
        "verifyRow": verify_row,
        "gap": gap,
        "tolerance": tolerance,
        "cold": [rounded(item, 4) for item in cold],
        "warm": [rounded(item, 4) for item in warm],
        "minDistance": rounded(signed["distance"], 3) if qualified else None,
        "verifyMinGray": rounded(signed["signal"], 3) if qualified else None,
        "midExpected": rounded(signed["mid"], 3) if qualified else None,
        "bestDistance": rounded(max(plan["distance"] for plan in plans), 3),
        "tableSize": size,
    }
    frontier = [
        {"grids": list(plan["grids"]), "minDistance": rounded(plan["distance"], 3), "verifyMinGray": rounded(plan["signal"], 3)}
        for plan in plans
        if plan["feasible"] and not plan["dominated"]
    ]
    outputs = [
        photo("sweep", "升温全程灰码轨迹", sweep_chart(shown, selected, verify, gap, qualified), "primary"),
        photo("palette", "高频原色表与选用", palette_board(swatches, rows, verify_row)),
        csv_output("grids", "格数方案比较", allocation_rows),
        csv_output("colors", "高频色表灰码", color_rows),
        json_output("sheet", "混色设定单", {**sheet, "frontier": frontier}),
    ]
    warnings = []
    if visible != len(colors):
        warnings.append(f"采样区共有 {visible:,} 像素，均匀抽取 {len(colors):,} 像素取色。")
    if qualified:
        summary = {
            "状态": STATE_TEXT["pending"],
            "三路格数 红/绿/蓝": " / ".join(str(n) for n in signed["grids"]),
            "全程最小色距": rounded(signed["distance"], 2),
            "核机色块最低灰码": rounded(signed["signal"], 2),
            "正中档预计灰码": rounded(signed["mid"], 2),
            "验收容差": rounded(tolerance, 2),
            "高频色表": size,
        }
    else:
        summary = {
            "状态": STATE_TEXT["none"],
            "要求最小色距": rounded(gap, 2),
            "可达最大色距": rounded(closest["distance"], 2),
            "高频色表": size,
        }
        warnings.append(
            f"全部 {len(plans)} 组格数方案在升温全程的最小色距最高 {rounded(closest['distance'], 2)} 灰码，"
            f"低于要求的 {rounded(gap, 2)}。未签发设定单：可降低最小灰码差、调整冷暖两端倍率或改选墨色。"
        )
    return Result(summary, outputs, color_rows, warnings, sheet=sheet)


def dominant_gray(rgba, alpha_minimum):
    colors, importance, _ = visible_colors(rgba, (), alpha_minimum)
    top = extract_swatches(colors, importance, 1, "frequent")[0]
    return int(round(sum(top.rgb) / 3)), top.hex


def confirm_sheet(store, run_id, asset_id):
    run = store.get_run(run_id)
    sheet = run.get("mixSheet")
    if sheet is None:
        raise PressError("这张留样不是相机混色设定单。", 409)
    if not sheet.get("feasible"):
        raise PressError("本单无合格档，不能验收。", 409)
    if not isinstance(asset_id, str) or not asset_id:
        raise PressError("请选择实际回件图。")
    asset = store.get_asset(asset_id, project_id=run["projectId"])
    alpha = number(run["settings"].get("alpha", 0.3), "最低不透明度", 0, 1)
    measured, _ = dominant_gray(store.load_array(asset), alpha)
    expected = float(sheet["midExpected"])
    tolerance = float(sheet["tolerance"])
    difference = measured - expected
    state = "accepted" if abs(difference) <= tolerance + 1e-9 else "review"
    return store.record_mix_verdict(run_id, asset.id, measured, difference, state, STATE_TEXT[state])
