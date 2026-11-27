"""双刀序拼版工具：两种小票混排、断头切刀序与像素级出片预检。

输入两张原稿（票种 1、票种 2），按各自成品毫米尺寸、份数与能否转向，调用
``guillotine`` 排出一套可按刀序用直刀分开的版面，并在指定输出 DPI 下逐刀核对
像素刀线。任何一刀在像素舍入后切进保护区，都不会交出可裁版本，只给标注图与
刀序表，并点名是哪一刀、建议的最小安全 DPI。
"""

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .artifacts import csv_output, json_output, photo, write_package, Output
from .guillotine import (
    GuillotinePacker,
    Leaf,
    TicketKind,
    _subtree_size,
    materialize,
    qmm,
    round_half_up,
    run_preflight,
)
from .models import PressError, Result, flag, integer, number, choose
from .raster import image_size, pil_bytes, resize_pil_rgba, to_pil

PROTECT_OUTLINE = (180, 52, 44)
KNIFE_OK = (46, 110, 80)
KNIFE_BAD = (196, 58, 48)


@dataclass(frozen=True)
class SheetSpec:
    width: float
    height: float
    margin_x: float
    margin_y: float
    gap_x: float
    gap_y: float

    @property
    def safe_width(self):
        return self.width - 2 * self.margin_x

    @property
    def safe_height(self):
        return self.height - 2 * self.margin_y


def read_sheet(settings):
    width = number(settings.get("width", 210), "纸宽 mm", 25, 900)
    height = number(settings.get("height", 297), "纸高 mm", 25, 900)
    margin_x = number(settings.get("marginX", 8), "左右留边 mm", 0, width / 2 - 0.5)
    margin_y = number(settings.get("marginY", 8), "上下留边 mm", 0, height / 2 - 0.5)
    # 刀缝必须为正：零宽通道里刀刃只能贴着保护区边界走，没有避让余量。
    gap_x = number(settings.get("gapX", 3), "横向刀缝 mm", 0.2, 100)
    gap_y = number(settings.get("gapY", 3), "纵向刀缝 mm", 0.2, 100)
    return SheetSpec(width, height, margin_x, margin_y, gap_x, gap_y)


def read_ticket(settings, prefix, index):
    width = number(settings.get(f"{prefix}Width"), f"票种 {index} 成品宽 mm", 5, 800)
    height = number(settings.get(f"{prefix}Height"), f"票种 {index} 成品高 mm", 5, 800)
    copies = integer(settings.get(f"{prefix}Copies"), f"票种 {index} 需求份数", 1, 1200)
    turnable = flag(settings.get(f"{prefix}Turnable", False), f"票种 {index} 允许转向")
    return TicketKind(index - 1, f"票种 {index}", width, height, turnable), copies


def build_plan(kinds, demands, sheet):
    types = [o for kind in kinds for o in kind.orientations()]
    packer = GuillotinePacker(types, tuple(demands), sheet.gap_x, sheet.gap_y)
    tree = packer.solve(sheet.safe_width, sheet.safe_height)
    tickets, cuts = materialize(tree, types, sheet.safe_width, sheet.safe_height, sheet.gap_x, sheet.gap_y)
    root_w, root_h = _subtree_size(tree, types, sheet.gap_x, sheet.gap_y)
    orientation_used = [0] * len(types)

    def tally(node):
        if isinstance(node, Leaf):
            if node.ot is not None:
                orientation_used[node.ot] += 1
            return
        tally(node.first)
        tally(node.second)

    tally(tree)
    kind_used = [0, 0]
    turned = 0
    for ot_index, amount in enumerate(orientation_used):
        kind_used[types[ot_index].kind] += amount
        if types[ot_index].turned:
            turned += amount
    deficits = tuple(demands[k] - kind_used[k] for k in range(2))
    return {
        "tree": tree, "types": types, "tickets": tickets, "cuts": cuts,
        "kind_used": tuple(kind_used), "turned": turned, "deficits": deficits,
        "root_w": root_w, "root_h": root_h, "nodes": packer.nodes,
        "deficit_detail": packer.best_deficits,
    }


def _piece_image(source, oriented, width_px, height_px):
    image = to_pil(source.rgba)
    if oriented:
        image = image.transpose(Image.Transpose.ROTATE_90)
    return resize_pil_rgba(image, (max(1, width_px), max(1, height_px)))


def render_sheet(plan, job, sheet, dpi):
    """按实际 DPI 把版面画成像素图，成品毫米尺寸由像素边界反算保持。"""
    scale = dpi / 25.4
    canvas_w = max(1, round_half_up(sheet.width * scale))
    canvas_h = max(1, round_half_up(sheet.height * scale))
    image_size(canvas_w, canvas_h, work=False)
    paper = tuple(int(v) for v in np.rint(job.paper.unit_rgb * 255)) + (255,)
    canvas = Image.new("RGBA", (canvas_w, canvas_h), paper)
    sources = job.inputs
    piece_cache = {}
    for ticket in plan["tickets"]:
        left = sheet.margin_x + ticket.x
        top = sheet.margin_y + ticket.y
        px_l = round_half_up(left * scale)
        px_t = round_half_up(top * scale)
        px_r = round_half_up((left + ticket.width) * scale)
        px_b = round_half_up((top + ticket.height) * scale)
        key = (ticket.kind, ticket.turned, px_r - px_l, px_b - px_t)
        if key not in piece_cache:
            piece_cache[key] = _piece_image(sources[ticket.kind], ticket.turned, px_r - px_l, px_b - px_t)
        canvas.alpha_composite(piece_cache[key], (px_l, px_t))
    return canvas, scale


def draw_cut_overlay(canvas, plan, sheet, preflight, scale, *, blocked):
    """在像素图上画保护区轮廓与刀线；坏刀用红色点名，好刀用绿色。"""
    marked = canvas.convert("RGBA")
    draw = ImageDraw.Draw(marked)
    margin_px_x = round_half_up(sheet.margin_x * scale)
    margin_px_y = round_half_up(sheet.margin_y * scale)
    for item in preflight.pixel_tickets:
        t = item.ticket
        rect = (
            margin_px_x + item.px_left, margin_px_y + item.px_top,
            margin_px_x + item.px_right - 1, margin_px_y + item.px_bottom - 1,
        )
        draw.rectangle(rect, outline=PROTECT_OUTLINE, width=1)
    for check in preflight.checks:
        cut = check.cut
        px = round_half_up(cut.position_mm * scale)
        x0 = margin_px_x + round_half_up(cut.piece_left * scale)
        y0 = margin_px_y + round_half_up(cut.piece_top * scale)
        x1 = margin_px_x + round_half_up(cut.piece_right * scale)
        y1 = margin_px_y + round_half_up(cut.piece_bottom * scale)
        color = KNIFE_BAD if not check.safe else KNIFE_OK
        if cut.direction == "V":
            draw.line((margin_px_x + px, y0, margin_px_x + px, y1), fill=color, width=1)
        else:
            draw.line((x0, margin_px_y + px, x1, margin_px_y + px), fill=color, width=1)
        if not check.safe:
            label = f"#{cut.order}"
            tx = margin_px_x + px + 2 if cut.direction == "V" else x0 + 2
            ty = y0 + 2 if cut.direction == "V" else margin_px_y + px + 2
            draw.text((min(tx, marked.width - 14), min(ty, marked.height - 12)), label, fill=KNIFE_BAD)
    if blocked:
        banner = "刀线入保护区 · 本图仅标注，不可作为可裁版本"
        bar_h = 22 if marked.width >= 300 else 12
        draw.rectangle((0, 0, marked.width, bar_h), fill=(196, 58, 48, 230))
        if marked.width >= 300:
            draw.text((6, 5), banner, fill=(255, 255, 255, 255))
    return marked


def ticket_rows(plan, sheet):
    rows = []
    for ticket in plan["tickets"]:
        rows.append({
            "印位": ticket.index,
            "票种": ticket.kind + 1,
            "左 mm": qmm(sheet.margin_x + ticket.x),
            "上 mm": qmm(sheet.margin_y + ticket.y),
            "成品宽 mm": qmm(ticket.width),
            "成品高 mm": qmm(ticket.height),
            "转向": "是" if ticket.turned else "否",
        })
    return rows


def cut_rows(plan, sheet, preflight):
    rows = []
    for check in preflight.checks:
        cut = check.cut
        rows.append({
            "刀序": cut.order,
            "刀向": "竖切" if cut.direction == "V" else "横切",
            "刀位 mm": qmm(cut.position_mm),
            "像素刀位 px": check.px_position,
            "纸域 左 mm": qmm(sheet.margin_x + cut.piece_left),
            "纸域 上 mm": qmm(sheet.margin_y + cut.piece_top),
            "纸域 右 mm": qmm(sheet.margin_x + cut.piece_right),
            "纸域 下 mm": qmm(sheet.margin_y + cut.piece_bottom),
            "像素核验": "安全" if check.safe else "切入保护区",
            "压到成品号": ",".join(map(str, check.violations)) if check.violations else "",
            "该刀最小安全 DPI": check.safe_dpi if check.safe_dpi is not None else "2400 内无解",
        })
    return rows


def pixel_rows(preflight, sheet):
    rows = []
    for item in preflight.pixel_tickets:
        t = item.ticket
        rows.append({
            "印位": t.index,
            "票种": t.kind + 1,
            "像素左": item.px_left, "像素上": item.px_top,
            "像素右": item.px_right, "像素下": item.px_bottom,
            "实际宽 mm": round(item.actual_w_mm, 4),
            "实际高 mm": round(item.actual_h_mm, 4),
            "成品尺寸偏差超 0.5%": "是" if item.size_error else "否",
        })
    return rows


def to_black_white(canvas, threshold=0.5):
    """把拼版位图按亮度门槛转成一位深黑白出片（白为纸底、黑为着墨）。"""
    gray = canvas.convert("L")
    arr = np.asarray(gray, dtype=np.float32) / 255.0
    bitmap = (arr < threshold).astype(np.uint8) * 255
    return Image.fromarray(bitmap).convert("1", dither=Image.Dither.NONE)


def mixed_imposition(job):
    if len(job.inputs) != 2:
        raise PressError("双刀序拼版须选两张原稿，分别对应票种 1 和票种 2。")
    settings = job.settings
    sheet = read_sheet(settings)
    kind1, demand1 = read_ticket(settings, "t1", 1)
    kind2, demand2 = read_ticket(settings, "t2", 2)
    dpi = number(settings.get("dpi", 300), "输出 DPI", 36, 2400)
    mirror = choose(settings.get("mirror", "none"), {"none", "mirror", "flip", "rotate180"}, "片向镜像")
    plan = build_plan([kind1, kind2], [demand1, demand2], sheet)
    preflight = run_preflight(
        plan["cuts"], plan["tickets"], sheet.safe_width, sheet.safe_height, dpi,
    )
    blocked = not preflight.passed
    canvas, scale = render_sheet(plan, job, sheet, dpi)
    if mirror == "mirror":
        canvas = canvas.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    elif mirror == "flip":
        canvas = canvas.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    elif mirror == "rotate180":
        canvas = canvas.transpose(Image.Transpose.ROTATE_180)
    overlay = draw_cut_overlay(canvas, plan, sheet, preflight, scale, blocked=blocked)

    t_rows = ticket_rows(plan, sheet)
    c_rows = cut_rows(plan, sheet, preflight)
    p_rows = pixel_rows(preflight, sheet)
    warnings = []
    if plan["deficits"] != (0, 0):
        warnings.append(
            f"本张纸只能排下票种1 {plan['kind_used'][0]} 张、票种2 {plan['kind_used'][1]} 张；"
            f"缺额分别为 {plan['deficits'][0]}、{plan['deficits'][1]} 张，需再加印张。"
        )
    if blocked:
        if preflight.recommended_dpi is None:
            advice = "2400 DPI 内仍无法让刀线避开保护区，请加宽刀缝后重排。"
        else:
            advice = f"建议全版改用不低于 {preflight.recommended_dpi} DPI 后重新出片。"
        warnings.append(
            "第 " + "、".join(map(str, preflight.bad_cut_orders)) +
            " 刀在 " + str(dpi) + " DPI 下被舍入挤进保护区，未提供可裁版本；" + advice
        )
    size_bad = [item.ticket.index for item in preflight.pixel_tickets if item.size_error]
    if size_bad:
        warnings.append("印位 " + "、".join(map(str, size_bad)) + " 的像素成品尺寸偏差超过 0.5%，请提高 DPI。")

    summary = {
        "排下总片数": sum(plan["kind_used"]),
        "票种1 片数": plan["kind_used"][0],
        "票种2 片数": plan["kind_used"][1],
        "转向片数": plan["turned"],
        "刀数": len(plan["cuts"]),
        "输出 DPI": dpi,
        "像素尺寸 px": f"{preflight.canvas_w_px} × {preflight.canvas_h_px}",
        "刀线预检": "全部安全" if not blocked else "有刀切入保护区",
        "建议最小 DPI": preflight.recommended_dpi if preflight.recommended_dpi is not None else "2400 内无解",
    }
    spec = {
        "sheet": vars(sheet), "dpi": dpi, "mirror": mirror,
        "tickets": [{"kind": k.kind, "width": k.width, "height": k.height,
                     "turnable": k.turnable, "demand": d}
                    for k, d in ((kind1, demand1), (kind2, demand2))],
        "kindUsed": plan["kind_used"], "turned": plan["turned"],
        "deficits": plan["deficits"], "blocked": blocked,
        "badCutOrders": preflight.bad_cut_orders,
        "recommendedDpi": preflight.recommended_dpi,
        "searchNodes": plan["nodes"],
    }
    outputs = [
        photo("layout", "刀序拼版标注图" + ("（禁裁）" if blocked else ""), overlay, "primary"),
        csv_output("tickets", "印位毫米坐标", t_rows),
        csv_output("cuts", "刀序与像素核验", c_rows),
        csv_output("pixels", "成品像素尺寸复核", p_rows),
        json_output("plan-spec", "拼版与预检设置", spec),
    ]
    # 只有全部刀线安全、成品尺寸达标时，才交出可裁的出片位图与交接包。
    if not blocked and not size_bad:
        binary_image = to_black_white(canvas)
        binary = pil_bytes(binary_image, dpi=(dpi, dpi))
        outputs.append(Output(
            "film", "可裁黑白一位深出片 PNG", "image/png", binary, "detail",
            binary_image.width, binary_image.height,
        ))
        package = write_package([
            ("sheet-onebit.png", binary),
            ("sheet-color.png", pil_bytes(canvas, dpi=(dpi, dpi))),
            ("plan-spec.json", json_output("plan-spec", "", spec).content),
            ("cuts.csv", csv_output("cuts", "", c_rows).content),
            ("tickets.csv", csv_output("tickets", "", t_rows).content),
        ])
        outputs.append(Output("package", "刀序拼版交接 ZIP", "application/zip", package, "package"))
    return Result(summary, outputs, t_rows + c_rows, warnings)
