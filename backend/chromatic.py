from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .artifacts import composite_preview, csv_output, delta_heatmap, json_output, photo, plate, profile_graph
from .models import PressError, Result, choose, flag, format_ratio, integer, number, read_rgb, rounded
from .raster import alpha_unit, luma, plate_from_raster, rgba, to_lab
from .separation import mixed_rgb
from .zones import allowed_mask, component_bounds


@dataclass(frozen=True)
class Transfer:
    fall: float
    under: float
    over: float
    crossover: float
    shadow: float
    highlight: float

    def outputs(self, mass):
        span = max(0.025, self.fall)
        common = np.clip((mass - self.crossover) / span + 0.5, 0, 1)
        dark = mass * common**self.shadow * self.under
        light = mass * (1 - common)**self.highlight * self.over
        return np.clip(light, 0, 1), np.clip(dark, 0, 1)


def transfer_options(settings):
    return Transfer(
        number(settings.get("span", 0.26), "两墨交接幅度", 0.0, 0.98),
        number(settings.get("under", 1.1), "暗端墨量", 0.05, 3),
        number(settings.get("over", 1.15), "亮端墨量", 0.05, 3),
        number(settings.get("edge", 0.51), "两墨交接点", 0.01, 0.99),
        number(settings.get("darkGamma", 1), "暗端出墨曲线", 0.15, 4),
        number(settings.get("lightGamma", 0.8), "亮端出墨曲线", 0.15, 4),
    )


def print_both(job, uses, response, layer_options, method):
    shadow_ink, highlight_ink = uses
    light, dark = layer_options.outputs(response)
    packed = np.stack([dark, light], axis=-1)
    if method == "gamut":
        visual = mixed_rgb(packed, uses, job.paper)
    else:
        empty = np.broadcast_to(job.paper.unit_rgb, dark.shape + (3,))
        visual = composite_preview(empty, [(light, highlight_ink.rgb, highlight_ink.opacity), (dark, shadow_ink.rgb, shadow_ink.opacity)])
    return visual, light, dark


def duo_proof(job):
    settings = job.settings
    if len(job.inks) < 2:
        raise PressError("双色阶调需要工单设置两种或以上专色。")
    light_index = integer(settings.get("pale", 1), "亮调用墨", 0, len(job.inks) - 1)
    dark_index = integer(settings.get("shade", 0), "暗调用墨", 0, len(job.inks) - 1)
    if light_index == dark_index:
        raise PressError("亮部和暗部须选择不同专色。")
    mode = choose(settings.get("mode", "gamut"), {"gamut", "opaque"}, "墨层成色")
    lerp = transfer_options(settings)
    support = allowed_mask(job.first.rgba.shape[:2], job.project["zones"])
    intensity = plate_from_raster(job.first.rgba, "dark") * support
    visual, light, dark = print_both(job, [job.inks[dark_index], job.inks[light_index]], intensity, lerp, mode)
    count = light + dark
    positions = np.linspace(0, 1, 128, dtype=np.float32)
    light_curve, dark_curve = lerp.outputs(positions)
    graph = profile_graph(positions, [light_curve, dark_curve, np.minimum(light_curve + dark_curve, 2)], bounds=(0, 2))
    rows = [
        {"墨端": label, "墨名": ink.name, "等效实地 %": format_ratio(layer.mean()), "最高墨层 %": format_ratio(layer.max())}
        for label, ink, layer in (("亮端", job.inks[light_index], light), ("暗端", job.inks[dark_index], dark))
    ]
    return Result({
        "亮暗墨芯界限": rounded(lerp.crossover, 3), "最高叠墨": rounded(count.max(), 3),
        "同时着墨 px": int(np.sum((light > 1 / 255) & (dark > 1 / 255))),
    }, [
        photo("two-ink", "双色阶调校样", visual, "primary"),
        plate("high", "亮调墨版", light),
        plate("shadow", "暗调墨版", dark),
        photo("chart", "两个墨端的响应", graph),
        csv_output("coverage", "双色墨量", rows),
        json_output("recipe", "两墨阶调参数", {**vars(lerp), "mode": mode, "order": [dark_index, light_index]}),
    ], rows)


def weighted_distances(image, target, light_weight):
    inspect = to_lab(image[..., :3].astype(np.float32) / 255)
    ideal = to_lab(target)
    distance = inspect - ideal
    distance[..., 0] *= light_weight
    return np.sqrt(np.sum(distance**2, axis=-1))


def retain_components(coverage, viable, cutoff, mode, count):
    recognized = (coverage > cutoff) & viable
    if mode == "all" or not recognized.any():
        return coverage
    groups, total = ndimage.label(recognized)
    sizes = np.bincount(groups.ravel(), minlength=total + 1)
    ids = np.argsort(-sizes[1:], kind="stable")[:count] + 1
    pick = np.isin(groups, ids)
    core = viable & ~recognized
    distance, nearest = ndimage.distance_transform_edt(~recognized, return_indices=True)
    retained = pick | (core & (distance < 3.0) & pick[nearest[0], nearest[1]])
    return np.where(retained, coverage, 0)


def color_mask(job):
    settings = job.settings
    color = read_rgb(settings.get("color", "#c25446"), "原稿参照色")
    signal = job.first.rgba
    tolerance = number(settings.get("threshold", 14), "目标色差", 0.25, 100)
    soft = number(settings.get("feather", 6), "色差过渡", 0, 75)
    luminance_weight = number(settings.get("light", 0.64), "亮度分量权重", 0, 3)
    mode = choose(settings.get("components", "all"), {"all", "largest"}, "同色块处理")
    count = integer(settings.get("count", 2), "保留主要色块数", 1, 100)
    invert = flag(settings.get("invert", False), "取目标色之外")
    target = np.array(color, dtype=np.float32) / 255
    distance = weighted_distances(signal, target, luminance_weight)
    if soft:
        proportions = 1 - np.clip((distance - tolerance) / soft, 0, 1)
    else:
        proportions = (distance <= tolerance).astype(np.float32)
    if invert:
        proportions = 1 - proportions
    support = allowed_mask(distance.shape, job.project["zones"])
    cut = proportions * alpha_unit(signal) * support
    new_mask = retain_components(cut, support, 1 / 255, mode, count)
    source_colors = signal[..., :3].astype(np.float32) / 255
    color_only = rgba(source_colors, new_mask)
    rows = component_bounds(new_mask >= 0.15, limit=80)
    summary = {
        "起始目标色": "#" + "".join(f"{channel:02X}" for channel in color),
        "选中像素": int((new_mask > 1 / 255).sum()),
        "等效选色面积 %": format_ratio(new_mask.mean()),
    }
    return Result(summary, [
        photo("selected", "取色后透明图", color_only, "primary"),
        photo("delta", "与选中色的距离", delta_heatmap(distance, max(10, tolerance + soft), support)),
        plate("selection", "可当作墨版使用的选色掩膜", new_mask),
        csv_output("regions", "选中区域", rows),
    ], rows)


def collar_chart(inks, paper, bands):
    combinations = np.linspace(0, 1, bands, dtype=np.float32)
    side = 78
    box = 35
    size = bands * side + box * 2
    canvas = Image.new("RGB", (size, size), tuple(np.rint(paper.unit_rgb * 255).astype(int)))
    pen = ImageDraw.Draw(canvas)
    rows = []
    for i, a in enumerate(combinations):
        for j, b in enumerate(combinations):
            weights = np.array([a, b], dtype=np.float32)
            color = mixed_rgb(weights, inks, paper)
            rgb = tuple(np.rint(color * 255).astype(int))
            left = box + side * j
            top = box + side * i
            white = (244, 242, 236) if float(luma(color)) < 0.5 else (49, 53, 62)
            pen.rectangle((left, top, left + side - 2, top + side - 2), fill=rgb)
            hexcode = "#" + "".join(f"{channel:02X}" for channel in rgb)
            pen.text((left + 7, top + side - 18), hexcode, fill=white)
            rows.append({
                "第一色覆盖 %": format_ratio(a), "第二色覆盖 %": format_ratio(b), "预测颜色": hexcode,
                "总墨层": rounded(a + b, 3),
            })
    for guide, weight in enumerate(combinations):
        left = box + side * guide
        pen.text((left + 8, 16), f"{weight*100:.0f}%", fill=(49, 53, 62))
        pen.text((3, left + side / 2 - 7), f"{weight*100:.0f}%", fill=(49, 53, 62))
    return canvas, rows


def mixing_chart(job):
    settings = job.settings
    if len(job.inks) < 2:
        raise PressError("叠色阶梯需要至少两个印色。")
    ix_a = integer(settings.get("a", 0), "第一色", 0, len(job.inks) - 1)
    ix_b = integer(settings.get("b", 1), "第二色", 0, len(job.inks) - 1)
    if ix_a == ix_b:
        raise PressError("选择两种不同的墨色。")
    bands = integer(settings.get("bands", 6), "两轴阶梯数", 3, 13)
    canvas, rows = collar_chart([job.inks[ix_a], job.inks[ix_b]], job.paper, bands)
    return Result({
        "竖轴": job.inks[ix_a].name, "横轴": job.inks[ix_b].name, "配色数": len(rows),
    }, [
        photo("chart", "双色叠墨阶梯表", canvas, "primary"), csv_output("inks", "各配比预测色", rows)
    ], rows)
