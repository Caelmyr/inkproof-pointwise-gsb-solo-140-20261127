from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .artifacts import composite_preview, csv_output, delta_heatmap, photo, plate
from .models import PressError, Result, choose, format_ratio, integer, number, rounded
from .press import PLATE_KINDS
from .raster import alpha_unit, flat_rgb, normalize_shape, plate_from_raster, tint_coverage
from .zones import allowed_mask, component_bounds, selected_mask


@dataclass(frozen=True)
class TransferSettings:
    plate_origin: str
    scan_origin: str
    expected: float
    recorded: float
    max_clear: float
    min_ink: float
    minimum_component: int
    fit: str


def transfer_limits(settings):
    return TransferSettings(
        choose(settings.get("inkFrom", "dark"), PLATE_KINDS, "底片取法"),
        choose(settings.get("scanFrom", "dark"), PLATE_KINDS, "实印取法"),
        number(settings.get("threshold", 0.50), "底片墨层边界", 0.01, 0.99),
        number(settings.get("observation", 0.55), "实印墨层边界", 0.01, 0.99),
        number(settings.get("maxClear", 0.08), "可留纸面墨密", 0, 1),
        number(settings.get("minInk", 0.80), "实地目标墨密", 0, 1),
        integer(settings.get("minArea", 4), "最小报告像素", 1, 5000),
        choose(settings.get("fit", "equal"), {"equal", "fit", "stretch", "crop"}, "两张材料的尺寸"),
    )


def keep_defects(detection, minimum):
    label, count = ndimage.label(detection)
    area = np.bincount(label.ravel(), minlength=count + 1)
    use = area >= minimum
    use[0] = False
    return use[label], int(use.sum())


def paired_coverage(job, config):
    first, reproduction = job.inputs
    source = first.rgba
    observed = normalize_shape(reproduction.rgba, first.width, first.height, config.fit)
    a = plate_from_raster(source, config.plate_origin)
    b = plate_from_raster(observed, config.scan_origin)
    use = allowed_mask(a.shape, job.project["zones"])
    area = (alpha_unit(observed) > 1 / 255) & (alpha_unit(source) > 1 / 255) & use
    uncertain = use & ~area
    if not area.any():
        raise PressError("底片与实印稿没有共同可测面积。")
    return a, b, observed, area, uncertain


def classify_transfer(plate_map, observed, scope, cfg):
    target = plate_map >= cfg.expected
    actual = observed >= cfg.recorded
    lost, lost_count = keep_defects(target & ~actual & scope, cfg.minimum_component)
    spilled, spilled_count = keep_defects(~target & actual & scope, cfg.minimum_component)
    with_ink = target & actual & scope
    paper = ~target & ~actual & scope
    return (
        ("脱墨", lost, lost_count, (224, 73, 47)),
        ("溢墨", spilled, spilled_count, (137, 70, 194)),
        ("墨量偏弱", with_ink & (observed < cfg.min_ink), None, (227, 154, 57)),
        ("纸底偏污", paper & (observed > cfg.max_clear), None, (38, 152, 153)),
    )


def transfer_regions(problem, observed):
    rows = []
    for category, affected, _, _ in problem:
        for rec in component_bounds(affected, limit=55):
            bounding = np.s_[rec["top"]:rec["bottom"] + 1, rec["left"]:rec["right"] + 1]
            relevant = observed[bounding][affected[bounding]]
            rows.append({"现象": category, **rec, "墨密中位": rounded(np.median(relevant), 4)})
    return rows


def inspect_transfer(job):
    config = transfer_limits(job.settings)
    if config.min_ink < config.recorded:
        raise PressError("实地目标墨密须不低于实印墨层边界。")
    if config.max_clear > config.recorded:
        raise PressError("留纸面墨密须不高于实印墨层边界。")
    design, capture, sampled, scope, missing = paired_coverage(job, config)
    groups = classify_transfer(design, capture, scope, config)
    diagram = flat_rgb(sampled, job.paper.unit_rgb)
    annotated = composite_preview(diagram, [(field, color, 0.84) for _, field, _, color in groups] + [(missing, (131, 134, 143), 0.72)])
    rows = transfer_regions(groups, capture)
    labels = [
        {
            "现象": description,
            "区域数": count if count is not None else len(component_bounds(area, limit=200)),
            "有效画幅占比 %": format_ratio(area.sum() / scope.sum()),
            "像素": int(area.sum()),
        }
        for description, area, count, _ in groups
    ]
    outputs = [
        photo("transfer", "底片和实印差异", annotated, "primary"),
        photo("difference", "覆墨量差值", delta_heatmap(np.abs(design - capture), 0.9, scope)),
        plate("lost", "脱墨范围", groups[0][1]),
        plate("spilled", "溢墨范围", groups[1][1]),
        plate("unknown", "无法相对测量的位置", missing),
        csv_output("regions", "各现象位置和墨密", rows),
        csv_output("breakdown", "印版转移现象汇总", labels),
    ]
    summary = {
        "两片同时可测 px": int(scope.sum()), "无法判断 px": int(missing.sum()),
        "主要异常区": len(rows), "衡量墨密差": rounded(np.median(np.abs(design - capture)[scope]), 4),
    }
    return Result(summary, outputs, labels, ["先将底片和印样对位，再按同一纸面位置判断转移。"])


def film_exclusions(job):
    settings = job.settings
    intensity = plate_from_raster(job.first.rgba, choose(settings.get("inkFrom", "dark"), PLATE_KINDS, "承印信号"))
    geometry = allowed_mask(intensity.shape, job.project["zones"])
    restricted = selected_mask(intensity.shape, job.project["zones"], {"protect", "warning"})
    if not restricted.any():
        raise PressError("先在工单上画出保护区或风险区。")
    valid = geometry & restricted & (alpha_unit(job.first.rgba) > 1 / 255)
    if not valid.any():
        raise PressError("所标限墨区域都不在可处理图面。")
    return intensity, valid


def shade_overlap(media, zones, before, after):
    changes = before - after
    mask = np.clip(changes * 3, 0, 1)
    diagram = composite_preview(media, [(zones, (67, 113, 166), 0.38)])
    return composite_preview(diagram, [(mask, (216, 77, 51), 0.83)])


def wet_limit(job):
    settings = job.settings
    radius = number(settings.get("distance", 3), "保护区边缘缓冲 px", 0, 35)
    threshold = number(settings.get("threshold", 0.55), "局部最大覆盖", 0, 1)
    outside_limit = number(settings.get("fade", 0.0), "区外缓冲衰减 px", 0, 35)
    treatment = choose(settings.get("action", "choke"), {"choke", "visual"}, "超墨处理")
    source, susceptible = film_exclusions(job)
    dist = ndimage.distance_transform_edt(~susceptible)
    ratio = np.where(susceptible, 1, np.clip((radius + outside_limit - dist) / max(outside_limit, 0.001), 0, 1))
    if radius > 0:
        ratio[dist <= radius] = 1
    reduction = np.maximum(source - threshold, 0) * ratio
    if treatment == "choke":
        adjusted = np.maximum(source - reduction, 0)
    else:
        adjusted = source.copy()
    ink = job.inks[0].unit_rgb
    warning_image = shade_overlap(tint_coverage(source, ink, job.paper.unit_rgb), susceptible, source, source - reduction)
    marked = reduction > 0.002
    rows = []
    for area in component_bounds(marked, limit=85):
        box = np.s_[area["top"]:area["bottom"] + 1, area["left"]:area["right"] + 1]
        rows.append({**area, "建议峰值减量 %": format_ratio(reduction[box].max())})
    products = [
        photo("ink-limit", "局部限墨校样", warning_image, "primary"),
        photo("reduction", "建议减墨分布", delta_heatmap(reduction, max(0.1, 1 - threshold), ratio > 0)),
        csv_output("areas", "处理区", rows),
    ]
    if treatment == "choke":
        products.append(plate("adjusted", "限墨后可出片墨版", adjusted))
    else:
        products.append(plate("keep", "限墨检视范围", ratio))
    return Result({
        "保护区像素": int(susceptible.sum()), "触及限墨像素": int(marked.sum()),
        "图面实地变化 %": format_ratio(adjusted.mean() - source.mean()),
    }, products, rows)
