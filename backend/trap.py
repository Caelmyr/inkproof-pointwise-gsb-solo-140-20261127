import numpy as np
from scipy import ndimage

from .artifacts import composite_preview, csv_output, json_output, photo, plate
from .models import PressError, Result, choose, format_ratio, integer, number
from .press import PLATE_KINDS
from .raster import normalize_shape, plate_from_raster
from .zones import allowed_mask, component_bounds, selected_mask


def expand_tones(coverage, width, slope, support):
    if width <= 0:
        return coverage.copy()
    active = coverage > 1 / 255
    if not active.any():
        return coverage.copy()
    distance, lookup = ndimage.distance_transform_edt(~active, return_indices=True)
    lifted = coverage[lookup[0], lookup[1]]
    taper = np.clip((width + 0.5 - distance) / max(slope, 0.001), 0, 1) if slope else (distance <= width)
    brought = np.where(support, lifted * taper, 0)
    return np.maximum(coverage, brought)


def shrink_tones(coverage, width, slope, support):
    if width <= 0:
        return coverage.copy()
    active = coverage > 1 / 255
    covered = np.pad(active, 1, constant_values=False)
    distance = ndimage.distance_transform_edt(covered)[1:-1, 1:-1]
    held = np.clip((distance - width + 0.5) / max(slope, 0.001), 0, 1) if slope else (distance > width)
    return np.where(support, coverage * held, coverage)


def boundary_context(a, b, radius, include_open=False):
    near_a = ndimage.distance_transform_edt(~np.pad(a, 1, constant_values=False))[1:-1, 1:-1] <= radius
    near_b = ndimage.distance_transform_edt(~np.pad(b, 1, constant_values=False))[1:-1, 1:-1] <= radius
    if include_open:
        return near_a | near_b
    return near_a & near_b


def distribute_pair(first, second, amount, slope, mode, support, protect, density_limit):
    a = first > 1 / 255
    b = second > 1 / 255
    scope = boundary_context(a, b, amount + 1) & support & ~protect
    if mode == "spread-first":
        upper = expand_tones(first, amount, slope, scope)
        lower = second.copy()
    elif mode == "spread-second":
        upper = first.copy()
        lower = expand_tones(second, amount, slope, scope)
    elif mode == "choke-first":
        upper = shrink_tones(first, amount, slope, scope)
        lower = second.copy()
    elif mode == "choke-second":
        upper = first.copy()
        lower = shrink_tones(second, amount, slope, scope)
    else:
        upper = expand_tones(first, amount / 2, slope, scope)
        lower = expand_tones(second, amount / 2, slope, scope)
    added_a = np.maximum(upper - first, 0)
    added_b = np.maximum(lower - second, 0)
    delta = added_a + added_b
    original = np.minimum(upper, first) + np.minimum(lower, second)
    room = np.maximum(density_limit - original, 0)
    factor = np.divide(room, delta, out=np.ones_like(delta), where=delta > room)
    upper = np.minimum(upper, first) + added_a * factor
    lower = np.minimum(lower, second) + added_b * factor
    return upper, lower, scope


def trap_pair(job):
    primary, secondary = job.inputs[:2]
    settings = job.settings
    kind = choose(settings.get("inkFrom", "dark"), PLATE_KINDS, "墨层取样")
    width = number(settings.get("width", 2), "套色扩展 px", 0, 40)
    soft = number(settings.get("soft", 0.8), "边缘柔度 px", 0, 10)
    mode = choose(settings.get("mode", "spread-first"), {"spread-first", "spread-second", "split", "choke-first", "choke-second"}, "处理版")
    fit = choose(settings.get("fit", "equal"), {"equal", "stretch", "fit", "crop"}, "版面匹配")
    limit = number(settings.get("limit", min(2, job.paper.ink_limit)), "接缝总墨上限", 0, 2)
    a = plate_from_raster(primary.rgba, kind)
    b = plate_from_raster(normalize_shape(secondary.rgba, primary.width, primary.height, fit), kind)
    if not a.any() or not b.any():
        raise PressError("两份墨版都需要有墨层。")
    shape = a.shape
    allowed = allowed_mask(shape, job.project["zones"])
    protect = selected_mask(shape, job.project["zones"], {"protect"})
    upper, lower, scope = distribute_pair(a, b, width, soft, mode, allowed, protect, limit)
    metrics = []
    rows = []
    for name, old, new in ((primary.label, a, upper), (secondary.label, b, lower)):
        added = new > old + 1 / 255
        removed = old > new + 1 / 255
        changed = added | removed
        rows.append({
            "墨版": name, "加墨像素": int(added.sum()), "减墨像素": int(removed.sum()),
            "等效实地变化 %": format_ratio(new.mean() - old.mean()),
        })
        metrics.append(changed)
    background = np.broadcast_to(job.paper.unit_rgb, a.shape + (3,))
    palette = list(job.inks) * 2
    before = composite_preview(background, [(a, palette[0].rgb, 0.87), (b, palette[1].rgb, 0.82)])
    after = composite_preview(background, [(upper, palette[0].rgb, 0.87), (lower, palette[1].rgb, 0.82)])
    change_overlay = composite_preview(after, [
        (metrics[0], (53, 153, 126), 0.85),
        (metrics[1], (211, 106, 237), 0.80),
    ])
    summary = {
        "可处理接缝": int(scope.sum()),
        "改动像素": int((metrics[0] | metrics[1]).sum()),
        "保护像素": int(protect.sum()),
    }
    warnings = [] if scope.any() else ["两版在当前宽度下未找到可加工套色边界。"]
    return Result(summary, [
        photo("trapped", "处理后套色校样", after, "primary"),
        photo("before", "原套色校样", before),
        photo("changes", "加减墨位置", change_overlay),
        plate("first", "处理后第一版", upper),
        plate("second", "处理后第二版", lower),
        csv_output("balance", "扩缩墨统计", rows),
        json_output("areas", "改动区域", component_bounds(metrics[0] | metrics[1])),
    ], rows, warnings)


def neighboring_gaps(a, b, threshold, radius):
    ink_a = a >= threshold
    ink_b = b >= threshold
    possible = boundary_context(ink_a, ink_b, radius)
    gap = possible & ~ink_a & ~ink_b
    overlap = ink_a & ink_b
    return possible, gap, overlap


def seam_radar(job):
    settings = job.settings
    radius = number(settings.get("radius", 5), "看缝宽度 px", 1, 80)
    threshold = number(settings.get("threshold", 0.35), "有效墨层", 0.01, 1)
    min_area = integer(settings.get("minArea", 2), "最小区像素", 1, 3000)
    kind = choose(settings.get("inkFrom", "dark"), PLATE_KINDS, "墨层取样")
    primary, secondary = job.inputs[:2]
    same = normalize_shape(secondary.rgba, primary.width, primary.height, "equal")
    a = plate_from_raster(primary.rgba, kind)
    b = plate_from_raster(same, kind)
    possible, gaps, overlap = neighboring_gaps(a, b, threshold, radius)
    sample = allowed_mask(a.shape, job.project["zones"])
    gaps &= sample
    overlap &= sample
    eligible = np.zeros_like(gaps)
    sets = []
    for name, mask in (("露纸", gaps), ("重叠", overlap)):
        registered = component_bounds(mask, limit=100)
        sets.extend({"接缝": name, **record} for record in registered if record["pixels"] >= min_area)
        if name == "露纸":
            groups, count = ndimage.label(mask)
            populations = np.bincount(groups.ravel(), minlength=count + 1)
            keep = populations >= min_area
            keep[0] = False
            eligible = keep[groups]
    background = np.broadcast_to(job.paper.unit_rgb, a.shape + (3,))
    radar = composite_preview(background, [
        (a, (74, 86, 96), 0.44), (b, (50, 84, 124), 0.4),
        (eligible, (221, 81, 52), 0.92), (overlap, (43, 134, 97), 0.65),
    ])
    return Result({"接缝范围 px": int((possible & sample).sum()), "露纸 px": int(eligible.sum()), "重叠 px": int(overlap.sum())}, [
        photo("seam", "套色缺口定位", radar, "primary"),
        plate("gaps", "露纸缺口图", eligible),
        csv_output("regions", "接缝位置表", sets),
    ], sets)
