import numpy as np
from scipy import ndimage

from .artifacts import composite_preview, csv_output, delta_heatmap, photo, plate
from .models import Result, choose, flag, format_ratio, integer, number
from .press import PLATE_KINDS
from .raster import flat_rgb, normalize_shape, plate_from_raster, rgba, tint_coverage
from .zones import allowed_mask, component_bounds, selected_mask


def morphology_kernel(radius, connectivity):
    grid = np.arange(-radius, radius + 1)
    y, x = np.meshgrid(grid, grid, indexing="ij")
    if connectivity == "square":
        return np.ones((2 * radius + 1, 2 * radius + 1), dtype=bool)
    if connectivity == "diamond":
        return np.abs(x) + np.abs(y) <= radius
    return x * x + y * y <= radius**2


def get_clusters(mask, limit, *, diagonal=False):
    labels, groups = ndimage.label(mask, ndimage.generate_binary_structure(2, 2 if diagonal else 1))
    volume = np.bincount(labels.ravel(), minlength=groups + 1)
    wanted = volume <= limit
    wanted[0] = False
    return wanted[labels], int(np.sum(wanted))


def fill_small_holes(mask, maximum, diagonal):
    # An enclosed area is defined relative to both the image and its 1-pixel border.
    padded = np.pad(mask, 1, constant_values=False)
    background, _ = ndimage.label(~padded, ndimage.generate_binary_structure(2, 1 if diagonal else 2))
    outside = background[0, 0]
    sizes = np.bincount(background.ravel())
    enable = sizes <= maximum
    enable[0] = False
    enable[outside] = False
    return enable[background][1:-1, 1:-1], int(enable.sum())


def cleanup_targets(mask, operation, radius, largest, shape, diagonal):
    if operation == "specks":
        rejected, _ = get_clusters(mask, largest, diagonal=diagonal)
        return mask & ~rejected
    if operation == "pinholes":
        interior, _ = fill_small_holes(mask, largest, diagonal)
        return mask | interior
    if operation == "opening":
        return ndimage.binary_opening(mask, structure=morphology_kernel(radius, shape))
    return ndimage.binary_closing(mask, structure=morphology_kernel(radius, shape), border_value=0)


def rebuild_plate(old, target, original_mask, soften, max_value):
    drop = original_mask & ~target
    raise_up = ~original_mask & target
    result = old.copy()
    result[drop] = 0
    if raise_up.any():
        if original_mask.any():
            delta, nearest = ndimage.distance_transform_edt(~original_mask, return_indices=True)
            colors = old[nearest[0], nearest[1]]
            if soften > 0:
                colors *= np.exp(-np.maximum(delta - 1, 0) / soften)
            result[raise_up] = np.clip(colors[raise_up], max_value, 1)
        else:
            result[raise_up] = 1
    return result


def annotate_changes(coverage, added, removed, ink, paper):
    return composite_preview(tint_coverage(coverage, ink.unit_rgb, paper.unit_rgb), [
        (added, (26, 145, 95), 0.82),
        (removed, (215, 70, 48), 0.84),
    ])


def boundary_retouch(job):
    settings = job.settings
    kind = choose(settings.get("inkFrom", "dark"), PLATE_KINDS, "墨层取样")
    raw_mode = settings.get("mode", "specks")
    dual_modes = {"dual", "routes", "route", "bridge", "crossing", "dual-route",
                  "bridge-channel", "ink-white", "connect", "two-lines", "reroute", "lines"}
    if raw_mode in dual_modes:
        operation = "dual"
    else:
        operation = choose(raw_mode, {"specks", "pinholes", "opening", "closing", "dual"}, "清边方法")
    if operation == "dual":
        from .routes import dual_route_repair
        return dual_route_repair(job)
    shape = choose(settings.get("kernel", "disk"), {"disk", "diamond", "square"}, "修版针形状")
    size = integer(settings.get("size", 30), "斑点像素上限", 1, 8000)
    radius = integer(settings.get("radius", 2), "针半径 px", 1, 15)
    diagonal = flag(settings.get("diagonal", False), "对角像素连通")
    threshold = number(settings.get("threshold", 0.45), "墨层判定", 0.01, 0.99)
    soft = number(settings.get("soft", 0), "补点柔度", 0, 30)
    source = job.first.rgba
    ink = job.inks[integer(settings.get("inkIndex", 0), "预览墨色", 0, len(job.inks) - 1)]
    coverage = plate_from_raster(source, kind)
    recognized = coverage >= threshold
    protected = selected_mask(coverage.shape, job.project["zones"], {"protect"}) | ~allowed_mask(coverage.shape, job.project["zones"])
    cleaned = cleanup_targets(recognized, operation, radius, size, shape, diagonal)
    cleaned[protected] = recognized[protected]
    adjusted = rebuild_plate(coverage, cleaned, recognized, soft, threshold)
    added = cleaned & ~recognized
    removed = recognized & ~cleaned
    markers = annotate_changes(adjusted, added, removed, ink, job.paper)
    shape_rows = []
    for label, changed in (("补墨", added), ("清墨", removed)):
        shape_rows.extend({"处理": label, **item} for item in component_bounds(changed, diagonal=diagonal, limit=45))
    outputs = [
        photo("retouch", "修版后实样", tint_coverage(adjusted, ink.unit_rgb, job.paper.unit_rgb), "primary"),
        photo("markers", "加减位置", markers),
        plate("corrected", "修版后墨版", adjusted),
        csv_output("zones", "修版点清单", shape_rows),
    ]
    summary = {
        "补墨 px": int(added.sum()),
        "清墨 px": int(removed.sum()),
        "受保护 px": int(protected.sum()),
        "处理后等效实地 %": format_ratio(adjusted.mean()),
    }
    return Result(summary, outputs, shape_rows)


def transparent_background(rgb, key, tolerance, feather):
    from .raster import to_lab
    target = to_lab(key / 255)
    delta = np.linalg.norm(to_lab(rgb) - target, axis=-1)
    keep = np.clip((delta - tolerance) / feather, 0, 1) if feather else (delta > tolerance).astype(np.float32)
    return keep, delta


def paper_cleanup(job):
    settings = job.settings
    source = job.first.rgba
    background = np.array(job.paper.unit_rgb * 255, dtype=np.float32)
    rgba_orig = source.astype(np.float32) / 255
    key_source = choose(settings.get("key", "corners"), {"paper", "corners", "custom"}, "背景来源")
    if key_source == "custom":
        from .models import read_rgb
        background = np.array(read_rgb(settings.get("color", "#ffffff"), "背景色"), dtype=np.float32)
    elif key_source == "corners":
        size = max(1, min(source.shape[:2]) // 15)
        corners = np.concatenate([
            source[:size, :size].reshape(-1, 4), source[:size, -size:].reshape(-1, 4),
            source[-size:, :size].reshape(-1, 4), source[-size:, -size:].reshape(-1, 4),
        ])
        nontransparent = corners[corners[:, 3] > 230]
        if len(nontransparent):
            background = np.median(nontransparent[:, :3], axis=0)
    tolerance = number(settings.get("tolerance", 7), "背景色差容许", 0, 80)
    soft = number(settings.get("soft", 10), "过渡色差", 0, 70)
    border_only = flag(settings.get("borderOnly", True), "只清除与边缘连接的纸色")
    generated, deviation = transparent_background(rgba_orig[..., :3], background, tolerance, soft)
    if border_only:
        candidate = generated < 0.999
        source_groups, _ = ndimage.label(candidate)
        touch = np.unique(np.concatenate([source_groups[0], source_groups[-1], source_groups[:, 0], source_groups[:, -1]]))
        touch = touch[touch != 0]
        kept = np.isin(source_groups, touch)
        generated[~kept] = 1
    writable = allowed_mask(generated.shape, job.project["zones"]) & ~selected_mask(generated.shape, job.project["zones"], {"protect"})
    generated[~writable] = 1
    alpha = rgba_orig[..., 3] * generated
    unpapered = rgba(rgba_orig[..., :3], alpha)
    affected = (rgba_orig[..., 3] - alpha) > 1 / 255
    preview = flat_rgb(unpapered, job.paper.unit_rgb)
    rows = component_bounds(affected, limit=40)
    return Result({
        "背景色": "#" + "".join(f"{value:02x}" for value in np.rint(background).astype(int)),
        "去底 px": int(affected.sum()),
        "仍可见 %": format_ratio(np.mean(alpha > 0.01)),
    }, [
        photo("removed-paper", "透明去底图", unpapered, "primary"),
        photo("on-paper", "重新垫纸预览", preview),
        photo("background-distance", "图像对背景色差", delta_heatmap(deviation, max(14, tolerance + soft), rgba_orig[..., 3] > 0)),
        plate("foreground", "保留区域", alpha),
        csv_output("removed", "去底区域", rows),
    ], rows)


def combine_masks(job):
    source_a, source_b = job.inputs[:2]
    settings = job.settings
    kind = choose(settings.get("inkFrom", "dark"), PLATE_KINDS, "墨层取值")
    fit = choose(settings.get("fit", "equal"), {"equal", "fit", "crop", "stretch"}, "尺寸匹配")
    method = choose(settings.get("mode", "subtract"), {"subtract", "union", "intersection", "xor", "multiply"}, "合版方式")
    first = plate_from_raster(source_a.rgba, kind)
    second = plate_from_raster(normalize_shape(source_b.rgba, source_a.width, source_a.height, fit), kind)
    strength = number(settings.get("strength", 1), "第二版影响", 0, 1)
    second *= strength
    if method == "subtract":
        mixed = np.maximum(first - second, 0)
    elif method == "union":
        mixed = np.maximum(first, second)
    elif method == "intersection":
        mixed = np.minimum(first, second)
    elif method == "xor":
        mixed = np.abs(first - second)
    else:
        mixed = first * second
    allowed = allowed_mask(first.shape, job.project["zones"]) & ~selected_mask(first.shape, job.project["zones"], {"protect"})
    merged = np.where(allowed, mixed, first)
    changed = np.abs(first - merged)
    coverage = tint_coverage(merged, job.inks[0].unit_rgb, job.paper.unit_rgb)
    rows = [
        {"图层": name, "实地 %": format_ratio(mask.mean()), "像素": int((mask > 1 / 255).sum())}
        for name, mask in (("第一版", first), ("第二版", second), ("合版", merged))
    ]
    return Result({"变化 px": int((changed > 1 / 255).sum()), "合版实际墨量 %": format_ratio(merged.mean())}, [
        photo("mask", "合版预览", coverage, "primary"),
        plate("merged", "合成后墨版", merged),
        photo("delta", "墨层变化", delta_heatmap(changed, 1, allowed)),
        csv_output("mask-summary", "各层墨量", rows),
    ], rows)


# 双线保通能力的模块级别名，便于直接调用。
from .routes import dual_route_repair  # noqa: E402

route_repair = dual_route_repair
dual_route = dual_route_repair
