import numpy as np
from scipy import ndimage

from .artifacts import composite_preview, csv_output, delta_heatmap, histogram_image, photo, plate, tile_panels
from .models import Result, PressError, choose, format_ratio, integer, number, rounded
from .raster import alpha_unit, flat_rgb, luma, normalize_shape, to_lab
from .zones import allowed_mask, component_bounds


def aligned_pair(job, label="尺寸匹配"):
    first, second = job.inputs[:2]
    fit = choose(job.settings.get("fit", "equal"), {"equal", "stretch", "fit", "crop"}, label)
    return first.rgba, normalize_shape(second.rgba, first.width, first.height, fit)


def edge_luminance(gray, alpha, sigma):
    if sigma:
        weight = ndimage.gaussian_filter(alpha, sigma, mode="nearest")
        weighted_value = ndimage.gaussian_filter(gray * alpha, sigma, mode="nearest")
        gray = np.divide(weighted_value, weight, out=gray.copy(), where=weight > 1e-5)
    gx = ndimage.sobel(gray, axis=1, mode="nearest") / 4
    gy = ndimage.sobel(gray, axis=0, mode="nearest") / 4
    gradient = np.hypot(gx, gy)
    return np.clip(gradient * alpha, 0, 1)


def fields(a, b, method, paper, lightness_weight, blur):
    aa, ab = alpha_unit(a), alpha_unit(b)
    both = (aa > 1 / 255) & (ab > 1 / 255)
    either = (aa > 1 / 255) | (ab > 1 / 255)
    if method == "alpha":
        return np.abs(aa - ab), either, "覆盖差"
    if method == "edge":
        a_edge = edge_luminance(luma(a), aa, blur)
        b_edge = edge_luminance(luma(b), ab, blur)
        return np.abs(a_edge - b_edge), either, "边缘差"
    if method == "light":
        da, db = luma(a, linear=True), luma(b, linear=True)
        return np.abs(da - db), both, "线性亮度差"
    absolute = to_lab(flat_rgb(a, paper)) - to_lab(flat_rgb(b, paper))
    absolute[..., 0] *= lightness_weight
    return np.linalg.norm(absolute, axis=-1) / 100, both, "感知色差/100"


def variant_preview(a, b, background, mode):
    base = flat_rgb(a, background)
    revision = flat_rgb(b, background)
    if mode == "split":
        joint = base.shape[1] // 2
        output = base.copy()
        output[:, joint:] = revision[:, joint:]
        if joint:
            output[:, joint:joint + 1] = [0.23, 0.52, 0.72]
        return output
    if mode == "checker":
        gy, gx = np.indices(base.shape[:2])
        cell = max(8, min(96, base.shape[1] // 5))
        mask = (gx // cell + gy // cell) % 2
        return np.where(mask[..., None] > 0, revision, base)
    return (base + revision) / 2


def revision_diff(job):
    settings = job.settings
    method = choose(settings.get("mode", "color"), {"color", "alpha", "light", "edge"}, "差异指标")
    visual_mode = choose(settings.get("preview", "split"), {"split", "checker", "average"}, "原稿叠读")
    threshold = number(settings.get("threshold", 0.08), "变化阈值", 0, 1.5)
    freq_floor = integer(settings.get("minArea", 5), "忽略小区 px", 1, 20_000)
    blend_weight = number(settings.get("lightness", 1), "亮度权重", 0, 4)
    smooth = number(settings.get("sigma", 1), "看边平滑", 0, 10)
    a, b = aligned_pair(job)
    change, comparable, unit_name = fields(a, b, method, job.paper.unit_rgb, blend_weight, smooth)
    allowed = allowed_mask(change.shape, job.project["zones"])
    compare_here = comparable & allowed
    if not compare_here.any():
        raise PressError("选区在当前两张稿上没有可比像素。")
    raw = (change > threshold) & compare_here
    labels, count = ndimage.label(raw)
    sizes = np.bincount(labels.ravel(), minlength=count + 1)
    eligible = sizes >= freq_floor
    eligible[0] = False
    report_mask = eligible[labels]
    changes = component_bounds(report_mask, limit=80)
    rows = []
    for index, data in enumerate(changes, 1):
        x0, x1 = data["left"], data["right"] + 1
        y0, y1 = data["top"], data["bottom"] + 1
        area = change[y0:y1, x0:x1]
        reported = report_mask[y0:y1, x0:x1]
        rows.append({"区域": index, **data, "包围区变化峰值": rounded(area[reported].max(), 4)})
    composite = variant_preview(a, b, job.paper.unit_rgb, visual_mode)
    preview = composite_preview(composite, [(report_mask, (232, 85, 57), 0.72)])
    outputs = [
        photo("revision", "修订差异位置", preview, "primary"),
        photo("side-by-side", "原稿与修订稿", tile_panels([("", a), ("", b)], padding=8)),
        photo("heatmap", "差异连续值", delta_heatmap(change, max(0.1, threshold * 3), compare_here)),
        plate("changed", "通过门槛的差异区", report_mask),
        csv_output("areas", "差异区域", rows),
    ]
    summary = {
        "差异尺度": unit_name,
        "有效像素": int(compare_here.sum()),
        "超阈区域 px": int(report_mask.sum()),
        "保留区数": int(eligible.sum()),
        "变化中位": rounded(np.median(change[compare_here]), 4),
    }
    return Result(summary, outputs, rows)


def luminance_hist(values, support, bins):
    if not support.any():
        raise PressError("选区没有可读像素。")
    return np.histogram(values[support], bins=bins, range=(0, 1))[0]


def histogram_bounds(counts, low_fraction, high_fraction):
    distribution = np.cumsum(counts) / counts.sum()
    return int(np.searchsorted(distribution, low_fraction)), int(np.searchsorted(distribution, high_fraction))


def exposure_reading(job):
    settings = job.settings
    source = job.first.rgba
    bins = integer(settings.get("bins", 128), "直方图分格", 16, 256)
    contrast = number(settings.get("cut", 0.025), "亮暗尾端占比", 0.001, 0.25)
    choice = choose(settings.get("space", "luma"), {"luma", "rgb", "linear"}, "直方图分量")
    min_alpha = number(settings.get("alpha", 0.1), "最低有效不透明度", 0.001, 1)
    visible = (alpha_unit(source) >= min_alpha) & allowed_mask(source.shape[:2], job.project["zones"])
    variants = [("线性亮度" if choice == "linear" else "亮度", luma(source, linear=choice == "linear"))]
    if choice == "rgb":
        variants = [(name, source[..., index].astype(np.float32) / 255) for index, name in enumerate(("红", "绿", "蓝"))]
    distributions = [luminance_hist(values, visible, bins) for _, values in variants]
    rows = []
    for (name, values), counts in zip(variants, distributions):
        dark, light = histogram_bounds(counts, contrast, 1 - contrast)
        rows.append({
            "分量": name,
            "暗端": rounded(dark / bins, 4),
            "亮端": rounded((light + 1) / bins, 4),
            "灰阶跨度": rounded((light + 1 - dark) / bins, 4),
            "使用灰阶": int(np.count_nonzero(counts)),
            "裁黑像素": int(np.sum((values <= 1 / 255) & visible)),
            "裁高光像素": int(np.sum((values >= 254 / 255) & visible)),
        })
    detail = [
        {"分格": index, "底": rounded(index / bins, 5), "顶": rounded((index + 1) / bins, 5),
         **{name: int(values[index]) for (name, _), values in zip(variants, distributions)}}
        for index in range(bins)
    ]
    outputs = [
        photo("histograms", "可见像素直方图", histogram_image(distributions), "primary"),
        photo("selection", "进入直方图的选区", composite_preview(flat_rgb(source, job.paper.unit_rgb), [(~visible, (170, 172, 167), 0.74)])),
        csv_output("measurements", "灰阶统计", rows),
        csv_output("distribution", "分格计数", detail),
    ]
    return Result({"有效像素": int(visible.sum()), "样本覆盖 %": format_ratio(visible.mean()), "通道数": len(variants)}, outputs, rows)


def local_neighbors(mask, maximum):
    fields = [
        (~mask).astype(np.int8),
        np.roll(mask, 1, axis=0),
        np.roll(mask, 1, axis=1),
        np.roll(mask, -1, axis=0),
        np.roll(mask, -1, axis=1),
    ]
    fields[1][0] = False
    fields[2][:, 0] = False
    fields[3][-1] = False
    fields[4][:, -1] = False
    occupancy = sum(fields[1:])
    return mask & (occupancy <= maximum)


def identify_plate_edges(instant, threshold, width, area_max):
    mask = instant > threshold
    if not mask.any():
        return mask, mask.copy(), mask.copy()
    padded = np.pad(mask, 1, constant_values=False)
    radius = ndimage.distance_transform_edt(padded)[1:-1, 1:-1]
    core = radius > width
    inner, quant = ndimage.label(mask)
    areas = np.bincount(inner.ravel(), minlength=quant + 1)
    islands = areas <= area_max
    islands[0] = False
    thin = mask & ~core & local_neighbors(mask, 2)
    return mask, thin, islands[inner]


def film_detail(job):
    settings = job.settings
    from .models import integer
    from .press import PLATE_KINDS
    from .raster import plate_from_raster, tint_coverage
    coverage = plate_from_raster(job.first.rgba, choose(settings.get("inkFrom", "dark"), PLATE_KINDS, "膜片墨量"))
    threshold = number(settings.get("threshold", 0.35), "墨层下限", 0.01, 0.99)
    width = number(settings.get("width", 1.5), "最弱边缘宽度 px", 0.5, 30)
    area = integer(settings.get("area", 40), "孤点最大面积 px", 1, 10000)
    selected = allowed_mask(coverage.shape, job.project["zones"])
    raw, thin, islands = identify_plate_edges(coverage * selected, threshold, width, area)
    if not raw.any():
        raise PressError("选区没有达到所设墨层下限的网点。")
    mark = composite_preview(tint_coverage(coverage, job.inks[0].unit_rgb, job.paper.unit_rgb), [
        (thin, (220, 98, 43), 0.85), (islands, (47, 172, 130), 0.7),
    ])
    rows = [{"类别": label, **item} for label, mask in (("细端", thin), ("孤立片", islands)) for item in component_bounds(mask, limit=45)]
    summary = {"有效墨层 px": int(raw.sum()), "细端 px": int(thin.sum()), "孤立片 px": int(islands.sum())}
    return Result(summary, [
        photo("film", "网版细端图", mark, "primary"),
        plate("thin", "细端墨层", thin),
        plate("isolated", "孤立墨层", islands),
        csv_output("detail", "网版细节清单", rows),
    ], rows)
