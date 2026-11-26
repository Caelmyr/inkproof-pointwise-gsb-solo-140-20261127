import numpy as np
from scipy import interpolate, ndimage

from .artifacts import csv_output, delta_heatmap, histogram_image, json_output, photo, profile_graph
from .models import PressError, Result, choose, format_ratio, number, rounded, sequence, vector
from .raster import alpha_unit, linear_to_srgb, luma, rgba, srgb_to_linear
from .zones import allowed_mask, selected_mask, softened


def read_points(value):
    points = sequence(value, "调子控制点", 2, 18)
    parsed = sorted(vector(point, "调子控制点", 2, 0, 1) for point in points)
    targets = [item[1] for item in parsed]
    positions = [item[0] for item in parsed]
    if len(set(positions)) != len(positions):
        raise PressError("两个控制点的输入位置不能相同。")
    if any(a > b for a, b in zip(targets, targets[1:])):
        raise PressError("调子曲线的输出应单调，不能把灰阶次序翻转。")
    return parsed


def tone_function(points, curve):
    x, y = map(np.asarray, zip(*points))
    if curve == "soft" and len(points) >= 3:
        pchip = interpolate.PchipInterpolator(x, y, extrapolate=False)

        def smooth(values):
            return pchip(np.clip(values, x[0], x[-1])).astype(np.float32)
        return smooth

    def straight(values):
        return np.interp(values, x, y).astype(np.float32)
    return straight


def selection_mix(source, zones, feather):
    support = alpha_unit(source) > 0
    selection = support & allowed_mask(support.shape, zones)
    if not selection.any():
        raise PressError("当前选区内没有可处理像素。")
    protect = selected_mask(support.shape, zones, {"protect"})
    ramp = softened(selection, feather)
    ramp[~support | protect] = 0
    return ramp, support


def apply_contrast(source, curve, strength, mode):
    unit = source[..., :3].astype(np.float32) / 255
    if mode == "rgb":
        return unit * (1 - strength) + curve(unit) * strength
    if mode == "ink":
        values = luma(source)
        value = 1 - curve(1 - values)
        return np.repeat((values * (1 - strength) + value * strength)[..., None], 3, axis=-1)
    lum = luma(source, linear=True)
    mapped = lum * (1 - strength) + curve(lum) * strength
    linear = srgb_to_linear(unit)
    eps = 1e-5
    dark_ratio = np.divide(mapped, lum, out=np.zeros_like(mapped), where=lum > eps)
    bright_ratio = np.divide(1 - mapped, 1 - lum, out=np.zeros_like(mapped), where=lum < 1 - eps)
    result = np.where(
        (mapped < lum)[..., None], linear * dark_ratio[..., None],
        1 - (1 - linear) * bright_ratio[..., None],
    )
    return linear_to_srgb(result)


def luminance_summary(values, support):
    selected = values[support]
    bins = np.histogram(selected, 64, (0, 1))[0]
    return bins, {
        "暗 5%": rounded(np.percentile(selected, 5)),
        "中位": rounded(np.median(selected)),
        "亮 95%": rounded(np.percentile(selected, 95)),
        "裁黑 %": format_ratio(np.mean(selected <= 1 / 255)),
        "裁白 %": format_ratio(np.mean(selected >= 254 / 255)),
    }


def tonal_curve(job):
    settings = job.settings
    default = [[0, 0.02], [0.28, 0.22], [0.72, 0.82], [1, 1]]
    points = read_points(settings.get("control", default))
    method = choose(settings.get("method", "soft"), {"linear", "soft"}, "曲线插值")
    mode = choose(settings.get("mode", "luma"), {"rgb", "luma", "ink"}, "作用分量")
    power = number(settings.get("strength", 1), "曲线强度", 0, 1)
    feather = number(settings.get("feather", 0), "选区羽化 px", 0, 50)
    source = job.first.rgba
    original = source[..., :3].astype(np.float32) / 255
    opacity = alpha_unit(source)
    mix, support = selection_mix(source, job.project["zones"], feather)
    transfer = tone_function(points, method)
    adapted = apply_contrast(source, transfer, power, mode)
    adjusted = rgba(original * (1 - mix[..., None]) + adapted * mix[..., None], opacity)
    original_values = luma(source)
    adjusted_values = luma(adjusted)
    old_bins, old_summary = luminance_summary(original_values, support)
    new_bins, new_summary = luminance_summary(adjusted_values, support)
    samples = np.linspace(0, 1, 129)
    chart = profile_graph(samples, [samples, transfer(samples)])
    affected = np.abs(adjusted_values - original_values)
    outputs = [
        photo("curve", "调整后画面", adjusted, "primary"),
        photo("mapping", "输入输出曲线", chart),
        photo("distribution", "调整前后的亮度分布", histogram_image([old_bins, new_bins])),
        photo("changed", "调子改变范围", delta_heatmap(affected, 0.3, support)),
        json_output("curve-settings", "可复作曲线", {"method": method, "mode": mode, "strength": power, "control": points}),
    ]
    table = [{"画面": "调整前", **old_summary}, {"画面": "调整后", **new_summary}]
    summary = {
        "受影响区域 px": int((mix > 0).sum()),
        "变化量中位值": rounded(np.median(affected[support]), 4),
        "调整后亮度中位": new_summary["中位"],
    }
    return Result(summary, outputs, table)


def adaptive_baseline(values, coverage, sigma):
    mass = ndimage.gaussian_filter(coverage, sigma, mode="nearest")
    brightness = ndimage.gaussian_filter(values * coverage, sigma, mode="nearest")
    return np.divide(brightness, mass, out=np.ones_like(brightness), where=mass > 0.0001)


def edge_focus(job):
    settings = job.settings
    source = job.first.rgba
    alpha = alpha_unit(source)
    raw = luma(source, linear=False)
    mask, support = selection_mix(source, job.project["zones"], number(settings.get("feather", 2), "区边羽化", 0, 32))
    radius = number(settings.get("radius", 4), "明暗窗口 px", 0.45, 50)
    noise = number(settings.get("noise", 0.035), "保留噪声阈值", 0, 0.7)
    power = number(settings.get("strength", 1.0), "边缘增强", 0, 4)
    mode = choose(settings.get("mode", "both"), {"both", "dark", "light"}, "增强区域")
    local = adaptive_baseline(raw, alpha, radius)
    difference = raw - local
    if mode == "light":
        difference = np.maximum(difference, 0)
    elif mode == "dark":
        difference = np.minimum(difference, 0)
    signed_signal = np.sign(difference) * np.maximum(np.abs(difference) - noise, 0)
    revised_luminance = np.clip(raw + power * signed_signal * mask, 0, 1)
    unit = source[..., :3].astype(np.float32) / 255
    increased = revised_luminance >= raw
    bright_factor = np.divide(revised_luminance - raw, 1 - raw, out=np.zeros_like(raw), where=raw < 1 - 1e-5)
    dark_factor = np.divide(revised_luminance, raw, out=np.zeros_like(raw), where=raw > 1e-5)
    adjusted = np.clip(np.where(increased[..., None], unit + (1 - unit) * bright_factor[..., None], unit * dark_factor[..., None]), 0, 1)
    image = rgba(adjusted, alpha)
    before_bins, old = luminance_summary(raw, support)
    after_bins, new = luminance_summary(revised_luminance, support)
    rows = [{"画面": "增强前", **old}, {"画面": "增强后", **new}]
    outputs = [
        photo("focused", "边缘提亮或压暗", image, "primary"),
        photo("difference", "增强位置", delta_heatmap(np.abs(revised_luminance - raw), 0.2, support)),
        photo("distribution", "调整前后亮度分布", histogram_image([before_bins, after_bins])),
        csv_output("measures", "调幅统计", rows),
    ]
    changed = np.abs(revised_luminance - raw) > 1 / 255
    return Result({"变化像素": int(changed.sum()), "平均调幅": rounded(np.abs(revised_luminance - raw).mean(), 4)}, outputs, rows)
