from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .artifacts import composite_preview, csv_output, delta_heatmap, json_output, photo, profile_graph
from .models import PressError, Result, choose, flag, integer, number, rounded
from .raster import alpha_unit, flat_rgb, luma
from .zones import allowed_mask


@dataclass(frozen=True)
class SpectrumPeak:
    frequency_x: float
    frequency_y: float
    amplitude: float
    coordinate: tuple[int, int]
    reciprocal: float
    bearing: float

    def public(self, mm_per_px):
        return {
            "横频率 周期/px": rounded(self.frequency_x, 5),
            "纵频率 周期/px": rounded(self.frequency_y, 5),
            "峰强度": rounded(self.amplitude, 5),
            "空间周期 px": rounded(self.reciprocal, 3),
            "空间周期 mm": rounded(self.reciprocal * mm_per_px, 3),
            "纹路朝向 °": rounded(self.bearing, 2),
        }


def scan_window(length, method):
    if method == "hann":
        return np.hanning(length)
    if method == "hamming":
        return np.hamming(length)
    return np.ones(length, dtype=np.float64)


def select_subframe(image, mask, use_crop):
    selected = np.argwhere(mask)
    if len(selected) < 40:
        raise PressError("选区像素太少，至少需要 40 个可见像素分析纹理。")
    if not use_crop:
        return image, mask, (0, 0, image.shape[1], image.shape[0])
    top, left = selected.min(axis=0)
    bottom, right = selected.max(axis=0) + 1
    if min(bottom - top, right - left) < 12:
        raise PressError("缩到选区后至少须 12 × 12 像素。")
    return image[top:bottom, left:right], mask[top:bottom, left:right], (int(left), int(top), int(right), int(bottom))


def center_fill(gray, used):
    if used.all():
        return gray - np.mean(gray)
    default = np.median(gray[used])
    values = np.where(used, gray, default)
    return values - np.mean(values)


def periodic_range(values, used, method):
    height, width = values.shape
    axis_x = scan_window(width, method)
    axis_y = scan_window(height, method)
    centered = center_fill(values, used)
    window = axis_y[:, None] * axis_x
    ft = np.fft.fftshift(np.fft.fft2(centered * window))
    magnitude = np.abs(ft) / np.maximum(float(window.sum()), 1.0)
    fx = np.fft.fftshift(np.fft.fftfreq(width))
    fy = np.fft.fftshift(np.fft.fftfreq(height))
    return magnitude, fx, fy


def subpixel_crest(horizontal):
    left, center, right = horizontal
    curve = left + right - 2 * center
    if curve >= 0:
        return 0.0
    return float(np.clip((left - right) / (2 * curve), -0.5, 0.5))


def select_peaks(spectrum, fx, fy, *, min_freq, max_freq, count, exclusion):
    yy, xx = np.meshgrid(fy, fx, indexing="ij")
    radius = np.hypot(xx, yy)
    half = (yy > 0) | ((yy == 0) & (xx > 0))
    local = ndimage.maximum_filter(spectrum, size=3, mode="constant")
    valid = half & (radius >= min_freq) & (radius <= max_freq) & (spectrum == local)
    select = np.where(valid, spectrum, -1).copy()
    height, width = spectrum.shape
    output = []
    epsilon = max(1e-10, float(spectrum.max()) * 0.012)
    for _ in range(count):
        iy, ix = np.unravel_index(int(np.argmax(select)), select.shape)
        strength = float(select[iy, ix])
        if strength < epsilon:
            break
        dx = subpixel_crest(spectrum[iy, ix - 1:ix + 2]) if 0 < ix < width - 1 else 0
        dy = subpixel_crest(spectrum[iy - 1:iy + 2, ix]) if 0 < iy < height - 1 else 0
        x = float(fx[ix] + dx / width)
        y = float(fy[iy] + dy / height)
        frequency = float(np.hypot(x, y))
        if frequency >= min_freq * 0.95:
            output.append(SpectrumPeak(x, y, strength, (int(ix), int(iy)), 1 / frequency, float((np.degrees(np.arctan2(y, x)) + 90) % 180)))
        select[max(0, iy - exclusion):iy + exclusion + 1, max(0, ix - exclusion):ix + exclusion + 1] = -1
    return output


def render_peaks(magnitude, peaks):
    norm = magnitude / max(float(np.percentile(magnitude, 99.95)), 1e-7)
    stronger = np.log1p(norm * 5) / np.log(6)
    background = Image.fromarray(delta_heatmap(stronger, 1)).convert("RGB")
    draw = ImageDraw.Draw(background)
    for index, peak in enumerate(peaks, 1):
        x, y = peak.coordinate
        radius = max(4, background.width // 160)
        draw.ellipse((x - radius - 1, y - radius - 1, x + radius + 1, y + radius + 1), outline=(45, 33, 45), width=3)
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=(244, 240, 232), width=1)
        draw.text((x + radius + 2, y + radius + 2), str(index), stroke_width=1, stroke_fill=(45, 33, 45), fill=(244, 240, 232))
    return background


def direction_histogram(spectrum, fx, fy, min_freq, max_freq):
    yy, xx = np.meshgrid(fy, fx, indexing="ij")
    amplitude = np.hypot(xx, yy)
    select = (amplitude >= min_freq) & (amplitude <= max_freq)
    if not select.any():
        return np.zeros(36)
    angle = (np.degrees(np.arctan2(yy[select], xx[select])) + 90) % 180
    return np.histogram(angle, bins=36, range=(0, 180), weights=spectrum[select] ** 2)[0]


def track_screen(job):
    settings = job.settings
    raw = job.first.rgba
    use = allowed_mask(raw.shape[:2], job.project["zones"]) & (alpha_unit(raw) > 0.1)
    zoom = flag(settings.get("crop", True), "按选区裁切")
    sample, mask, bounds = select_subframe(raw, use, zoom)
    if min(sample.shape[:2]) < 12:
        raise PressError("用于频带分析的尺寸至少为 12 × 12。")
    p_min = number(settings.get("minPeriod", 3), "最短周期 px", 2, 150)
    p_max = number(settings.get("maxPeriod", 60), "最长周期 px", p_min, 400)
    n_peaks = integer(settings.get("peaks", 7), "最多报告峰数", 1, 18)
    exclusion = integer(settings.get("spacing", 4), "峰间距格", 1, 18)
    window = choose(settings.get("window", "hann"), {"hann", "hamming", "none"}, "边缘窗")
    mm = number(settings.get("mm", 0.1), "物理比例 mm/px", 0.0001, 25)
    spectrum, fx, fy = periodic_range(luma(sample, linear=True), mask, window)
    minimum, maximum = 1 / p_max, 1 / p_min
    peaks = select_peaks(spectrum, fx, fy, min_freq=minimum, max_freq=maximum, count=n_peaks, exclusion=exclusion)
    hist = direction_histogram(spectrum, fx, fy, minimum, maximum)
    rows = [peak.public(mm) for peak in peaks]
    if hist.max() > 0:
        profile = hist / hist.max()
    else:
        profile = hist
    territory = composite_preview(flat_rgb(raw, job.paper.unit_rgb), [(~use, (141, 150, 146), 0.76)])
    outputs = [
        photo("peaks", "网纹频带定位", render_peaks(spectrum, peaks), "primary"),
        photo("angles", "纹向能量分布", profile_graph(np.linspace(0, 180, len(profile)), [profile])),
        photo("sample", "参与读频的源图", territory),
        csv_output("spectrum", "周期与网纹方向", rows),
        json_output("settings", "频带分析范围", {"sourceBox": bounds, "window": window, "periodPx": [p_min, p_max], "readings": rows}),
    ]
    return Result({"可见范围 px": int(mask.sum()), "主要周期": len(rows), "最强网纹周期 px": rows[0]["空间周期 px"] if rows else None}, outputs, rows, [
        "图像中读出的空间重复也可能来自原画。请结合网点方向和印样复核。"
    ])


def band_rollup(values, weight, direction, floor, width):
    if direction == "along":
        values = values.T
        weight = weight.T
    density = weight.sum(axis=1)
    accepted = density >= floor
    signals = np.divide((values * weight).sum(axis=1), density, out=np.zeros(len(density)), where=density > 0)
    numerator = ndimage.gaussian_filter1d(signals * accepted, width, mode="nearest")
    denominator = ndimage.gaussian_filter1d(accepted.astype(float), width, mode="nearest")
    baseline = np.divide(numerator, denominator, out=signals.copy(), where=denominator > 1e-5)
    return signals, baseline, accepted


def measure_streaks(job):
    settings = job.settings
    source = job.first.rgba
    measurement = choose(settings.get("reading", "light"), {"light", "density"}, "读取分量")
    direction = choose(settings.get("axis", "along"), {"along", "across"}, "读带方向")
    smooth = number(settings.get("radius", 14), "背景变化尺度 px", 2, 110)
    coverage = number(settings.get("valid", 0.15), "一行可用占比", 0.005, 1)
    threshold = number(settings.get("threshold", 0.055), "条痕深浅门槛", 0.005, 1)
    section = allowed_mask(source.shape[:2], job.project["zones"])
    a = alpha_unit(source) * section
    field = luma(source, linear=True)
    if measurement == "density":
        field = 1 - field
    crossed = source.shape[0 if direction == "along" else 1]
    signals, baselines, use = band_rollup(field, a, direction, crossed * coverage, smooth)
    if not use.any():
        raise PressError("没有符合有效占比的完整图像带。")
    deltas = signals - baselines
    bands = use & (np.abs(deltas) >= threshold)
    starts = np.flatnonzero(np.diff(np.r_[False, bands].astype(np.int8)) == 1)
    ends = np.flatnonzero(np.diff(np.r_[bands, False].astype(np.int8)) == -1)
    rows = []
    for start, end in zip(starts, ends):
        values = deltas[start:end + 1]
        rows.append({"开始带": int(start), "结束带": int(end), "最大偏离量": rounded(np.abs(values).max(), 4), "平均偏离": rounded(values.mean(), 4)})
    shape = source.shape[:2]
    risk = np.broadcast_to(bands if direction == "along" else bands[:, None], shape) & section
    overview = composite_preview(flat_rgb(source, job.paper.unit_rgb), [(risk, (212, 91, 62), 0.8)])
    scale = np.arange(len(signals), dtype=float)
    outputs = [
        photo("stripes", "条痕示意", overview, "primary"),
        photo("levels", "横截分布与慢变背景", profile_graph(scale, [np.where(use, signals, np.nan), np.where(use, baselines, np.nan)])),
        csv_output("stripes-table", "明显条痕", rows),
    ]
    return Result({"可用图带": int(use.sum()), "异常条带": len(rows), "最大偏离": rounded(np.abs(deltas[use]).max(), 4)}, outputs, rows)
