from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .artifacts import csv_output, delta_heatmap, json_output, photo, plate
from .models import PressError, Result, choose, flag, format_ratio, integer, number, rounded, vector
from .press import PLATE_KINDS, compensate_dot_gain
from .raster import extent, plate_from_raster, tint_coverage


@dataclass(frozen=True)
class Screen:
    mode: str
    pitch: float
    angle: float
    phase: tuple[float, float]
    shape: str
    invert: bool
    seed: int

    def public(self):
        return {
            "mode": self.mode, "pitch": self.pitch, "angle": self.angle,
            "phase": list(self.phase), "shape": self.shape, "seed": self.seed,
            "invert": self.invert,
        }


def parse_screen(settings):
    return Screen(
        choose(settings.get("mode", "clustered"), {"clustered", "bayer", "diffusion", "stochastic"}, "网点方式"),
        number(settings.get("pitch", 9), "网格周期 px", 2, 100),
        number(settings.get("angle", 22.5), "网角 °", -180, 180),
        vector(settings.get("phase", [0, 0]), "网格起点", 2, -5000, 5000),
        choose(settings.get("shape", "round"), {"round", "square", "diamond", "line"}, "网点形状"),
        flag(settings.get("invert", False), "反版"),
        integer(settings.get("seed", 235), "随机种子", 0, 100000),
    )


def space_for(screen, shape):
    x, y = extent(shape)
    x -= screen.phase[0]
    y -= screen.phase[1]
    angle = np.deg2rad(screen.angle)
    across = np.cos(angle) * x + np.sin(angle) * y
    along = -np.sin(angle) * x + np.cos(angle) * y
    return across / screen.pitch, along / screen.pitch


def clustered_threshold(screen, shape):
    u, v = space_for(screen, shape)
    x = np.abs(u - np.floor(u) - 0.5) * 2
    y = np.abs(v - np.floor(v) - 0.5) * 2
    if screen.shape == "square":
        threshold = np.maximum(x, y) ** 2
    elif screen.shape == "diamond":
        radius = x + y
        threshold = np.where(radius <= 1, radius**2 / 2, 1 - (2 - radius)**2 / 2)
    elif screen.shape == "line":
        threshold = x
    else:
        radial = np.sqrt(x**2 + y**2)
        circle = np.pi * radial**2 / 4
        circular_segment = radial**2 * np.arccos(1 / radial.clip(1, None)) - np.sqrt((radial**2 - 1).clip(0, None))
        threshold = circle - circular_segment
    return threshold.clip(0.001, 0.999)


def bayer_basis(levels):
    current = np.zeros((1, 1), dtype=np.int16)
    for _ in range(levels):
        current = np.block([
            [4 * current, 4 * current + 2],
            [4 * current + 3, 4 * current + 1],
        ])
    return (current + 0.5) / current.size


def raster_bayer(screen, shape):
    matrix = bayer_basis(min(5, max(1, round(np.log2(screen.pitch)))))
    width = matrix.shape[0]
    u, v = space_for(screen, shape)
    x = np.floor(u * width).astype(np.int32) % width
    y = np.floor(v * width).astype(np.int32) % width
    return matrix[y, x]


def select_random_threshold(screen, shape):
    generator = np.random.default_rng(screen.seed)
    noise = generator.random(shape, dtype=np.float32)
    radius = max(0.4, min(screen.pitch / 3, 8))
    filtered = noise - ndimage.gaussian_filter(noise, radius, mode="reflect")
    order = np.argsort(filtered.ravel(), kind="stable")
    rank = np.empty(len(order), dtype=np.float32)
    rank[order] = (np.arange(len(order), dtype=np.float32) + 0.5) / len(order)
    return rank.reshape(shape)


def serpentine_quantize(coverage, threshold, support):
    height, width = coverage.shape
    if height * width > 360_000:
        raise PressError("逐像素误差扩散限 36 万像素，较大稿件可选其他加网方式。")
    work = coverage.astype(np.float32, copy=True)
    result = np.zeros_like(work, dtype=bool)
    for y in range(height):
        direction = 1 if y % 2 == 0 else -1
        coordinates = range(width) if direction > 0 else range(width - 1, -1, -1)
        for x in coordinates:
            if not support[y, x]:
                continue
            value = float(work[y, x])
            on = value >= threshold
            result[y, x] = on
            error = value - float(on)
            direct = x + direction
            reversed_x = x - direction
            if 0 <= direct < width and support[y, direct]:
                work[y, direct] += error * (7 / 16)
            if y + 1 < height:
                if 0 <= reversed_x < width and support[y + 1, reversed_x]:
                    work[y + 1, reversed_x] += error * (3 / 16)
                if support[y + 1, x]:
                    work[y + 1, x] += error * (5 / 16)
                if 0 <= direct < width and support[y + 1, direct]:
                    work[y + 1, direct] += error * (1 / 16)
    return result


def binary_screen(coverage, support, screen):
    if screen.mode == "diffusion":
        result = serpentine_quantize(coverage, 0.5, support)
    else:
        if screen.mode == "clustered":
            threshold = clustered_threshold(screen, coverage.shape)
        elif screen.mode == "bayer":
            threshold = raster_bayer(screen, coverage.shape)
        else:
            threshold = select_random_threshold(screen, coverage.shape)
        result = coverage >= threshold
    return (result ^ screen.invert) & support


def block_error(continuous, binary, radius, support):
    distribution = ndimage.gaussian_filter(support.astype(np.float32), radius, mode="nearest")
    target = ndimage.gaussian_filter(continuous * support, radius, mode="nearest")
    printed = ndimage.gaussian_filter(binary.astype(np.float32), radius, mode="nearest")
    expected = np.divide(target, distribution, out=np.zeros_like(target), where=distribution > 1e-5)
    observed = np.divide(printed, distribution, out=np.zeros_like(printed), where=distribution > 1e-5)
    return expected, observed, np.where(support, observed - expected, 0)


def halftone(job):
    settings = job.settings
    screen = parse_screen(settings)
    ink_source = choose(settings.get("inkFrom", "dark"), PLATE_KINDS, "原版墨层")
    source = job.first.rgba
    coverage = plate_from_raster(source, ink_source)
    support = source[..., 3] > 0
    curve = number(settings.get("gamma", 1), "调幅曲线", 0.25, 4)
    gain = number(settings.get("gain", 0), "物料预补偿", -0.35, 0.5)
    dpi = number(settings.get("dpi", 300), "工作 DPI", 36, 2400)
    ink = job.inks[integer(settings.get("inkIndex", 0), "预览墨色", 0, len(job.inks) - 1)]
    if not support.any():
        raise PressError("图版没有可用的覆盖区。")
    adjusted = compensate_dot_gain(np.power(coverage, curve), gain)
    result = binary_screen(adjusted, support, screen)
    expectation = (1 - adjusted) if screen.invert else adjusted
    expected, observed, error = block_error(expectation, result, max(1, screen.pitch / 3), support)
    sampled_error = np.abs(error[support])
    outputs = [
        photo("screen", "加网墨版", tint_coverage(result, ink.unit_rgb, job.paper.unit_rgb), "primary"),
        plate("film", "网点输出墨版", result),
        photo("tone", "加网前墨量", tint_coverage(expectation, ink.unit_rgb, job.paper.unit_rgb)),
        photo("simulated", "远观墨量模拟", tint_coverage(observed, ink.unit_rgb, job.paper.unit_rgb)),
        photo("error", "局部调幅偏差", delta_heatmap(np.abs(error), 0.35, support)),
        json_output("screen-settings", "网格参数", {"screen": screen.public(), "dpi": dpi, "inkFrom": ink_source}),
    ]
    rows = []
    for start in np.arange(0, 1, 0.1):
        group = support & (expected >= start) & (expected < start + 0.100001)
        if group.any():
            rows.append({
                "目标墨量段 %": f"{start * 100:.0f}–{(start + 0.1) * 100:.0f}",
                "平均目标 %": format_ratio(expected[group].mean()),
                "实际网点 %": format_ratio(observed[group].mean()),
                "像素": int(group.sum()),
            })
    outputs.append(csv_output("tone-chart", "网点转移表", rows))
    nominal = dpi / screen.pitch if screen.mode in {"clustered", "bayer"} else None
    summary = {
        "目标等效实地 %": format_ratio(expectation[support].mean()),
        "实际加网像素 %": format_ratio(result[support].mean()),
        "局部平均偏差 %": format_ratio(sampled_error.mean()),
        "名义网目 LPI": rounded(nominal, 2) if nominal is not None else None,
    }
    warnings = ["这是图像内估计。实际曝光、网印设备和纸面还会改变网点。"]
    return Result(summary, outputs, rows, warnings)
