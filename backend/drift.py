from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .artifacts import csv_output, delta_heatmap, json_output, photo
from .models import PressError, Result, choose, number, rounded
from .raster import alpha_unit, to_pil
from .register import project_landmarks, transform_from_marks, warp_image
from .zones import allowed_mask


@dataclass(frozen=True)
class Drift:
    x: float
    y: float
    dx: float
    dy: float
    distance: float
    weight: float


def deviations(reference, centered, weights):
    vectors = reference - centered
    magnitude = np.hypot(vectors[:, 0], vectors[:, 1])
    return [
        Drift(float(p[0]), float(p[1]), float(delta[0]), float(delta[1]), float(value), float(weight))
        for p, delta, value, weight in zip(reference, vectors, magnitude, weights)
    ]


def select_measurement_points(reference, checks, transform, mode, reference_size, moving_size):
    if not checks:
        raise PressError("至少要有一个用于独立复核的点。")
    exact, source = zip(*(pair.in_pixels(reference_size, moving_size) for pair in checks))
    return deviations(np.asarray(exact), transform.apply_points(source), [pair.weight for pair in checks])


def non_collinear_area(points):
    centered = points - points.mean(axis=0)
    return np.linalg.svd(centered, compute_uv=False)[-1] / max(len(centered), 1)


def drift_field(shape, observations, decay, coverage):
    height, width = shape
    yy, xx = np.indices(shape, dtype=np.float32)
    accumulation_x = np.zeros(shape, dtype=np.float32)
    accumulation_y = np.zeros(shape, dtype=np.float32)
    known = np.zeros(shape, dtype=np.float32)
    for vector in observations:
        square = (xx - vector.x) ** 2 + (yy - vector.y) ** 2
        weight = vector.weight * np.exp(-square / max(decay**2, 1))
        known += weight
        accumulation_x += weight * vector.dx
        accumulation_y += weight * vector.dy
    scale_x = np.divide(accumulation_x, known, out=np.zeros_like(known), where=known > 0.0001)
    scale_y = np.divide(accumulation_y, known, out=np.zeros_like(known), where=known > 0.0001)
    reliable = (known >= 0.12) & coverage
    return np.hypot(scale_x, scale_y), reliable


def draw_residue(image, measurements, permitted, limit, amplification, fit_points):
    background = to_pil(image).convert("RGBA")
    overlay = Image.new("RGBA", background.size)
    render = ImageDraw.Draw(overlay)
    for x, y in fit_points:
        render.rectangle((x - 5, y - 5, x + 5, y + 5), outline=(254, 251, 234, 255), width=3)
        render.rectangle((x - 4, y - 4, x + 4, y + 4), outline=(43, 114, 148, 255), width=1)
    for index, check in enumerate(measurements, 1):
        x, y = check.x, check.y
        end_x = x + check.dx * amplification
        end_y = y + check.dy * amplification
        color = (109, 116, 124, 255) if not permitted[index - 1] else (216, 69, 48, 255) if check.distance > limit else (46, 143, 104, 255)
        render.line(((x, y), (end_x, end_y)), fill=(249, 243, 230, 255), width=5)
        render.line(((x, y), (end_x, end_y)), fill=color, width=3)
        render.ellipse((end_x - 2, end_y - 2, end_x + 2, end_y + 2), fill=color)
        render.text((x + 5, y + 2), str(index), fill=color, stroke_width=1, stroke_fill=(248, 246, 222, 255))
    return Image.alpha_composite(background, overlay)


def material_drift(job):
    settings = job.settings
    first, second = job.inputs
    primary_size = (first.width, first.height)
    secondary_size = (second.width, second.height)
    model = choose(settings.get("mode", "translation"), {"translation", "similarity", "affine"}, "去掉的整体偏移")
    reference = project_landmarks(settings.get("reference", default_reference()))
    checks = project_landmarks(settings.get("checks", default_checks()))
    tolerance = number(settings.get("tolerance", 2), "允许形变 px", 0, 250)
    decay = number(settings.get("radius", 45), "示意图影响半径 px", 2, 450)
    multiplier = number(settings.get("boost", 2), "矢量显示倍率", 0.1, 30)
    decimal = number(settings.get("pixelMm", 0.15), "实际尺度 mm/px", 0.001, 50)
    transform, fit_points, _ = transform_from_marks(reference, primary_size, secondary_size, model)
    if model == "affine" and non_collinear_area(fit_points) < 0.15:
        raise PressError("参照点在局部近乎共线，无法报告稳定的仿射余差。")
    observations = select_measurement_points(reference, checks, transform, model, primary_size, secondary_size)
    supported = allowed_mask(first.rgba.shape[:2], job.project["zones"]) & (alpha_unit(first.rgba) > 1 / 255)
    placed = warp_image(second.rgba, transform, first.rgba.shape[:2])
    observed = supported & (alpha_unit(placed) > 1 / 255)
    allowed = []
    for item in observations:
        px = min(first.width - 1, max(0, round(item.x)))
        py = min(first.height - 1, max(0, round(item.y)))
        allowed.append(bool(observed[py, px]))
    points = [item for item, use in zip(observations, allowed) if use]
    if not points:
        raise PressError("复核点在两张图的共同有效幅面以外。")
    losses = [item.distance for item in points]
    field, verified = drift_field(first.rgba.shape[:2], points, decay, observed)
    exports = []
    for pair, row, valid in zip(checks, observations, allowed):
        exports.append({
            "样点": pair.name,
            "测试 x": rounded(row.x), "测试 y": rounded(row.y),
            "横余差 px": rounded(row.dx) if valid else None,
            "纵余差 px": rounded(row.dy) if valid else None,
            "位移 mm": rounded(row.distance * decimal) if valid else None,
            "判断": "缺证" if not valid else "超限" if row.distance > tolerance else "可接受",
        })
    output = draw_residue(first.rgba, observations, allowed, tolerance, multiplier, fit_points)
    return Result({
        "参照点": len(reference), "有效复核点": len(points),
        "最大余差 mm": rounded(max(losses) * decimal),
        "越界数量": sum(item.distance > tolerance for item in points),
    }, [
        photo("drift", "压印形变核对", output, "primary"),
        photo("field", "按近处样点推得的偏差趋势", delta_heatmap(field, tolerance * 2, verified)),
        csv_output("offsets", "复核点压印余差", exports),
        json_output("calibration", "原版参照拟合和读数比例", {"transform": transform.public(), "perMm": decimal, "reading": exports}),
    ], exports, ["趋势图是独立点之间的图像内估计。只有清单中的复核点含实际读数。"])


def default_reference():
    return [
        {"name": "左上定位", "reference": [0.18, 0.24], "movable": [0.20, 0.23]},
        {"name": "右上定位", "reference": [0.76, 0.24], "movable": [0.78, 0.23]},
        {"name": "左下定位", "reference": [0.18, 0.75], "movable": [0.20, 0.74]},
    ]


def default_checks():
    return [
        {"name": "左侧", "reference": [0.18, 0.48], "movable": [0.20, 0.47]},
        {"name": "中心", "reference": [0.50, 0.48], "movable": [0.52, 0.49]},
        {"name": "右下", "reference": [0.76, 0.75], "movable": [0.79, 0.76]},
    ]
