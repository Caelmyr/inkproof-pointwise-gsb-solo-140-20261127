from dataclasses import dataclass

import numpy as np
from PIL import ImageDraw
from scipy import signal

from .artifacts import csv_output, delta_heatmap, json_output, photo
from .models import PressError, Result, choose, format_ratio, number, rounded, sequence, vector
from .raster import alpha_unit, extent, flat_rgb, luma, normalize_shape, rgba, sample_bilinear, to_pil
from .zones import selected_mask


@dataclass(frozen=True)
class Landmark:
    name: str
    reference: tuple[float, float]
    movable: tuple[float, float]
    weight: float

    def in_pixels(self, ref_size, moving_size):
        return (
            tuple(value * (size - 1) for value, size in zip(self.reference, ref_size)),
            tuple(value * (size - 1) for value, size in zip(self.movable, moving_size)),
        )


@dataclass(frozen=True)
class Transform:
    coefficients: np.ndarray

    @classmethod
    def translation(cls, dx, dy):
        return cls(np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], dtype=np.float64))

    def inverse(self):
        return Transform(np.linalg.inv(self.coefficients))

    def apply_points(self, points):
        points = np.asarray(points, dtype=np.float64)
        return points @ self.coefficients[:2, :2].T + self.coefficients[:2, 2]

    def offset(self):
        return tuple(float(value) for value in self.coefficients[:2, 2])

    def public(self):
        return self.coefficients.round(9).tolist()


def project_landmarks(data):
    values = sequence(data, "对版点", 1, 24)
    landmarks = []
    for index, item in enumerate(values):
        if not isinstance(item, dict):
            raise PressError("每个对版点应包含参考版和移动版的位置。")
        name = item.get("name") or f"点 {index + 1}"
        if not isinstance(name, str) or len(name) > 36:
            raise PressError("对版点名称限 36 字符。")
        landmarks.append(
            Landmark(
                name,
                vector(item.get("reference"), "参考版对版点", 2, 0, 1),
                vector(item.get("movable"), "移动版对版点", 2, 0, 1),
                number(item.get("weight", 1), "对版点权重", 0.05, 30),
            )
        )
    return landmarks


def transform_from_marks(landmarks, ref_size, moving_size, mode):
    points = [mark.in_pixels(ref_size, moving_size) for mark in landmarks]
    reference = np.asarray([point[0] for point in points])
    moving = np.asarray([point[1] for point in points])
    weights = np.array([mark.weight for mark in landmarks])
    if mode == "translation":
        dx, dy = np.average(reference - moving, axis=0, weights=weights)
        return Transform.translation(dx, dy), reference, moving
    if mode == "similarity":
        if len(landmarks) < 2 or len(np.unique(moving, axis=0)) < 2:
            raise PressError("旋转缩放对版至少需要两个不同的对版点。")
        mx, my = moving.T
        matrix = np.zeros((2 * len(mx), 4))
        matrix[0::2] = np.column_stack((mx, -my, np.ones_like(mx), np.zeros_like(mx)))
        matrix[1::2] = np.column_stack((my, mx, np.zeros_like(mx), np.ones_like(mx)))
        row_weights = np.repeat(weights ** 0.5, 2)
        coeff, _, rank, _ = np.linalg.lstsq(matrix * row_weights[:, None], reference.ravel() * row_weights, rcond=None)
        if rank < 4:
            raise PressError("这些对版点不能确定旋转和缩放。")
        a, b, dx, dy = coeff
        if not 0.25 <= np.hypot(a, b) <= 4:
            raise PressError("对版缩放超过可用范围 25%–400%。")
        return Transform(np.array([[a, -b, dx], [b, a, dy], [0, 0, 1]])), reference, moving
    if len(landmarks) < 3:
        raise PressError("仿射对版至少需要三个不共线点。")
    design = np.column_stack((moving, np.ones(len(moving))))
    coef, _, rank, _ = np.linalg.lstsq(design * weights[:, None] ** 0.5, reference * weights[:, None] ** 0.5, rcond=None)
    if rank < 3 or abs(np.linalg.det(coef[:2, :])) < 0.02:
        raise PressError("这些对版点不能确定稳定的仿射变换。")
    scale = np.linalg.svd(coef[:2, :], compute_uv=False)
    if scale.min() < 0.22 or scale.max() > 4:
        raise PressError("仿射伸缩超过工作台校样范围。")
    return Transform(np.vstack((coef.T, (0, 0, 1)))), reference, moving


def map_back(transform, shape):
    inverse = transform.inverse().coefficients
    x, y = extent(shape)
    from_x = inverse[0, 0] * x + inverse[0, 1] * y + inverse[0, 2]
    from_y = inverse[1, 0] * x + inverse[1, 1] * y + inverse[1, 2]
    return from_x, from_y


def warp_plate(mask, transform, shape):
    x, y = map_back(transform, shape)
    return sample_bilinear(mask, x, y)


def warp_image(source, transform, shape):
    opacity = alpha_unit(source)
    unit = source[..., :3].astype(np.float32) / 255
    premultiplied = rgba(unit * opacity[..., None], opacity)
    x, y = map_back(transform, shape)
    sampled = sample_bilinear(premultiplied, x, y)
    a = sampled[..., 3:]
    channels = np.divide(sampled[..., :3], a, out=np.zeros_like(sampled[..., :3]), where=a > 0.000001)
    return np.concatenate((channels, a), axis=-1)


def estimate_translation(reference, moving, max_offset, use):
    ref = 1 - luma(reference)
    mov = 1 - luma(moving)
    ref *= alpha_unit(reference)
    mov *= alpha_unit(moving)
    if use is not None:
        ref *= use
        mov *= use
    mean_ref, mean_mov = float(ref.mean()), float(mov.mean())
    ref -= mean_ref
    mov -= mean_mov
    if ref.std() < 0.0001 or mov.std() < 0.0001:
        raise PressError("图上缺少可自动对齐的纹理。试试手动对版点。")
    reference_frequency = signal.fftconvolve(ref, mov[::-1, ::-1], mode="full")
    height, width = ref.shape
    x_span = min(int(max_offset), width - 1)
    y_span = min(int(max_offset), height - 1)
    if x_span + y_span < 1:
        raise PressError("图版太小，不能估算对版位移。")
    center_x = width - 1
    center_y = height - 1
    candidates = reference_frequency[
        center_y - y_span:center_y + y_span + 1,
        center_x - x_span:center_x + x_span + 1,
    ]
    iy, ix = np.unravel_index(int(np.argmax(candidates)), candidates.shape)
    score = float(candidates[iy, ix] / np.sqrt(np.sum(ref**2) * np.sum(mov**2)))
    return Transform.translation(ix - x_span, iy - y_span), score


def registration_overlay(reference, aligned, mode):
    background = flat_rgb(reference, (0.96, 0.93, 0.88))
    aligned_brightness = flat_rgb(aligned, (0.96, 0.93, 0.88))
    moving_alpha = aligned[..., 3]
    if mode == "split":
        output = background.copy()
        center = output.shape[1] // 2
        output[:, center:] = aligned_brightness[:, center:]
        if center:
            output[:, center - 1:center + 1] = (0.25, 0.48, 0.52)
        return output
    if mode == "multiply":
        return background * aligned_brightness
    a = (1 - luma(reference)) * alpha_unit(reference)
    b = (1 - luma(aligned)) * moving_alpha
    rgb = np.ones(reference.shape[:2] + (3,), dtype=np.float32)
    rgb[..., 0] -= 0.77 * b
    rgb[..., 1] -= 0.55 * b + 0.31 * a
    rgb[..., 2] -= 0.63 * a
    return np.clip(rgb, 0, 1)


def draw_landmarks(image, reference_points, moved_points):
    canvas = to_pil(image).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    for index, (reference, moving) in enumerate(zip(reference_points, moved_points), 1):
        a = tuple(float(value) for value in reference)
        b = tuple(float(value) for value in moving)
        draw.line((a, b), fill=(58, 68, 87), width=2)
        for (x, y), color in ((a, (34, 127, 166)), (b, (206, 83, 54))):
            draw.line((x - 5, y, x + 5, y), fill=color, width=1)
            draw.line((x, y - 5, x, y + 5), fill=color, width=1)
        draw.text((a[0] + 7, a[1] + 3), str(index), fill=(45, 53, 66))
    return canvas


def registration(job):
    settings = job.settings
    reference, moving = job.inputs[:2]
    mode = choose(settings.get("mode", "manual"), {"manual", "translation", "similarity", "affine", "auto"}, "对版方式")
    preview = choose(settings.get("preview", "tint"), {"tint", "split", "multiply"}, "校样显示")
    shape = reference.rgba.shape[:2]
    ref_size = reference.width, reference.height
    moving_size = moving.width, moving.height
    marks = []
    quality = None
    fixed_points = np.empty((0, 2))
    loose_points = np.empty((0, 2))
    if mode == "manual":
        dx = number(settings.get("dx", 0), "水平偏移", -1800, 1800)
        dy = number(settings.get("dy", 0), "垂直偏移", -1800, 1800)
        transform = Transform.translation(dx, dy)
    elif mode == "auto":
        movable = normalize_shape(moving.rgba, *ref_size, "equal")
        focus = selected_mask(shape, job.project["zones"], {"anchor"})
        radius = number(settings.get("radius", 40), "估算搜索幅度", 1, 300)
        transform, quality = estimate_translation(reference.rgba, movable, radius, focus if focus.any() else None)
    else:
        marks = project_landmarks(settings.get("marks", []))
        transform, fixed_points, loose_points = transform_from_marks(marks, ref_size, moving_size, mode)
    aligned = warp_image(moving.rgba, transform, shape)
    merged = registration_overlay(reference.rgba, aligned, preview)
    moved_points = transform.apply_points(loose_points)
    rows = [
        {
            "对版点": mark.name, "目标 x": rounded(point[0]), "目标 y": rounded(point[1]),
            "实到 x": rounded(imprint[0]), "实到 y": rounded(imprint[1]), "余差 px": rounded(np.linalg.norm(point - imprint)),
        }
        for mark, point, imprint in zip(marks, fixed_points, moved_points)
    ]
    x, y = transform.offset()
    summary = {
        "水平移位 px": rounded(x),
        "垂直移位 px": rounded(y),
        "叠合区 %": format_ratio(np.mean((alpha_unit(reference.rgba) > 0.01) & (aligned[..., 3] > 0.01))),
    }
    if quality is not None:
        summary["相关"] = rounded(quality)
    support = np.minimum(alpha_unit(reference.rgba), aligned[..., 3])
    discrepancy = np.abs(luma(reference.rgba) - luma(aligned))
    outputs = [
        photo("registration", "套版对照", draw_landmarks(merged, fixed_points, moved_points), "primary"),
        photo("aligned", "移动版对齐图", aligned),
        photo("difference", "叠合区亮度差", delta_heatmap(discrepancy, 0.65, support > 0.01)),
        json_output("matrix", "坐标变换", {"movingToReference": transform.public()}),
    ]
    if rows:
        outputs.append(csv_output("landmarks", "对版点余差表", rows))
    warnings = ["两张图的有效部分没有交集。"] if not support.any() else []
    return Result(summary, outputs, rows, warnings)
