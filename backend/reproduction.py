from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .artifacts import composite_preview, csv_output, delta_heatmap, json_output, photo, plate
from .models import PressError, Result, choose, flag, format_ratio, integer, number, rounded, sequence, vector
from .raster import alpha_unit, flat_rgb, linear_to_srgb, luma, normalize_shape, rgba, srgb_to_linear, to_pil
from .zones import allowed_mask, component_bounds, selected_mask, softened


def neutral_color(item, label):
    return np.asarray(vector(item, label, 3, 0.05, 1), dtype=np.float32)


@dataclass
class LightField:
    signal: np.ndarray
    normalized: np.ndarray
    kernel: float
    useful: np.ndarray
    target: np.ndarray


def channel_baseline(channel, weight, radius):
    density = ndimage.gaussian_filter(weight, radius, mode="reflect")
    brightness = ndimage.gaussian_filter(channel * weight, radius, mode="reflect")
    clean = np.divide(brightness, density, where=density > 0.005, out=np.full_like(brightness, np.nan))
    if not np.isfinite(clean).any():
        raise PressError("参考区没有足够可用的图像点。")
    replace = np.nanmedian(clean)
    return np.where(np.isfinite(clean), clean, replace)


def flat_image_response(neutral, use, radius, neutral_target, statistic):
    adjusted = srgb_to_linear(neutral[..., :3].astype(np.float32) / 255)
    references = []
    for index in range(3):
        channel = adjusted[..., index]
        estimates = channel_baseline(channel, use, radius)
        references.append(estimates)
    field = np.stack(references, axis=-1)
    if statistic == "sampled":
        anchor = adjusted[use > 0]
        target = np.percentile(anchor, 75, axis=0)
    elif statistic == "flat":
        target = srgb_to_linear(neutral_target)
    else:
        value = float(np.median(field @ np.array([0.2126, 0.7152, 0.0722])))
        target = np.array([value, value, value])
    target = np.clip(target, 0.005, 1)
    response = np.clip(field, 0.005, 1)
    return LightField(field, response / target, radius, use > 0, target)


def response_correction(color, light, strength, lower, upper, monochrome):
    image = srgb_to_linear(color[..., :3].astype(np.float32) / 255)
    sensor = light.normalized
    if monochrome:
        sensor = np.einsum("ijk,k->ij", sensor, [0.2126, 0.7152, 0.0722])[..., None]
    correction = np.power(1 / sensor, strength)
    fixed = np.clip(correction, lower, upper)
    transformed = np.clip(image * fixed, 0, 1)
    clipped = np.any((image * fixed > 1), axis=-1)
    return linear_to_srgb(transformed), fixed, clipped


def flatfield(job):
    settings = job.settings
    image = job.first.rgba
    find = job.inputs[1].rgba
    shape = image.shape[:2]
    fit = choose(settings.get("fit", "equal"), {"equal", "fit", "crop", "stretch"}, "参考材质尺寸")
    control = normalize_shape(find, shape[1], shape[0], fit)
    radius = number(settings.get("kernel", 27), "参考平滑尺度 px", 4, 110)
    target = neutral_color(settings.get("neutral", [0.92, 0.92, 0.92]), "目标白")
    reference = choose(settings.get("reference", "sampled"), {"sampled", "flat", "balanced"}, "目标参考")
    strength = number(settings.get("strength", 0.7), "校平强度", 0, 1.8)
    min_factor, max_factor = vector(settings.get("factor", [0.70, 1.6]), "最少和最多增益", 2, 0.25, 4)
    if not min_factor <= 1 <= max_factor:
        raise PressError("允许增益要含 1.0。")
    monochrome = flag(settings.get("mono", False), "只校正整体亮度")
    control_alpha = alpha_unit(control)
    permitted = allowed_mask(shape, job.project["zones"])
    samples = (control_alpha > 0.4) & permitted
    if not samples.any():
        raise PressError("参考原片缺少可用的白底像素。")
    field = flat_image_response(control, samples.astype(np.float32) * control_alpha, radius, target, reference)
    corrected, amount, lost_whites = response_correction(image, field, strength, min_factor, max_factor, monochrome)
    replace = (alpha_unit(image) > 0) & ~selected_mask(shape, job.project["zones"], {"protect"})
    unit = image[..., :3].astype(np.float32) / 255
    new = np.where(replace[..., None], corrected, unit)
    affected = np.linalg.norm(new - unit, axis=-1) > 1 / 255
    field_image = np.clip(field.normalized, 0, 1)
    visible = alpha_unit(image)
    if not replace.any():
        raise PressError("当前图版的可处理位置都已设为保护。")
    output = photo("corrected", "修正照明后的原稿", rgba(new, visible), "primary")
    outputs = [
        output,
        photo("illumination-field", "参考照明场（较暗表示校正量更大）", field_image),
        photo("affected", "亮度变化", delta_heatmap(np.abs(luma(new) - luma(unit)), 0.28, replace)),
        plate("limit", "校正至白饱和的位置", lost_whites & replace),
    ]
    rows = []
    for position, name in enumerate(("红", "绿", "蓝")):
        index = 0 if monochrome else position
        values = amount[..., index][replace]
        rows.append({
            "分量": name, "低增益": rounded(np.percentile(values, 10), 4),
            "中位增益": rounded(np.median(values), 4), "高增益": rounded(np.percentile(values, 90), 4),
            "线性目标样值": rounded(field.target[position], 5),
        })
    outputs.append(csv_output("controls", "通道照明修正", rows))
    summary = {
        "参考白有效 %": format_ratio(samples.mean()),
        "像素变化": int(affected.sum()),
        "修正白饱和 px": int((lost_whites & replace).sum()),
    }
    return Result(summary, outputs, rows)


@dataclass(frozen=True)
class GrainTargets:
    max_region: int
    threshold: float
    sign: str
    size: int
    strength: float


def read_grain_targets(settings):
    return GrainTargets(
        integer(settings.get("area", 24), "最大微粒像素", 1, 3000),
        number(settings.get("threshold", 0.22), "颗粒反差", 0.02, 0.99),
        choose(settings.get("target", "dark"), {"dark", "light", "both"}, "颗粒明暗"),
        integer(settings.get("radius", 2), "上下文半径 px", 1, 8),
        number(settings.get("strength", 1), "移除强度", 0.01, 1),
    )


def chroma_component(image):
    source = image[..., :3].astype(np.float32) / 255
    low = source.min(axis=-1)
    span = source.max(axis=-1) - low
    return np.clip(span / np.maximum(1e-5, 1 - low), 0, 1)


def grain_candidates(gray, controls, support):
    local = ndimage.median_filter(gray, size=2 * controls.size + 1, mode="mirror")
    gap = local - gray
    if controls.sign == "dark":
        found = gap > controls.threshold
    elif controls.sign == "light":
        found = gap < -controls.threshold
    else:
        found = np.abs(gap) > controls.threshold
    targets = found & support
    connected, count = ndimage.label(targets)
    size = np.bincount(connected.ravel(), minlength=count + 1)
    use = size <= controls.max_region
    use[0] = False
    return connected, use, local, gap


def neighborhood_reconstruct(source, support):
    channels = np.asarray(source[..., :3], dtype=np.float32) / 255
    if not support.any():
        raise PressError("处理后没有可沿用的颜色像素。")
    if support.all():
        return channels
    nearest = ndimage.distance_transform_edt(~support, return_distances=False, return_indices=True)
    return channels[nearest[0], nearest[1]]


def clean_grain(job):
    settings = job.settings
    controls = read_grain_targets(settings)
    source = job.first.rgba
    quality_limit = number(settings.get("chromaProtect", 0.52), "高彩保护门槛", 0, 1)
    feather = number(settings.get("feather", 0), "清除边缘羽化 px", 0, 10)
    opacity = alpha_unit(source)
    should_process = (opacity >= 0.2) & allowed_mask(opacity.shape, job.project["zones"])
    protect = selected_mask(opacity.shape, job.project["zones"], {"protect"}) | (chroma_component(source) >= quality_limit)
    gray = luma(source)
    components, keep, local, gap = grain_candidates(gray, controls, should_process & ~protect)
    repair = keep[components]
    target = neighborhood_reconstruct(source, should_process & ~repair)
    old = source[..., :3].astype(np.float32) / 255
    mask = softened(repair, feather) * controls.strength if repair.any() else np.zeros_like(gray)
    mask[~should_process | protect] = 0
    output = rgba(old * (1 - mask[..., None]) + target * mask[..., None], opacity)
    outline = composite_preview(flat_rgb(source, job.paper.unit_rgb), [(repair, (216, 86, 67), 0.7)])
    rows = component_bounds(repair, limit=120)
    return Result({
        "候选微粒": int(keep.sum()), "清除 px": int(repair.sum()), "保护区 px": int(protect.sum()),
        "平均微粒反差": rounded(np.abs(gap[repair]).mean(), 4) if repair.any() else 0,
    }, [
        photo("restored", "去微粒后的原稿", output, "primary"),
        photo("spot-map", "选中的微粒位置", outline),
        photo("context", "局部亮度参考", local),
        plate("mask", "修正掩膜", mask),
        csv_output("defects", "待复核微粒", rows),
    ], rows)


def line_basis(settings):
    corners = sequence(settings.get("corners", [[0.10, 0.12], [0.93, 0.08], [0.88, 0.90], [0.12, 0.94]]), "四角位置", 4, 4)
    return np.asarray([vector(corner, "校正角点", 2, 0, 1) for corner in corners])


def cross_product(a, b):
    return a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]


def validate_quad(corners):
    distinct = len(np.unique(corners, axis=0))
    steps = np.roll(corners, -1, axis=0) - corners
    turn = cross_product(steps, np.roll(steps, -1, axis=0))
    if distinct != 4 or np.any(turn <= 1e-6):
        raise PressError("按纸面左上、右上、右下、左下标出四个不同且围成凸形的角。")
    if np.min(np.linalg.norm(steps, axis=-1)) < 0.01:
        raise PressError("两相邻角太近，不能稳定展开。")


def perspective_terms(destination, source):
    design, answers = [], []
    for ((x, y), (u, v)) in zip(destination, source):
        design.append([x, y, 1, 0, 0, 0, -u * x, -u * y])
        design.append([0, 0, 0, x, y, 1, -v * x, -v * y])
        answers.extend((u, v))
    try:
        return np.linalg.solve(np.array(design), np.array(answers))
    except np.linalg.LinAlgError:
        raise PressError("四角不能确定透视展开。") from None


def draw_original_quad(source, corners):
    canvas = to_pil(source).convert("RGBA")
    layer = Image.new("RGBA", canvas.size)
    draw = ImageDraw.Draw(layer)
    points = [tuple(float(v) for v in point) for point in corners]
    draw.line(points + [points[0]], fill=(51, 113, 152, 210), width=3)
    for index, (x, y) in enumerate(points, 1):
        draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill=(237, 91, 58, 250))
        draw.text((x + 5, y + 5), str(index), fill=(40, 67, 80, 255), stroke_width=1, stroke_fill="white")
    return Image.alpha_composite(canvas, layer)


def square_document(job):
    from .raster import image_size
    settings = job.settings
    original = job.first.rgba
    corners = line_basis(settings)
    validate_quad(corners)
    coordinates = corners * np.array([job.first.width - 1, job.first.height - 1])
    side_w = np.linalg.norm(coordinates[1] - coordinates[0]) + np.linalg.norm(coordinates[2] - coordinates[3])
    side_h = np.linalg.norm(coordinates[3] - coordinates[0]) + np.linalg.norm(coordinates[2] - coordinates[1])
    suggested_width = max(20, int(round(side_w / 2)))
    suggested_height = max(20, int(round(side_h / 2)))
    width = integer(settings.get("width", suggested_width), "校正后宽度 px", 12, 1800)
    height = integer(settings.get("height", suggested_height), "校正后高度 px", 12, 1800)
    image_size(width, height)
    destination = np.array([[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]])
    coeff = perspective_terms(destination, coordinates)
    kernel = choose(settings.get("sample", "bicubic"), {"bicubic", "bilinear"}, "透视采样")
    interpolation = Image.Resampling.BICUBIC if kernel == "bicubic" else Image.Resampling.BILINEAR
    edge = to_pil(original).convert("RGBa").transform((width, height), Image.Transform.PERSPECTIVE, coeff, interpolation)
    restored = edge.convert("RGBA")
    rows = [
        {"角序": index, "原稿 x": rounded(before[0]), "原稿 y": rounded(before[1]), "展开 x": int(after[0]), "展开 y": int(after[1])}
        for index, (before, after) in enumerate(zip(coordinates, destination), 1)
    ]
    return Result({
        "展开宽度 px": width, "展开高度 px": height,
        "宽高比": rounded(width / height, 4),
    }, [
        photo("rectified", "透视拉正的原稿", restored, "primary"),
        photo("corners", "原稿角点", draw_original_quad(original, coordinates)),
        csv_output("points", "四角对应关系", rows),
        json_output("sampling", "从目标到源稿的透视采样参数", {"inverse": coeff.round(10).tolist(), "output": [width, height]}),
    ], rows)
