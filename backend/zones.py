from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage

from .models import PressError, choose, mapping, number, sequence, trimmed, vector


@dataclass(frozen=True)
class Zone:
    name: str
    kind: str
    role: str
    points: tuple
    weight: float

    def scaled_points(self, width, height):
        return [(max(0, min(width - 1, round(x * (width - 1)))), max(0, min(height - 1, round(y * (height - 1))))) for x, y in self.points]

    def pixel_mask(self, width, height):
        image = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(image)
        points = self.scaled_points(width, height)
        if self.kind in ("rect", "ellipse"):
            a, b = points
            left, right = sorted((a[0], b[0]))
            top, bottom = sorted((a[1], b[1]))
            if self.kind == "rect":
                draw.rectangle((left, top, right, bottom), fill=255)
            else:
                draw.ellipse((left, top, right, bottom), fill=255)
        elif self.kind == "polygon":
            draw.polygon(points, fill=255)
        else:
            a, b = points
            radius = max(1, round(np.hypot(a[0] - b[0], a[1] - b[1])))
            draw.ellipse((a[0] - radius, a[1] - radius, a[0] + radius, a[1] + radius), fill=255)
        return np.asarray(image) > 0

    def public(self):
        return {
            "name": self.name,
            "kind": self.kind,
            "role": self.role,
            "points": [list(point) for point in self.points],
            "weight": self.weight,
        }


def read_zone(value, index):
    value = mapping(value, f"第 {index + 1} 个区域")
    kind = choose(value.get("kind", "rect"), {"rect", "ellipse", "polygon", "circle"}, "区域形状")
    points = sequence(value.get("points"), "区域点", 3 if kind == "polygon" else 2, 32 if kind == "polygon" else 2)
    normalized = tuple(vector(point, "区域坐标", 2, 0, 1) for point in points)
    if len(set(normalized)) < (3 if kind == "polygon" else 2):
        raise PressError("区域点重叠，重新在图上标定。")
    if kind in {"rect", "ellipse"} and any(a == b for a, b in zip(*normalized)):
        raise PressError("区域宽度和高度都须大于零。")
    if kind == "polygon":
        next_points = normalized[1:] + normalized[:1]
        area = sum(a[0] * b[1] - a[1] * b[0] for a, b in zip(normalized, next_points))
        if abs(area) < 1e-8:
            raise PressError("多边形须围出可见面积。")
    return Zone(
        trimmed(value.get("name", f"区 {index + 1}"), "区域名称", 30),
        kind,
        choose(value.get("role", "sample"), {"sample", "protect", "exclude", "warning", "anchor", "line", "blank"}, "区域用途"),
        normalized,
        number(value.get("weight", 1), "区域权重", 0.05, 12),
    )


def read_zones(values):
    values = sequence(values, "工作区", 0, 60)
    zones = [read_zone(value, i) for i, value in enumerate(values)]
    if len({zone.name.casefold() for zone in zones}) != len(zones):
        raise PressError("区域名称重复。")
    return zones


def selected_mask(shape, zones, roles):
    mask = np.zeros(shape, dtype=bool)
    for zone in zones:
        if zone.role in roles:
            mask |= zone.pixel_mask(shape[1], shape[0])
    return mask


def allowed_mask(shape, zones):
    includes = [zone for zone in zones if zone.role == "sample"]
    allowed = selected_mask(shape, includes, {"sample"}) if includes else np.ones(shape, dtype=bool)
    return allowed & ~selected_mask(shape, zones, {"exclude"})


def weight_map(shape, zones, roles, initial=1.0):
    weights = np.full(shape, initial, dtype=np.float32)
    for zone in zones:
        if zone.role in roles:
            region = zone.pixel_mask(shape[1], shape[0])
            weights[region] *= zone.weight
    return np.clip(weights, 0.001, 100)


def softened(mask, pixels):
    if pixels <= 0:
        return mask.astype(np.float32)
    inside = ndimage.distance_transform_edt(mask)
    outside = ndimage.distance_transform_edt(~mask)
    return np.clip((inside - outside) / (2 * pixels) + 0.5, 0, 1).astype(np.float32)


def component_bounds(mask, *, diagonal=False, limit=60):
    if limit < 1:
        return []
    structure = ndimage.generate_binary_structure(2, 2 if diagonal else 1)
    labels, count = ndimage.label(mask, structure)
    if not count:
        return []
    objects = ndimage.find_objects(labels)
    populations = np.bincount(labels.ravel(), minlength=count + 1)
    order = sorted(range(1, count + 1), key=lambda index: (-int(populations[index]), index))
    return [
        {
            "left": int(objects[index - 1][1].start),
            "top": int(objects[index - 1][0].start),
            "right": int(objects[index - 1][1].stop - 1),
            "bottom": int(objects[index - 1][0].stop - 1),
            "pixels": int(populations[index]),
        }
        for index in order[:limit]
    ]


def trace_points(value, width, height, *, default=None):
    if value is None:
        value = default
    value = sequence(value, "量线路径", 2, 32)
    points = [vector(point, "取点坐标", 2, 0, 1) for point in value]
    points = [(x * (width - 1), y * (height - 1)) for x, y in points]
    if any(a == b for a, b in zip(points, points[1:])):
        raise PressError("量线上相邻取点不能重叠。")
    return points


def walk_polyline(points, step=1.0, maximum=8000):
    sizes = np.array([np.hypot(x1 - x0, y1 - y0) for (x0, y0), (x1, y1) in zip(points, points[1:])])
    cumulative = np.concatenate([[0.0], sizes.cumsum()])
    length = cumulative[-1]
    count = min(maximum, max(2, int(np.ceil(length / step)) + 1))
    distance = np.linspace(0, length, count, dtype=np.float32)
    x = np.interp(distance, cumulative, [point[0] for point in points])
    y = np.interp(distance, cumulative, [point[1] for point in points])
    return x, y, distance
