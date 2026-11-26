from dataclasses import dataclass
from itertools import combinations

import numpy as np
from scipy import ndimage

from .artifacts import csv_output, delta_heatmap, json_output, photo, plate, render_swatch_row
from .models import PressError, Result, choose, format_ratio, integer, number, rounded
from .raster import alpha_unit, flat_rgb, srgb_to_linear, linear_to_srgb, tint_coverage, to_lab
from .zones import allowed_mask, weight_map

MAX_PALETTE_PIXELS = 40_000


@dataclass(frozen=True)
class Swatch:
    rgb: tuple
    population: int
    error: float

    @property
    def hex(self):
        return "#" + "".join(f"{channel:02x}" for channel in self.rgb)


def visible_colors(image, zones, alpha_minimum):
    opacity = alpha_unit(image)
    use = (opacity >= alpha_minimum) & (opacity > 0) & allowed_mask(opacity.shape, zones)
    visible = image[..., :3][use]
    importance = weight_map(opacity.shape, zones, {"sample"})
    visible_alpha = opacity[use] * importance[use]
    if not len(visible):
        raise PressError("目前采样区没有可用的不透明颜色。")
    if len(visible) > MAX_PALETTE_PIXELS:
        take = np.linspace(0, len(visible) - 1, MAX_PALETTE_PIXELS, dtype=np.intp)
        return visible[take], visible_alpha[take], int(use.sum())
    return visible, visible_alpha, int(use.sum())


def unique_palette_input(colors, weights):
    packed = ((colors[:, 0].astype(np.int32) << 16) | (colors[:, 1].astype(np.int32) << 8) | colors[:, 2])
    keys, inverse, counts = np.unique(packed, return_inverse=True, return_counts=True)
    unique = np.column_stack((keys >> 16, (keys >> 8) & 255, keys & 255)).astype(np.uint8)
    weighted_counts = np.bincount(inverse, weights=weights, minlength=len(keys))
    return unique, counts, weighted_counts


def seed_swatch_indices(lab, weights, size):
    center = np.average(lab, axis=0, weights=weights)
    scores = np.sum((lab - center) ** 2, axis=1)
    first = int(np.argmin(scores / np.sqrt(weights)))
    selected = [first]
    range_squared = np.sum((lab - lab[first]) ** 2, axis=1)
    for _ in range(size - 1):
        influence = range_squared * np.sqrt(weights)
        influence[selected] = -1
        farthest = int(np.argmax(influence))
        selected.append(farthest)
        np.minimum(range_squared, np.sum((lab - lab[farthest]) ** 2, axis=1), out=range_squared)
    return selected


def describe_clusters(lab, weights, seeds):
    centers = lab[seeds].copy()
    assignment = None
    for _ in range(24):
        differences = np.sum((lab[:, None, :] - centers[None, :, :]) ** 2, axis=-1)
        updated = np.argmin(differences, axis=1)
        if assignment is not None and np.array_equal(updated, assignment):
            break
        assignment = updated
        for cluster in range(len(centers)):
            members = assignment == cluster
            if members.any():
                centers[cluster] = np.average(lab[members], axis=0, weights=weights[members])
    return centers, assignment


def extract_swatches(colors, alpha, size, variant="representative"):
    unique, counts, weights = unique_palette_input(colors, alpha)
    size = min(size, len(unique))
    if variant == "frequent":
        indices = np.argsort(-weights, kind="stable")[:size]
        return [Swatch(tuple(int(n) for n in unique[i]), int(counts[i]), 0.0) for i in indices]
    lab = to_lab(unique / 255)
    seeds = seed_swatch_indices(lab, weights, size)
    centers, labels = describe_clusters(lab, weights, seeds)
    swatches = []
    for index, center in enumerate(centers):
        members = np.flatnonzero(labels == index)
        if not len(members):
            continue
        distance = np.linalg.norm(lab[members] - center, axis=-1)
        closest = members[int(np.argmin(distance))]
        error = float(np.average(distance, weights=weights[members]))
        swatches.append(Swatch(tuple(int(n) for n in unique[closest]), int(counts[members].sum()), error))
    return sorted(swatches, key=lambda swatch: (-swatch.population, swatch.hex))


def sampler(job):
    settings = job.settings
    count = integer(settings.get("count", 5), "取色数", 2, 12)
    alpha = number(settings.get("alpha", 0.3), "最低不透明度", 0, 1)
    variant = choose(settings.get("variant", "representative"), {"representative", "frequent"}, "取色方式")
    colors, opacity, visible = visible_colors(job.first.rgba, job.project["zones"], alpha)
    swatches = extract_swatches(colors, opacity, count, variant)
    rows = [
        {
            "色号": index,
            "墨色": swatch.hex,
            "采样占比 %": format_ratio(swatch.population / len(colors)),
            "采样像素": swatch.population,
            "平均色差": rounded(swatch.error, 2),
        }
        for index, swatch in enumerate(swatches, 1)
    ]
    outputs = [
        photo("swatches", "样色色条", render_swatch_row([swatch.rgb for swatch in swatches]), "primary"),
        csv_output("colors", "样色表", rows),
    ]
    warning = [] if visible == len(colors) else [f"采样区共有 {visible:,} 像素，均匀抽取 {len(colors):,} 像素取色。"]
    return Result({"色样": len(swatches), "有效像素": visible}, outputs, rows, warning)


def ink_attenuation(inks, paper):
    background = np.maximum(srgb_to_linear(paper.unit_rgb), 0.0001)
    proposed = np.stack([np.maximum(srgb_to_linear(ink.unit_rgb), 0.0001) for ink in inks])
    return np.maximum(-np.log(np.minimum(proposed / background, 1)), 0).astype(np.float32)


def mixed_rgb(coverage, inks, paper):
    absorber = ink_attenuation(inks, paper) * np.array([ink.opacity for ink in inks], dtype=np.float32)[:, None]
    linear = srgb_to_linear(paper.unit_rgb) * np.exp(-(coverage @ absorber))
    return linear_to_srgb(linear)


def nearest_ink_tone(target, inks, paper, max_coverage):
    palette = []
    recipes = []
    tones = np.linspace(0, min(1.0, max_coverage), 17, dtype=np.float32)
    for ink_number in range(len(inks)):
        for strength in tones[1:]:
            recipe = np.zeros(len(inks), dtype=np.float32)
            recipe[ink_number] = strength
            recipes.append(recipe)
    recipes.append(np.zeros(len(inks), dtype=np.float32))
    for recipe in recipes:
        palette.append(mixed_rgb(recipe, inks, paper))
    recipes = np.stack(recipes)
    library = to_lab(np.stack(palette))
    flat = to_lab(target.reshape((-1, 3)))
    coefficients = np.empty((len(flat), len(inks)), dtype=np.float32)
    for offset in range(0, len(flat), 4096):
        block = flat[offset:offset + 4096]
        distance = np.sum((block[:, None, :] - library[None, :, :]) ** 2, axis=2)
        coefficients[offset:offset + len(block)] = recipes[np.argmin(distance, axis=1)]
    return coefficients.reshape(target.shape[:2] + (len(inks),))


def cap_coverage(values, limit):
    values = np.clip(values, 0.0, 1.0)
    total = values.sum(axis=-1, keepdims=True)
    ratio = np.divide(limit, total, out=np.ones_like(total), where=total > limit)
    return values * ratio


def mix_inks(target, inks, paper, max_coverage, penalty, use_channel_pairs):
    background = np.maximum(srgb_to_linear(paper.unit_rgb), 0.0001)
    desired = np.maximum(-np.log(np.maximum(srgb_to_linear(target), 0.0001) / background), 0)
    absorbers = ink_attenuation(inks, paper) * np.array([ink.opacity for ink in inks], dtype=np.float32)[:, None]
    if use_channel_pairs and len(inks) > 2:
        settings = [tuple(pair) for pair in combinations(range(len(inks)), 2)]
    else:
        settings = [tuple(range(len(inks)))]
    shape = target.shape[:2]
    full_solution = np.zeros(shape + (len(inks),), dtype=np.float32)
    best_error = np.full(shape, np.inf, dtype=np.float32)
    for indices in settings:
        matrix = absorbers[list(indices)]
        working = np.zeros(shape + (len(indices),), dtype=np.float32)
        lipschitz = max(float(np.linalg.norm(matrix @ matrix.T, ord=2)), 0.001)
        step = 0.9 / lipschitz
        for _ in range(22):
            remainder = working @ matrix - desired
            gradient = remainder @ matrix.T + penalty
            working = cap_coverage(working - step * gradient, max_coverage)
        residual = working @ matrix - desired
        grade = np.sum(residual ** 2, axis=-1) + 2 * penalty * np.sum(working, axis=-1)
        improved = grade < best_error
        best_error[improved] = grade[improved]
        full_solution[improved] = 0
        for recipe_index, ink_index in enumerate(indices):
            full_solution[..., ink_index][improved] = working[..., recipe_index][improved]
    return full_solution


def smooth_coverage(coverage, radius, active, limit):
    if radius <= 0:
        return coverage
    footprint = ndimage.gaussian_filter(active.astype(np.float32), radius, mode="nearest")
    values = ndimage.gaussian_filter(coverage, (radius, radius, 0), mode="nearest")
    normalized = np.divide(values, footprint[..., None], out=np.zeros_like(values), where=footprint[..., None] > 1e-7)
    return cap_coverage(normalized * active[..., None], limit)


def separations(job):
    settings = job.settings
    mode = choose(settings.get("mode", "nearest"), {"nearest", "mix", "pairs"}, "分版方式")
    source = job.first.rgba
    reduce = number(settings.get("smooth", 0), "抑制颗粒", 0, 4)
    ink_limit = number(settings.get("limit", min(job.paper.ink_limit, len(job.inks))), "总墨量上限", 0.1, len(job.inks))
    penalty = number(settings.get("penalty", 0.015), "节省墨量", 0, 0.3)
    visibility = alpha_unit(source)
    active = (visibility > 0) & allowed_mask(source.shape[:2], job.project["zones"])
    target = flat_rgb(source, job.paper.unit_rgb)
    if not active.any():
        raise PressError("没有可分版的有效像素。")
    if mode == "nearest":
        coverage = nearest_ink_tone(target, job.inks, job.paper, ink_limit)
    else:
        coverage = mix_inks(target, job.inks, job.paper, ink_limit, penalty, mode == "pairs")
    coverage *= active[..., None]
    coverage = smooth_coverage(coverage, reduce, active, ink_limit)
    preview = mixed_rgb(coverage, job.inks, job.paper)
    error = np.linalg.norm(to_lab(preview) - to_lab(target), axis=-1)
    outputs = [photo("proof", "专色合成预览", preview, "primary")]
    rows = []
    for index, ink in enumerate(job.inks):
        mark = coverage[..., index]
        outputs.append(plate(f"plate-{index+1}", f"{ink.name} · 墨版", mark))
        outputs.append(photo(f"view-{index+1}", f"{ink.name} · 单色", tint_coverage(mark, ink.unit_rgb, job.paper.unit_rgb)))
        rows.append({"版": index + 1, "墨名": ink.name, "色值": ink.hex, "着墨比例 %": format_ratio((mark > 0.008).mean()), "等效实地 %": format_ratio(mark.mean())})
    outputs += [
        photo("difference", "与原稿的感知色差", delta_heatmap(error, 35, active)),
        csv_output("ink-table", "分版墨量表", rows),
        json_output("recipe", "墨版交接参数", {"mode": mode, "limit": ink_limit, "inks": [ink.public() for ink in job.inks]}),
    ]
    summary = {
        "墨版数": len(job.inks),
        "平均色差": rounded(error[active].mean(), 2),
        "90% 色差": rounded(np.percentile(error[active], 90), 2),
        "最重墨层": rounded(coverage.sum(axis=-1).max()),
    }
    return Result(summary, outputs, rows)


def gray_component(source, neutral_tolerance, floor, removal, strength):
    rgb = source[..., :3].astype(np.float32) / 255
    cmy = 1 - rgb
    common = np.min(cmy, axis=-1)
    chroma = np.max(cmy, axis=-1) - common
    neutral = np.clip((neutral_tolerance - chroma) / max(neutral_tolerance, 1e-9), 0, 1)
    weighted = np.clip((common - floor) / max(1 - floor, 0.001), 0, 1) * neutral
    opacity = alpha_unit(source)
    black = np.clip(weighted * strength, 0, 1) * opacity
    residual = np.clip(cmy - (weighted * removal)[..., None], 0, 1) * opacity[..., None]
    return black, residual


def black_plate(job):
    settings = job.settings
    neutral = number(settings.get("neutral", 0.45), "中性色范围", 0.01, 1)
    floor = number(settings.get("floor", 0.12), "亮部保留", 0, 0.95)
    withdrawal = number(settings.get("withdrawal", 0.65), "彩墨减量", 0, 1)
    strength = number(settings.get("strength", 1), "黑版强度", 0.1, 3.0)
    black, residual = gray_component(job.first.rgba, neutral, floor, withdrawal, strength)
    outputs = [photo("black-preview", "黑版校样", tint_coverage(black, np.asarray([0.12, 0.1, 0.12]), job.paper.unit_rgb), "primary")]
    outputs.append(plate("black", "黑版", black))
    rows = []
    for key, name, channel in (("cyan", "青", 0), ("magenta", "品红", 1), ("yellow", "黄", 2)):
        mark = residual[..., channel]
        outputs.append(plate(key, f"减墨后{name}版", mark))
        rows.append({"分版": name, "等效实地 %": format_ratio(mark.mean()), "峰覆盖 %": format_ratio(mark.max())})
    rows.append({"分版": "黑", "等效实地 %": format_ratio(black.mean()), "峰覆盖 %": format_ratio(black.max())})
    outputs.append(csv_output("weights", "黑版减墨表", rows))
    return Result({"黑版等效实地 %": format_ratio(black.mean()), "亮部分界": floor}, outputs, rows)
