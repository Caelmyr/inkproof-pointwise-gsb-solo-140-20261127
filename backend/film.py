from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

from .artifacts import csv_output, json_output, photo, tile_panels, write_package
from .models import Output, PressError, Result, choose, format_ratio, integer, number, rounded
from .press import PLATE_KINDS
from .raster import image_size, pil_bytes, plate_from_raster
from .zones import allowed_mask


@dataclass(frozen=True)
class Film:
    dpi: float
    polarity: str
    cutoff: float
    frame: float
    frame_style: str
    orientation: str
    ink_from: str


def read_film(settings):
    return Film(
        number(settings.get("dpi", 300), "出片 DPI", 36, 2400),
        choose(settings.get("polarity", "positive"), {"positive", "negative"}, "胶片正负"),
        number(settings.get("threshold", 0.5), "实地出片门槛", 0.005, 0.995),
        number(settings.get("frame", 4), "边框大小 mm", 0, 40),
        choose(settings.get("frameStyle", "marks"), {"now", "marks", "rim"}, "片角标"),
        choose(settings.get("orientation", "right"), {"right", "mirror", "flip", "rotate"}, "片向"),
        choose(settings.get("inkFrom", "dark"), PLATE_KINDS, "墨量来源"),
    )


def film_orientation(image, mode):
    if mode == "mirror":
        return image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if mode == "flip":
        return image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    if mode == "rotate":
        return image.transpose(Image.Transpose.ROTATE_180)
    return image


def add_film_marks(canvas, radius):
    draw = ImageDraw.Draw(canvas)
    fill = 0
    half = max(1, radius // 2)
    for x, y in ((radius, radius), (canvas.width - radius - 1, radius), (radius, canvas.height - radius - 1), (canvas.width - radius - 1, canvas.height - radius - 1)):
        draw.ellipse((x - half, y - half, x + half, y + half), outline=fill)
        draw.line((x - half - 1, y, x + half + 1, y), fill=fill)
        draw.line((x, y - half - 1, x, y + half + 1), fill=fill)


def draw_film(coverage, film):
    h, w = coverage.shape
    border = round(film.frame * film.dpi / 25.4)
    if min(h, w) <= 0:
        raise PressError("不能从空图出片。")
    image_size(w + 2 * border, h + 2 * border, work=False)
    bitmap = (coverage < film.cutoff).astype(np.uint8) * 255
    art = film_orientation(Image.fromarray(bitmap).convert("1", dither=Image.Dither.NONE), film.orientation)
    result = Image.new("1", (art.width + 2 * border, art.height + 2 * border), color=1)
    result.paste(art, (border, border))
    mark_applied = False
    if film.frame_style == "marks" and border >= 8:
        add_film_marks(result, border // 2)
        mark_applied = True
    elif film.frame_style == "rim" and border >= 4:
        pen = ImageDraw.Draw(result)
        inset = max(1, border // 3)
        pen.rectangle((inset, inset, result.width - inset - 1, result.height - inset - 1), outline=0, width=max(1, border // 6))
        mark_applied = True
    if film.polarity == "negative":
        invert = np.logical_not(np.asarray(result, dtype=bool))
        result = Image.fromarray(invert)
    return result, mark_applied


def export_films(job):
    film = read_film(job.settings)
    rows, previews, files, images, warnings = [], [], [], [], []
    for index, asset in enumerate(job.inputs, 1):
        source = asset.rgba
        plates = plate_from_raster(source, film.ink_from)
        include = allowed_mask(plates.shape, job.project["zones"])
        ink = np.where(include, plates, 0)
        result, marked = draw_film(ink, film)
        key = f"film-{index:02d}"
        binary = pil_bytes(result, dpi=(film.dpi, film.dpi), optimize=True)
        rows.append({
            "片序": index, "图版": asset.label, "文件": key + ".png",
            "宽度 px": result.width, "高度 px": result.height, "图面覆盖 %": format_ratio(np.mean(ink >= film.cutoff)),
            "物理宽度 mm": rounded(result.width * 25.4 / film.dpi, 4),
            "物理高度 mm": rounded(result.height * 25.4 / film.dpi, 4),
        })
        catalog_image = result.convert("RGB")
        catalog_image.thumbnail((640, 640), Image.Resampling.NEAREST)
        previews.append((str(index), catalog_image))
        files.append((key + ".png", binary))
        images.append(Output(key, f"第 {index} 版可出片 PNG", "image/png", binary, "plate", result.width, result.height))
        if not marked and film.frame_style in {"marks", "rim"}:
            warnings.append(f"第 {index} 张片边框尺寸不足，未写片角标。")
    spec = json_output("film-recipe", "出片设置与尺寸", {"film": vars(film), "images": rows})
    files.append(("film-recipe.json", spec.content))
    outputs = [
        photo("films", "出片顺序预览", tile_panels(previews, columns=min(3, len(previews)), caption_height=18), "primary"),
        Output("package", "出片合集 ZIP", "application/zip", write_package(files), "package"),
        csv_output("manifest", "出片墨版清单", rows),
        spec,
    ] + images
    return Result({"片数": len(rows), "胶片 DPI": film.dpi, "成像": "正片" if film.polarity == "positive" else "负片"}, outputs, rows, warnings)


def make_knockout(masks, sequence, reserve=1.0, recovery=0.0, *,
                  wet_pairs=None, pairs=None, forbidden_pairs=None,
                  stops=None, dry_after=None, dry_stops=None,
                  ink_ids=None, protect=True, wet=None, **_ignored):
    """面墨扣空。

    传统四参调用 ``make_knockout(masks, order, reserve, recovery)`` 行为保持
    不变。传入禁配湿叠墨对（``wet_pairs``/``pairs``）与停机点后，会额外保住
    会令禁配湿底重新露出的隔墨必要墨量。
    """
    masks = np.clip(masks, 0, 1).astype(np.float32)
    laid = np.zeros(masks.shape[:2], dtype=np.float32)
    after = masks.copy()
    for index in reversed(sequence):
        plane = masks[..., index]
        cut = np.minimum(1, laid) * reserve
        after[..., index] = np.maximum(plane * (1 - cut), plane * recovery)
        laid = 1 - (1 - laid) * (1 - plane)
    pair_value = wet_pairs if wet_pairs is not None else pairs
    if pair_value is None:
        pair_value = forbidden_pairs
    if pair_value is None and isinstance(wet, dict):
        pair_value = wet.get("pairs", wet.get("wetPairs"))
        stops = stops if stops is not None else wet.get("stops")
        ink_ids = ink_ids if ink_ids is not None else wet.get("inkIds")
    if pair_value is None or not protect:
        return after
    from . import wetstack
    if not isinstance(pair_value, frozenset):
        pair_value = wetstack.parse_wet_pairs(pair_value)
    stop_value = stops if stops is not None else (dry_after if dry_after is not None else dry_stops)
    flags = wetstack.normalise_stops(stop_value, masks.shape[-1])
    floor = wetstack.separator_protection_mask(
        after, list(sequence), flags, pair_value, ink_ids, original=masks,
    )
    return wetstack.apply_separator_floor(after, masks, floor)


def proof_knockouts(job):
    from .models import sequence
    from .press import plane_options, read_wet_config, render_impression
    from .artifacts import delta_heatmap, plate
    from . import wetstack
    settings = job.settings
    reserve = number(settings.get("reserve", 1), "为面墨扣空强度", 0, 1)
    guard = number(settings.get("guard", 0), "底墨最少保留比例", 0, 1)
    total = len(job.inputs)
    order = sequence(settings.get("order", list(range(total))), "叠印顺序", total, total)
    order = [integer(item, "版序", 0, total - 1) for item in order]
    if len(set(order)) != total:
        raise PressError("扣空的版序须每版出现一次。")
    planes = plane_options(job)
    impression = render_impression(planes, job.paper, "opaque", dot_gain=0)
    original = impression.layers
    punched = make_knockout(original, order, reserve, guard)

    wet = read_wet_config(job, planes)
    wet_active = wet["active"]
    flags = None
    floor = np.zeros_like(original)
    restored = np.zeros_like(original)
    protected = punched
    segments = [order]
    if wet_active:
        ink_ids = wet["inkIds"]
        pairs = wet["pairs"]
        auto_stops = bool(settings.get("autoStops", settings.get("planStops", False))) or (
            wet["maxDries"] is not None and wet["stopsInput"] is None
        )
        if wet["stopsInput"] is not None:
            try:
                flags = wetstack.normalise_stops(wet["stopsInput"], total)
            except (ValueError, TypeError) as error:
                raise PressError(str(error)) from None
        elif auto_stops:
            info = wetstack.minimum_stops_for_order(
                original, order, ink_ids=ink_ids, caps=wet["caps"],
                pairs=pairs, expose=wet["expose"],
            )
            flags = info["stops"]
        else:
            # 未指明等干点时按同一趟湿印处理，隔墨保护才不会被停机绕过。
            flags = (False,) * max(0, total - 1)
        segments = wetstack.wet_segments(order, flags)
        protect_on = wet["protect"] is not False and bool(pairs)
        if protect_on:
            floor = wetstack.separator_protection_mask(punched, order, flags, pairs, ink_ids, original=original)
            protected = wetstack.apply_separator_floor(punched, original, floor)
            restored = protected - punched
        else:
            protected = punched

    from .register import Transform
    flat = [(protected[..., index], planes[index][1], Transform.translation(0, 0), planes[index][3]) for index in order]
    printable = render_impression(flat, job.paper, "opaque", dot_gain=0)
    amount = (original - protected).sum(axis=-1)
    outputs = [
        photo("knockouts", "扣空后叠印", printable.visual, "primary"),
        photo("original", "原来各版直印", impression.visual),
        photo("changed", "底墨扣空量", delta_heatmap(amount, 1.0, impression.valid)),
    ]
    if wet_active and bool(restored.max() > 1e-6):
        outputs.append(photo("separator-protect", "隔墨保回量", delta_heatmap(restored.sum(axis=-1), 0.5, impression.valid)))
    rows = []
    segment_of_plane = {}
    for segment_index, segment in enumerate(segments, 1):
        for plane_index in segment:
            segment_of_plane[plane_index] = segment_index
    wet_cut_map = np.zeros(original.shape[:2], dtype=np.float32)
    dry_cut_map = np.zeros(original.shape[:2], dtype=np.float32)
    for i, index in enumerate(order, 1):
        cut_here = original[..., index] - punched[..., index]
        restore_here = restored[..., index]
        later_in_order = order[i:]
        later_in_segment = [other for other in later_in_order if segment_of_plane.get(other) == segment_of_plane.get(index)]
        if wet_active:
            # 有同段后印墨的本版是“同趟湿底”；后印墨都在下一湿段则本版已等干。
            if later_in_segment:
                wet_cut_map += cut_here
            elif later_in_order:
                dry_cut_map += cut_here
        row = {
            "印色顺序": i,
            "原版号": index + 1,
            "墨名": planes[index][3].name,
            "底墨扣空量 %": format_ratio(cut_here.mean()),
            "保留量 %": format_ratio(protected[..., index].mean()),
        }
        if wet_active:
            row["湿段"] = segment_of_plane.get(index, 1)
            if not later_in_order:
                row["同趟湿叠"] = "—（最上面版）"
            elif later_in_segment:
                row["同趟湿叠"] = "是"
            else:
                row["同趟湿叠"] = "否（后续已等干）"
            row["隔墨保回 %"] = format_ratio(restore_here.mean())
        rows.append(row)
        outputs.append(plate(f"knockout-{index+1}", f"第 {index+1} 版 · 扣空", protected[..., index]))
    outputs.append(csv_output("knockout-summary", "扣空前后墨量", rows))
    summary = {"处理版数": len(rows), "扣空总量 %": format_ratio(amount.mean()), "有扣空的像素": int((amount > 1 / 255).sum())}
    warnings = []
    if wet_active:
        protected_pixels = int((restored.sum(axis=-1) > 1 / 255).sum())
        summary.update({
            "等干停机次数": sum(flags) if flags else 0,
            "湿印段数": len(segments),
            "同趟湿底扣空 %": format_ratio(wet_cut_map.mean()),
            "已等干版扣空 %": format_ratio(dry_cut_map.mean()),
            "隔墨保回总量 %": format_ratio(restored.mean()),
            "隔墨保护像素": protected_pixels,
        })
        if protected_pixels:
            warnings.append(f"有 {protected_pixels} 个像素的隔墨片按禁配湿叠要求保住必要墨量，未按扣空设置削掉；其余位置仍按当前扣空处理。")
        else:
            warnings.append("当前湿叠配置下没有需要额外保住的隔墨片；全部按当前扣空设置处理。")
    return Result(summary, outputs, rows, warnings)


# --- 湿叠/隔墨保护的常用名与别名 ---
def make_knockout_wet(masks, sequence, reserve=1.0, recovery=0.0, **wet):
    """带湿底/隔墨保护的扣空；不传湿叠参数时与 make_knockout 完全一致。"""
    from . import wetstack
    after = make_knockout(masks, sequence, reserve, recovery)
    if not wet.get("pairs"):
        return after
    result = wetstack.protected_knockout(
        make_knockout, masks, sequence, reserve, recovery,
        stops=wet.get("stops"), pairs=wet["pairs"], ink_ids=wet.get("ink_ids"),
        protect=wet.get("protect", True),
    )
    return result["protected"]


wet_knockout = make_knockout_wet
protected_knockout = make_knockout_wet


def separator_floor(masks, order, stops=None, pairs=frozenset(), ink_ids=None):
    from . import wetstack
    punched = make_knockout(masks, list(order), 1.0, 0.0)
    return wetstack.separator_protection_mask(
        punched, order, stops if stops is not None else (False,) * (len(order) - 1),
        pairs, ink_ids, original=masks,
    )
