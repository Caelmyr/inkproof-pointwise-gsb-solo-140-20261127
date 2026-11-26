from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw, ImageOps

from .artifacts import csv_output, json_output, photo, write_package
from .models import Output, PressError, Result, choose, flag, integer, number, rounded
from .raster import image_size, pil_bytes, resize_pil_rgba, to_pil


@dataclass(frozen=True)
class PaperGrid:
    width: float
    height: float
    margin_x: float
    margin_y: float
    gap_x: float
    gap_y: float

    @property
    def safe_width(self):
        return self.width - 2 * self.margin_x

    @property
    def safe_height(self):
        return self.height - 2 * self.margin_y


@dataclass(frozen=True)
class SheetSlot:
    index: int
    row: int
    column: int
    x: float
    y: float
    width: float
    height: float
    turn: bool

    @property
    def box(self):
        return self.x, self.y, self.x + self.width, self.y + self.height

    def report(self):
        return {
            "印位": self.index,
            "行": self.row + 1,
            "列": self.column + 1,
            "左 mm": rounded(self.x),
            "上 mm": rounded(self.y),
            "宽 mm": rounded(self.width),
            "高 mm": rounded(self.height),
            "旋转 °": 90 if self.turn else 0,
        }


@dataclass
class Layout:
    paper: PaperGrid
    slots: list
    copies: int
    mode: str
    marks: str
    resolution: float

    @property
    def length_per_mm(self):
        return self.resolution / 25.4

    def coordinates(self, millimeters):
        return round(millimeters * self.length_per_mm)

    def canvas_size(self):
        return self.coordinates(self.paper.width), self.coordinates(self.paper.height)


def sheet_size_job(job):
    settings = job.settings
    width = number(settings.get("width", job.paper.width_mm), "纸宽 mm", 25, 900)
    height = number(settings.get("height", job.paper.height_mm), "纸高 mm", 25, 900)
    margin_x = number(settings.get("marginX", 8), "左右留边 mm", 0, width / 2 - 0.5)
    margin_y = number(settings.get("marginY", 8), "上下留边 mm", 0, height / 2 - 0.5)
    gap_x = number(settings.get("gapX", 3), "版间横距 mm", 0, 100)
    gap_y = number(settings.get("gapY", 3), "版间纵距 mm", 0, 100)
    return PaperGrid(width, height, margin_x, margin_y, gap_x, gap_y)


def capacity(paper, piece_width, piece_height):
    return (
        int(np.floor((paper.safe_width + paper.gap_x + 1e-8) / (piece_width + paper.gap_x))),
        int(np.floor((paper.safe_height + paper.gap_y + 1e-8) / (piece_height + paper.gap_y))),
    )


def select_grid(paper, width, height, mode):
    columns, rows = capacity(paper, width, height)
    turned_cols, turned_rows = capacity(paper, height, width)
    native = rows * columns
    rotated = turned_rows * turned_cols
    turned = mode == "turned" or (mode == "best" and rotated > native)
    if turned:
        return turned_cols, turned_rows, height, width, True
    return columns, rows, width, height, False


def make_layout(job):
    settings = job.settings
    paper = sheet_size_job(job)
    width = number(settings.get("pieceWidth", 53), "图样宽 mm", 1, 800)
    default_height = width * job.first.height / job.first.width
    height = number(settings.get("pieceHeight", default_height), "图样高 mm", 1, 800)
    requested = integer(settings.get("copies", 6), "印制份数", 1, 120)
    mode = choose(settings.get("orientation", "best"), {"native", "turned", "best"}, "朝向")
    marks = choose(settings.get("marks", "trim"), {"none", "trim", "register"}, "印刷标记")
    resolution = number(settings.get("dpi", 100), "拼版分辨率 DPI", 36, 600)
    placement = choose(settings.get("placement", "center"), {"center", "top-left"}, "纸面位置")
    columns, rows, cell_x, cell_y, turn = select_grid(paper, width, height, mode)
    if columns * rows < 1:
        raise PressError("单张图版超出纸张裁切区。检查纸张和成品尺寸。")
    if columns * rows > 2500:
        raise PressError("此设置在一张纸上超过 2500 个格位。改用更大的成品尺寸。")
    copies = min(requested, columns * rows)
    used_rows = (copies + columns - 1) // columns
    used_cols = min(columns, copies)
    width_used = cell_x * used_cols + paper.gap_x * (used_cols - 1)
    height_used = cell_y * used_rows + paper.gap_y * (used_rows - 1)
    dx = (paper.safe_width - width_used) / 2 if placement == "center" else 0
    dy = (paper.safe_height - height_used) / 2 if placement == "center" else 0
    slots = []
    for index in range(copies):
        row, column = divmod(index, columns)
        slots.append(
            SheetSlot(index + 1, row, column, paper.margin_x + dx + column * (cell_x + paper.gap_x),
                      paper.margin_y + dy + row * (cell_y + paper.gap_y), cell_x, cell_y, turn)
        )
    output = Layout(paper, slots, requested, mode, marks, resolution)
    image_size(*output.canvas_size())
    return output


def fit_piece(image, width, height, mode):
    if mode == "stretch":
        return resize_pil_rgba(image, (width, height))
    if mode == "crop":
        return ImageOps.fit(image.convert("RGBa"), (width, height), Image.Resampling.LANCZOS).convert("RGBA")
    scale = min(width / image.width, height / image.height)
    resized = resize_pil_rgba(image, (max(1, round(image.width * scale)), max(1, round(image.height * scale))))
    plane = Image.new("RGBA", (width, height))
    plane.paste(resized, ((width - resized.width) // 2, (height - resized.height) // 2))
    return plane


def bounded_segments(slot, layout, offset=0.7, length=2.3):
    left, top, right, bottom = slot.box
    for x, x_sign in ((left, -1), (right, 1)):
        for y, y_sign in ((top, -1), (bottom, 1)):
            yield from (
                ((x + x_sign * offset, y), (x + x_sign * (offset + length), y)),
                ((x, y + y_sign * offset), (x, y + y_sign * (offset + length))),
            )


def draw_trims(canvas, layout):
    draw = ImageDraw.Draw(canvas)
    anchor_color = (72, 72, 72, 255)
    for slot in layout.slots:
        horizontal_gap = layout.paper.gap_x if slot.column > 0 else slot.x
        vertical_gap = layout.paper.gap_y if slot.row > 0 else slot.y
        for first, second in bounded_segments(slot, layout):
            ref_x, ref_y = first
            x, y = second
            left, top, right, bottom = slot.box
            crossing = (ref_x < left or ref_x > right) and horizontal_gap < 3.1
            crossing |= (ref_y < top or ref_y > bottom) and vertical_gap < 3.1
            if crossing:
                continue
            coords = [tuple(layout.coordinates(value) for value in point) for point in (first, second)]
            if all(0 <= xx < canvas.width and 0 <= yy < canvas.height for xx, yy in coords):
                draw.line(coords, fill=anchor_color, width=1)


def draw_register_marks(canvas, layout):
    origin = ImageDraw.Draw(canvas)
    r = max(2, layout.coordinates(2))
    margin_x = layout.paper.margin_x / 2
    margin_y = layout.paper.margin_y / 2
    if margin_x < 2.5 or margin_y < 2.5:
        return False
    for mm_x, mm_y in [
        (margin_x, margin_y), (layout.paper.width - margin_x, margin_y),
        (margin_x, layout.paper.height - margin_y), (layout.paper.width - margin_x, layout.paper.height - margin_y),
    ]:
        x, y = layout.coordinates(mm_x), layout.coordinates(mm_y)
        origin.ellipse((x - r, y - r, x + r, y + r), outline=(44, 46, 48, 255), width=1)
        origin.line((x - r * 1.2, y, x + r * 1.2, y), fill=(44, 46, 48, 255), width=1)
        origin.line((x, y - r * 1.2, x, y + r * 1.2), fill=(44, 46, 48, 255), width=1)
    return True


def apply_layout(job, layout, fit, shade):
    width, height = layout.canvas_size()
    canvas = Image.new("RGBA", (width, height), shade)
    source = to_pil(job.first.rgba)
    pieces = {}
    for slot in layout.slots:
        start_x = layout.coordinates(slot.x)
        start_y = layout.coordinates(slot.y)
        end_x = layout.coordinates(slot.x + slot.width)
        end_y = layout.coordinates(slot.y + slot.height)
        key = end_x - start_x, end_y - start_y, slot.turn
        if min(key[:2]) < 1:
            raise PressError("成品格位小于一个有效像素。请提高 DPI 或格位尺寸。")
        if key not in pieces:
            oriented = source.transpose(Image.Transpose.ROTATE_90) if slot.turn else source
            pieces[key] = fit_piece(oriented, *key[:2], fit)
        canvas.alpha_composite(pieces[key], (start_x, start_y))
    marks_ok = True
    if layout.marks == "trim":
        draw_trims(canvas, layout)
    elif layout.marks == "register":
        marks_ok = draw_register_marks(canvas, layout)
    return canvas, marks_ok


def imposition(job):
    layout = make_layout(job)
    fit = choose(job.settings.get("fit", "contain"), {"contain", "crop", "stretch"}, "图样放入格位")
    filled = flag(job.settings.get("paper", True), "带纸面颜色")
    color = tuple(int(value) for value in np.rint(job.paper.unit_rgb * 255))
    shade = color + (255,) if filled else (0, 0, 0, 0)
    canvas, marks_ok = apply_layout(job, layout, fit, shade)
    rows = [slot.report() for slot in layout.slots]
    summary = {
        "实际印位": len(layout.slots),
        "需求份数": layout.copies,
        "版面 DPI": rounded(layout.resolution),
        "幅面 mm": f"{layout.paper.width:g} × {layout.paper.height:g}",
        "尺寸 px": f"{canvas.width} × {canvas.height}",
        "成品占纸 %": rounded(sum(slot.width * slot.height for slot in layout.slots) / (layout.paper.width * layout.paper.height) * 100),
    }
    warnings = []
    if len(layout.slots) < layout.copies:
        warnings.append("当前纸张仅容纳所列格位。其余份数需另开一张纸。")
    if not marks_ok:
        warnings.append("角部留边不足，未放入对版标记。")
    package_png = pil_bytes(canvas, dpi=(layout.resolution, layout.resolution))
    return Result(summary, [
        photo("layout", "拼版仿样", canvas, "primary"),
        Output("sheet", "印刷拼版 PNG", "image/png", package_png, "detail", canvas.width, canvas.height),
        csv_output("slots", "印位毫米坐标", rows),
        json_output("sheet-spec", "纸张和排布设置", {"fit": fit, "marks": layout.marks, "sheet": vars(layout.paper), "dpi": layout.resolution, "slots": rows}),
    ], rows, warnings)


def cut_sections(length, usable, overlap):
    if usable <= overlap:
        raise PressError("页面有效范围须大于重叠量。")
    if length <= usable:
        return [(0, length)]
    hop = usable - overlap
    pages = int(np.ceil((length - overlap) / hop))
    return [(index * hop, min(length, index * hop + usable)) for index in range(pages)]


def sheet_tiles(job):
    paper = sheet_size_job(job)
    settings = job.settings
    millimeters = number(settings.get("finalWidth", 350), "拼接总宽 mm", 5, 2500)
    overlap_mm = number(settings.get("overlap", 8), "拼接重叠 mm", 0, min(paper.safe_width, paper.safe_height) - 0.1)
    dpi = number(settings.get("dpi", 75), "分张 DPI", 36, 300)
    transparent = flag(settings.get("transparent", False), "透明纸面")
    resolution = dpi / 25.4
    source = to_pil(job.first.rgba)
    scaled_width = max(1, round(millimeters * resolution))
    scaled_height = max(1, round(scaled_width * source.height / source.width))
    if max(scaled_width, scaled_height) > 8000 or scaled_width * scaled_height > 9_000_000:
        raise PressError("整版限 8000 像素单边、900 万总像素。减小 DPI 或印制尺寸。")
    page_size = max(1, round(paper.width * resolution)), max(1, round(paper.height * resolution))
    image_size(*page_size)
    left, top = round(paper.margin_x * resolution), round(paper.margin_y * resolution)
    usable_x, usable_y = page_size[0] - 2 * left, page_size[1] - 2 * top
    overlap = round(overlap_mm * resolution)
    x_ranges = cut_sections(scaled_width, usable_x, overlap)
    y_ranges = cut_sections(scaled_height, usable_y, overlap)
    if len(x_ranges) * len(y_ranges) > 20:
        raise PressError("分张一次限 20 页。请换大纸面或减小实际图样。")
    stretched = resize_pil_rgba(source, (scaled_width, scaled_height))
    color = tuple(int(value) for value in np.rint(job.paper.unit_rgb * 255))
    shade = (0, 0, 0, 0) if transparent else color + (255,)
    files = []
    pages = []
    guides = []
    order = 0
    for row, (start_y, end_y) in enumerate(y_ranges, 1):
        for column, (start_x, end_x) in enumerate(x_ranges, 1):
            order += 1
            section = stretched.crop((start_x, start_y, end_x, end_y))
            canvas = Image.new("RGBA", page_size, shade)
            canvas.alpha_composite(section, (left, top))
            key = f"page-{row:02d}-{column:02d}"
            canvas_file = pil_bytes(canvas, dpi=(dpi, dpi))
            pages.append({"页": order, "行": row, "列": column, "源左 px": start_x, "源上 px": start_y, "源右边界 px": end_x, "源下边界 px": end_y})
            if order <= 8:
                guide = canvas.copy()
                guide.thumbnail((400, 400), Image.Resampling.LANCZOS)
                guides.append((f"{row:02d}/{column:02d}", guide))
            files.append((f"{key}.png", canvas_file))
    manifest = {
        "mode": "overlapping-tiles", "paper": vars(paper), "dpi": dpi, "overlapPx": overlap,
        "pageSizePx": page_size, "finalSizePx": [scaled_width, scaled_height], "pages": pages,
    }
    receipt = json_output("settings", "拼接坐标", manifest)
    files.append(("placement.json", receipt.content))
    from .artifacts import tile_panels
    preview = tile_panels(guides, columns=min(4, len(x_ranges)), padding=12, caption_height=19)
    return Result({
        "页数": len(pages),
        "横向页数": len(x_ranges),
        "纵向页数": len(y_ranges),
        "重叠 px": overlap,
        "拼接总宽 mm": round(millimeters, 2),
    }, [
        photo("pages", "分张总览", preview, "primary"),
        Output("package", "完整分张交接 ZIP", "application/zip", write_package(files), "package"),
        csv_output("placement", "各页原图范围", pages),
        receipt,
    ], pages)
