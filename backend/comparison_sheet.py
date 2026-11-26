from dataclasses import dataclass
from io import BytesIO

import numpy as np
from PIL import Image, ImageDraw

from .artifacts import csv_output, json_output, photo
from .models import Output, PressError, Result, choose, flag, integer, number, rounded, trimmed
from .raster import alpha_unit, image_size, luma, resize_pil_rgba, to_pil


@dataclass(frozen=True)
class ContactCell:
    index: int
    page: int
    x: int
    y: int
    width: int
    height: int


@dataclass
class ContactSheet:
    width: int
    height: int
    border: int
    columns: int
    rows: int
    gap: int
    title: str
    strategy: str
    dpi: float
    label: bool
    background: tuple

    def capacity(self):
        return self.columns * self.rows

    def slots(self, total):
        cell_x = (self.width - 2 * self.border - self.gap * (self.columns - 1)) // self.columns
        cell_y = (self.height - 2 * self.border - self.gap * (self.rows - 1) - self.header()) // self.rows
        if min(cell_x, cell_y) < 30:
            raise PressError("每个校样格位至少需 30 × 30 px。扩大纸面或减少格位。")
        for position in range(total):
            page, cell = divmod(position, self.capacity())
            row, column = divmod(cell, self.columns)
            x = self.border + column * (cell_x + self.gap)
            y = self.border + self.header() + row * (cell_y + self.gap)
            yield ContactCell(position + 1, page + 1, x, y, cell_x, cell_y)

    def header(self):
        return max(26, round(self.height * 0.045))


def read_contact(job):
    settings = job.settings
    dpi = number(settings.get("dpi", 120), "校样纸 DPI", 48, 240)
    paper_width = number(settings.get("width", job.paper.width_mm), "校样纸宽 mm", 35, 460)
    paper_height = number(settings.get("height", job.paper.height_mm), "校样纸高 mm", 35, 460)
    border = number(settings.get("margin", 8), "纸边留宽 mm", 2, min(paper_width, paper_height) / 4)
    gap = number(settings.get("gap", 3), "格间距离 mm", 0, 25)
    width, height = round(paper_width * dpi / 25.4), round(paper_height * dpi / 25.4)
    image_size(width, height)
    title = trimmed(settings.get("label", "INKPROOF / APPROVAL"), "校样页主题", 55, required=False)
    base_paper = tuple(np.rint(job.paper.unit_rgb * 255).astype(int))
    if not flag(settings.get("paper", True), "带纸面颜色"):
        base_paper = (255, 255, 255)
    return ContactSheet(
        width, height,
        round(border * dpi / 25.4),
        integer(settings.get("columns", 2), "每页列数", 1, 4),
        integer(settings.get("rows", 2), "每页行数", 1, 4),
        round(gap * dpi / 25.4),
        title,
        choose(settings.get("scaling", "independent"), {"independent", "uniform", "original"}, "比较缩放策略"),
        dpi, flag(settings.get("captions", True), "标明图号和尺寸"),
        base_paper,
    )


def bounded_scale(box, dimensions):
    return min(box[0] / dimensions[0], box[1] / dimensions[1])


def print_size(target, sheet, slot):
    label_space = 22 if sheet.label else 0
    return max(1, slot.width - 12), max(1, slot.height - label_space - 12)


def common_scale(sheet, slots, images):
    guesses = [bounded_scale(print_size(source, sheet, slot), (source.width, source.height)) for slot, source in zip(slots, images)]
    if sheet.strategy == "uniform":
        return [min(guesses)] * len(guesses)
    if sheet.strategy == "original":
        return [min(scale, 1) for scale in guesses]
    return guesses


def mark_string(value):
    return value.encode("latin-1", errors="replace").decode("latin-1")


def page_header(sheet, page_number, page_count, thumbnail):
    out = Image.new("RGB", (sheet.width, sheet.height), sheet.background)
    pen = ImageDraw.Draw(out)
    y = sheet.border + sheet.header() - 1
    pen.line((sheet.border, y - 4, sheet.width - sheet.border, y - 4), fill=(90, 100, 104), width=1)
    pen.text((sheet.border, sheet.border + 1), mark_string(sheet.title), fill=(47, 56, 60))
    label = f"{page_number:02d}/{page_count:02d}"
    pen.text((sheet.width - sheet.border - 40, sheet.border + 1), label, fill=(47, 56, 60))
    if thumbnail:
        pen.text((sheet.border, y - 17), "Cell numbers match the companion CSV", fill=(88, 87, 80))
    return out


def paint_cell(page, asset, slot, scale, sheet):
    source = (asset.width, asset.height)
    draw = ImageDraw.Draw(page)
    draw.rectangle((slot.x, slot.y, slot.x + slot.width - 1, slot.y + slot.height - 1), outline=(171, 166, 154), width=1)
    width, height = max(1, round(asset.width * scale)), max(1, round(asset.height * scale))
    if width < 1 or height < 1:
        raise PressError("缩放后有校样格无法呈现。")
    shape = width, height
    pic = resize_pil_rgba(to_pil(asset.rgba), shape)
    vertical = slot.height - (22 if sheet.label else 0)
    x = slot.x + (slot.width - width) // 2
    y = slot.y + (vertical - height) // 2
    page.paste(pic, (x, y), pic)
    if sheet.label:
        draw.text((slot.x + 6, slot.y + slot.height - 17), f"{slot.index:02d}    {source[0]} × {source[1]} px", fill=(51, 63, 67))
    return {
        "图号": slot.index,
        "页": slot.page,
        "图稿": asset.label,
        "放置左 px": x,
        "放置上 px": y,
        "版宽 px": width,
        "版高 px": height,
        "放大比例": rounded(scale, 5),
    }


def page_pdf(images, dpi):
    binary = BytesIO()
    first, others = images[0], images[1:]
    first.save(binary, format="PDF", save_all=True, append_images=others, resolution=dpi, quality=93)
    return binary.getvalue()


def create_contact_sheet(job):
    sheet = read_contact(job)
    slots = list(sheet.slots(len(job.inputs)))
    scale = common_scale(sheet, slots, job.inputs)
    amount = slots[-1].page
    canvas = [page_header(sheet, index + 1, amount, True) for index in range(amount)]
    rows = [paint_cell(canvas[slot.page - 1], source, slot, scaler, sheet) for source, slot, scaler in zip(job.inputs, slots, scale)]
    file = page_pdf(canvas, sheet.dpi)
    outputs = [
        photo("page", "校样首页", canvas[0], "primary"),
        Output("proof-pdf", "整套校样 PDF", "application/pdf", file, "package"),
        csv_output("layout-list", "页内图号和原稿", rows),
    ]
    for index, page in enumerate(canvas[1:], 2):
        outputs.append(photo(f"page-{index}", f"校样第 {index} 页", page))
    return Result({
        "纸张页数": amount, "校样图数": len(job.inputs),
        "每页最大图数": sheet.capacity(), "校样 DPI": sheet.dpi,
    }, outputs, rows)


def recover_border(values, thresholds, alpha, margin):
    accepted = (values >= thresholds[0]) & (values <= thresholds[1]) & (alpha > 1 / 255)
    height, width = alpha.shape
    rows = np.count_nonzero(accepted, axis=1)
    columns = np.count_nonzero(accepted, axis=0)
    relevant_rows = np.flatnonzero(rows >= max(1, margin * width))
    relevant_cols = np.flatnonzero(columns >= max(1, margin * height))
    if not len(relevant_rows) or not len(relevant_cols):
        raise PressError("当前阈值和行覆盖没有找到可裁原稿。")
    return int(relevant_cols.min()), int(relevant_rows.min()), int(relevant_cols.max()) + 1, int(relevant_rows.max()) + 1


def extend_box(box, border, size):
    left, top, right, bottom = box
    width, height = size
    return max(0, left - border), max(0, top - border), min(width, right + border), min(height, bottom + border)


def draw_crop_mark(image, crop):
    candidate = to_pil(image).convert("RGBA")
    draw = ImageDraw.Draw(candidate)
    x, y, right, bottom = crop
    draw.rectangle((x, y, max(x, right - 1), max(y, bottom - 1)), outline=(248, 241, 210, 255), width=4)
    draw.rectangle((x, y, max(x, right - 1), max(y, bottom - 1)), outline=(48, 111, 159, 255), width=2)
    return candidate


def fit_content(job):
    settings = job.settings
    source = job.first.rgba
    state = choose(settings.get("criterion", "dark"), {"dark", "light", "coverage"}, "按何种信号认定内容")
    intensity = luma(source)
    alpha = alpha_unit(source)
    selection = 1 - intensity if state == "dark" else intensity if state == "light" else alpha
    low = number(settings.get("below", 0.18), "内容门槛", 0, 1)
    high = number(settings.get("above", 1), "内容信号上限", low, 1)
    minimum = number(settings.get("coverage", 0.009), "一轴最小内容比例", 0, 0.9)
    extra = integer(settings.get("margin", 8), "再次留边 px", 0, 500)
    crop = recover_border(selection, (low, high), alpha, minimum)
    left, top, right, bottom = extend_box(crop, extra, (job.first.width, job.first.height))
    result = source[top:bottom, left:right].copy()
    rows = [{"起 x": left, "起 y": top, "止 x（不含）": right, "止 y（不含）": bottom}]
    return Result({
        "成品宽 px": right - left,
        "成品高 px": bottom - top,
        "原图保留 %": rounded((right - left) * (bottom - top) / (job.first.width * job.first.height) * 100, 2),
    }, [
        photo("cropped", "裁边后原稿", result, "primary"),
        photo("frame", "原图中的裁切框", draw_crop_mark(source, (left, top, right, bottom))),
        json_output("bounds", "可重用裁边坐标", {"source": [job.first.width, job.first.height], "crop": [left, top, right, bottom], "criterion": state}),
        csv_output("crop", "裁边坐标", rows),
    ], rows)
