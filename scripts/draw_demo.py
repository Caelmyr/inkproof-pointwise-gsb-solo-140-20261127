from pathlib import Path
import math
import random

from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1] / "demo"
W, H = 740, 560
BLUES = [(32, 59, 89), (39, 75, 108), (55, 98, 130), (78, 123, 151)]
REDS = [(185, 72, 54), (204, 98, 73), (227, 123, 90)]
PAPER = (249, 238, 216)


def poster(revised=False):
    canvas = Image.new("RGB", (W, H), PAPER)
    painter = ImageDraw.Draw(canvas)
    offset = 23 if revised else 0
    painter.rectangle((18, 18, W - 18, H - 18), outline=(160, 135, 114), width=1)
    painter.rectangle((37, 36, W - 37, H - 36), outline=(220, 196, 168), width=1)
    painter.ellipse((478 + offset, 73, 643 + offset, 238), fill=REDS[0])
    for y in range(112, 213, 5):
        dist = y - 155.5
        chord = math.sqrt(max(0, 75**2 - dist**2))
        painter.line((561 + offset, y, 561 + offset + chord, y), fill=REDS[2], width=1)
    relief = [
        (40, 380), (114, 353), (174, 300), (223, 247), (269, 270), (334, 189),
        (386, 225), (415, 190), (485, 295), (572, 250), (630, 310), (700, 335), (700, 454), (40, 454),
    ]
    painter.polygon(relief, fill=BLUES[2])
    lower = [
        (40, 425), (117, 413), (163, 375), (260, 363), (326, 320), (391, 352),
        (457, 314), (481, 323), (559, 393), (622, 369), (700, 391), (700, 467), (40, 467),
    ]
    painter.polygon(lower, fill=BLUES[0])
    for i in range(15):
        x = 45 + 40 * i
        y = 435 + int(math.sin(i / 3) * 21)
        painter.line((x, y, x + 26, y - 6), fill=BLUES[3], width=1)
    for i in range(11):
        y = 43 + 11 * i
        painter.line((58, y, 153, y), fill=(216, 186, 145), width=1)
    painter.text((62, 507), "MOUNTAIN WINDOW", fill=BLUES[0], stroke_width=0)
    painter.text((536, 507), "INK PROOF  /  02" if revised else "INK PROOF  /  01", fill=BLUES[0])
    return canvas


def make_plate(side):
    canvas = Image.new("RGB", (W, H), "white")
    painter = ImageDraw.Draw(canvas)
    xs = [178 + 31 * math.sin(y / 46) + 8 * math.cos(y / 9) for y in range(125, 420)]
    center = [(float(x + 180), y) for x, y in zip(xs, range(125, 420))]
    extra = 4 if side == 1 else -4
    line = [(x + extra, y) for x, y in center]
    if side == 0:
        polygon = [(95, 125)] + line + [(95, 419)]
        painter.polygon(polygon, fill=(17, 18, 19))
        painter.ellipse((162, 185, 279, 307), fill=(80, 80, 80))
        painter.arc((114, 141, 359, 402), 12, 345, fill=(227, 227, 227), width=5)
    else:
        polygon = [(641, 125)] + line + [(641, 419)]
        painter.polygon(polygon, fill=(34, 34, 34))
        for idx in range(9):
            v = idx * 22
            painter.line((414 + v, 144, 413 + v, 399), fill=(174, 174, 174), width=5)
    for x, y in ((70, 78), (671, 78), (70, 465), (671, 465)):
        painter.line((x - 7, y, x + 7, y), fill=(78, 78, 78), width=1)
        painter.line((x, y - 7, x, y + 7), fill=(78, 78, 78), width=1)
    return canvas


def density_chart():
    canvas = Image.new("RGB", (W, H), PAPER)
    pen = ImageDraw.Draw(canvas)
    for i in range(7):
        x = round((W - 1) * (0.10 + 0.80 * i / 6))
        y = round((H - 1) * 0.78)
        level = round(255 * (1 - (i / 6) ** 0.79))
        pen.rectangle((x - 39, y - 39, x + 39, y + 39), fill=(level, level, level))
        pen.text((x - 12, y + 47), f"{i/6*100:.0f}%", fill=BLUES[0])
    for x in range(88, 650):
        shade = int(100 + 68 * math.sin(x / 10) + 25 * math.sin(x / 22))
        pen.line((x, 92, x, 286), fill=(shade, shade, shade))
    pen.rectangle((35, 33, W - 35, H - 33), outline=(150, 126, 110), width=1)
    return canvas


def warm_white():
    canvas = Image.new("RGB", (W, H))
    pixels = canvas.load()
    for y in range(H):
        for x in range(W):
            factor = 0.75 + 0.25 * math.cos((x / W - 0.43) * math.pi) * math.cos((y / H - 0.37) * math.pi)
            pixels[x, y] = tuple(round(channel * factor) for channel in PAPER)
    return canvas


def main():
    images = [
        ("window.png", poster()), ("window-revision.png", poster(True)),
        ("plate-blue.png", make_plate(0)), ("plate-coral.png", make_plate(1)),
        ("density.png", density_chart()), ("paper.png", warm_white()),
    ]
    for file, image in images:
        image.save(ROOT / file, format="PNG", optimize=True)


if __name__ == "__main__":
    main()
