from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import math
import re

import numpy as np

HEX = re.compile(r"#[0-9a-fA-F]{6}\Z")
IDENTIFIER = re.compile(r"[a-z][a-z0-9_-]{0,47}\Z")
MAX_IMAGE_EDGE = 6000
MAX_IMAGE_PIXELS = 12_000_000
MAX_WORK_EDGE = 1800
MAX_WORK_PIXELS = 2_100_000
MAX_UPLOAD_BYTES = 24 * 1024**2


class PressError(ValueError):
    def __init__(self, message: str, status: int = 400):
        super().__init__(message)
        self.status = status


@dataclass(frozen=True)
class Asset:
    id: str
    project_id: str
    title: str
    width: int
    height: int
    format: str
    source_hash: str
    image_hash: str
    thumbnail_hash: str
    created_at: str
    source_size: int
    metadata: dict
    parent_run: str | None = None

    @classmethod
    def from_row(cls, row, metadata):
        values = dict(row)
        return cls(**values, metadata=metadata)

    def public(self):
        return {
            "id": self.id,
            "title": self.title,
            "width": self.width,
            "height": self.height,
            "format": self.format,
            "sourceHash": self.source_hash,
            "createdAt": self.created_at,
            "sourceSize": self.source_size,
            "metadata": self.metadata,
            "parentRun": self.parent_run,
            "image": f"/api/assets/{self.id}/image",
            "source": f"/api/assets/{self.id}/source",
            "thumbnail": f"/api/assets/{self.id}/thumb",
        }


@dataclass(frozen=True)
class Ink:
    name: str
    hex: str
    opacity: float = 0.86
    cost: float = 1.0
    pickup: float = 0.5

    @property
    def rgb(self):
        return tuple(int(self.hex[1 + i:3 + i], 16) for i in (0, 2, 4))

    @property
    def unit_rgb(self):
        return np.asarray(self.rgb, dtype=np.float32) / 255

    def public(self):
        return {
            "name": self.name,
            "hex": self.hex,
            "opacity": self.opacity,
            "cost": self.cost,
            "pickup": self.pickup,
        }


@dataclass(frozen=True)
class Paper:
    color: str
    width_mm: float
    height_mm: float
    dot_gain: float
    ink_limit: float

    @property
    def unit_rgb(self):
        return np.asarray(read_rgb(self.color, "纸色"), dtype=np.float32) / 255

    def public(self):
        return {
            "color": self.color,
            "widthMm": self.width_mm,
            "heightMm": self.height_mm,
            "dotGain": self.dot_gain,
            "inkLimit": self.ink_limit,
        }


DEFAULT_INKS = (
    Ink("群青", "#27456c", 0.92, 1.20),
    Ink("珊瑚", "#c25446", 0.86, 1.00),
    Ink("薑黄", "#dba93a", 0.88, 1.10),
    Ink("墨黑", "#332c33", 0.92, 1.00),
)
DEFAULT_PAPER = Paper("#f6efe2", 210.0, 297.0, 0.08, 2.15)


@dataclass(frozen=True)
class Output:
    key: str
    label: str
    mime: str
    content: bytes
    role: str = "detail"
    width: int | None = None
    height: int | None = None

    @property
    def suffix(self):
        return {
            "image/png": "png",
            "image/jpeg": "jpg",
            "application/json": "json",
            "text/csv": "csv",
            "application/zip": "zip",
            "application/pdf": "pdf",
        }[self.mime]

    def validate(self):
        if not IDENTIFIER.fullmatch(self.key):
            raise RuntimeError(f"非法产物标识 {self.key!r}")
        if self.role not in {"primary", "detail", "plate", "report", "package"}:
            raise RuntimeError(f"非法产物类别 {self.role!r}")
        if not isinstance(self.content, bytes) or not self.content:
            raise RuntimeError(f"产物为空 {self.key!r}")
        if self.mime.startswith("image/") and (
            self.width is None or self.height is None or min(self.width, self.height) <= 0
        ):
            raise RuntimeError(f"图像产物尺寸无效 {self.key!r}")


@dataclass
class Result:
    summary: dict[str, Any]
    outputs: list[Output]
    table: list[dict] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    def validate(self):
        keys = set()
        primary = 0
        for output in self.outputs:
            output.validate()
            if output.key in keys:
                raise RuntimeError(f"产物标识冲突 {output.key!r}")
            keys.add(output.key)
            primary += int(output.role == "primary")
        if primary != 1:
            raise RuntimeError("操作必须正好提供一张主要结果图")


@dataclass(frozen=True)
class NamedRaster:
    label: str
    rgba: np.ndarray
    asset: Asset

    @property
    def width(self):
        return int(self.rgba.shape[1])

    @property
    def height(self):
        return int(self.rgba.shape[0])


@dataclass
class Job:
    project: dict
    operation: str
    inputs: list[NamedRaster]
    settings: dict
    data_dir: Path

    @property
    def first(self):
        return self.inputs[0]

    @property
    def inks(self):
        return self.project["inks"]

    @property
    def paper(self):
        return self.project["paper"]


def mapping(value, label):
    if not isinstance(value, Mapping):
        raise PressError(f"{label}应为一组字段。")
    return value


def trimmed(value, label, limit=80, *, required=True):
    if not isinstance(value, str):
        raise PressError(f"{label}应为文字。")
    text = value.strip()
    if required and not text:
        raise PressError(f"填写{label}。")
    if len(text) > limit or any(ord(char) < 32 for char in text):
        raise PressError(f"{label}限 {limit} 个字符，不能含控制字符。")
    return text


def number(value, label, minimum, maximum):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise PressError(f"{label}应为数字。")
    value = float(value)
    if not math.isfinite(value) or not minimum <= value <= maximum:
        raise PressError(f"{label}须在 {minimum}–{maximum} 范围。")
    return value


def integer(value, label, minimum, maximum):
    value = number(value, label, minimum, maximum)
    if not value.is_integer():
        raise PressError(f"{label}应为整数。")
    return int(value)


def flag(value, label):
    if not isinstance(value, bool):
        raise PressError(f"{label}应为开关。")
    return value


def choose(value, allowed, label):
    if not isinstance(value, str) or value not in allowed:
        raise PressError(f"{label}超出可选范围。")
    return value


def vector(value, label, size, low, high):
    if not isinstance(value, (list, tuple)) or len(value) != size:
        raise PressError(f"{label}须包含 {size} 个数。")
    return tuple(number(item, label, low, high) for item in value)


def sequence(value, label, minimum, maximum):
    if not isinstance(value, (list, tuple)) or not minimum <= len(value) <= maximum:
        raise PressError(f"{label}须包含 {minimum}–{maximum} 项。")
    return value


def read_hex(value, label):
    if not isinstance(value, str) or not HEX.fullmatch(value):
        raise PressError(f"{label}须使用 #RRGGBB 色值。")
    return value.lower()


def read_rgb(value, label):
    value = read_hex(value, label)
    return tuple(int(value[i:i + 2], 16) for i in (1, 3, 5))


def read_ink(value, index):
    value = mapping(value, f"第 {index} 色")
    pickup_value = value.get("pickup")
    if pickup_value is None:
        pickup_value = value.get("pickupCap", value.get("lift", value.get("liftCap", 0.5)))
    if pickup_value is None:
        pickup_value = 0.5
    return Ink(
        trimmed(value.get("name"), f"第 {index} 色墨名", 28),
        read_hex(value.get("hex"), f"第 {index} 色"),
        number(value.get("opacity", 0.86), "墨层不透明度", 0.06, 1),
        number(value.get("cost", 1.0), "墨量系数", 0.1, 10),
        number(pickup_value, "带墨上限", 0, 4),
    )


def read_inks(values):
    inks = tuple(read_ink(value, i) for i, value in enumerate(sequence(values, "专色", 1, 6), 1))
    if len({ink.name.casefold() for ink in inks}) != len(inks):
        raise PressError("专色名称不能重复。")
    return inks


def read_paper(value):
    value = mapping(value, "纸张")
    return Paper(
        read_hex(value.get("color", DEFAULT_PAPER.color), "纸色"),
        number(value.get("widthMm", DEFAULT_PAPER.width_mm), "纸宽", 25, 900),
        number(value.get("heightMm", DEFAULT_PAPER.height_mm), "纸高", 25, 900),
        number(value.get("dotGain", DEFAULT_PAPER.dot_gain), "网点扩张", -0.35, 0.50),
        number(value.get("inkLimit", DEFAULT_PAPER.ink_limit), "墨层上限", 0.1, 6),
    )


def format_ratio(value):
    return round(float(value) * 100, 2)


def rounded(value, digits=3):
    return round(float(value), digits)


def distinct_ids(values, label, minimum, maximum):
    values = sequence(values, label, minimum, maximum)
    if any(not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{32}", value) for value in values):
        raise PressError(f"{label}含无效图号。")
    if len(set(values)) != len(values):
        raise PressError(f"{label}不能重复选择同一图。")
    return list(values)
