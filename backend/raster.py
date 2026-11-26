from io import BytesIO
import warnings

import numpy as np
from PIL import Image, ImageCms, ImageOps, UnidentifiedImageError
from scipy import ndimage

from .models import MAX_IMAGE_EDGE, MAX_IMAGE_PIXELS, MAX_WORK_EDGE, MAX_WORK_PIXELS, PressError

LUMA = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
REC709 = np.array([
    [0.4124564, 0.3575761, 0.1804375],
    [0.2126729, 0.7151522, 0.0721750],
    [0.0193339, 0.1191920, 0.9503041],
], dtype=np.float32)
WHITE = np.array([0.95047, 1.0, 1.08883], dtype=np.float32)
SUPPORTED_FORMATS = {"PNG", "JPEG", "TIFF", "WEBP", "BMP"}


def image_size(width, height, *, work=True):
    edge = MAX_WORK_EDGE if work else MAX_IMAGE_EDGE
    pixels = MAX_WORK_PIXELS if work else MAX_IMAGE_PIXELS
    if not width or not height or max(width, height) > edge or width * height > pixels:
        raise PressError(f"图像尺寸限 {edge} 像素单边、{pixels:,} 总像素。")


def work_size(width, height):
    factor = min(1.0, MAX_WORK_EDGE / max(width, height), np.sqrt(MAX_WORK_PIXELS / (width * height)))
    return max(1, int(width * factor)), max(1, int(height * factor))


def normalize_image(raw):
    metadata = {}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(raw)) as source:
                file_format = source.format
                if file_format not in SUPPORTED_FORMATS:
                    raise PressError("导入支持 PNG、JPEG、TIFF、WebP 和 BMP。")
                image_size(*source.size, work=False)
                if getattr(source, "n_frames", 1) != 1:
                    raise PressError("一次只导入一张静态图片。请先另存指定页。")
                orientation = int(source.getexif().get(274, 1))
                dpi = source.info.get("dpi")
                source_icc = source.info.get("icc_profile")
                image = ImageOps.exif_transpose(source).convert("RGBA")
                if source_icc:
                    try:
                        input_profile = ImageCms.ImageCmsProfile(BytesIO(source_icc))
                        output_profile = ImageCms.createProfile("sRGB")
                        if source.mode == "CMYK":
                            input_image = ImageOps.exif_transpose(source).convert("CMYK")
                        else:
                            input_image = image.convert("RGB")
                        color = ImageCms.profileToProfile(input_image, input_profile, output_profile, outputMode="RGB")
                        color.putalpha(image.getchannel("A"))
                        image = color
                        metadata["profile"] = "converted-to-sRGB"
                    except (OSError, ValueError, ImageCms.PyCMSError):
                        metadata["profile"] = "unreadable-treated-as-sRGB"
                else:
                    metadata["profile"] = "unembedded-treated-as-sRGB"
                metadata["originalWidth"], metadata["originalHeight"] = image.size
                metadata["orientation"] = orientation
                metadata["mode"] = source.mode
                if isinstance(dpi, (tuple, list)) and len(dpi) == 2:
                    parsed_dpi = tuple(float(value) for value in dpi)
                    if all(np.isfinite(value) and 0 < value <= 10_000 for value in parsed_dpi):
                        metadata["reportedDpi"] = [round(value, 2) for value in parsed_dpi]
                image = resize_pil_rgba(image, work_size(*image.size))
                metadata["workingWidth"], metadata["workingHeight"] = image.size
                metadata["hasTransparency"] = image.getchannel("A").getextrema()[0] < 255
                return image, file_format, metadata
    except PressError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning):
        raise PressError("图片解码前已超出可处理尺寸。") from None
    except (UnidentifiedImageError, SyntaxError, EOFError, OSError, TypeError, ValueError):
        raise PressError("图像无法解码。请重新导出静态图片。") from None


def resize_pil_rgba(image, size):
    if image.size == size:
        return image.copy()
    return image.convert("RGBa").resize(size, Image.Resampling.LANCZOS).convert("RGBA")


def thumbnail_png(image, edge=400):
    factor = min(edge / max(image.size), 1)
    size = tuple(max(1, round(extent * factor)) for extent in image.size)
    return pil_bytes(resize_pil_rgba(image, size))


def pil_bytes(image, image_format="PNG", **options):
    output = BytesIO()
    image.save(output, format=image_format, **options)
    return output.getvalue()


def load_rgba(path):
    with Image.open(path) as image:
        return np.asarray(image.convert("RGBA"), dtype=np.uint8)


def to_pil(data):
    data = np.asarray(data)
    if data.dtype != np.uint8:
        data = np.rint(np.clip(data, 0, 1) * 255).astype(np.uint8)
    return Image.fromarray(data)


def srgb_to_linear(values):
    values = np.clip(np.asarray(values, dtype=np.float32), 0, 1)
    return np.where(values <= 0.04045, values / 12.92, ((values + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(values):
    values = np.clip(np.asarray(values, dtype=np.float32), 0, 1)
    return np.where(values <= 0.0031308, 12.92 * values, 1.055 * values ** (1 / 2.4) - 0.055)


def to_lab(values):
    linear = srgb_to_linear(values)
    xyz = linear @ REC709.T / WHITE
    curves = np.where(xyz > 0.008856, np.cbrt(xyz), xyz * 7.787037 + 16 / 116)
    return np.stack(
        [116 * curves[..., 1] - 16, 500 * (curves[..., 0] - curves[..., 1]), 200 * (curves[..., 1] - curves[..., 2])],
        axis=-1,
    ).astype(np.float32)


def luma(image, *, linear=False):
    rgb = np.asarray(image[..., :3], dtype=np.float32)
    if image.dtype == np.uint8:
        rgb /= 255
    if linear:
        rgb = srgb_to_linear(rgb)
    return rgb @ LUMA


def alpha_unit(image):
    if image.shape[-1] == 3:
        return np.ones(image.shape[:2], dtype=np.float32)
    values = image[..., 3].astype(np.float32)
    return values / 255 if image.dtype == np.uint8 else values


def flat_rgb(image, background=(1, 1, 1)):
    rgb = np.asarray(image[..., :3], dtype=np.float32)
    if image.dtype == np.uint8:
        rgb /= 255
    if image.shape[-1] == 3:
        return rgb
    opacity = alpha_unit(image)[..., None]
    under = srgb_to_linear(background)
    premultiplied = srgb_to_linear(rgb) * opacity
    return linear_to_srgb(premultiplied + under * (1 - opacity))


def rgba(rgb, opacity):
    return np.concatenate((rgb, opacity[..., None]), axis=-1)


def plate_from_raster(image, kind):
    alpha = alpha_unit(image)
    if kind == "alpha":
        return alpha
    if kind == "light":
        return luma(image) * alpha
    if kind == "dark":
        return (1 - luma(image)) * alpha
    return np.maximum(1 - image[..., :3].min(axis=2).astype(np.float32) / 255, 0) * alpha


def ink_mask_as_image(coverage, *, white_means_ink=False):
    return np.clip(coverage if white_means_ink else 1 - coverage, 0, 1)


def tint_coverage(coverage, rgb, background):
    a = np.clip(coverage, 0, 1)[..., None]
    color = srgb_to_linear(rgb) * a + srgb_to_linear(background) * (1 - a)
    return linear_to_srgb(color)


def normalize_shape(image, width, height, mode, *, resampling=Image.Resampling.BILINEAR):
    source = to_pil(image)
    width = int(width)
    height = int(height)
    if width < 1 or height < 1:
        raise PressError("目标图片尺寸无效。")
    if mode == "stretch":
        return np.asarray(source.resize((width, height), resampling))
    if mode == "crop":
        return np.asarray(ImageOps.fit(source, (width, height), resampling))
    if mode == "fit":
        held = ImageOps.contain(source, (width, height), resampling)
        output = Image.new(source.mode, (width, height))
        output.paste(held, ((width - held.width) // 2, (height - held.height) // 2))
        return np.asarray(output)
    if source.size != (width, height):
        raise PressError("所选图版尺寸不同。先对齐尺寸或改用可缩放的匹配方式。")
    return np.asarray(source)


def sample_bilinear(data, x, y, *, outside=0.0):
    coordinates = (np.asarray(y, dtype=np.float32), np.asarray(x, dtype=np.float32))
    if data.ndim == 2:
        return ndimage.map_coordinates(data, coordinates, order=1, mode="constant", cval=outside, prefilter=False)
    return np.stack([sample_bilinear(data[..., index], x, y, outside=outside) for index in range(data.shape[-1])], axis=-1)


def extent(shape):
    y, x = np.indices(shape, dtype=np.float32)
    return x, y


def cast_uint8(array):
    return np.rint(np.clip(array, 0, 1) * 255).astype(np.uint8)
