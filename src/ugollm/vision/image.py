"""Images prepared for the Qwen3-VL encoder as llama.cpp's mtmd prepares them (docs/08-vision.md, sections 3 and 9.2).

- **Source:** a `data:` URL holding a PNG or a JPEG (decision 4). The server never fetches anything.
- **Decoding:** Pillow, then 8-bit RGB the way llama.cpp's decoder makes it (stb_image's `stbi_load_from_memory(...,
  3)`): alpha dropped without compositing, gray copied to the three channels, palettes expanded, 16-bit samples
  cut to their high byte. EXIF orientation is not applied, by either. A PNG gives the same pixels as llama.cpp; a
  JPEG may not, since the two JPEG decoders differ (section 17 measures the gap).
- **Size:** llama.cpp's `calc_size_preserved_ratio` for the `qwen3vl_merger` projector, computed in float32 as there:
  each side rounded to a multiple of 32 pixels (half to even), then scaled into the token bounds, 64 to 16,384
  tokens of 32x32 pixels (decision 3). An image whose sides differ by more than 200 times is refused, as the model's
  own processor refuses it (`smart_resize`); llama.cpp has no such check and can then exceed the token bound.
- **Resize:** Pillow's bicubic, which llama.cpp's resize ports (`mtmd-image.cpp`, `resize_pillow`).
- **Normalisation:** `(x / 255 - 0.5) / 0.5` in float32, in llama.cpp's order of operations.

`tools/vision_pixels.py` holds all of this against llama.cpp's own code, and `tests/test_vision_image.py` keeps it
there. Pillow is imported only when an image is decoded or resized.
"""

from __future__ import annotations

import base64
import binascii
import hashlib
import io
import re
from dataclasses import dataclass
from typing import Any

import numpy as np

FACTOR = 32  # pixels per token side: 16-pixel patches merged 2x2
MIN_TOKENS = 64  # decision 3
MAX_TOKENS = 16_384
MAX_RATIO = 200  # the model's processor refuses images whose sides differ more than this (Qwen2-VL's smart_resize)
MEAN = STD = 0.5  # both mmproj files' image_mean and image_std, on every channel
FORMATS = ("PNG", "JPEG")
MEDIA_TYPES = ("image/png", "image/jpeg", "image/jpg")
_DATA_URL = re.compile(r"data:([^,;]*)((?:;[^,;]*)*),", re.IGNORECASE)


class ImageError(ValueError):
    """An image the server cannot take; the message says why, for a 400."""


@dataclass(frozen=True)
class Picture:
    """An image resized for the encoder: `pixels` (H, W, 3) uint8, H and W multiples of 32."""

    pixels: np.ndarray
    digest: bytes  # sha256 of the size and the pixels: the image's identity

    @property
    def grid(self) -> tuple[int, int]:
        """Tokens down and across."""
        h, w, _ = self.pixels.shape
        return h // FACTOR, w // FACTOR

    @property
    def tokens(self) -> int:
        gh, gw = self.grid
        return gh * gw


def from_data_url(url: str) -> bytes:
    """The bytes of a base64 `data:` URL of a PNG or a JPEG."""
    m = _DATA_URL.match(url)
    if m is None:
        scheme = url.split(":", 1)[0] if ":" in url[:16] else ""
        given = f", not {scheme}: URLs" if scheme else ""
        raise ImageError(f"images are taken as data: URLs only{given}; the server fetches nothing")
    media, params = m.group(1).strip().lower(), [p.strip().lower() for p in m.group(2).split(";") if p.strip()]
    if media not in MEDIA_TYPES:
        raise ImageError(f"images are taken as image/png or image/jpeg, not {media or 'an untyped data: URL'}")
    if "base64" not in params:
        raise ImageError("an image's data: URL must be base64 encoded")
    try:
        return base64.b64decode(url[m.end() :], validate=True)
    except (binascii.Error, ValueError) as e:
        raise ImageError(f"the image's base64 data is invalid: {e}") from e


def decode(data: bytes) -> np.ndarray:
    """A PNG or JPEG as (H, W, 3) uint8 RGB, converted as stb_image converts it (module docstring)."""
    from PIL import Image

    try:
        with Image.open(io.BytesIO(data), formats=FORMATS) as im:
            im.load()
            return _rgb(im)
    except ImageError:
        raise
    except Exception as e:  # a decoder boundary: anything a malformed file raises is the request's fault
        raise ImageError(f"the image cannot be decoded as PNG or JPEG: {e}") from e


def _rgb(im: Any) -> np.ndarray:
    mode = im.mode
    if mode == "RGB":
        return np.asarray(im, dtype=np.uint8).copy()
    if mode in ("RGBA", "RGBX", "L", "LA", "1", "P", "PA", "CMYK"):
        return np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
    if mode.startswith("I;16") or mode == "I":  # 16-bit gray: stb keeps the high byte
        gray = (np.asarray(im).astype(np.int64) >> 8).clip(0, 255).astype(np.uint8)
        return np.repeat(gray[:, :, None], 3, axis=2)
    raise ImageError(f"images in Pillow's mode {mode} are not taken")


def target_size(width: int, height: int, min_tokens: int = MIN_TOKENS, max_tokens: int = MAX_TOKENS) -> tuple[int, int]:
    """(width, height) of the resized image: llama.cpp's `calc_size_preserved_ratio` with the `qwen3vl_merger`
    settings, in float32 as there (`static_cast<float>`, `std::nearbyint`, float `std::sqrt`)."""
    f32, f = np.float32, FACTOR
    if width <= 0 or height <= 0:
        raise ImageError(f"an image of {width}x{height} pixels is empty")
    if max(width, height) > MAX_RATIO * min(width, height):
        raise ImageError(f"an image of {width}x{height} pixels: its sides differ by more than {MAX_RATIO} times")
    min_pixels, max_pixels = min_tokens * f * f, max_tokens * f * f

    def by(x: Any, rounding: Any) -> int:
        return int(rounding(f32(x) / f32(f))) * f

    w_bar, h_bar = max(f, by(width, np.rint)), max(f, by(height, np.rint))
    if h_bar * w_bar > max_pixels:
        beta = np.sqrt(f32(height) * f32(width) / f32(max_pixels))
        h_bar, w_bar = max(f, by(f32(height) / beta, np.floor)), max(f, by(f32(width) / beta, np.floor))
    elif h_bar * w_bar < min_pixels:
        beta = np.sqrt(f32(min_pixels) / (f32(height) * f32(width)))
        h_bar, w_bar = by(f32(height) * beta, np.ceil), by(f32(width) * beta, np.ceil)
    return w_bar, h_bar


def resize(rgb: np.ndarray, width: int, height: int) -> np.ndarray:
    """(H, W, 3) uint8 to (height, width, 3) with Pillow's bicubic; a copy when the size is already right."""
    from PIL import Image

    if rgb.shape[:2] == (height, width):
        return rgb.copy()
    out = Image.fromarray(np.ascontiguousarray(rgb), "RGB").resize((width, height), Image.Resampling.BICUBIC)
    return np.asarray(out, dtype=np.uint8).copy()


def normalise(pixels: np.ndarray) -> np.ndarray:
    """(H, W, 3) uint8 to the encoder's float32 input."""
    x = pixels.astype(np.float32) / np.float32(255.0)
    return (x - np.float32(MEAN)) / np.float32(STD)


def digest(pixels: np.ndarray) -> bytes:
    h = hashlib.sha256()
    h.update(np.asarray(pixels.shape, dtype=np.int64).tobytes())
    h.update(np.ascontiguousarray(pixels, dtype=np.uint8).tobytes())
    return h.digest()


def prepare(data: bytes, min_tokens: int = MIN_TOKENS, max_tokens: int = MAX_TOKENS) -> Picture:
    """An image file's bytes, decoded and resized for the encoder."""
    rgb = decode(data)
    h, w, _ = rgb.shape
    tw, th = target_size(w, h, min_tokens, max_tokens)
    tokens = (tw // FACTOR) * (th // FACTOR)
    if not min_tokens <= tokens <= max_tokens:  # cannot happen within MAX_RATIO; kept as the bound's own check
        raise ImageError(f"an image of {w}x{h} pixels would take {tokens} tokens, outside {min_tokens}-{max_tokens}")
    pixels = resize(rgb, tw, th)
    return Picture(pixels, digest(pixels))
