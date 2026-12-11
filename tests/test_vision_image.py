"""Image preparation (`ugollm.vision.image`; docs/08-vision.md, step V2) against llama.cpp's own code, on the CPU.

`tests/golden/vision/pixels/` holds what `tools/vision_pixels.py capture` measured with llama.cpp's stb_image and
`mtmd_image_preprocessor_qwen3vl`: the resized size of about 12,500 source sizes, the hash of the encoder's float32
input for synthetic images of unaligned sizes, and the hash of the decoded pixels of PNG and JPEG files.
"""

from __future__ import annotations

import base64
import gzip
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from ugollm.vision import image as vi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import vision_pixels

GOLDEN = Path(__file__).parent / "golden" / "vision" / "pixels"
RECORD = json.loads((GOLDEN / "pixels.json").read_text())


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def test_sizes_match_llama_cpp() -> None:
    with gzip.open(GOLDEN / "sizes.json.gz", "rt") as f:
        sizes = json.load(f)
    assert len(sizes) > 12_000
    wrong = [(w, h, tw, th, vi.target_size(w, h)) for w, h, tw, th in sizes if vi.target_size(w, h) != (tw, th)]
    assert not wrong, wrong[:10]
    tokens = [(tw // 32) * (th // 32) for _, _, tw, th in sizes]
    assert min(tokens) == vi.MIN_TOKENS and max(tokens) <= vi.MAX_TOKENS


def test_extreme_aspect_ratios_are_refused() -> None:
    assert vi.target_size(6400, 32) == (6400, 32)
    for w, h in [(6401, 32), (32, 6401), (1_000_000, 10)]:
        with pytest.raises(vi.ImageError, match="200 times"):
            vi.target_size(w, h)
    assert RECORD["sizes"]["refused_over_cap"]  # llama.cpp gives these more than 16,384 tokens


@pytest.mark.parametrize("case", RECORD["resize"], ids=lambda c: "x".join(map(str, c["source"])))
def test_resize_matches_llama_cpp(case: dict) -> None:  # type: ignore[type-arg]
    w, h = case["source"]
    tw, th = vi.target_size(w, h)
    assert [tw, th] == case["size"]
    assert sha(vi.normalise(vi.resize(vision_pixels.synthetic(w, h), tw, th))) == case["f32_sha256"]


@pytest.mark.parametrize("case", RECORD["decode"], ids=lambda c: c["file"])
def test_decode(case: dict) -> None:  # type: ignore[type-arg]
    """PNG files decode to llama.cpp's pixels. JPEG decoders differ (Pillow's libjpeg-turbo against stb_image): the
    record holds the gap measured, and Pillow's own pixels as they were then."""
    rgb = vi.decode((GOLDEN / case["file"]).read_bytes())
    assert list(rgb.shape) == [case["size"][1], case["size"][0], 3] and rgb.dtype == np.uint8
    if case["file"].endswith(".png"):
        assert case["pixels"]["equal"] and case["f32_identical"]
        assert sha(rgb) == case["stb_sha256"]
    else:
        assert sha(rgb) == case["pillow_sha256"]
        assert case["pixels"]["max"] <= 16


def _url(data: bytes, media: str = "image/png") -> str:
    return f"data:{media};base64,{base64.b64encode(data).decode()}"


def test_data_urls() -> None:
    png = (GOLDEN / "rgb8.png").read_bytes()
    assert vi.from_data_url(_url(png)) == png
    assert vi.from_data_url(_url(png, "image/jpeg")) == png  # decoded by content, as llama.cpp does
    assert vi.from_data_url(_url(png).replace("data:image/png;", "DATA:Image/PNG;charset=x;")) == png
    for url, match in [
        ("https://example.com/a.png", "data: URLs only, not https"),
        ("file:///etc/passwd", "data: URLs only, not file"),
        ("", "data: URLs only;"),
        (_url(png, "image/gif"), "image/gif"),
        ("data:image/png,rawbytes", "base64"),
        ("data:image/png;base64,***", "base64"),
    ]:
        with pytest.raises(vi.ImageError, match=match):
            vi.from_data_url(url)


def test_decode_refuses_what_is_not_png_or_jpeg() -> None:
    from PIL import Image

    gif = io.BytesIO()
    Image.fromarray(np.zeros((8, 8, 3), np.uint8)).save(gif, format="GIF")
    png = (GOLDEN / "rgb8.png").read_bytes()
    for data in [gif.getvalue(), b"not an image", png[: len(png) // 2], b""]:
        with pytest.raises(vi.ImageError, match="cannot be decoded"):
            vi.decode(data)


def test_prepare() -> None:
    data = (GOLDEN / "rgb8.png").read_bytes()  # 333 x 250: rounded to 320 x 256
    pic = vi.prepare(data)
    assert pic.pixels.shape == (256, 320, 3) and pic.grid == (8, 10) and pic.tokens == 80
    assert vi.prepare(data).digest == pic.digest
    assert vi.prepare((GOLDEN / "rgba8.png").read_bytes()).digest == pic.digest  # alpha dropped: the same pixels
    assert vi.prepare((GOLDEN / "gray8.png").read_bytes()).digest != pic.digest
    assert vi.digest(pic.pixels[:, :160]) != vi.digest(pic.pixels.reshape(160, 512, 3)[:, :160])
    x = vi.normalise(np.array([[[0, 128, 255]]], np.uint8))
    half, f = np.float32(0.5), np.float32
    assert x.dtype == np.float32 and x.tolist() == [[[-1.0, (f(128) / f(255) - half) / half, 1.0]]]
