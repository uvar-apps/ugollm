"""ugollm's image preparation (`ugollm.vision.image`) against llama.cpp's own code (docs/08-vision.md, V2).

`tools/vision_pixels.cpp` is built against the static libraries of the reference llama.cpp's `build-mtmd` directory
(V0, `tools/vision_capture.py`), into `.cache/vision-pixels`. It decodes with llama.cpp's stb_image and prepares
images with llama.cpp's `mtmd_image_preprocessor_qwen3vl`, at the token bounds of decision 3 (64 to 16,384).

    tools/guard.sh out/pixels.log -- uv run python tools/vision_pixels.py capture

`capture` compares, and writes what the CPU suite checks without `.ref` (`tests/test_vision_image.py`):
- **sizes:** the resized size of about 13,000 source sizes (tiny ones, every .5 tie, both pixel bounds, extreme
  aspect ratios, random ones), against `ugollm.vision.image.target_size`;
- **resize:** synthetic RGB arrays of unaligned sizes (upscaled, downscaled, one side changed, unchanged), each fed to
  both sides as the same pixels: the resized uint8 image and the normalised float32 input, bit for bit;
- **decode:** PNG files of every colour type and bit depth Pillow writes, and JPEG files (4:2:0, 4:2:2, 4:4:4, gray,
  progressive, CMYK), decoded by stb_image and by Pillow: equal, or the gap measured.

The test images are written to `tests/golden/vision/pixels/` with `pixels.json` (hashes and gaps) and
`sizes.json.gz` (llama.cpp's size for each source size whose sides differ at most 200 times; ugollm refuses the
others, as the model's processor does).
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import random
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
REF = REPO / ".ref" / "v1.1.1" / "llama.cpp"
LIBS = ["tools/mtmd/libmtmd.a", "src/libllama.a", "ggml/src/libggml.a", "ggml/src/libggml-cpu.a",
        "ggml/src/libggml-base.a"]  # fmt: skip
BUILD = REPO / ".cache" / "vision-pixels"
OUT = REPO / "tests" / "golden" / "vision" / "pixels"
BOUNDS = (64, 16_384)
# source sizes resized both ways: upscaled to the token floor, rounded each way, one side changed, unchanged, capped
RESIZE = [(300, 200), (17, 17), (37, 1000), (1000, 750), (1023, 767), (1920, 1080), (2000, 1999), (1024, 1024),
          (100, 5000), (5000, 100), (4100, 4100), (6000, 4000)]  # fmt: skip
SIDE = (333, 250)  # the decoded test files


def synthetic(width: int, height: int, seed: int = 0) -> np.ndarray:
    """(height, width, 3) uint8 of gradients, block edges and hashed noise, in integer arithmetic only."""
    y, x = np.mgrid[0:height, 0:width].astype(np.int64)
    c = np.arange(3, dtype=np.int64)[None, None, :]
    x, y = x[:, :, None], y[:, :, None]
    noise = ((x * 73856093) ^ (y * 19349663) ^ ((c + 3 * seed) * 83492791)) & 0xFF
    smooth = np.where(c == 0, x * 255 // max(width - 1, 1), np.where(c == 1, y * 255 // max(height - 1, 1),
                      (x + y) * 255 // max(width + height - 2, 1)))  # fmt: skip
    edges = ((x // 7 + y // 5 + seed) % 2) * 255
    return ((2 * smooth + noise + edges) // 4).astype(np.uint8)


def photo(width: int, height: int) -> np.ndarray:
    """Smooth content with little noise, so the JPEG files stay small."""
    a = synthetic(width, height).astype(np.int64)
    y, x = np.mgrid[0:height, 0:width]
    disk = ((x - width * 0.6) ** 2 + (y - height * 0.4) ** 2 < (height * 0.3) ** 2)[:, :, None]
    smooth = np.where(disk, [200, 60, 40], a // 2 + 64)
    return (smooth + (a % 9) - 4).clip(0, 255).astype(np.uint8)


def sweep() -> list[tuple[int, int]]:
    pairs = {(w, h) for w in range(1, 97) for h in range(1, 97)}  # tiny images, upscaling, the ties at 16, 48, 80
    for k in range(300):  # every side that ends in a .5 tie, across the range
        t = 16 + 32 * k
        pairs |= {(t, 300), (300, t), (t, t), (t, 3 * t // 2), (3 * t // 2, t)}
    for s in range(240, 274):  # around the floor of 64 tokens (65,536 pixels)
        pairs |= {(s, s + d) for d in range(-4, 5)}
    for s in range(4070, 4122):  # around the cap of 16,384 tokens (16,777,216 pixels)
        pairs |= {(s, 4096), (4096, s), (s, s), (s, s + 7)}
    pairs |= {(8192, 2048), (2048, 8192), (16384, 1024), (1024, 16384), (11585, 1448), (23170, 724), (6400, 32),
              (32, 6400), (6401, 32), (1_000_000, 10), (10, 1_000_000), (100_000, 1_000), (60_000, 300)}  # fmt: skip
    rng = random.Random(8)
    while len(pairs) < 13_000:
        w, h = (int(math.exp(rng.uniform(0, math.log(30_000)))) for _ in range(2))
        pairs.add((max(1, w), max(1, h)))
    return sorted(pairs)


def sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def gap(a: np.ndarray, b: np.ndarray) -> dict[str, Any]:
    if a.shape != b.shape:
        return {"equal": False, "shapes": [list(a.shape), list(b.shape)]}
    d = np.abs(a.astype(np.int64) - b.astype(np.int64))
    return {"equal": not d.any(), "max": int(d.max()), "differing": round(float((d > 0).mean()), 6)}


def write_png16(path: Path, rgb16: np.ndarray) -> None:
    """A 16-bit RGB PNG, which Pillow does not write."""
    h, w, _ = rgb16.shape

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    rows = np.concatenate([np.zeros((h, 1), np.uint8), rgb16.astype(">u2").view(np.uint8).reshape(h, -1)], axis=1)
    ihdr = struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0)
    body = chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(rows.tobytes(), 9)) + chunk(b"IEND", b"")
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + body)


def make_files() -> list[str]:
    """The decoded test files, in OUT."""
    from PIL import Image

    OUT.mkdir(parents=True, exist_ok=True)
    w, h = SIDE
    rgb, pic = synthetic(w, h, seed=1), photo(w, h)
    alpha = np.broadcast_to(np.linspace(0, 255, w).astype(np.uint8)[None, :], (h, w))
    gray = rgb[:, :, 0]
    files: dict[str, Any] = {
        "rgb8.png": Image.fromarray(rgb, "RGB"),
        "rgba8.png": Image.fromarray(np.dstack([rgb, alpha]), "RGBA"),
        "gray8.png": Image.fromarray(gray, "L"),
        "graya8.png": Image.fromarray(np.dstack([gray, alpha]), "LA"),
        "palette.png": Image.fromarray(pic, "RGB").quantize(64),
        "bilevel.png": Image.fromarray(gray > 127),
    }
    files["palette_trns.png"] = Image.fromarray(pic, "RGB").quantize(32)
    files["gray16.png"] = Image.fromarray(gray.astype(np.uint16) * 257 + np.arange(w, dtype=np.uint16)[None, :])
    for name, im in files.items():
        im.save(OUT / name, format="PNG", **({"transparency": 3} if name == "palette_trns.png" else {}))
    write_png16(OUT / "rgb16.png", pic.astype(np.uint16) * 257 + np.arange(3, dtype=np.uint16) * 50)
    jpegs = {"j420.jpg": dict(subsampling=2), "j422.jpg": dict(subsampling=1), "j444.jpg": dict(subsampling=0),
             "jprogressive.jpg": dict(subsampling=2, progressive=True)}  # fmt: skip
    for name, opts in jpegs.items():
        Image.fromarray(pic, "RGB").save(OUT / name, format="JPEG", quality=90, **opts)
    Image.fromarray(pic[:, :, 1], "L").save(OUT / "jgray.jpg", format="JPEG", quality=90)
    Image.fromarray(pic, "RGB").convert("CMYK").save(OUT / "jcmyk.jpg", format="JPEG", quality=90)
    return sorted(p.name for p in OUT.iterdir() if p.suffix in (".png", ".jpg"))


def build() -> Path:
    BUILD.mkdir(parents=True, exist_ok=True)
    exe = BUILD / "vision_pixels"
    inc = [f"-I{REF / d}" for d in ("tools/mtmd", "include", "ggml/include", "vendor")]
    cmd = ["g++", "-std=c++17", "-O2", *inc, str(REPO / "tools" / "vision_pixels.cpp"), "-o", str(exe),
           *(str(REF / "build-mtmd" / lib) for lib in LIBS), "-lpthread", "-lgomp", "-ldl"]  # fmt: skip
    subprocess.run(cmd, check=True)
    return exe


def run(exe: Path, *args: str, stdin: str | None = None, check: bool = True) -> list[str] | None:
    bounds = [str(b) for b in BOUNDS]
    out = subprocess.run([str(exe), args[0], *bounds, *args[1:]], input=stdin, capture_output=True, text=True)
    if out.returncode:
        if check:
            raise SystemExit(f"vision_pixels {' '.join(args)} failed: {out.stderr}")
        print(f"  vision_pixels {' '.join(args)}: {out.stderr.strip()}")
        return None
    return out.stdout.split("\n")


def recovered(f32: np.ndarray) -> np.ndarray:
    """The uint8 pixels a normalised float32 image came from (exact: |error| < 1e-4 against a step of 1)."""
    return np.rint((f32 * np.float32(0.5) + np.float32(0.5)) * np.float32(255.0)).astype(np.uint8)


def capture() -> int:
    from ugollm.vision import image as vi

    exe = build()
    record: dict[str, Any] = {
        "llama_cpp": (REF / "build" / "REVISION").read_text().strip(),
        "bounds": list(BOUNDS),
        "settings": "mtmd_image_preprocessor_qwen3vl; patch 16, merge 2, bicubic, PAD_NONE, round half even, "
        "mean = std = 0.5 (hparams set by hand from mtmd-model.cpp's QWEN3VL case)",
    }

    # sizes
    pairs = sweep()
    lines = run(exe, "sizes", stdin="".join(f"{w} {h}\n" for w, h in pairs))
    theirs = [tuple(int(v) for v in line.split()) for line in lines if line.strip()]
    kept, refused, wrong = [], [], []
    for w, h, tw, th in theirs:
        if max(w, h) > vi.MAX_RATIO * min(w, h):
            refused.append([w, h, tw, th, (tw // 32) * (th // 32)])
            continue
        kept.append([w, h, tw, th])
        if vi.target_size(w, h) != (tw, th):
            wrong.append([w, h, tw, th, *vi.target_size(w, h)])
    over = [r for r in refused if r[4] > BOUNDS[1]]
    print(f"sizes: {len(kept)} compared, {len(wrong)} differ; {len(refused)} refused for their aspect ratio "
          f"({len(over)} of which llama.cpp makes more than {BOUNDS[1]} tokens)")  # fmt: skip
    for row in wrong[:20]:
        print("  differs:", row)
    for row in over[:6]:
        print("  llama.cpp over the cap:", row)
    record["sizes"] = {"compared": len(kept), "differ": len(wrong), "refused": len(refused),
                       "refused_over_cap": over[:20]}  # fmt: skip

    # resize, from the same pixels
    record["resize"] = []
    with tempfile.TemporaryDirectory() as tmp:
        for w, h in RESIZE:
            rgb = synthetic(w, h)
            src = Path(tmp) / "in.rgb"
            src.write_bytes(rgb.tobytes())
            tw, th = (int(v) for v in run(exe, "raw", str(w), str(h), str(src), f"{tmp}/out")[0].split())
            f32 = np.fromfile(f"{tmp}/out.f32", dtype=np.float32).reshape(th, tw, 3)
            u8 = recovered(f32)
            if not np.array_equal(vi.normalise(u8).view(np.uint32), f32.view(np.uint32)):
                print(f"  {w}x{h}: llama.cpp's float32 input is not ugollm's normalisation of its own pixels")
            ours = vi.resize(rgb, *vi.target_size(w, h))
            pixels = gap(u8, ours)
            normal = bool(np.array_equal(vi.normalise(ours).view(np.uint32), f32.view(np.uint32)))
            print(f"resize {w}x{h} -> {tw}x{th}: pixels {pixels}, float32 input identical: {normal}")
            record["resize"].append({"source": [w, h], "size": [tw, th], "f32_sha256": sha(f32), "pixels": pixels,
                                     "f32_identical": normal})  # fmt: skip

        # decode
        record["decode"] = []
        for name in make_files():
            data = (OUT / name).read_bytes()
            first = run(exe, "decode", str(OUT / name), f"{tmp}/dec", check=False)
            if first is None:
                record["decode"].append({"file": name, "stb": "cannot decode"})
                continue
            w, h, channels = (int(v) for v in first[0].split())
            tw, th = (int(v) for v in first[1].split())
            stb = np.fromfile(f"{tmp}/dec.rgb", dtype=np.uint8).reshape(h, w, 3)
            f32 = np.fromfile(f"{tmp}/dec.f32", dtype=np.float32).reshape(th, tw, 3)
            try:
                ours = vi.decode(data)
            except vi.ImageError as e:
                print(f"decode {name}: ugollm refuses it: {e}")
                record["decode"].append({"file": name, "refused": str(e)})
                continue
            pixels = gap(stb, ours)
            whole = vi.normalise(vi.resize(ours, *vi.target_size(w, h)))
            normal = bool(whole.shape == f32.shape and np.array_equal(whole.view(np.uint32), f32.view(np.uint32)))
            print(f"decode {name} ({w}x{h}, {channels} channels): pixels {pixels}, encoder input identical: {normal}")
            record["decode"].append({"file": name, "size": [w, h], "channels": channels, "stb_sha256": sha(stb),
                                     "pillow_sha256": sha(ours), "pixels": pixels,
                                     "f32_identical": normal})  # fmt: skip

    with gzip.open(OUT / "sizes.json.gz", "wt", compresslevel=9) as f:
        json.dump(kept, f, separators=(",", ":"))
    (OUT / "pixels.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {OUT / 'pixels.json'} and {OUT / 'sizes.json.gz'}")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("capture")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    if args.cmd == "capture":
        return capture()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
