#!/usr/bin/env python3
"""Reference records for images, from llama.cpp on the CPU (docs/08-vision.md, step V0).

    tools/vision_capture.py images                        # write the test images to tests/golden/vision/images
    tools/vision_capture.py capture MODEL [--only NAME,...] [--log FILE]
    tools/vision_capture.py encoder MODEL                 # the encoder's stages, tests/golden/vision/encoder

`capture` starts the reference `llama-server` (.ref/v1.1.1, CPU only) with the model, its `mmproj-BF16.gguf`
(decision 6) and the token bounds of decision 3 (`--image-min-tokens 64 --image-max-tokens 16384`), sends each
prompt through `/completion` with the image as `multimodal_data`, and writes
`tests/golden/vision/<model>.json` (the file's name, lowercase, without its split suffix):
per prompt the text as ugollm renders it (each image a `<|vision_start|><|image_pad|><|vision_end|>`), the
images and their token grids, the top 8 log-probabilities of each of 16 greedy tokens, and the CPU time.

Each prompt's evaluated token count is checked against the expected one: the text pieces' tokens plus each image's
grid and its two wrap tokens. A difference, or a "cap image_max_tokens" line in the server's log, fails the
capture: the image would not be the one the record names.

`encoder` runs llama.cpp's `llama-mtmd-debug` on the model's `mmproj-BF16.gguf` with its synthetic "rainbow" image
at 256x256 (64 tokens) and keeps the computing stages of its dump (views left out): each tensor's first and last 3
entries along every axis, printed to 4 decimals, and its float32 sum. That checks a reference's structure and
scale, not a tolerance. The tool takes its image raw, in [0, 1], without the processor's mean and std: a reference
compared with it is fed the same way. It is built apart from the reference server, which stays as it is:

    cmake -S .ref/v1.1.1/llama.cpp -B .ref/v1.1.1/llama.cpp/build-mtmd -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=ON -DBUILD_SHARED_LIBS=OFF -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DLLAMA_BUILD_EXAMPLES=OFF
    cmake --build .ref/v1.1.1/llama.cpp/build-mtmd --target llama-mtmd-debug

The test images are aligned to 32 pixels, so neither side resizes them (resize is checked apart, in V2). PNGs are
written and read with numpy and zlib.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import re
import socket
import struct
import subprocess
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "tests" / "golden" / "vision"
IMAGES = OUT / "images"
SERVER = REPO / ".ref" / "v1.1.1" / "llama.cpp" / "build" / "bin" / "llama-server"
DEBUG = REPO / ".ref" / "v1.1.1" / "llama.cpp" / "build-mtmd" / "bin" / "llama-mtmd-debug"
WRAP = "<|vision_start|><|image_pad|><|vision_end|>"  # what ugollm's templates render for an image part
# llama-server's media marker is random per start (`get_media_marker`): read from /props. mtmd adds the wrap tokens
# around each image itself (PROJECTOR_TYPE_QWEN3VL)
BOUNDS = (64, 16_384)
PATCH = 32  # pixels per image token side: patch 16, merged 2 x 2

# name: (images, question)
PROMPTS: dict[str, tuple[list[str], str]] = {
    "shapes_64": (["shapes_256x256.png"], "Describe this image in one sentence."),
    "shapes_256": (["shapes_512x512.png"], "Describe this image in one sentence."),
    "landscape_1024": (["landscape_1024x1024.png"], "Describe this image in one sentence."),
    "board_4096": (["board_2048x2048.png"], "Describe this image in one sentence."),
    "bars_4x3": (["bars_1024x768.png"], "Describe this image in one sentence."),
    "site_crop": (["site_1184x608.png"], "What text appears in this image?"),
    "two_images": (["shapes_512x512.png", "shapes_256x256.png"], "How do these two images differ? One sentence."),
}


# ---- PNG with numpy and zlib ----


def write_png(path: Path, rgb: np.ndarray) -> None:
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].astype(np.uint8).tobytes() for y in range(h))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b"")
    )


def read_png(path: Path) -> np.ndarray:
    """An 8-bit, non-interlaced RGB or RGBA PNG as (height, width, 3) uint8 (alpha dropped)."""
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", path
    pos, idat, w = 8, b"", 0
    h = channels = 0
    while pos < len(data):
        (n,) = struct.unpack(">I", data[pos : pos + 4])
        kind, body = data[pos + 4 : pos + 8], data[pos + 8 : pos + 8 + n]
        if kind == b"IHDR":
            w, h, depth, color, _, _, interlace = struct.unpack(">IIBBBBB", body)
            assert depth == 8 and color in (2, 6) and interlace == 0, (depth, color, interlace)
            channels = 3 if color == 2 else 4
        elif kind == b"IDAT":
            idat += body
        pos += 12 + n
    raw = np.frombuffer(zlib.decompress(idat), dtype=np.uint8).reshape(h, 1 + w * channels)
    out = np.zeros((h, w * channels), dtype=np.int32)
    for y in range(h):
        f, line = raw[y, 0], raw[y, 1:].astype(np.int32)
        prev = out[y - 1] if y else np.zeros_like(line)
        if f == 0:
            out[y] = line
        elif f == 2:
            out[y] = (line + prev) & 255
        else:  # sub, average and Paeth depend on the pixel to the left: byte by byte
            row = np.zeros_like(line)
            for x in range(line.size):
                left = row[x - channels] if x >= channels else 0
                up, ul = prev[x], (prev[x - channels] if x >= channels else 0)
                if f == 1:
                    pred = left
                elif f == 3:
                    pred = (left + up) // 2
                else:
                    p = left + up - ul
                    pa, pb, pc = abs(p - left), abs(p - up), abs(p - ul)
                    pred = left if pa <= pb and pa <= pc else up if pb <= pc else ul
                row[x] = (line[x] + pred) & 255
            out[y] = row
    return out.reshape(h, w, channels)[:, :, :3].astype(np.uint8)


# ---- the test images ----


def _disk(img: np.ndarray, cy: float, cx: float, r: float, color: tuple[int, int, int]) -> None:
    yy, xx = np.mgrid[: img.shape[0], : img.shape[1]]
    img[(yy - cy) ** 2 + (xx - cx) ** 2 <= r * r] = color


def make_images() -> None:
    IMAGES.mkdir(parents=True, exist_ok=True)
    a = np.full((256, 256, 3), 255, dtype=np.uint8)  # a red disk and a blue square on white
    _disk(a, 128, 80, 50, (220, 30, 30))
    a[78:178, 150:230] = (30, 60, 220)
    write_png(IMAGES / "shapes_256x256.png", a)
    b = np.full((512, 512, 3), 200, dtype=np.uint8)  # a green triangle and a yellow disk on grey
    yy, xx = np.mgrid[:512, :512]
    b[(yy > 100) & (yy < 400) & (np.abs(xx - 160) < (yy - 100) / 2)] = (40, 170, 60)
    _disk(b, 250, 380, 80, (240, 210, 40))
    write_png(IMAGES / "shapes_512x512.png", b)
    c = np.zeros((1024, 1024, 3), dtype=np.uint8)  # sky, sun, grass, a red house
    t = np.linspace(0, 1, 640)[:, None]
    c[:640] = (np.array([90, 160, 235]) * (1 - t) + np.array([190, 225, 250]) * t)[:, None, :].astype(np.uint8)
    c[640:] = (60, 150, 50)
    _disk(c, 180, 800, 90, (250, 220, 60))
    c[480:700, 250:500] = (180, 40, 40)
    c[600:700, 340:410] = (90, 50, 20)
    write_png(IMAGES / "landscape_1024x1024.png", c)
    d = np.zeros((2048, 2048, 3), dtype=np.uint8)  # an 8 x 8 chessboard with a red disk in the middle
    rows, cols = np.mgrid[:2048, :2048]
    cells = (rows // 256 + cols // 256) % 2
    d[cells == 0] = (240, 240, 240)
    d[cells == 1] = (20, 20, 20)
    _disk(d, 1024, 1024, 300, (210, 30, 30))
    write_png(IMAGES / "board_2048x2048.png", d)
    e = np.zeros((768, 1024, 3), dtype=np.uint8)  # red, green and blue bars with a black disk
    e[:, :341], e[:, 341:683], e[:, 683:] = (220, 40, 40), (40, 180, 60), (40, 70, 220)
    _disk(e, 384, 512, 150, (10, 10, 10))
    write_png(IMAGES / "bars_1024x768.png", e)
    site = read_png(REPO / "site" / "img" / "og.png")  # the website's preview image, cropped to 32-pixel sides
    write_png(IMAGES / "site_1184x608.png", site[:608, :1184])
    for p in sorted(IMAGES.glob("*.png")):
        img = read_png(p)
        print(f"{p.name}: {img.shape[1]}x{img.shape[0]}, {p.stat().st_size // 1024} KiB")


# ---- capture ----


def grid(path: Path) -> tuple[int, int]:
    img = read_png(path)
    h, w = img.shape[:2]
    assert h % PATCH == 0 and w % PATCH == 0, f"{path.name} is not aligned to {PATCH} pixels"
    gh, gw = h // PATCH, w // PATCH
    assert BOUNDS[0] <= gh * gw <= BOUNDS[1], f"{path.name}: {gh * gw} tokens, outside {BOUNDS}"
    return gh, gw


def render(path: Path, images: list[str], question: str) -> str:
    """The prompt as ugollm renders it, with the model's own template (its default settings)."""
    from ugollm import qwen4
    from ugollm.weights import gguf

    kv = gguf.read(path, max_array_items=1 << 30, header_only=True).kv
    content: list[dict[str, Any]] = [{"type": "image_url", "image_url": {"url": f"file:{i}"}} for i in images]
    content.append({"type": "text", "text": question})
    messages = [{"role": "user", "content": content}]
    if qwen4.handles(path):
        from ugollm.qwen4.tg.tokenizer import Qwen4Template, Qwen4Tokenizer

        return str(Qwen4Template(Qwen4Tokenizer(kv)).render(messages, add_generation_prompt=True))
    from ugollm.frontend.template import ChatTemplate
    from ugollm.tg.tokenizer import GGUFTokenizer

    tok = GGUFTokenizer(kv)
    return ChatTemplate(tok.chat_template, tok.bos_token, tok.eos_token).render(messages, add_generation_prompt=True)


def post(port: int, route: str, body: dict[str, Any], timeout: float) -> dict[str, Any]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{route}", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as r:
        result: dict[str, Any] = json.loads(r.read())
        return result


def capture(model: str, only: set[str] | None, log: Path) -> int:
    from ugollm.weights.resolve import find_model

    path = find_model(model)
    mmproj = mmproj_of(path)
    texts = {name: render(path, imgs, q) for name, (imgs, q) in PROMPTS.items() if only is None or name in only}
    for name, text in texts.items():
        assert text.count(WRAP) == len(PROMPTS[name][0]), f"{name}: {text.count(WRAP)} image parts rendered"
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    cmd = [str(SERVER), "-m", str(path), "--mmproj", str(mmproj), "--host", "127.0.0.1", "--port", str(port)]
    cmd += ["-c", "8192", "-t", "16", "-ngl", "0", "-np", "1"]
    cmd += ["--image-min-tokens", str(BOUNDS[0]), "--image-max-tokens", str(BOUNDS[1])]
    print(" ".join(cmd))
    sha = hashlib.sha256(mmproj.read_bytes()).hexdigest()
    revision = (SERVER.parent.parent / "REVISION").read_text().strip()
    record: dict[str, Any] = {
        "model": path.name,
        "mmproj": mmproj.name,
        "mmproj_sha256": sha,
        "llama_cpp": revision,
        "bounds": list(BOUNDS),
        "captured": time.strftime("%Y-%m-%d"),
        "prompts": {},
    }
    with open(log, "w") as err:
        proc = subprocess.Popen(cmd, stdout=err, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 900
            while True:
                if proc.poll() is not None:
                    raise SystemExit(f"llama-server exited with {proc.returncode}; see {log}")
                try:
                    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                        if r.status == 200:
                            break
                except (urllib.error.URLError, OSError):
                    pass
                if time.monotonic() > deadline:
                    raise SystemExit("llama-server not ready within 900 s")
                time.sleep(1)
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/props", timeout=10) as r:
                marker = str(json.loads(r.read())["media_marker"])
            for name, text in texts.items():
                imgs, _ = PROMPTS[name]
                grids = [grid(IMAGES / i) for i in imgs]
                pieces = text.replace(WRAP, marker).split(marker)
                tokens = 0
                for piece in pieces:
                    if piece:
                        body = {"content": piece, "add_special": False, "parse_special": True}
                        tokens += len(post(port, "/tokenize", body, 60)["tokens"])
                expected = tokens + sum(gh * gw + 2 for gh, gw in grids)
                data = [base64.b64encode((IMAGES / i).read_bytes()).decode() for i in imgs]
                body = {
                    "prompt": {"prompt_string": text.replace(WRAP, marker), "multimodal_data": data},
                    "n_predict": 16,
                    "temperature": 0.0,
                    "n_probs": 8,
                    "cache_prompt": False,
                }
                t0 = time.perf_counter()
                res = post(port, "/completion", body, 3600)
                seconds = time.perf_counter() - t0
                timings = res.get("timings", {})
                evaluated = int(timings.get("prompt_n", res.get("tokens_evaluated", -1)))
                steps = []
                for p in res.get("completion_probabilities") or []:
                    top = [[int(e["id"]), float(e["logprob"])] for e in p.get("top_logprobs", [])]
                    steps.append({"token": int(p["id"]), "logprob": float(p["logprob"]), "top": top})
                ok = evaluated == expected
                print(
                    f"{name}: {evaluated} tokens evaluated, expected {expected} "
                    f"({'ok' if ok else 'MISMATCH'}), {len(steps)} steps, {seconds:.1f} s; "
                    f"{res.get('content', '')!r}"
                )
                if not ok:
                    raise SystemExit(f"{name}: the image tokens are not the grid's; see {log}")
                record["prompts"][name] = {
                    "text": text,
                    "images": [
                        {"file": i, "grid": list(g), "tokens": g[0] * g[1]} for i, g in zip(imgs, grids, strict=True)
                    ],
                    "evaluated": evaluated,
                    "seconds": round(seconds, 2),
                    "prompt_ms": timings.get("prompt_ms"),
                    "content": res.get("content", ""),
                    "steps": steps,
                }
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
    if "cap image_max_tokens" in log.read_text(errors="replace"):
        raise SystemExit(f"llama-server capped the image tokens; see {log}")
    stem = re.sub(r"-0+1-of-\d+$", "", path.name.removesuffix(".gguf")).lower()  # named as tests/golden's records
    out = OUT / f"{stem}.json"
    if only is not None and out.exists():  # a partial capture adds to the record
        old = json.loads(out.read_text())
        old["prompts"].update(record["prompts"])
        record["prompts"] = old["prompts"]
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"wrote {out}")
    return 0


def mmproj_of(path: Path) -> Path:
    for place in (path.parent.parent, path.parent):
        if (place / "mmproj-BF16.gguf").exists():
            return place / "mmproj-BF16.gguf"
    raise SystemExit(f"no mmproj-BF16.gguf beside {path}")


def encoder(model: str) -> int:
    """llama-mtmd-debug's stages for the rainbow image, to tests/golden/vision/encoder/<model>.mmproj-bf16...gz."""
    import gzip

    from ugollm import qwen4
    from ugollm.weights.resolve import find_model

    path = find_model(model)
    mmproj = mmproj_of(path)
    family = "qwen4-35b-a3b" if qwen4.handles(path) else "qwen3.8-flash-next"
    cmd = [str(DEBUG), "-m", str(path), "--mmproj", str(mmproj), "-p", "encode", "--image", "rainbow", "-n", "256"]
    cmd += ["-t", "16", "-ngl", "0", "--no-warmup"]
    print(" ".join(cmd))
    log = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace", check=True)
    views = re.compile(r"\)\s+(RESHAPE|PERMUTE|TRANSPOSE|VIEW|CONT)\(")
    revision = (SERVER.parent.parent / "REVISION").read_text().split()
    out = [
        f"# llama-mtmd-debug (llama.cpp {revision[0]}, {revision[1][:7]}) -p encode --image rainbow -n 256: "
        f"mmproj-BF16.gguf of {family}, CPU, 16 threads, {time.strftime('%Y-%m-%d')}",
        "# each tensor: its first and last 3 entries along every axis (ggml order, innermost first) and its sum",
    ]
    keep, started, kept = False, False, 0
    for line in log.stdout.splitlines():  # both streams, in order
        if line.startswith("common_debug_cb_eval:"):
            started = True
            keep = not views.search(line)
            kept += keep
        elif not started or not line.startswith(" "):
            continue
        if keep:
            out.append(line)
    if kept == 0:
        raise SystemExit("no stages in llama-mtmd-debug's output")
    dest = OUT / "encoder" / f"{family}.mmproj-bf16.rainbow-256.txt.gz"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(dest, "wt", compresslevel=9) as f:
        f.write("\n".join(out) + "\n")
    print(f"wrote {dest}: {kept} stages")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("images")
    cap = sub.add_parser("capture")
    cap.add_argument("model")
    cap.add_argument("--only", default=None, help="comma-separated prompt names")
    cap.add_argument("--log", type=Path, default=Path("llama-server-vision.log"))
    enc = sub.add_parser("encoder")
    enc.add_argument("model")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    if args.cmd == "images":
        make_images()
        return 0
    if args.cmd == "encoder":
        return encoder(args.model)
    return capture(args.model, set(args.only.split(",")) if args.only else None, args.log)


if __name__ == "__main__":
    raise SystemExit(main())
