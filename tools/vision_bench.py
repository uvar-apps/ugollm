#!/usr/bin/env python3
"""Time image requests against a running server: how long a coding agent's screenshot waits for its first token.

    uv run python tools/vision_bench.py --base-url http://127.0.0.1:8000/v1 [--sizes 1280x800,1920x1080] [--repeats 5]

Each request is a new conversation with one screenshot-like PNG (lines of this repository's Python sources in a
monospace font on a dark background, a different excerpt every time, so no two requests share an image) and a
question about it, greedy, `max_tokens` 1 by default: the time to the first token is the whole request. Requests go
one at a time, the sizes in turn within each round, after one unmeasured request at the smallest size.

Prints each request, then per size the image's tokens (the prompt's tokens less the same question's without an
image), the median, lowest and highest time to first token, and the totals: the per-request median beside the
token-weighted total (AGENTS.md, rule 7). `--json` keeps every request. The same command against another server
(Gufo, llama-server) times the same images; compare only where the prompts' token counts agree.

`--text 1000,2040` is the control: no images, the question after an excerpt of the same sources as plain text, about
that many tokens each (scaled from one unmeasured request's tokens per character), timed the same way.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parent.parent
QUESTION = "What does this screenshot show? Answer in one sentence."
FONTS = ("/usr/share/fonts/TTF/DejaVuSansMono.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf")


def source_lines() -> list[str]:
    """Every line of the repository's Python sources, in a fixed order."""
    lines: list[str] = []
    for path in sorted((REPO / "src").rglob("*.py")):
        lines.extend(path.read_text(encoding="utf-8").splitlines())
    return lines


def screenshot(width: int, height: int, lines: list[str], rng: random.Random) -> bytes:
    """A PNG of `width` x `height`: an editor's dark window with a title bar and an excerpt of `lines`."""
    from PIL import Image, ImageDraw, ImageFont

    size = max(10, height // 60)
    font: Any = None
    for name in FONTS:
        if Path(name).exists():
            font = ImageFont.truetype(name, size)
            break
    if font is None:
        font = ImageFont.load_default(size)
    image = Image.new("RGB", (width, height), (30, 31, 36))
    draw = ImageDraw.Draw(image)
    bar = 2 * size
    draw.rectangle((0, 0, width, bar), fill=(52, 54, 62))
    draw.text((size, size // 2), f"ugollm - editor - {rng.randrange(10**6)}.py", font=font, fill=(210, 210, 210))
    step = int(size * 1.35)
    start = rng.randrange(len(lines))
    colours = ((220, 220, 220), (150, 200, 255), (200, 170, 255), (160, 220, 160))
    for row, y in enumerate(range(bar + size // 2, height - step, step)):
        text = lines[(start + row) % len(lines)]
        draw.text((size, y), f"{row + 1:4d}  {text}", font=font, fill=colours[row % len(colours)])
    out = io.BytesIO()
    image.save(out, format="PNG")
    return out.getvalue()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--api-key", default="none")
    ap.add_argument("--sizes", default="1280x800,1920x1080,2560x1440,3840x2160", help="WxH, comma-separated")
    ap.add_argument("--repeats", type=int, default=5, help="requests per size")
    ap.add_argument("--max-tokens", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0, help="chooses the excerpts")
    ap.add_argument("--json", default=None, help="write every request's numbers here")
    ap.add_argument("--text", default=None, help="the control: text excerpts of about these tokens, no images")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]

    from openai import OpenAI

    client = OpenAI(base_url=args.base_url, api_key=args.api_key, timeout=1800)
    model = client.models.list().data[0].id
    sizes = [tuple(int(v) for v in s.lower().split("x")) for s in args.sizes.split(",")]
    lines, rng = source_lines(), random.Random(args.seed)

    def excerpt(chars: int) -> str:
        start, out, n = rng.randrange(len(lines)), [], 0
        while n < chars:
            out.append(lines[(start + len(out)) % len(lines)])
            n += len(out[-1]) + 1
        return "\n".join(out)[:chars]

    def request(png: bytes | None, prefix: str = "") -> dict[str, Any]:
        content: list[dict[str, Any]] = [{"type": "text", "text": prefix + QUESTION}]
        if png is not None:
            url = "data:image/png;base64," + base64.b64encode(png).decode()
            content.insert(0, {"type": "image_url", "image_url": {"url": url}})
        start = time.perf_counter()
        first, usage, text = None, None, []
        stream = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": content}],  # type: ignore[list-item]
            temperature=0.0,
            max_tokens=args.max_tokens,
            stream=True,
            stream_options={"include_usage": True},
        )
        for chunk in stream:
            if chunk.usage is not None:
                usage = chunk.usage
            if not chunk.choices:
                continue
            delta = chunk.choices[0].delta
            piece = (getattr(delta, "reasoning_content", None) or "") + (delta.content or "")
            if first is None and piece:
                first = time.perf_counter()
            text.append(piece)
        end = time.perf_counter()
        assert usage is not None, "the server sent no usage"
        cached = usage.prompt_tokens_details.cached_tokens if usage.prompt_tokens_details else 0
        return {
            "prompt": usage.prompt_tokens,
            "cached": cached or 0,
            "ttft": (first or end) - start,
            "seconds": end - start,
            "png_bytes": len(png) if png is not None else 0,
            "reply": "".join(text),
        }

    plain = request(None)["prompt"]  # the question's tokens without an image
    labels = [f"{w}x{h}" for w, h in sizes]
    if args.text:
        targets = [int(t) for t in args.text.split(",")]
        labels = [f"text {t}" for t in targets]
        probe = excerpt(4000)
        per_char = (request(None, probe + "\n\n")["prompt"] - plain) / len(probe)  # also the unmeasured request
    else:
        w0, h0 = min(sizes, key=lambda s: s[0] * s[1])
        request(screenshot(w0, h0, lines, rng))  # not measured: the first request after a start

    def one(label: str) -> dict[str, Any]:
        if label.startswith("text "):
            return request(None, excerpt(round(int(label[5:]) / per_char)) + "\n\n")
        w, h = (int(v) for v in label.split("x"))
        return request(screenshot(w, h, lines, rng))

    print(f"{model}: {len(labels)} sizes x {args.repeats}, max_tokens {args.max_tokens}; the question alone is {plain}")
    print(" round       size  image tokens  cached  ttft s  reply")
    rows: list[dict[str, Any]] = []
    for r in range(args.repeats):
        for label in labels:
            row = one(label) | {"round": r, "size": label}
            row["image_tokens"] = row["prompt"] - plain
            rows.append(row)
            print(
                f"{r:6d}  {row['size']:>9}  {row['image_tokens']:12d}  {row['cached']:6d}  {row['ttft']:6.2f}  "
                f"{row['reply'][:40]!r}"
            )
    print("\n     size  image tokens  median ttft s   lowest  highest  image tok/s (median)")
    summary = {}
    for label in labels:
        mine = [x for x in rows if x["size"] == label]
        times = [x["ttft"] for x in mine]
        tokens = sorted({x["image_tokens"] for x in mine})
        median = statistics.median(times)
        summary[label] = {"image_tokens": tokens, "median": median, "lowest": min(times), "highest": max(times)}
        shown = ",".join(str(t) for t in tokens)
        rate = tokens[0] / median
        print(f"{label:>9}  {shown:>12}  {median:13.2f}  {min(times):7.2f}  {max(times):7.2f}  {rate:12.0f}")
    total_time = sum(x["ttft"] for x in rows)
    total_tokens = sum(x["prompt"] - x["cached"] for x in rows)
    per_request = statistics.median(x["ttft"] for x in rows)
    print(
        f"\n{len(rows)} requests: median ttft {per_request:.2f} s; total {total_time:.1f} s for {total_tokens} prompt "
        f"tokens prefilled, {total_tokens / total_time:.0f} tok/s"
    )
    if args.json:
        out = {
            "model": model,
            "base_url": args.base_url,
            "date": time.strftime("%Y-%m-%d %H:%M"),
            "question_tokens": plain,
            "max_tokens": args.max_tokens,
            "requests": rows,
            "sizes": summary,
            "median_ttft": per_request,
            "total_seconds": total_time,
            "total_tokens": total_tokens,
        }
        Path(args.json).write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
