"""The float64 reference of the mmproj vision encoder (docs/08-vision.md, section 7, step V1).

numpy only, written from section 3 of docs/08 (llama.cpp's `tools/mtmd/models/qwen3vl.cpp` and the helpers it
calls), independent of ugollm's tinygrad code. It shares only the file reader, `ugollm.vision.mmproj`.

The encoder, for an image of ph x pw patches (16 pixels each), N = ph·pw:
1. both patch kernels on the image, added, in the merge order (merge row, merge column, then the patch's row and
   column inside its 2x2 group), plus the patch bias;
2. the 48x48 position table, interpolated bilinearly with aligned corners to ph x pw, in the same order, added;
3. 27 layers: LayerNorm, QKV, the 2-D rotary (pairs (i, i+36) of each 72-dim head: i < 18 turn by the patch's row,
   the others by its column, each half with frequencies 10000^(-2j/36) from j = 0), full attention, output
   projection, residual; LayerNorm, up, GELU (tanh form), down, residual;
4. the post LayerNorm, rows of 4 patches concatenated (4,608), `mm.0`, GELU, `mm.2`.

`mimic` applies llama.cpp's own CPU roundings, for the comparison with its stage dumps only: the image and the
patch kernels in float16 (`IM2COL` to f16, the kernel converted to it), the inputs of every product with a BF16
weight rounded to BF16 (its dot-product type), Q, K and V in float16 (flash attention) and GELU through ggml's
float16 table. Everything else stays float64. Without it the result is the float64 value that the gates use.

`controls` are wrong on purpose, to show the comparison sees each mistake: `swap_xy` (rotary rows and columns
exchanged), `row_major` (no merge order), `no_patch_bias`, `one_kernel` (the second patch kernel left out) and
`pos_transposed` (the position table read as columns by rows).

Every product runs in row blocks on a thread pool, with OpenBLAS held to one thread per call: numpy's elementwise
operations are single-threaded, and attention at 65,536 patches is 16 · 65,536² scores per layer, in tiles.

Commands:
- `dumps FAMILY`: the rainbow image of `llama-mtmd-debug`, raw in [0, 1] as that tool feeds it, compared with
  the stored dump (`tests/golden/vision/encoder/`), with and without `mimic`, and each control with `mimic`;
- `stats FAMILY IMAGE...`: the largest |value| of every stage on normalised images, and the BF16 weights that are
  not exact in float16;
- `mimic FAMILY IMAGE...`: llama.cpp's CPU roundings against float64 on normalised images, as relative RMS errors,
  the measure the tinygrad encoder's gates use (`tools/vision_encoder_check.py`).
FAMILY is `qwen4-35b-a3b` or `qwen3.8-flash-next`.
"""

from __future__ import annotations

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # the parallelism is the row blocks' (module docstring)

import argparse
import gzip
import json
import math
import re
import sys
import time
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from ugollm.vision import mmproj
from ugollm.weights.resolve import model_dir

ROOT = Path(__file__).resolve().parent.parent
DUMPS = ROOT / "tests" / "golden" / "vision" / "encoder"
IMAGES = ROOT / "tests" / "golden" / "vision" / "images"
FAMILIES = {
    "qwen4-35b-a3b": "Qwen4-35B-A3B-GGUF/mmproj-BF16.gguf",
    "qwen3.8-flash-next": "Qwen3.8-Flash-Next/mmproj-BF16.gguf",
}
CONTROLS = ("swap_xy", "row_major", "no_patch_bias", "one_kernel", "pos_transposed")
THREADS = os.cpu_count() or 8
PRINTED = 5e-5  # the dumps print 4 decimals
TASK_BYTES = 128 << 20  # one attention task's scores

_pool: ThreadPoolExecutor | None = None


def pool() -> ThreadPoolExecutor:
    global _pool
    if _pool is None:
        _pool = ThreadPoolExecutor(THREADS)
    return _pool


def mmproj_path(family: str) -> Path:
    return model_dir() / FAMILIES[family]


# --- roundings (mimic) -----------------------------------------------------------------------------------------


def f16(x: np.ndarray) -> np.ndarray:
    return x.astype(np.float16).astype(np.float64)


def bf16(x: np.ndarray) -> np.ndarray:
    """Round to BF16 through float32, to nearest even, as ggml's `ggml_cpu_fp32_to_bf16` does (no NaNs here)."""
    u = x.astype(np.float32).view(np.uint32)
    u = (u + (((u >> 16) & 1) + 0x7FFF)) & 0xFFFF0000
    return u.view(np.float32).astype(np.float64)


def gelu(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x**3)))


def gelu_table(x: np.ndarray) -> np.ndarray:
    """ggml's CPU GELU: below -10 zero, from 10 the identity, between through a float16 table of f16 inputs."""
    xf = x.astype(np.float32).astype(np.float64)
    looked = f16(gelu(f16(xf)))
    return np.where(xf <= -10.0, 0.0, np.where(xf >= 10.0, xf, looked))


# --- the image's grid ------------------------------------------------------------------------------------------


def merge_order(ph: int, pw: int, merge: int = 2) -> np.ndarray:
    """For each sequence position, the row-major patch index (y·pw + x): merge row, merge column, then the patch's
    row and column inside the group, as llama.cpp's position loop writes them (`mtmd-subcontext.cpp`)."""
    out = []
    for ty in range(ph // merge):
        for tx in range(pw // merge):
            for dy in range(merge):
                for dx in range(merge):
                    out.append((ty * merge + dy) * pw + tx * merge + dx)
    return np.array(out, dtype=np.int64)


def interpolate(table: np.ndarray, ph: int, pw: int) -> np.ndarray:
    """The (side·side, width) position table, rows y·side + x, resized bilinearly with aligned corners to
    (ph, pw, width): ggml's `UPSCALE` with `GGML_SCALE_FLAG_ALIGN_CORNERS`, in float64."""
    side = round(math.sqrt(table.shape[0]))
    grid = table.reshape(side, side, -1)

    def axis(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        src = np.arange(n) * ((side - 1) / (n - 1)) if n > 1 else np.zeros(1)
        lo = np.clip(np.floor(src).astype(np.int64), 0, side - 1)
        hi = np.clip(lo + 1, 0, side - 1)
        return lo, hi, np.clip(src - lo, 0.0, 1.0)

    y0, y1, dy = axis(ph)
    x0, x1, dx = axis(pw)
    dy, dx = dy[:, None, None], dx[None, :, None]
    a, b = grid[y0][:, x0], grid[y0][:, x1]
    c, d = grid[y1][:, x0], grid[y1][:, x1]
    return a * (1 - dx) * (1 - dy) + b * dx * (1 - dy) + c * (1 - dx) * dy + d * dx * dy


def rotary(ys: np.ndarray, xs: np.ndarray, head_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """cos and sin, (N, head_dim/2): pair j < head_dim/4 turns by the row, the rest by the column."""
    quarter = head_dim // 4
    freq = 10000.0 ** (-2.0 * np.arange(quarter) / (head_dim // 2))
    angle = np.concatenate([ys[:, None] * freq[None], xs[:, None] * freq[None]], axis=1).astype(np.float64)
    return np.cos(angle), np.sin(angle)


def rotate(a: np.ndarray, cos: np.ndarray, sin: np.ndarray) -> np.ndarray:
    """a (N, heads, head_dim): pairs (j, j + head_dim/2)."""
    half = a.shape[-1] // 2
    x0, x1 = a[..., :half], a[..., half:]
    c, s = cos[:, None, :], sin[:, None, :]
    return np.concatenate([x0 * c - x1 * s, x0 * s + x1 * c], axis=-1)


# --- products and attention ------------------------------------------------------------------------------------


def blocks(n: int, parts: int = THREADS) -> list[tuple[int, int]]:
    step = max(1, -(-n // parts))
    return [(lo, min(n, lo + step)) for lo in range(0, n, step)]


def linear(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    out = np.empty((x.shape[0], w.shape[0]))

    def run(lo: int, hi: int) -> None:
        np.matmul(x[lo:hi], w.T, out=out[lo:hi])
        out[lo:hi] += b

    list(pool().map(lambda r: run(*r), blocks(x.shape[0])))
    return out


def layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray, eps: float) -> np.ndarray:
    mean = x.mean(-1, keepdims=True)
    var = ((x - mean) ** 2).mean(-1, keepdims=True)
    return (x - mean) / np.sqrt(var + eps) * w + b


def attention(q: np.ndarray, k: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Full, non-causal; q, k, v (N, heads, head_dim) -> (N, heads·head_dim). Query tiles on the pool."""
    n, heads, hd = q.shape
    qh = np.ascontiguousarray(q.transpose(1, 0, 2)) * (1.0 / math.sqrt(hd))
    kh = np.ascontiguousarray(k.transpose(1, 2, 0))
    vh = np.ascontiguousarray(v.transpose(1, 0, 2))
    out = np.empty((n, heads, hd))
    tile = int(min(n, max(1, TASK_BYTES // (8 * n))))

    def run(task: tuple[int, int, int]) -> None:
        h, lo, hi = task
        s = qh[h, lo:hi] @ kh[h]
        s -= s.max(axis=1, keepdims=True)
        np.exp(s, out=s)
        out[lo:hi, h] = (s @ vh[h]) / s.sum(axis=1, keepdims=True)

    tasks = [(h, lo, min(n, lo + tile)) for h in range(heads) for lo in range(0, n, tile)]
    list(pool().map(run, tasks))
    return out.reshape(n, heads * hd)


# --- the encoder -----------------------------------------------------------------------------------------------


@dataclass
class Weights:
    s: mmproj.Settings
    t: dict[str, np.ndarray]

    @classmethod
    def load(cls, m: mmproj.MMProj) -> Weights:
        return cls(m.settings, {name: m.array(name).astype(np.float64) for name in m.tensors})

    def __getitem__(self, name: str) -> np.ndarray:
        return self.t[name]


def raw_rainbow(n: int) -> np.ndarray:
    """`llama-mtmd-debug -p encode --image rainbow -n N`: an HSV wheel, raw in [0, 1], float32 as the tool makes it."""
    y, x = np.meshgrid(np.arange(n, dtype=np.float32), np.arange(n, dtype=np.float32), indexing="ij")
    c = np.float32(n / 2.0)
    dx, dy = x - c, y - c
    hue = np.arctan2(dy, dx) / np.float32(2.0 * 3.14159265)
    hue = np.where(hue < 0, hue + np.float32(1.0), hue).astype(np.float32)
    sat = np.minimum(np.sqrt(dx * dx + dy * dy) / np.sqrt(c * c + c * c), np.float32(1.0)).astype(np.float32)
    h6 = (hue * np.float32(6.0)).astype(np.float32)
    i6 = h6.astype(np.int32)
    f = (h6 - i6).astype(np.float32)
    one = np.ones_like(f)
    p, q, t = one - sat, one - sat * f, one - sat * (one - f)
    table = [(one, t, p), (q, one, p), (p, one, t), (p, q, one), (t, p, one), (one, p, q)]
    rgb = np.zeros((n, n, 3), dtype=np.float32)
    for k, (r, g, b) in enumerate(table):
        sel = (i6 % 6) == k
        for ch, val in enumerate((r, g, b)):
            rgb[..., ch] = np.where(sel, val, rgb[..., ch])
    return rgb


def normalise(rgb8: np.ndarray, s: mmproj.Settings) -> np.ndarray:
    """uint8 (H, W, 3) to the encoder's input: (x/255 - mean)/std, in float32 as llama.cpp computes it."""
    x = rgb8.astype(np.float32) / np.float32(255.0)
    return ((x - np.array(s.mean, dtype=np.float32)) / np.array(s.std, dtype=np.float32)).astype(np.float32)


def encode(
    w: Weights,
    image: np.ndarray,
    mimic: bool = False,
    controls: Iterable[str] = (),
    keep: Callable[[str], bool] = lambda name: True,
    stats: dict[str, float] | None = None,
) -> dict[str, np.ndarray]:
    """The encoder on an (H, W, 3) image already in its input range. Returns the stages `keep` names, with llama.cpp's
    stage names and shapes (its dimensions reversed: a (rows, width) array is its {width, rows})."""
    s, ctl = w.s, frozenset(controls)
    unknown = ctl - set(CONTROLS)
    if unknown:
        raise ValueError(f"unknown controls {sorted(unknown)}")
    height, width_px, _ = image.shape
    p, m = s.patch, s.merge
    if height % (p * m) or width_px % (p * m):
        raise ValueError(f"image {width_px}x{height} is not a multiple of {p * m} pixels")
    ph, pw = height // p, width_px // p
    n, width, heads, hd = ph * pw, s.width, s.heads, s.head_dim
    out: dict[str, np.ndarray] = {}

    def stage(name: str, a: np.ndarray) -> None:
        if stats is not None:
            stats[name] = max(stats.get(name, 0.0), float(np.abs(a).max()))
        if keep(name):
            out[name] = a

    img = image.astype(np.float64)
    k0 = w["v.patch_embd.weight"].reshape(width, 3 * p * p)
    k1 = w["v.patch_embd.weight.1"].reshape(width, 3 * p * p)
    if mimic:
        img, k0, k1 = f16(img), f16(k0), f16(k1)
    # each row-major patch as (channel, row, column), the kernels' order
    patches = np.ascontiguousarray(img.reshape(ph, p, pw, p, 3).transpose(0, 2, 4, 1, 3).reshape(n, 3 * p * p))
    zero = np.zeros(width)
    emb = linear(patches, k0, zero)
    if "one_kernel" not in ctl:
        emb += linear(patches, k1, zero)
    order = np.arange(n) if "row_major" in ctl else merge_order(ph, pw, m)
    x = emb[order]
    if "no_patch_bias" not in ctl:
        x = x + w["v.patch_embd.bias"]
    stage("patch_bias", x)

    table = w["v.position_embd.weight"]
    if "pos_transposed" in ctl:
        side = s.table
        table = table.reshape(side, side, width).transpose(1, 0, 2).reshape(side * side, width)
    pos = interpolate(table, ph, pw)
    stage("pos_table", pos.transpose(2, 0, 1))
    x = x + pos.reshape(n, width)[order]
    stage("inp_pos_emb", x)

    ys, xs = order // pw, order % pw
    if "swap_xy" in ctl:
        ys, xs = xs, ys
    cos, sin = rotary(ys, xs, hd)
    to_bf16 = bf16 if mimic else (lambda a: a)
    act = gelu_table if mimic else gelu

    for i in range(s.layers):
        b = f"v.blk.{i}."
        h = layernorm(x, w[b + "ln1.weight"], w[b + "ln1.bias"], s.eps)
        stage(f"ln1-{i}", h)
        qkv = linear(to_bf16(h), w[b + "attn_qkv.weight"], w[b + "attn_qkv.bias"])
        q = rotate(qkv[:, :width].reshape(n, heads, hd), cos, sin)
        k = rotate(qkv[:, width : 2 * width].reshape(n, heads, hd), cos, sin)
        v = qkv[:, 2 * width :].reshape(n, heads, hd)
        stage(f"Qcur_rope-{i}", q)
        stage(f"Kcur_rope-{i}", k)
        stage(f"Vcur-{i}", v)
        if mimic:
            q, k, v = f16(q), f16(k), f16(v)
        a = attention(q, k, v)
        stage(f"kqv_out-{i}", a)
        a = linear(to_bf16(a), w[b + "attn_out.weight"], w[b + "attn_out.bias"])
        stage(f"attn_out-{i}", a)
        x = x + a
        stage(f"ffn_inp-{i}", x)
        h = layernorm(x, w[b + "ln2.weight"], w[b + "ln2.bias"], s.eps)
        stage(f"ffn_inp_normed-{i}", h)
        u = linear(to_bf16(h), w[b + "ffn_up.weight"], w[b + "ffn_up.bias"])
        stage(f"ffn_up_b-{i}", u)
        g = act(u)
        stage(f"ffn_gelu-{i}", g)
        d = linear(to_bf16(g), w[b + "ffn_down.weight"], w[b + "ffn_down.bias"])
        stage(f"ffn_out-{i}", d)
        x = x + d
        stage(f"layer_out-{i}", x)

    y = layernorm(x, w["v.post_ln.weight"], w["v.post_ln.bias"], s.eps)
    stage(f"norm_b-{s.layers}", y)
    rows = y.reshape(n // (m * m), m * m * width)
    u = linear(to_bf16(rows), w["mm.0.weight"], w["mm.0.bias"])
    stage("ffn_up_b", u)
    g = act(u)
    stage("ffn_gelu", g)
    e = linear(to_bf16(g), w["mm.2.weight"], w["mm.2.bias"])
    stage("embeddings", e)
    return out


# --- llama-mtmd-debug's dumps ----------------------------------------------------------------------------------

_HEAD = re.compile(r"^common_debug_cb_eval:\s+(.+?) = \((\w+)\)\s+(\w+)\(.*\) = \{([\d, ]+)\}$")
_NUM = re.compile(r"-?\d+\.\d+|-?nan|-?inf")


@dataclass
class Dumped:
    name: str
    op: str
    ne: tuple[int, ...]  # ggml order, innermost first
    entries: dict[tuple[int, ...], float]  # numpy index (ggml's reversed) -> printed value
    total: float


def _shown(n: int, k: int = 3) -> list[int]:
    return list(range(n)) if n <= 2 * k else [*range(k), *range(n - k, n)]


def read_dump(path: Path) -> list[Dumped]:
    """Each stage of a stored dump, with its printed entries placed at their indices."""
    out: list[Dumped] = []
    with gzip.open(path, "rt") as f:
        lines = f.read().splitlines()
    i = 0
    while i < len(lines):
        head = _HEAD.match(lines[i])
        i += 1
        if not head:
            continue
        name, _, op, ne_s = head.groups()
        ne = tuple(int(v) for v in ne_s.split(","))
        rows: list[list[float]] = []
        total = math.nan
        while i < len(lines) and not lines[i].startswith("common_debug_cb_eval:"):
            line = lines[i].strip()
            i += 1
            if line.startswith("sum = "):
                total = float(line[6:])
            elif line.startswith("[") and line.endswith("],") and _NUM.search(line):
                rows.append([float(v) for v in _NUM.findall(line)])
        i0s, i1s, i2s, i3s = (_shown(d) for d in ne)
        entries: dict[tuple[int, ...], float] = {}
        it = iter(rows)
        for j3 in range(ne[3]):  # ggml prints every i3
            for j2 in i2s:
                for j1 in i1s:
                    row = next(it)
                    assert len(row) == len(i0s), (name, len(row), len(i0s))
                    for j0, val in zip(i0s, row, strict=True):
                        entries[(j3, j2, j1, j0)] = val
        del i3s
        out.append(Dumped(name, op, ne, entries, total))
    return out


def dumped_stages(dump: list[Dumped], layers: int) -> dict[str, Dumped]:
    """The dump's stages that the reference names: unique names, the position table (the one `UPSCALE`) and the
    last stage (the embeddings)."""
    names = [d.name for d in dump]
    wanted = {"patch_bias", "inp_pos_emb", f"norm_b-{layers}", "ffn_up_b", "ffn_gelu"}
    for i in range(layers):
        wanted |= {f"{k}-{i}" for k in ("ln1", "Qcur_rope", "Kcur_rope", "attn_out", "ffn_inp", "ffn_inp_normed")}
        wanted |= {f"{k}-{i}" for k in ("ffn_up_b", "ffn_gelu", "ffn_out", "layer_out")}
    out = {d.name: d for d in dump if d.name in wanted and names.count(d.name) == 1}
    upscale = [d for d in dump if d.op == "UPSCALE"]
    if len(upscale) == 1:
        out["pos_table"] = upscale[0]
    out["embeddings"] = dump[-1]
    return out


def compare_dump(ref: dict[str, np.ndarray], dumped: dict[str, Dumped]) -> dict[str, dict[str, float]]:
    """Per stage: the largest |difference| over the printed entries, less the printed precision (5e-5), relative to
    the reference stage's RMS over all its values (`rel`); also the largest |difference| itself and the RMS."""
    out: dict[str, dict[str, float]] = {}
    for name, d in dumped.items():
        if name not in ref:
            continue
        a = ref[name]
        a4 = a.reshape((1,) * (4 - a.ndim) + a.shape)
        if tuple(reversed(a4.shape)) != d.ne:
            raise AssertionError(f"{name}: reference {a.shape}, dump {d.ne}")
        worst = max(abs(a4[idx] - val) for idx, val in d.entries.items())
        rms = float(np.sqrt(np.mean(a * a)))
        out[name] = {"max_abs": float(worst), "rms": rms, "rel": max(0.0, float(worst) - PRINTED) / max(rms, 1e-12)}
        out[name]["sum_rel"] = float(abs(a.sum() - d.total) / max(np.abs(a).sum(), 1e-12))
    return out


def stage_order(layers: int) -> list[str]:
    names = ["patch_bias", "pos_table", "inp_pos_emb"]
    for i in range(layers):
        names += [f"{k}-{i}" for k in ("ln1", "Qcur_rope", "Kcur_rope", "attn_out", "ffn_inp", "ffn_inp_normed")]
        names += [f"{k}-{i}" for k in ("ffn_up_b", "ffn_gelu", "ffn_out", "layer_out")]
    return [*names, f"norm_b-{layers}", "ffn_up_b", "ffn_gelu", "embeddings"]


def summary(cmp: dict[str, dict[str, float]], layers: int) -> dict[str, float]:
    """The largest relative difference in each part of the encoder."""
    parts = {
        "input": ["patch_bias", "pos_table", "inp_pos_emb"],
        "layer 0": [n for n in cmp if n.endswith("-0") and not n.startswith("norm_b")],
        "layers 1-26": [n for n in cmp if re.search(r"-(\d+)$", n) and 0 < int(n.rsplit("-", 1)[1]) < layers],
        "layer_out 26": [f"layer_out-{layers - 1}"],
        "post_ln": [f"norm_b-{layers}"],
        "merger": ["ffn_up_b", "ffn_gelu", "embeddings"],
    }
    return {k: max((cmp[n]["rel"] for n in v if n in cmp), default=math.nan) for k, v in parts.items()}


def cmd_dumps(args: argparse.Namespace) -> int:
    path = DUMPS / f"{args.family}.mmproj-bf16.rainbow-256.txt.gz"
    m = mmproj.read(mmproj_path(args.family))
    t0 = time.time()
    w = Weights.load(m)
    print(f"{m.path}: loaded in {time.time() - t0:.1f} s")
    dumped = dumped_stages(read_dump(path), m.settings.layers)
    print(f"{path.name}: {len(dumped)} stages compared")
    image = raw_rainbow(256).astype(np.float64)
    runs: dict[str, Any] = {}
    plan = [("mimic", True, ()), ("float64", False, ())] + [(f"mimic, {c}", True, (c,)) for c in CONTROLS]
    for label, mimic, ctl in plan:
        t0 = time.time()
        ref = encode(w, image, mimic=mimic, controls=ctl)
        cmp = compare_dump(ref, dumped)
        parts = summary(cmp, m.settings.layers)
        runs[label] = {"parts": parts, "stages": cmp, "seconds": time.time() - t0}
        print(f"{label:<26} " + ", ".join(f"{k} {v:.2e}" for k, v in parts.items()))
        if label in ("mimic", "float64"):
            worst = sorted(cmp.items(), key=lambda kv: -kv[1]["rel"])[:3]
            print("    worst: " + ", ".join(f"{k} {v['rel']:.2e} (|d| {v['max_abs']:.1e})" for k, v in worst))
            for name in ("patch_bias", "pos_table", "inp_pos_emb", "Qcur_rope-0", "layer_out-0", "embeddings"):
                if name in cmp:
                    c = cmp[name]
                    print(f"    {name:<14} |d| {c['max_abs']:.2e}, rms {c['rms']:.3g}, sum rel {c['sum_rel']:.1e}")
            layers = m.settings.layers
            print(
                "    layer_out rel: "
                + ", ".join(f"{i} {cmp[f'layer_out-{i}']['rel']:.1e}" for i in (0, 3, 6, 9, 13, 17, 21, 24, layers - 1))
            )
    if args.out:
        Path(args.out).write_text(json.dumps({"family": args.family, "dump": path.name, "runs": runs}, indent=1))
        print(f"wrote {args.out}")
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from vision_capture import read_png

    m = mmproj.read(mmproj_path(args.family))
    inexact: dict[str, tuple[int, int, int]] = {}
    for name, t in m.tensors.items():
        if t.ggml_type != mmproj.BF16:
            continue
        a = m.array(name)
        h = a.astype(np.float16)
        overflow = int(np.count_nonzero(np.isinf(h) & np.isfinite(a)))
        inexact[name] = (int(np.count_nonzero(h.astype(np.float32) != a)), overflow, a.size)
    bad = {k: v for k, v in inexact.items() if v[0]}
    total = sum(v[2] for v in inexact.values())
    print(
        f"BF16 tensors: {len(inexact)}, {total:,} values; not exact in float16: {sum(v[0] for v in bad.values()):,}"
        f" in {len(bad)} tensors, overflowing {sum(v[1] for v in bad.values())}"
    )
    for k, v in sorted(bad.items(), key=lambda kv: -kv[1][0])[:8]:
        print(f"    {k}: {v[0]:,} of {v[2]:,} ({v[1]} overflow)")
    w = Weights.load(m)
    stats: dict[str, float] = {}
    for name in args.images:
        rgb = read_png(IMAGES / name if not Path(name).exists() else Path(name))
        t0 = time.time()
        encode(w, normalise(rgb, m.settings), keep=lambda _: False, stats=stats)
        print(f"{name}: {rgb.shape[1]}x{rgb.shape[0]} in {time.time() - t0:.1f} s")
    layers = m.settings.layers

    def worst(prefix: str) -> tuple[float, int]:
        vals = [(stats[f"{prefix}-{i}"], i) for i in range(layers)]
        return max(vals)

    print("largest |value| (over the images):")
    for prefix in ("ln1", "Qcur_rope", "Kcur_rope", "Vcur", "kqv_out", "ffn_inp_normed", "ffn_up_b", "ffn_gelu"):
        v, i = worst(prefix)
        print(f"    {prefix:<16} {v:12.4g} (layer {i})")
    for prefix in ("ffn_inp", "layer_out"):
        v, i = worst(prefix)
        print(f"    {prefix:<16} {v:12.4g} (layer {i}; residual, float32)")
    for name in ("patch_bias", "inp_pos_emb", f"norm_b-{layers}", "ffn_up_b", "ffn_gelu", "embeddings"):
        print(f"    {name:<16} {stats[name]:12.4g}")
    if args.out:
        Path(args.out).write_text(json.dumps({"inexact": inexact, "max_abs": stats}, indent=1))
    return 0


def cmd_mimic(args: argparse.Namespace) -> int:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from vision_capture import read_png

    m = mmproj.read(mmproj_path(args.family))
    w = Weights.load(m)
    layers = m.settings.layers
    names = ["inp_pos_emb", "layer_out-0", f"layer_out-{layers // 2}", f"layer_out-{layers - 1}", "embeddings"]
    results: dict[str, dict[str, float]] = {}
    for name in args.images:
        rgb = read_png(IMAGES / name if not Path(name).exists() else Path(name))
        image = normalise(rgb, m.settings).astype(np.float64)
        exact = encode(w, image, keep=lambda n: n in names)
        rounded = encode(w, image, mimic=True, keep=lambda n: n in names)
        results[name] = {n: float(np.linalg.norm(rounded[n] - exact[n]) / np.linalg.norm(exact[n])) for n in names}
        print(f"{name}: " + ", ".join(f"{n} {v:.2e}" for n, v in results[name].items()))
    if args.out:
        Path(args.out).write_text(json.dumps(results, indent=1))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("dumps")
    d.add_argument("family", choices=sorted(FAMILIES))
    d.add_argument("--out")
    s = sub.add_parser("stats")
    s.add_argument("family", choices=sorted(FAMILIES))
    s.add_argument("images", nargs="+")
    s.add_argument("--out")
    r = sub.add_parser("mimic")
    r.add_argument("family", choices=sorted(FAMILIES))
    r.add_argument("images", nargs="+")
    r.add_argument("--out")
    args = ap.parse_args(argv)
    return {"dumps": cmd_dumps, "stats": cmd_stats, "mimic": cmd_mimic}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
