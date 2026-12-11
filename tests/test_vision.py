"""The vision encoder (docs/08-vision.md, step V1): the mmproj reader, the host-side grid tables, the float64
reference (`tools/vision_reference.py`) and the tinygrad encoder on a miniature mmproj file, on the CPU.

The stored llama.cpp dump is square (16 x 16 patches), so it cannot tell rows from columns. Here the merge order is
derived three ways on non-square grids, one of them a literal transcription of llama.cpp's reshape chain
(`tools/mtmd/models/qwen3vl.cpp`), and the position table is checked for orientation with a table whose values
are their own coordinates.
"""

from __future__ import annotations

import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np  # before vision_reference, which holds OpenBLAS to one thread only if it loads numpy first
import pytest

from ugollm.vision import grid, mmproj

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import vision_reference as ref

GRIDS = [(16, 16), (38, 74), (74, 38), (2, 64), (64, 2)]


# --- llama.cpp's reshape chain, transcribed ---------------------------------------------------------------------
# A ggml tensor with ne = (ne0, ne1, ne2, ne3), innermost first, is held here as a numpy array of shape
# (ne3, ne2, ne1, ne0): a ggml reshape of a contiguous tensor is then a numpy reshape.


def ggml_permute(a: np.ndarray, *ax: int) -> np.ndarray:
    """ggml_permute(a, ax0, ax1, ax2, ax3): source axis i goes to position ax_i."""
    perm = [0] * 4
    for i, to in enumerate(ax):
        perm[3 - to] = 3 - i
    return a.transpose(perm)


def ggml_spatial_merge(inp: np.ndarray, n_embd: int, px: int, py: int) -> np.ndarray:
    """qwen3vl.cpp's spatial merge of the patch embedding, ne [w, h, c, b] -> [c, w·h, b]."""
    x = ggml_permute(inp, 1, 2, 0, 3)  # [w, h, c, b] -> [c, w, h, b]
    x = x.reshape(1, py, px // 2, n_embd * 2)  # ggml_cont_4d(n_embd * 2, px / 2, py, 1)
    x = x.reshape(py // 2, 2, px // 2, n_embd * 2)  # ggml_reshape_4d(n_embd * 2, px / 2, 2, py / 2)
    x = ggml_permute(x, 0, 2, 1, 3)
    return x.reshape(1, 1, px * py, n_embd)  # ggml_cont_3d(n_embd, px * py, 1)


@pytest.mark.parametrize(("ph", "pw"), GRIDS)
def test_merge_order_three_ways(ph: int, pw: int) -> None:
    index = np.arange(ph * pw, dtype=np.float64).reshape(1, 1, ph, pw)  # ne [w, h, c=1, b=1]: value y·pw + x
    chain = ggml_spatial_merge(index, 1, pw, ph).reshape(-1).astype(np.int64)
    assert np.array_equal(grid.merge_order(ph, pw), chain)
    assert np.array_equal(ref.merge_order(ph, pw), chain)
    assert sorted(chain.tolist()) == list(range(ph * pw))


@pytest.mark.parametrize(("ph", "pw"), GRIDS)
def test_position_table_orientation(ph: int, pw: int) -> None:
    side = 48
    y, x = np.meshgrid(np.arange(side), np.arange(side), indexing="ij")
    table = np.stack([y, x], -1).reshape(side * side, 2).astype(np.float32)  # each row holds its own (y, x)
    order = grid.merge_order(ph, pw)
    ys, xs = order // pw, order % pw
    want = np.stack([ys * (side - 1) / (ph - 1), xs * (side - 1) / (pw - 1)], -1)
    assert np.allclose(grid.positions(table, ph, pw, order), want, atol=1e-4)
    # the reference's interpolation, then llama.cpp's chain: (n_embd, w, h) rows y·w + x, merged like the patches
    resized = ref.interpolate(table.astype(np.float64), ph, pw)  # (ph, pw, 2)
    as_ggml = resized.transpose(2, 0, 1).reshape(1, 2, ph, pw)  # ne [w, h, c, b]
    merged = ggml_spatial_merge(as_ggml, 2, pw, ph).reshape(ph * pw, 2)
    assert np.allclose(merged, want, atol=1e-9)


def test_rotary_and_patches_agree_with_the_reference() -> None:
    ph, pw, hd = 38, 74, 72
    order = grid.merge_order(ph, pw)
    cos, sin = grid.rotary(order, pw, hd)
    rcos, rsin = ref.rotary(order // pw, order % pw, hd)
    assert np.allclose(cos, rcos, atol=1e-6) and np.allclose(sin, rsin, atol=1e-6)
    assert np.allclose(cos[:, 0], np.cos(order // pw), atol=1e-6)  # pair 0 turns by the row, at frequency 1
    assert np.allclose(sin[:, hd // 4], np.sin(order % pw), atol=1e-6)  # the first column pair, frequency 1
    rng = np.random.default_rng(0)
    image = rng.standard_normal((ph * 16, pw * 16, 3)).astype(np.float32)
    rows = grid.patches(image, 16, order)
    for k in (0, 1, 2, 3, 4, len(order) - 1):
        y, x = divmod(int(order[k]), pw)
        want = image[y * 16 : (y + 1) * 16, x * 16 : (x + 1) * 16].transpose(2, 0, 1).reshape(-1)
        assert np.array_equal(rows[k], want)


def test_rainbow_matches_the_dumped_input() -> None:
    """llama-mtmd-debug's first stage is its image unfolded (IM2COL, float16): the first patch's red row."""
    rgb = ref.raw_rainbow(256)
    dump = ref.read_dump(ref.DUMPS / "qwen4-35b-a3b.mmproj-bf16.rainbow-256.txt.gz")
    first = dump[0]
    assert first.op == "IM2COL" and first.ne == (768, 16, 16, 1)
    # entry (i0, x patch 0, y patch 0): i0 = channel·256 + row·16 + column
    for (_, j2, j1, j0), value in first.entries.items():
        c, rest = divmod(j0, 256)
        r, col = divmod(rest, 16)
        assert abs(float(np.float16(rgb[j2 * 16 + r, j1 * 16 + col, c])) - value) <= 5e-5


def test_dump_parser_and_stage_names() -> None:
    dump = ref.read_dump(ref.DUMPS / "qwen4-35b-a3b.mmproj-bf16.rainbow-256.txt.gz")
    assert len(dump) == 610
    stages = ref.dumped_stages(dump, 27)
    assert len(stages) == 277 and stages["embeddings"].ne == (2048, 64, 1, 1)
    assert stages["pos_table"].op == "UPSCALE" and stages["Qcur_rope-0"].ne == (72, 16, 256, 1)
    assert stages["patch_bias"].entries[(0, 0, 0, 0)] == pytest.approx(0.0863)
    assert stages["patch_bias"].total == pytest.approx(5269.952148)


# --- a miniature mmproj file ------------------------------------------------------------------------------------

TINY = {"width": 64, "heads": 4, "ffn": 96, "layers": 2, "patch": 16, "merge": 2, "out": 48, "side": 4}


def _kv_bytes(key: str, value: Any) -> bytes:
    def string(s: str) -> bytes:
        raw = s.encode()
        return struct.pack("<Q", len(raw)) + raw

    def typed(v: Any) -> tuple[int, bytes]:
        if isinstance(v, bool):
            return 7, struct.pack("<?", v)
        if isinstance(v, int):
            return 4, struct.pack("<I", v)
        if isinstance(v, float):
            return 6, struct.pack("<f", v)
        if isinstance(v, str):
            return 8, string(v)
        items = [typed(x) for x in v]
        return 9, struct.pack("<IQ", items[0][0], len(items)) + b"".join(b for _, b in items)

    t, body = typed(value)
    return string(key) + struct.pack("<I", t) + body


def write_mmproj(path: Path, seed: int = 0, projector: str = "qwen3vl_merger", drop: str = "") -> Path:
    c, rng = TINY, np.random.default_rng(seed)
    w, f, p, g = c["width"], c["ffn"], c["patch"], c["merge"] ** 2
    v = "clip.vision."
    kv: dict[str, Any] = {
        "general.architecture": "clip",
        "clip.has_vision_encoder": True,
        "clip.projector_type": projector,
        v + "embedding_length": w,
        v + "attention.head_count": c["heads"],
        v + "feed_forward_length": f,
        v + "block_count": c["layers"],
        v + "patch_size": p,
        v + "spatial_merge_size": c["merge"],
        v + "projection_dim": c["out"],
        v + "attention.layer_norm_epsilon": 1e-6,
        v + "image_mean": [0.5, 0.5, 0.5],
        v + "image_std": [0.5, 0.5, 0.5],
        v + "is_deepstack_layers": [False] * c["layers"],
    }

    def lin(o: int, i: int) -> tuple[tuple[int, ...], str, np.ndarray]:
        return (o, i), "BF16", rng.standard_normal((o, i)) / np.sqrt(i)

    def vec(n: int, scale: float = 0.05, base: float = 0.0) -> tuple[tuple[int, ...], str, np.ndarray]:
        return (n,), "F32", base + scale * rng.standard_normal(n)

    tensors: dict[str, tuple[tuple[int, ...], str, np.ndarray]] = {
        "v.patch_embd.weight": ((w, 3, p, p), "F32", rng.standard_normal((w, 3, p, p)) / 30),
        "v.patch_embd.weight.1": ((w, 3, p, p), "F32", rng.standard_normal((w, 3, p, p)) / 30),
        "v.patch_embd.bias": vec(w),
        "v.position_embd.weight": ((c["side"] ** 2, w), "F32", 0.1 * rng.standard_normal((c["side"] ** 2, w))),
        "v.post_ln.weight": vec(w, 0.1, 1.0),
        "v.post_ln.bias": vec(w),
        "mm.0.weight": lin(g * w, g * w),
        "mm.0.bias": vec(g * w),
        "mm.2.weight": lin(c["out"], g * w),
        "mm.2.bias": vec(c["out"]),
    }
    for i in range(c["layers"]):
        b = f"v.blk.{i}."
        tensors |= {
            b + "ln1.weight": vec(w, 0.1, 1.0),
            b + "ln1.bias": vec(w),
            b + "ln2.weight": vec(w, 0.1, 1.0),
            b + "ln2.bias": vec(w),
            b + "attn_qkv.weight": lin(3 * w, w),
            b + "attn_qkv.bias": vec(3 * w),
            b + "attn_out.weight": lin(w, w),
            b + "attn_out.bias": vec(w),
            b + "ffn_up.weight": lin(f, w),
            b + "ffn_up.bias": vec(f),
            b + "ffn_down.weight": lin(w, f),
            b + "ffn_down.bias": vec(w),
        }
    tensors.pop(drop, None)
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kv)) + b"".join(_kv_bytes(k, x) for k, x in kv.items())
    data, offset = b"", 0
    for name, (shape, kind, values) in tensors.items():
        if kind == "BF16":
            u = values.astype(np.float32).view(np.uint32)
            raw = ((u + (((u >> 16) & 1) + 0x7FFF)) >> 16).astype(np.uint16).tobytes()
        else:
            raw = values.astype(np.float32).tobytes()
        dims = tuple(reversed(shape))
        head += _kv_bytes(name, "")[: -len(struct.pack("<I", 8)) - 8]  # the name, as a GGUF string
        head += struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        head += struct.pack("<IQ", 30 if kind == "BF16" else 0, offset)
        raw += b"\0" * ((-len(raw)) % 32)
        data, offset = data + raw, offset + len(raw)
    head += b"\0" * ((-len(head)) % 32)
    path.write_bytes(head + data)
    return path


def test_reader_settings_and_values(tmp_path: Path) -> None:
    m = mmproj.read(write_mmproj(tmp_path / "tiny.gguf"))
    s = m.settings
    assert (s.width, s.heads, s.head_dim, s.layers, s.out, s.table) == (64, 4, 16, 2, 48, 4)
    assert m.raw("v.blk.0.attn_qkv.weight").dtype == np.uint16
    w = m.array("v.blk.0.attn_qkv.weight")
    assert w.dtype == np.float32 and w.shape == (192, 64) and np.all(w.view(np.uint32) & 0xFFFF == 0)
    assert m.array("v.patch_embd.weight").shape == (64, 3, 16, 16)


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [({"projector": "qwen2vl_merger"}, "only qwen3vl_merger"), ({"drop": "v.blk.1.ffn_up.bias"}, "no tensor")],
)
def test_reader_refuses(tmp_path: Path, kwargs: dict[str, str], message: str) -> None:
    with pytest.raises(mmproj.MMProjError, match=message):
        mmproj.read(write_mmproj(tmp_path / "bad.gguf", **kwargs))


def test_tiny_encoder_matches_the_reference(tmp_path: Path) -> None:
    """The tinygrad encoder on the CPU device against the float64 reference. A 4 x 6 grid (24 patches) pads to one
    block of 512 and masks 488 keys; a 64 x 72 grid (4,608 patches) runs a block of 4,096 and one of 512, and its
    query tiles step over key blocks of both sizes."""
    from ugollm.tg import default_device
    from ugollm.vision.encoder import Encoder

    assert default_device() == "CPU"  # conftest's choice reaches the encoder (it imports tinygrad through ugollm.tg)
    m = mmproj.read(write_mmproj(tmp_path / "tiny.gguf"))
    w = ref.Weights.load(m)
    rng = np.random.default_rng(1)
    for h, wd, cap in ((64, 96, 512), (1024, 1152, 5120)):
        image = rng.uniform(-1, 1, (h, wd, 3)).astype(np.float32)
        want = ref.encode(w, image.astype(np.float64), keep=lambda n: n in ("layer_out-1", "embeddings"))
        enc = Encoder(m, max_patches=cap)
        assert not enc.regions  # ordinary buffers off the GPU
        out = enc.encode(image)
        assert out.shape == ((h // 32) * (wd // 32), 48)
        err = np.linalg.norm(out - want["embeddings"]) / np.linalg.norm(want["embeddings"])
        res = np.linalg.norm(enc.residual() - want["layer_out-1"]) / np.linalg.norm(want["layer_out-1"])
        assert err < 5e-3 and res < 5e-3, (h, wd, err, res)
        again = enc.encode(image)  # the programs, now captured, give the same values
        assert np.array_equal(out, again)
        assert list(enc._tables) == [(h // 16, wd // 16)]  # the grid's tables, built once and reused
