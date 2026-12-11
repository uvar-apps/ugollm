"""Reading an mmproj file: the Qwen3-VL vision encoder's settings and weights, as numpy arrays. Opens no device.

Only the projector this phase serves is accepted (`qwen3vl_merger`, no deepstack). Weights come back as float32:
BF16 and F16 values convert exactly; `raw` gives a tensor as stored.

`ugollm.weights.gguf` reads the header, but it does not say where the data section starts, and that file is
shared by every model (AGENTS.md, rule 3). So the header is walked here again, for that one number.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np

MAGIC = b"GGUF"
F32, F16, BF16 = 0, 1, 30
_SIZES = {F32: 4, F16: 2, BF16: 2}
_SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_STRING, _ARRAY = 8, 9
PROJECTOR = "qwen3vl_merger"


class MMProjError(ValueError):
    pass


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]  # row-major: GGUF dimensions reversed, so a linear weight is (out, in)
    ggml_type: int
    offset: int  # from the start of the data section

    @property
    def elements(self) -> int:
        return int(np.prod(self.shape, dtype=np.int64))

    @property
    def nbytes(self) -> int:
        return self.elements * _SIZES[self.ggml_type]


@dataclass(frozen=True)
class Settings:
    width: int  # 1,152
    heads: int  # 16, of width // heads = 72 each
    ffn: int  # 4,304
    layers: int  # 27
    patch: int  # 16 pixels
    merge: int  # 2: one token per merge x merge patches
    out: int  # the language model's width: 2,048 (Qwen4) or 2,560 (Flash-Next)
    eps: float
    table: int  # side of the learned position table: 48
    mean: tuple[float, ...]
    std: tuple[float, ...]

    @property
    def head_dim(self) -> int:
        return self.width // self.heads


class _Reader:
    def __init__(self, f: BinaryIO) -> None:
        self.f = f

    def scalar(self, fmt: str) -> Any:
        size = struct.calcsize("<" + fmt)
        raw = self.f.read(size)
        if len(raw) != size:
            raise MMProjError("the file ends inside its header")
        return struct.unpack("<" + fmt, raw)[0]

    def string(self) -> str:
        n = int(self.scalar("Q"))
        raw = self.f.read(n)
        if len(raw) != n:
            raise MMProjError("the file ends inside its header")
        return raw.decode("utf-8", errors="replace")

    def value(self, type_id: int) -> Any:
        if type_id in _SCALARS:
            return self.scalar(_SCALARS[type_id])
        if type_id == _STRING:
            return self.string()
        if type_id == _ARRAY:
            item, n = int(self.scalar("I")), int(self.scalar("Q"))
            return [self.value(item) for _ in range(n)]
        raise MMProjError(f"unknown GGUF value type {type_id}")


@dataclass
class MMProj:
    path: Path
    kv: dict[str, Any]
    tensors: dict[str, TensorInfo]
    data_start: int
    settings: Settings = field(init=False)

    def __post_init__(self) -> None:
        self.settings = _settings(self)

    def raw(self, name: str) -> np.ndarray:
        """A tensor as stored: float32, float16, or BF16 as uint16. Read-only, mapped from the file."""
        t = self.tensors[name]
        dtype = {F32: np.float32, F16: np.float16, BF16: np.uint16}[t.ggml_type]
        return np.memmap(self.path, dtype=dtype, mode="r", offset=self.data_start + t.offset, shape=t.shape)

    def array(self, name: str) -> np.ndarray:
        """A tensor as float32 (exact for every type this reader accepts)."""
        t, a = self.tensors[name], self.raw(name)
        if t.ggml_type == BF16:
            return (a.astype(np.uint32) << 16).view(np.float32)
        return np.array(a, dtype=np.float32)


def read(path: str | Path) -> MMProj:
    p = Path(path).expanduser()
    size = p.stat().st_size
    with p.open("rb") as f:
        r = _Reader(f)
        if f.read(4) != MAGIC:
            raise MMProjError(f"{p} is not a GGUF file")
        version = int(r.scalar("I"))
        if version not in (2, 3):
            raise MMProjError(f"unsupported GGUF version {version}")
        n_tensors, n_kv = int(r.scalar("Q")), int(r.scalar("Q"))
        kv: dict[str, Any] = {}
        for _ in range(n_kv):
            key = r.string()
            kv[key] = r.value(int(r.scalar("I")))
        tensors: dict[str, TensorInfo] = {}
        for _ in range(n_tensors):
            name, n_dims = r.string(), int(r.scalar("I"))
            dims = tuple(int(r.scalar("Q")) for _ in range(n_dims))
            type_id, offset = int(r.scalar("I")), int(r.scalar("Q"))
            if type_id not in _SIZES:
                raise MMProjError(f"tensor {name!r} has type {type_id}; this reader takes F32, F16 and BF16")
            tensors[name] = TensorInfo(name, tuple(reversed(dims)), type_id, offset)
        alignment = int(kv.get("general.alignment", 32))
        data_start = (f.tell() + alignment - 1) // alignment * alignment
    for t in tensors.values():
        if data_start + t.offset + t.nbytes > size:
            raise MMProjError(f"tensor {t.name!r} extends past the end of {p.name}")
    return MMProj(p, kv, tensors, data_start)


def _settings(m: MMProj) -> Settings:
    kv = m.kv

    def need(key: str) -> Any:
        if key not in kv:
            raise MMProjError(f"{m.path.name} has no {key}")
        return kv[key]

    if kv.get("general.architecture") != "clip" or not kv.get("clip.has_vision_encoder"):
        raise MMProjError(f"{m.path.name} is not a vision mmproj file")
    if need("clip.projector_type") != PROJECTOR:
        raise MMProjError(f"{m.path.name}: projector {kv['clip.projector_type']!r}; only {PROJECTOR} is served")
    if any(kv.get("clip.vision.is_deepstack_layers", [])):
        raise MMProjError(f"{m.path.name} has deepstack layers, which this encoder does not run")
    v = "clip.vision."
    table_rows = m.tensors["v.position_embd.weight"].shape[0] if "v.position_embd.weight" in m.tensors else 0
    side = round(table_rows**0.5)
    s = Settings(
        width=int(need(v + "embedding_length")),
        heads=int(need(v + "attention.head_count")),
        ffn=int(need(v + "feed_forward_length")),
        layers=int(need(v + "block_count")),
        patch=int(need(v + "patch_size")),
        merge=int(need(v + "spatial_merge_size")),
        out=int(need(v + "projection_dim")),
        eps=float(need(v + "attention.layer_norm_epsilon")),
        table=side,
        mean=tuple(float(x) for x in need(v + "image_mean")),
        std=tuple(float(x) for x in need(v + "image_std")),
    )
    if side * side != table_rows or side == 0:
        raise MMProjError(f"{m.path.name}: the position table has {table_rows} rows, not a square grid")
    if s.width % s.heads or (s.width // s.heads) % 4:
        raise MMProjError(f"{m.path.name}: width {s.width} over {s.heads} heads does not split for a 2-D rotary")
    w, f = s.width, s.ffn
    want = {
        "v.patch_embd.weight": (w, 3, s.patch, s.patch),
        "v.patch_embd.weight.1": (w, 3, s.patch, s.patch),
        "v.patch_embd.bias": (w,),
        "v.position_embd.weight": (side * side, w),
        "v.post_ln.weight": (w,),
        "v.post_ln.bias": (w,),
        "mm.0.weight": (w * s.merge**2, w * s.merge**2),
        "mm.0.bias": (w * s.merge**2,),
        "mm.2.weight": (s.out, w * s.merge**2),
        "mm.2.bias": (s.out,),
    }
    for i in range(s.layers):
        b = f"v.blk.{i}."
        want |= {
            b + "ln1.weight": (w,),
            b + "ln1.bias": (w,),
            b + "ln2.weight": (w,),
            b + "ln2.bias": (w,),
            b + "attn_qkv.weight": (3 * w, w),
            b + "attn_qkv.bias": (3 * w,),
            b + "attn_out.weight": (w, w),
            b + "attn_out.bias": (w,),
            b + "ffn_up.weight": (f, w),
            b + "ffn_up.bias": (f,),
            b + "ffn_down.weight": (w, f),
            b + "ffn_down.bias": (w,),
        }
    for name, shape in want.items():
        if name not in m.tensors:
            raise MMProjError(f"{m.path.name} has no tensor {name}")
        if m.tensors[name].shape != shape:
            raise MMProjError(f"{m.path.name}: {name} is {m.tensors[name].shape}, expected {shape}")
    return s
