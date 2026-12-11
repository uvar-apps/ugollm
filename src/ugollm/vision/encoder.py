"""The mmproj vision encoder in tinygrad (docs/08-vision.md, section 9.3).

Arithmetic: products take float16 inputs and accumulate in float32; the residual stream, LayerNorm, the rotary,
softmax and GELU are float32. Weights are BF16 in the file and are converted to float16 at load, which is exact for
all but a few tiny values (`inexact` counts them; none overflows). The patch embedding, small, stays float32, its
two kernels added once at load (a still image goes through both).

Programs. Every program has static shapes, at a symbolic offset. With JITBEAM=2 a half-precision product of 4,096
x 1,152 by 1,152 x 4,304 ran at 24 TFLOP/s with a static row count and at 3 with a symbolic one (docs/08-vision.md,
section 16.3), and a symbolic size also makes tinygrad hold a program's intermediates for the variable's largest
value. So an image's patch count is padded to a multiple of `UNIT` and covered by blocks of `BLOCKS` patches,
largest first:
- `embed`: the patch embedding, the bias and the interpolated position table;
- `pre`: LayerNorm, QKV and the 2-D rotary, into Q, K and V (patches, heads, 72) in float16;
- attention, one tile of `UNIT` queries at a time: `att_init`, then `att_step` over blocks of `KEYS` keys with an
  online softmax (the running maximum, sum and weighted values in float32), then `att_finish`. The scores of one
  step are 16 x 512 x 512, never the whole 16 x patches^2 matrix. Steps of 512 keys ran 2.3x faster than steps of
  4,096 and 1.5x faster than steps of 1,024 (section 16.3); tinygrad writes the scores out between kernels, and 16
  MiB of them may stay in the GPU's cache (inferred);
- `post`: output projection, residual, LayerNorm, FFN, residual;
- `head`: post LayerNorm and the merger, on rows of 4 patches.
A layer's weights are the programs' arguments, so the same programs run all 27 layers. Each program is a
`TinyJit`, built on its first two calls; a server makes them through its vision program set
(`ugollm.vision.model`), which keeps them between starts.

Memory. The state between programs (the inputs, the residual, Q, K, V, attention's output and the output) keeps
one address from image to image, so that the captured programs read it, for `max_patches` patches: by default the
model's largest image, 16,384 tokens (decision 3). On the GPU each state tensor is a `Region`
(`ugollm.sessions.regions`): address space reserved for the largest image, memory backed by `prepare` for the
image's patches only (in steps of 2,048 to 8,192 patches, the regions' grain) and freed by `release`. No program
reaches past the image's padded patch count. Elsewhere (the CPU tests) the state is ordinary buffers of the full
size. The rotary tables and the key mask (19 MiB at the largest image) and the programs' own intermediates, sized by
the blocks, stay allocated. The padded keys are masked out and the padded rows' results dropped.
"""

from __future__ import annotations

import functools
import math
from collections import OrderedDict
from typing import Any

import numpy as np

from ugollm.tg import Buffer, Device, Tensor, TinyJit, UOp, dtypes  # the device chosen before tinygrad loads
from ugollm.vision import grid, mmproj

MAX_TOKENS = 16_384  # an image's largest token count (decision 3)
UNIT = 512  # the patch count's padding, the attention tile and the smallest block
BLOCKS = (4096, 512)  # patches per call of the dense programs, largest first
KEYS = (512,)  # keys per attention step, largest first
REGION_PATCHES = 8192  # with the state in regions, the largest image's patch count is a multiple of this
TABLES_BYTES = 256 << 20  # host memory the grid tables kept for later images of the same grid may take


def cover(n: int, sizes: tuple[int, ...]) -> list[tuple[int, int]]:
    """(start, size) blocks covering 0..n, largest sizes first; n is a multiple of the smallest."""
    out, lo = [], 0
    for size in sizes:
        while n - lo >= size:
            out.append((lo, size))
            lo += size
    if lo != n:
        raise ValueError(f"{n} is not a multiple of {sizes[-1]}")
    return out


def _half(a: np.ndarray) -> tuple[np.ndarray, int]:
    h = a.astype(np.float16)
    return h, int(np.count_nonzero(h.astype(np.float32) != a))


def _write(dst: Tensor, a: np.ndarray, offset: int = 0) -> None:
    """Host values into a realized device buffer, from byte `offset`."""
    src = np.ascontiguousarray(a)
    if src.nbytes == 0:
        return
    mv = memoryview(src).cast("B")
    dst.uop.base.buffer.view(src.nbytes, offset).ensure_allocated().copy_from(Buffer("NPY", src.nbytes, opaque=mv))


def _read(src: Tensor, shape: tuple[int, ...], dtype: Any) -> np.ndarray:
    """The first values of a realized device buffer (waits for the device)."""
    count = int(np.prod(shape))
    nbytes = count * np.dtype(dtype).itemsize
    view = src.uop.base.buffer.view(nbytes, 0).ensure_allocated()
    return np.frombuffer(view.as_memoryview(), dtype=dtype, count=count).reshape(shape)


def _layernorm(x: Tensor, w: Tensor, b: Tensor, eps: float) -> Tensor:
    return x.layernorm(eps=eps) * w + b


def _linear(x: Tensor, w: Tensor, b: Tensor) -> Tensor:
    """float16 inputs, float32 accumulation and output; w is (out, in) float16."""
    return x.cast(dtypes.half).matmul(w.T, dtype=dtypes.float) + b


class Encoder:
    def __init__(
        self,
        m: mmproj.MMProj,
        max_patches: int | None = None,
        on_demand: bool | None = None,
        jit: Any = None,
    ) -> None:
        """`on_demand`: the state in regions backed per image (`Region`, KFD only); None: on the AMD device.
        `jit(name, fn)`: what makes each program (a `ugollm.tg.programs.Programs.jit`, whose programs are kept
        between starts); None: a plain `TinyJit`."""
        s = self.s = m.settings
        group = s.merge * s.merge
        p = max_patches if max_patches is not None else MAX_TOKENS * group
        if on_demand is None:
            on_demand = Device.DEFAULT == "AMD"
        # regions start and end on 2 MiB: 8,192 patches make every state tensor's range a whole number of them
        step = REGION_PATCHES if on_demand else UNIT
        self.max_patches = P = -(-p // step) * step
        self.inexact = 0
        self.table = m.array("v.position_embd.weight")  # interpolated on the host, per grid

        def f32(name: str) -> Tensor:
            return Tensor(m.array(name)).realize()

        def f16(name: str) -> Tensor:
            h, bad = _half(m.array(name))
            self.inexact += bad
            return Tensor(h).realize()

        w, k, hd = s.width, 3 * s.patch * s.patch, s.head_dim
        kernel = m.array("v.patch_embd.weight").reshape(w, k) + m.array("v.patch_embd.weight.1").reshape(w, k)
        self.patch_w, self.patch_b = Tensor(kernel).realize(), f32("v.patch_embd.bias")
        self.layers: list[tuple[Tensor, ...]] = []
        for i in range(s.layers):
            b = f"v.blk.{i}."
            names: tuple[str, ...] = ("ln1.weight", "ln1.bias", "attn_qkv.weight", "attn_qkv.bias")
            names += ("attn_out.weight", "attn_out.bias", "ln2.weight", "ln2.bias")
            names += ("ffn_up.weight", "ffn_up.bias", "ffn_down.weight", "ffn_down.bias")
            half = ("attn_qkv.weight", "attn_out.weight", "ffn_up.weight", "ffn_down.weight")
            self.layers.append(tuple(f16(b + n) if n in half else f32(b + n) for n in names))
        self.post_w, self.post_b = f32("v.post_ln.weight"), f32("v.post_ln.bias")
        self.mm0_w, self.mm0_b = f16("mm.0.weight"), f32("mm.0.bias")
        self.mm2_w, self.mm2_b = f16("mm.2.weight"), f32("mm.2.bias")

        def buffer(*shape: int, dtype: Any = dtypes.float) -> Tensor:
            return Tensor.zeros(*shape, dtype=dtype).contiguous().realize()

        self.kfd: Any = None
        self.regions: list[tuple[Any, int]] = []  # each state region and the patches one of its positions holds
        if on_demand:
            from ugollm.sessions.regions import Kfd

            self.kfd = Kfd(Device.DEFAULT)

        def state(*shape: int, dtype: Any = dtypes.float, per: int = 1) -> Tensor:
            """A state tensor, its first axis the patches (or, `per` > 1, rows of `per` patches)."""
            if self.kfd is None:
                return buffer(*shape, dtype=dtype)
            from ugollm.sessions.regions import Region

            region = Region(self.kfd, shape, dtype, 0)
            self.regions.append((region, per))
            return region.tensor

        self.patch_in = state(P, k)
        self.pos_in = state(P, w)
        self.cos_in, self.sin_in = buffer(P, hd // 2), buffer(P, hd // 2)
        self.key_mask = buffer(P)  # 0 for the image's patches, -inf for the padding
        self.x = state(P, w)  # the residual stream
        self.q = state(P, s.heads, hd, dtype=dtypes.half)
        self.k = state(P, s.heads, hd, dtype=dtypes.half)
        self.v = state(P, s.heads, hd, dtype=dtypes.half)
        self.o = state(P, w, dtype=dtypes.half)  # attention's output, before its projection
        self.out = state(P // group, s.out, per=group)
        self.att_max = buffer(s.heads, UNIT)  # one query tile's online softmax
        self.att_sum = buffer(s.heads, UNIT)
        self.att_acc = buffer(s.heads, UNIT, hd)
        self.blocks = tuple(r for r in BLOCKS if r <= P)
        self.keys = tuple(kb for kb in KEYS if kb <= P)
        make = jit if jit is not None else (lambda _name, fn: TinyJit(fn))
        self.programs: dict[str, Any] = {"att_init": make("att_init", self._att_init)}
        self.programs["att_finish"] = make("att_finish", self._att_finish)
        # where a call starts: a dense block, by size; a query tile; a key block, by size
        self.at = {r: UOp.variable(f"vision_at_{r}", 0, P - r) for r in self.blocks}
        self.query_at = UOp.variable("vision_query_at", 0, P - UNIT)
        self.key_at = {kb: UOp.variable(f"vision_key_at_{kb}", 0, P - kb) for kb in self.keys}
        for r in self.blocks:
            for kind in ("embed", "pre", "post", "head"):
                self.programs[f"{kind}{r}"] = make(f"{kind}{r}", functools.partial(getattr(self, f"_{kind}"), r))
        for kb in self.keys:
            self.programs[f"att_step{kb}"] = make(f"att_step{kb}", functools.partial(self._att_step, kb))
        self.n = self.padded = 0
        # per grid (patches down, across), the tables `prepare` writes that depend on the grid only, most recently
        # used last: 60 to 75% of an image's host time (docs/08-vision.md, 17.5), and a coding agent's screenshots
        # repeat their grid. Changed in place only, so that a program set's save does not write it.
        self._tables: OrderedDict[tuple[int, int], tuple[np.ndarray, ...]] = OrderedDict()

    # --- programs ------------------------------------------------------------------------------------------------

    def _embed(self, r: int, lo: UOp) -> None:
        x = self.patch_in[lo : lo + r].matmul(self.patch_w.T) + self.patch_b + self.pos_in[lo : lo + r]
        self.x[lo : lo + r].assign(x).realize()

    def _pre(self, r: int, lo: UOp, ln_w: Tensor, ln_b: Tensor, qkv_w: Tensor, qkv_b: Tensor) -> None:
        s = self.s
        w, heads, hd = s.width, s.heads, s.head_dim
        qkv = _linear(_layernorm(self.x[lo : lo + r], ln_w, ln_b, s.eps), qkv_w, qkv_b)
        cos = self.cos_in[lo : lo + r].reshape(r, 1, hd // 2)
        sin = self.sin_in[lo : lo + r].reshape(r, 1, hd // 2)

        def heads_of(i: int, turn: bool) -> Tensor:
            a = qkv[:, i * w : (i + 1) * w].reshape(r, heads, hd)
            if turn:
                x0, x1 = a[..., : hd // 2], a[..., hd // 2 :]
                a = (x0 * cos - x1 * sin).cat(x0 * sin + x1 * cos, dim=-1)
            return a.cast(dtypes.half)

        Tensor.realize(
            self.q[lo : lo + r].assign(heads_of(0, True)),
            self.k[lo : lo + r].assign(heads_of(1, True)),
            self.v[lo : lo + r].assign(heads_of(2, False)),
        )

    def _att_init(self) -> None:
        Tensor.realize(
            self.att_max.assign(Tensor.full(self.att_max.shape, -math.inf)),
            self.att_sum.assign(Tensor.zeros(*self.att_sum.shape)),
            self.att_acc.assign(Tensor.zeros(*self.att_acc.shape)),
        )

    def _att_step(self, kb: int, lo: UOp, klo: UOp) -> None:
        s = self.s
        q = self.q[lo : lo + UNIT].permute(1, 0, 2)  # (heads, queries, head_dim)
        k = self.k[klo : klo + kb].permute(1, 2, 0)  # (heads, head_dim, keys)
        scores = q.matmul(k, dtype=dtypes.float) * (1.0 / math.sqrt(s.head_dim))
        scores = scores + self.key_mask[klo : klo + kb].reshape(1, 1, kb)
        top = self.att_max.maximum(scores.max(-1))
        p = (scores - top.unsqueeze(-1)).exp()
        scale = (self.att_max - top).exp()
        total = self.att_sum * scale + p.sum(-1)
        values = p.cast(dtypes.half).matmul(self.v[klo : klo + kb].permute(1, 0, 2), dtype=dtypes.float)
        acc = self.att_acc * scale.unsqueeze(-1) + values
        Tensor.realize(self.att_max.assign(top), self.att_sum.assign(total), self.att_acc.assign(acc))

    def _att_finish(self, lo: UOp) -> None:
        s = self.s
        o = (self.att_acc / self.att_sum.unsqueeze(-1)).permute(1, 0, 2).reshape(UNIT, s.width)
        self.o[lo : lo + UNIT].assign(o.cast(dtypes.half)).realize()

    def _post(
        self,
        r: int,
        lo: UOp,
        out_w: Tensor,
        out_b: Tensor,
        ln_w: Tensor,
        ln_b: Tensor,
        up_w: Tensor,
        up_b: Tensor,
        down_w: Tensor,
        down_b: Tensor,
    ) -> None:
        x = self.x[lo : lo + r] + _linear(self.o[lo : lo + r], out_w, out_b)
        g = _linear(_layernorm(x, ln_w, ln_b, self.s.eps), up_w, up_b).gelu()
        self.x[lo : lo + r].assign(x + _linear(g, down_w, down_b)).realize()

    def _head(self, r: int, lo: UOp) -> None:
        s = self.s
        group = s.merge * s.merge
        rows = self.x[lo : lo + r].reshape(r // group, group, s.width)
        y = _layernorm(rows, self.post_w, self.post_b, s.eps).reshape(r // group, group * s.width)
        e = _linear(_linear(y, self.mm0_w, self.mm0_b).gelu(), self.mm2_w, self.mm2_b)
        self.out[lo // group : lo // group + r // group].assign(e).realize()

    # --- an image ------------------------------------------------------------------------------------------------

    def prepare(self, image: np.ndarray) -> int:
        """Writes an (H, W, 3) image, already normalised (float32), and its grid's tables; returns its patch count."""
        s = self.s
        h, w, _ = image.shape
        unit = s.patch * s.merge
        if h % unit or w % unit:
            raise ValueError(f"image {w}x{h} is not a multiple of {unit} pixels")
        ph, pw = h // s.patch, w // s.patch
        n = ph * pw
        padded = -(-n // UNIT) * UNIT
        if padded > self.max_patches:
            raise ValueError(f"image {w}x{h} has {n} patches; the encoder's buffers hold {self.max_patches}")
        self.back(padded)
        order, cos, sin, positions = self.grid_tables(ph, pw)
        pad = padded - n

        def padded_rows(a: np.ndarray, fill: float = 0.0) -> np.ndarray:
            return np.concatenate([a, np.full((pad, *a.shape[1:]), fill, dtype=np.float32)])

        _write(self.patch_in, padded_rows(grid.patches(image.astype(np.float32), s.patch, order)))
        _write(self.pos_in, padded_rows(positions))
        _write(self.cos_in, padded_rows(cos, 1.0))
        _write(self.sin_in, padded_rows(sin))
        _write(self.key_mask, np.concatenate([np.zeros(n, np.float32), np.full(pad, -np.inf, np.float32)]))
        self.n, self.padded = int(n), int(padded)
        return self.n

    def grid_tables(self, ph: int, pw: int) -> tuple[np.ndarray, ...]:
        """The merge order, the rotary rows (cos, sin) and the interpolated position table of a grid of ph x pw
        patches, from the cache when an earlier image had that grid. A grid's tables over `TABLES_BYTES` are not
        kept; others push out the least recently used."""
        key = (ph, pw)
        found = self._tables.get(key)
        if found is not None:
            self._tables.move_to_end(key)
            return found
        order = grid.merge_order(ph, pw, self.s.merge)
        cos, sin = grid.rotary(order, pw, self.s.head_dim)
        found = (order, cos, sin, grid.positions(self.table, ph, pw, order))
        if sum(a.nbytes for a in found) <= TABLES_BYTES:
            self._tables[key] = found
            while sum(a.nbytes for t in self._tables.values() for a in t) > TABLES_BYTES:
                self._tables.popitem(last=False)
        return found

    def back(self, patches: int) -> None:
        """Backs every state region for `patches` patches (whole grains; more stays backed). MemoryError, with what
        was needed, when the GPU has no memory for it."""
        need = self.state_bytes(patches) - self.state_bytes()
        for region, per in self.regions:
            rows = min(region.length, -(-(patches // per) // region.grain) * region.grain)
            try:
                region.back(rows)
            except MemoryError as e:
                raise MemoryError(
                    f"the vision encoder's state for {patches} patches needs {need / 2**30:.2f} GiB more memory,"
                    " which the GPU does not have"
                ) from e

    def release(self) -> None:
        """Frees the state regions' memory (waits for the device first). The programs stay valid."""
        if self.regions:
            Device[self.kfd.device].synchronize()
            for region, _ in self.regions:
                region.release()

    def state_bytes(self, patches: int | None = None) -> int:
        """Memory the state regions hold, or would hold for `patches` patches."""
        total = 0
        for region, per in self.regions:
            if patches is None:
                rows = int(region.backed)
            else:
                rows = min(region.length, -(-(patches // per) // region.grain) * region.grain)
            total += max(rows, int(region.backed)) * int(region.bytes_per_position)
        return total

    def embed(self) -> None:
        for lo, r in cover(self.padded, self.blocks):
            self.programs[f"embed{r}"](self.at[r].bind(lo))

    def attend(self) -> None:
        keys = cover(self.padded, self.keys)
        for lo in range(0, self.padded, UNIT):
            at = self.query_at.bind(lo)
            self.programs["att_init"]()
            for klo, kb in keys:
                self.programs[f"att_step{kb}"](at, self.key_at[kb].bind(klo))
            self.programs["att_finish"](at)

    def pre(self, i: int) -> None:
        for lo, r in cover(self.padded, self.blocks):
            self.programs[f"pre{r}"](self.at[r].bind(lo), *self.layers[i][:4])

    def post(self, i: int) -> None:
        for lo, r in cover(self.padded, self.blocks):
            self.programs[f"post{r}"](self.at[r].bind(lo), *self.layers[i][4:])

    def layer(self, i: int) -> None:
        self.pre(i)
        self.attend()
        self.post(i)

    def head(self) -> None:
        for lo, r in cover(self.padded, self.blocks):
            self.programs[f"head{r}"](self.at[r].bind(lo))

    def residual(self) -> np.ndarray:
        """The residual stream of the image's patches, (N, width) float32 (waits for the device)."""
        return _read(self.x, (self.padded, self.s.width), np.float32)[: self.n].copy()

    def set_residual(self, x: np.ndarray) -> None:
        """Replaces the residual stream of the prepared image (its padding rows zero)."""
        pad = np.zeros((self.padded - self.n, self.s.width), dtype=np.float32)
        _write(self.x, np.concatenate([x.astype(np.float32), pad]))

    def embeddings(self) -> np.ndarray:
        """The image's tokens, (N/4, out) float32 (waits for the device)."""
        group = self.s.merge * self.s.merge
        return _read(self.out, (self.padded // group, self.s.out), np.float32)[: self.n // group].copy()

    def encode(self, image: np.ndarray) -> np.ndarray:
        """The image's tokens; the state's memory is freed afterwards."""
        try:
            self.prepare(image)
            self.embed()
            for i in range(self.s.layers):
                self.layer(i)
            self.head()
            return self.embeddings()
        finally:
            self.release()
