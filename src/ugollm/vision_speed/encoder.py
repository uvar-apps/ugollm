"""The vision encoder with fused attention (docs/08-vision.md, step V7): `ugollm.vision.encoder.Encoder`, its attention
programs (`att_init`, `att_step512`, `att_finish`: tiles of 512 queries by 512 keys, a few kernels each) replaced by
one program per block size, `attend4096` and `attend512`: one kernel for a block of queries over every key of the
image (`ugollm.vision_speed.attention`).

The block sizes, the state and every other program are the base class's, so its programs are made as before but
for attention's, which the base class's constructor is kept from making (`jit` returns None for them). The key
count is a variable bound to the image's patches; the padding keys are masked in the kernel instead of by the
base class's key mask, which `prepare` still writes.
"""

from __future__ import annotations

import functools
from typing import Any

from ugollm.tg import TinyJit, UOp
from ugollm.vision import encoder as v_encoder
from ugollm.vision import mmproj
from ugollm.vision_speed import attention


class Encoder(v_encoder.Encoder):
    def __init__(
        self,
        m: mmproj.MMProj,
        max_patches: int | None = None,
        on_demand: bool | None = None,
        jit: Any = None,
    ) -> None:
        make = jit if jit is not None else (lambda _name, fn: TinyJit(fn))

        def without_attention(name: str, fn: Any) -> Any:
            return None if name.startswith("att_") else make(name, fn)

        super().__init__(m, max_patches, on_demand, without_attention)
        for name in [name for name in self.programs if name.startswith("att_")]:
            del self.programs[name]
        self.key_count = UOp.variable("vision_keys", 1, self.max_patches)
        for r in self.blocks:
            self.programs[f"attend{r}"] = make(f"attend{r}", functools.partial(self._attend, r))

    def _attend(self, r: int, lo: UOp, n: UOp) -> None:
        attention.attend(self.o, self.q, self.k, self.v, n, lo, r).realize()

    def attend(self) -> None:
        n = self.key_count.bind(self.n)
        for lo, r in v_encoder.cover(self.padded, self.blocks):
            self.programs[f"attend{r}"](self.at[r].bind(lo), n)
