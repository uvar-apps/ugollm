"""The encoder's grid tables with a smaller host peak, for the sessions' servers (docs/08-vision.md, 20).

`ugollm.vision.grid.positions` interpolates the learned position table over the whole grid at once in float64: at
the largest image (65,536 patches, 1,152 wide) its temporaries reach 2.6 GiB, beside the encoder's state. With
sessions, the machine's free memory above its floor is what an encode is admitted against, and on Qwen3.8-Flash-Next
at four sessions that is about 5 GiB. `positions` here gives the same table, bit for bit, a band of grid rows at a
time: each value is the same float64 products and sums of the same operands (no value depends on another, so the
banding changes no rounding), cast to float32 and put at its row of the merge order. `install` gives an encoder this
version of `grid_tables`; `ugollm.vision`'s own stays as it is for the single-session servers.
"""

from __future__ import annotations

import types
from typing import Any

import numpy as np

from ugollm.vision import encoder as v_encoder
from ugollm.vision import grid as v_grid

BAND_BYTES = 32 << 20  # a band's float64 (rows, pw, width) array at most (one grid row when a row is larger)


def positions(table: np.ndarray, ph: int, pw: int, order: np.ndarray) -> np.ndarray:
    """`ugollm.vision.grid.positions(table, ph, pw, order)`, bit for bit, a band of grid rows at a time."""
    side = round(float(np.sqrt(table.shape[0])))
    t = table.reshape(side, side, -1).astype(np.float64)
    width = t.shape[2]

    def weights(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        src = np.linspace(0.0, side - 1.0, n)
        lo = np.minimum(np.floor(src).astype(np.int64), side - 1)
        return lo, np.minimum(lo + 1, side - 1), src - lo

    y0, y1, fy = weights(ph)
    x0, x1, fx = weights(pw)
    fx = fx[None, :, None]
    where = np.empty(ph * pw, dtype=np.int64)  # each grid row's row in the merge order
    where[order] = np.arange(ph * pw, dtype=np.int64)
    out = np.empty((ph * pw, width), dtype=np.float32)
    band = max(1, BAND_BYTES // (pw * width * 8))
    for lo in range(0, ph, band):
        hi = min(ph, lo + band)
        fyb = fy[lo:hi, None, None]
        top = t[y0[lo:hi]][:, x0] * (1 - fx) + t[y0[lo:hi]][:, x1] * fx
        bottom = t[y1[lo:hi]][:, x0] * (1 - fx) + t[y1[lo:hi]][:, x1] * fx
        rows = (top * (1 - fyb) + bottom * fyb).reshape((hi - lo) * pw, width)
        out[where[lo * pw : hi * pw]] = rows.astype(np.float32)
    return out


def grid_tables(self: Any, ph: int, pw: int) -> tuple[np.ndarray, ...]:
    """`ugollm.vision.encoder.Encoder.grid_tables`, with `positions` from here."""
    key = (ph, pw)
    found: tuple[np.ndarray, ...] | None = self._tables.get(key)
    if found is not None:
        self._tables.move_to_end(key)
        return found
    order = v_grid.merge_order(ph, pw, self.s.merge)
    cos, sin = v_grid.rotary(order, pw, self.s.head_dim)
    found = (order, cos, sin, positions(self.table, ph, pw, order))
    if sum(a.nbytes for a in found) <= v_encoder.TABLES_BYTES:
        self._tables[key] = found
        while sum(a.nbytes for t in self._tables.values() for a in t) > v_encoder.TABLES_BYTES:
            self._tables.popitem(last=False)
    return found


def install(encoder: Any) -> None:
    """`encoder` (an `ugollm.vision.encoder.Encoder`) makes its grid tables with `grid_tables` here."""
    encoder.grid_tables = types.MethodType(grid_tables, encoder)
