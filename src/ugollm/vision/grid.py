"""What depends only on an image's patch grid, computed on the host with numpy (docs/08, section 9.2).

An image of H x W pixels is ph = H/16 by pw = W/16 patches, N = ph·pw, and N/4 tokens. Every array here is in the
encoder's sequence order, the merge order: merge row, merge column, then the patch's row and column inside its 2x2
group (llama.cpp's position loop, `mtmd-subcontext.cpp`). `tools/vision_reference.py` computes the same things
on its own, and `tests/test_vision.py` holds the two together.
"""

from __future__ import annotations

import numpy as np


def merge_order(ph: int, pw: int, merge: int = 2) -> np.ndarray:
    """For each sequence position, its patch's row-major index (y·pw + x)."""
    if ph % merge or pw % merge:
        raise ValueError(f"a grid of {ph}x{pw} patches does not split into {merge}x{merge} groups")
    ty, tx, dy, dx = np.meshgrid(
        np.arange(ph // merge), np.arange(pw // merge), np.arange(merge), np.arange(merge), indexing="ij"
    )
    return ((ty * merge + dy) * pw + tx * merge + dx).reshape(-1).astype(np.int64)


def patches(image: np.ndarray, patch: int, order: np.ndarray) -> np.ndarray:
    """(H, W, 3) float32 -> (N, 3·patch·patch) float32: each patch's values as (channel, row, column), the patch
    kernels' order, in sequence order."""
    h, w, _ = image.shape
    ph, pw = h // patch, w // patch
    rows = image.reshape(ph, patch, pw, patch, 3).transpose(0, 2, 4, 1, 3).reshape(ph * pw, 3 * patch * patch)
    return np.ascontiguousarray(rows[order], dtype=np.float32)


def rotary(order: np.ndarray, pw: int, head_dim: int) -> tuple[np.ndarray, np.ndarray]:
    """The encoder's 2-D rotary, cos and sin as (N, head_dim/2) float32. Pair j of a head is dimensions
    (j, j + head_dim/2); the first head_dim/4 pairs turn by the patch's row, the rest by its column, each half with
    frequencies 10000^(-2k/(head_dim/2)) from k = 0."""
    quarter = head_dim // 4
    freq = 10000.0 ** (-2.0 * np.arange(quarter, dtype=np.float64) / (head_dim // 2))
    ys, xs = (order // pw).astype(np.float64), (order % pw).astype(np.float64)
    angle = np.concatenate([np.outer(ys, freq), np.outer(xs, freq)], axis=1)
    return np.cos(angle).astype(np.float32), np.sin(angle).astype(np.float32)


def positions(table: np.ndarray, ph: int, pw: int, order: np.ndarray) -> np.ndarray:
    """The learned (side², width) position table, rows y·side + x, interpolated bilinearly with aligned corners to
    the ph x pw grid (in float64), as (N, width) float32 in sequence order."""
    side = round(float(np.sqrt(table.shape[0])))
    t = table.reshape(side, side, -1).astype(np.float64)

    def weights(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        src = np.linspace(0.0, side - 1.0, n)
        lo = np.minimum(np.floor(src).astype(np.int64), side - 1)
        return lo, np.minimum(lo + 1, side - 1), src - lo

    y0, y1, fy = weights(ph)
    x0, x1, fx = weights(pw)
    fy, fx = fy[:, None, None], fx[None, :, None]
    top = t[y0][:, x0] * (1 - fx) + t[y0][:, x1] * fx
    bottom = t[y1][:, x0] * (1 - fx) + t[y1][:, x1] * fx
    grid = (top * (1 - fy) + bottom * fy).reshape(ph * pw, -1)
    return np.ascontiguousarray(grid[order], dtype=np.float32)
