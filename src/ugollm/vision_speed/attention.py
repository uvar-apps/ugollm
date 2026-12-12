"""Fused attention for the mmproj vision encoder (docs/08-vision.md, step V7).

`ugollm.vision.encoder` runs attention in tiles of 512 queries by 512 keys, a few tinygrad kernels each, with the
scores written out between them: 0.24 ms a tile at any image size, about a quarter of it the launches and the rest
the scores' bytes (docs/08-vision.md, section 22). Here one kernel takes a block of queries over every key of the
image, the scores in registers and the shared memory. It is tinygrad's flash attention for prefill on RDNA
(`tinygrad.llm.kernels.amd._amd_flash_attention` at the pinned commit; re-check on every tinygrad bump), changed for
the encoder:

- no causal mask: every query reads every key of the image; the keys past its `n` patches (the padding) are masked;
- Q, K and V as the encoder keeps them, (patches, heads, 72) and patch-major, and the output written into its
  (patches, heads x 72);
- the head width 72 padded to 80, five 16-wide matrix-core steps, with zeros in the shared memory; the scale is
  1 / sqrt(72);
- 64 queries a workgroup, 4 waves of 16 rows, each wave the whole head width. Upstream's 2 x 2 waves split the
  width for P V, so each pair of waves computed the same scores;
- each lane's row of Q loaded once into registers, in the matrix cores' layout, for every round. Upstream keeps Q
  in shared memory, writes P over it and stores it again in every round; here P has shared memory of its own;
- 64 keys a round, loaded 16 bytes at a time.

Against the tiles, attention over 16,384 patches takes 2.8 s instead of 6.8 s on gfx1151 (section 22).

gfx11 only (the RDNA3 matrix-core layout); the vision servers run on gfx1151. No CPU test can run it: its checks
are the encoder's against float64 on the GPU (`tools/vision_encoder_check.py --fused`).
"""

from __future__ import annotations

import functools
import math
from typing import Any

from tinygrad import Tensor, UOp
from tinygrad.dtype import AddrSpace, dtypes
from tinygrad.llm.kernels.amd import LOG2E, WARP_SIZE, WMMA_ARG, _amd_load, _reg, _unbind, warp_reduce
from tinygrad.uop.ops import AxisType, KernelInfo, Ops

WMMA_M = WMMA_N = WMMA_K = 16
WAVES = 4  # waves a workgroup, each 16 query rows
LANES_M, LANES_N = 2, 16  # a 16 x 16 accumulator: lanes 0-15 hold its even rows, 16-31 its odd rows
TM = WMMA_M // LANES_M  # accumulator rows a lane holds
THREADS = WARP_SIZE * WAVES
BLOCK_M = WAVES * WMMA_M  # queries a workgroup
BLOCK_N = 64  # keys a round
D = 80  # the head width padded to whole matrix-core steps
TN, TD, KS = BLOCK_N // LANES_N, D // LANES_N, D // WMMA_K
SEG = 8  # halves a load: 16 bytes
PARTS = D // SEG  # loads a padded row; those at or past the head width are zeros
LOADS = BLOCK_N * PARTS // THREADS  # loads a thread makes of a tile of K or V
PAD = 8  # shared memory rows of D + PAD halves start on 16 bytes


@functools.cache
def _kernel(o: UOp, q: UOp, k: UOp, v: UOp, n: Any, q_at: Any, rows: int) -> UOp:
    """Queries q_at .. q_at + rows - 1 of every head over keys 0 .. n - 1: softmax(Q K^T / sqrt(72)) V into `o`."""
    n, q_at = _unbind(n), _unbind(q_at)
    P, H, HD = q.shape
    assert k.shape == v.shape == q.shape and o.shape == (P, H * HD) and HD <= D and HD % SEG == 0
    assert rows % BLOCK_M == 0 and BLOCK_N * PARTS % THREADS == 0
    scale = 1 / math.sqrt(HD)
    real_parts = HD // SEG
    of = o.reshape(P * H * HD)
    head, block_m = UOp.range(H, 0, AxisType.GLOBAL), UOp.range(rows // BLOCK_M, 1, AxisType.GLOBAL)
    wave, lane = UOp.range(WAVES, 2, AxisType.LOCAL), UOp.range(WARP_SIZE, -1, AxisType.WARP)
    tid, lane_m, lane_n = wave * WARP_SIZE + lane, lane // LANES_N, lane % LANES_N
    first = q_at + block_m * BLOCK_M  # this workgroup's first query
    zero = UOp.const(0, dtypes.half)

    def row_part(t: UOp, row: Any, col: int) -> list[UOp]:
        """8 halves of `t` (patches, heads, HD) at patch `row`, this head, from column `col`; zeros past HD."""
        if col >= HD:
            return [zero] * SEG
        vec = _amd_load(t[row, head, col], SEG)
        return [vec[j] for j in range(SEG)]

    # this lane's row of Q, as the matrix cores take it (16 columns a step), once for every round
    q_row = first + wave * WMMA_M + lane_n
    q_frags = [UOp.stack(*row_part(q, q_row, 16 * s), *row_part(q, q_row, 16 * s + SEG)) for s in range(KS)]

    K_lds = UOp.alloc((BLOCK_N, D + PAD), dtypes.half, addrspace=AddrSpace.LOCAL)
    V_lds = UOp.alloc((D, BLOCK_N + PAD), dtypes.half, addrspace=AddrSpace.LOCAL)
    P_lds = UOp.alloc((BLOCK_M, BLOCK_N + PAD), dtypes.half, addrspace=AddrSpace.LOCAL)[:, :BLOCK_N]
    acc, m_i, l_i = _reg((TM, TD), 0), _reg((TM,), -math.inf), _reg((TM,), 0)
    n_tile = UOp.range((n + BLOCK_N - 1) // BLOCK_N, 100)

    def tile_load(t: UOp, i: UOp) -> tuple[UOp, UOp, list[UOp]]:
        """A thread's i-th load of the round's tile of `t`: its key, its part of the padded row and 8 values (the
        padding columns zero)."""
        seg = i * THREADS + tid
        r, part = seg // PARTS, seg % PARTS
        key = n_tile * BLOCK_N + r
        vec = _amd_load(t[key, head, part.minimum(real_parts - 1) * SEG], SEG)
        inside = part < real_parts
        return r, part, [inside.where(vec[j], zero) for j in range(SEG)]

    # a tile of K into shared memory
    i_k = UOp.range(LOADS, 90)
    kr, kpart, kvals = tile_load(k, i_k)
    K_store = UOp.group(*(K_lds[kr, kpart * SEG + j].store(kvals[j]) for j in range(SEG))).end(i_k)
    K_view = K_lds.after(K_store)[:, :D]

    # S = Q K^T: each wave its 16 rows by the round's keys
    S_reg = _reg((TM, TN), 0, n_tile)  # row rm * 2 + lane_m, key tn * 16 + lane_n
    k_frags = K_view.reshape(TN, WMMA_N, KS, WMMA_K)
    scores = []
    for tn in range(TN):
        s_val: UOp = S_reg.permute(1, 0)[tn]
        for s in range(KS):
            s_val = UOp.wmma(q_frags[s], k_frags[tn, lane_n, s], s_val, *WMMA_ARG)
        scores.append(S_reg.permute(1, 0)[tn].store(s_val))
    # every wave must be done reading K before the next round stores it again
    qk_done = UOp.group(*scores).barrier()
    S = S_reg.after(qk_done)
    rm, rn = UOp.range(TM, 250), UOp.range(TN, 251)
    key = n_tile * BLOCK_N + rn * LANES_N + lane_n
    scaled = (key < n).where(S[rm, rn] * scale, S[rm, rn].const_like(-math.inf))
    S = S.after(S[rm, rn].store(scaled).end(rm, rn))

    # the online softmax: the row maxima so far, the old sums and outputs rescaled to them, P against them
    m_ij, rm2 = _reg((TM,), -math.inf, n_tile), UOp.range(TN, 261)
    m_ij = m_ij.after(m_ij.store(m_ij.after(rm2).maximum(S[:, rm2])).end(rm2))
    ri_w = UOp.range(TM, 270)
    m_new = m_ij.after(m_ij[ri_w].store(warp_reduce(m_ij[ri_w], Ops.MAX).maximum(m_i[ri_w])).end(ri_w))
    S = S.after(S.store(((S - m_new.reshape(TM, 1).expand(TM, TN)) * LOG2E).exp2()))
    ri4, rj4 = UOp.range(TM, 330), UOp.range(TD, 331)
    alpha = ((m_i[ri4] - m_new[ri4]) * LOG2E).exp2()
    row_sum = warp_reduce(sum(S[ri4, rn] for rn in range(TN)))
    correction = UOp.group(
        acc[ri4, rj4].store(alpha * acc[ri4, rj4]).end(rj4),
        l_i[ri4].store(alpha * l_i[ri4] + row_sum),
        m_i[ri4].store(m_new[ri4]),
    ).end(ri4)
    acc, l_i, m_i = acc.after(correction), l_i.after(correction), m_i.after(correction)
    P_write = P_lds.reshape(WAVES, TM, LANES_M, TN, LANES_N).permute(0, 2, 4, 1, 3).reshape(THREADS, TM, TN)
    P_store = P_write[tid].store(S.cast(dtypes.half))

    # a tile of V into shared memory, transposed; the padding keys zero
    i_v = UOp.range(LOADS, 390)
    vr, vpart, vvals = tile_load(v, i_v)
    v_ok = n_tile * BLOCK_N + vr < n
    V_store = UOp.group(
        *(V_lds.after(qk_done)[vpart * SEG + j, vr].store(v_ok.where(vvals[j], zero)) for j in range(SEG))
    ).end(i_v)
    P_view, V_view = P_lds.after(P_store, V_store), V_lds.after(P_store, V_store)[:, :BLOCK_N]

    # O += P V
    k_pv, tn2 = UOp.range(BLOCK_N // WMMA_K, 400), UOp.range(TD, 402)
    o_frag = acc.permute(1, 0)[tn2]
    p_frag = P_view.reshape(WAVES, WMMA_M, BLOCK_N // WMMA_K, WMMA_K)[wave, lane_n, k_pv]
    v_frag = V_view.reshape(TD, WMMA_N, BLOCK_N // WMMA_K, WMMA_K)[tn2, lane_n, k_pv]
    pv_done = o_frag.store(UOp.wmma(p_frag, v_frag, o_frag.after(k_pv), *WMMA_ARG)).end(tn2).end(k_pv).end(n_tile)
    acc, l_i = acc.after(pv_done), l_i.after(pv_done)
    acc = acc.after(acc.store(acc * (1 / l_i).reshape(TM, 1).expand(TM, TD)))

    # each lane's rows and columns of the output, the padding columns not stored
    rm6, td6 = UOp.range(TM, 500), UOp.range(TD, 501)
    row = first + wave * WMMA_M + rm6 * LANES_M + lane_m
    col = td6 * LANES_N + lane_n
    out = of[((row * H + head) * HD + col).valid(col < HD)].store(acc[rm6, td6].cast(dtypes.half)).end(rm6, td6)
    return out.end(wave, lane).end(block_m, head).sink(arg=KernelInfo(opts_to_apply=()))


def attend(o: Tensor, q: Tensor, k: Tensor, v: Tensor, n: UOp, q_at: UOp, rows: int) -> Tensor:
    """`o`'s rows q_at .. q_at + rows - 1, written in place: attention of those queries over keys 0 .. n - 1, every
    head. `o` (patches, heads x 72), `q`, `k`, `v` (patches, heads, 72), all float16; `n` and `q_at` bound
    variables."""
    fxn = functools.partial(_kernel, n=n, q_at=q_at, rows=rows)
    keys = Tensor(k.uop.after(n))  # the variables' values reach the program through its inputs, as upstream's do
    queries = Tensor(q.uop.after(q_at))
    return Tensor.custom_kernel(o, queries, keys, v, fxn=fxn)[0]
