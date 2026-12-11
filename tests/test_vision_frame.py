"""The frame shift's host side (`ugollm.vision.frame`) and the rotation program (`ugollm.vision.model`), on the CPU
(docs/08-vision.md, section 9.5): llama.cpp's positions for text and images, the rows a call reads, how a prompt is
cut into calls, and the keys rotated by the same angle per pair, only in the slots asked."""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ugollm.vision import frame as vf
from ugollm.vision import request as vr

SECTIONS = (11, 11, 10, 0)  # rope.dimension_sections of both models


def test_components_interleave_t_h_w() -> None:
    comps = vf.components(32, SECTIONS)
    assert [int(c) for c in comps[:6]] == [0, 1, 2, 0, 1, 2]
    assert int(comps[30]) == 0 and int(comps[31]) == 1  # w only for pairs below 3 * 10
    assert np.bincount(comps).tolist() == [11, 11, 10]
    with pytest.raises(ValueError):
        vf.components(32, (8, 8, 8, 8))  # the fourth component would turn some pairs


def test_true_positions_one_image() -> None:
    # 5 text tokens, an image of 2 x 3 tokens at slot 5 (saving 6 - 3 = 3), then text
    f = vf.Frame()
    assert f.join(vf.Placed(vr.IDENTITY_BASE, 5, 2, 3)) == 3
    pos = f.true_positions(0, 14)
    assert pos[:5].tolist() == [[p, p, p] for p in range(5)]
    assert pos[5:11].tolist() == [[5, 5 + r, 5 + c] for r in range(2) for c in range(3)]
    assert pos[11:].tolist() == [[p - 3] * 3 for p in range(11, 14)]  # the next text token at 5 + max(2, 3)
    assert (f.positions(0, 14) == pos + 3).all()  # ugollm's frame: text after the image at position = slot
    assert f.positions(11, 14).tolist() == [[p] * 3 for p in range(11, 14)]


def test_true_positions_two_images() -> None:
    f = vf.Frame()
    f.join(vf.Placed(vr.IDENTITY_BASE, 2, 2, 2))  # slots 2..5, saving 2
    f.join(vf.Placed(vr.IDENTITY_BASE + 1, 8, 3, 1))  # slots 8..10, saving 0
    f.join(vf.Placed(vr.IDENTITY_BASE + 2, 12, 1, 4))  # slots 12..15, saving 0
    pos = f.true_positions(0, 18)
    assert pos[2].tolist() == [2, 2, 2] and pos[5].tolist() == [2, 3, 3]
    assert pos[6].tolist() == [4, 4, 4] and pos[7].tolist() == [5, 5, 5]
    assert pos[8].tolist() == [6, 6, 6] and pos[10].tolist() == [6, 8, 6]  # a column of 3: rows move h only
    assert pos[11].tolist() == [9, 9, 9]
    assert pos[12].tolist() == [10, 10, 10] and pos[15].tolist() == [10, 10, 13]
    assert pos[16].tolist() == [14, 14, 14]
    assert f.total == 2 and (f.positions(0, 18) == pos + 2).all()
    with pytest.raises(ValueError):
        f.join(vf.Placed(vr.IDENTITY_BASE + 3, 14, 1, 1))  # overlaps the last one


def _table(rows: int, pairs: int) -> np.ndarray:
    """A rotary table as tinygrad makes it: cos of every pair, then sin, at theta 10^7 (float32)."""
    freqs = 1.0 / (1e7 ** (np.arange(0, 2 * pairs, 2) / (2 * pairs)))
    angle = np.arange(rows)[:, None] * freqs[None, :]
    return np.concatenate([np.cos(angle), np.sin(angle)], axis=1).astype(np.float32)


def test_rows_follow_the_interleaved_formula() -> None:
    pairs = 32
    table = _table(200, pairs)
    comps = vf.components(pairs, SECTIONS)
    f = vf.Frame()
    f.join(vf.Placed(vr.IDENTITY_BASE, 9, 4, 6))  # slots 9..32, saving 18
    lo, hi = 8, 40
    pos = f.positions(lo, hi)
    got = vf.rows(pos, comps, lambda a, b: table[a:b])
    # the formula: pair i turns by the position's t, h or w as llama.cpp's IMROPE picks it, in float64
    freqs = 1.0 / (1e7 ** (np.arange(0, 2 * pairs, 2) / (2 * pairs)))
    for j in range(hi - lo):
        t, h, w = (int(x) for x in pos[j])
        for i in range(pairs):
            p = (t, h, w)[i % 3] if i < 30 or i % 3 != 2 else t
            assert got[j, i] == pytest.approx(math.cos(p * freqs[i]), abs=2e-6)
            assert got[j, pairs + i] == pytest.approx(math.sin(p * freqs[i]), abs=2e-6)
    # text slots (three equal components) read the table's own rows, bit for bit
    text = [j for j in range(hi - lo) if not 9 <= lo + j < 33]
    assert np.array_equal(got[text], table[pos[text, 0]])


def test_stretches_end_on_a_block_boundary() -> None:
    # an image at 5..12 (8 tokens) ends its stretch at 16
    assert vf.stretches([(5, 8, 1)], 40) == [vf.Stretch(5, 13, 16)]
    assert vf.stretches([(4, 8, 1)], 40) == [vf.Stretch(4, 12, 12)]  # already on a boundary
    # two images two tokens apart (end and start markers) are one stretch
    assert vf.stretches([(5, 8, 1), (15, 4, 2)], 40) == [vf.Stretch(5, 19, 20)]
    assert vf.stretches([(5, 8, 1), (20, 4, 2)], 40) == [vf.Stretch(5, 13, 16), vf.Stretch(20, 24, 24)]
    with pytest.raises(ValueError):
        vf.stretches([(5, 8, 1)], 16)  # the stretch would reach the prompt's end


def _calls(prompt_len: int, found: list[vf.Stretch], chunk: int, slice_len: int, start: int = 0) -> list[Any]:
    """The calls a prompt runs in when an engine hands it over in slices (`VisionRunner._advance`)."""
    calls, held = [], start
    for target in range(start + slice_len, prompt_len + slice_len, slice_len):
        target = min(target, prompt_len)
        while held < target:
            kind, end = vf.next_call(held, target, found, chunk)
            assert end > held
            calls.append((kind, held, end))
            held = end
    return calls


@pytest.mark.parametrize("slice_len", [7, 16, 64, 1000])
def test_calls_cover_the_prompt(slice_len: int) -> None:
    spans = [(10, 37, 1), (49, 5, 2), (60, 70, 3)]
    found = vf.stretches(spans, 150)
    calls = _calls(150, found, 16, slice_len)
    assert calls[0][1] == 0 and calls[-1][2] == 150
    assert all(a[2] == b[1] for a, b in itertools.pairwise(calls))
    image_slots = {p for first, n, _ in spans for p in range(first, first + n)}
    for kind, a, b in calls:
        inside = any(s.start <= a < s.end for s in found)
        if kind == "text":
            assert not inside and not image_slots & set(range(a, b))
            if a in {s.end for s in found}:
                assert a % vf.BLOCK == 0  # text after a stretch starts a block
        else:
            assert inside and b - a <= 16
    assert sum(b - a for kind, a, b in calls if kind == "image") == sum(s.end - s.start for s in found)


def test_a_call_may_end_inside_an_image_not_in_its_tail() -> None:
    found = vf.stretches([(10, 20, 1)], 64)  # images end at 30, the stretch at 32
    assert vf.next_call(10, 25, found, 2048) == ("image", 25)  # the slice ends among the image tokens
    assert vf.next_call(25, 31, found, 2048) == ("image", 32)  # it ends in the tail: run to the block boundary
    assert vf.next_call(0, 64, found, 2048) == ("text", 10)
    assert vf.next_call(32, 64, found, 2048) == ("text", 64)


# ---- the rotation program, on a miniature session ----


def _miniature(slots: int, tile: int, rope: int, head: int) -> Any:
    from ugollm.tg import Tensor, TinyJit, UOp, dtypes
    from ugollm.vision import model as vm

    rng = np.random.default_rng(1)
    v = object.__new__(vm.VisionModel)
    v.tile, v.rope, v.slots = tile, rope, slots
    v.table = Tensor(_table(slots + 8, rope // 2)).realize()

    def block(indexer: bool) -> Any:
        keys = rng.standard_normal((2, 1, 2, slots, head)).astype(np.float16)
        b = SimpleNamespace(cache_kv=Tensor(keys, dtype=dtypes.half).contiguous().realize())
        if indexer:
            blk = rng.standard_normal((1, rope + 4, slots // vf.BLOCK)).astype(np.float32)
            b.indexer = SimpleNamespace(cache_blk=Tensor(blk).contiguous().realize(), idx=SimpleNamespace(kpool=4))
        return b

    v.blocks = [block(True), block(False)]
    rows = int(v.table.shape[0])
    v._v_lo = UOp.variable("vision_rotate_at", 0, slots - tile)
    v._v_blo = UOp.variable("vision_rotate_block_at", 0, (slots - tile) // vf.BLOCK)
    v._v_from, v._v_to = UOp.variable("vision_rotate_from", 0, slots), UOp.variable("vision_rotate_to", 0, slots)
    v._v_old, v._v_new = UOp.variable("vision_rotate_old", 0, rows - 1), UOp.variable("vision_rotate_new", 0, rows - 1)
    v._rotate_jit = TinyJit(v._rotate)
    v.rotations, v.rotation_seconds = 0, 0.0
    return v


def _turned(x: np.ndarray, table: np.ndarray, d: int, rope: int) -> np.ndarray:
    """x (..., rope) turned by d positions with the table's row d, in float64."""
    half = rope // 2
    c, s = table[d, :half].astype(np.float64), table[d, half:].astype(np.float64)
    x1, x2 = x[..., :half].astype(np.float64), x[..., half:rope].astype(np.float64)
    return np.concatenate([x1 * c - x2 * s, x2 * c + x1 * s], axis=-1)


@pytest.mark.parametrize(("lo", "hi", "d"), [(5, 37, 7), (0, 64, 3), (20, 61, -6), (48, 64, 9)])
def test_rotation_turns_the_slots_asked_only(lo: int, hi: int, d: int) -> None:
    slots, tile, rope, head = 64, 16, 8, 12
    v = _miniature(slots, tile, rope, head)
    table = v.table.numpy()
    before = [b.cache_kv.numpy().copy() for b in v.blocks]
    blk_before = v.blocks[0].indexer.cache_blk.numpy().copy()
    for _ in range(1):
        v.rotate(lo, hi, d)
    for b, k0 in zip(v.blocks, before, strict=True):
        k1 = b.cache_kv.numpy()
        assert np.array_equal(k1[1], k0[1])  # values untouched
        assert np.array_equal(k1[0, ..., rope:], k0[0, ..., rope:])  # dimensions past the rotary ones untouched
        out = np.r_[0:lo, hi:slots]
        assert np.array_equal(k1[0, :, :, out], k0[0, :, :, out])
        got = k1[0, :, :, lo:hi, :rope].astype(np.float64)
        if d > 0:
            want = _turned(k0[0, :, :, lo:hi], table, d, rope)
        else:  # back by -d: with row -d as the old one, row 0 as the new
            half = rope // 2
            c, s = table[-d, :half].astype(np.float64), table[-d, half:].astype(np.float64)
            x1, x2 = k0[0, :, :, lo:hi, :half].astype(np.float64), k0[0, :, :, lo:hi, half:rope].astype(np.float64)
            want = np.concatenate([x1 * c + x2 * s, x2 * c - x1 * s], axis=-1)
        assert np.allclose(got, want, atol=2e-3, rtol=2e-3)  # half precision, once
    blk = v.blocks[0].indexer.cache_blk.numpy()
    starts = np.arange(slots // vf.BLOCK) * vf.BLOCK
    moved = (starts >= lo) & (starts < hi)
    assert np.array_equal(blk[:, :, ~moved], blk_before[:, :, ~moved])
    assert np.array_equal(blk[:, rope:, moved], blk_before[:, rope:, moved])
    if d > 0:
        want_b = _turned(blk_before[:, :rope, moved].transpose(0, 2, 1), table, d, rope)
        assert np.allclose(blk[:, :rope, moved].transpose(0, 2, 1), want_b, atol=1e-5)
