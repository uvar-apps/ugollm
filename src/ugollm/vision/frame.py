"""Where images sit in a session's cache and which rotary rows its calls need: the frame shift of docs/08-vision.md,
section 9.5, on the host.

An image of gh x gw tokens takes n = gh·gw cache slots but advances llama.cpp's M-RoPE position by m = max(gh, gw)
only. llama.cpp's positions ("true" positions here) are:
- a text token at slot p: (p, p, p) less the savings D = n - m of the images before it;
- token (row, column) of image k, whose first slot is s: t = s less the savings of the images before it, h = t + row,
  w = t + column.

ugollm keeps every text token after the last image at position = slot instead, so that decoding, verifying,
drafting and later text calls run the programs they run without images. That is the true position plus the
savings of all images held (`Frame.total`): attention depends only on differences of positions, and adding the same
amount to every component of every position adds the same angle to every pair of every key. So when an image
joins, the keys cached before it are rotated forward by its saving, once (`ugollm.vision.model.VisionModel.rotate`),
and the calls that write its tokens read rows of the rotary table written for their slots (`rows`), then put back.

The table: one row per position, 32 cosines then 32 sines, one of each per frequency ("pair") i, which turns by
the position's component `components()[i]` (interleaved M-RoPE, `ggml_mrope_cache_init` in llama.cpp's
ggml-cpu/ops.cpp): t where i mod 3 = 0, h where i mod 3 = 1, w where i mod 3 = 2, within the model's sections. With
three equal components a row is the table's own row. Every value written comes from the table itself, so the rows
are those the model's own table holds, bit for bit.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np

BLOCK = 4  # slots per block of the sparse attention's indexer: a call recomputes the key of the block it starts in


@dataclass(frozen=True)
class Placed:
    """An image in a session's cache: its identity id, first slot and grid of tokens."""

    identity: int
    first: int
    rows: int  # gh
    cols: int  # gw

    @property
    def tokens(self) -> int:
        return self.rows * self.cols

    @property
    def end(self) -> int:
        return self.first + self.tokens

    @property
    def saving(self) -> int:
        """D: the slots it takes beyond the positions it advances."""
        return self.tokens - max(self.rows, self.cols)


@dataclass
class Frame:
    """The images a session's cache holds, in slot order."""

    images: list[Placed] = field(default_factory=list)

    @property
    def total(self) -> int:
        """What every held position is moved by: the sum of the held images' savings."""
        return sum(p.saving for p in self.images)

    def join(self, image: Placed) -> int:
        """Lists an image whose first token is about to be written; returns its saving, by which the keys cached
        before it must be rotated forward."""
        if self.images and image.first < self.images[-1].end:
            raise ValueError(f"an image at slot {image.first} overlaps the one at {self.images[-1].first}")
        self.images.append(image)
        return image.saving

    def holds(self, identity: int, first: int) -> bool:
        return any(p.first == first and p.identity == identity for p in self.images)

    def clear(self) -> None:
        self.images.clear()

    def true_positions(self, lo: int, hi: int) -> np.ndarray:
        """llama.cpp's (t, h, w) at slots lo .. hi - 1, (hi - lo, 3) int64. Slots past the last image's tokens are
        text after it."""
        p = np.arange(lo, hi, dtype=np.int64)
        out = np.repeat(p[:, None], 3, axis=1)
        before = 0  # savings of the images before the one at hand
        for image in self.images:
            inside = (p >= image.first) & (p < image.end)
            j = p[inside] - image.first
            t = image.first - before
            out[inside, 0] = t
            out[inside, 1] = t + j // image.cols
            out[inside, 2] = t + j % image.cols
            out[p >= image.end] -= image.saving
            before += image.saving
        return out

    def positions(self, lo: int, hi: int) -> np.ndarray:
        """The positions slots lo .. hi - 1 are rotated to in ugollm's frame: the true ones plus `total`."""
        return self.true_positions(lo, hi) + self.total


def components(pairs: int, sections: Sequence[int]) -> np.ndarray:
    """For each pair i of the rotary table, the component of the position it turns by: 0 (t), 1 (h) or 2 (w),
    interleaved as llama.cpp's IMROPE (`ggml_mrope_cache_init`). ValueError where a pair would take the fourth
    component, which text and images both hold at 0 there, so that text would no longer turn as it does today."""
    sections = [int(s) for s in sections] + [0] * (4 - len(sections))
    span = sum(sections)
    out = np.zeros(pairs, dtype=np.int64)
    for i in range(pairs):
        sector = i % span
        if sector % 3 == 1 and sector < 3 * sections[1]:
            out[i] = 1
        elif sector % 3 == 2 and sector < 3 * sections[2]:
            out[i] = 2
        elif sector % 3 == 0 and sector < 3 * sections[0]:
            out[i] = 0
        else:
            raise ValueError(f"rotary pair {i} turns by the fourth component (sections {sections})")
    return out


def rows(positions: np.ndarray, comps: np.ndarray, table: Callable[[int, int], np.ndarray]) -> np.ndarray:
    """The rotary rows for `positions` (n, 3): row j's pair i (columns i and pairs + i) taken from the table's row
    `positions[j, comps[i]]`. `table(lo, hi)` returns the table's rows lo .. hi - 1, (hi - lo, 2·pairs)."""
    pairs = len(comps)
    picked = positions[:, comps]  # (n, pairs): the position each pair turns by
    lo, hi = int(picked.min()), int(picked.max()) + 1
    source = table(lo, hi)
    if source.shape != (hi - lo, 2 * pairs):
        raise ValueError(f"table rows {lo}..{hi}: shape {source.shape}, expected {(hi - lo, 2 * pairs)}")
    col = np.arange(pairs)
    out = np.empty((len(positions), 2 * pairs), dtype=source.dtype)
    out[:, :pairs] = source[picked - lo, col]
    out[:, pairs:] = source[picked - lo, pairs + col]
    return out


@dataclass(frozen=True)
class Stretch:
    """Slots that run through the image program: from an image's first token to the block boundary after the last
    image whose tokens reach into it. The calls after it then start on a block boundary, so that no program without
    rotary rows of its own recomputes the key of a block holding image tokens."""

    start: int
    images_end: int  # one past the last image token
    end: int  # a multiple of BLOCK


def stretches(spans: Sequence[tuple[int, int, int]], length: int) -> list[Stretch]:
    """The stretches of a prompt of `length` tokens whose images are `spans` ((first, tokens, identity), in order).
    ValueError when an image's stretch would reach the prompt's end: the chat templates always put more than
    BLOCK - 1 tokens after an image (its end marker and the reply's opening)."""
    out: list[Stretch] = []
    for first, n, _ in spans:
        end = -(-(first + n) // BLOCK) * BLOCK
        if out and first < out[-1].end:  # this image starts within the last stretch's tail: one stretch
            out[-1] = Stretch(out[-1].start, first + n, max(end, out[-1].end))
        else:
            out.append(Stretch(first, first + n, end))
    if out and out[-1].end >= length:
        raise ValueError(
            f"an image ends {length - out[-1].images_end} token(s) before the prompt does: {BLOCK} or more must follow"
        )
    return out


def next_call(here: int, stop: int, found: Sequence[Stretch], chunk: int) -> tuple[str, int]:
    """The call that runs the prompt from slot `here` towards `stop`: ("text", end) for the text programs,
    ("image", end) for the image program. Inside a stretch a call may end at `stop` while that falls among the
    image tokens; past them it runs to the stretch's end (at most BLOCK - 1 tokens beyond `stop`)."""
    st = next((s for s in found if s.end > here), None)
    if st is None or st.start >= stop:
        return "text", stop
    if here < st.start:
        return "text", st.start
    goal = stop if stop <= st.images_end else st.end
    return "image", min(here + chunk, goal)
