"""The runners of images with sessions (docs/08-vision.md, step V5): the vision runner's methods over a session's.

`VisionSessionRunner` (Qwen4-35B-A3B) is `ugollm.sessions.qwen4.SessionRunner` before
`ugollm.vision.runner.VisionRunner`; `FlashVisionSessionRunner` (Qwen3.8-Flash-Next) is
`ugollm.sessions.flash.SessionRunner` before `ugollm.vision_flash.runner.FlashVisionRunner`. So a call first holds
its session and checks its backing (`_hold`, `_guard`), then maps identity ids and runs image calls (the vision
runner's copies of the model runner's methods), then reaches the model's runner. Each is made over the model's
plain runner, as the session runner is (its `__init__` refuses any other), with the vision runner's attributes
added (`_add_vision`): the vision parts, the registry and `<|image_pad|>`'s id shared by all sessions, the frame and
the prompt's pictures, embeddings and image spans each session's own.

`Seeing`, before both, adds:

  _hold        hands the vision programs this session's copies, every time (`ugollm.vision_sessions.programs`):
               `Contexts.activate` returns early for the session it holds, and batched cycles switch sessions too
  _image_call  refuses a call whose rotation would reach a tile the session has not backed: the rotation reads and
               writes whole tiles, and a kernel that touches an unbacked position faults the GPU that drives the
               display (`ugollm.sessions.regions`)
  _embedding   logs each encode, which holds up every other session while it runs (the engine runs one call at a
               time)
  feed         drops the prompt's embeddings and pictures once the prompt is fed: no call needs them after, and an
               idle session would otherwise keep them until its next request
  encoding     the memory an encode takes for the images among the next slots (`encode_peak`: the encoder's state,
               the host's grid tables as they are made, the pixels' copies; and the tokens kept), which the engine
               finds room for before the call (`ugollm.vision_sessions.engine`)
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any

import numpy as np

from ugollm.sessions import flash as s_flash
from ugollm.sessions import qwen4 as s_qwen4
from ugollm.vision import encoder as v_encoder
from ugollm.vision import frame as v_frame
from ugollm.vision.request import Registry
from ugollm.vision.runner import VisionRunner
from ugollm.vision_flash.runner import FlashVisionRunner

log = logging.getLogger("ugollm.engine")
SLACK = 256 << 20  # an encode's bytes beyond what `encode_peak` counts term by term (docs/08-vision.md, 20)


def _add_vision(runner: Any, vision: Any, registry: Registry | None, image_pad: int) -> None:
    """The attributes `VisionRunner.__init__` sets (shared: `vision`, `registry`, `image_pad`), and the session's
    copies of the vision programs (set by the server once they are made)."""
    runner.vision = vision
    runner.registry = registry if registry is not None else Registry()
    runner.frame = v_frame.Frame()
    runner.image_pad = int(image_pad)
    runner._pictures = {}
    runner._embeddings = {}
    runner._spans = []
    runner._stretches = []
    runner._stretch_error = None
    runner.encodes = 0
    runner.encode_seconds = 0.0
    runner.copies = None


class Seeing:
    """The methods both runners add before the session runner's (module docstring)."""

    contexts: Any
    index: int
    vision: Any
    copies: Any
    encodes: int
    _spans: list[tuple[int, int, int]]
    _pictures: dict[int, Any]
    _embeddings: dict[int, np.ndarray]
    _stretch_error: str | None
    _fed: int
    _prompt_end: int

    def _hold(self) -> None:
        super()._hold()  # type: ignore[misc]
        if self.copies is not None:
            self.copies.activate(self.index)

    def _image_call(self, a: int, b: int) -> np.ndarray:
        tile = int(self.vision.tile)
        end = -(-a // tile) * tile  # the end of the last tile a rotation of the slots before `a` touches
        pool = self.contexts.pool
        if pool is not None and pool.backed(self.index) < end:
            raise RuntimeError(
                f"session {self.index}: an image call at {a} would rotate keys to position {end} with "
                f"{pool.backed(self.index)} backed"
            )
        if self.copies is not None:
            self.copies.activate(self.index)
        return super()._image_call(a, b)  # type: ignore[misc,no-any-return]

    def _embedding(self, ident: int) -> np.ndarray:
        before, start = self.encodes, time.perf_counter()
        found: np.ndarray = super()._embedding(ident)  # type: ignore[misc]
        if self.encodes > before:
            log.info(
                "session %d encoded an image of %d tokens in %.2fs", self.index, len(found), time.perf_counter() - start
            )
        return found

    def feed(self, tokens: Sequence[int], following: int | None = None) -> np.ndarray:
        out: np.ndarray = super().feed(tokens, following)  # type: ignore[misc]
        if self._fed >= self._prompt_end and (self._embeddings or self._pictures):
            self._embeddings.clear()
            self._pictures.clear()
        return out

    def encoding(self, lo: int, hi: int) -> int:
        """Bytes an encode takes for the images with tokens among slots lo .. hi - 1 that are not encoded yet: the
        largest one's peak (`encode_peak`: encodes run one at a time and free it after) and every one's tokens (kept
        until the prompt is fed)."""
        if self.vision is None or self._stretch_error is not None:
            return 0
        s = self.vision.settings
        peak = tokens = 0
        for first, count, ident in self._spans:
            if first + count <= lo or first >= hi or ident in self._embeddings:
                continue
            picture = self._pictures.get(ident)
            if picture is None:  # the call fails with its own message
                continue
            peak = max(peak, encode_peak(self.vision, picture.tokens * s.merge * s.merge))
            tokens += picture.tokens * s.out * 4
        return peak + tokens


def encode_peak(vision: Any, patches: int) -> int:
    """Bytes the encode of an image of `patches` patches takes at its peak, beside what the server holds
    (docs/08-vision.md, 20, measured each host term with tracemalloc on Flash-Next's encoder):

    - the encoder's state for its padded patches, backed first (`Encoder.prepare`);
    - the normalised image, float32, which the caller holds through the encode;
    - then the larger of two host phases of `prepare`. First the grid tables as they are made: the learned position
      table in float64 (and its gathered rows), the interpolation's float64 temporaries and the tables kept. With
      `ugollm.vision_sessions.grid` installed, as the sessions' servers install it, the temporaries are six
      (rows, pw, width) bands at most; else five (patches, width) arrays at once (`ugollm.vision.grid.positions`).
      Then the patch rows: the tables kept, the image's float32 copy, its patch rows and their padded copy.
    - `SLACK`, for what the host terms leave out (the driver's staging of the writes, the allocator's slack): the
      machine's free memory fell 0.13 GiB more than they count in the encode of a 16,384-token image.

    Every count is of the padded patches, a little more than the grid's."""
    from ugollm.vision_sessions import grid as vs_grid

    encoder, s = vision.encoder, vision.settings
    n = -(-patches // v_encoder.UNIT) * v_encoder.UNIT
    rows, width, patch, head_dim = int(encoder.table.shape[0]), int(s.width), int(s.patch), int(s.width // s.heads)
    pixels = patch * patch * 3 * 4  # bytes a patch's pixels take in float32
    kept = 4 * width * n + 2 * 4 * (head_dim // 2) * n + 8 * n  # positions, cos and sin, the merge order
    banded = getattr(getattr(encoder, "grid_tables", None), "__func__", None) is vs_grid.grid_tables
    temporaries = 6 * min(2 * vs_grid.BAND_BYTES, 8 * width * n) if banded else 5 * 8 * width * n
    tables = 2 * 8 * width * rows + temporaries + kept
    patch_rows = kept + 3 * pixels * n
    return int(encoder.state_bytes(n)) + pixels * n + max(tables, patch_rows) + SLACK


class VisionSessionRunner(Seeing, s_qwen4.SessionRunner, VisionRunner):
    """Qwen4-35B-A3B's session runner with images (module docstring)."""

    def __init__(
        self,
        base: Any,
        contexts: Any,
        index: int,
        vision: Any = None,
        registry: Registry | None = None,
        image_pad: int = 0,
    ) -> None:
        s_qwen4.SessionRunner.__init__(self, base, contexts, index)
        _add_vision(self, vision, registry, image_pad)


class FlashVisionSessionRunner(Seeing, s_flash.SessionRunner, FlashVisionRunner):
    """Qwen3.8-Flash-Next's session runner with images (module docstring)."""

    def __init__(
        self,
        base: Any,
        contexts: Any,
        index: int,
        vision: Any = None,
        registry: Registry | None = None,
        image_pad: int = 0,
    ) -> None:
        s_flash.SessionRunner.__init__(self, base, contexts, index)
        _add_vision(self, vision, registry, image_pad)
