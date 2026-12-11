"""Qwen3.8-Flash-Next's runner with images (docs/08-vision.md, step V4).

`ugollm.vision.runner.VisionRunner` holds `UpstreamRunner`'s methods that hand prompt tokens to the session, copied
so that identity ids never reach it. It derives from `ugollm.qwen4.runner.Qwen4Runner`, which changes two of
`UpstreamRunner`'s methods. Here both are `UpstreamRunner`'s again, so that the session, its settings and its warm-up
are those of `ugollm serve` on Flash-Next without `--mmproj` (`ugollm.server.serve`), and the same saved program set
loads:

  __init__  `UpstreamRunner`'s (an `UpstreamSession`, the MTP block from its own file), then `VisionRunner`'s
            attributes, copied (its `__init__` starts with `Qwen4Runner`'s)
  warmup    `UpstreamRunner`'s

and one is added to `VisionRunner`'s:

  attach    `ugollm.vision.model.VisionModel` takes the rotary table from the session's `_rope`, which `Qwen4Session`
            makes and `UpstreamSession` does not have. On Flash-Next it is the one table every attention block reads,
            the MTP block's included (docs/08, section 15.1), found among them after the warm-up and given to the
            session under that name. `UpstreamSession` never reads `_rope`, and its attributes are not program state.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from ugollm.runner.upstream import UpstreamRunner
from ugollm.vision import frame as v_frame
from ugollm.vision import image as v_image
from ugollm.vision.request import Registry
from ugollm.vision.runner import VisionRunner


class FlashVisionRunner(VisionRunner):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        UpstreamRunner.__init__(self, *args, **kwargs)
        self.vision: Any = None  # ugollm.vision.model.VisionModel, from `attach`
        self.registry = Registry()  # the media handler's, given by the server
        self.frame = v_frame.Frame()
        self.image_pad = 0  # `<|image_pad|>`'s id, from `attach`
        self._pictures: dict[int, v_image.Picture] = {}  # the current prompt's pictures, by identity id
        self._embeddings: dict[int, np.ndarray] = {}  # their tokens, once encoded
        self._spans: list[tuple[int, int, int]] = []  # the current prompt's images: (first, tokens, identity)
        self._stretches: list[v_frame.Stretch] = []
        self._stretch_error: str | None = None  # why the prompt's images cannot be run, raised by `feed`
        self.encodes = 0  # images encoded, and the seconds they took
        self.encode_seconds = 0.0

    warmup = UpstreamRunner.warmup

    def attach(self, mmproj: str | Path, directory: Path | None, image_pad: int) -> Any:
        s = self.session
        blocks = list(s._attention_blocks())
        tables = {id(b.freqs_cis.uop.base.buffer): b.freqs_cis for b in blocks if hasattr(b, "freqs_cis")}
        if len(tables) != 1 or not all(hasattr(b, "freqs_cis") for b in blocks):
            raise ValueError(
                f"images need one rotary table for every attention block: {len(blocks)} read {len(tables)}"
            )
        s._rope = next(iter(tables.values()))
        return super().attach(mmproj, directory, image_pad)
