"""The runners of images with the fused encoder (docs/08-vision.md, step V7): `Speeding` before each runner of step
V6 (`ugollm.vision_reuse.runner`), unchanged:

  SpeedVisionRunner              Qwen4-35B-A3B, one session     (`ReuseVisionRunner`)
  SpeedFlashVisionRunner         Qwen3.8-Flash-Next, one session (`ReuseFlashVisionRunner`)
  SpeedVisionSessionRunner       Qwen4-35B-A3B, sessions        (`ReuseVisionSessionRunner`)
  SpeedFlashVisionSessionRunner  Qwen3.8-Flash-Next, sessions   (`ReuseFlashVisionSessionRunner`)

`Speeding.attach` makes the vision parts as `ugollm.vision.runner.VisionRunner.attach` does, of the class
`ugollm.vision_speed.model.SpeedVisionModel`; on Qwen3.8-Flash-Next it first finds the session's one rotary table,
as `ugollm.vision_flash.runner.FlashVisionRunner.attach` does (copied). `Speeding._image_call` wraps the base
runners' image call: the padding of a fixed-length image call stops before the keys a jump reuses, and the cache
entries it wrote are recorded.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

from ugollm.vision_flash.runner import FlashVisionRunner
from ugollm.vision_reuse.runner import (
    ReuseFlashVisionRunner,
    ReuseFlashVisionSessionRunner,
    ReuseVisionRunner,
    ReuseVisionSessionRunner,
)

log = logging.getLogger("ugollm.engine")


class Speeding:
    session: Any
    vision: Any
    image_pad: int
    encode_seconds: float
    _written_end: int
    _who: Any

    def attach(self, mmproj: str | Path, directory: Path | None, image_pad: int) -> Any:
        """Make the vision parts (`ugollm.vision_speed.model.SpeedVisionModel`), after the warm-up: they load or build
        their own program set beside the session's."""
        from ugollm.vision_speed.model import SpeedVisionModel

        if isinstance(self, FlashVisionRunner):
            s = self.session
            blocks = list(s._attention_blocks())
            tables = {id(b.freqs_cis.uop.base.buffer): b.freqs_cis for b in blocks if hasattr(b, "freqs_cis")}
            if len(tables) != 1 or not all(hasattr(b, "freqs_cis") for b in blocks):
                raise ValueError(
                    f"images need one rotary table for every attention block: {len(blocks)} read {len(tables)}"
                )
            s._rope = next(iter(tables.values()))
        self.vision = SpeedVisionModel(self.session, mmproj, directory)
        self.image_pad = int(image_pad)
        return self.vision

    def _image_call(self, a: int, b: int) -> Any:
        """The base runners' image call, its padding (`SpeedVisionModel.prefill`) ending by the slot of the next
        checkpoint the prompt jumps to, whose keys are reused; the cache entries its padding rows wrote are recorded
        as a padded text call's are (`_written_end`). Logs the call's rows and seconds, its encode apart."""
        jumps = getattr(self, "_jumps", None)
        self.vision.room = jumps[0][0] if jumps else None
        encoded, start = self.encode_seconds, time.perf_counter()
        try:
            out = super()._image_call(a, b)  # type: ignore[misc]
        finally:
            self.vision.room = None
        end = int(self.session.padded_end)
        self._written_end = max(self._written_end, end)
        log.info(
            "%s: image call of %d rows%s in %.2fs",
            self._who(),
            b - a,
            f", padded to {end - a}," if end else "",
            time.perf_counter() - start - (self.encode_seconds - encoded),
        )
        return out


class SpeedVisionRunner(Speeding, ReuseVisionRunner):
    pass


class SpeedFlashVisionRunner(Speeding, ReuseFlashVisionRunner):
    pass


class SpeedVisionSessionRunner(Speeding, ReuseVisionSessionRunner):
    pass


class SpeedFlashVisionSessionRunner(Speeding, ReuseFlashVisionSessionRunner):
    pass
