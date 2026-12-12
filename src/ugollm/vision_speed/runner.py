"""The runners of images with the fused encoder (docs/08-vision.md, step V7): `Speeding` before each runner of step
V6 (`ugollm.vision_reuse.runner`), unchanged:

  SpeedVisionRunner              Qwen4-35B-A3B, one session     (`ReuseVisionRunner`)
  SpeedFlashVisionRunner         Qwen3.8-Flash-Next, one session (`ReuseFlashVisionRunner`)
  SpeedVisionSessionRunner       Qwen4-35B-A3B, sessions        (`ReuseVisionSessionRunner`)
  SpeedFlashVisionSessionRunner  Qwen3.8-Flash-Next, sessions   (`ReuseFlashVisionSessionRunner`)

`Speeding.attach` makes the vision parts as `ugollm.vision.runner.VisionRunner.attach` does, of the class
`ugollm.vision_speed.model.SpeedVisionModel`; on Qwen3.8-Flash-Next it first finds the session's one rotary table,
as `ugollm.vision_flash.runner.FlashVisionRunner.attach` does (copied).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ugollm.vision_flash.runner import FlashVisionRunner
from ugollm.vision_reuse.runner import (
    ReuseFlashVisionRunner,
    ReuseFlashVisionSessionRunner,
    ReuseVisionRunner,
    ReuseVisionSessionRunner,
)


class Speeding:
    session: Any
    vision: Any
    image_pad: int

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


class SpeedVisionRunner(Speeding, ReuseVisionRunner):
    pass


class SpeedFlashVisionRunner(Speeding, ReuseFlashVisionRunner):
    pass


class SpeedVisionSessionRunner(Speeding, ReuseVisionSessionRunner):
    pass


class SpeedFlashVisionSessionRunner(Speeding, ReuseFlashVisionSessionRunner):
    pass
