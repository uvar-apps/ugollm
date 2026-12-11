"""The runners of images with prompt reuse (docs/08-vision.md, step V6): `ugollm.vision_reuse.reuse.Reusing` before
each runner earlier steps made, unchanged:

  ReuseVisionRunner              Qwen4-35B-A3B, one session     (`ugollm.vision.runner.VisionRunner`, V3)
  ReuseFlashVisionRunner         Qwen3.8-Flash-Next, one session (`ugollm.vision_flash.runner.FlashVisionRunner`, V4)
  ReuseVisionSessionRunner       Qwen4-35B-A3B, sessions        (`ugollm.vision_sessions.runner`, V5)
  ReuseFlashVisionSessionRunner  Qwen3.8-Flash-Next, sessions

Each is made with its base's arguments and adds `Reusing`'s attributes.
"""

from __future__ import annotations

from typing import Any

from ugollm.vision.request import Registry
from ugollm.vision.runner import VisionRunner
from ugollm.vision_flash.runner import FlashVisionRunner
from ugollm.vision_reuse.reuse import Reusing
from ugollm.vision_sessions.runner import FlashVisionSessionRunner, VisionSessionRunner


class ReuseVisionRunner(Reusing, VisionRunner):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._reuse_init()


class ReuseFlashVisionRunner(Reusing, FlashVisionRunner):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._reuse_init()


class ReuseVisionSessionRunner(Reusing, VisionSessionRunner):
    def __init__(
        self,
        base: Any,
        contexts: Any,
        index: int,
        vision: Any = None,
        registry: Registry | None = None,
        image_pad: int = 0,
    ) -> None:
        VisionSessionRunner.__init__(self, base, contexts, index, vision, registry, image_pad)
        self._reuse_init()


class ReuseFlashVisionSessionRunner(Reusing, FlashVisionSessionRunner):
    def __init__(
        self,
        base: Any,
        contexts: Any,
        index: int,
        vision: Any = None,
        registry: Registry | None = None,
        image_pad: int = 0,
    ) -> None:
        FlashVisionSessionRunner.__init__(self, base, contexts, index, vision, registry, image_pad)
        self._reuse_init()
