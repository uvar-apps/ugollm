"""The engines of images with sessions (docs/08-vision.md, step V5): each model's engine of batched cycles
(`ugollm.sessions.qwen4_verify_engine.VerifyEngine`, `ugollm.sessions.flash_verify_engine.VerifyEngine`) with
`Seeing`'s methods before its own:

- **The vision encoder's memory, before the call that encodes** (`_grow`). The encoder's state is backed per image,
  outside the sessions' pool (`ugollm.vision.encoder`), and the host makes the image's grid tables and copies of its
  pixels and keeps its tokens (`ugollm.vision_sessions.runner.encode_peak`, `Seeing.encoding`). Once the call's
  positions are backed, the pool must leave those bytes of its budget unbacked, and the machine keep its floor after
  them. When short, idle sessions give their positions up, the one idle longest first, as for positions; a request
  that still finds no room waits while other requests run, and ends with an error that says so when it runs alone.
- **The pictures of a waiting request** (its pixels, 3 KiB an image token, held from the media handler until its
  prompt is fed): a request with images is refused, as by a full queue (429), when the machine is already under the
  pool's floor as it arrives, and its pictures are freed (`submit`). So the queued requests' pictures take at most
  what was free above the floor, and the pictures of the requests that arrive while one is checked.
- **The pictures of a request that never starts** are counted off the registry: one refused (`submit`), and one
  cancelled, timed out or refused while waiting (`_finish_waiting`). The media handler counted them when it took
  the request's images, and only a request that starts claims them (docs/08-vision.md, 18.7).
"""

from __future__ import annotations

import logging
from typing import Any

from ugollm.engine.core import EngineRequest, Sink
from ugollm.sessions import flash_verify_engine, qwen4_verify_engine
from ugollm.sessions.engine import _Running
from ugollm.vision import frame as v_frame
from ugollm.vision.request import IDENTITY_BASE, spans

log = logging.getLogger("ugollm.engine")


class Seeing:
    """The methods both engines add before their own (module docstring). `registry`: the media handler's."""

    pool: Any
    runners: list[Any]
    call: int
    _running: list[_Running]
    _used: list[float]

    def __init__(self, *args: Any, registry: Any = None, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.registry = registry

    def submit(self, request: EngineRequest, sink: Sink) -> bool:
        pool = self.pool
        if pool is not None and pool.available is not None and spans([int(t) for t in request.prompt], IDENTITY_BASE):
            free = pool.available()
            if free < pool.floor:  # module docstring
                log.warning(
                    "%s refused: it brings images while %.1f GiB are free, under the floor of %.1f GiB",
                    request.id,
                    free / 2**30,
                    pool.floor / 2**30,
                )
                self._count_off(request.prompt)
                return False
        taken: bool = super().submit(request, sink)  # type: ignore[misc]
        if not taken:
            self._count_off(request.prompt)
        return taken

    def _finish_waiting(self, request: EngineRequest, sink: Sink, reason: str, error: str | None = None) -> None:
        self._count_off(request.prompt)
        super()._finish_waiting(request, sink, reason, error)  # type: ignore[misc]

    def _count_off(self, prompt: Any) -> None:
        """Counts a request's images off the registry, once for each place it stands in, as a start would."""
        if self.registry is None:
            return
        for _, _, ident in spans([int(t) for t in prompt], IDENTITY_BASE):
            self.registry.claim(ident)

    def _grow(self, a: _Running) -> bool:
        if not super()._grow(a) or a.done:  # type: ignore[misc]
            return False
        r = a.request
        if self.pool is None or a.fed >= len(r.prompt):
            return True
        more = min(self.call, len(r.prompt) - a.fed)
        need = int(self.runners[a.index].encoding(a.fed, a.fed + more + v_frame.BLOCK))  # a call may run past it
        if not need:
            return True
        free = None if self.pool.available is None else self.pool.available()
        log.info(
            "session %d: its next call encodes images that take %.2f GiB (%s free, %.1f GiB of positions backed)",
            a.index,
            need / 2**30,
            "?" if free is None else f"{free / 2**30:.1f} GiB",
            self.pool.used() / 2**30,
        )
        return self._room_to_encode(a, need)

    def _room_to_encode(self, a: _Running, need: int) -> bool:
        """Room for `need` bytes beside the sessions' positions (module docstring); False: `a` waits, or ended."""
        pool = self.pool

        def fits() -> bool:
            if pool.used() + need > pool.budget:
                return False
            return pool.available is None or pool.available() - need >= pool.floor

        if fits():
            return True
        busy = {x.index for x in self._running}
        idle = [i for i in range(len(self.runners)) if i not in busy and pool.backed(i)]
        idle.sort(key=lambda i: self._used[i])
        for i in idle:
            self._reclaim(i, "idle")  # type: ignore[attr-defined]
            if fits():
                return True
        if len(self._running) > 1:  # it waits for a request to end
            return False
        left = max(0, pool.budget - pool.used())
        above = (
            ""
            if pool.available is None
            else f", {max(0, pool.available() - pool.floor) / 2**30:.2f} GiB free above the machine's floor"
        )
        self._finish(  # type: ignore[attr-defined]
            a,
            "error",
            error=f"no memory for the vision encoder: the images of the next call need {need / 2**30:.2f} GiB; "
            f"{left / 2**30:.2f} GiB are left beside the sessions' positions{above}",
        )
        return False


class Qwen4VisionEngine(Seeing, qwen4_verify_engine.VerifyEngine):
    """Qwen4-35B-A3B's engine of batched cycles with images."""


class FlashVisionEngine(Seeing, flash_verify_engine.VerifyEngine):
    """Qwen3.8-Flash-Next's engine of batched cycles with images."""
