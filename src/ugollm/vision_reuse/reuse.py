"""Prompt reuse with images (docs/08-vision.md, step V6): a prompt that does not extend what a session holds resumes
from a checkpoint, as text does, with the cached keys rotated to the frame of the images that checkpoint lies after.

The frame shift (section 9.5) caches every key at llama.cpp's position plus an offset: the savings of the images the
session held when the key was written, plus every rotation since. The keys of the held prefix are all at the frame's
current total (`Frame.total`): an image that joins rotates the keys before it by its saving (V3). So an offset needs
a record only for cache positions outside the held prefix, which a later prompt may still use: the start of a
prompt that shares part of an earlier one, and the positions a jump passes (`ugollm.runner.checkpoints.plan`: cache
positions another request left valid, then a deeper checkpoint). `Offsets` keeps those records: the held prefix's
offset is written for its positions whenever the state leaves it (`begin` of a prompt that does not extend it, a
checkpoint loaded in the middle of a prompt).

Loading a checkpoint at `pos` (`Reusing._load`):
- the frame becomes the prompt's images whose first slot lies before `pos`, an image the checkpoint lies inside or
  just after among them: it stays listed, so its remaining tokens' call rotates nothing again;
- the keys at 0 .. pos - 1 are rotated, range by range, by that frame's total less their recorded offset: back by
  the savings of images that leave (an edit before an image, a different image, a request on another
  conversation), forward by those of images a jump passes, not at all where the frame is unchanged (a second turn
  that resumes after its images, or inside one).

What `begin` does before anything changes, so that it never fails half way (it runs outside the engines' error
handling, and a raise there would stop the engine): it computes the base runner's plan for the prompt, and starts
over (`forget`) when a load would need an offset no record holds, a jump would start in the up-to-3 tokens a stretch
runs past its last image (the image call there runs past the jump), an image's grid is not known, or a rotation would
reach a tile the session has not backed. A rotation that fails all the same forgets the state, and the request
fails at its first `feed` with the reason. A checkpoint lies at the start of a text call or while decoding, never
inside an image (`_image_call` takes none), but a load may land in an image's stretch all the same: a later prompt
may cut an earlier one's image.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from typing import Any

import numpy as np

from ugollm.runner.checkpoints import Checkpoint, common_prefix, plan
from ugollm.vision import frame as v_frame
from ugollm.vision.request import IDENTITY_BASE, spans

log = logging.getLogger("ugollm.engine")


class Offsets:
    """The offsets of cache positions outside the held prefix: sorted, disjoint [lo, hi) ranges, each with the
    positions its keys are rotated past llama.cpp's."""

    def __init__(self) -> None:
        self.ranges: list[tuple[int, int, int]] = []

    def clear(self) -> None:
        self.ranges = []

    def record(self, lo: int, hi: int, offset: int) -> None:
        """Positions lo .. hi - 1 now hold keys at `offset`."""
        if hi <= lo:
            return
        kept: list[tuple[int, int, int]] = []
        for a, b, x in self.ranges:
            if a < lo:
                kept.append((a, min(b, lo), x))
            if b > hi:
                kept.append((max(a, hi), b, x))
        kept.append((lo, hi, int(offset)))
        kept.sort()
        merged: list[tuple[int, int, int]] = []
        for a, b, x in kept:
            if a >= b:
                continue
            if merged and merged[-1][1] == a and merged[-1][2] == x:
                merged[-1] = (merged[-1][0], b, x)
            else:
                merged.append((a, b, x))
        self.ranges = merged

    def pieces(self, lo: int, hi: int) -> list[tuple[int, int, int | None]]:
        """lo .. hi - 1 cut into ranges of one offset; None where no record holds one."""
        out: list[tuple[int, int, int | None]] = []
        at = lo
        for a, b, x in self.ranges:
            if at >= hi:
                break
            if b <= at:
                continue
            if a >= hi:
                break
            if a > at:
                out.append((at, a, None))
                at = a
            end = min(b, hi)
            out.append((at, end, x))
            at = end
        if at < hi:
            out.append((at, hi, None))
        return out

    def covers(self, lo: int, hi: int) -> bool:
        return all(x is not None for _, _, x in self.pieces(lo, hi))


class Reusing:
    """The methods V6 puts before a vision runner's (module docstring). `_reuse_init` sets its attributes."""

    tokens: list[int]
    frame: v_frame.Frame
    vision: Any
    registry: Any
    checkpoints: Any
    session: Any
    _prompt: list[int] | None
    _pictures: dict[int, Any]
    _owned: Any
    _last_checkpoint: int

    def _reuse_init(self) -> None:
        self._offsets = Offsets()
        self._grids: dict[int, tuple[int, int]] = {}  # identity id -> (rows, columns) of images held since
        self._starting = False  # between `begin` leaving the held prefix and its first load
        self._begin_error: str | None = None  # why `begin` gave up, raised by the next `feed`
        self.realigns = 0  # ranges of keys rotated by loads, and the loads that rotated any
        self.realigned_loads = 0

    # ---- the copies ----

    def begin(self, tokens: Sequence[int]) -> int:
        prompt = [int(t) for t in tokens]
        self._begin_error = None
        held = len(self.tokens)
        if 0 < held < len(prompt) and common_prefix(self.tokens, prompt) == held:
            return int(super().begin(prompt))  # type: ignore[misc]
        try:
            self._leave()
            why = self._cannot_reuse(prompt)
        except Exception as e:  # a bookkeeping error: start over rather than stop the engine
            why = f"{type(e).__name__}: {e}"
        if why is not None:
            log.info("%s: starts over (%s)", self._who(), why)
            self.forget()
        try:
            return int(super().begin(prompt))  # type: ignore[misc]
        except Exception as e:  # a rotation of `_load` failed: the request fails at its first `feed`
            log.exception("%s: the prompt could not be resumed", self._who())
            self.forget()
            self._begin_error = f"{type(e).__name__}: {e}"
            return 0
        finally:
            self._starting = False

    def forget(self) -> None:
        super().forget()  # type: ignore[misc]
        self._offsets.clear()
        self._grids.clear()
        self._starting = False

    def feed(self, tokens: Sequence[int], following: int | None = None) -> np.ndarray:
        if self._begin_error is not None:
            error, self._begin_error = self._begin_error, None
            raise RuntimeError(f"the prompt could not be resumed: {error}")
        out: np.ndarray = super().feed(tokens, following)  # type: ignore[misc]
        return out

    def _load(self, checkpoint: Checkpoint) -> None:
        """Put the state at a checkpoint of the current prompt, its keys rotated to the frame of the prompt's images
        before it (module docstring). Replaces `VisionRunner._load`, which refuses a state that holds an image."""
        prompt = self._prompt
        assert prompt is not None
        pos = checkpoint.pos
        if not self._starting:  # a jump: what this prompt ran so far is the held prefix
            self._leave()
        self._starting = False
        frame = v_frame.Frame()
        for first, _, ident in spans(prompt[:pos], IDENTITY_BASE):
            grid = self._grid(ident)
            if grid is None:  # `begin` checks every grid first
                raise RuntimeError(f"the grid of image id {ident} is not known")
            frame.join(v_frame.Placed(ident, first, grid[0], grid[1]))
        before = len(frame.images)
        try:
            rotated = self._align(pos, frame.total)
        except BaseException:
            self.forget()  # keys rotated part of the way: nothing of this state can be reused
            raise
        self.frame.clear()
        for p in frame.images:
            self.frame.join(p)
        if rotated:
            log.info("%s: resumed at %d with %d image(s) held, keys rotated in %d range(s)", self._who(), pos,
                     before, rotated)  # fmt: skip
        # `VisionRunner._load`, without its refusal
        self._settle()  # type: ignore[attr-defined]
        history = self._model_ids(prompt[:pos])  # type: ignore[attr-defined]
        self.session.load_state(checkpoint.slot, pos, history)
        self.tokens = prompt[:pos]
        self._last_checkpoint = pos

    # ---- offsets ----

    def _leave(self) -> None:
        """The state leaves the held prefix: record its offset, and the grids of the images it holds."""
        held = len(self.tokens)
        if held:
            self._offsets.record(0, held, self.frame.total)
        for p in self.frame.images:
            self._grids[p.identity] = (p.rows, p.cols)
        self.frame.clear()  # the next load lists the images before its checkpoint; none if the state starts over
        self._starting = True

    def _align(self, end: int, target: int) -> int:
        """Rotate the keys at 0 .. end - 1 to `target`, range by range; returns the ranges rotated."""
        rotated = 0
        for lo, hi, offset in self._offsets.pieces(0, end):
            if offset is None:  # `begin` checks every record first
                raise RuntimeError(f"no record of the keys at {lo} .. {hi - 1}")
            if offset != target:
                self._rotate(lo, hi, target - offset)
                rotated += 1
        self._offsets.record(0, end, target)
        self.realigns += rotated
        self.realigned_loads += int(rotated > 0)
        return rotated

    def _rotate(self, lo: int, hi: int, d: int) -> None:
        if not self._can_rotate(hi):
            raise RuntimeError(f"a rotation of the keys up to {hi} would reach positions the session has not backed")
        self.vision.rotate(lo, hi, d)

    def _can_rotate(self, end: int) -> bool:
        """Whether the tiles a rotation of the keys before `end` touches are backed (a session's pool backs positions
        on demand; a kernel that touches an unbacked one faults the GPU that drives the display)."""
        pool = getattr(getattr(self, "contexts", None), "pool", None)
        if pool is None or end <= 0:
            return True
        tile = int(self.vision.tile)
        return bool(pool.backed(self.index) >= -(-end // tile) * tile)  # type: ignore[attr-defined]

    def _grid(self, ident: int) -> tuple[int, int] | None:
        picture = self._pictures.get(ident) or (self.registry.picture(ident) if self.registry is not None else None)
        if picture is not None:
            rows, cols = picture.grid
            return int(rows), int(cols)
        return self._grids.get(ident)

    def _cannot_reuse(self, prompt: list[int]) -> str | None:
        """Why the prompt must start over rather than load what the base runner's plan would (module docstring);
        None when every load can be made. Changes nothing but the record of what the caches hold (`_settle`)."""
        self._settle()  # type: ignore[attr-defined]
        n = len(prompt)
        ids = np.asarray(prompt, dtype=np.int64)
        found = sorted(c.pos for c in self.checkpoints.matching(ids, n - 1))
        start, jumps, _ = plan(self._owned.valid(ids), found)
        loads = ([(0, start)] if start else []) + list(jumps)
        if not loads:
            return None
        images = spans(prompt, IDENTITY_BASE)
        try:
            stretches = v_frame.stretches(images, n)
        except ValueError:  # the prompt fails at its first `feed` with this error
            stretches = []
        for at, pos in loads:
            if not self._offsets.covers(at, pos):
                return f"no record of the keys' offset at {at} .. {pos - 1}"
            if at and any(s.images_end < at < s.end for s in stretches):
                return f"a jump at {at}, in the tokens a stretch runs past its last image"
            for first, _, ident in images:
                if first < pos and self._grid(ident) is None:
                    return f"the grid of the image at {first} is not known"
            if not self._can_rotate(pos):
                return f"the keys up to {pos} would be rotated beyond the positions backed"
        return None

    def _who(self) -> str:
        index = getattr(self, "index", None)
        return "runner" if index is None else f"session {index}"
