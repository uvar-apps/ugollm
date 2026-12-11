"""Qwen4-35B-A3B's runner with images (docs/08-vision.md, sections 9.1, 9.5 and 9.6): `ugollm.qwen4.runner.Qwen4Runner`
with the methods that hand prompt tokens to the session copied here, so that identity ids never reach it.

Prompts arrive with each image as its identity id repeated over its tokens (`ugollm.vision.request`). The runner
keeps those ids wherever ids are compared (the held tokens, `begin`'s prefix, the checkpoints) and turns them into
`<|image_pad|>`, 248056, the id llama.cpp has at image positions, in every call into the session: the tokens of a
call, the token after it, a checkpoint's history.

The copies, each the method of `UpstreamRunner` with that change:

  begin        a prompt that does not extend what the state holds, while the state holds an image, starts over: the
               keys before an image are cached rotated (`ugollm.vision.frame`), and resuming at a shorter prefix
               would need them rotated back (V6). It also takes the prompt's pictures from the registry
  forget       also forgets the images held
  _load        a checkpoint's history as the model reads it
  _run_prompt  text calls' tokens as the model reads them; an identity id there is an error
  _advance     the prompt in the calls `ugollm.vision.frame.next_call` gives: text through the session's own
               programs, a stretch of image tokens through the image program (`_image_call`)
  feed         generated tokens as the model reads them

Anything that fails in an image call puts the table's rows back and forgets the state, which then holds rotated
keys that nothing would know of.
"""

from __future__ import annotations

import functools
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from ugollm.qwen4.runner import Qwen4Runner
from ugollm.runner.checkpoints import Checkpoint, common_prefix
from ugollm.runner.upstream import TRACE_KEEP
from ugollm.vision import frame as v_frame
from ugollm.vision import image as v_image
from ugollm.vision.request import IDENTITY_BASE, Registry, spans


class VisionRunner(Qwen4Runner):
    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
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

    def attach(self, mmproj: str | Path, directory: Path | None, image_pad: int) -> Any:
        """Make the vision parts (`ugollm.vision.model.VisionModel`), after the warm-up: they load or build their own
        program set beside the session's."""
        from ugollm.vision.model import VisionModel

        self.vision = VisionModel(self.session, mmproj, directory)
        self.image_pad = int(image_pad)
        return self.vision

    # ---- ids ----

    def _model_ids(self, ids: Sequence[int]) -> list[int]:
        """`ids` as the model reads them: identity ids back to `<|image_pad|>`."""
        return [self.image_pad if t >= IDENTITY_BASE else int(t) for t in ids]

    def _text_ids(self, ids: Sequence[int]) -> list[int]:
        """`ids` of a call of the text programs: an identity id there would embed `<|image_pad|>` in place of the
        image, so it is an error."""
        out = [int(t) for t in ids]
        if any(t >= IDENTITY_BASE for t in out):
            raise RuntimeError("an image token reached a text call")
        return out

    # ---- the copies ----

    def begin(self, tokens: Sequence[int]) -> int:
        prompt = [int(t) for t in tokens]
        self._take_pictures(prompt)
        held, n = len(self.tokens), len(prompt)
        extends = 0 < held < n and common_prefix(self.tokens, prompt) == held
        if self.frame.images and not extends:
            self.forget()  # module docstring
        return super().begin(prompt)

    def forget(self) -> None:
        super().forget()
        self.frame.clear()

    def _load(self, checkpoint: Checkpoint) -> None:
        assert self._prompt is not None
        if self.frame.images:  # a checkpoint lies before every image (`begin`); here the state holds one
            raise RuntimeError("a checkpoint was to be loaded over a state that holds an image")
        self._settle()
        history = self._model_ids(self._prompt[: checkpoint.pos])
        self.session.load_state(checkpoint.slot, checkpoint.pos, history)
        self.tokens = self._prompt[: checkpoint.pos]
        self._last_checkpoint = checkpoint.pos

    def _run_prompt(self, ids: list[int], following: int | None, final: bool) -> np.ndarray:
        model_ids = self._text_ids(ids)
        after = None if following is None else self._model_ids([following])[0]
        last = bool(self.checkpoints.slots) and final
        if len(ids) == 1:
            if last:
                self._checkpoint(prompt=True)
            logits = self.session.step(model_ids)
        else:
            hook = functools.partial(self._checkpoint, True) if last else None
            logits = self.session.prefill(
                model_ids, wait_each=False, following=after, before_last=hook, ends=final, inside_last=hook
            )
            self._written_end = max(self._written_end, self.session.padded_end)
        self._extend(ids)
        if len(self.session.trace) > 2 * TRACE_KEEP:
            del self.session.trace[:-TRACE_KEEP]
        return np.asarray(logits[0])

    def _advance(self, target: int) -> np.ndarray:
        prompt, n = self._prompt, self._prompt_end
        assert prompt is not None
        if self._stretch_error is not None and self._spans:
            raise ValueError(self._stretch_error)
        logits = None
        while len(self.tokens) < target:
            here = len(self.tokens)
            if self._jumps and self._jumps[0][0] == here:
                self._load(self._jumps.pop(0)[1])
                continue
            stop = min(target, self._jumps[0][0]) if self._jumps else target
            kind, end = v_frame.next_call(here, stop, self._stretches, self.chunk)
            if kind == "text":
                logits = self._run_prompt(prompt[here:end], prompt[end] if end < n else None, end == n)
            else:
                try:
                    logits = self._image_call(here, end)
                except BaseException:
                    self.forget()  # rotated keys, or rows half written: nothing of this state can be reused
                    raise
        return logits if logits is not None else np.empty(0, dtype=np.float32)

    def feed(self, tokens: Sequence[int], following: int | None = None) -> np.ndarray:
        ids = [int(t) for t in tokens]
        if not ids:
            raise ValueError("feed needs at least one token")
        prompt, fed = self._prompt, self._fed
        if prompt is not None and fed < self._prompt_end and prompt[fed : fed + len(ids)] == ids:
            self._fed = fed + len(ids)
            return self._advance(self._fed)
        self._jumps, self._fed = [], self._prompt_end
        model_ids = self._text_ids(ids)
        if len(ids) == 1:
            logits = self.session.step(model_ids)
        else:
            after = None if following is None else self._model_ids([following])[0]
            logits = self.session.prefill(model_ids, wait_each=False, following=after)
        self._extend(ids)
        self._after_decode()
        return np.asarray(logits[0])

    # ---- images ----

    def _take_pictures(self, prompt: list[int]) -> None:
        """The prompt's images and their pictures, taken from the registry; the previous prompt's that this one does
        not hold are dropped. Raises nothing (`begin` runs outside the engine's error handling): what is wrong is
        kept for `feed` to raise."""
        self._stretch_error = None
        self._spans = spans(prompt, IDENTITY_BASE)
        idents = {ident for _, _, ident in self._spans}
        for _, _, ident in self._spans:  # each occurrence was counted by the media handler
            picture = self.registry.claim(ident)
            if picture is not None:
                self._pictures[ident] = picture
        for ident in list(self._pictures):
            if ident not in idents:
                del self._pictures[ident]
                self._embeddings.pop(ident, None)
        try:
            self._stretches = v_frame.stretches(self._spans, len(prompt))
            for first, count, ident in self._spans:
                picture = self._pictures.get(ident)
                if picture is not None and picture.tokens != count:
                    raise ValueError(f"an image of {picture.tokens} tokens stands in {count} places at {first}")
        except ValueError as e:
            self._stretches, self._stretch_error = [], str(e)

    def _image_of(self, ident: int) -> v_image.Picture:
        picture = self._pictures.get(ident)
        if picture is None:
            raise RuntimeError(f"the picture of image id {ident} is no longer kept; send the image again")
        return picture

    def _embedding(self, ident: int) -> np.ndarray:
        found = self._embeddings.get(ident)
        if found is None:
            start = time.perf_counter()
            found = self._embeddings[ident] = self.vision.encode(self._image_of(ident))
            self.encodes += 1
            self.encode_seconds += time.perf_counter() - start
        return found

    def _image_call(self, a: int, b: int) -> np.ndarray:
        """Slots a .. b - 1 of the prompt through the image program: the images whose first token is among them
        join the frame and the keys cached before `a` are rotated by their savings; the call reads rotary rows
        written for its slots and for the earlier slots of the indexer block it starts in, put back after it."""
        prompt, vision = self._prompt, self.vision
        assert prompt is not None and vision is not None
        if len(self.tokens) != a or self.session.pos != a:
            raise RuntimeError(f"an image call at {a}, the state holds {len(self.tokens)} tokens")
        mask = np.zeros(b - a, dtype=bool)
        rows = np.zeros((b - a, vision.settings.out), dtype=np.float32)
        joining = []
        for first, count, ident in self._spans:
            lo, hi = max(a, first), min(b, first + count)
            if lo >= hi:
                continue
            emb = self._embedding(ident)  # before anything changes: an image that cannot be encoded fails here
            rows[lo - a : hi - a] = emb[lo - first : hi - first]
            mask[lo - a : hi - a] = True
            if self.frame.holds(ident, first):
                continue
            if first < a:  # its first token was written by an earlier call, which listed it
                raise RuntimeError(f"an image at slot {first} is held but not listed")
            gh, gw = self._image_of(ident).grid
            joining.append(v_frame.Placed(ident, first, gh, gw))
        saving = sum(self.frame.join(p) for p in joining)
        vision.rotate(0, a, saving)  # the keys cached before the call, once per image
        lo = a // v_frame.BLOCK * v_frame.BLOCK
        own = vision.read_rows(lo, b)
        vision.write_rows(lo, vision.frame_rows(self.frame.positions(lo, b)))
        try:
            model = np.asarray(self._model_ids(prompt[a:b]), dtype=np.int32)
            after = np.append(model[1:], np.int32(self._model_ids([prompt[b]])[0] if b < len(prompt) else 0))
            logits = vision.prefill(model, after, rows, mask)
        finally:
            vision.write_rows(lo, own)
        self._extend(prompt[a:b])
        return np.asarray(logits[0])
