"""Image parts of chat requests: taken from the messages, prepared, and written into the prompt as identity ids
(docs/08-vision.md, sections 9.1, 9.6 and 9.7). `Images` is the media handler `--mmproj` gives the server
(`ugollm.server.app.MediaHandler`, installed by `ugollm.vision.serve`).

- **Parts.** Images are taken from user messages only, as OpenAI's API has them: `image_url` parts, whose
  `image_url` is `{"url": ...}` or the URL itself, or `image` parts holding the URL. Each is a `data:` URL of a PNG
  or a JPEG (decision 4; `ugollm.vision.image`). A video or audio part is refused (decision 5), and so is an image
  in a system, assistant or tool message.
- **Placeholders.** Both templates render an image part as `<|vision_start|><|image_pad|><|vision_end|>`. On
  Flash-Next the whole rendered text is tokenized, so `<|image_pad|>` written in a message's text becomes that token
  too. It stays one token, as on a server without `--mmproj`, and only the template's own placeholders are
  expanded. To tell them apart, the request is rendered once more with that text respelled at the same length
  (`RESPELLED`): the template's placeholders sit at the same offsets in both renders, and only they remain in the
  second. Qwen4's encoder never makes the token from message text, but the same rule holds for it.
- **Identity ids.** Each placeholder becomes the image's n tokens (`Picture.tokens`), all one id: IDENTITY_BASE plus
  a serial that the registry gives the image's content (`Picture.digest`). The same pixels always get the same id;
  different pixels never share one, and a serial is never given twice. Prompt reuse matches token ids, so it reuses
  an image's state only for the same image. The ids are far above both vocabularies (248,320 tokens): the sampler's
  penalties skip them (`engine/sampling.py`), and the vision runner turns them back into `<|image_pad|>` before
  any of a model's code reads them (`to_model`, `ugollm.vision.runner`). Section 17 lists every place prompt ids reach.
- **A request without images** takes exactly the path it takes without `--mmproj`: one render, one encode.
"""

from __future__ import annotations

import asyncio
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from ugollm.server.app import MediaError, media_kind
from ugollm.vision import image

IMAGE_PAD, VISION_START, VISION_END = "<|image_pad|>", "<|vision_start|>", "<|vision_end|>"
RESPELLED = "<|image_pa_|>"  # IMAGE_PAD respelled at the same length; no special token, no JSON escape
IDENTITY_BASE = 1 << 24  # identity ids: far above both vocabularies, and within int32

Render = Callable[[list[dict[str, Any]], list[dict[str, Any]] | None], str]


@dataclass(frozen=True)
class VisionTokens:
    image_pad: int
    vision_start: int
    vision_end: int

    @classmethod
    def of(cls, special: Mapping[str, int]) -> VisionTokens:
        """From a tokenizer's special tokens (248056, 248053 and 248054 in both models' vocabularies)."""
        return cls(special[IMAGE_PAD], special[VISION_START], special[VISION_END])


class Registry:
    """Identity ids by image content, and the prepared pictures from the request that brings them until the runner
    takes them (`claim`).

    A picture is counted once for each request prompt it was added to and once less for each `claim`, and kept while
    the count is above zero: a request waiting in the queue still finds its pictures after an earlier request with
    the same image took them. A request that never starts (refused by a full queue, cancelled or timed out while
    waiting) leaves its count behind, and with it the picture's pixels (an open item, docs/08-vision.md, 18)."""

    def __init__(self, base: int = IDENTITY_BASE) -> None:
        self.base = base
        self._lock = threading.Lock()
        self._ids: dict[bytes, int] = {}
        self._pictures: dict[int, image.Picture] = {}
        self._counts: dict[int, int] = {}

    def add(self, picture: image.Picture) -> int:
        """The picture's identity id, given on its content's first sight; keeps the picture for the runner."""
        with self._lock:
            ident = self._ids.get(picture.digest)
            if ident is None:
                ident = self._ids[picture.digest] = self.base + len(self._ids)
            self._pictures[ident] = picture
            self._counts[ident] = self._counts.get(ident, 0) + 1
            return ident

    def picture(self, ident: int) -> image.Picture | None:
        with self._lock:
            return self._pictures.get(ident)

    def claim(self, ident: int) -> image.Picture | None:
        """The picture of `ident` for a request that starts, counted off; None when none is kept."""
        with self._lock:
            picture = self._pictures.get(ident)
            left = self._counts.get(ident, 0) - 1
            if left > 0:
                self._counts[ident] = left
            else:
                self._counts.pop(ident, None)
                self._pictures.pop(ident, None)
            return picture

    def kept(self) -> int:
        """Pictures kept."""
        with self._lock:
            return len(self._pictures)

    def release(self, ident: int) -> None:
        """Drops a picture's pixels whatever its count; its content keeps its id."""
        with self._lock:
            self._pictures.pop(ident, None)
            self._counts.pop(ident, None)


@dataclass(frozen=True)
class Part:
    url: str
    message: int  # index in the request's messages


def take(messages: Sequence[Mapping[str, Any]]) -> list[Part]:
    """The request's image parts in order; MediaError for media this server does not take, or misplaced."""
    found = []
    for i, message in enumerate(messages):
        content = message.get("content")
        for part in content if isinstance(content, list) else ():
            kind = media_kind(part)
            if kind in ("video", "audio"):
                article = "an" if kind == "audio" else "a"
                raise MediaError(f"messages[{i}] holds {article} {kind} part: this server takes still images only")
            if kind != "image":
                continue
            role = message.get("role")
            if role != "user":
                raise MediaError(f"messages[{i}] holds an image in a {role} message: images are taken in user "
                                 "messages only")  # fmt: skip
            value = part.get("image_url", part.get("image"))
            if isinstance(value, dict):
                value = value.get("url")
            if not isinstance(value, str):
                raise MediaError(f"messages[{i}]: an image part needs its data: URL in image_url.url")
            found.append(Part(value, i))
    return found


def prepare(parts: Sequence[Part], min_tokens: int, max_tokens: int) -> list[image.Picture]:
    """Each part decoded and resized (CPU work: run it off the event loop)."""
    pictures = []
    for k, part in enumerate(parts):
        try:
            pictures.append(image.prepare(image.from_data_url(part.url), min_tokens, max_tokens))
        except image.ImageError as e:
            raise MediaError(f"image {k + 1} (messages[{part.message}]): {e}") from e
    return pictures


def _respell(value: Any) -> Any:
    if isinstance(value, str):
        return value.replace(IMAGE_PAD, RESPELLED)
    if isinstance(value, list):
        return [_respell(v) for v in value]
    if isinstance(value, dict):
        return {_respell(k): _respell(v) for k, v in value.items()}
    return value


def _offsets(text: str, word: str) -> list[int]:
    out, at = [], text.find(word)
    while at >= 0:
        out.append(at)
        at = text.find(word, at + len(word))
    return out


def placeholders(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    render: Render,
    text: str,
    ids: Sequence[int],
    count: int,
    tokens: VisionTokens,
) -> list[int]:
    """The indices in `ids` of the template's own image placeholders, `count` of them, in order (module docstring)."""
    pads = [i for i, t in enumerate(ids) if t == tokens.image_pad]
    spelled = _offsets(text, IMAGE_PAD)
    if len(spelled) == count and len(pads) == count:
        found = pads  # no <|image_pad|> in the request's own text
    else:
        second = render(_respell(messages), _respell(tools))
        own = set(_offsets(second, IMAGE_PAD))
        if len(second) != len(text) or len(own) != count:
            raise MediaError(f"the chat template rendered {len(own)} image placeholders for {count} images")
        if len(pads) == len(spelled):  # every spelled <|image_pad|> became the token (Flash-Next)
            found = [p for p, at in zip(pads, spelled, strict=True) if at in own]
        elif len(pads) == count:  # the request's own text stayed text (Qwen4's encoder)
            found = pads
        else:
            raise MediaError("the prompt's image placeholders cannot be matched with its images")
    for p in found:
        if not (0 < p < len(ids) - 1 and ids[p - 1] == tokens.vision_start and ids[p + 1] == tokens.vision_end):
            raise MediaError("an image placeholder of the chat template is not between its vision tokens")
    return found


def expand(ids: Sequence[int], at: Sequence[int], idents: Sequence[int], counts: Sequence[int]) -> list[int]:
    """`ids` with the placeholder at each index of `at` replaced by `counts[k]` copies of `idents[k]`."""
    out: list[int] = []
    last = 0
    for p, ident, n in zip(at, idents, counts, strict=True):
        out += ids[last:p]
        out += [ident] * n
        last = p + 1
    return out + list(ids[last:])


def to_model(ids: Sequence[int], image_pad: int, base: int = IDENTITY_BASE) -> list[int]:
    """The ids a model reads: identity ids back to `<|image_pad|>`, the id llama.cpp has at image positions."""
    return [image_pad if t >= base else t for t in ids]


def spans(ids: Sequence[int], base: int = IDENTITY_BASE) -> list[tuple[int, int, int]]:
    """(first index, length, identity id) of each run of one identity id."""
    out: list[tuple[int, int, int]] = []
    for i, t in enumerate(ids):
        if t < base:
            continue
        if out and out[-1][2] == t and out[-1][0] + out[-1][1] == i:
            out[-1] = (out[-1][0], out[-1][1] + 1, t)
        else:
            out.append((i, 1, t))
    return out


class Images:
    """The media handler of a server started with `--mmproj` (`ugollm.server.app.MediaHandler`)."""

    def __init__(
        self,
        tokens: VisionTokens,
        registry: Registry | None = None,
        min_tokens: int = image.MIN_TOKENS,
        max_tokens: int = image.MAX_TOKENS,
    ) -> None:
        self.tokens, self.registry = tokens, registry or Registry()
        self.min_tokens, self.max_tokens = min_tokens, max_tokens

    async def prompt(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None,
        render: Render,
        encode: Callable[[str], list[int]],
    ) -> tuple[str, list[int]]:
        parts = take(messages)
        if not parts:
            text = render(messages, tools)
            return text, encode(text)
        pictures = await asyncio.to_thread(prepare, parts, self.min_tokens, self.max_tokens)
        text = render(messages, tools)
        ids = encode(text)
        at = placeholders(messages, tools, render, text, ids, len(pictures), self.tokens)
        idents = [self.registry.add(p) for p in pictures]
        return text, expand(ids, at, idents, [p.tokens for p in pictures])

    def check(self, prompt: list[int]) -> None:
        if any(t >= self.registry.base for t in prompt):
            raise MediaError(f"token ids from {self.registry.base} up stand for images and cannot be sent")
