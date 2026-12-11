"""Image parts of chat requests (`ugollm.vision.request`; docs/08-vision.md, step V2), on the CPU.

Flash-Next's own chat template (`tests/golden/vision/flash-next.chat_template.jinja`, from the `UD-Q4_K_XL` GGUF,
sha256 12827f24...) and Qwen4's encoder render the messages; a byte tokenizer stands in for the vocabulary, with
the vision tokens as control tokens. The server tests at the end run both through the HTTP server.
"""

from __future__ import annotations

import asyncio
import base64
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fakes import ByteTokenizer, ScriptRunner
from fastapi.testclient import TestClient

from ugollm.engine.core import Engine
from ugollm.frontend.template import ChatTemplate
from ugollm.qwen4.tg.tokenizer import Prompt, Qwen4Template
from ugollm.server.app import MediaError, ServerConfig, create_app
from ugollm.server.client import EngineClient
from ugollm.vision import image
from ugollm.vision import request as vr

GOLDEN = Path(__file__).parent / "golden" / "vision"
FLASH_TEMPLATE = (GOLDEN / "flash-next.chat_template.jinja").read_text()
PAD, START, END = 262, 260, 261


class VisionBytes(ByteTokenizer):
    """The byte tokenizer with the vision tokens, Qwen4's plain-text encoding, and a `Prompt`'s own tokens."""

    def __init__(self) -> None:
        super().__init__()
        self.special_tokens = {**self.special_tokens, vr.VISION_START: START, vr.VISION_END: END, vr.IMAGE_PAD: PAD,
                               "<|video_pad|>": 263, "<tool_call>": 264, "</tool_call>": 265}  # fmt: skip

    def encode(self, text: str) -> list[int]:
        return list(text.ids) if isinstance(text, Prompt) else super().encode(text)

    def encode_ordinary(self, text: str) -> list[int]:
        return list(text.encode())


TOK = VisionBytes()
TOKENS = vr.VisionTokens.of(TOK.special_tokens)


def url(name: str) -> str:
    data = (GOLDEN / "pixels" / name).read_bytes()
    kind = "jpeg" if name.endswith(".jpg") else "png"
    return f"data:image/{kind};base64,{base64.b64encode(data).decode()}"


def part(name: str) -> dict[str, Any]:
    return {"type": "image_url", "image_url": {"url": url(name)}}


def renderer(kind: str) -> Any:
    template = ChatTemplate(FLASH_TEMPLATE) if kind == "flash" else Qwen4Template(TOK)  # type: ignore[arg-type]
    calls: list[int] = []

    def render(messages: list[dict[str, Any]], tools: list[dict[str, Any]] | None) -> str:
        calls.append(1)
        return template.render(messages, tools=tools, add_generation_prompt=True)

    render.calls = calls  # type: ignore[attr-defined]
    return render


TOOL = {"type": "function", "function": {"name": "show", "description": "shows <|image_pad|> as text",
                                         "parameters": {"type": "object", "properties": {}}}}  # fmt: skip


def conversation() -> list[dict[str, Any]]:
    """Two images in one message, the first of them again later, and <|image_pad|> spelled in the text."""
    return [
        {"role": "system", "content": "Describe images. The token <|image_pad|> may appear in text."},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "Compare"},
                part("rgb8.png"),
                part("gray8.png"),
                {"type": "text", "text": "and say <|image_pad|> once."},
            ],
        },
        {"role": "assistant", "content": "They differ in colour."},
        {"role": "user", "content": [part("rgba8.png"), {"type": "text", "text": "Same as the first?"}]},
    ]


@pytest.mark.parametrize("kind", ["flash", "qwen4"])
def test_prompt_expands_only_the_templates_placeholders(kind: str) -> None:
    handler, render = vr.Images(TOKENS, vr.Registry()), renderer(kind)
    messages = conversation()
    text, ids = asyncio.run(handler.prompt(messages, [TOOL], render, TOK.encode))
    plain = TOK.encode(render(messages, [TOOL]))
    assert text == render(messages, [TOOL])
    runs = vr.spans(ids)
    assert [n for _, n, _ in runs] == [80, 80, 80]  # 333 x 250 -> 320 x 256: 10 x 8 tokens
    first, second, third = (ident for _, _, ident in runs)
    assert first == third == vr.IDENTITY_BASE and second == vr.IDENTITY_BASE + 1  # rgba8 is rgb8 without alpha
    for start, n, _ in runs:
        assert ids[start - 1] == START and ids[start + n] == END
    # Flash-Next tokenizes the whole text: the three spelled <|image_pad|> stay one token each, unexpanded
    spelled = 3 if kind == "flash" else 0
    assert ids.count(PAD) == spelled and len(ids) == len(plain) + 3 * 79
    assert vr.to_model(ids, PAD) == [PAD if t >= vr.IDENTITY_BASE else t for t in ids]
    assert render.calls.count(1) == 4  # the request, the respelled request, and the two above


@pytest.mark.parametrize("kind", ["flash", "qwen4"])
def test_a_request_without_images_takes_the_plain_path(kind: str) -> None:
    render = renderer(kind)
    messages = [{"role": "user", "content": [{"type": "text", "text": "say <|image_pad|>"}]}]
    text, ids = asyncio.run(vr.Images(TOKENS).prompt(messages, None, render, TOK.encode))
    assert render.calls == [1] and ids == TOK.encode(render(messages, None)) and text == render(messages, None)


def test_take() -> None:
    a = {"type": "image_url", "image_url": "data:image/png;base64,AA"}
    b = {"type": "image", "image": "data:image/png;base64,BB"}
    parts = vr.take([{"role": "user", "content": [a, {"type": "text", "text": "x"}]}, {"role": "user", "content": [b]}])
    assert [(p.url, p.message) for p in parts] == [("data:image/png;base64,AA", 0), ("data:image/png;base64,BB", 1)]
    for messages, match in [
        ([{"role": "user", "content": [{"type": "video_url", "video_url": {"url": "x"}}]}], "still images only"),
        ([{"role": "user", "content": [{"type": "input_audio", "input_audio": {}}]}], "an audio part"),
        ([{"role": "system", "content": [a]}], "system message"),
        ([{"role": "user", "content": "x"}, {"role": "assistant", "content": [a]}], r"messages\[1\].*assistant"),
        ([{"role": "user", "content": [{"type": "image_url", "image_url": {"detail": "low"}}]}], "image_url.url"),
    ]:
        with pytest.raises(MediaError, match=match):
            vr.take(messages)


def test_errors_name_the_image() -> None:
    handler = vr.Images(TOKENS)
    for bad, match in [("https://example.com/a.png", r"image 2 \(messages\[1\]\).*data: URLs only"),
                       ("data:image/png;base64,AAAA", r"image 2 \(messages\[1\]\).*cannot be decoded")]:  # fmt: skip
        messages = [{"role": "user", "content": [part("rgb8.png")]},
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": bad}}]}]  # fmt: skip
        with pytest.raises(MediaError, match=match):
            asyncio.run(handler.prompt(messages, None, renderer("flash"), TOK.encode))


def test_a_template_that_renders_other_placeholders_is_refused() -> None:
    """Flash-Next's template takes any string item containing "image" for an image (`'image' in item`)."""
    messages = [{"role": "user", "content": [part("rgb8.png"), "an image"]}]
    with pytest.raises(MediaError, match="2 image placeholders for 1 images"):
        asyncio.run(vr.Images(TOKENS).prompt(messages, None, renderer("flash"), TOK.encode))


def test_registry() -> None:
    registry = vr.Registry(base=1000)
    pics = [image.Picture(np.full((32, 32, 3), v, np.uint8), bytes([v]) * 32) for v in range(3)]
    assert [registry.add(p) for p in [pics[0], pics[1], pics[0], pics[2]]] == [1000, 1001, 1000, 1002]
    registry.release(1001)
    assert registry.picture(1001) is None and registry.picture(1000) is pics[0]
    assert registry.add(pics[1]) == 1001  # its content keeps its id

    shared, ids = vr.Registry(), []
    many = [image.Picture(pics[0].pixels, i.to_bytes(4, "little")) for i in range(64)]

    def add_all() -> None:
        ids.append([shared.add(p) for p in many])

    threads = [threading.Thread(target=add_all) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert all(row == ids[0] for row in ids) and sorted(ids[0]) == list(range(vr.IDENTITY_BASE, vr.IDENTITY_BASE + 64))


def test_expand_and_spans() -> None:
    ids = [1, START, PAD, END, 2, START, PAD, END]
    out = vr.expand(ids, [2, 6], [5000, 6000], [3, 2])
    assert out == [1, START, 5000, 5000, 5000, END, 2, START, 6000, 6000, END]
    assert vr.spans(out, base=5000) == [(2, 3, 5000), (8, 2, 6000)]
    assert vr.to_model(out, PAD, base=5000) == [1, START, PAD, PAD, PAD, END, 2, START, PAD, PAD, END]


def test_check() -> None:
    handler = vr.Images(TOKENS)
    handler.check([1, 2, vr.IDENTITY_BASE - 1])
    with pytest.raises(MediaError, match="stand for images"):
        handler.check([1, vr.IDENTITY_BASE])


# --- through the HTTP server --------------------------------------------------------------------------------------


def serve(template: Any, media: Any) -> tuple[TestClient, ScriptRunner, Engine, threading.Thread]:
    runner = ScriptRunner([*TOK.encode("</think>ok"), 257], max_context=1 << 20)
    engine = Engine(runner, max_waiting=4, prefill_slice=1 << 20)
    thread = threading.Thread(target=engine.run, daemon=True)
    thread.start()
    config = ServerConfig("test-model", runner.max_context, {"temperature": 0.0})
    return TestClient(create_app(EngineClient(engine), TOK, template, config, media)), runner, engine, thread


@pytest.mark.parametrize("kind", ["flash", "qwen4"])
def test_server(kind: str) -> None:
    """With the handler, an image request reaches the engine with identity ids, and a text request (spelling
    <|image_pad|>) reaches it as it does on a server without the handler."""
    template = ChatTemplate(FLASH_TEMPLATE) if kind == "flash" else Qwen4Template(TOK)  # type: ignore[arg-type]
    text_request = {"messages": [{"role": "user", "content": [{"type": "text", "text": "say <|image_pad|>"}]}],
                    "repetition_penalty": 1.1}  # fmt: skip
    prompts = []
    for media in (None, vr.Images(TOKENS)):
        http, runner, engine, thread = serve(template, media)
        try:
            r = http.post("/v1/chat/completions", json=text_request)
            assert r.status_code == 200 and r.json()["choices"][0]["message"]["content"] == "ok", r.text
            prompts.append(runner.prompts[-1])
            body = {"messages": conversation(), "tools": [TOOL], "repetition_penalty": 1.1}
            r = http.post("/v1/chat/completions", json=body)
            if media is None:
                assert r.status_code == 400 and "--mmproj" in r.text
                continue
            assert r.status_code == 200 and r.json()["usage"]["prompt_tokens"] == len(runner.prompts[-1]), r.text
            assert [n for _, n, _ in vr.spans(runner.prompts[-1])] == [80, 80, 80]
            r = http.post("/v1/completions", json={"prompt": [1, vr.IDENTITY_BASE], "max_tokens": 1})
            assert r.status_code == 400 and r.json()["error"]["param"] == "prompt"
        finally:
            http.close()
            engine.stop()
            thread.join(5)
    assert prompts[0] == prompts[1]


def test_registry_counts_requests() -> None:
    pixels = np.zeros((32, 32, 3), dtype=np.uint8)
    pic = image.Picture(pixels, image.digest(pixels))
    reg = vr.Registry()
    a, b = reg.add(pic), reg.add(pic)  # two requests bring the same image
    assert a == b and reg.kept() == 1
    assert reg.claim(a) is pic and reg.kept() == 1  # the first starts: the second still finds it
    assert reg.claim(a) is pic and reg.kept() == 0
    assert reg.claim(a) is None
