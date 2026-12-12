"""`ugollm serve --mmproj` (docs/08-vision.md, step V3): what it refuses, and the one dispatch in `server/serve.py`
that hands it to `ugollm.vision.serve`."""

from __future__ import annotations

from typing import Any

import pytest


def test_mmproj_refusals(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse
    from pathlib import Path

    from ugollm import qwen4
    from ugollm.server import serve
    from ugollm.vision import serve as vision_serve

    parser = argparse.ArgumentParser()
    serve.add_parser(parser.add_subparsers())
    mmproj = tmp_path / "mmproj-BF16.gguf"
    mmproj.write_bytes(b"GGUF")

    def why(*extra: str, file: Path = mmproj) -> str | None:
        args = parser.parse_args(["serve", "model.gguf", "--mmproj", str(file), *extra])
        return vision_serve.refusal(args, Path("model.gguf"))

    monkeypatch.setattr(qwen4, "handles", lambda path: True)
    assert why() is None
    for extra, word in [
        (("--sessions", "2"), "one session"),
        (("--batch",), "one session"),
        (("--batch-verify",), "one session"),
        (("--draft-model", "drafter.gguf"), "--draft-model"),
        (("--yarn", "dynamic"), "--yarn"),
    ]:
        message = why(*extra)
        assert message is not None and word in message, (extra, message)
    missing = why(file=tmp_path / "none.gguf")
    assert missing is not None and "no such file" in missing
    monkeypatch.setattr(qwen4, "handles", lambda path: False)  # Flash-Next comes with V4
    other = why()
    assert other is not None and "Qwen4-35B-A3B" in other


def test_the_dispatch_takes_mmproj_first(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ugollm serve` hands a server with `--mmproj` on Qwen4-35B-A3B, one session, to `ugollm.vision.serve`'s main
    as `ugollm.vision_speed.serve` copies it (step V7), and one without it to the model's own code as before."""
    import argparse
    from pathlib import Path

    from ugollm import qwen4
    from ugollm.server import serve
    from ugollm.vision_speed import serve as vision_serve
    from ugollm.weights import resolve

    parser = argparse.ArgumentParser()
    serve.add_parser(parser.add_subparsers())
    seen: list[str] = []
    monkeypatch.setattr(resolve, "find_model", lambda name: Path(name))
    monkeypatch.setattr(vision_serve, "_one_qwen4", lambda args, path: seen.append("vision") or 0)
    monkeypatch.setattr(qwen4, "handles", lambda path: True)
    monkeypatch.setattr(qwen4, "run", lambda args, path: seen.append("qwen4") or 0)
    assert serve.main(parser.parse_args(["serve", "model.gguf", "--mmproj", "m.gguf"])) == 0
    assert serve.main(parser.parse_args(["serve", "model.gguf"])) == 0
    assert seen == ["vision", "qwen4"]
