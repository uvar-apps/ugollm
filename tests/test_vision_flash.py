"""Images on Qwen3.8-Flash-Next (docs/08-vision.md, step V4): what `ugollm.vision_flash.serve` refuses, the dispatch
that hands it a Flash-Next server with `--mmproj`, its runner's settings against those of a server without
`--mmproj`, and the runner's class: `VisionRunner`'s methods over `UpstreamRunner`'s own."""

from __future__ import annotations

import argparse
import ast
import inspect
import textwrap
from pathlib import Path
from typing import Any

import pytest


def _parser() -> argparse.ArgumentParser:
    from ugollm.server import serve

    parser = argparse.ArgumentParser()
    serve.add_parser(parser.add_subparsers())
    return parser


class _Header:
    def __init__(self, kv: dict[str, Any]) -> None:
        self.kv = kv


def _flash_files(monkeypatch: pytest.MonkeyPatch) -> None:
    """GGUF headers as Flash-Next's: the model's (width 2,560, native 262,144) and its MTP file's."""
    from ugollm.weights import gguf

    def read(path: Any, header_only: bool = False) -> _Header:
        kv: dict[str, Any] = {
            "general.architecture": "qwen4exp",
            "qwen4exp.context_length": 262_144,
            "qwen4exp.embedding_length": 2_560,
        }
        if "mtp" in Path(path).name:
            kv["qwen4exp.nextn_predict_layers"] = 1
        return _Header(kv)

    monkeypatch.setattr(gguf, "read", read)


def test_flash_mmproj_refusals(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from ugollm import qwen4
    from ugollm.server import serve
    from ugollm.vision_flash import serve as flash_serve

    parser = _parser()
    mmproj = tmp_path / "mmproj-BF16.gguf"
    mmproj.write_bytes(b"GGUF")

    def why(*extra: str, file: Path = mmproj) -> str | None:
        args = parser.parse_args(["serve", "model.gguf", "--mmproj", str(file), *extra])
        return flash_serve.refusal(args, Path("model.gguf"))

    monkeypatch.setattr(serve, "architecture", lambda path: "qwen4exp")
    monkeypatch.setattr(qwen4, "handles", lambda path: False)
    assert why() is None
    assert why("--mtp", "mtp.gguf", "--speculative", "4") is None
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
    monkeypatch.setattr(qwen4, "handles", lambda path: True)  # Qwen4-35B-A3B goes to ugollm.vision.serve
    qwen = why()
    assert qwen is not None and "Qwen3.8-Flash-Next" in qwen
    monkeypatch.setattr(qwen4, "handles", lambda path: False)
    monkeypatch.setattr(serve, "architecture", lambda path: "qwen35")
    other = why()
    assert other is not None and "Qwen4-35B-A3B and Qwen3.8-Flash-Next" in other


def test_the_dispatch_sends_flash_next_to_vision_flash(monkeypatch: pytest.MonkeyPatch) -> None:
    """With `--mmproj`, Qwen4-35B-A3B goes to `ugollm.vision.serve`'s main and any other model to
    `ugollm.vision_flash.serve`'s, as `ugollm.vision_reuse.serve` copies them (step V6); without it, a Flash-Next
    server takes the path it took before."""
    from ugollm import qwen4
    from ugollm.server import serve
    from ugollm.sessions import flash_serve
    from ugollm.vision_reuse import serve as vision_serve
    from ugollm.weights import resolve

    parser = _parser()
    seen: list[str] = []
    monkeypatch.setattr(resolve, "find_model", lambda name: Path(name))
    monkeypatch.setattr(vision_serve, "_one_qwen4", lambda args, path: seen.append("qwen4 vision") or 0)
    monkeypatch.setattr(vision_serve, "_one_flash", lambda args, path: seen.append("flash vision") or 0)
    monkeypatch.setattr(flash_serve, "main", lambda args, path: seen.append("flash sessions") or 0)
    monkeypatch.setattr(qwen4, "handles", lambda path: False)
    assert serve.main(parser.parse_args(["serve", "model.gguf", "--mmproj", "m.gguf"])) == 0
    assert serve.main(parser.parse_args(["serve", "model.gguf", "--sessions", "4"])) == 0
    monkeypatch.setattr(qwen4, "handles", lambda path: True)
    assert serve.main(parser.parse_args(["serve", "model.gguf", "--mmproj", "m.gguf"])) == 0
    assert seen == ["flash vision", "flash sessions", "qwen4 vision"]


class _Made(Exception):
    def __init__(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        super().__init__("made")
        self.made = (args, kwargs)


def _capture(*args: Any, **kwargs: Any) -> Any:
    raise _Made(args, kwargs)


@pytest.mark.parametrize(
    "extra",
    [
        (),
        ("--speculative", "3", "--copy", "0", "--extend", "1", "--ctx", "65536", "--chunk", "1024"),
        ("--mtp", "/models/mtp-other-shared-Q8_0.gguf", "--program-cache", "0", "--state-checkpoints", "2"),
    ],
)
def test_the_runner_is_made_as_without_mmproj(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, extra: tuple[str, ...]
) -> None:
    """`make_runner` gives the runner the arguments `ugollm.server.serve.main` gives `UpstreamRunner` for the same
    file and flags without `--mmproj`: the same session, so the same saved program set."""
    from ugollm import device
    from ugollm.runner import upstream
    from ugollm.server import serve
    from ugollm.vision_flash import runner as flash_runner
    from ugollm.vision_flash import serve as flash_serve
    from ugollm.weights import resolve

    assert flash_runner.FlashVisionRunner  # its modules imported before `UpstreamRunner` is replaced below
    _flash_files(monkeypatch)
    monkeypatch.setattr(resolve, "find_model", lambda name: Path(name))
    monkeypatch.setenv("JITBEAM", "2")  # as the servers set it; left as it is
    monkeypatch.setattr(device, "configure", lambda preference=None: "CPU")
    monkeypatch.setattr(serve, "find_mtp", lambda path: Path("/models/mtp-Flash-shared-Q8_0.gguf"))
    monkeypatch.setattr(upstream, "UpstreamRunner", _capture)
    parser = _parser()
    model = "/models/Flash-UD-Q4_K_XL-00001-of-00004.gguf"
    with pytest.raises(_Made) as plain:
        serve.main(parser.parse_args(["serve", model, *extra]))
    args = parser.parse_args(["serve", model, "--mmproj", str(tmp_path / "m.gguf"), *extra])
    with pytest.raises(_Made) as vision:
        flash_serve.make_runner(args, Path(model), cls=_capture)
    assert vision.value.made == plain.value.made
    kwargs = plain.value.made[1]
    if not extra:  # the production settings (ugollm.server.serve's ARCH_* tables)
        assert plain.value.made[0] == (Path(model), 262_144)
        assert (kwargs["chunk"], kwargs["speculative"], kwargs["copy"], kwargs["extend"]) == (2048, 4, 15, 3)
        assert kwargs["mtp_path"] == Path("/models/mtp-Flash-shared-Q8_0.gguf") and kwargs["yarn"] is None


def test_the_runner_takes_upstream_runner_s_own_methods() -> None:
    """`FlashVisionRunner` replaces every method `Qwen4Runner` defines with `UpstreamRunner`'s; the rest of its
    methods are `VisionRunner`'s, whose `super()` calls then reach `UpstreamRunner`'s."""
    from ugollm.qwen4.runner import Qwen4Runner
    from ugollm.runner.upstream import UpstreamRunner
    from ugollm.vision.runner import VisionRunner
    from ugollm.vision_flash.runner import FlashVisionRunner

    own = {name for name, value in vars(Qwen4Runner).items() if callable(value) or isinstance(value, property)}
    assert own == {"__init__", "warmup"}
    assert FlashVisionRunner.warmup is UpstreamRunner.warmup
    assert set(vars(FlashVisionRunner)) >= own
    for name, value in vars(VisionRunner).items():
        if callable(value) and name != "__init__" and name not in vars(FlashVisionRunner):
            assert getattr(FlashVisionRunner, name) is value, name


def _attributes(init: Any) -> list[str]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(init)))
    found = []
    for node in ast.walk(tree):
        targets = (
            node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        )
        for t in targets:
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == "self":
                found.append(t.attr)
    return sorted(found)


def test_the_runner_copies_vision_runner_s_attributes() -> None:
    """`FlashVisionRunner.__init__` sets the attributes `VisionRunner.__init__` sets, after `UpstreamRunner`'s."""
    from ugollm.vision.runner import VisionRunner
    from ugollm.vision_flash.runner import FlashVisionRunner

    assert _attributes(FlashVisionRunner.__init__) == _attributes(VisionRunner.__init__)
    assert len(_attributes(VisionRunner.__init__)) == 11
