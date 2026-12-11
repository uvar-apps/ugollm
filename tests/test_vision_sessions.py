"""Images with sessions (docs/08-vision.md, step V5): what `ugollm.vision_sessions.serve` refuses, the dispatch that
hands it a server with `--mmproj` and sessions, its runners and sessions made as the production servers make them,
the runners' classes and attributes, and what the runners and engines add: the vision programs' copies per session,
the rotation's tiles, the prompt's embeddings dropped once fed, the encoder's memory found before the call that
encodes, and the pictures of a request that never starts counted off."""

from __future__ import annotations

import argparse
import ast
import gc
import inspect
import queue
import textwrap
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fakes import SpecCountingRunner

from ugollm.engine.core import EngineRequest, Event, FinishEvent
from ugollm.engine.sampling import Sampler, SamplingParams
from ugollm.sessions import Pool
from ugollm.sessions.engine import _Running

GREEDY = SamplingParams(temperature=0)


def _parser() -> argparse.ArgumentParser:
    from ugollm.server import serve

    parser = argparse.ArgumentParser()
    serve.add_parser(parser.add_subparsers())
    return parser


class _Header:
    def __init__(self, kv: dict[str, Any]) -> None:
        self.kv = kv


def _files(monkeypatch: pytest.MonkeyPatch, width: int) -> None:
    """GGUF headers as Qwen4-35B-A3B's (width 2,048, native 1,048,576; MTP block inside) or Flash-Next's (width 2,560,
    native 262,144; its MTP block in a file of its own)."""
    from ugollm.weights import gguf

    native = 1_048_576 if width == 2048 else 262_144

    def read(path: Any, header_only: bool = False) -> _Header:
        kv: dict[str, Any] = {
            "general.architecture": "qwen4exp",
            "qwen4exp.context_length": native,
            "qwen4exp.embedding_length": width,
        }
        if "mtp" in Path(path).name:
            kv["qwen4exp.nextn_predict_layers"] = 1
        return _Header(kv)

    monkeypatch.setattr(gguf, "read", read)


def test_mmproj_with_sessions_refusals(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from ugollm.server import serve
    from ugollm.vision_sessions import serve as vs_serve

    parser = _parser()
    mmproj = tmp_path / "mmproj-BF16.gguf"
    mmproj.write_bytes(b"GGUF")

    def why(*extra: str, file: Path = mmproj) -> str | None:
        args = parser.parse_args(["serve", "model.gguf", "--mmproj", str(file), *extra])
        return vs_serve.refusal(args, Path("model.gguf"))

    monkeypatch.setattr(serve, "architecture", lambda path: "qwen4exp")
    assert why("--sessions", "4", "--batch-verify") is None
    assert why("--sessions", "8", "--batch-verify", "--draft-temperature", "1") is None
    for extra, word in [
        (("--sessions", "4"), "--batch-verify"),
        (("--sessions", "4", "--batch"), "--batch"),
        (("--sessions", "4", "--batch-verify", "--draft-model", "d.gguf"), "--draft-model"),
        (("--sessions", "4", "--batch-verify", "--yarn", "dynamic"), "--yarn"),
    ]:
        message = why(*extra)
        assert message is not None and word in message, (extra, message)
    missing = why("--sessions", "4", "--batch-verify", file=tmp_path / "none.gguf")
    assert missing is not None and "no such file" in missing
    monkeypatch.setattr(serve, "architecture", lambda path: "qwen35")
    other = why("--sessions", "4", "--batch-verify")
    assert other is not None and "Qwen4-35B-A3B and Qwen3.8-Flash-Next" in other


def test_the_dispatch_sends_mmproj_with_sessions_to_vision_sessions(monkeypatch: pytest.MonkeyPatch) -> None:
    """With `--mmproj` and `--sessions`, `--batch` or `--batch-verify`, both models go to
    `ugollm.vision_sessions.serve`; with `--mmproj` alone, as in V3 and V4; without it, to the production servers."""
    from ugollm import qwen4
    from ugollm.server import serve
    from ugollm.sessions import flash_verify_serve, qwen4_verify_serve
    from ugollm.vision import serve as vision_serve
    from ugollm.vision_flash import serve as flash_vision_serve
    from ugollm.vision_sessions import serve as vs_serve
    from ugollm.weights import resolve

    parser = _parser()
    seen: list[str] = []
    monkeypatch.setattr(resolve, "find_model", lambda name: Path(name))
    monkeypatch.setattr(vs_serve, "main", lambda args, path: seen.append("sessions vision") or 0)
    monkeypatch.setattr(vision_serve, "main", lambda args, path: seen.append("qwen4 vision") or 0)
    monkeypatch.setattr(flash_vision_serve, "main", lambda args, path: seen.append("flash vision") or 0)
    monkeypatch.setattr(qwen4_verify_serve, "main", lambda args, path: seen.append("qwen4 verify") or 0)
    monkeypatch.setattr(flash_verify_serve, "main", lambda args, path: seen.append("flash verify") or 0)

    def run(*argv: str) -> None:
        assert serve.main(parser.parse_args(["serve", "model.gguf", *argv])) == 0

    for handles in (True, False):
        monkeypatch.setattr(qwen4, "handles", lambda path, h=handles: h)
        run("--mmproj", "m.gguf", "--sessions", "4", "--batch-verify")
        run("--mmproj", "m.gguf", "--sessions", "4")
        run("--mmproj", "m.gguf", "--batch-verify")
        run("--mmproj", "m.gguf")
        run("--sessions", "4", "--batch-verify")
    assert seen == [
        *["sessions vision"] * 3,
        "qwen4 vision",
        "qwen4 verify",
        *["sessions vision"] * 3,
        "flash vision",
        "flash verify",
    ]


class _Made(Exception):
    def __init__(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> None:
        super().__init__("made")
        self.made = (args, kwargs)


def _capture(*args: Any, **kwargs: Any) -> Any:
    raise _Made(args, kwargs)


@pytest.mark.parametrize(
    ("width", "extra"),
    [
        (2048, ()),
        (2048, ("--speculative", "3", "--copy", "0", "--extend", "1", "--ctx", "65536", "--chunk", "1024")),
        (2048, ("--program-cache", "0", "--state-checkpoints", "2", "--draft-temperature", "1")),
        (2560, ("--draft-temperature", "1")),
        (2560, ("--speculative", "3", "--copy", "0", "--extend", "1", "--ctx", "65536", "--chunk", "1024")),
        (2560, ("--mtp", "/models/mtp-other-shared-Q8_0.gguf", "--program-cache", "0", "--state-checkpoints", "2")),
    ],
)
def test_the_runner_is_made_as_by_the_production_server(
    tmp_path: Any, monkeypatch: pytest.MonkeyPatch, width: int, extra: tuple[str, ...]
) -> None:
    """`make` gives the model's runner the arguments the production server gives it for the same file and flags
    without `--mmproj` (`ugollm.sessions.qwen4_verify_serve`, `ugollm.sessions.flash_verify_serve`): the same
    session, so the same saved program sets."""
    from ugollm import device
    from ugollm.qwen4 import runner as q4_runner
    from ugollm.runner import upstream
    from ugollm.server import serve
    from ugollm.vision_sessions import runner as vs_runner
    from ugollm.vision_sessions import serve as vs_serve
    from ugollm.weights import resolve

    assert vs_runner.VisionSessionRunner  # its modules imported before the runners are replaced below
    _files(monkeypatch, width)
    monkeypatch.setattr(resolve, "find_model", lambda name: Path(name))
    monkeypatch.setenv("JITBEAM", "2")  # as the servers set it; left as it is
    monkeypatch.setattr(device, "configure", lambda preference=None: "CPU")
    monkeypatch.setattr(serve, "find_mtp", lambda path: Path("/models/mtp-Flash-shared-Q8_0.gguf"))
    monkeypatch.setattr(upstream, "UpstreamRunner", _capture)
    monkeypatch.setattr(q4_runner, "Qwen4Runner", _capture)
    parser = _parser()
    model = "/models/Model-UD-Q4_K_XL-00001-of-00002.gguf"
    flags = ["--sessions", "4", "--batch-verify", *extra]
    try:
        with pytest.raises(_Made) as plain:
            serve.main(parser.parse_args(["serve", model, *flags]))
        args = parser.parse_args(["serve", model, "--mmproj", str(tmp_path / "m.gguf"), *flags])
        with pytest.raises(_Made) as vision:
            vs_serve.make(args, Path(model))
    finally:
        gc.enable()  # the servers disable it until their warm-up is done
    assert vision.value.made == plain.value.made
    if not extra or extra == ("--draft-temperature", "1"):  # the production settings
        made_args, kwargs = plain.value.made
        assert made_args == (Path(model), 1_048_576 if width == 2048 else 262_144)
        drafts = 2 if width == 2048 else 4  # ugollm.qwen4.serve's DRAFTS, ugollm.server.serve's ARCH_DRAFTS
        assert (kwargs["chunk"], kwargs["speculative"], kwargs["copy"], kwargs["extend"]) == (2048, drafts, 15, 3)


def test_the_runners_put_the_session_s_methods_before_the_vision_runner_s() -> None:
    """A call reaches `Seeing`'s method, then the session runner's (it holds the session and checks its backing),
    then the vision runner's, then the model runner's; Flash-Next's skips `Qwen4Runner`'s two methods, as V4's."""
    from ugollm.qwen4.runner import Qwen4Runner
    from ugollm.runner.upstream import UpstreamRunner
    from ugollm.sessions import flash as s_flash
    from ugollm.sessions import qwen4 as s_qwen4
    from ugollm.vision.runner import VisionRunner
    from ugollm.vision_flash.runner import FlashVisionRunner
    from ugollm.vision_sessions.runner import FlashVisionSessionRunner, Seeing, VisionSessionRunner

    q = VisionSessionRunner.__mro__
    assert q[1:6] == (Seeing, s_qwen4.SessionRunner, VisionRunner, Qwen4Runner, UpstreamRunner)
    f = FlashVisionSessionRunner.__mro__
    assert f[1:5] == (Seeing, s_flash.SessionRunner, FlashVisionRunner, VisionRunner)
    for cls, session in (
        (VisionSessionRunner, s_qwen4.SessionRunner),
        (FlashVisionSessionRunner, s_flash.SessionRunner),
    ):
        for name in ("begin", "forget", "feed_sampled", "feed_speculative", "reach", "_guard", "warmup", "trace"):
            assert getattr(cls, name) is vars(session)[name], name
        for name in ("_load", "_run_prompt", "_advance", "_take_pictures", "_image_of", "_model_ids", "_text_ids"):
            assert getattr(cls, name) is vars(VisionRunner)[name], name
        for name in ("_hold", "_image_call", "_embedding", "feed", "encoding"):
            assert getattr(cls, name) is vars(Seeing)[name], name
    assert FlashVisionSessionRunner.attach is FlashVisionRunner.attach
    assert VisionSessionRunner.attach is VisionRunner.attach


def _attributes(init: Any, owner: str = "self") -> list[str]:
    tree = ast.parse(textwrap.dedent(inspect.getsource(init)))
    found = []
    for node in ast.walk(tree):
        targets = (
            node.targets if isinstance(node, ast.Assign) else [node.target] if isinstance(node, ast.AnnAssign) else []
        )
        for t in targets:
            if isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name) and t.value.id == owner:
                found.append(t.attr)
    return sorted(found)


def test_the_runners_take_vision_runner_s_attributes() -> None:
    """`_add_vision` sets the attributes `VisionRunner.__init__` sets, and the copies of the vision programs."""
    from ugollm.vision.runner import VisionRunner
    from ugollm.vision_sessions import runner as vs_runner

    added = _attributes(vs_runner._add_vision, "runner")
    assert sorted(set(added) - {"copies"}) == _attributes(VisionRunner.__init__)
    assert "copies" in added


class _Base:
    """A model runner's attributes, as the session runners' `__init__` requires them (nothing else)."""

    def __init__(self, shared: tuple[str, ...], own: tuple[str, ...]) -> None:
        for name in (*shared, *own):
            setattr(self, name, None)
        self.session = type("S", (), {"checkpoints": 0})()


@pytest.mark.parametrize("flash", [False, True])
def test_each_session_runner_holds_its_own_frame_and_shares_the_vision_parts(flash: bool) -> None:
    from ugollm.sessions import flash as s_flash
    from ugollm.sessions import qwen4 as s_qwen4
    from ugollm.vision.request import Registry
    from ugollm.vision_sessions.runner import FlashVisionSessionRunner, VisionSessionRunner

    module, cls = (s_flash, FlashVisionSessionRunner) if flash else (s_qwen4, VisionSessionRunner)
    base = _Base(module.RUNNER_SHARED, module.RUNNER_OWN)
    registry = Registry()
    a, b = (cls(base, None, i, vision="parts", registry=registry, image_pad=248056) for i in range(2))
    assert (a.index, b.index) == (0, 1) and a.vision == b.vision == "parts" and a.registry is b.registry
    assert a.image_pad == 248056 and a.frame is not b.frame and a._embeddings is not b._embeddings
    assert a.session is base.session and a.copies is None
    with pytest.raises(ValueError, match="attributes changed"):
        cls(type("B", (), {})(), None, 0)


class _Pool:
    def __init__(self, backed: int) -> None:
        self._backed = backed

    def backed(self, index: int) -> int:
        return self._backed


class _Copies:
    def __init__(self) -> None:
        self.held: list[int] = []

    def activate(self, index: int) -> None:
        self.held.append(index)


class _Model:
    """What `Seeing` reaches below it: a held session, a feed of the prompt, an image call, an encode."""

    def __init__(self) -> None:
        self._fed, self._prompt_end, self.holds, self.calls = 0, 10, 0, []
        self.encodes = 0

    def _hold(self) -> None:
        self.holds += 1

    def feed(self, tokens: Any, following: int | None = None) -> np.ndarray:
        self._fed += len(tokens)
        return np.zeros(1, dtype=np.float32)

    def _image_call(self, a: int, b: int) -> np.ndarray:
        self.calls.append((a, b))
        return np.zeros(1, dtype=np.float32)

    def _embedding(self, ident: int) -> np.ndarray:
        self.encodes += 1
        return np.zeros((4, 8), dtype=np.float32)


def _seeing(backed: int = 32768) -> Any:
    from ugollm.vision_sessions.runner import Seeing

    class Runner(Seeing, _Model):
        pass

    r: Any = Runner()
    r.index, r.copies = 2, _Copies()
    r.contexts = type("C", (), {"pool": _Pool(backed)})()
    r.vision = type("V", (), {"tile": 16384})()
    r._embeddings, r._pictures, r._spans, r._stretch_error = {}, {}, [], None
    return r


def test_seeing_hands_the_vision_programs_the_session_s_copies_and_checks_the_rotation_s_tiles() -> None:
    r = _seeing(backed=32768)
    r._hold()
    assert r.holds == 1 and r.copies.held == [2]
    r._image_call(16384, 18000)  # rotates slots 0 .. 16383: the first tile
    r._image_call(20000, 22048)  # rotates slots to 20000: the second tile, backed to 32768
    assert r.calls == [(16384, 18000), (20000, 22048)] and r.copies.held == [2, 2, 2]
    with pytest.raises(RuntimeError, match="would rotate keys to position 49152 with 32768 backed"):
        r._image_call(32769, 34000)
    assert r.calls == [(16384, 18000), (20000, 22048)]


def test_seeing_drops_the_prompt_s_embeddings_once_the_prompt_is_fed() -> None:
    r = _seeing()
    r._embeddings[7] = np.zeros((4, 8))
    r._pictures[7] = "picture"
    r.feed([1, 2, 3, 4, 5])
    assert 7 in r._embeddings and 7 in r._pictures
    r.feed([6, 7, 8, 9, 10])
    assert not r._embeddings and not r._pictures


class _Picture:
    def __init__(self, tokens: int) -> None:
        self.tokens = tokens


def _vision(width: int = 1152, rows: int = 2304, banded: bool = False) -> Any:
    from ugollm.vision_sessions import grid as vs_grid

    settings = type("S", (), {"merge": 2, "out": 2048, "patch": 16, "width": width, "heads": 16})()
    encoder = type(
        "E", (), {"state_bytes": staticmethod(lambda patches: patches * 1000), "table": np.zeros((rows, 1), np.float32)}
    )()
    if banded:
        vs_grid.install(encoder)
    return type("V", (), {"tile": 16384, "encoder": encoder, "settings": settings})()


def test_encoding_counts_the_images_of_the_next_slots_not_yet_encoded() -> None:
    from ugollm.vision_sessions.runner import encode_peak

    r = _seeing()
    r.vision = _vision(banded=True)
    r._spans = [(10, 64, 101), (100, 1024, 102), (2000, 256, 103)]
    r._pictures = {101: _Picture(64), 102: _Picture(1024), 103: _Picture(256)}
    p64, t64 = encode_peak(r.vision, 256), 64 * 2048 * 4
    p1k, t1k = encode_peak(r.vision, 4096), 1024 * 2048 * 4
    assert p64 < p1k
    assert r.encoding(0, 10) == 0
    assert r.encoding(0, 11) == p64 + t64
    assert r.encoding(0, 1500) == p1k + t64 + t1k  # the largest one's peak, every one's tokens
    r._embeddings[102] = np.zeros(1)  # encoded: its tokens are held already
    assert r.encoding(0, 1500) == p64 + t64
    assert r.encoding(1124, 2000) == 0
    r._stretch_error = "an image ends too near the prompt's end"
    assert r.encoding(0, 4096) == 0


# docs/08-vision.md, 20: the host peaks of `Encoder.prepare`'s two phases, tracemalloc, Flash-Next's encoder (1,152
# wide, a 2,304-row position table): the grid tables (whole grid; banded), then the patch rows (the same for both)
_MEASURED_MIB = {
    256: (33.8, 35.0, 4.6),
    1024: (61.0, 65.6, 13.8),
    4096: (183.4, 165.5, 55.2),
    16384: (672.9, 286.0, 220.6),
    36864: (1488.7, 375.2, 496.4),
    65536: (2630.8, 516.3, 882.5),
}


@pytest.mark.parametrize("banded", [False, True])
@pytest.mark.parametrize("patches", sorted(_MEASURED_MIB))
def test_encode_peak_covers_the_measured_host_peaks(patches: int, banded: bool) -> None:
    from ugollm.vision_sessions.runner import SLACK, encode_peak

    vision = _vision(banded=banded)
    state, image = patches * 1000, patches * 16 * 16 * 3 * 4  # patches are multiples of 512 here: none padded
    whole, bands, patch_rows = _MEASURED_MIB[patches]
    host = encode_peak(vision, patches) - state - image - SLACK
    assert host >= max(bands if banded else whole, patch_rows) * 2**20
    if patches == 65536:  # and within 25% of it at the largest image
        assert host <= 1.25 * max(bands if banded else whole, patch_rows) * 2**20


def _picture(seed: int) -> Any:
    from ugollm.vision import image

    pixels = np.full((32, 32, 3), seed, dtype=np.uint8)
    return image.Picture(pixels, image.digest(pixels))


class _Batch:
    first, most, counts, K, R = 2, 8, [2], {2: 2}, 3


def test_a_request_with_images_is_refused_while_the_machine_is_under_its_floor() -> None:
    from ugollm.vision.request import Registry
    from ugollm.vision_sessions.engine import FlashVisionEngine

    registry = Registry()
    runners = [_Forgetting(speculative=2) for _ in range(2)]
    free = [900]
    pool = Pool([[_Region()] for _ in runners], 16, 512, lambda: free[0], 1000)
    engine = FlashVisionEngine(runners, _Batch(), max_waiting=4, call=4, pool=pool, registry=registry)
    events: queue.Queue[Event] = queue.Queue()
    a = registry.add(_picture(1))
    assert not engine.submit(EngineRequest("r0", [1, *[a] * 4, 2, 3, 4, 5], GREEDY, max_tokens=4), events.put)
    assert registry.kept() == 0  # its picture freed
    assert engine.submit(EngineRequest("r1", [1, 2, 3, 4, 5, 6], GREEDY, max_tokens=4), events.put)  # no images
    free[0] = 1000
    a = registry.add(_picture(1))
    assert engine.submit(EngineRequest("r2", [1, *[a] * 4, 2, 3, 4, 5], GREEDY, max_tokens=4), events.put)
    assert registry.kept() == 1


def test_the_pictures_of_a_request_that_never_starts_are_counted_off() -> None:
    from ugollm.vision.request import Registry
    from ugollm.vision_sessions.engine import FlashVisionEngine, Qwen4VisionEngine

    for cls in (Qwen4VisionEngine, FlashVisionEngine):
        registry = Registry()
        engine = cls([SpecCountingRunner(speculative=2)], _Batch(), max_waiting=0, call=4, registry=registry)
        a, b = registry.add(_picture(1)), registry.add(_picture(2))
        registry.add(_picture(2))  # a second request with the same image
        first = EngineRequest("r0", [1, 2, *[a] * 4, 3, 4, 5, 6], GREEDY, max_tokens=4)
        second = EngineRequest("r1", [1, 2, *[b] * 4, 3, 4, 5, 6], GREEDY, max_tokens=4)
        events: queue.Queue[Event] = queue.Queue()
        assert engine.submit(first, events.put)
        assert not engine.submit(second, events.put)  # the queue is full: its image is counted off once
        assert registry.picture(b) is not None and registry.kept() == 2
        engine._finish_waiting(first, events.put, "cancelled")  # never started
        assert registry.picture(a) is None and registry.kept() == 1
        assert isinstance(events.get_nowait(), FinishEvent)


class _Region:
    def __init__(self) -> None:
        self.length, self.grain, self.bytes_per_position, self.backed = 4096, 16, 1, 0

    def back(self, n: int) -> None:
        self.backed = max(self.backed, n)

    def truncate(self, n: int) -> None:
        self.backed = min(self.backed, n)

    def release(self) -> None:
        self.backed = 0


class _Forgetting(SpecCountingRunner):
    def forget(self) -> None:
        self.tokens = []
        self.forgotten = getattr(self, "forgotten", 0) + 1


def _running(index: int, events: queue.Queue[Event], prompt: list[int]) -> _Running:
    request = EngineRequest(f"r{index}", prompt, GREEDY, max_tokens=4)
    return _Running(request, events.put, Sampler(GREEDY, prompt), 0.0, index)


def test_the_encoder_s_memory_is_found_before_the_call_that_encodes() -> None:
    from ugollm.vision_sessions.engine import Qwen4VisionEngine

    runners = [_Forgetting(speculative=2) for _ in range(3)]
    free = [10_000]
    pool = Pool([[_Region()] for _ in runners], 16, 512, lambda: free[0], 1000)
    engine = Qwen4VisionEngine(runners, _Batch(), max_waiting=4, call=4, pool=pool)
    events: queue.Queue[Event] = queue.Queue()
    a = _running(0, events, list(range(20)))
    engine._running.append(a)
    assert pool.grow(0, 128) and pool.grow(1, 256)  # session 1 idle, 256 backed
    assert engine._room_to_encode(a, 100)  # 384 + 100 <= 512
    assert engine._room_to_encode(a, 200)  # session 1 gives its positions up: 128 + 200 <= 512
    assert pool.backed(1) == 0 and getattr(runners[1], "forgotten", 0) == 1
    free[0] = 1100
    assert not engine._room_to_encode(a, 200)  # the machine would go below its floor: alone, it ends
    finish = events.get_nowait()
    assert isinstance(finish, FinishEvent) and finish.reason == "error" and "vision encoder" in str(finish.error)
    b, c = _running(1, events, list(range(20))), _running(2, events, list(range(20)))
    engine._running += [b, c]
    assert not engine._room_to_encode(b, 450) and events.empty()  # short beside another request: it waits


@pytest.mark.parametrize(("ph", "pw", "width", "band_bytes"), [
    (16, 16, 24, 1), (32, 64, 24, 1 << 12), (64, 32, 24, 1 << 14), (46, 82, 24, 1 << 13), (2, 2, 24, 1 << 20),
    (128, 128, 1152, 32 << 20), (64, 128, 1152, 1 << 22),
])  # fmt: skip
def test_banded_grid_positions_equal_the_encoder_s_bit_for_bit(
    ph: int, pw: int, width: int, band_bytes: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ugollm.vision import grid
    from ugollm.vision_sessions import grid as vs_grid

    monkeypatch.setattr(vs_grid, "BAND_BYTES", band_bytes)  # 1: one grid row a band
    table = np.random.default_rng(ph * pw + width).standard_normal((48 * 48, width)).astype(np.float32)
    order = grid.merge_order(ph, pw, 2)
    want = grid.positions(table, ph, pw, order)
    got = vs_grid.positions(table, ph, pw, order)
    assert got.dtype == want.dtype and got.shape == want.shape
    assert np.array_equal(got.view(np.uint32), want.view(np.uint32))


def test_install_gives_the_encoder_the_banded_tables_and_keeps_its_cache() -> None:
    from collections import OrderedDict

    from ugollm.vision import encoder as v_encoder
    from ugollm.vision import grid
    from ugollm.vision_sessions import grid as vs_grid

    enc = object.__new__(v_encoder.Encoder)
    enc.s = type("S", (), {"merge": 2, "head_dim": 72})()
    enc.table = np.random.default_rng(0).standard_normal((48 * 48, 32)).astype(np.float32)
    enc._tables = OrderedDict()
    vs_grid.install(enc)
    order, cos, sin, pos = enc.grid_tables(8, 12)
    assert np.array_equal(order, grid.merge_order(8, 12, 2))
    want = v_encoder.Encoder.grid_tables(enc, 8, 12)  # the class's own, from the cache it shares
    assert all(a is b for a, b in zip(want, (order, cos, sin, pos), strict=True))
    enc._tables.clear()
    fresh = v_encoder.Encoder.grid_tables(enc, 8, 12)
    assert all(np.array_equal(a, b) for a, b in zip(fresh, (order, cos, sin, pos), strict=True))
