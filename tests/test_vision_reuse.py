"""Prompt reuse with images (docs/08-vision.md, step V6), on the CPU: `ugollm.vision_reuse`'s record of offsets, and
the real runner classes over a fake session and vision model, in which every cache position holds one integer, the
positions its keys are rotated past llama.cpp's: a write stamps the frame's total, a rotation adds its shift. A
runner keeps its state right when every position it holds sits at its frame's total and its frame lists the images
its tokens hold, whatever prompts it is handed."""

from __future__ import annotations

import hashlib
import random
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from ugollm.vision import frame as v_frame
from ugollm.vision import image as v_image
from ugollm.vision.request import IDENTITY_BASE, spans
from ugollm.vision_reuse.reuse import Offsets

# ---- the record of offsets ----


def test_offsets_record_cut_and_merge() -> None:
    o = Offsets()
    o.record(0, 10, 3)
    o.record(4, 6, 5)
    assert o.ranges == [(0, 4, 3), (4, 6, 5), (6, 10, 3)]
    o.record(4, 6, 3)  # the same offset again: one range
    assert o.ranges == [(0, 10, 3)]
    o.record(8, 20, 0)
    o.record(0, 0, 9)  # empty: nothing
    assert o.ranges == [(0, 8, 3), (8, 20, 0)]


def test_offsets_pieces_give_none_where_no_record_holds() -> None:
    o = Offsets()
    o.record(2, 5, 1)
    o.record(7, 9, 4)
    assert o.pieces(0, 10) == [(0, 2, None), (2, 5, 1), (5, 7, None), (7, 9, 4), (9, 10, None)]
    assert o.pieces(3, 8) == [(3, 5, 1), (5, 7, None), (7, 8, 4)]
    assert o.covers(2, 5) and o.covers(7, 9) and not o.covers(2, 6) and o.covers(4, 4)
    assert o.pieces(5, 5) == []


# ---- the runner over a fake session ----

CHUNK, SLICE, PAD, START, END = 8, 16, 99, 60, 61


class FakeSession:
    """`UpstreamSession` as far as the runner reaches it: one integer per cache position (`stamp`), the frame's total
    when written (`total`, set by the test to the runner's), checkpoints that remember their position."""

    def __init__(self, model_path: Any, max_context: int, **kwargs: Any) -> None:
        self.max_context, self.vocab_size, self.kv = max_context, 64, {}
        self.checkpoints = int(kwargs.get("checkpoints", 4))
        self.chunk = int(kwargs.get("chunk", CHUNK))
        self.speculative, self.copy = 0, 0
        self.trace: list[Any] = []
        self.pos = self.padded_end = self.yarn_reach = 0
        self.stamp = np.full(max_context, -(10**6), dtype=np.int64)
        self.total = lambda: 0
        self.saved: dict[int, int] = {}

    def reset(self) -> None:
        self.pos = 0

    def write(self, n: int) -> np.ndarray:
        self.stamp[self.pos : self.pos + n] = self.total()
        self.pos += n
        self.padded_end = self.pos  # no padding: a call writes its own rows only
        return np.zeros((1, self.vocab_size), dtype=np.float32)

    def step(self, ids: Any) -> np.ndarray:
        return self.write(len(ids))

    def prefill(self, ids: Any, wait_each: bool = False, following: Any = None, before_last: Any = None,
                ends: bool = False, inside_last: Any = None) -> np.ndarray:  # fmt: skip
        n, done = len(ids), 0
        while done < n:
            m = min(self.chunk, n - done)
            if done + m == n and before_last is not None:  # the checkpoint before the last call
                before_last()
            self.write(m)
            done += m
        return np.zeros((1, self.vocab_size), dtype=np.float32)

    def save_state(self, slot: int) -> None:
        self.saved[slot] = self.pos

    def save_mid_state(self, slot: int) -> None:
        raise AssertionError("no padded calls here")

    def load_state(self, slot: int, pos: int, history: Any = None) -> None:
        assert self.saved[slot] == pos, (slot, pos, self.saved)
        assert history is not None and all(t < IDENTITY_BASE for t in history)  # model ids only
        self.pos = pos


class FakeVision:
    """`VisionModel` as far as the runner reaches it: a rotation adds its shift to the stamps."""

    tile = 16
    settings = SimpleNamespace(out=2)

    def __init__(self, session: FakeSession) -> None:
        self.session = session
        self.calls: list[tuple[int, int, int]] = []

    def rotate(self, lo: int, hi: int, d: int) -> None:
        if d == 0 or hi <= lo:
            return
        self.session.stamp[lo:hi] += d
        self.calls.append((lo, hi, d))

    def read_rows(self, lo: int, hi: int) -> np.ndarray:
        return np.zeros((hi - lo, 4), dtype=np.float32)

    def write_rows(self, lo: int, rows: np.ndarray) -> None:
        pass

    def frame_rows(self, positions: np.ndarray) -> np.ndarray:
        return np.zeros((len(positions), 4), dtype=np.float32)

    def prefill(self, tokens: np.ndarray, after: np.ndarray, rows: np.ndarray, mask: np.ndarray) -> np.ndarray:
        assert all(int(t) < IDENTITY_BASE for t in tokens)
        return self.session.write(len(tokens))

    def encode(self, picture: v_image.Picture) -> np.ndarray:
        return np.zeros((picture.tokens, 2), dtype=np.float32)


def _picture(label: str, rows: int, cols: int) -> v_image.Picture:
    f = v_image.FACTOR
    return v_image.Picture(np.zeros((rows * f, cols * f, 3), dtype=np.uint8), hashlib.sha256(label.encode()).digest())


@pytest.fixture
def made(monkeypatch: pytest.MonkeyPatch) -> Any:
    from ugollm.runner import upstream
    from ugollm.vision_reuse.runner import ReuseFlashVisionRunner

    monkeypatch.setattr(upstream, "UpstreamSession", FakeSession)
    r = ReuseFlashVisionRunner("fake.gguf", max_context=4096, chunk=CHUNK, checkpoints=4, checkpoint_every=16)
    s = r.session
    s.total = lambda: r.frame.total
    r.vision, r.image_pad = FakeVision(s), PAD
    return r


class Client:
    """A media handler and an engine of one session: the prompt's pictures added, `begin`, the prompt fed in
    slices, then `decode` generated tokens one at a time; checked after every call."""

    def __init__(self, runner: Any, rng: random.Random) -> None:
        self.r, self.rng = runner, rng
        self.pictures: dict[int, v_image.Picture] = {}

    def image(self, pic: v_image.Picture) -> list[int]:
        ident = self.r.registry.add(pic)
        self.r.registry.claim(ident)  # counted again by `send`, as the media handler counts each request's
        self.pictures[ident] = pic
        return [START, *([ident] * pic.tokens), END]

    def send(self, prompt: list[int], decode: int = 6) -> list[int]:
        r = self.r
        for _, _, ident in spans(prompt, IDENTITY_BASE):
            r.registry.add(self.pictures[ident])
        fed = r.begin(prompt)
        assert r._begin_error is None
        self.check()
        while fed < len(prompt):
            piece = prompt[fed : fed + SLICE]
            end = fed + len(piece)
            r.feed(piece, prompt[end] if end < len(prompt) else None)
            fed = end
            self.check()
        assert r.tokens == prompt
        out = []
        for _ in range(decode):
            t = self.rng.randrange(1, 50)
            r.feed([t])
            out.append(t)
            self.check()
        return out

    def check(self) -> None:
        """Every held position at the frame's total; the frame lists the images the held tokens hold."""
        r = self.r
        held = len(r.tokens)
        assert r.session.pos == held
        assert (r.session.stamp[:held] == r.frame.total).all(), (r.session.stamp[:held], r.frame.total)
        listed = [(p.identity, p.first) for p in r.frame.images]
        holds = [(ident, first) for first, _, ident in spans(r.tokens, IDENTITY_BASE)]
        assert listed == holds, (listed, holds)


def _text(rng: random.Random, n: int) -> list[int]:
    return [rng.randrange(1, 50) for _ in range(n)]


def test_a_second_turn_after_an_image_rotates_nothing(made: Any) -> None:
    """The reply re-rendered (as a chat template does without its reasoning): the turn resumes from the checkpoint
    before the first turn's last call, after the image, and rotates nothing."""
    rng = random.Random(1)
    c = Client(made, rng)
    system = _text(rng, 40)
    first = system + _text(rng, 5) + c.image(_picture("a", 3, 4)) + _text(rng, 9)
    c.send(first)
    calls = len(made.vision.calls)
    second = first + _text(rng, 3) + _text(rng, 20)  # a different rendering of the reply, then a new turn
    c.send(second)
    assert made.reused > len(first) - CHUNK - v_frame.BLOCK
    assert len(made.vision.calls) == calls and made.realigns == 0


def test_an_edit_before_an_image_rotates_back_and_forward(made: Any) -> None:
    """A text-only turn, a turn that adds an image after it, then the earlier text edited after the first turn's
    checkpoint: the image leaves (the keys before the checkpoint go back by its saving) and joins again."""
    rng = random.Random(2)
    c = Client(made, rng)
    head = _text(rng, 50)
    c.send(head)
    pic = _picture("b", 2, 5)
    c.send(head + _text(rng, 4) + c.image(pic) + _text(rng, 8))
    assert made.frame.total == pic.tokens - 5
    edited = head + _text(rng, 4) + c.image(pic) + _text(rng, 8)  # the text before the image differs
    calls = len(made.vision.calls)
    c.send(edited)
    rotations = made.vision.calls[calls:]
    assert any(d == -(pic.tokens - 5) for _, _, d in rotations) and made.realigns >= 1


def test_a_different_image_of_the_same_size_is_never_reused(made: Any) -> None:
    rng = random.Random(3)
    c = Client(made, rng)
    head, tail = _text(rng, 30), _text(rng, 7)
    c.send(head + c.image(_picture("c", 2, 3)) + tail)
    other = head + c.image(_picture("d", 2, 3)) + tail
    c.send(other)
    assert made.reused <= len(head) + 1  # nothing of the first image
    assert made.frame.images[0].identity == spans(other, IDENTITY_BASE)[0][2]


def test_a_side_request_then_the_conversation_again_jumps(made: Any) -> None:
    """A long conversation with an image, a short request on the side sharing its first tokens, then the
    conversation again: the positions the side request overwrote run again, and the state jumps to the
    conversation's checkpoint past the image, which joins the frame there."""
    rng = random.Random(4)
    c = Client(made, rng)
    system = _text(rng, 24)
    talk = system + _text(rng, 40) + c.image(_picture("e", 3, 3)) + _text(rng, 30)
    reply = c.send(talk)
    c.send(system + _text(rng, 6), decode=3)
    loads: list[int] = []
    original = made._load

    def spy(checkpoint: Any) -> None:
        loads.append(checkpoint.pos)
        original(checkpoint)

    made._load = spy
    c.send(talk + reply + _text(rng, 12))
    assert loads and max(loads) > len(system) + 40  # a jump past the image's first slot
    assert made.frame.total == 9 - 3


def test_jumps_into_the_tail_of_a_stretch_start_over(made: Any) -> None:
    """`_cannot_reuse` refuses a jump that starts in the tokens a stretch runs past its last image."""
    from ugollm.runner.checkpoints import Checkpoint

    rng = random.Random(5)
    c = Client(made, rng)
    pic = _picture("f", 1, 5)
    prompt = _text(rng, 11) + c.image(pic) + _text(rng, 9)  # the image takes slots 12 .. 16
    made.registry.add(pic)
    first, count, _ = spans(prompt, IDENTITY_BASE)[0]
    st = v_frame.stretches(spans(prompt, IDENTITY_BASE), len(prompt))[0]
    assert (st.images_end, st.end) == (first + count, 20)  # its stretch runs on to slot 19
    made.checkpoints.items = [Checkpoint(st.end + 4, 0, True, np.asarray(prompt[: st.end + 4]), 1)]
    made._owned.segments = [(st.images_end + 1, len(prompt), np.asarray(prompt))]  # valid from slot 18 on
    made._offsets.record(0, len(prompt), 0)
    why = made._cannot_reuse(prompt)
    assert why is not None and "stretch" in why, why
    made._owned.segments = [(0, len(prompt), np.asarray(prompt))]  # the same checkpoint, no jump: reused
    assert made._cannot_reuse(prompt) is None


def test_random_requests_keep_every_held_position_at_the_frame_s_total(made: Any) -> None:
    """Conversations that go on (the reply re-rendered or not), side requests, edits, images swapped for others of
    the same size, and new conversations, in random order."""
    rng = random.Random(6)
    c = Client(made, rng)
    loads = {"start": 0, "jump": 0}
    original = made._load

    def spy(checkpoint: Any) -> None:
        loads["start" if made._starting else "jump"] += 1
        original(checkpoint)

    made._load = spy
    pics = [_picture(f"p{k}", rows, cols) for k, (rows, cols) in enumerate([(2, 3), (3, 3), (1, 4), (4, 2), (3, 2)])]
    system = _text(rng, 20)
    talk: list[int] = []
    for _ in range(120):
        kind = rng.choice(["go on", "go on", "re-render", "side", "edit", "swap", "new"])
        if not talk or kind == "new":
            talk = system + _text(rng, rng.randrange(1, 30))
        elif kind == "side":
            c.send(system + _text(rng, rng.randrange(1, 15)), decode=rng.randrange(1, 5))
            continue
        elif kind == "edit":
            cut = rng.randrange(len(system), len(talk))
            while cut < len(talk) and talk[cut] >= IDENTITY_BASE:  # not inside an image
                cut += 1
            talk = talk[:cut] + _text(rng, 3) + talk[cut:]
        elif kind == "swap":
            found = spans(talk, IDENTITY_BASE)
            if found:
                first, count, ident = rng.choice(found)
                same = [p for p in pics if p.tokens == count and c.r.registry._ids.get(p.digest) != ident]
                if same:
                    new = c.image(same[0])
                    talk = talk[: first - 1] + new + talk[first + count + 1 :]
        if rng.random() < 0.6:
            talk = talk + _text(rng, rng.randrange(0, 6)) + c.image(rng.choice(pics))
        talk = talk + _text(rng, rng.randrange(5, 25))
        reply = c.send(talk, decode=rng.randrange(1, 20))
        if kind != "re-render":
            talk = talk + reply
        if len(talk) > 1500:
            talk = []
    assert made.vision.calls  # rotations happened
    assert loads["start"] >= 20 and loads["jump"] >= 3 and made.realigned_loads >= 10, (loads, made.realigned_loads)


def test_a_failed_rotation_fails_the_request_at_its_first_feed(made: Any) -> None:
    rng = random.Random(7)
    c = Client(made, rng)
    head = _text(rng, 50)
    c.send(head)
    pic = _picture("g", 2, 5)
    c.send(head + _text(rng, 4) + c.image(pic) + _text(rng, 8))

    def broken(lo: int, hi: int, d: int) -> None:
        raise RuntimeError("the GPU")

    made.vision.rotate = broken
    edited = head + _text(rng, 4) + c.image(pic) + _text(rng, 8)
    made.registry.add(pic)
    assert made.begin(edited) == 0
    assert made.tokens == [] and not made.frame.images
    with pytest.raises(RuntimeError, match="could not be resumed: RuntimeError: the GPU"):
        made.feed(edited[:SLICE])


# ---- the classes ----


def test_reusing_comes_first_and_replaces_the_load() -> None:
    from ugollm.vision.runner import VisionRunner
    from ugollm.vision_flash.runner import FlashVisionRunner
    from ugollm.vision_reuse import runner as vr
    from ugollm.vision_reuse.reuse import Reusing
    from ugollm.vision_sessions.runner import FlashVisionSessionRunner, VisionSessionRunner

    for cls, base in [
        (vr.ReuseVisionRunner, VisionRunner),
        (vr.ReuseFlashVisionRunner, FlashVisionRunner),
        (vr.ReuseVisionSessionRunner, VisionSessionRunner),
        (vr.ReuseFlashVisionSessionRunner, FlashVisionSessionRunner),
    ]:
        assert cls.__mro__[1:3] == (Reusing, base)
        for name in ("begin", "forget", "feed", "_load"):
            assert getattr(cls, name) is getattr(Reusing, name), (cls, name)


def _body(fn: Any) -> list[str]:
    """A function's lines after its signature, without its docstring or blank lines, stripped."""
    import inspect

    lines = [line.strip() for line in inspect.getsource(fn).splitlines()]
    at = next(i for i, line in enumerate(lines) if line.endswith(":") and ")" in line) + 1  # past the signature
    if lines[at].startswith('"""'):
        if not (len(lines[at]) > 3 and lines[at].endswith('"""')):  # past a docstring of several lines
            at += 1
            while not lines[at].endswith('"""'):
                at += 1
        at += 1
    return [line for line in lines[at:] if line]


def test_the_servers_are_the_earlier_steps_with_the_runner_changed() -> None:
    """Each mode's server is its step's main with the runner's class (and the imports it needs) changed, and nothing
    else: what an earlier step's server checked and logged holds for this one."""
    import difflib

    from ugollm.vision import serve as v3
    from ugollm.vision_flash import serve as v4
    from ugollm.vision_reuse import serve as v6
    from ugollm.vision_sessions import serve as v5

    expected = {
        v6._one_qwen4: (
            v3.main,
            {
                "+ from ugollm.vision.serve import refusal",
                "- from ugollm.vision.runner import VisionRunner",
                "+ from ugollm.vision_reuse.runner import ReuseVisionRunner",
                "- runner = VisionRunner(",
                "+ runner = ReuseVisionRunner(",
            },
        ),
        v6._one_flash: (
            v4.main,
            {
                "+ from ugollm.vision_flash.serve import beam, make_runner, refusal",
                "+ from ugollm.vision_reuse.runner import ReuseFlashVisionRunner",
                "- runner = make_runner(args, path)",
                "+ runner = make_runner(args, path, cls=ReuseFlashVisionRunner)",
            },
        ),
        v6._sessions: (
            v5.main,
            {
                "+ from ugollm import qwen4",
                "- from ugollm import qwen4",
                "+ from ugollm.vision_reuse.runner import ReuseFlashVisionSessionRunner, ReuseVisionSessionRunner",
                "+ from ugollm.vision_sessions.serve import make, refusal",
                "- made = make(args, path)",
                "+ made = make(args, path, cls=ReuseVisionSessionRunner if qwen4.handles(path) else "
                "ReuseFlashVisionSessionRunner)",
            },
        ),
    }
    for copy, (original, changed) in expected.items():
        diff = {d for d in difflib.ndiff(_body(original), _body(copy)) if d[:2] in ("- ", "+ ")}
        assert diff == changed, (copy.__name__, sorted(diff ^ changed))


def test_every_mmproj_server_goes_to_vision_reuse(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ugollm serve --mmproj` in each mode and on each model reaches `ugollm.vision_reuse.serve`'s copy of that
    mode's server; without `--mmproj`, nothing goes there."""
    import argparse
    from pathlib import Path

    from ugollm import qwen4
    from ugollm.server import serve
    from ugollm.sessions import flash_verify_serve, qwen4_verify_serve
    from ugollm.vision_reuse import serve as vr_serve
    from ugollm.weights import resolve

    parser = argparse.ArgumentParser()
    serve.add_parser(parser.add_subparsers())
    seen: list[str] = []
    monkeypatch.setattr(resolve, "find_model", lambda name: Path(name))
    for name in ("_sessions", "_one_qwen4", "_one_flash"):
        monkeypatch.setattr(vr_serve, name, lambda args, path, n=name: seen.append(n) or 0)
    monkeypatch.setattr(qwen4_verify_serve, "main", lambda args, path: seen.append("qwen4 verify") or 0)
    monkeypatch.setattr(flash_verify_serve, "main", lambda args, path: seen.append("flash verify") or 0)
    for handles in (True, False):
        monkeypatch.setattr(qwen4, "handles", lambda path, h=handles: h)
        for argv in (["--mmproj", "m.gguf", "--sessions", "8", "--batch-verify"], ["--mmproj", "m.gguf"],
                     ["--sessions", "8", "--batch-verify"]):  # fmt: skip
            assert serve.main(parser.parse_args(["serve", "model.gguf", *argv])) == 0
    assert seen == ["_sessions", "_one_qwen4", "qwen4 verify", "_sessions", "_one_flash", "flash verify"]
