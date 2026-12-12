"""Images with the fused encoder (docs/08-vision.md, step V7), on the CPU: what `ugollm.vision_speed` copies and
changes. The fused attention kernel itself runs on gfx11 only, so no CPU test can run it: it is checked against
float64 on the GPU (`tools/vision_encoder_check.py --fused`) and through the references (`tools/vision_check.py`).
"""

from __future__ import annotations

import difflib
import inspect
from pathlib import Path
from typing import Any

import pytest
from test_vision import write_mmproj


def _body(fn: Any) -> list[str]:
    """A function's lines after its signature, without its docstring or blank lines, stripped."""
    lines = [line.strip() for line in inspect.getsource(fn).splitlines()]
    at = next(i for i, line in enumerate(lines) if line.endswith(":") and ")" in line) + 1  # past the signature
    if lines[at].startswith('"""'):
        if not (len(lines[at]) > 3 and lines[at].endswith('"""')):  # past a docstring of several lines
            at += 1
            while not lines[at].endswith('"""'):
                at += 1
        at += 1
    return [line for line in lines[at:] if line]


def _changes(original: Any, copy: Any) -> set[str]:
    return {d for d in difflib.ndiff(_body(original), _body(copy)) if d[:2] in ("- ", "+ ")}


def test_the_encoder_makes_one_attention_program_per_block(tmp_path: Path) -> None:
    """The base class's programs but attention's, and one attention program per block size."""
    from ugollm.vision import mmproj
    from ugollm.vision.encoder import Encoder as Base
    from ugollm.vision_speed.encoder import Encoder

    m = mmproj.read(write_mmproj(tmp_path / "tiny.gguf"))
    made: list[str] = []
    enc = Encoder(m, max_patches=5120, jit=lambda name, fn: made.append(name) or object())
    base_made: list[str] = []
    Base(m, max_patches=5120, jit=lambda name, fn: base_made.append(name) or object())
    assert enc.blocks == (4096, 512)
    kept = [name for name in base_made if not name.startswith("att_")]
    assert made == [*kept, "attend4096", "attend512"]
    assert sorted(enc.programs) == sorted(made)
    assert {"att_init", "att_finish", "att_step512"} <= set(base_made)


def test_the_vision_parts_are_the_base_classes_with_their_changes() -> None:
    """`SpeedVisionModel.__init__` is `VisionModel.__init__` with the fused encoder, the program set that shares the
    image programs' arena, the fixed-length programs and their inputs, and this package's sources and those
    lengths in the set's key; nothing of the base removed but the two lines it replaces."""
    from ugollm.vision.model import VisionModel, sources_hash
    from ugollm.vision_speed.model import SpeedVisionModel, speed_sources_hash

    diff = _changes(VisionModel.__init__, SpeedVisionModel.__init__)
    assert {d for d in diff if d.startswith("- ")} == {
        "- self.programs = tl_programs.Programs(session, directory, unsaved)",
        '- self.encoder = v_encoder.Encoder(m, jit=lambda name, fn: jit(f"encoder {name}", fn))',
    }
    added = {d[2:] for d in diff if d.startswith("+ ")}
    assert {
        "self.programs = SharingPrograms(session, directory, unsaved)",
        "self.programs.share = self.share_arenas",
        'self.encoder = s_encoder.Encoder(m, jit=lambda name, fn: jit(f"encoder {name}", fn))',
        '"speed sources": speed_sources_hash(),',
        '"fixed lengths": list(self.lengths),',
        'self._fixed[n] = jit(f"image prefill {n}", self._image_prefill_padded, self._fixed.get(max(self.lengths)))',
    } <= added
    assert not any("self._prefill_jit" in line or "self._rotate_jit" in line for line in added)
    assert speed_sources_hash() != sources_hash()
    for name in ("rotate", "encode", "_image_prefill", "_rotate", "read_rows", "write_rows", "frame_rows"):
        assert getattr(SpeedVisionModel, name) is getattr(VisionModel, name), name


def test_a_call_runs_at_the_shortest_length_that_ends_in_room() -> None:
    """The shortest of the session's lengths that takes the call and ends by the next jump's slot and within the
    context; none (the symbolic program) when no length does, for a call of fewer rows than the DeltaNet
    convolution's reach, or while padding is off."""
    from types import SimpleNamespace

    from ugollm.vision_speed.model import SpeedVisionModel

    lengths = (384, 512, 640, 768, 896, 1024, 1280, 1536, 1792, 2048)

    def length(n: int, pos: int = 0, room: int | None = None, padding: bool = True) -> int:
        session = SimpleNamespace(pos=pos, max_context=262_144)
        part = SimpleNamespace(session=session, slots=262_144, room=room, padding=padding, lengths=lengths, reach=3)
        return int(SpeedVisionModel.length(part, n))  # type: ignore[arg-type]

    assert [length(n) for n in (1, 2, 3, 12, 384, 385, 1003, 1572, 2031, 2048, 2049)] == [
        0,  # one of 2 rows padded to 384 hung the GPU: the convolution's state is read from before the call
        0,
        *[384] * 3,
        512,
        1024,
        1792,
        2048,
        2048,
        0,
    ]
    assert length(1003, pos=100, room=1124) == 1024  # its padding ends at the jump's slot
    assert length(1003, pos=100, room=1123) == 0  # it would write a slot the jump reuses
    assert length(300, pos=100, room=500) == 384
    assert length(1003, pos=262_144 - 1010) == 0  # past the context
    assert length(1003, padding=False) == 0


def test_an_image_call_pads_by_the_next_jump_and_records_its_rows() -> None:
    """`Speeding._image_call` gives the model the next jump's slot as its room while the base call runs, and records
    the padded call's end as the written end."""
    from types import SimpleNamespace

    from ugollm.vision_speed.runner import Speeding

    rooms: list[int | None] = []

    class Base:
        def _image_call(self, a: int, b: int) -> str:
            rooms.append(self.vision.room)  # type: ignore[attr-defined]
            self.session.padded_end = a + 1024 if b - a < 1024 else 0  # type: ignore[attr-defined]
            return "logits"

    class Runner(Speeding, Base):
        def _who(self) -> str:
            return "session 1"

    r = Runner()
    r.vision, r.session = SimpleNamespace(room=None), SimpleNamespace(padded_end=0)
    r.encode_seconds, r._written_end = 0.0, 0
    r._jumps = [(3000, "a checkpoint")]  # type: ignore[attr-defined]
    assert r._image_call(17, 1020) == "logits"
    assert rooms == [3000] and r.vision.room is None and r._written_end == 1041
    r._jumps = []  # type: ignore[attr-defined]
    assert r._image_call(1041, 3089) == "logits"  # not padded: the written end stays
    assert rooms == [3000, None] and r._written_end == 1041


def test_speeding_comes_first_and_makes_the_parts() -> None:
    from ugollm.vision.runner import VisionRunner
    from ugollm.vision_flash.runner import FlashVisionRunner
    from ugollm.vision_reuse import runner as vr
    from ugollm.vision_speed import runner as vs

    for cls, base in [
        (vs.SpeedVisionRunner, vr.ReuseVisionRunner),
        (vs.SpeedFlashVisionRunner, vr.ReuseFlashVisionRunner),
        (vs.SpeedVisionSessionRunner, vr.ReuseVisionSessionRunner),
        (vs.SpeedFlashVisionSessionRunner, vr.ReuseFlashVisionSessionRunner),
    ]:
        assert cls.__mro__[1:3] == (vs.Speeding, base)
        assert cls.attach is vs.Speeding.attach
        assert cls.__init__ is base.__init__
    # Flash-Next's table lines are FlashVisionRunner.attach's, before the parts are made as VisionRunner.attach does
    flash = _body(FlashVisionRunner.attach)
    assert flash[-1] == "return super().attach(mmproj, directory, image_pad)"
    speeding = _body(vs.Speeding.attach)  # the import, `if isinstance(self, FlashVisionRunner):`, then the copies
    assert speeding[1] == "if isinstance(self, FlashVisionRunner):"
    assert speeding[2 : len(flash) + 1] == flash[:-1]
    assert _body(VisionRunner.attach)[1:] == [
        line.replace("SpeedVisionModel", "VisionModel") for line in speeding[len(flash) + 1 :]
    ]


def test_the_servers_are_v6s_with_the_runner_changed() -> None:
    """Each mode's server is step V6's with the runner's class (and its import) changed, and nothing else."""
    from ugollm.vision_reuse import serve as v6
    from ugollm.vision_speed import serve as v7

    expected = {
        "_one_qwen4": {
            "- from ugollm.vision_reuse.runner import ReuseVisionRunner",
            "+ from ugollm.vision_speed.runner import SpeedVisionRunner",
            "- runner = ReuseVisionRunner(",
            "+ runner = SpeedVisionRunner(",
        },
        "_one_flash": {
            "- from ugollm.vision_reuse.runner import ReuseFlashVisionRunner",
            "+ from ugollm.vision_speed.runner import SpeedFlashVisionRunner",
            "- runner = make_runner(args, path, cls=ReuseFlashVisionRunner)",
            "+ runner = make_runner(args, path, cls=SpeedFlashVisionRunner)",
        },
        "_sessions": {
            "- from ugollm.vision_reuse.runner import ReuseFlashVisionSessionRunner, ReuseVisionSessionRunner",
            "+ from ugollm.vision_speed.runner import SpeedFlashVisionSessionRunner, SpeedVisionSessionRunner",
            "- made = make(args, path, cls=ReuseVisionSessionRunner if qwen4.handles(path) else "
            "ReuseFlashVisionSessionRunner)",
            "+ made = make(args, path, cls=SpeedVisionSessionRunner if qwen4.handles(path) else "
            "SpeedFlashVisionSessionRunner)",
        },
        "main": set(),
    }
    for name, changed in expected.items():
        diff = _changes(getattr(v6, name), getattr(v7, name))
        assert diff == changed, (name, sorted(diff ^ changed))


def test_every_mmproj_server_goes_to_vision_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    """`ugollm serve --mmproj` in each mode and on each model reaches `ugollm.vision_speed.serve`'s copy of that
    mode's server; without `--mmproj`, nothing goes there."""
    import argparse

    from ugollm import qwen4
    from ugollm.server import serve
    from ugollm.sessions import flash_verify_serve, qwen4_verify_serve
    from ugollm.vision_speed import serve as vs_serve
    from ugollm.weights import resolve

    parser = argparse.ArgumentParser()
    serve.add_parser(parser.add_subparsers())
    seen: list[str] = []
    monkeypatch.setattr(resolve, "find_model", lambda name: Path(name))
    for name in ("_sessions", "_one_qwen4", "_one_flash"):
        monkeypatch.setattr(vs_serve, name, lambda args, path, n=name: seen.append(n) or 0)
    monkeypatch.setattr(qwen4_verify_serve, "main", lambda args, path: seen.append("qwen4 verify") or 0)
    monkeypatch.setattr(flash_verify_serve, "main", lambda args, path: seen.append("flash verify") or 0)
    for handles in (True, False):
        monkeypatch.setattr(qwen4, "handles", lambda path, h=handles: h)
        for argv in (["--mmproj", "m.gguf", "--sessions", "8", "--batch-verify"], ["--mmproj", "m.gguf"],
                     ["--sessions", "8", "--batch-verify"]):  # fmt: skip
            assert serve.main(parser.parse_args(["serve", "model.gguf", *argv])) == 0
    assert seen == ["_sessions", "_one_qwen4", "qwen4 verify", "_sessions", "_one_flash", "flash verify"]


# ---- padded image calls in the real runner (V6's fake session and client, tests/test_vision_reuse.py) ----

GARBAGE = -(10**9)  # what a padding row leaves in a cache position: never a frame's total


def _padding_vision(session: Any) -> Any:
    """V6's fake vision model whose image calls pad as `SpeedVisionModel.prefill` does, to the length its `length`
    picks (lengths 4, 6 and 8 of a chunk of 8, a convolution reach of 3): the rows past the call's own are stamped
    GARBAGE, and the session's `padded_end` set past them (0: not padded)."""
    from test_vision_reuse import FakeVision

    from ugollm.vision_speed.model import SpeedVisionModel

    class PaddingVision(FakeVision):  # type: ignore[misc]
        lengths, reach, padding, room = (4, 6, 8), 3, True, None
        length = SpeedVisionModel.length

        def __init__(self, s: Any) -> None:
            super().__init__(s)
            self.slots = s.max_context
            self.made: list[tuple[int, int, int, int, int | None]] = []  # (slot, rows, length, without room, room)

        def prefill(self, tokens: Any, after: Any, rows: Any, mask: Any) -> Any:
            s, n, room = self.session, len(tokens), self.room
            self.room = None
            free = self.length(n)
            self.room = room
            m = self.length(n)
            self.made.append((s.pos, n, m, free, room))
            out = super().prefill(tokens, after, rows, mask)
            s.stamp[s.pos : s.pos + m - n] = GARBAGE
            s.padded_end = s.pos - n + m if m else 0
            return out

    return PaddingVision(session)


@pytest.fixture
def padded(monkeypatch: pytest.MonkeyPatch) -> Any:
    from test_vision_reuse import CHUNK, PAD, FakeSession

    from ugollm.runner import upstream
    from ugollm.vision_speed.runner import SpeedFlashVisionRunner

    monkeypatch.setattr(upstream, "UpstreamSession", FakeSession)
    r = SpeedFlashVisionRunner("fake.gguf", max_context=4096, chunk=CHUNK, checkpoints=4, checkpoint_every=16)
    s = r.session
    s.total = lambda: r.frame.total
    r.vision, r.image_pad = _padding_vision(s), PAD
    return r


def test_padding_never_reaches_the_keys_a_jump_reuses(padded: Any) -> None:
    """A conversation with an image, a side request that overwrites slots up to past the image's first, then the
    conversation again: its image calls run again before the jump, padded only where the padding ends by the
    jump's slot. The client checks after every call that every held position is the frame's: a padding row a jump
    took over would show there. Over side requests of every length, some image calls before a jump are padded and
    some held back by the jump's slot."""
    import random

    from test_vision_reuse import Client, _picture, _text

    rng = random.Random(7)
    c = Client(padded, rng)
    system = _text(rng, 24)
    seen = {"before a jump": 0, "padded": 0, "held back": 0}
    for side in range(26, 64):
        padded.forget()
        talk = system + _text(rng, 16) + c.image(_picture(f"s{side}", 1, 5)) + _text(rng, 30)
        reply = c.send(talk)
        c.send(system + _text(rng, side - len(system)), decode=1)  # overwrites slots 24 .. side
        made = padded.vision.made
        before = len(made)
        c.send(talk + reply + _text(rng, 6))
        for at, n, m, free, room in made[before:]:
            if room is None:
                continue
            assert m == 0 or at + m <= room, (at, n, m, room)
            seen["before a jump"] += 1
            seen["padded"] += m > n
            seen["held back"] += free > n and m != free
    assert seen["padded"] and seen["held back"], seen
