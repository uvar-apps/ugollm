"""Images with the fused encoder (docs/08-vision.md, step V7), on the CPU: what `ugollm.vision_speed` copies and
changes. The fused attention kernel itself runs on gfx11 only, so no CPU test can run it: it is checked against
float64 on the GPU (`tools/vision_encoder_check.py --fused`) and through the references (`tools/vision_check.py`).
"""

from __future__ import annotations

import difflib
import inspect
from pathlib import Path
from typing import Any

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


def test_the_vision_parts_are_the_base_classes_with_two_changes() -> None:
    """`SpeedVisionModel.__init__` is `VisionModel.__init__` with the fused encoder and this package's sources in the
    set's key, and nothing else."""
    from ugollm.vision.model import VisionModel, sources_hash
    from ugollm.vision_speed.model import SpeedVisionModel, speed_sources_hash

    assert _changes(VisionModel.__init__, SpeedVisionModel.__init__) == {
        '- self.encoder = v_encoder.Encoder(m, jit=lambda name, fn: jit(f"encoder {name}", fn))',
        '+ self.encoder = s_encoder.Encoder(m, jit=lambda name, fn: jit(f"encoder {name}", fn))',
        '+ "speed sources": speed_sources_hash(),',
    }
    assert speed_sources_hash() != sources_hash()
    for name in ("prefill", "rotate", "encode", "warmup", "_image_prefill", "_rotate"):
        assert getattr(SpeedVisionModel, name) is getattr(VisionModel, name), name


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
