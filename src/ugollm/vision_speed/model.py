"""The device side of images with the fused encoder (docs/08-vision.md, step V7): `ugollm.vision.model.VisionModel`,
its constructor copied with two changes:

- the encoder is `ugollm.vision_speed.encoder.Encoder` (attention one kernel per block of queries);
- the vision set's key also covers the sources of `ugollm.vision_speed`, so that no set saved with the base class's
  attention programs is restored here, nor this one's there.

The image prefill and rotation programs, the calls and the building are the base class's.
"""

from __future__ import annotations

from pathlib import Path, PurePath
from typing import Any

from tinygrad.llm.gguf import GGUFPackedTable

import ugollm.vision_speed
from ugollm.sessions.regions import Kfd, Region
from ugollm.tg import UOp, dtypes
from ugollm.tg import ngram as tl_ngram
from ugollm.tg import programs as tl_programs
from ugollm.tg.upstream import UpstreamSession, _mapped
from ugollm.vision import frame as v_frame
from ugollm.vision import mmproj
from ugollm.vision.model import TILE, VisionModel, sources_hash
from ugollm.vision_speed import encoder as s_encoder


def speed_sources_hash() -> str:
    """A hash of `ugollm.vision_speed`'s sources, for the set's key."""
    return tl_programs._tree_hash(Path(ugollm.vision_speed.__file__).parent)


class SpeedVisionModel(VisionModel):
    def __init__(self, session: Any, mmproj_path: str | Path, directory: Path | None) -> None:
        """`VisionModel.__init__`, with the fused encoder and this package's sources in the key."""
        if not session.logits or session.rows != 1 or session.mtp is None or session._rope is None:
            raise ValueError("images need a one-row session in logits mode with its MTP block and rotary table")
        if session.yarn is not None:
            raise ValueError("images with YaRN are not supported yet: serve the model at its native context")
        self.session = session
        self.path = Path(mmproj_path).expanduser()
        m = mmproj.read(self.path)
        cfg = session.model.config
        if m.settings.out != cfg.dim:
            raise ValueError(f"{self.path.name} gives rows of {m.settings.out}, the model's are {cfg.dim} wide")
        self.settings = m.settings
        self.rope = int(cfg.rope_dim)
        kv, arch = session.kv, str(session.kv.get("general.architecture", ""))
        self.components = v_frame.components(self.rope // 2, kv[f"{arch}.rope.dimension_sections"])
        self.table = session._rope  # (positions, rope): the one table every attention block reads
        for b in session._attention_blocks():
            if b.freqs_cis.uop.base.buffer is not self.table.uop.base.buffer:
                raise ValueError("an attention block reads a rotary table other than the session's")
        self.blocks = list(session._attention_blocks())
        lengths = {int(b.cache_kv.shape[3]) for b in self.blocks}
        if len(lengths) != 1:
            raise ValueError(f"the attention caches hold {sorted(lengths)} slots: one length expected")
        self.slots = lengths.pop()
        self.tile = min(TILE, self.slots)
        # objects whose attributes are not program state: the session's (as its own set has them), these parts', the
        # regions' (backed per image), and paths (Python caches their parts in attributes after the set is noted)
        unsaved = (UpstreamSession, tl_ngram.FileRows, GGUFPackedTable, VisionModel, Region, Kfd, PurePath)
        self.programs = tl_programs.Programs(session, directory, unsaved)
        jit = self.programs.jit
        self.encoder = s_encoder.Encoder(m, jit=lambda name, fn: jit(f"encoder {name}", fn))
        chunk, width = int(session.chunk), int(cfg.dim)
        self.chunk = chunk
        # a call's inputs, written in place by the host: tokens, the tokens after them, image rows and the mask
        (tok, self._tok), (nxt, self._nxt) = _mapped(chunk, dtypes.int32), _mapped(chunk, dtypes.int32)
        (rows, rows_np), (mask, self._mask) = _mapped(chunk * width), _mapped(chunk)
        self._tok_t, self._nxt_t = tok.reshape(1, chunk), nxt.reshape(1, chunk)
        self._rows_t, self._mask_t = rows.reshape(1, chunk, width), mask.reshape(1, chunk)
        self._rows = rows_np.reshape(chunk, width)
        self._v_toks = UOp.variable("toks", 1, chunk)  # the names and bounds of the session's symbolic prefill
        self._v_pos = UOp.variable("start_pos", 0, session.max_context - 1)
        self._prefill_jit = jit("image prefill", self._image_prefill)
        t = self.tile
        self._v_lo = UOp.variable("vision_rotate_at", 0, self.slots - t)
        self._v_blo = UOp.variable("vision_rotate_block_at", 0, (self.slots - t) // v_frame.BLOCK)
        self._v_from = UOp.variable("vision_rotate_from", 0, self.slots)
        self._v_to = UOp.variable("vision_rotate_to", 0, self.slots)
        rows_in_table = int(self.table.shape[0])
        self._v_old = UOp.variable("vision_rotate_old", 0, rows_in_table - 1)
        self._v_new = UOp.variable("vision_rotate_new", 0, rows_in_table - 1)
        self._rotate_jit = jit("rotation", self._rotate)
        self.rotations = 0  # rotation passes so far, and the seconds they took
        self.rotation_seconds = 0.0
        session.vision = self  # among the session's objects before the set is restored
        settings = {
            "session": session.programs.key,
            "sources": sources_hash(),
            "speed sources": speed_sources_hash(),
            "chunk": chunk,
            "tile": t,
            "slots": self.slots,
            "max_patches": self.encoder.max_patches,
            "encoder blocks": list(self.encoder.blocks),
        }
        self.programs.identify(f"{session.programs.label}-vision", [self.path], settings)
        self.programs.restore()
