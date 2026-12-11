"""The device side of images on a Qwen4-35B-A3B session (docs/08-vision.md, sections 9.3 to 9.5 and 9.8).

`VisionModel` is made after the session's own programs are loaded or built and saved (the base set, untouched), and
holds what images need beside them:

- the encoder (`ugollm.vision.encoder`), its weights from the mmproj file;
- the image prefill program: a prefill call whose rows are the image's embeddings where a mask says so and token
  embeddings elsewhere, then the session's own graph (the residual streams, the blocks, the MTP block's cache and
  the head), as `UpstreamSession._prefill_mtp` runs it for a call of a symbolic length up to a chunk;
- the rotation program: the keys cached at a range of slots rotated by the same angle per pair, in tiles of `TILE`
  slots at a symbolic offset: every attention block's keys (the first `rope_dim` dimensions, half), the MTP
  block's, and the sparse attention's block keys (float32) of the blocks that start in the range. Rotating by D
  takes the table's rows 0 and D (`tl_yarn.rerotated`: back with one row, forward with the other, which leaves
  YaRN's scale as it was), the same pair for every slot, image tokens included (`ugollm.vision.frame`);
- copies of rotary table rows to and from the host (`read_rows`, `write_rows`): a call that writes image tokens reads
  rows written for its slots, which are put back after it. Plain buffer copies, no program.

These programs are a set of their own (`ugollm.tg.programs.Programs`), in the directory "vision" of the session's
program directory, keyed on the session's key, the sources of `ugollm.vision`, the mmproj file and the shapes, as
the batched sets in "verify" are. Its root is the session, to which this object is attached as `vision` before the
set is restored, so that its buffers (the encoder's weights and state, the inputs) are found among the session's
objects.
"""

from __future__ import annotations

import time
from pathlib import Path, PurePath
from typing import Any

import numpy as np
from tinygrad.llm.gguf import GGUFPackedTable

import ugollm.vision
from ugollm.sessions.regions import Kfd, Region
from ugollm.tg import Buffer, GlobalCounters, Tensor, UOp, dtypes, synchronize
from ugollm.tg import mtp as tl_mtp
from ugollm.tg import ngram as tl_ngram
from ugollm.tg import programs as tl_programs
from ugollm.tg import yarn as tl_yarn
from ugollm.tg.upstream import StepRecord, UpstreamSession, _last_row, _mapped
from ugollm.vision import encoder as v_encoder
from ugollm.vision import frame as v_frame
from ugollm.vision import image as v_image
from ugollm.vision import mmproj

TILE = 16_384  # slots a call of the rotation program covers (a multiple of 4: the indexer's blocks)


def sources_hash() -> str:
    """A hash of `ugollm.vision`'s sources, for the set's key."""
    return tl_programs._tree_hash(Path(ugollm.vision.__file__).parent)


class VisionModel:
    def __init__(self, session: Any, mmproj_path: str | Path, directory: Path | None) -> None:
        """`session`: a speculative Qwen4 session in logits mode, its programs warmed up (and saved); `directory`:
        where the vision set is kept (None: built at every start)."""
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
        self.encoder = v_encoder.Encoder(m, jit=lambda name, fn: jit(f"encoder {name}", fn))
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
            "chunk": chunk,
            "tile": t,
            "slots": self.slots,
            "max_patches": self.encoder.max_patches,
            "encoder blocks": list(self.encoder.blocks),
        }
        self.programs.identify(f"{session.programs.label}-vision", [self.path], settings)
        self.programs.restore()

    # ---- programs ----

    def _image_prefill(
        self, tokens: Any, following: Any, rows: Any, mask: Any, temperature: Any, *start_pos: Any
    ) -> Any:
        """`UpstreamSession._prefill_mtp` with the rows of `rows` (1, T, width) where `mask` (1, T) is 1, token
        embeddings elsewhere: the first part of `UpstreamSession._blocks`, then the rest of both as they are."""
        s = self.session
        model = s.model
        x = tl_mtp.embed(model, tokens).float()
        x = (mask.unsqueeze(-1) > 0).where(rows, x)
        if (hc := model.config.hc) is not None:
            x = x.unsqueeze(2).expand(*x.shape[:2], hc.count, x.shape[-1]).contiguous()
        idx_mask = None
        for block in model.blk:
            x, idx_mask = block(x, start_pos, idx_mask, tokens)
        h = x if hc is not None else model.output_norm(x)
        logits = model.output(s._head(h[:, -1:]))[:, -1, :].float()
        g = s.mtp.hidden(model, following, h, start_pos, _last_row(tokens))
        last = h[:, -1:].float().pad(tuple((0, s._chain_rows) if i == 1 else None for i in range(h.ndim)))
        Tensor.realize(logits, g, s._vh.assign(last))
        return logits

    def _rotate(self, lo: Any, blo: Any, frm: Any, to: Any, old_at: Any, new_at: Any) -> Any:
        """Slots frm .. to - 1 of the tile at `lo` (and the blocks of the tile at `blo` that start there): their keys
        rotated back with the table's row `old_at` and forward with its row `new_at`."""
        t, kp, rope = self.tile, v_frame.BLOCK, self.rope
        old = self.table[old_at : old_at + 1]  # (1, rope)
        new = self.table[new_at : new_at + 1]
        slot = Tensor.arange(t) + Tensor(lo)
        inside = (slot >= Tensor(frm)) & (slot < Tensor(to))
        block = (Tensor.arange(t // kp) + Tensor(blo)) * kp
        starts = (block >= Tensor(frm)) & (block < Tensor(to))
        writes = []
        for b in self.blocks:
            keys = b.cache_kv[0, :, :, lo : lo + t, :rope]  # (batch, heads, tile, rope)
            x = keys.float()
            turned = tl_yarn.rerotated(x, old, new)
            writes.append(keys.assign(inside.reshape(1, 1, t, 1).where(turned, x).cast(keys.dtype)))
            blk = getattr(getattr(b, "indexer", None), "cache_blk", None)
            if blk is not None:
                if int(b.indexer.idx.kpool) != kp:
                    raise ValueError(f"an indexer pools {b.indexer.idx.kpool} keys a block, not {kp}")
                part = blk[:, :rope, blo : blo + t // kp]  # (batch, rope, blocks)
                xb = part.transpose(1, 2).float()
                turned_b = tl_yarn.rerotated(xb, old, new)
                kept = starts.reshape(1, t // kp, 1).where(turned_b, xb)
                writes.append(part.assign(kept.transpose(1, 2).cast(part.dtype)))
        Tensor.realize(*writes)
        return writes[0]

    # ---- calls ----

    def rotate(self, lo: int, hi: int, d: int) -> None:
        """Rotates the keys cached at slots lo .. hi - 1 forward by d positions (back for d < 0): every attention
        block's, the MTP block's, and the block keys of the blocks that start there."""
        if d == 0 or hi <= lo:
            return
        start, t = time.perf_counter(), self.tile
        old_at, new_at = (0, d) if d > 0 else (-d, 0)
        if max(old_at, new_at) >= int(self.table.shape[0]):
            raise ValueError(f"cannot rotate by {d}: the table has {self.table.shape[0]} rows")
        for first in range(lo - lo % t, hi, t):
            at = min(first, self.slots - t)  # a tile may not pass the caches' end; the mask keeps its slots
            frm, to = max(lo, first), min(hi, first + t)
            self._rotate_jit(
                self._v_lo.bind(at),
                self._v_blo.bind(at // v_frame.BLOCK),
                self._v_from.bind(frm),
                self._v_to.bind(to),
                self._v_old.bind(old_at),
                self._v_new.bind(new_at),
            )
        synchronize()
        self.rotations += 1
        self.rotation_seconds += time.perf_counter() - start

    def read_rows(self, lo: int, hi: int) -> np.ndarray:
        """The rotary table's rows lo .. hi - 1, (hi - lo, rope) float32 (waits for the device)."""
        width = int(self.table.shape[1])
        out = np.empty((hi - lo, width), dtype=np.float32)
        if hi > lo:
            synchronize()
            src = self.table.uop.base.buffer.view(out.nbytes, lo * width * 4).ensure_allocated()
            Buffer("NPY", out.nbytes, opaque=memoryview(out).cast("B")).copy_from(src)
        return out

    def write_rows(self, lo: int, rows: np.ndarray) -> None:
        """Writes `rows` over the table's rows from `lo` (after the device has finished what it was given)."""
        data = np.ascontiguousarray(rows, dtype=np.float32)
        if data.size:
            synchronize()
            dst = self.table.uop.base.buffer.view(data.nbytes, lo * data.shape[1] * 4).ensure_allocated()
            dst.copy_from(Buffer("NPY", data.nbytes, opaque=memoryview(data).cast("B")))
            synchronize()

    def frame_rows(self, positions: np.ndarray) -> np.ndarray:
        """The table's rows for slots at `positions` (n, 3) (`ugollm.vision.frame.rows`)."""
        return v_frame.rows(positions, self.components, self.read_rows)

    def prefill(self, tokens: np.ndarray, after: np.ndarray, rows: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """One call of the image prefill program at the session's position: `tokens` and the tokens after them (as
        the model reads them, `<|image_pad|>` at image positions), each row's image embedding where `mask` holds.
        Does what `UpstreamSession.prefill` and `_submit` do around a call of a speculative session, and returns
        the logits after the last row (the session's reused array)."""
        s, n = self.session, len(tokens)
        if not 0 < n <= self.chunk:
            raise ValueError(f"an image prefill call takes 1 to {self.chunk} tokens, not {n}")
        if int(np.max(tokens)) >= s.vocab_size or int(np.max(after)) >= s.vocab_size:
            raise ValueError("a token id past the vocabulary reached the image prefill call")
        end = s.pos + n
        if end >= s.max_context:
            raise ValueError(f"{end} tokens do not fit a context of {s.max_context}")
        s._stretch(end)
        GlobalCounters.reset()
        start = time.perf_counter()
        s.padded_end = 0
        s._feed_ple([int(t) for t in tokens])
        synchronize()  # the inputs are written in place
        self._tok[:n], self._nxt[:n] = tokens, after
        self._rows[:n] = np.where(mask[:, None], rows, 0.0)
        self._mask[:n] = mask.astype(np.float32)
        s._settle()
        count, pos = self._v_toks.bind(n), self._v_pos.bind(s.pos)
        out = self._prefill_jit(
            self._tok_t[:, :count],
            self._nxt_t[:, :count],
            self._rows_t[:, :count],
            self._mask_t[:, :count],
            s._temp,
            pos,
        ).realize()
        s._spec_prev, s._copy_prev = (s.pos + n - 1, 0), (False, False)
        s.pos += n
        result = s._read(out)
        s.trace.append(StepRecord("prefill_image", 1, n, time.perf_counter() - start, int(GlobalCounters.global_mem)))
        return result  # type: ignore[no-any-return]

    def encode(self, picture: v_image.Picture) -> np.ndarray:
        """The picture's tokens, (n, width) float32, in row-major order of its grid."""
        out = self.encoder.encode(v_image.normalise(picture.pixels))
        if out.shape != (picture.tokens, self.settings.out):
            raise RuntimeError(f"the encoder gave {out.shape} for a picture of {picture.tokens} tokens")
        return out

    # ---- building ----

    def warmup(self) -> dict[str, float]:
        """Runs each program until it is captured (none when all were loaded): two encodes (an image of 1,024
        tokens runs the 4,096-patch programs, one of 64 the 512-patch ones), two image prefill calls at position 0
        and two empty rotations. Leaves the session's state to be forgotten by the caller. Seconds by stage."""
        spent: dict[str, float] = {}
        s = self.session

        def stage(name: str, run: Any) -> None:
            t = time.perf_counter()
            run()
            synchronize()
            spent[name] = spent.get(name, 0.0) + time.perf_counter() - t

        rng = np.random.default_rng(0)
        for side in (1024, 256):  # 32 x 32 and 8 x 8 tokens
            pixels = rng.integers(0, 256, size=(side, side, 3), dtype=np.uint8)
            picture = v_image.Picture(pixels, v_image.digest(pixels))
            for _ in range(2 if not self.programs.restored else 1):
                stage("encoder", lambda p=picture: self.encode(p))
        width = int(s.model.config.dim)
        n = 64
        tokens = np.zeros(n, dtype=np.int32)
        rows = rng.standard_normal((n, width)).astype(np.float32) * 0.02
        mask = np.zeros(n, dtype=bool)
        mask[8:40] = True
        for _ in range(2):
            s.reset()
            stage("image prefill", lambda: self.prefill(tokens, tokens, rows, mask))

        def empty_rotation() -> None:  # no slot in range: nothing changes
            zero = (self._v_lo, self._v_blo, self._v_from, self._v_to, self._v_old, self._v_new)
            self._rotate_jit(*(v.bind(0) for v in zero))

        for _ in range(2):
            stage("rotation", empty_rotation)
        return spent
