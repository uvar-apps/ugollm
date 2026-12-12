"""The device side of images with the fused encoder (docs/08-vision.md, step V7): `ugollm.vision.model.VisionModel`,
its constructor copied with these changes:

- the encoder is `ugollm.vision_speed.encoder.Encoder` (attention one kernel per block of queries);
- the vision set's key also covers the sources of `ugollm.vision_speed`, so that no set saved with the base class's
  attention programs is restored here, nor this one's there;
- image prefill programs of fixed lengths beside the one of a symbolic length: the session's own lengths
  (`UpstreamSession._static`, the chunk's among them), where its prefill programs take padding (`pads`).

At a symbolic length tinygrad gives elementwise kernels no workgroup and ugollm's kernels compute the call at its
largest length, so an image call of 1,003 rows took 0.93 s on Qwen4-35B-A3B and one of 12 rows 0.55 s (section 22).
A call here runs in the shortest fixed-length program that takes it, padded as a text call's last stretch is
(`UpstreamSession._prefill_padded`, copied with the image rows): the rows past the call's own write cache entries
up to `padded_end`, which the runner records (`ugollm.vision_speed.runner.Speeding`), and the logits and the hidden
kept for the first draft are the last real row's. A call pads only up to `room`, which the runner sets to the slot
of the next checkpoint the prompt jumps to: the keys there are reused. Where no length fits, the call runs in the
base class's program, as does a call of fewer rows than the DeltaNet convolution's reach (`length`).

Each program's intermediates are one arena of its own (tinygrad's memory plan), 0.43 GiB for 384 rows to 2.24 GiB
for 2,048 on Qwen4-35B-A3B: 12.0 GiB for the ten fixed lengths, 14.2 GiB with the symbolic program's. The image
calls never run at once (each is awaited), so once the set is saved the eleven image prefill programs are linked to
one arena of the largest's size (`share_arenas`), as the sessions' copies of a program share one already
(`ugollm.vision_sessions.programs`). The saved set keeps its own arenas, as any set does. While the set is built,
each program gives its arena back once captured (`warmup`).

The rotation program and the other calls are the base class's.
"""

from __future__ import annotations

import gc
import logging
import time
from collections import defaultdict
from pathlib import Path, PurePath
from typing import Any

import numpy as np
from tinygrad.llm.gguf import GGUFPackedTable

import ugollm.vision_speed
from ugollm.sessions.regions import Kfd, Region
from ugollm.tg import GlobalCounters, Tensor, UOp, dtypes, synchronize
from ugollm.tg import mtp as tl_mtp
from ugollm.tg import ngram as tl_ngram
from ugollm.tg import programs as tl_programs
from ugollm.tg import speculative as spec
from ugollm.tg.upstream import StepRecord, UpstreamSession, _last_row, _mapped, checkpoint_row
from ugollm.vision import frame as v_frame
from ugollm.vision import mmproj
from ugollm.vision.model import TILE, VisionModel, sources_hash
from ugollm.vision_speed import encoder as s_encoder

log = logging.getLogger("ugollm.serve")


class SharingPrograms(tl_programs.Programs):
    """`Programs` whose `save` then calls `share` (every vision server saves the set after its warm-up, loaded or
    built, and before anything copies or runs its programs)."""

    share: Any = None

    def save(self) -> bool:
        stored = super().save()
        if self.share is not None:
            self.share()
        return stored


def speed_sources_hash() -> str:
    """A hash of `ugollm.vision_speed`'s sources, for the set's key."""
    return tl_programs._tree_hash(Path(ugollm.vision_speed.__file__).parent)


class SpeedVisionModel(VisionModel):
    def __init__(self, session: Any, mmproj_path: str | Path, directory: Path | None) -> None:
        """`VisionModel.__init__`, with the fused encoder, the fixed-length image programs and their inputs, and this
        package's sources and those lengths in the key."""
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
        self.programs = SharingPrograms(session, directory, unsaved)
        self.programs.share = self.share_arenas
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
        # the fixed-length programs, the chunk's first and the others captured by their first call like it; each length
        # with inputs of its own, as `UpstreamSession._call_inputs` has them
        self.lengths: tuple[int, ...] = tuple(sorted(int(n) for n in session._static)) if session.pads else ()
        self._fixed: dict[int, Any] = {}
        self._fixed_inputs: dict[int, tuple[Any, ...]] = {}
        self._v_real: dict[int, Any] = {}
        for n in reversed(self.lengths):
            self._fixed[n] = jit(f"image prefill {n}", self._image_prefill_padded, self._fixed.get(max(self.lengths)))
            (f_tok, f_tok_np), (f_nxt, f_nxt_np) = _mapped(n, dtypes.int32), _mapped(n, dtypes.int32)
            (f_rows, f_rows_np), (f_mask, f_mask_np) = _mapped(n * width), _mapped(n)
            self._fixed_inputs[n] = (
                f_tok.reshape(1, n),
                f_nxt.reshape(1, n),
                f_rows.reshape(1, n, width),
                f_mask.reshape(1, n),
                f_tok_np,
                f_nxt_np,
                f_rows_np.reshape(n, width),
                f_mask_np,
            )
            self._v_real[n] = UOp.variable(f"image_real_{n}", 1, n)
        self._v_pos_fixed = UOp.variable("start_pos_0", 0, session.max_context - 1)  # as the session's own have it
        self.room: int | None = None  # set by the runner: the slot a padded call's rows must end by
        # the fewest rows a padded call takes: the DeltaNet convolution's reach (its inputs before the current one)
        reaches = [int(b.ssm_conv_kernel) - 1 for b in session.model.blk if hasattr(b, "ssm_conv_kernel")]
        self.reach = max([1, *reaches])
        self.padding = True  # False: every call through the symbolic program (the base class's warm-up)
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
            "fixed lengths": list(self.lengths),
        }
        self.programs.identify(f"{session.programs.label}-vision", [self.path], settings)
        self.programs.restore()

    # ---- programs ----

    def _image_prefill_padded(
        self, tokens: Any, following: Any, rows: Any, mask: Any, temperature: Any, real: Any, *start_pos: Any
    ) -> Any:
        """`UpstreamSession._prefill_padded` with the rows of `rows` (1, T, width) where `mask` (1, T) is 1, token
        embeddings elsewhere (as `VisionModel._image_prefill` has them): the first `real` rows (a bound variable) are
        the call's, the others padding."""
        s = self.session
        model = s.model
        mid = checkpoint_row(int(tokens.shape[1]))
        hc = model.config.hc
        with spec.padded(s._rollback, real, mid):
            x = tl_mtp.embed(model, tokens).float()
            x = (mask.unsqueeze(-1) > 0).where(rows, x)
            if hc is not None:
                x = x.unsqueeze(2).expand(*x.shape[:2], hc.count, x.shape[-1]).contiguous()
            idx_mask = None
            for block in model.blk:
                x, idx_mask = block(x, start_pos, idx_mask, tokens)
            h = x if hc is not None else model.output_norm(x)
        last = h[:, real - 1 : real]
        logits = model.output(s._head(last))[:, -1, :].float()
        g = s.mtp.hidden(model, following, h, start_pos, _last_row(tokens))  # the cache, as `_prefill_padded` has it
        kept = last.float().pad(tuple((0, s._chain_rows) if i == 1 else None for i in range(h.ndim)))
        Tensor.realize(logits, g, s._vh.assign(kept))
        return logits

    # ---- calls ----

    def length(self, n: int) -> int:
        """The fixed length a call of `n` rows at the session's position runs at: the shortest that takes it and
        ends by `room` and within the caches; 0: none (the symbolic program), also for a call of fewer rows than
        `reach`.

        The padded DeltaNet kernels keep the convolution's state from the call's last `reach` real rows
        (`ugollm.tg.kernels.deltafuse.prefill`, which reads the call's rows only): a call of fewer rows would need
        the inputs before it. An image call of 2 rows padded to 384 hung the GPU (section 22)."""
        s = self.session
        if not self.padding or n < self.reach:
            return 0
        limit = min(s.max_context, self.slots, s.max_context if self.room is None else self.room)
        fits = [m for m in self.lengths if m >= n and s.pos + m <= limit]
        return min(fits) if fits else 0

    def prefill(self, tokens: np.ndarray, after: np.ndarray, rows: np.ndarray, mask: np.ndarray) -> np.ndarray:
        """`VisionModel.prefill` through the shortest fixed-length program that takes the call (`length`), the rows
        past it padding, as `UpstreamSession.prefill` runs a padded call; through the base class's otherwise."""
        s, n = self.session, len(tokens)
        length = self.length(n)
        if not length:
            return super().prefill(tokens, after, rows, mask)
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
        if s._ple is not None:  # the padding rows read zeros: whatever they compute is finite
            s._ple.table.zero(s.pos + n, length - n)
        synchronize()  # the inputs are written in place
        tok_t, nxt_t, rows_t, mask_t, tok, nxt, rows_np, mask_np = self._fixed_inputs[length]
        tok[:n], nxt[:n], tok[n:], nxt[n:] = tokens, after, 0, 0
        rows_np[:n] = np.where(mask[:, None], rows, 0.0)
        rows_np[n:] = 0.0
        mask_np[:n], mask_np[n:] = mask.astype(np.float32), 0.0
        s._settle()
        real, pos = self._v_real[length].bind(n), self._v_pos_fixed.bind(s.pos)
        out = self._fixed[length](tok_t, nxt_t, rows_t, mask_t, s._temp, real, pos).realize()
        s._spec_prev, s._copy_prev = (s.pos + n - 1, 0), (False, False)
        s.padded_end = s.pos + length
        s.pos += n
        result = s._read(out)
        s.trace.append(StepRecord("prefill_image", 1, n, time.perf_counter() - start, int(GlobalCounters.global_mem)))
        return result  # type: ignore[no-any-return]

    # ---- building ----

    def warmup(self) -> dict[str, float]:
        """`VisionModel.warmup` (its image prefill calls through the symbolic program), then each fixed-length program
        until it is captured: the chunk's twice, the others once (none when the set was loaded). After each image
        prefill program is captured, what its calls linked and freed is given back (`_release`): until the set is
        saved and its arena shared, each would hold an arena of its own, 14.2 GiB for the eleven on Qwen4-35B-A3B."""
        self.padding = False
        try:
            spent = super().warmup()
        finally:
            self.padding = True
        if self.programs.restored or not self.lengths:
            return spent
        self._release("image prefill")
        s = self.session
        width = int(s.model.config.dim)
        rng = np.random.default_rng(1)
        start = time.perf_counter()
        for length in reversed(self.lengths):
            n = length - 3  # padded by three rows
            tokens = np.zeros(n, dtype=np.int32)
            rows = rng.standard_normal((n, width)).astype(np.float32) * 0.02
            mask = np.zeros(n, dtype=bool)
            mask[8 : n - 8] = True
            for _ in range(2 if length == max(self.lengths) else 1):
                s.reset()
                if self.length(n) != length:
                    raise RuntimeError(f"a warm-up call of {n} rows would not run the {length}-row program")
                self.prefill(tokens, tokens, rows, mask)
            self._release(f"image prefill {length}")
        spent["fixed image prefill"] = time.perf_counter() - start
        return spent

    def _release(self, name: str) -> None:
        """Unlink a captured program (its arena; its next call links it again) and free the buffers the allocator
        keeps: a capture's own run allocates each intermediate apart, of sizes no other length reuses."""
        from tinygrad import Device

        from ugollm.tg import default_device

        synchronize()
        program = self.programs.jits[name]
        if program.captured is not None:
            program.captured.free_intermediates()
        gc.collect()
        Device[default_device()].allocator.free_cache()

    def share_arenas(self) -> None:
        """Link the captured image prefill programs to one arena: the k-th largest of each program's on a device is
        the k-th buffer of that device, as large as the largest of them (tinygrad plans a program's intermediates
        as views into an int8 arena per device and lane). Their own arenas are freed. A program whose intermediates
        are planned otherwise stops the start: an arena each, 5.5 GiB on Qwen3.8-Flash-Next, would take the machine
        below its floor."""
        from tinygrad import Device
        from tinygrad.dtype import AddrSpace
        from tinygrad.uop.ops import Ops

        from ugollm import sessions
        from ugollm.tg import default_device

        names = ["image prefill", *(f"image prefill {n}" for n in self.lengths)]
        programs = [(n, self.programs.jits[n]) for n in names if self.programs.jits[n].captured is not None]
        plans: list[tuple[Any, list[tuple[Any, Any]]]] = []
        sizes: dict[Any, int] = {}
        for name, program in programs:
            found = [
                u
                for u in program.captured._linear.toposort()
                if u.op is Ops.ALLOC and u.arg.name is None and u.arg.addrspace is AddrSpace.GLOBAL
            ]
            if not found or any(u.dtype != dtypes.int8 for u in found):
                raise RuntimeError(f"{name}: its intermediates are not the memory plan's int8 arenas")
            found.sort(key=lambda u: (str(u.device), -int(u.max_numel())))
            seen: dict[str, int] = defaultdict(int)
            keyed = []
            for u in found:
                key = (u.device, seen[str(u.device)])
                seen[str(u.device)] += 1
                sizes[key] = max(sizes.get(key, 0), int(u.max_numel()))
                keyed.append((u, key))
            plans.append((program, keyed))
        alone = sum(int(u.max_numel()) for _, keyed in plans for u, _ in keyed)
        shared = {key: UOp.new_buffer(key[0], n, dtypes.int8) for key, n in sizes.items()}
        for program, keyed in plans:
            program.captured = sessions.relink(program.captured, {u: shared[key] for u, key in keyed})
        gc.collect()
        Device[default_device()].allocator.free_cache()
        self.shared_arena_bytes, self.unshared_arena_bytes = sum(sizes.values()), alone
        log.info(
            "%d image prefill programs share one arena of %.2f GiB (%.2f GiB apart)",
            len(plans),
            self.shared_arena_bytes / 2**30,
            alone / 2**30,
        )
