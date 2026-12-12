#!/usr/bin/env python3
"""Steps V3 to V6 of docs/08-vision.md, on Qwen4-35B-A3B and Qwen3.8-Flash-Next: images through the runner a server
with `--mmproj` runs.

    tools/vision_check.py MODEL --program-cache DIR --out FILE.json [--mmproj FILE] [--sessions N] [checks ...]

The runner, its session and the vision parts are built as `ugollm serve MODEL --mmproj FILE` builds them
(`ugollm.vision_reuse.serve`: V6's runners over `ugollm.vision.serve`'s for Qwen4-35B-A3B and
`ugollm.vision_flash.serve`'s for Flash-Next), on DIR, a scratch copy of
the saved program directory: the session's own set must load from it (the tool stops before any call otherwise: a
build takes 13 to 21 minutes); the vision set is built in DIR/vision on the first run and loaded by the next. The
checks, in the order given:

  refs      V0's references (tests/golden/vision/<file>.json, llama.cpp v1.1.1 on the CPU): each prompt fed as the
            engine feeds it, from a forgotten state (V3 to V5 started every one over), then llama.cpp's 16 greedy
            tokens fed one at a time (the decode program). At each of the 16 positions: whether our most likely
            token is llama.cpp's, and the difference of the log probabilities of llama.cpp's token. Compared with
            the gate below.
  state     the frame shift on an image prompt, against a run with llama.cpp's own positions: "A" makes the same
            calls with every call's rotary rows written at llama.cpp's positions and no rotation; the production
            run ("B") is rotated back by the frame's total afterwards. The gate (section 15.1, its rotated lines
            restated on 2026-12-11, section 18.3): in the first attention block (only layers without positions
            before it) the dimensions never rotated equal bit for bit; in each segment of the prompt (cut at each
            image's first slot) every slot's rotated dimensions within 1e-3 and every block key within 1e-6, each
            plus the angle error the float32 table's rounding gives it, computed by replaying B's writes and
            rotations on the table's rows; and that angle under the table's own difference from llama.cpp's
            float32 angles at the frame's positions, where B's keys are. Deeper, each family's
            rotated/never-rotated ratio within 1.2x that of A against A in other calls, or of V0's where A in other
            calls is bit for bit A. Controls that must fail it: image rows left as `<|image_pad|>`'s embedding,
            the past not rotated, rows and columns swapped, image tokens at their slots' plain rows.
            `--state-prompt long`: over 16,384 slots of documents, an image, text, a second image (section 18.3).
  bitwise   a text-only call through the image program against the session's own program (a symbolic call of
            the same length): logits and caches compared bit for bit (section 14). With `--speed`, also the same
            call padded to a fixed length through V7's image program and the session's own padded program (a
            prompt's last stretch): logits, caches and the hidden kept for the first draft, bit for bit.
  reuse     after an image request: a text request that shares its first tokens equals a cold run bit for bit
            (no checkpoint of the image request lies in the tokens they share, so it starts over), and a second
            turn that extends the image request runs only its new tokens and agrees with a cold run of the whole
            (within the reference gate's rounding: other calls).
  resume    (V6) each reference prompt resumed from a checkpoint of an earlier request, then llama.cpp's 16 tokens,
            held to the refs gate, and against a cold run (same top token, KL): at the end of its last image's
            stretch (the earlier request asked another question); inside its first image (a checkpoint the tool
            takes there, the request's others dropped: a server takes none inside an image); before its images
            after a text-only request (the same checkpoint and calls as the next two, nothing rotated: their
            control); before its images after an edit (an earlier request had one more user message; the keys
            rotated back), against the control too; and with its
            first image's place taken by another image of the same size in the earlier request (none of the image's
            positions reused). In none may an image the checkpoint lies after join the frame again. Then
            conversations built here: a side request, then the conversation again (a jump past the positions the
            side request overwrote, the keys before it rotated forward; what the load puts in place a cold run's
            bit for bit, the KL to it reported); another conversation taking the session
            over (bit for bit a cold run); the keys before an edit, rotated back at the load, against themselves
            before the image rotated them (the never-rotated dimensions bit for bit, the rotated within 1e-3 a
            slot, the block keys within 1e-6: V0's lines), with controls that must fail (the load's rotation
            skipped, doubled), and 8 rounds of edits there and back (V0's accumulation, section 15.1).
  beside    (with --sessions) two text sessions, session 0 (the one the vision parts were made on) and the next
            free one, decode in batched cycles (--beside-cycles after each call) between the image session's calls
            of an image prompt (--beside-prompt, or long: the state check's long layout), fed as the engine feeds
            it (calls of a chunk): their cycles' rows equal, bit for bit, those of the same schedule without the
            image session's calls, and the image session's logits those of its calls run without the cycles
            between them (section 9.5's table writes, put back after each call, the rotations, and each session's
            copies of the vision programs).

With --sessions N (step V5) the sessions, their runners, batched programs and vision parts are built as `ugollm serve
MODEL --mmproj FILE --sessions N --batch-verify` builds them (`ugollm.vision_sessions.serve.make`), and the checks
run on session --session (1 by default: not the one the vision parts were made on), its positions backed before each
call as the engine backs them. The tool cannot stop before a build then: DIR must hold the sets.

The gate (set from docs/05-qwen4-35b-a3b.md's text records against the same llama.cpp, before any image ran): on
the 112 positions of a file's 7 prompts, the share of positions with llama.cpp's most likely token at least that of
its text record less 5 points (Qwen4 UD-Q4_K_XL 107/112, UD-Q8_K_XL 108/112, Flash-Next UD-Q4_K_XL 108/112), and the
mean log-probability difference at most twice its text record's (0.110, 0.055 and 0.0418). Run through
tools/guard.sh with DEV=KFD+AMD, a FLOOR_GIB, and a scratch CACHEDB.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
GOLDEN = REPO / "tests" / "golden" / "vision"
TEXT_GATE = {  # docs/05: same top token, mean |log-probability difference| of the text records against llama.cpp
    "qwen4-35b-a3b-ud-q4_k_xl": (107 / 112, 0.110),  # re-captured after the Q6_K kernel (section 12)
    "qwen4-35b-a3b-ud-q8_k_xl": (108 / 112, 0.055),  # section 14
    # docs/05, Q1: Flash-Next's stored record against llama.cpp v1.1.1 (set for V4 before any image ran on it)
    "qwen3.8-flash-next-ud-q4_k_xl": (108 / 112, 0.0418),
}
# the state check's deeper line where A in other calls is bit for bit A: V0's "A in other calls" (docs/08, 15.1)
V0_RATIOS = {
    "qwen4": {"keys": 1.27, "block keys": 1.47, "mtp keys": 1.09},
    "flash": {"keys": 1.01, "block keys": 1.23, "mtp keys": 6.1},
}


def log_softmax(row: Any) -> Any:
    import numpy as np

    x = np.asarray(row, dtype=np.float64).reshape(-1)
    m = x.max()
    return x - (m + np.log(np.exp(x - m).sum()))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--program-cache", required=True, type=Path)
    ap.add_argument("--mmproj", default=None, help="default: mmproj-BF16.gguf beside the model's folder")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--prompts", default="", help="comma-separated reference prompt names (default: all 7)")
    ap.add_argument(
        "--state-prompt",
        default="two_images",
        help="a reference prompt's name, or long: over 16,384 slots of documents, then two images apart",
    )
    ap.add_argument("--sessions", type=int, default=0, help="as `--sessions N --batch-verify` (0: one session)")
    ap.add_argument("--session", type=int, default=1, help="with --sessions: the session the checks run on")
    ap.add_argument("--beside-prompt", default="board_4096", help="the beside check's image prompt, or long")
    ap.add_argument("--beside-cycles", type=int, default=4, help="the beside check's cycles after each image call")
    ap.add_argument("--speed", action="store_true", help="step V7's runners (ugollm.vision_speed.runner)")
    ap.add_argument(
        "--symbolic", action="store_true", help="with --speed: every image call through the symbolic program"
    )
    ap.add_argument("checks", nargs="*", default=["refs", "state", "bitwise", "reuse", "resume"])
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    os.environ.setdefault("JITBEAM", "2")  # as both models' servers set it before tinygrad loads (it is in the key)

    from ugollm.weights.resolve import find_model

    path = find_model(args.model)
    mmproj = Path(args.mmproj).expanduser() if args.mmproj else path.parent.parent / "mmproj-BF16.gguf"
    if not mmproj.is_file():
        raise SystemExit(f"no mmproj file at {mmproj}")
    label = path.name.split("-00001-of-")[0].removesuffix(".gguf").lower()
    golden_file = GOLDEN / f"{label}.json"

    from ugollm import device

    device.configure(None)
    import numpy as np

    from ugollm import qwen4
    from ugollm.qwen4.serve import CHUNK, COPY, DRAFTS, EXTEND
    from ugollm.qwen4.tg.tokenizer import Qwen4Tokenizer
    from ugollm.runner.checkpoints import CHECKPOINTS
    from ugollm.server import serve as base_serve
    from ugollm.tg import synchronize
    from ugollm.tg.tokenizer import GGUFTokenizer
    from ugollm.vision import frame as v_frame
    from ugollm.vision import image as v_image
    from ugollm.vision import request as v_request
    from ugollm.vision_flash import serve as flash_serve
    from ugollm.vision_reuse.runner import (
        ReuseFlashVisionRunner,
        ReuseFlashVisionSessionRunner,
        ReuseVisionRunner,
        ReuseVisionSessionRunner,
    )
    from ugollm.vision_sessions import serve as vs_serve
    from ugollm.weights import gguf

    flash = not qwen4.handles(path)  # Qwen3.8-Flash-Next (ugollm.vision_flash)
    sessions = args.sessions > 0
    if sessions:  # as `ugollm serve MODEL --mmproj FILE --program-cache DIR --sessions N --batch-verify` (production's)
        import logging

        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s", datefmt="%H:%M:%S")
        serve_parser = argparse.ArgumentParser()
        base_serve.add_parser(serve_parser.add_subparsers())
        argv = ["serve", str(path), "--mmproj", str(mmproj), "--program-cache", str(args.program_cache)]
        argv += ["--sessions", str(args.sessions), "--batch-verify"] + (["--draft-temperature", "1"] if flash else [])
        serve_args = serve_parser.parse_args(argv)
        why = vs_serve.refusal(serve_args, path)
        if why is not None:
            raise SystemExit(why)
        if not 0 < args.session < args.sessions:
            raise SystemExit(f"--session: 1 to {args.sessions - 1}")
    elif flash:  # the arguments `ugollm serve MODEL --mmproj FILE --program-cache DIR` has, for its refusals and runner
        serve_parser = argparse.ArgumentParser()
        base_serve.add_parser(serve_parser.add_subparsers())
        serve_args = serve_parser.parse_args(
            ["serve", str(path), "--mmproj", str(mmproj), "--program-cache", str(args.program_cache)]
        )
        why = flash_serve.refusal(serve_args, path)
        if why is not None:
            raise SystemExit(why)

    kv = gguf.read(path, header_only=True).kv
    context = int(kv[f"{kv['general.architecture']}.context_length"])
    results: dict[str, Any] = {"model": path.name, "mmproj": mmproj.name, "date": time.strftime("%Y-%m-%d")}

    if sessions:  # the runners `ugollm.vision_reuse.serve` makes (step V6)
        base_runner: Any = ReuseFlashVisionSessionRunner if flash else ReuseVisionSessionRunner
    else:
        base_runner = ReuseFlashVisionRunner if flash else ReuseVisionRunner
    if args.speed:  # those `ugollm.vision_speed.serve` makes (step V7): the fused encoder, fixed-length image calls
        from ugollm.vision_speed import runner as speed_runner

        base_runner = {
            ReuseFlashVisionSessionRunner: speed_runner.SpeedFlashVisionSessionRunner,
            ReuseVisionSessionRunner: speed_runner.SpeedVisionSessionRunner,
            ReuseFlashVisionRunner: speed_runner.SpeedFlashVisionRunner,
            ReuseVisionRunner: speed_runner.SpeedVisionRunner,
        }[base_runner]

    class Runner(base_runner):  # type: ignore[misc,valid-type]
        """The production runner, with the switches the state check and its controls need."""

        mode = "production"  # "true": A, llama.cpp's positions in every call and no rotation
        control = ""  # "pad rows", "no rotation", "swap", "plain rows"
        # while not None, what the calls write and turn, in order: ("write", lo, hi, block lo, frame total) for the
        # keys of slots lo .. hi - 1 and the block keys of the blocks that start in block lo .. hi - 1, written at
        # llama.cpp's positions plus that total; ("rotate", lo, hi, d) as VisionModel.rotate
        log: list[tuple[Any, ...]] | None = None
        # with --speed, while not None: each production image call's slots, the next jump's slot (`room`) and where
        # its padding ended (0: the symbolic program)
        calls: list[dict[str, Any]] | None = None

        def _image_call(self, a: int, b: int) -> Any:
            before = self.frame.total
            if self.mode == "production" and not self.control:
                jumps = getattr(self, "_jumps", None)
                room = jumps[0][0] if jumps else None
                out = super()._image_call(a, b)
                if self.calls is not None and args.speed:
                    self.calls.append({"a": a, "b": b, "room": room, "end": int(self.session.padded_end)})
            else:
                out = image_call_variant(self, a, b)
            if self.log is not None:
                if self.frame.total != before:
                    self.log.append(("rotate", 0, a, self.frame.total - before))
                self.log.append(("write", a, b, a // v_frame.BLOCK * v_frame.BLOCK, self.frame.total))
            return out

        def begin(self, tokens: Any) -> int:
            # a request's media handler brings its pictures again: here, those neither the registry nor the runner
            # keeps (a sessions runner drops a prompt's pictures once fed; one session keeps the last prompt's, but
            # not across a prompt without them, as V6's resume check sends)
            for _, _, ident in v_request.spans([int(t) for t in tokens]):
                kept = self.registry.picture(ident) is not None or (not sessions and ident in self._pictures)
                if ident in known and not kept:
                    self.registry.add(known[ident])
            return int(super().begin(tokens))

        def feed(self, tokens: Any, following: int | None = None) -> Any:
            if sessions:  # backed as the engine backs a session before each call (`Engine._grow`)
                back(self, len(tokens))
            return super().feed(tokens, following)

        def _run_prompt(self, ids: list[int], following: int | None, final: bool) -> Any:
            if self.log is not None:
                here = len(self.tokens)
                self.log.append(
                    ("write", here, here + len(ids), here // v_frame.BLOCK * v_frame.BLOCK, self.frame.total)
                )
            if self.mode != "true" or not self.frame.total:
                return super()._run_prompt(ids, following, final)
            # A: text after an image at llama.cpp's positions, slot - total: those rows for this stretch and the
            # padding a last call may take, put back after it
            here = len(self.tokens)
            hi = min(here + len(ids) + self.chunk, int(self.vision.table.shape[0]) - self.frame.total)
            own = self.vision.read_rows(here, hi)
            self.vision.write_rows(here, self.vision.read_rows(here - self.frame.total, hi - self.frame.total))
            try:
                return super()._run_prompt(ids, following, final)
            finally:
                self.vision.write_rows(here, own)

    known: dict[int, Any] = {}  # the pictures of the prompts made here, by identity id

    def back(r: Any, more: int, end: int = 0) -> None:
        """Back session `r`'s positions to reach `more` tokens past where it stands (`SessionRunner.reach`), and at
        least `end`; stops the check when the pool has no room."""
        pool = r.contexts.pool
        if not pool.grow(r.index, max(r.reach(more), end)):
            raise SystemExit(f"session {r.index}: no room for positions up to {max(r.reach(more), end)}")

    def image_call_variant(r: Runner, a: int, b: int) -> Any:
        """`VisionRunner._image_call` with the state check's switches (`Runner.mode`, `Runner.control`)."""
        prompt, vision = r._prompt, r.vision
        assert prompt is not None
        mask = np.zeros(b - a, dtype=bool)
        rows = np.zeros((b - a, vision.settings.out), dtype=np.float32)
        joining = []
        for first, count, ident in r._spans:
            lo, hi = max(a, first), min(b, first + count)
            if lo >= hi:
                continue
            emb = r._embedding(ident)
            rows[lo - a : hi - a] = emb[lo - first : hi - first]
            mask[lo - a : hi - a] = r.control != "pad rows"
            if not r.frame.holds(ident, first):
                gh, gw = r._image_of(ident).grid
                joining.append(v_frame.Placed(ident, first, gh, gw))
        saving = sum(r.frame.join(p) for p in joining)
        if r.mode == "production" and r.control != "no rotation":
            vision.rotate(0, a, saving)
        lo = a // v_frame.BLOCK * v_frame.BLOCK
        own = vision.read_rows(lo, b)
        positions = r.frame.true_positions(lo, b) if r.mode == "true" else r.frame.positions(lo, b)
        if r.control == "swap":
            positions = positions[:, [0, 2, 1]]
        if r.control == "plain rows":
            positions = np.repeat(np.arange(lo, b)[:, None], 3, axis=1)
        vision.write_rows(lo, vision.frame_rows(positions))
        try:
            model = np.asarray(r._model_ids(prompt[a:b]), dtype=np.int32)
            after = np.append(model[1:], np.int32(r._model_ids([prompt[b]])[0]))
            logits = vision.prefill(model, after, rows, mask)
        finally:
            vision.write_rows(lo, own)
        r._extend(prompt[a:b])
        return np.asarray(logits[0])

    t0 = time.perf_counter()
    made_sessions: Any = None
    if sessions:
        made_sessions = vs_serve.make(serve_args, path, cls=Runner)
        runner = made_sessions.runners[args.session]
    elif flash:
        runner = flash_serve.make_runner(serve_args, path, cls=Runner)
    else:
        runner = Runner(
            path,
            context,
            chunk=CHUNK,
            speculative=DRAFTS,
            checkpoints=CHECKPOINTS,
            copy=COPY,
            programs=args.program_cache,
            extend=EXTEND,
            yarn=None,
        )
    s = runner.session
    if not s.programs.restored:
        print(f"STOP: the session's programs were not restored ({s.programs.note}); nothing was run")
        return 3
    print(
        f"loaded {path.name} in {time.perf_counter() - t0:.0f} s,",
        f"{len(s.programs.loaded)} programs from {s.programs.path}",
    )
    if not sessions:
        runner.warmup()
    tokenizer: Any = GGUFTokenizer(runner.kv) if flash else Qwen4Tokenizer(runner.kv)
    pad = tokenizer.special_tokens[v_request.IMAGE_PAD]

    def ordinary(text: str) -> list[int]:
        """`text`'s tokens with no special token read in it."""
        if flash:
            return list(tokenizer._tok._encode_sentence(text))
        return list(tokenizer.encode_ordinary(text))

    t1 = time.perf_counter()
    if sessions:  # made with the sessions (`ugollm.vision_sessions.serve._vision`)
        vision, notes = made_sessions.vision, made_sessions.notes
        made = vision.programs
        stages, build, restored = notes["stages"], notes["seconds"], notes["restored"]
        results["sessions"] = {
            "sessions": args.sessions,
            "session": args.session,
            "vision taken GiB": round(notes["taken"] / 2**30, 2),
            "copied": notes["holding"],
            "positions": made_sessions.contexts.pool.budget // made_sessions.contexts.pool.per_position,
        }
    else:
        vision = runner.attach(mmproj, args.program_cache / "vision", pad)
        made = vision.programs
        print(f"vision set: {'loaded' if made.restored else 'building'} ({made.note or made.path})")
        restored = made.restored
        stages = vision.warmup()
        runner.forget()
        made.save()
        build = time.perf_counter() - t1
    if args.symbolic:  # V7's fixed-length image calls off: V6's symbolic program for every call
        vision.padding = False
    size = (made.path / "programs.pkl").stat().st_size if made.path and (made.path / "programs.pkl").exists() else 0
    results["vision_set"] = {
        "restored": restored,
        "seconds": round(build, 1),
        "stages": {k: round(v, 1) for k, v in stages.items()},
        "bytes": size,
        "path": str(made.path),
        "note": made.note,
    }
    print(f"vision set {'loaded' if restored else 'built'} in {build:.1f} s ({stages}), {size / 1e6:.0f} MB")

    record = json.loads(golden_file.read_text())
    chosen = [p for p in args.prompts.split(",") if p] or list(record["prompts"])

    def prompt_ids(p: dict[str, Any]) -> list[int]:
        ids = tokenizer.encode(p["text"])
        pictures = [v_image.prepare((GOLDEN / "images" / im["file"]).read_bytes()) for im in p["images"]]
        for pic, im in zip(pictures, p["images"], strict=True):
            assert list(pic.grid) == im["grid"], (pic.grid, im)
        at = [i for i, t in enumerate(ids) if t == pad]
        assert len(at) == len(pictures)
        idents = [runner.registry.add(pic) for pic in pictures]
        known.update(zip(idents, pictures, strict=True))
        out = v_request.expand(ids, at, idents, [pic.tokens for pic in pictures])
        assert len(out) == p["evaluated"], (len(out), p["evaluated"])
        return out

    def long_prompt() -> list[int]:
        """The state check's long layout, at the workload's positions: more than one rotation tile (16,384 slots)
        of this repository's documents, ending off the 4-slot grid; landscape_1024's image (1,024 tokens); text
        enough for the next image to start a stretch of its own; shapes_256's image (256 tokens); a question."""
        special = tokenizer.special_tokens
        rendered = record["prompts"]["two_images"]["text"]  # the model's own chat format, as llama.cpp rendered it
        user, ask = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"
        head = tokenizer.encode(rendered[: rendered.index(user) + len(user)])
        docs = ordinary("\n\n".join((REPO / f).read_text() for f in ("HANDOFF.md", "AGENTS.md", "docs/08-vision.md")))
        take = 16_500
        while (len(head) + take + 1) % v_frame.BLOCK != 2:
            take += 1
        if len(docs) <= take:
            raise SystemExit(f"the long layout needs {take} tokens of documents, not {len(docs)}")
        files = [record["prompts"][k]["images"][0] for k in ("landscape_1024", "shapes_256")]
        pictures = [v_image.prepare((GOLDEN / "images" / im["file"]).read_bytes()) for im in files]
        between = ordinary(
            "\nThe picture above and the one below are two of the project's test images, drawn for its vision "
            "checks. Read the documents first, then look at both pictures.\n"
        )
        tail = tokenizer.encode(
            "\nHow do the two pictures differ, and what do they have to do with the documents above?"
            + rendered[rendered.rindex(ask) :]
        )
        ids = head + docs[:take]
        for k, pic in enumerate(pictures):
            ident = runner.registry.add(pic)
            known[ident] = pic
            ids += [special[v_request.VISION_START], *([ident] * pic.tokens), special[v_request.VISION_END]]
            ids += between if k == 0 else tail
        return ids

    def run_prompt(prompt: list[int]) -> tuple[Any, float]:
        """The prompt fed as the engine feeds it (slices of 4 chunks): the logits after it, and the seconds."""
        t = time.perf_counter()
        fed = runner.begin(prompt)
        logits = None
        while fed < len(prompt):
            piece = prompt[fed : fed + 4 * runner.chunk]
            end = fed + len(piece)
            logits = runner.feed(piece, prompt[end] if end < len(prompt) else None)
            fed = end
        synchronize()
        return np.array(logits, dtype=np.float32), time.perf_counter() - t

    def state(n: int) -> dict[str, Any]:
        """What holds positions after slots 0 .. n-1: each attention block's keys, and its block keys."""
        synchronize()
        out: dict[str, Any] = {}
        for k, b in enumerate(s._attention_blocks()):
            name = "mtp" if b is s.mtp else f"blk{k}"
            out[f"{name}.k"] = b.cache_kv[0, :, :, :n, :].numpy()
            blk = getattr(getattr(b, "indexer", None), "cache_blk", None)
            if blk is not None:
                out[f"{name}.blockkeys"] = blk[:, :, : n // v_frame.BLOCK].float().numpy()
        return out

    rope = int(s.model.config.rope_dim)

    def compare_states(a: dict[str, Any], b: dict[str, Any], firsts: tuple[int, ...] = ()) -> dict[str, Any]:
        """B (or a control) against A. With `firsts` (each image's first slot), the first block's rotated
        differences are also given apart for each segment of the prompt the images' first slots cut it into."""

        def rel(x: Any, y: Any) -> float:
            x, y = x.astype(np.float32), y.astype(np.float32)
            return float(np.sqrt(np.mean((x - y) ** 2)) / max(np.sqrt(np.mean(x**2)), 1e-30))

        def worst(x: Any, y: Any, axes: tuple[int, ...]) -> float:
            x, y = x.astype(np.float32), y.astype(np.float32)
            if x.size == 0:
                return 0.0
            num = np.sqrt(np.sum((x - y) ** 2, axis=axes))
            return float(np.max(num / np.maximum(np.sqrt(np.sum(x**2, axis=axes)), 1e-30)))

        out: dict[str, Any] = {}
        ka, kb = a["blk0.k"], b["blk0.k"]
        out["first keys other max|d|"] = float(np.max(np.abs(ka[..., rope:].astype(np.float32) - kb[..., rope:])))
        out["first keys rotated worst slot"] = worst(ka[..., :rope], kb[..., :rope], (0, 1, 3))
        if "blk0.blockkeys" in a:
            ba, bb = a["blk0.blockkeys"], b["blk0.blockkeys"]
            out["first block keys other max|d|"] = float(np.max(np.abs(ba[:, rope:] - bb[:, rope:])))
            out["first block keys rotated worst block"] = worst(ba[:, :rope], bb[:, :rope], (0, 1))
        # per segment: the slots before the first image (rotated forward and back, by the same rows when one image
        # joined), then from each image's first slot to the next's. An image's call writes the key of the indexer
        # block it starts in, at that block's frame row, so the blocks are cut at first // BLOCK.
        cuts = [0, *firsts, None]
        for k, (lo, hi) in enumerate(itertools.pairwise(cuts)):
            part = "before image 1" if k == 0 else f"from image {k}"
            slots = slice(lo, hi)
            blocks_ = slice(lo // v_frame.BLOCK, None if hi is None else hi // v_frame.BLOCK)
            out[f"first keys rotated worst slot, {part}"] = worst(
                ka[:, :, slots, :rope], kb[:, :, slots, :rope], (0, 1, 3)
            )
            if "blk0.blockkeys" in a:
                out[f"first block keys rotated worst block, {part}"] = worst(
                    ba[:, :rope, blocks_], bb[:, :rope, blocks_], (0, 1)
                )
        ratios: dict[str, float] = {}
        for key in a:
            name, kind = key.split(".")
            if name == "blk0":
                continue
            fam = ("mtp " if name == "mtp" else "") + ("keys" if kind == "k" else "block keys")
            x, y = (a[key][..., :rope], b[key][..., :rope]) if kind == "k" else (a[key][:, :rope], b[key][:, :rope])
            xo, yo = (a[key][..., rope:], b[key][..., rope:]) if kind == "k" else (a[key][:, rope:], b[key][:, rope:])
            other = rel(xo, yo)
            ratio = rel(x, y) / other if other > 0 else (0.0 if rel(x, y) == 0 else float("inf"))
            ratios[fam] = max(ratios.get(fam, 0.0), ratio)
        out["ratios"] = ratios
        return out

    for check in args.checks:
        print(f"--- {check}")
        if check == "refs":
            rows = []
            for name in chosen:
                p = record["prompts"][name]
                prompt = prompt_ids(p)
                runner.forget()  # cold, as in V3 to V5 (a prompt may now resume from an earlier one's checkpoint)
                enc0, encs0 = runner.encodes, runner.encode_seconds
                logits, seconds = run_prompt(prompt)
                encoded = runner.encode_seconds - encs0
                agree, diffs, intop = 0, [], 0
                for step in p["steps"]:
                    lp = log_softmax(logits)
                    ref_tok = int(step["token"])
                    agree += int(int(np.argmax(lp)) == ref_tok)
                    diffs.append(abs(float(lp[ref_tok]) - float(step["logprob"])))
                    ours_top = set(np.argsort(-lp)[:8].tolist())
                    intop += len(ours_top & {int(t) for t, _ in step["top"]})
                    logits = np.array(runner.feed([ref_tok]), dtype=np.float32)
                    if not np.isfinite(logits).all():
                        raise SystemExit(f"{name}: non-finite logits")
                row = {
                    "prompt": name,
                    "tokens": len(prompt),
                    "images": [im["tokens"] for im in p["images"]],
                    "same_top": agree,
                    "positions": len(p["steps"]),
                    "mean_lp_diff": float(np.mean(diffs)),
                    "max_lp_diff": float(np.max(diffs)),
                    "first_lp_diff": diffs[0],
                    "top8_overlap": intop / (8 * len(p["steps"])),
                    "prefill_seconds": round(seconds, 3),
                    "encode_seconds": round(encoded, 3),
                    "encodes": runner.encodes - enc0,
                }
                rows.append(row)
                print(json.dumps(row))
            total = sum(r["same_top"] for r in rows)
            positions = sum(r["positions"] for r in rows)
            mean = float(np.mean([d for r in rows for d in [r["mean_lp_diff"]] * r["positions"]]))
            worst = max(r["max_lp_diff"] for r in rows)
            text_top, text_mean = TEXT_GATE[label]
            passed = total / positions >= text_top - 0.05 and mean <= 2 * text_mean
            results["refs"] = {
                "rows": rows,
                "same_top": f"{total}/{positions}",
                "mean_lp_diff": mean,
                "max_lp_diff": worst,
                "gate": {"same_top_at_least": text_top - 0.05, "mean_at_most": 2 * text_mean},
                "passed": passed,
                "rotations": vision.rotations,
                "rotation_seconds": round(vision.rotation_seconds, 3),
            }
            print(
                f"refs: same top {total}/{positions}, mean |dlp| {mean:.4f}, max {worst:.3f}:",
                "PASS" if passed else "FAIL",
            )
        elif check == "state":
            prompt = long_prompt() if args.state_prompt == "long" else prompt_ids(record["prompts"][args.state_prompt])
            n = len(prompt)
            runner.forget()

            angle_report: dict[str, Any] = {}

            def angles(n: int, log: list[tuple[Any, ...]]) -> dict[str, Any]:
                """After the production run, from the table's own float32 rows: the largest angle, per segment and
                over the pairs, between where B's keys end up once rotated back to llama.cpp's positions and A's
                rows. The run's writes and rotations (`Runner.log`) are replayed on the rows: a key holds the row
                of its frame position when its call wrote it, times the row of each later rotation, times the
                conjugate of the frame total's row (the check's rotation back). Beside it, two yardsticks at A's
                positions: the table's own angles against float64 (p times the frequency) and against llama.cpp's
                float32 angles (ggml_mrope_cache_init's running product, ggml-cpu/ops.cpp:6351-6418, emulated)."""
                fr = runner.frame
                half = rope // 2
                firsts = [im.first for im in fr.images]

                def z(table_rows: Any) -> Any:
                    r = np.asarray(table_rows, dtype=np.float64)
                    return r[..., :half] + 1j * r[..., half:]

                tp = fr.true_positions(0, n)
                starts = np.arange(0, n, v_frame.BLOCK)
                keys = np.zeros((n, half), dtype=np.complex128)
                blocks = np.zeros((len(starts), half), dtype=np.complex128)
                for event in log:
                    if event[0] == "write":
                        _, lo, hi, blo, total = event
                        keys[lo:hi] = z(vision.frame_rows(tp[lo:hi] + total))
                        chosen = (starts >= blo) & (starts < hi)
                        blocks[chosen] = z(vision.frame_rows(tp[starts[chosen]] + total))
                    else:
                        _, lo, hi, d = event
                        turn = z(vision.read_rows(d, d + 1)[0])
                        keys[lo:hi] *= turn
                        blocks[(starts >= lo) & (starts < hi)] *= turn
                back = np.conj(z(vision.read_rows(fr.total, fr.total + 1)[0]))
                slot_err = np.abs(np.angle(keys * back * np.conj(z(vision.frame_rows(tp)))))
                block_err = np.abs(np.angle(blocks * back * np.conj(z(vision.frame_rows(tp[starts])))))
                out: dict[str, Any] = {"positions": [int(tp.min()), int(tp.max() + fr.total)]}
                cuts = [0, *firsts, n]
                for k, (lo, hi) in enumerate(itertools.pairwise(cuts)):
                    part = "before image 1" if k == 0 else f"from image {k}"
                    out[f"keys' angle, {part}"] = float(slot_err[lo:hi].max()) if hi > lo else 0.0
                    blo, bhi = lo // v_frame.BLOCK, hi // v_frame.BLOCK if hi < n else len(starts)
                    out[f"block keys' angle, {part}"] = float(block_err[blo:bhi].max()) if bhi > blo else 0.0
                theta = float(s.model.config.rope_theta)
                comp = vision.components
                scale = np.power(np.float32(theta), np.float32(-2.0 / rope), dtype=np.float32)

                def gap(x: Any, y: Any) -> float:
                    return float(np.max(np.abs(np.angle(np.exp(1j * (x - y))))))

                def yardsticks(at: Any) -> tuple[float, float]:
                    """At positions `at` (m, 3): the table's angles against float64 and against llama.cpp's."""
                    ours = np.angle(z(vision.frame_rows(at)))
                    exact = at[:, comp].astype(np.float64) * theta ** (-2.0 * np.arange(half) / rope)
                    running = at.astype(np.float32)  # one running angle per component, as llama.cpp keeps them
                    ref = np.empty((len(at), half), dtype=np.float64)
                    for i in range(half):
                        ref[:, i] = running[:, comp[i]]
                        running = (running * scale).astype(np.float32)
                    return gap(ours, exact), gap(ours, ref)

                out["table against float64"], out["table against llama.cpp's float32 angles"] = yardsticks(tp)
                framed = yardsticks(tp + fr.total)
                out["at the frame's positions: table against float64"] = framed[0]
                out["at the frame's positions: table against llama.cpp's float32 angles"] = framed[1]
                out["one float32 ulp of the largest frame angle"] = float(np.spacing(np.float32(tp.max() + fr.total)))
                return out

            def run_mode(
                mode: str,
                control: str = "",
                split: int = 0,
                prompt: list[int] = prompt,
                n: int = n,
                angle_report: dict[str, Any] = angle_report,
            ) -> dict[str, Any]:
                runner.forget()
                runner.mode, runner.control = mode, control
                try:
                    if split:  # A in other calls: the first text stretch in two calls
                        runner.begin(prompt)
                        runner.feed(prompt[:split], prompt[split])
                        rest = prompt[split:]
                        fed = split
                        while fed < n:
                            piece = rest[fed - split : fed - split + 4 * runner.chunk]
                            end = fed + len(piece)
                            runner.feed(piece, prompt[end] if end < n else None)
                            fed = end
                    else:
                        if mode == "production" and not control:
                            runner.log = []
                        run_prompt(prompt)
                    total = runner.frame.total
                    if runner.log is not None:
                        angle_report.update(angles(n, runner.log))
                    if mode == "production":
                        vision.rotate(0, n, -total)  # back to llama.cpp's positions
                    return state(n)
                finally:
                    runner.mode, runner.control, runner.log = "production", "", None

            first_image = next(i for i, t in enumerate(prompt) if t >= v_request.IDENTITY_BASE)
            firsts = tuple(
                i for i, t in enumerate(prompt) if t >= v_request.IDENTITY_BASE and (i == 0 or prompt[i - 1] != t)
            )
            a = run_mode("true")
            a2 = run_mode("true", split=max(1, first_image // 2))
            base = compare_states(a, a2)
            out: dict[str, Any] = {"prompt": args.state_prompt, "tokens": n, "images at": list(firsts)}
            out["A in other calls"] = base
            print("A in other calls:", json.dumps(base))
            for control in ("", "pad rows", "no rotation", "swap", "plain rows"):
                got = compare_states(a, run_mode("production", control), firsts)
                # the gate (section 15.1, its rotated lines restated on 2026-12-11, section 18.3): in the first
                # block the never-rotated dimensions equal; in each segment every slot's rotated dimensions within
                # 1e-3 plus the angle the float32 table's rounding gives them, every block key within 1e-6 plus
                # its own; and that angle under the table's own difference from llama.cpp's float32 angles at the
                # frame's positions (where B's keys are; decided 2026-12-11). The
                # controls are held to B's angles. Deeper: each family's ratio at most 1.2x that of A in other
                # calls, or of V0's (15.1) where this prompt's A in other calls is bit for bit A
                ang = angle_report
                segments = ["before image 1", *[f"from image {k}" for k in range(1, len(firsts) + 1)]]
                within = all(
                    got[f"first keys rotated worst slot, {part}"] <= 1e-3 + ang[f"keys' angle, {part}"]
                    and got.get(f"first block keys rotated worst block, {part}", 0.0)
                    <= 1e-6 + ang[f"block keys' angle, {part}"]
                    for part in segments
                )
                predicted = max(ang[f"{kind} angle, {part}"] for kind in ("keys'", "block keys'") for part in segments)
                reference = ang["at the frame's positions: table against llama.cpp's float32 angles"]
                under_reference = predicted <= reference
                first_ok = got["first keys other max|d|"] == 0 and within and under_reference
                v0 = V0_RATIOS["flash" if flash else "qwen4"]
                baseline = base["ratios"] if any(base["ratios"].values()) else v0
                deep_ok = all(v <= 1.2 * baseline[f] for f, v in got["ratios"].items() if f in baseline)
                got["deeper baseline"] = "A in other calls" if baseline is not v0 else "V0's (15.1)"
                got["first block within the table's rounding"] = bool(within)
                got["that rounding under the table's difference from llama.cpp"] = bool(under_reference)
                got["passed"] = bool(first_ok and deep_ok)
                # V0's fixed lines, as they were before the restatement
                got["within V0's fixed lines (1e-3, 1e-6)"] = bool(
                    got["first keys rotated worst slot"] <= 1e-3
                    and got.get("first block keys rotated worst block", 0.0) <= 1e-6
                )
                if not control:
                    got["angles"] = dict(angle_report)
                out[control or "B"] = got
                expect = "PASS" if not control else "FAIL"
                print(
                    f"{control or 'B'}: {json.dumps(got)} -> {'PASS' if got['passed'] else 'FAIL'} (expected {expect})"
                )
            out["first image slot"] = first_image
            results["state"] = out
        elif check == "bitwise":
            ids = tokenizer.encode((REPO / "AGENTS.md").read_text())[:1000]
            runner.forget()
            if sessions:  # the session's own places active (the calls below go to the session directly)
                back(runner, len(ids))
                runner._hold()
            s.reset()
            l1 = np.array(s.prefill(ids, wait_each=False, following=ids[-1], ends=False), dtype=np.float32)
            s1 = state(len(ids))
            runner.forget()
            s.reset()
            t = np.asarray(ids, dtype=np.int32)
            after = np.append(t[1:], np.int32(ids[-1]))
            zeros = np.zeros((len(ids), vision.settings.out), dtype=np.float32)
            if args.speed:  # the symbolic program here; the fixed-length one below
                vision.padding = False
            try:
                l2 = np.array(vision.prefill(t, after, zeros, np.zeros(len(ids), dtype=bool)), dtype=np.float32)
            finally:
                if args.speed:
                    vision.padding = not args.symbolic
            s2 = state(len(ids))
            same_logits = bool(np.array_equal(l1, l2))
            same_state = all(np.array_equal(s1[k], s2[k]) for k in s1)
            worst = max(float(np.max(np.abs(s1[k].astype(np.float32) - s2[k]))) for k in s1)
            results["bitwise"] = {
                "tokens": len(ids),
                "logits_identical": same_logits,
                "logits_max_diff": float(np.max(np.abs(l1 - l2))),
                "state_identical": same_state,
                "state_max_diff": worst,
            }
            # V7: a call padded to a fixed length, through the image program and the session's own
            if args.speed and not args.symbolic:
                runner.forget()
                if sessions:
                    back(runner, len(ids))
                    runner._hold()
                s.reset()
                p1 = np.array(s.prefill(ids, wait_each=False, following=ids[-1], ends=True), dtype=np.float32)
                ps1, vh1, end1 = state(len(ids)), s._vh.numpy(), int(s.padded_end)
                runner.forget()
                s.reset()
                vision.room = None
                length = vision.length(len(ids))
                p2 = np.array(vision.prefill(t, after, zeros, np.zeros(len(ids), dtype=bool)), dtype=np.float32)
                ps2, vh2, end2 = state(len(ids)), s._vh.numpy(), int(s.padded_end)
                results["bitwise"]["padded"] = {
                    "length": length,
                    "padded_end": [end1, end2],
                    "logits_identical": bool(np.array_equal(p1, p2)),
                    "logits_max_diff": float(np.max(np.abs(p1 - p2))),
                    "state_identical": all(np.array_equal(ps1[k], ps2[k]) for k in ps1),
                    "state_max_diff": max(float(np.max(np.abs(ps1[k].astype(np.float32) - ps2[k]))) for k in ps1),
                    "kept_hidden_identical": bool(np.array_equal(vh1, vh2)),
                }
            print(json.dumps(results["bitwise"]))
            runner.forget()
        elif check == "reuse":
            p = record["prompts"]["shapes_64"]
            image_prompt = prompt_ids(p)
            runner.forget()
            run_prompt(image_prompt)
            # a text request with the image request's first tokens (its system prompt): must start over
            text = tokenizer.encode(p["text"].split("<|vision_start|>")[0] + "What is two plus two?<|im_end|>\n"
                                    "<|im_start|>assistant\n<think>\n")  # fmt: skip
            after_image, _ = run_prompt(text)
            reused_after_image = runner.reused
            runner.forget()
            cold, _ = run_prompt(text)
            # a second turn that extends the image request
            runner.forget()
            run_prompt(prompt_ids(p))
            gen = [int(st["token"]) for st in p["steps"][:8]]
            for tok in gen:
                runner.feed([tok])
            more = tokenizer.encode("</think>\n\nA few shapes.<|im_end|>\n<|im_start|>user\nWhat colour is the "
                                    "largest one?<|im_end|>\n<|im_start|>assistant\n<think>\n")  # fmt: skip
            again = prompt_ids(p) + gen + more
            second, _ = run_prompt(again)
            reused = runner.reused
            runner.forget()
            cold_second, _ = run_prompt(prompt_ids(p) + gen + more)
            la, lb = log_softmax(second), log_softmax(cold_second)
            results["reuse"] = {
                "text_after_image_identical_to_cold": bool(np.array_equal(after_image, cold)),
                "text_after_image_reused": reused_after_image,
                "second_turn_tokens": len(again),
                "second_turn_reused": reused,
                "second_turn_same_top": bool(int(np.argmax(la)) == int(np.argmax(lb))),
                "second_turn_kl": float(np.sum(np.exp(lb) * (lb - la))),
            }
            print(json.dumps(results["reuse"]))
            runner.forget()
        elif check == "resume":
            import hashlib

            Runner.calls = []  # every production image call of the check (--speed)

            special = tokenizer.special_tokens
            text_top, text_mean = TEXT_GATE[label]

            def feed_prompt(
                prompt: list[int], mark: int = 0, at_mark: Any = None, after_begin: Any = None, at_load: Any = None
            ) -> dict[str, Any]:
                """`prompt` fed as the engine feeds it (slices of 4 chunks from where `begin` puts the state), cut
                also at `mark`, where a checkpoint is taken as `_checkpoint` takes one and `at_mark` called;
                `after_begin` is called after `begin`, `at_load` with a checkpoint's position after each load. The
                logits after it, where `begin` put the state, the loads, the key ranges realigned, and the images
                listed after `begin` and at the end."""
                before = (runner.realigns, runner.realigned_loads)
                loads: list[int] = []
                original = runner._load

                def spy(checkpoint: Any) -> None:
                    loads.append(int(checkpoint.pos))
                    original(checkpoint)
                    if at_load is not None:
                        at_load(int(checkpoint.pos))

                runner._load = spy
                runner.log = []  # the image calls' rotations ("rotate", 0, a, d), as the state check records them
                try:
                    fed = start = runner.begin(prompt)
                    if runner._begin_error is not None:
                        raise SystemExit(f"resume: begin failed: {runner._begin_error}")
                    listed = [(p.identity, p.first) for p in runner.frame.images]
                    if after_begin is not None:
                        after_begin()
                    logits = None
                    while fed < len(prompt):
                        end = min(fed + 4 * runner.chunk, len(prompt))
                        if fed < mark < end:
                            end = mark
                        out = runner.feed(prompt[fed:end], prompt[end] if end < len(prompt) else None)
                        if len(out):
                            logits = out
                        fed = end
                        if mark and fed == mark:
                            if len(runner.tokens) != mark:
                                raise SystemExit(f"resume: {len(runner.tokens)} tokens held at the mark {mark}")
                            runner._checkpoint(prompt=True)
                            if at_mark is not None:
                                at_mark()
                    synchronize()
                    joins = [int(e[3]) for e in runner.log if e[0] == "rotate"]
                finally:
                    del runner._load  # the class's again
                    runner.log = None
                if logits is None or not np.isfinite(np.asarray(logits, dtype=np.float32)).all():
                    raise SystemExit("resume: no logits, or non-finite ones")
                return {
                    "logits": np.array(logits, dtype=np.float32),
                    "start": int(start),
                    "reused": int(runner.reused),
                    "loads": loads,
                    "realigned": runner.realigns - before[0],
                    "realigned loads": runner.realigned_loads - before[1],
                    "listed": listed,
                    "held": [(p.identity, p.first) for p in runner.frame.images],
                    "joins": joins,
                }

            def follow(p: dict[str, Any], logits: Any) -> tuple[int, list[float]]:
                """llama.cpp's 16 greedy tokens fed one at a time after the prompt: the positions where our most likely
                token is llama.cpp's, and the differences of the log probabilities of llama.cpp's tokens."""
                agree, diffs = 0, []
                for step in p["steps"]:
                    lp = log_softmax(logits)
                    tok = int(step["token"])
                    agree += int(int(np.argmax(lp)) == tok)
                    diffs.append(abs(float(lp[tok]) - float(step["logprob"])))
                    logits = np.array(runner.feed([tok]), dtype=np.float32)
                    if not np.isfinite(logits).all():
                        raise SystemExit("resume: non-finite logits")
                return agree, diffs

            def against(resumed: Any, cold: Any) -> dict[str, Any]:
                la, lb = log_softmax(resumed), log_softmax(cold)
                return {
                    "same top as cold": bool(int(np.argmax(la)) == int(np.argmax(lb))),
                    "kl to cold": float(np.sum(np.exp(lb) * (lb - la))),
                    "identical to cold": bool(np.array_equal(resumed, cold)),
                }

            def recurrent() -> list[Any]:
                """The DeltaNet blocks' recurrent and convolution states (and the n-gram embedding's), as a
                checkpoint copies them."""
                synchronize()
                return [t.numpy() for t in s._state_tensors()]

            def apart(a: dict[str, Any], b: dict[str, Any], cuts: list[int]) -> dict[str, Any]:
                """Every attention block's keys (`state`'s) against another's, slots `cuts[i]` .. `cuts[i+1]` - 1 apart:
                identical, and the largest difference."""
                out = {}
                for lo, hi in itertools.pairwise(cuts):
                    same, worst = True, 0.0
                    for key in a:
                        if key.endswith(".k") and hi > lo:
                            ka_, kb_ = a[key][:, :, lo:hi].astype(np.float32), b[key][:, :, lo:hi].astype(np.float32)
                            same = same and bool(np.array_equal(ka_, kb_))
                            worst = max(worst, float(np.max(np.abs(ka_ - kb_))))
                    out[f"keys {lo}..{hi - 1}"] = {"identical": same, "max|d|": worst}
                return out

            def greedy(logits: Any, k: int) -> list[int]:
                """`k` tokens generated greedily after `logits`, fed one at a time."""
                out = []
                for _ in range(k):
                    tok = int(np.argmax(logits))
                    out.append(tok)
                    logits = np.array(runner.feed([tok]), dtype=np.float32)
                return out

            def mirrored(pic: Any) -> Any:
                """Another picture of the same size: `pic` mirrored (another identity, the same grid)."""
                pixels = np.ascontiguousarray(pic.pixels[:, ::-1])
                return v_image.Picture(pixels, hashlib.sha256(b"mirrored" + pic.digest).digest())

            def where(pos: int, found: list[tuple[int, int, int]], n: int) -> str:
                """Where `pos` lies against the prompt's images."""
                stretches = v_frame.stretches(found, n)
                for k, (first, count, _) in enumerate(found, 1):
                    if first < pos < first + count:
                        return f"inside image {k}, at {pos - first} of {count}"
                for st in stretches:
                    if st.images_end <= pos <= st.end:
                        return f"{pos - st.images_end} after an image's last token (its stretch ends {st.end - pos} on)"
                before = [first for first, _, _ in found if first > pos]
                return (
                    f"{before[0] - pos} before image {len(found) - len(before) + 1}" if before else "after the images"
                )

            def table_angle(shifts: list[int]) -> float:
                """The largest angle the float32 table's rows leave after rotations by `shifts`, which sum to 0: the
                rotations multiply each key's rotated pairs by those rows, each a rounding of its exact angle, so
                they cancel exactly only when the rows do (a shift and its negation do; +240, +56 and -296 do not).
                The restated gate's allowance for it (section 18.3, decided 2026-12-11)."""
                half = rope // 2
                product = np.ones(half, dtype=np.complex128)
                for d in shifts:
                    row = np.asarray(vision.read_rows(abs(d), abs(d) + 1)[0], dtype=np.float64)
                    z = row[:half] + 1j * row[half:]
                    product *= z if d >= 0 else np.conj(z)
                return float(np.max(np.abs(np.angle(product))))

            def round_trip(a: dict[str, Any], b: dict[str, Any], allow: float = 0.0) -> dict[str, Any]:
                """Keys (`state`'s) against the same keys after other rotations, over every attention block and MTP
                given: the never-rotated dimensions' largest difference, the rotated dimensions' worst slot and RMS
                (relative), the block keys' worst block (relative). The gate: the never-rotated dimensions equal, the
                rotated within 1e-3 a slot and the block keys within 1e-6 a block (V0's lines, 15.1), each plus
                `allow`, the table's angle (`table_angle`; the restated gate, 18.3)."""
                other, slot_, rms, block = 0.0, 0.0, 0.0, 0.0
                axes: tuple[int, ...]
                for key in a:
                    x, y = a[key].astype(np.float32), b[key].astype(np.float32)
                    if key.endswith(".k"):
                        xr, yr, xo, yo, axes = x[..., :rope], y[..., :rope], x[..., rope:], y[..., rope:], (0, 1, 3)
                    else:
                        xr, yr, xo, yo, axes = x[:, :rope], y[:, :rope], x[:, rope:], y[:, rope:], (0, 1)
                    if xo.size:
                        other = max(other, float(np.max(np.abs(xo - yo))))
                    num = np.sqrt(np.sum((xr - yr) ** 2, axis=axes))
                    worst_ = float(np.max(num / np.maximum(np.sqrt(np.sum(xr**2, axis=axes)), 1e-30)))
                    if key.endswith(".k"):
                        slot_ = max(slot_, worst_)
                        rel = float(np.sqrt(np.mean((xr - yr) ** 2)) / max(float(np.sqrt(np.mean(xr**2))), 1e-30))
                        rms = max(rms, rel)
                    else:
                        block = max(block, worst_)
                return {
                    "identical": all(np.array_equal(a[k], b[k]) for k in a),
                    "never-rotated max|d|": other,
                    "rotated worst slot": slot_,
                    "rotated rms": rms,
                    "block keys worst block": block,
                    "table's angle": allow,
                    "within the lines": bool(other == 0 and slot_ <= 1e-3 + allow and block <= 1e-6 + allow),
                }

            def same_calls(c: dict[str, Any], e: dict[str, Any], cut: int, allow: float) -> dict[str, Any]:
                """A state after the prompt against the control's, both from the same checkpoint at `cut` and the
                same calls, only the keys before `cut` taken there and back by a rotation: in the first attention
                block (only layers without positions before it) every key from `cut` on bit for bit, and the block
                keys of the blocks that start there; before it, the round trip's rounding (`round_trip`); deeper, each
                family's rotated/never-rotated ratio within 1.2x V0's (15.1), as the state check."""
                kc, ke = c["blk0.k"], e["blk0.k"]
                differ = np.any(kc[:, :, cut:] != ke[:, :, cut:], axis=(0, 1, 3))
                out: dict[str, Any] = {"first keys from the checkpoint identical": not bool(differ.any())}
                if differ.any():
                    out["first differing slot"] = cut + int(np.argmax(differ))
                before_c, before_e = {"blk0.k": kc[:, :, :cut]}, {"blk0.k": ke[:, :, :cut]}
                if "blk0.blockkeys" in c:
                    b0 = -(-cut // v_frame.BLOCK)
                    bc, be = c["blk0.blockkeys"], e["blk0.blockkeys"]
                    out["first block keys from the checkpoint identical"] = bool(
                        np.array_equal(bc[:, :, b0:], be[:, :, b0:])
                    )
                    before_c["blk0.blockkeys"], before_e["blk0.blockkeys"] = bc[:, :, :b0], be[:, :, :b0]
                out["first block before the checkpoint"] = round_trip(before_c, before_e, allow)
                v0 = V0_RATIOS["flash" if flash else "qwen4"]
                ratios = compare_states(c, e)["ratios"]
                out["deeper ratios"] = ratios
                deep = all(v <= 1.2 * v0[f] for f, v in ratios.items() if f in v0)
                out["as predicted"] = bool(
                    out["first keys from the checkpoint identical"]
                    and out.get("first block keys from the checkpoint identical", True)
                    and out["first block before the checkpoint"]["within the lines"]
                    and deep
                )
                return out

            # ---- A: the reference prompts, resumed
            rendered = record["prompts"]["two_images"]["text"]
            user_tag, ask = "<|im_start|>user\n", "<|im_end|>\n<|im_start|>assistant\n"
            closing = rendered[rendered.rindex(ask) :]
            unrotated: Any = None
            at_load: dict[str, Any] = {}  # the edit's keys before the image rotated them, and after the load
            after_prompt: dict[str, Any] = {}  # the states after the prompt of the edit and of its control
            variants = (
                "at the stretch end",
                "inside an image",
                "text before the images",
                "edit before the images",
                "another image",
            )
            table: dict[str, list[dict[str, Any]]] = {v: [] for v in ("cold", *variants)}
            for name in chosen:
                p = record["prompts"][name]
                ids = prompt_ids(p)
                n = len(ids)
                found = v_request.spans(ids)
                first, count, ident = found[0]
                end = v_frame.stretches(found, n)[-1].end  # where the last image's stretch ends
                user = max(i for i in range(first) if ids[i] == special["<|im_start|>"])  # the user turn
                runner.forget()
                runner.mode = "true"  # A: llama.cpp's positions in every call, nothing rotated (the state check's)
                try:
                    true_logits = feed_prompt(ids)["logits"]
                finally:
                    runner.mode = "production"
                runner.forget()
                cold = feed_prompt(ids)
                cold_logits = cold["logits"]
                agree, diffs = follow(p, cold_logits)
                to_a = against(cold_logits, true_logits)
                table["cold"].append(
                    {
                        "prompt": name,
                        "same_top": agree,
                        "mean_lp_diff": float(np.mean(diffs)),
                        "same top as A": to_a["same top as cold"],
                        "kl to A": to_a["kl to cold"],
                    }
                )
                for variant in variants:
                    runner.forget()
                    if variant == "at the stretch end":
                        earlier = ids[:end] + tokenizer.encode(
                            " Name one thing in it.<|im_end|>\n<|im_start|>assistant\n<think>\n"
                        )
                        feed_prompt(earlier, mark=end)
                        resume_at = end
                    elif variant == "inside an image":
                        resume_at = first + count // 2
                        feed_prompt(ids, mark=resume_at)
                        runner.checkpoints.items = [c for c in runner.checkpoints.items if c.pos == resume_at]
                    elif variant == "text before the images":  # the same checkpoint and calls, nothing rotated
                        feed_prompt(ids[:user] + tokenizer.encode(f"{user_tag}Hello.{closing}"), mark=user)
                        resume_at = user
                    elif variant == "edit before the images":
                        extra = tokenizer.encode("<|im_start|>user\nAn earlier message, edited away since.<|im_end|>\n")
                        at_load.clear()
                        at_load["joins"] = feed_prompt(
                            ids[:user] + extra + ids[user:],
                            mark=user,
                            at_mark=lambda d=at_load, k=user: d.update({"before": state(k)}),
                        )["joins"]
                        resume_at = user
                    else:
                        twin = mirrored(known[ident])
                        twin_id = runner.registry.add(twin)
                        known[twin_id] = twin
                        feed_prompt([twin_id if t == ident else t for t in ids], mark=user)
                        resume_at = user
                    got = feed_prompt(
                        ids,
                        after_begin=None
                        if variant != "edit before the images"
                        else lambda d=at_load, k=user: d.update({"after": state(k)}),
                    )
                    if variant in ("text before the images", "edit before the images"):
                        after_prompt[variant] = state(n)
                    agree, diffs = follow(p, got["logits"])
                    start = got["start"]
                    joined = [place for place in got["held"] if place not in got["listed"]]
                    again = [first_ for _, first_ in joined if first_ < start]  # an image the state already held
                    row = {
                        "prompt": name,
                        "tokens": n,
                        "resumed at": start,
                        "expected at": resume_at,
                        "where": where(start, found, n),
                        "run": n - got["reused"],
                        "keys realigned (ranges)": got["realigned"],
                        "images listed by the load": len(got["listed"]),
                        "images joined after": len(joined),
                        "images joined again": len(again),
                        "same_top": agree,
                        "mean_lp_diff": float(np.mean(diffs)),
                        "max_lp_diff": float(np.max(diffs)),
                        **against(got["logits"], cold_logits),
                    }
                    ok = start == resume_at and not again and len(got["held"]) == len(found)
                    if variant == "edit before the images":
                        ok = ok and got["realigned"] >= 1
                    if variant == "another image":
                        ok = ok and start <= first
                    if variant == "text before the images":
                        unrotated = got["logits"]
                        ok = ok and got["realigned"] == 0
                    if variant == "edit before the images":  # the keys at the load; the state against the control
                        # the keys before the checkpoint: the earlier request's joins, then the load's rotation back
                        shifts = [*at_load["joins"], -sum(at_load["joins"])]
                        allow = table_angle(shifts)
                        row["rotations there and back"] = shifts
                        row["keys at the load"] = round_trip(at_load["before"], at_load["after"], allow)
                        row["state against the control"] = same_calls(
                            after_prompt["text before the images"], after_prompt[variant], user, allow
                        )
                        ok = (
                            ok
                            and row["keys at the load"]["within the lines"]
                            and row["state against the control"]["as predicted"]
                        )
                    if variant in ("edit before the images", "another image"):  # the rotation's own effect
                        alike = against(got["logits"], unrotated)
                        row["same top as unrotated"] = alike["same top as cold"]
                        row["kl to unrotated"] = alike["kl to cold"]
                    to_a = against(got["logits"], true_logits)  # the frame shift's: against llama.cpp's positions
                    row["same top as A"] = to_a["same top as cold"]
                    row["kl to A"] = to_a["kl to cold"]
                    row["as expected"] = bool(ok)
                    table[variant].append(row)
                    print(variant, json.dumps(row))
            summary: dict[str, Any] = {}
            for variant, rows_ in table.items():
                total = sum(r["same_top"] for r in rows_)
                positions = 16 * len(rows_)
                mean = float(np.mean([r["mean_lp_diff"] for r in rows_]))
                within = total / positions >= text_top - 0.05 and mean <= 2 * text_mean
                line: dict[str, Any] = {"same_top": f"{total}/{positions}", "mean_lp_diff": mean, "gate": within}
                if variant != "cold":
                    line["as expected"] = all(r["as expected"] for r in rows_)
                    line["same top as cold"] = sum(r["same top as cold"] for r in rows_)
                    line["largest kl to cold"] = max(r["kl to cold"] for r in rows_)
                line["same top as A"] = sum(r["same top as A"] for r in rows_)
                line["largest kl to A"] = max(r["kl to A"] for r in rows_)
                if variant != "cold":
                    if "kl to unrotated" in rows_[0]:
                        line["same top as unrotated"] = sum(r["same top as unrotated"] for r in rows_)
                        line["largest kl to unrotated"] = max(r["kl to unrotated"] for r in rows_)
                    line["passed"] = bool(within and line["as expected"])
                summary[variant] = line
                print(variant, json.dumps(line))

            # ---- B: conversations built here
            head = tokenizer.encode(rendered[: rendered.index(user_tag) + len(user_tag)])
            docs = ordinary((REPO / "HANDOFF.md").read_text())

            def image_ids(file: str) -> list[int]:
                pic = v_image.prepare((GOLDEN / "images" / file).read_bytes())
                ident = runner.registry.add(pic)
                known[ident] = pic
                marks = tokenizer.special_tokens
                return [marks[v_request.VISION_START], *([ident] * pic.tokens), marks[v_request.VISION_END]]

            question = tokenizer.encode("\nWhat does the picture show, and how does it bear on the text?" + closing)
            built: dict[str, Any] = {}

            # a side request, then the conversation again
            conv = head + docs[:1000] + image_ids("shapes_512x512.png") + question
            image_first = len(head) + 1000 + 1
            runner.forget()
            gen = greedy(feed_prompt(conv)["logits"], 8)
            side = head + tokenizer.encode("What is two plus two?" + closing)
            greedy(feed_prompt(side)["logits"], 4)
            more = tokenizer.encode(
                f"</think>\n\nA reply.<|im_end|>\n{user_tag}What colour is the largest shape?{closing}"
            )
            again_ids = conv + gen + more
            planned: list[tuple[int, int]] = []
            loaded: dict[str, Any] = {}
            got = feed_prompt(
                again_ids,
                after_begin=lambda planned=planned: planned.extend((int(a), int(c.pos)) for a, c in runner._jumps),
                at_load=lambda pos, loaded=loaded: loaded.update(at=(pos, state(pos), recurrent())),  # the last load's
            )
            runner.forget()
            cold = feed_prompt(again_ids)
            jump = {
                "tokens": len(again_ids),
                "image at": image_first,
                "begin at": got["start"],
                "loads": got["loads"],
                "run": len(again_ids) - got["reused"],
                "keys realigned (ranges)": got["realigned"],
                **against(got["logits"], cold["logits"]),
            }
            if "at" in loaded:  # what the load put in place against a cold run's at the same slot
                pos, keys_j, deltanet_j = loaded["at"]
                seen: dict[str, Any] = {}
                runner.forget()
                cut = feed_prompt(
                    again_ids,
                    mark=pos,
                    at_mark=lambda seen=seen, pos=pos: seen.update(keys=state(pos), deltanet=recurrent()),
                )
                cuts = sorted({0, len(head), *(a for a, _ in planned if a < pos), image_first - 1, pos})
                jump["at the load"] = {
                    "slot": pos,
                    "jumps planned (at, checkpoint)": planned,
                    "recurrent state identical": all(
                        np.array_equal(p_, q_) for p_, q_ in zip(deltanet_j, seen["deltanet"], strict=True)
                    ),
                    "recurrent state max|d|": max(
                        float(np.max(np.abs(p_.astype(np.float32) - q_)))
                        for p_, q_ in zip(deltanet_j, seen["deltanet"], strict=True)
                    ),
                    **apart(keys_j, seen["keys"], cuts),
                    "cold cut there identical to cold": bool(np.array_equal(cut["logits"], cold["logits"])),
                }
                # the indexer's block keys (Qwen4) of the blocks wholly past the re-run (None: the model has none)
                ends = [a for a, c in planned if c == pos]
                first_block = -(-max(ends) // v_frame.BLOCK) if ends else None
                blocks = [k for k in keys_j if k.endswith(".blockkeys")]
                jump["at the load"]["block keys past the re-run identical"] = (
                    None
                    if not blocks
                    else bool(
                        first_block is not None
                        and all(
                            np.array_equal(keys_j[k][:, :, first_block:], seen["keys"][k][:, :, first_block:])
                            for k in blocks
                        )
                    )
                )
            # the gate (the maintainer, 2026-12-12; docs/08-vision.md, 22.6): what the load put in place is a cold
            # run's bit for bit (the recurrent states, every attention key from where the re-run ends, the block keys
            # of the blocks past it), the cold logits unchanged by the cut there, and the top token agrees. The KL is
            # reported, not gated: the re-run's slots round otherwise than the cold run's calls, which the rest of the
            # prompt amplifies.
            at_load = jump.get("at the load", {})
            rerun_end = max((a for a, c in planned if c == at_load.get("slot")), default=None)
            kept = [
                v["identical"]
                for k, v in at_load.items()
                if k.startswith("keys ") and rerun_end is not None and int(k.split()[1].split("..")[0]) >= rerun_end
            ]
            jump["passed"] = bool(
                any(pos > image_first for pos in got["loads"])
                and got["realigned"] >= 1
                and jump["same top as cold"]
                and at_load.get("recurrent state identical", False)
                and kept
                and all(kept)
                and at_load.get("cold cut there identical to cold", False)
                and at_load.get("block keys past the re-run identical") is not False
            )
            built["side request, then the conversation again"] = jump
            print("jump", json.dumps(jump))

            # another conversation takes the session over
            stranger = (
                tokenizer.encode(f"<|im_start|>system\nAnswer briefly.<|im_end|>\n{user_tag}")
                + image_ids("shapes_256x256.png")
                + question
            )
            runner.forget()
            feed_prompt(conv)
            got = feed_prompt(stranger)
            runner.forget()
            cold = feed_prompt(stranger)
            over = {"begin at": got["start"], "realigned": got["realigned"], **against(got["logits"], cold["logits"])}
            over["passed"] = bool(over["identical to cold"] and got["start"] == 0 and len(got["held"]) == 1)
            built["another conversation takes the session over"] = over
            print("taken over", json.dumps(over))

            # the keys before an edit: rotated back at the load
            body = docs[1000:1700]
            conv_a = head + body + image_ids("shapes_512x512.png") + question
            k1 = len(head) + 400
            conv_b = conv_a[: k1 + 50] + ordinary(" (edited)") + conv_a[k1 + 50 :]

            runner.forget()
            cold_b = feed_prompt(conv_b)["logits"]
            edits: dict[str, Any] = {}
            for control in ("", "skipped", "doubled"):
                before_image: dict[str, Any] = {}
                after_load: dict[str, Any] = {}
                runner.forget()
                feed_prompt(conv_a, mark=k1, at_mark=lambda d=before_image, k=k1: d.update(state(k)))
                if control == "skipped":
                    runner._rotate = lambda lo, hi, d: None
                elif control == "doubled":
                    runner._rotate = lambda lo, hi, d: vision.rotate(lo, hi, 2 * d)
                try:
                    got = feed_prompt(conv_b, after_begin=lambda d=after_load, k=k1: d.update(state(k)))
                finally:
                    if control:
                        del runner._rotate
                rt = round_trip(before_image, after_load)
                line = {"begin at": got["start"], "keys realigned (ranges)": got["realigned"], **rt}
                line.update(against(got["logits"], cold_b))
                line["passed"] = bool(rt["within the lines"] and got["start"] == k1 and got["realigned"] == 1)
                edits[control or "B"] = line
                expect = "PASS" if not control else "FAIL"
                print(f"edit {control or 'B'}: {json.dumps(line)} -> {'PASS' if line['passed'] else 'FAIL'} ({expect})")
            built["keys before an edit"] = edits

            # 8 rounds of edits there and back
            before_image = {}
            runner.forget()
            feed_prompt(conv_a, mark=k1, at_mark=lambda d=before_image, k=k1: d.update(state(k)))
            rounds = []
            for r in range(1, 9):
                after_load = {}
                got = feed_prompt(
                    conv_b if r % 2 else conv_a, after_begin=lambda d=after_load, k=k1: d.update(state(k))
                )
                rt = round_trip(before_image, after_load)
                rounds.append({"round": r, "begin at": got["start"], "realigned": got["realigned"], **rt})
            runner.forget()
            cold_a = feed_prompt(conv_a)["logits"]
            last = {"rounds": rounds, **against(got["logits"], cold_a)}
            print("rounds", json.dumps(last))
            built["8 rounds"] = last
            runner.forget()

            passed = (
                all(summary[v]["passed"] for v in variants)
                and jump["passed"]
                and over["passed"]
                and edits["B"]["passed"]
                and not edits["skipped"]["passed"]
                and not edits["doubled"]["passed"]
                and all(r["begin at"] == k1 and r["realigned"] == 1 for r in rounds)
            )
            if args.speed:  # V7: a padded image call ends by the next jump's slot, where one is pending
                calls = Runner.calls or []
                before_jump = [c for c in calls if c["room"] is not None]
                past = [c for c in before_jump if c["end"] > c["room"]]
                results["resume image calls"] = {
                    "calls": len(calls),
                    "padded": sum(1 for c in calls if c["end"]),
                    "with a jump pending": len(before_jump),
                    "of those padded": sum(1 for c in before_jump if c["end"]),
                    "past the jump's slot": past,
                    "listed": before_jump[:20],
                }
                print("resume image calls:", json.dumps(results["resume image calls"]))
                passed = passed and not past
            Runner.calls = None
            results["resume"] = {"reference prompts": summary, "rows": table, "built": built, "passed": bool(passed)}
            print("resume:", "PASS" if passed else "FAIL")
        elif check == "beside":
            if not sessions:
                raise SystemExit("beside: with --sessions")
            from ugollm.engine.sampling import Sampler, SamplingParams

            batch = made_sessions.batch
            texts = [i for i in range(args.sessions) if i != args.session][:2]
            if len(texts) < 2 or 2 not in batch.counts:
                raise SystemExit("beside: two text sessions beside --session, and batched programs of 2 sessions")
            if args.beside_prompt == "long":
                beside_prompt = long_prompt()
            else:
                beside_prompt = prompt_ids(record["prompts"][args.beside_prompt])
            readers = [made_sessions.runners[i] for i in texts]
            docs = tokenizer.encode((REPO / "HANDOFF.md").read_text())
            text_prompts = [docs[:1500], docs[1500:2900]]
            greedy = SamplingParams(temperature=0)
            R = batch.K[2] + 1
            calls = -(-len(beside_prompt) // runner.chunk)

            def schedule(
                image: bool,
                text: bool,
                readers: list[Any] = readers,
                texts: list[int] = texts,
                text_prompts: list[list[int]] = text_prompts,
                greedy: Any = greedy,
                batch: Any = batch,
                R: int = R,
                calls: int = calls,
                image_prompt: list[int] = beside_prompt,
            ) -> tuple[list[tuple[Any, int]], Any]:
                """The image session's prompt in calls of a chunk (as the engine feeds it) and/or, after each,
                --beside-cycles batched cycles of the two text sessions (prefilled first): the cycles' rows and
                accepted counts, and the image session's logits after its prompt."""
                for r in (*readers, runner):
                    r.forget()
                last: list[int] = []
                samplers = []
                for r, prompt in zip(readers, text_prompts, strict=True):
                    if text:
                        r.begin(prompt)
                        last.append(int(np.argmax(r.feed(prompt, None))))
                        samplers.append(Sampler(greedy, prompt))
                fed = runner.begin(image_prompt) if image else 0
                out: list[tuple[Any, int]] = []
                logits = None
                for _ in range(calls):
                    if image and fed < len(image_prompt):
                        piece = image_prompt[fed : fed + runner.chunk]
                        end = fed + len(piece)
                        logits = runner.feed(piece, image_prompt[end] if end < len(image_prompt) else None)
                        logits = np.array(logits, dtype=np.float32)
                        fed = end
                    for _ in range(args.beside_cycles if text else 0):
                        for r in readers:  # as `Engine._grow` backs a decoding request
                            back(r, 0)
                        got = batch.cycle(texts, last, [sm.device_rows(R) for sm in samplers])
                        for j, (rows, n) in enumerate(got):  # as `VerifyEngine._cycle` records them
                            out.append((np.array(rows[: n + 1]).copy(), int(n)))
                            last[j] = [samplers[j].from_device(rows[k]) for k in range(n + 1)][-1].token
                synchronize()
                return out, logits

            with_image, image_logits = schedule(image=True, text=True)
            without_image, _ = schedule(image=False, text=True)
            _, image_alone = schedule(image=True, text=False)
            same_rows = len(with_image) == len(without_image) and all(
                n1 == n2 and np.array_equal(r1, r2)
                for (r1, n1), (r2, n2) in zip(with_image, without_image, strict=True)
            )
            same_image = bool(np.array_equal(image_logits, image_alone))
            results["beside"] = {
                "prompt": args.beside_prompt,
                "image session": args.session,
                "text sessions": texts,
                "tokens": len(beside_prompt),
                "calls": calls,
                "cycles": len(with_image) // 2,
                "text tokens": sum(n + 1 for _, n in with_image),
                "text rows identical without the image calls": bool(same_rows),
                "image logits identical without the cycles": same_image,
                "image logits max diff": float(np.max(np.abs(image_logits - image_alone))),
                "passed": bool(same_rows and same_image),
            }
            print(json.dumps(results["beside"]), "->", "PASS" if results["beside"]["passed"] else "FAIL")
            for r in (*readers, runner):
                r.forget()
        else:
            raise SystemExit(f"unknown check {check}")
        args.out.write_text(json.dumps(results, indent=1))
    results["registry_kept"] = runner.registry.kept()
    args.out.write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
