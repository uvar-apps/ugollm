#!/usr/bin/env python3
"""Step V3's checks of docs/08-vision.md on Qwen4-35B-A3B: images through the runner a server with `--mmproj` runs.

    tools/vision_check.py MODEL --program-cache DIR --out FILE.json [--mmproj FILE] [checks ...]

The runner, its session and the vision parts are built as `ugollm serve MODEL --mmproj FILE` builds them
(`ugollm.vision.serve`), on DIR, a scratch copy of the saved program directory: the session's own set must load
from it (the tool stops before any call otherwise: a build takes 13 to 21 minutes); the vision set is built in
DIR/vision on the first run and loaded by the next. The checks, in the order given:

  refs      V0's references (tests/golden/vision/<file>.json, llama.cpp v1.1.1 on the CPU): each prompt fed as the
            engine feeds it, then llama.cpp's 16 greedy tokens fed one at a time (the decode program). At each of
            the 16 positions: whether our most likely token is llama.cpp's, and the difference of the log
            probabilities of llama.cpp's token. Compared with the gate below.
  state     the frame shift on an image prompt, against a run with llama.cpp's own positions: "A" makes the same
            calls with every call's rotary rows written at llama.cpp's positions and no rotation; the production
            run ("B") is rotated back by the frame's total afterwards. In the first attention block (only layers
            without positions before it) the dimensions never rotated must be equal bit for bit and the rotated
            ones within 1e-3 at every slot, the block keys within 1e-6 at every block; deeper, each family's
            rotated/never-rotated ratio within 1.2x that of A against A in other calls (section 15.1). Controls
            that must fail it: image rows left as `<|image_pad|>`'s embedding, the past not rotated, rows and
            columns swapped, image tokens at their slots' plain rows. The first block is also given per segment
            (cut at each image's first slot), beside the angle error each segment's keys should have from the
            float32 table's rounding (computed from the table), and the table's own difference from float64 and
            from llama.cpp's float32 angles. `--state-prompt long`: over 16,384 slots of documents, an image,
            text, a second image (section 18.3).
  bitwise   a text-only call through the image program against the session's own program (a symbolic call of
            the same length): logits and caches compared bit for bit (section 14).
  reuse     after an image request: a text request that shares its first tokens equals a cold run bit for bit
            (the state holds rotated keys, so it must start over), and a second turn that extends the image
            request runs only its new tokens and agrees with a cold run of the whole (within the reference gate's
            rounding: other calls).

The gate (set from docs/05-qwen4-35b-a3b.md's text records against the same llama.cpp, before any image ran): on
the 112 positions of a file's 7 prompts, the share of positions with llama.cpp's most likely token at least that of
its text record less 5 points (UD-Q4_K_XL 107/112, UD-Q8_K_XL 108/112), and the mean log-probability difference at
most twice its text record's (0.110 and 0.055). Run through tools/guard.sh with DEV=KFD+AMD, a FLOOR_GIB, and a scratch
CACHEDB.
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
    ap.add_argument("checks", nargs="*", default=["refs", "state", "bitwise", "reuse"])
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    os.environ.setdefault("JITBEAM", "2")  # as ugollm.qwen4.serve sets it before tinygrad loads (it is in the key)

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

    from ugollm.qwen4.serve import CHUNK, COPY, DRAFTS, EXTEND
    from ugollm.qwen4.tg.tokenizer import Qwen4Tokenizer
    from ugollm.runner.checkpoints import CHECKPOINTS
    from ugollm.tg import synchronize
    from ugollm.vision import frame as v_frame
    from ugollm.vision import image as v_image
    from ugollm.vision import request as v_request
    from ugollm.vision.runner import VisionRunner
    from ugollm.weights import gguf

    kv = gguf.read(path, header_only=True).kv
    context = int(kv[f"{kv['general.architecture']}.context_length"])
    results: dict[str, Any] = {"model": path.name, "mmproj": mmproj.name, "date": time.strftime("%Y-%m-%d")}

    class Runner(VisionRunner):
        """The production runner, with the switches the state check and its controls need."""

        mode = "production"  # "true": A, llama.cpp's positions in every call and no rotation
        control = ""  # "pad rows", "no rotation", "swap", "plain rows"

        def _image_call(self, a: int, b: int) -> Any:
            if self.mode == "production" and not self.control:
                return super()._image_call(a, b)
            return image_call_variant(self, a, b)

        def _run_prompt(self, ids: list[int], following: int | None, final: bool) -> Any:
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
    runner.warmup()
    tokenizer = Qwen4Tokenizer(runner.kv)
    pad = tokenizer.special_tokens[v_request.IMAGE_PAD]
    t1 = time.perf_counter()
    vision = runner.attach(mmproj, args.program_cache / "vision", pad)
    made = vision.programs
    print(f"vision set: {'loaded' if made.restored else 'building'} ({made.note or made.path})")
    stages = vision.warmup()
    runner.forget()
    made.save()
    build = time.perf_counter() - t1
    size = (made.path / "programs.pkl").stat().st_size if made.path and (made.path / "programs.pkl").exists() else 0
    results["vision_set"] = {
        "restored": made.restored,
        "seconds": round(build, 1),
        "stages": {k: round(v, 1) for k, v in stages.items()},
        "bytes": size,
        "path": str(made.path),
        "note": made.note,
    }
    print(f"vision set {'loaded' if made.restored else 'built'} in {build:.1f} s ({stages}), {size / 1e6:.0f} MB")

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
        out = v_request.expand(ids, at, idents, [pic.tokens for pic in pictures])
        assert len(out) == p["evaluated"], (len(out), p["evaluated"])
        return out

    def long_prompt() -> list[int]:
        """The state check's long layout, at the workload's positions: more than one rotation tile (16,384 slots)
        of this repository's documents, ending off the 4-slot grid; landscape_1024's image (1,024 tokens); text
        enough for the next image to start a stretch of its own; shapes_256's image (256 tokens); a question."""
        special = tokenizer.special_tokens
        head = tokenizer.encode("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>user\n")
        docs = tokenizer.encode_ordinary(
            "\n\n".join((REPO / f).read_text() for f in ("HANDOFF.md", "AGENTS.md", "docs/08-vision.md"))
        )
        take = 16_500
        while (len(head) + take + 1) % v_frame.BLOCK != 2:
            take += 1
        if len(docs) <= take:
            raise SystemExit(f"the long layout needs {take} tokens of documents, not {len(docs)}")
        files = [record["prompts"][k]["images"][0] for k in ("landscape_1024", "shapes_256")]
        pictures = [v_image.prepare((GOLDEN / "images" / im["file"]).read_bytes()) for im in files]
        between = tokenizer.encode_ordinary(
            "\nThe picture above and the one below are two of the project's test images, drawn for its vision "
            "checks. Read the documents first, then look at both pictures.\n"
        )
        tail = tokenizer.encode(
            "\nHow do the two pictures differ, and what do they have to do with the documents above?<|im_end|>\n"
            "<|im_start|>assistant\n<think>"
        )
        ids = head + docs[:take]
        for k, pic in enumerate(pictures):
            ident = runner.registry.add(pic)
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

            def angles(n: int) -> dict[str, Any]:
                """After the production run, from the table's own float32 rows: the largest angle, per segment and
                over the pairs, between where B's keys end up once rotated back to llama.cpp's positions and A's
                rows. A key is written at its frame position at its call (llama.cpp's position plus the savings of
                the images held by then), each later image turns it by its saving (rows 0 and D), and the check
                turns it back by the frame's total (rows T and 0). Beside it, two yardsticks at A's positions: the
                table's own angles against float64 (p times the frequency) and against llama.cpp's float32 angles
                (ggml_mrope_cache_init's running product, ggml-cpu/ops.cpp:6351-6418, emulated)."""
                fr = runner.frame
                half = rope // 2
                firsts = np.array([im.first for im in fr.images])
                savings = np.array([im.saving for im in fr.images])

                def z(table_rows: Any) -> Any:
                    r = np.asarray(table_rows, dtype=np.float64)
                    return r[..., :half] + 1j * r[..., half:]

                def model(at: Any, written_by: Any) -> Any:  # at: positions (m, 3); written_by: slot deciding held
                    held = firsts[None, :] <= written_by[:, None]
                    zb = z(vision.frame_rows(at + (held * savings).sum(1)[:, None]))
                    for k in range(len(firsts)):
                        zb[~held[:, k]] *= z(vision.read_rows(int(savings[k]), int(savings[k]) + 1)[0])
                    zb *= np.conj(z(vision.read_rows(fr.total, fr.total + 1)[0]))
                    return np.abs(np.angle(zb * np.conj(z(vision.frame_rows(at)))))

                tp = fr.true_positions(0, n)
                slot_err = model(tp, np.arange(n))
                starts = np.arange(0, n, v_frame.BLOCK)
                block_err = model(tp[starts], starts + v_frame.BLOCK - 1)  # a block's key: its last writer's frame
                out: dict[str, Any] = {"positions": [int(tp.min()), int(tp.max() + fr.total)]}
                cuts = [0, *firsts.tolist(), n]
                for k, (lo, hi) in enumerate(itertools.pairwise(cuts)):
                    part = "before image 1" if k == 0 else f"from image {k}"
                    out[f"keys' angle, {part}"] = float(slot_err[lo:hi].max()) if hi > lo else 0.0
                    blo, bhi = lo // v_frame.BLOCK, hi // v_frame.BLOCK if hi < n else len(starts)
                    out[f"block keys' angle, {part}"] = float(block_err[blo:bhi].max()) if bhi > blo else 0.0
                theta = float(s.model.config.rope_theta)
                comp = vision.components
                ours = np.angle(z(vision.frame_rows(tp)))
                exact = tp[:, comp].astype(np.float64) * theta ** (-2.0 * np.arange(half) / rope)
                scale = np.power(np.float32(theta), np.float32(-2.0 / rope), dtype=np.float32)
                running = tp.astype(np.float32)  # one running angle per component, as llama.cpp keeps them
                ref = np.empty((n, half), dtype=np.float64)
                for i in range(half):
                    ref[:, i] = running[:, comp[i]]
                    running = (running * scale).astype(np.float32)

                def gap(x: Any, y: Any) -> float:
                    return float(np.max(np.abs(np.angle(np.exp(1j * (x - y))))))

                out["table against float64"] = gap(ours, exact)
                out["table against llama.cpp's float32 angles"] = gap(ours, ref)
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
                        run_prompt(prompt)
                    total = runner.frame.total
                    if mode == "production" and not control:
                        angle_report.update(angles(n))
                    if mode == "production":
                        vision.rotate(0, n, -total)  # back to llama.cpp's positions
                    return state(n)
                finally:
                    runner.mode, runner.control = "production", ""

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
                first_ok = (
                    got["first keys other max|d|"] == 0
                    and got["first keys rotated worst slot"] <= 1e-3
                    and got.get("first block keys rotated worst block", 0.0) <= 1e-6
                )
                deep_ok = all(v <= 1.2 * max(base["ratios"].get(f, 0.0), 1e-9) for f, v in got["ratios"].items())
                got["passed"] = bool(first_ok and deep_ok)
                # the deeper blocks against V0's own "A in other calls" ratios (section 15.1: keys 1.27, block keys
                # 1.47, MTP keys 1.09), for when this prompt's split leaves A bit for bit as it was
                v0 = {"keys": 1.27, "block keys": 1.47, "mtp keys": 1.09}
                got["deeper within 1.2x V0's ratios"] = all(got["ratios"].get(f, 0.0) <= 1.2 * r for f, r in v0.items())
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
            s.reset()
            l1 = np.array(s.prefill(ids, wait_each=False, following=ids[-1], ends=False), dtype=np.float32)
            s1 = state(len(ids))
            runner.forget()
            s.reset()
            t = np.asarray(ids, dtype=np.int32)
            after = np.append(t[1:], np.int32(ids[-1]))
            zeros = np.zeros((len(ids), vision.settings.out), dtype=np.float32)
            l2 = np.array(vision.prefill(t, after, zeros, np.zeros(len(ids), dtype=bool)), dtype=np.float32)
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
        else:
            raise SystemExit(f"unknown check {check}")
        args.out.write_text(json.dumps(results, indent=1))
    results["registry_kept"] = runner.registry.kept()
    args.out.write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
