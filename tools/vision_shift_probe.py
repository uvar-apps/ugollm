#!/usr/bin/env python3
"""The frame-shift probe of docs/08-vision.md, step V0 (section 9.5): text only, on today's code.

    tools/vision_shift_probe.py MODEL --program-cache DIR --out FILE.json [--dry]

The plan for images keeps text at rotary position = cache slot and, when an image saves D positions, rotates the
keys cached before it by D instead of giving every program a position apart from its slot. That is only right if
every cached thing that holds a position is rotated: the attention blocks' K caches, the MTP block's, the sparse
attention's block keys. This probe checks it on text, where the answer is known:

  A    the prompt run as today, in the same calls as the run it is compared with;
  B    the prompt's first part prefilled with the table rows of slot + D (written before those calls, the model's
       own rows put back after), then its keys rotated back by -D, then the rest as A;
  V2   as an image arrives mid-block: the first part run as A, its keys rotated by +D, the second part (which starts
       off the 4-slot grid) prefilled at frame rows, its block's earlier rows included, then everything rotated
       back by -D and the rest as A;
  R n  n rotations there and back (+D, -D) between the parts: the rounding that accumulates;

with controls: A twice (is a run bit-identical in one process?), D = 0 (the table writes alone), and B with one
family of keys left unrotated (each must fail, or the comparison cannot see that family).

Each run is read twice. First the full distributions at `--forced` positions: after the prompt (the runner's
prefill returns logits), then after each token of A's greedy reply, fed one at a time to the decode program in
every run, so the positions stay aligned even where a run would pick another token; compared with A by KL
divergence, the log-probability of A's next token, and argmax agreement. Then, for the MTP block, greedy
draft-and-verify cycles: while a run produces A's tokens, its drafts and the draft head's sureness are compared.

The shifted part ends `--tail` tokens before the prompt does, so almost every position read leans on rotated keys.

That end-to-end readout sees a missed rotation only faintly: a whole context shifted by D reads like a gap of D
tokens before the tail, which the model tolerates, and at this length the sparse attention keeps most blocks
whatever their keys. So each run also compares its state after the shifted part with A's: per family, the relative
RMS difference of the rotated dimensions (the keys' first `rope_dim`, the block keys' first `rope_dim`) beside that
of what is never rotated (the keys' other dimensions), which B computes from the same inputs at other
positions. A right rotation keeps the two alike; a missed one puts the rotated dimensions near 1. The first
attention block is compared exactly: only layers without positions come before it, so in B its never-rotated
dimensions equal A's bit for bit and its rotated ones differ by the rotation's rounding alone, at every slot.

The session is built as `ugollm serve MODEL --sessions N --batch-verify` builds its first one (one session, not
regions: its caches are whole tensors), so it loads the saved base program set from DIR, a scratch copy of the
user's directory. If the programs were not restored the probe stops before any call: a build takes 13 to 21
minutes and would land in DIR. Run it through tools/guard.sh with DEV=KFD+AMD and a FLOOR_GIB.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
# the text the prompt is made of, AGENTS.md first: the question at the end asks about its first rule
SOURCES = ("AGENTS.md", "HANDOFF.md", "docs/07-concurrent-requests.md", "docs/08-vision.md", "README.md")
QUESTION = (
    "What is the first of the rules for coding agents at the very start of this text, and which script must every "
    "job run through? Answer in two sentences."
)
GREEDY = (0.0, 32.0, 1.0, 0.0, 0.0)  # temperature, top_k, top_p, min_p, u (ugollm.tg.sampler.PARAMS)
TOP = 8


def build_prompt(path: Path, target: int) -> tuple[list[int], str]:
    """The prompt's token ids, rendered with the model's own chat template, about `target` tokens long."""
    from ugollm import qwen4
    from ugollm.weights import gguf

    kv = gguf.read(path, max_array_items=1 << 30, header_only=True).kv  # the tokenizer's arrays too
    doc = "\n\n".join((REPO / s).read_text() for s in SOURCES)

    if qwen4.handles(path):
        from ugollm.qwen4.tg.tokenizer import Qwen4Template, Qwen4Tokenizer

        template = Qwen4Template(Qwen4Tokenizer(kv))

        def render(text: str) -> list[int]:
            msgs = [{"role": "user", "content": f"{text}\n\n{QUESTION}"}]
            return list(template.render(msgs, add_generation_prompt=True).ids)

        kind = "Qwen4Template"
    else:
        from ugollm.frontend.template import ChatTemplate
        from ugollm.tg.tokenizer import GGUFTokenizer

        tok = GGUFTokenizer(kv)
        chat = ChatTemplate(tok.chat_template, tok.bos_token, tok.eos_token)

        def render(text: str) -> list[int]:
            msgs = [{"role": "user", "content": f"{text}\n\n{QUESTION}"}]
            return list(tok.encode(chat.render(msgs, add_generation_prompt=True)))

        kind = "GGUF chat template"
    chars = len(doc)
    for _ in range(6):
        ids = render(doc[:chars])
        if abs(len(ids) - target) < 200:
            break
        chars = int(chars * target / len(ids))
        if chars > len(doc):
            raise SystemExit(f"the sources hold fewer than {target} tokens")
    return ids, kind


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model")
    ap.add_argument("--program-cache", required=True, help="a scratch copy of the saved program directory")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tokens", type=int, default=11_500, help="the prompt's length, about")
    ap.add_argument(
        "--tail",
        type=int,
        default=13,
        help="tokens after the shifted part: few, so that the next ones lean on shifted keys",
    )
    ap.add_argument("--frame", type=int, default=2_001, help="V2: tokens prefilled at frame rows, mid-block")
    ap.add_argument("--forced", type=int, default=128, help="positions compared: after the prompt, then A's reply")
    ap.add_argument("--cycles", type=int, default=16, help="greedy draft-and-verify cycles, for the MTP block")
    ap.add_argument("--shifts", default="992,16256", help="D: a 1,024-token image's saving, then the largest's")
    ap.add_argument("--rounds", default="1,8,64")
    ap.add_argument(
        "--sessions",
        action="store_true",
        help="two sessions as `--sessions 2` makes them (regions): B's shifted calls with the other session decoding "
        "between them, against the same schedule unshifted",
    )
    ap.add_argument("--dry", action="store_true", help="build the prompt and stop, before the model loads")
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    # both servers set JITBEAM before tinygrad is imported (qwen4.serve.BEAM, serve.ARCH_BEAM): it is in the key
    os.environ.setdefault("JITBEAM", "2")

    from ugollm.weights.resolve import find_model

    path = find_model(args.model)
    prompt, kind = build_prompt(path, args.tokens)
    n_prompt = len(prompt)
    s_split = n_prompt - args.tail - (1 if (n_prompt - args.tail) % 4 == 0 else 0)  # both off the 4-slot grid
    a_split = s_split - args.frame - (1 if (s_split - args.frame) % 4 == 0 else 0)
    shifts = [int(d) for d in args.shifts.split(",")]
    rounds = [int(r) for r in args.rounds.split(",")]
    if not (0 < a_split < s_split < n_prompt) or a_split % 4 == 0 or s_split % 4 == 0:
        raise SystemExit(f"splits {a_split} < {s_split} < {n_prompt}, both off the 4-slot grid")
    print(f"prompt: {n_prompt} tokens ({kind}), split at {a_split} and {s_split}, shifts {shifts}")
    if args.dry:
        return 0

    from ugollm import device, qwen4

    device.configure(None)
    import numpy as np

    from ugollm.runner.checkpoints import CHECKPOINTS
    from ugollm.tg import synchronize
    from ugollm.tg import yarn as tl_yarn
    from ugollm.weights import gguf

    kv = gguf.read(path, header_only=True).kv
    arch = str(kv.get("general.architecture", ""))
    context = int(kv[f"{arch}.context_length"])  # the native context, as both servers default to
    yarn = tl_yarn.check(kv, context, None)
    start = time.perf_counter()
    runner: Any
    if qwen4.handles(path):  # as ugollm.sessions.qwen4_verify_serve builds its runner
        from ugollm.qwen4.runner import Qwen4Runner
        from ugollm.qwen4.serve import CHUNK, COPY, DRAFTS, EXTEND

        runner = Qwen4Runner(
            path,
            context,
            chunk=CHUNK,
            speculative=DRAFTS,
            checkpoints=CHECKPOINTS,
            copy=COPY,
            programs=args.program_cache,
            extend=EXTEND,
            yarn=yarn,
        )
    else:  # as ugollm.sessions.flash_verify_serve builds its runner
        from ugollm.runner.upstream import UpstreamRunner
        from ugollm.server.serve import ARCH_CHUNK, ARCH_COPY, ARCH_DRAFTS, ARCH_EXTEND, find_mtp

        mtp = find_mtp(path)
        if mtp is None:
            raise SystemExit(f"no MTP block found for {path.name}")
        runner = UpstreamRunner(
            path,
            context,
            chunk=ARCH_CHUNK[arch],
            speculative=ARCH_DRAFTS[arch][0],
            drafter=None,
            checkpoints=CHECKPOINTS,
            mtp_path=mtp,
            copy=ARCH_COPY[arch],
            programs=args.program_cache,
            extend=ARCH_EXTEND[arch],
            yarn=yarn,
        )
    s = runner.session
    saved = s.programs
    if not saved.restored:
        print(f"STOP: the saved programs were not restored ({saved.note}); nothing was run")
        return 3
    print(f"loaded {path.name} in {time.perf_counter() - start:.0f} s, {len(saved.loaded)} programs from {saved.path}")
    rows_k = int(runner.speculative_rows)
    params = np.tile(np.asarray(GREEDY, dtype=np.float32), (rows_k, 1))

    def blocks() -> list[Any]:
        return list(s._attention_blocks())

    def tables() -> list[Any]:
        """The rotary tables the attention blocks read, one per buffer."""
        found: dict[int, Any] = {}
        for b in blocks():
            if hasattr(b, "freqs_cis"):
                found.setdefault(id(b.freqs_cis.uop.base), b.freqs_cis)
        return list(found.values())

    rope = int(s.model.config.rope_dim)

    def shift_rows(lo: int, hi: int, d: int) -> list[tuple[Any, Any]]:
        """Table rows lo .. hi-1 take the rows d further on; returns the model's own rows, to put back."""
        kept = []
        for t in tables():
            own = t[lo:hi].clone().realize()
            src = t[lo + d : hi + d].clone().realize()
            t[lo:hi].assign(src).realize()
            kept.append((t, own))
        synchronize()
        return kept

    def put_back(lo: int, hi: int, kept: list[tuple[Any, Any]]) -> None:
        for t, own in kept:
            t[lo:hi].assign(own).realize()
        synchronize()

    def rotate(lo: int, hi: int, frm: int, to: int, skip: str = "") -> None:
        """The keys cached at slots lo .. hi-1, rotated with the rows of slot + frm, rotated to slot + to:
        `tl_yarn.rerotated` on the slots named only (the caches are whole tensors here, not regions)."""
        if frm == to:
            return
        for b in blocks():
            t = b.freqs_cis
            mtp = b is s.mtp
            if hasattr(b, "cache_kv") and skip != ("mtp" if mtp else "kv"):
                keys = b.cache_kv[0, :, :, lo:hi, :rope]
                old, new = t[lo + frm : hi + frm], t[lo + to : hi + to]
                keys.assign(tl_yarn.rerotated(keys.float(), old, new).cast(keys.dtype)).realize()
            blk = getattr(getattr(b, "indexer", None), "cache_blk", None)
            if blk is not None and skip != "blk":
                kp = int(b.indexer.idx.kpool)
                b0, b1 = lo // kp, -(-hi // kp)
                part = blk[:, :rope, b0:b1]
                old, new = t[b0 * kp + frm : b1 * kp + frm : kp], t[b0 * kp + to : b1 * kp + to : kp]
                part.assign(tl_yarn.rerotated(part.transpose(1, 2), old, new).transpose(1, 2)).realize()
        synchronize()

    def state(hi: int) -> dict[str, Any]:
        """What holds positions after slots 0 .. hi-1, on the host: each attention block's cached keys there, and the
        block keys of the blocks that end by hi."""
        synchronize()
        out: dict[str, Any] = {}
        for k, b in enumerate(blocks()):
            name = "mtp" if b is s.mtp else f"blk{k}"
            if hasattr(b, "cache_kv"):  # as cached (half): little host memory beside Flash-Next's weights
                out[f"{name}.k"] = b.cache_kv[0, :, :, :hi, :].numpy()
            blk = getattr(getattr(b, "indexer", None), "cache_blk", None)
            if blk is not None:
                out[f"{name}.blockkeys"] = blk[:, :, : hi // int(b.indexer.idx.kpool)].float().numpy()
        return out

    def state_compare(a: dict[str, Any], b: dict[str, Any]) -> tuple[dict[str, float], dict[str, list[float]]]:
        """B's state against A's, per family: the relative RMS difference of the rotated dimensions (keys' first
        `rope`, block keys' first `rope`) and of what is not rotated (the keys' other dimensions, the block keys'
        other dimensions), which B computes from the same inputs at other positions; the largest over the blocks,
        and each block's (the second dict).

        The first attention block gets an exact look: nothing before it reads the table (the layers before it hold
        no positions), so in B its never-rotated dimensions must equal A's bit for bit, and its rotated ones differ
        by the rotation's rounding alone, at every slot ("worst slot": the largest per-slot relative difference)."""

        def rel(x: Any, y: Any) -> float:
            x, y = x.astype(np.float32), y.astype(np.float32)
            return float(np.sqrt(np.mean((x - y) ** 2)) / max(np.sqrt(np.mean(x**2)), 1e-30))

        def worst(x: Any, y: Any, axes: tuple[int, ...]) -> float:
            """The largest relative difference of one slot (or block): the norm over `axes` of x - y over x's."""
            x, y = x.astype(np.float32), y.astype(np.float32)
            num = np.sqrt(np.sum((x - y) ** 2, axis=axes))
            den = np.maximum(np.sqrt(np.sum(x**2, axis=axes)), 1e-30)
            return float(np.max(num / den))

        fam: dict[str, list[float]] = {}
        for key in a:
            name, kind = key.split(".")
            group = "mtp" if name == "mtp" else "attn"
            if kind == "k":
                fam.setdefault(f"{group} keys rotated", []).append(rel(a[key][..., :rope], b[key][..., :rope]))
                fam.setdefault(f"{group} keys other", []).append(rel(a[key][..., rope:], b[key][..., rope:]))
            else:
                fam.setdefault(f"{group} block keys rotated", []).append(rel(a[key][:, :rope], b[key][:, :rope]))
                fam.setdefault(f"{group} block keys other", []).append(rel(a[key][:, rope:], b[key][:, rope:]))
        out = {f: max(v) for f, v in fam.items()}
        ka, kb = a["blk0.k"], b["blk0.k"]  # (batch, KV heads, slots, head dim)
        out["first keys other max|d|"] = float(np.max(np.abs(ka[..., rope:].astype(np.float32) - kb[..., rope:])))
        out["first keys rotated"] = fam["attn keys rotated"][0]
        out["first keys rotated worst slot"] = worst(ka[..., :rope], kb[..., :rope], (0, 1, 3))
        if "blk0.blockkeys" in a:  # (batch, key size, blocks)
            ba, bb = a["blk0.blockkeys"], b["blk0.blockkeys"]
            out["first block keys other max|d|"] = float(np.max(np.abs(ba[:, rope:] - bb[:, rope:])))
            out["first block keys rotated"] = fam["attn block keys rotated"][0]
            out["first block keys rotated worst block"] = worst(ba[:, :rope], bb[:, :rope], (0, 1))
        return out, fam

    def ratios(per_block: dict[str, list[float]]) -> str:
        """Each family's rotated/unrotated ratio per block, where the unrotated dimensions differ at all (the first
        block's are equal in B): the largest and the block it is in."""
        parts = []
        for group, kind in (("attn", "keys"), ("attn", "block keys"), ("mtp", "keys"), ("mtp", "block keys")):
            rot, other = per_block.get(f"{group} {kind} rotated"), per_block.get(f"{group} {kind} other")
            if rot and other:
                r = [(x / y if y > 0 else 0.0) for x, y in zip(rot, other, strict=True)]
                k = int(np.argmax(r))
                parts.append(f"{group} {kind} ratio max {r[k]:.2f} (block {k} of {len(r)})")
        return "per block: " + ", ".join(parts)

    def prompt_pass(splits: list[int], hooks: dict[str, Any]) -> Any:
        """The prompt in calls ending at `splits`, with hooks before and after call i ("pre0", "post0", ...).
        Returns the log-probabilities after it."""
        s.reset()
        bounds = [0, *splits, n_prompt]
        out: Any = None
        for i in range(len(bounds) - 1):
            lo, hi = bounds[i], bounds[i + 1]
            if f"pre{i}" in hooks:
                hooks[f"pre{i}"]()
            following = prompt[hi] if hi < n_prompt else None
            out = s.prefill(prompt[lo:hi], wait_each=False, following=following, ends=hi == n_prompt)
            if f"post{i}" in hooks:
                hooks[f"post{i}"]()
        return logsoftmax(out[0])

    def logsoftmax(row: Any) -> Any:
        x = np.array(row, dtype=np.float64).reshape(-1)
        m = x.max()
        return x - (m + np.log(np.exp(x - m).sum()))

    def forced(splits: list[int], hooks: dict[str, Any], base: list[Any] | None) -> tuple[list[Any], dict[str, Any]]:
        """The prompt, then the continuation fed one token at a time (decode program, logits): the distributions at
        each position, compared with `base`'s. Without a continuation yet, greedy tokens make it."""
        t0 = time.perf_counter()
        dists = [prompt_pass(splits, hooks)]
        while len(dists) < args.forced:
            nxt = continuation[len(dists) - 1] if continuation else int(np.argmax(dists[-1]))
            if not continuation:
                continuation_made.append(nxt)
            dists.append(logsoftmax(s.step([nxt])[0]))
        stats: dict[str, Any] = {"seconds": time.perf_counter() - t0}
        if base is not None:
            kl = [float(np.sum(np.exp(a) * (a - b))) for a, b in zip(base, dists, strict=True)]
            nll = [abs(float(a[c] - b[c])) for a, b, c in zip(base, dists, continuation, strict=False)]
            agree = sum(int(np.argmax(a) == np.argmax(b)) for a, b in zip(base, dists, strict=True))
            stats |= {
                "kl_mean": float(np.mean(kl)),
                "kl_max": float(np.max(kl)),
                "kl_first16": float(np.mean(kl[:16])),
                "nll_diff_mean": float(np.mean(nll)) if nll else 0.0,
                "argmax_agree": f"{agree}/{len(dists)}",
            }
        return dists, stats

    def with_state(splits: list[int], hooks: dict[str, Any], into: dict[str, Any]) -> dict[str, Any]:
        """`hooks`, and the state taken after the last hook of the shifted part (the call ending at s_split)."""
        last = f"post{len(splits) - 1}"
        before = hooks.get(last)

        def snap() -> None:
            if before is not None:
                before()
            into.update(state(s_split))

        return {**hooks, last: snap}

    def speculative(splits: list[int], hooks: dict[str, Any]) -> list[dict[str, Any]]:
        """The prompt, then greedy draft-and-verify cycles: what the MTP block drafted and how sure it was."""
        token = int(np.argmax(prompt_pass(splits, hooks)))
        cycles = []
        for _ in range(args.cycles):
            rows, n = s.speculate(token, params)
            rows = np.asarray(rows)
            produced = [int(rows[i, 0]) for i in range(n + 1)]
            try:  # each MTP draft: its token and the draft head's probability (`draft_row`), as _trace_cycle reads
                dr = np.array(s._draft_rows_io[1], dtype=np.float64).reshape(s.speculative, -1)
                drafts, sure = [int(x) for x in dr[:, 0]], [float(x) for x in dr[:, 1]]
            except (AttributeError, TypeError, ValueError, IndexError):
                drafts, sure = [], []
            copied = bool(getattr(s, "last_copied", False))
            cycles.append({"n": int(n), "tokens": produced, "drafts": drafts, "sure": sure, "copied": copied})
            token = produced[-1]
        return cycles

    def spec_compare(a: list[dict[str, Any]], b: list[dict[str, Any]]) -> dict[str, Any]:
        """Cycles while both produced the same tokens: drafts alike, and the largest gap in the drafts' sureness."""
        same_cycles, worst, drafts_same = 0, 0.0, 0
        for ca, cb in zip(a, b, strict=True):
            if ca["tokens"] != cb["tokens"]:
                break
            same_cycles += 1
            if ca["copied"] or cb["copied"]:
                continue
            drafts_same += int(ca["drafts"] == cb["drafts"])
            worst = max([worst, *(abs(x - y) for x, y in zip(ca["sure"], cb["sure"], strict=False))])
        accepted = (sum(c["n"] for c in a), sum(c["n"] for c in b))
        return {"cycles_same": same_cycles, "drafts_same": drafts_same, "sure_max_diff": worst, "accepted": accepted}

    if args.sessions:
        return sessions_probe(args, runner, prompt, s_split, shifts, shift_rows, put_back, rotate, logsoftmax, path)

    results: dict[str, Any] = {
        "model": path.name,
        "prompt_tokens": n_prompt,
        "splits": [a_split, s_split],
        "shifts": shifts,
        "programs_loaded": len(saved.loaded),
        "runs": {},
    }
    one, two = [s_split], [a_split, s_split]
    continuation: list[int] = []
    continuation_made: list[int] = []

    state1: dict[str, Any] = {}
    state2: dict[str, Any] = {}
    a1, _ = forced(one, with_state(one, {}, state1), None)
    continuation.extend(continuation_made)
    tabs = tables()
    keyed = sum(1 for b in blocks() if getattr(getattr(b, "indexer", None), "cache_blk", None) is not None)
    with_mtp = s.mtp is not None and any(b is s.mtp for b in blocks())
    print(
        f"tables: {len(tabs)} buffer(s) of {tuple(tabs[0].shape)} for {len(blocks())} attention blocks "
        f"(MTP {'among them' if with_mtp else 'absent'}); block keys in {keyed}"
    )
    if getattr(s, "_rope", None) is not None:
        same = s._rope.uop.base is tabs[0].uop.base
        print(f"the session's own table (_rope) is {'the' if same else 'NOT the'} buffer the blocks read")
    results["tables"] = len(tabs)
    try:
        results["a_text"] = s.tokenizer().decode(continuation)  # its first token is argmax(a1[0])
    except (AttributeError, TypeError, ValueError):
        results["a_text"] = ""
    print(f"A's reply ({args.forced} tokens, forced in every run): {results['a_text'][:240]!r}")
    spec1, spec2 = speculative(one, {}), speculative(two, {})
    a2, _ = forced(two, with_state(two, {}, state2), None)

    def record(name: str, splits: list[int], hooks: Callable[[], dict[str, Any]]) -> None:
        base, sbase, sa = (a1, spec1, state1) if splits == one else (a2, spec2, state2)
        got: dict[str, Any] = {}
        _, st = forced(splits, with_state(splits, hooks(), got), base)
        sc, per_block = state_compare(sa, got)
        del got
        sp = spec_compare(sbase, speculative(splits, hooks()))
        results["runs"][name] = st | {"mtp": sp, "state": sc, "state_blocks": per_block}
        print(
            f"{name:<22} KL mean {st['kl_mean']:.3e} max {st['kl_max']:.3e} first16 {st['kl_first16']:.3e}  "
            f"|dNLL| {st['nll_diff_mean']:.3e}  argmax {st['argmax_agree']}  | MTP cycles same {sp['cycles_same']}, "
            f"drafts same {sp['drafts_same']}, sure diff {sp['sure_max_diff']:.3f}, accepted {sp['accepted']}"
        )
        print("    state vs A (relative RMS): " + ", ".join(f"{f} {v:.2e}" for f, v in sc.items()))
        print("    " + ratios(per_block))

    def b_hooks(d: int, skip: str = "", rotate_back: bool = True) -> dict[str, Any]:
        kept: list[Any] = []
        return {
            "pre0": lambda: kept.append(shift_rows(0, s_split, d)),
            "post0": lambda: (put_back(0, s_split, kept.pop()), rotate_back and rotate(0, s_split, d, 0, skip)),
        }

    def v2_hooks(d: int) -> dict[str, Any]:
        kept: list[Any] = []
        lo = a_split // 4 * 4  # the block the second part starts in: its earlier rows in the frame too
        return {
            "post0": lambda: rotate(0, a_split, 0, d),
            "pre1": lambda: kept.append(shift_rows(lo, s_split, d)),
            "post1": lambda: (put_back(lo, s_split, kept.pop()), rotate(0, s_split, d, 0)),
        }

    def r_hooks(d: int, n: int) -> dict[str, Any]:
        def go() -> None:
            for _ in range(n):
                rotate(0, s_split, 0, d)
                rotate(0, s_split, d, 0)

        return {"post0": go}

    record("A again", one, lambda: {})
    sc, per_block = state_compare(state1, state2)  # the prompt in other calls: what other programs alone move
    _, st = forced(two, {}, a1)
    results["runs"]["A in 3 calls vs 2"] = st | {"state": sc, "state_blocks": per_block}
    print(f"{'A in 3 calls vs 2':<22} KL mean {st['kl_mean']:.3e} max {st['kl_max']:.3e}  argmax {st['argmax_agree']}")
    print("    state vs A (relative RMS): " + ", ".join(f"{f} {v:.2e}" for f, v in sc.items()))
    print("    " + ratios(per_block))
    record("B D=0 (table writes)", one, lambda: b_hooks(0))
    for d in shifts:
        record(f"B D={d}", one, lambda d=d: b_hooks(d))
        record(f"V2 D={d}", two, lambda d=d: v2_hooks(d))
    d0 = shifts[0]
    for n in rounds:
        record(f"R{n} D={d0}", one, lambda n=n: r_hooks(d0, n))
    for skip in ("kv", "blk", "mtp"):
        record(f"B D={d0} skip {skip}", one, lambda skip=skip: b_hooks(d0, skip))
    record(f"B D={d0} no rotation", one, lambda: b_hooks(d0, rotate_back=False))
    args.out.write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")
    return 0


def sessions_probe(
    args: Any,
    runner: Any,
    prompt: list[int],
    s_split: int,
    shifts: list[int],
    shift_rows: Callable[..., Any],
    put_back: Callable[..., None],
    rotate: Callable[..., None],
    logsoftmax: Callable[[Any], Any],
    path: Path,
) -> int:
    """Two sessions, made as `ugollm serve --sessions 2` makes them (their caches regions, backed by the pool).
    Session 0 runs B with its shifted part in calls of the prefill chunk, each with its own frame rows written
    before it and the model's rows put back after it; between those calls session 1 decodes. The same schedule
    without shifts is the reference: session 1's logits must be bit-identical, session 0's within A's spread."""
    import numpy as np

    from ugollm import qwen4

    if qwen4.handles(path):
        from ugollm.sessions import qwen4 as s_model
    else:
        from ugollm.sessions import flash as s_model  # type: ignore[no-redef]
    runner.warmup()
    contexts, _ = s_model.build(runner, 2)
    pool = contexts.pool
    assert pool is not None
    s = runner.session
    chunk = int(runner.chunk)
    other = [*prompt[:64], *prompt[-48:]]  # the other session's prompt: the template's start and the question
    print(f"sessions: {len(contexts.contexts)}, chunk {chunk}; the other session's prompt {len(other)} tokens")
    for i, end in ((0, len(prompt) + args.forced + 2 * chunk + 64), (1, len(other) + 256 + 2 * chunk)):
        if not pool.grow(i, end):
            raise SystemExit(f"session {i}: the pool could not back {end} positions")
    print(f"backed: session 0 {pool.backed(0)}, session 1 {pool.backed(1)} positions")
    steps_between = 4

    def schedule(d: int) -> tuple[list[Any], list[Any]]:
        """Session 1's prompt, then session 0's run with session 1 decoding between its calls; returns session 0's
        distributions (after the prompt, then each forced token) and session 1's logits at every step."""
        mine: list[Any] = []
        theirs: list[Any] = []
        contexts.activate(1)
        s.reset()
        out = s.prefill(other, wait_each=False, following=None, ends=True)
        theirs.append(np.array(out[0], dtype=np.float32).reshape(-1))
        their_token = [int(np.argmax(theirs[-1]))]

        def decode_theirs(n: int) -> None:
            contexts.activate(1)
            for _ in range(n):
                row = np.array(s.step([their_token[0]])[0], dtype=np.float32).reshape(-1)
                theirs.append(row)
                their_token[0] = int(np.argmax(row))
            contexts.activate(0)

        contexts.activate(0)
        s.reset()
        for lo in range(0, s_split, chunk):
            hi = min(lo + chunk, s_split)
            kept = shift_rows(lo // 4 * 4, hi, d) if d else None
            s.prefill(prompt[lo:hi], wait_each=False, following=prompt[hi], ends=False)
            if kept is not None:
                put_back(lo // 4 * 4, hi, kept)
            decode_theirs(steps_between)
        if d:
            rotate(0, s_split, d, 0)
        decode_theirs(steps_between)
        out = s.prefill(prompt[s_split:], wait_each=False, following=None, ends=True)
        mine.append(logsoftmax(out[0]))
        for k in range(args.forced - 1):
            nxt = continuation[k] if continuation else int(np.argmax(mine[-1]))
            if len(made) < args.forced - 1 and not continuation:
                made.append(nxt)
            mine.append(logsoftmax(s.step([nxt])[0]))
            if k % 32 == 31:
                decode_theirs(steps_between)
        return mine, theirs

    continuation: list[int] = []
    made: list[int] = []
    a_mine, a_theirs = schedule(0)
    continuation.extend(made)
    again_mine, again_theirs = schedule(0)
    results: dict[str, Any] = {"model": path.name, "sessions": 2, "runs": {}}

    def report(name: str, mine: list[Any], theirs: list[Any]) -> None:
        kl = [float(np.sum(np.exp(a) * (a - b))) for a, b in zip(a_mine, mine, strict=True)]
        agree = sum(int(np.argmax(a) == np.argmax(b)) for a, b in zip(a_mine, mine, strict=True))
        same = all(np.array_equal(x, y) for x, y in zip(a_theirs, theirs, strict=True)) and len(a_theirs) == len(theirs)
        worst = max(float(np.max(np.abs(x - y))) for x, y in zip(a_theirs, theirs, strict=True))
        results["runs"][name] = {
            "kl_mean": float(np.mean(kl)),
            "kl_max": float(np.max(kl)),
            "argmax_agree": f"{agree}/{len(mine)}",
            "other_session_identical": same,
            "other_session_steps": len(theirs),
            "other_session_logit_max_diff": worst,
        }
        print(
            f"{name:<22} session 0: KL mean {np.mean(kl):.3e} max {np.max(kl):.3e} argmax {agree}/{len(mine)}  | "
            f"session 1: {len(theirs)} steps {'bit-identical' if same else f'DIFFER (max {worst:.3e})'}"
        )

    report("A again (sessions)", again_mine, again_theirs)
    for d in shifts:
        mine, theirs = schedule(d)
        report(f"B D={d} (sessions)", mine, theirs)
    args.out.write_text(json.dumps(results, indent=1))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
