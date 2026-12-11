"""`ugollm serve MODEL --mmproj FILE --sessions N --batch-verify`: images with sessions (docs/08-vision.md, step V5).

`ugollm.server.serve.main` hands a server started with `--mmproj` and `--sessions`, `--batch` or `--batch-verify`
here. `make` is the production server of each model without `--mmproj`, copied (`ugollm.sessions.qwen4_verify_serve`
for Qwen4-35B-A3B, `ugollm.sessions.flash_verify_serve` for Qwen3.8-Flash-Next), up to the engine, with two changes:

- the sessions' runners are the vision ones (`ugollm.vision_sessions.runner`), made over the same plain runner and
  sessions, and handed to the batched programs in place of the session runners `build` makes;
- once the batched programs are loaded or built, and what they take is measured, the vision parts are added
  (`_vision`): made on the first session as `ugollm.vision.serve` makes them (their program set loaded or built and
  saved, keyed as without sessions; the encoder's grid tables made with a smaller host peak,
  `ugollm.vision_sessions.grid`), checked (`ugollm.vision_sessions.programs.check`), copied for every session
  (`Copies`), and what they take of the machine's memory taken from the sessions' positions, as for the batched
  programs.

So everything a server without `--mmproj` loads and builds, it loads and builds the same way, in the same order.
`main` serves with the model's engine of batched cycles with images (`ugollm.vision_sessions.engine`), and the chat
endpoint takes image parts through `ugollm.vision.request.Images`.

This step serves `--sessions N --batch-verify`. Each of these is refused with a message: other models, `--sessions`
without `--batch-verify`, `--batch`, a DFlash2 drafter, YaRN, a context past the native one, no MTP drafts, and a
missing mmproj file.
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import signal
import threading
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

log = logging.getLogger("ugollm.serve")


def refusal(args: argparse.Namespace, path: Path) -> str | None:
    """Why a server cannot take `--mmproj` with sessions and these arguments, or None."""
    from ugollm import qwen4
    from ugollm.server.serve import architecture

    if architecture(path) != qwen4.ARCHITECTURE:
        return f"{path.name}: --mmproj serves Qwen4-35B-A3B and Qwen3.8-Flash-Next in this version"
    if getattr(args, "batch", False):
        return "--mmproj with --batch: sessions with images run batched draft-and-verify cycles (--batch-verify)"
    if not getattr(args, "batch_verify", False):
        return "--mmproj with --sessions runs batched draft-and-verify cycles in this version: add --batch-verify"
    if args.draft_model:
        return "--mmproj with --draft-model: images are drafted for by the model's MTP block only"
    if args.yarn:
        return "--mmproj with --yarn: images are served at the model's native context in this version"
    mmproj = Path(args.mmproj).expanduser()
    if not mmproj.is_file():
        return f"--mmproj {args.mmproj}: no such file"
    return None


@dataclass
class Made:
    """What `make` makes: the model's runner and sessions, their runners and batched programs, and the vision parts."""

    runner: Any
    contexts: Any
    runners: list[Any]
    batch: Any
    tokenizer: Any
    template: Any
    vision: Any
    registry: Any
    special: Mapping[str, int]
    copies: Any = None
    notes: dict[str, Any] = field(default_factory=dict)


def make(args: argparse.Namespace, path: Path, cls: Any = None) -> Made:
    """The server's runners and vision parts (module docstring), logged as the production server logs them; after
    `refusal`. `cls`: a subclass of the model's vision session runner to make the sessions' runners of instead (a
    check's)."""
    from ugollm import qwen4

    return _qwen4(args, path, cls) if qwen4.handles(path) else _flash(args, path, cls)


def _qwen4(args: argparse.Namespace, path: Path, cls: Any = None) -> Made:
    """`ugollm.sessions.qwen4_verify_serve.main` up to its engine, with the vision runners and parts (module
    docstring)."""
    from ugollm.qwen4.serve import BEAM, CHUNK, COPY, DRAFTS, EXTEND, program_directory
    from ugollm.server.serve import DRAFT_TEMPERATURE

    if args.draft_model:
        raise SystemExit(f"{path.name}: Qwen4-35B-A3B drafts with its own MTP block, not a DFlash2 drafter")
    if args.mtp:
        raise SystemExit(f"{path.name}: Qwen4-35B-A3B's MTP block is in its own file")
    if args.yarn:
        raise SystemExit("--batch-verify: not with --yarn (the batched programs read the model's own rotation table)")
    chunk = args.chunk or CHUNK
    beam = args.beam if args.beam is not None else BEAM
    if beam and "JITBEAM" not in os.environ:  # read by tinygrad when it compiles the programs
        os.environ["JITBEAM"] = str(beam)
    from ugollm import device

    device.configure(args.device)

    from ugollm.qwen4.runner import Qwen4Runner
    from ugollm.qwen4.tg.tokenizer import Qwen4Template, Qwen4Tokenizer
    from ugollm.sessions import qwen4 as s_qwen4
    from ugollm.sessions.qwen4_verify_step import FIRST, VerifyBatch
    from ugollm.tg import yarn as tl_yarn
    from ugollm.vision.request import Registry
    from ugollm.vision_sessions.runner import VisionSessionRunner
    from ugollm.weights import gguf

    if args.sessions < FIRST:
        raise SystemExit(f"--batch-verify: batched cycles start at {FIRST} requests; give --sessions {FIRST} or more")
    gc.disable()  # until the warm-up is done (module docstring)
    start = time.perf_counter()
    kv = gguf.read(path, header_only=True).kv
    arch = str(kv.get("general.architecture", ""))
    k = args.speculative if args.speculative is not None else DRAFTS
    if not k:
        raise SystemExit("--batch-verify: batched cycles draft with the MTP block; not with --speculative 0")
    copy = args.copy if args.copy is not None else COPY
    extend = args.extend if args.extend is not None else EXTEND
    context = args.ctx or int(kv[f"{arch}.context_length"])
    if context > int(kv[f"{arch}.context_length"]):
        raise SystemExit(f"--mmproj serves at most the model's native context, {int(kv[f'{arch}.context_length'])}")
    try:  # a context past the model's native one only through YaRN (ugollm.tg.yarn)
        yarn = tl_yarn.check(kv, context, args.yarn)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    runner = Qwen4Runner(
        path,
        context,
        chunk=chunk,
        speculative=k,
        checkpoints=args.state_checkpoints,
        copy=copy if k else 0,
        programs=None if args.program_cache == "0" else args.program_cache or program_directory(),
        extend=extend if k else 0,
        yarn=yarn,
    )
    session = runner.session
    if args.extend_gate is not None and runner.speculative:
        session.extend_gate = None if args.extend_gate == "off" else float(args.extend_gate)
    if args.spec_trace:
        runner.spec_trace = str(Path(args.spec_trace).expanduser())
    if runner.speculative:
        scale = args.draft_temperature if args.draft_temperature is not None else DRAFT_TEMPERATURE
        session.draft_temperature = None if scale == "off" else float(scale)
    tokenizer = Qwen4Tokenizer(runner.kv)
    template = None if args.no_chat_template else Qwen4Template(tokenizer)
    drafting = f", {runner.speculative} MTP drafts per step" if runner.speculative else ""
    rows = session.draft_head_rows if runner.speculative else None
    drafting += f" from the head's first {rows:,} tokens" if rows else ""
    more = int(session.extend) if runner.speculative else 0
    if more and session.extend_gate is not None:
        drafting += f", {more} more when each has p >= {session.extend_gate:g}"
    if runner.speculative and getattr(runner, "takes_draws", False):
        drafting += f", sampled requests' drafts drawn at {session.draft_temperature:g}x their temperature"
    drafting += f", copied blocks of {runner.copy}" if runner.copy else ""
    tuned = f", BEAM {os.environ['JITBEAM']} for tinygrad's kernels" if os.environ.get("JITBEAM") else ""
    saved = session.programs
    if saved.restored:
        doing = f"{len(saved.loaded)} programs loaded from {saved.path} ({saved.seconds:.1f}s), running each once"
    else:
        doing = f"compiling (programs {saved.note})" if saved.note else "compiling"
    log.info(
        "loaded %s in %.1fs (Qwen4-35B-A3B's own code, ugollm.qwen4: %s)%s; %s (prefill chunks of %d%s)",
        path.name,
        time.perf_counter() - start,
        ", ".join(f"{n} {name}" for name, n in session.adopted.items()),
        drafting,
        doing,
        chunk,
        tuned,
    )
    runner.warmup()
    # the sessions before the collection below: what the first session's programs held before they were linked
    # again goes with it, not into the objects `gc.freeze` keeps
    t = time.perf_counter()
    contexts, _ = s_qwen4.build(runner, args.sessions)
    registry = Registry()  # the media handler's: every session's runner takes pictures from it
    runners = [(cls or VisionSessionRunner)(runner, contexts, i, registry=registry) for i in range(args.sessions)]
    built = time.perf_counter() - t
    # the batched programs: loaded, or built on the sessions while they hold nothing; what they take of the memory
    # is taken from the sessions' positions (not what building them backed of the sessions' positions, which the
    # pool counts)
    from tinygrad import Device

    from ugollm.tg import default_device, synchronize

    allocator = Device[default_device()].allocator
    synchronize()
    gc.collect()
    allocator.free_cache()
    pool = contexts.pool
    assert pool is not None
    free, backed, t = s_qwen4.available(), pool.used(), time.perf_counter()
    base = None if args.program_cache == "0" else args.program_cache or program_directory()
    batch = VerifyBatch(runner, contexts, runners, None if base is None else Path(base).expanduser() / "verify")
    made = batch.capture()
    stored = batch.programs.save() if made else False
    batch_seconds = time.perf_counter() - t
    synchronize()
    gc.collect()
    allocator.free_cache()
    taken = max(0, free - s_qwen4.available() - (pool.used() - backed))
    special = tokenizer.special_tokens
    seen = _vision(
        args, runner, contexts, runners, special, base, s_qwen4.SHARED, s_qwen4.DEMAND, s_qwen4.READERS, s_qwen4
    )
    gc.collect()
    gc.freeze()
    gc.enable()
    log.info("%s in %.1fs", "ready" if saved.restored else "compiled", runner.warmup_seconds)
    log.info("  %s", ", ".join(f"{name} {seconds:.0f}s" for name, seconds in runner.warmup_stages.items()))
    if not saved.restored:
        early = [name for name, jit in saved.jits.items() if jit.early]
        again = [name for name, jit in saved.jits.items() if jit.again]
        if early or again:
            log.info("  %d programs captured by their first call%s", len(early), f"; twice: {again}" if again else "")
        # a program the warm-up never ran is built in the first request that needs it, and is not saved
        idle = [name for name, jit in saved.jits.items() if jit.captured is None]
        if session._ple is not None and "cycle" in idle:
            idle.remove("cycle")  # with an n-gram embedding a cycle is two programs, never the one-program cycle
        if idle:
            log.warning("  not run while warming up (built when first needed, not saved): %s", ", ".join(idle))
    if not saved.restored and saved.path is not None:
        if saved.note:
            log.warning("programs %s: the next start compiles them again", saved.note)
        else:
            log.info(
                "programs saved to %s (%.0f MB, %.1fs): the next start loads them",
                saved.path,
                saved.bytes / 1e6,
                saved.seconds,
            )
    if runner.checkpoints.slots:
        size = session.checkpoint_bytes / 2**20
        log.info("%d state checkpoints of %.0f MiB for prompt reuse", runner.checkpoints.slots, size)
    pool.budget = max(0, pool.budget - taken)
    _report(args, runner, contexts, batch, stored, batch_seconds, taken, built, seen, yarn)
    return Made(runner, contexts, runners, batch, tokenizer, template, seen["vision"], registry, special,
                seen["copies"], {**seen, "chunk": chunk, "yarn": yarn})  # fmt: skip


def _flash(args: argparse.Namespace, path: Path, cls: Any = None) -> Made:
    """`ugollm.sessions.flash_verify_serve.main` up to its engine, with the vision runners and parts (module
    docstring)."""
    from ugollm import qwen4
    from ugollm.server.serve import (
        ARCH_BEAM,
        ARCH_CHUNK,
        ARCH_COPY,
        ARCH_DRAFTS,
        ARCH_EXTEND,
        DRAFT_TEMPERATURE,
        architecture,
        default_context,
        find_mtp,
        has_mtp,
    )

    arch = architecture(path)
    if arch != qwen4.ARCHITECTURE or qwen4.handles(path):
        raise SystemExit(f"{path.name}: --batch-verify is for Qwen4-35B-A3B and Qwen3.8-Flash-Next only")
    if args.draft_model:
        raise SystemExit("--batch-verify: batched cycles draft with the MTP block, not a DFlash2 drafter")
    if args.yarn:
        raise SystemExit("--batch-verify: not with --yarn (the batched programs read the model's own rotation table)")
    if args.speculative == 0:
        raise SystemExit("--batch-verify: batched cycles draft with the MTP block; not with --speculative 0")
    chunk = args.chunk or ARCH_CHUNK[arch]
    beam = args.beam if args.beam is not None else ARCH_BEAM[arch]
    if beam and "JITBEAM" not in os.environ:  # read by tinygrad when it compiles the programs
        os.environ["JITBEAM"] = str(beam)
    from ugollm import device

    device.configure(args.device)

    from ugollm.frontend.template import ChatTemplate
    from ugollm.runner.upstream import UpstreamRunner
    from ugollm.sessions import flash as s_flash
    from ugollm.sessions.flash_verify_step import FIRST, VerifyBatch
    from ugollm.tg import programs as tl_programs
    from ugollm.tg import yarn as tl_yarn
    from ugollm.tg.tokenizer import GGUFTokenizer
    from ugollm.vision.request import Registry
    from ugollm.vision_sessions.runner import FlashVisionSessionRunner
    from ugollm.weights import gguf

    if args.sessions < FIRST:
        raise SystemExit(f"--batch-verify: batched cycles start at {FIRST} requests; give --sessions {FIRST} or more")
    gc.disable()  # until the warm-up is done (as `ugollm.sessions.serve`)
    start = time.perf_counter()
    mtp = None  # the MTP block's own GGUF, for a model that does not carry it
    if not has_mtp(path):
        mtp = Path(args.mtp).expanduser() if args.mtp else find_mtp(path)
        if mtp is None:
            raise SystemExit(f"--batch-verify: no MTP block for {path.name} (--mtp)")
        if not has_mtp(mtp, arch):
            raise SystemExit(f"{mtp} has no MTP block for {path.name}")
    k = args.speculative if args.speculative is not None else ARCH_DRAFTS[arch][0]  # MTP drafts
    copy = args.copy if args.copy is not None else ARCH_COPY[arch]
    extend = args.extend if args.extend is not None else ARCH_EXTEND[arch]
    context = args.ctx or default_context(path)
    header = gguf.read(path, header_only=True).kv
    if context > int(header[f"{arch}.context_length"]):
        raise SystemExit(f"--mmproj serves at most the model's native context, {int(header[f'{arch}.context_length'])}")
    try:  # a context past the model's native one only through YaRN (ugollm.tg.yarn)
        yarn = tl_yarn.check(header, context, args.yarn)
    except ValueError as e:
        raise SystemExit(str(e)) from None
    runner = UpstreamRunner(
        path,
        context,
        chunk=chunk,
        speculative=k,
        drafter=None,
        checkpoints=args.state_checkpoints,
        mtp_path=mtp,
        copy=copy if mtp else 0,
        programs=None if args.program_cache == "0" else args.program_cache or tl_programs.directory(),
        extend=extend if mtp else 0,
        yarn=yarn,
    )
    session = runner.session
    if not runner.speculative:
        raise SystemExit("--mmproj needs the MTP block's drafts (--speculative 1 or more, and its file)")
    if args.extend_gate is not None and hasattr(session, "extend_gate"):
        session.extend_gate = None if args.extend_gate == "off" else float(args.extend_gate)
    if args.spec_trace:
        runner.spec_trace = str(Path(args.spec_trace).expanduser())
    if hasattr(session, "draft_temperature"):
        scale = args.draft_temperature if args.draft_temperature is not None else DRAFT_TEMPERATURE
        session.draft_temperature = None if scale == "off" else float(scale)
    tokenizer = GGUFTokenizer(runner.kv)
    template = None
    if tokenizer.chat_template and not args.no_chat_template:
        template = ChatTemplate(tokenizer.chat_template, tokenizer.bos_token, tokenizer.eos_token)
    kind = f"MTP ({mtp.name})" if mtp else "MTP"
    drafting = f", {runner.speculative} {kind} drafts per step" if runner.speculative else ""
    rows = getattr(session, "draft_head_rows", None) if runner.speculative else None
    drafting += f" from the head's first {rows:,} tokens" if rows else ""
    more = int(getattr(session, "extend", 0)) if runner.speculative else 0
    if more and getattr(session, "extend_gate", None) is not None:
        drafting += f", {more} more when each has p >= {session.extend_gate:g}"
    if runner.speculative and getattr(runner, "takes_draws", False):
        drafting += f", sampled requests' drafts drawn at {session.draft_temperature:g}x their temperature"
    drafting += f", copied blocks of {runner.copy}" if runner.copy else ""
    tuned = f", BEAM {os.environ['JITBEAM']} for tinygrad's kernels" if os.environ.get("JITBEAM") else ""
    saved = session.programs
    if saved.restored:
        doing = f"{len(saved.loaded)} programs loaded from {saved.path} ({saved.seconds:.1f}s), running each once"
    else:
        doing = f"compiling (programs {saved.note})" if saved.note else "compiling"
    log.info(
        "loaded %s in %.1fs%s; %s (prefill chunks of %d%s)",
        path.name,
        time.perf_counter() - start,
        drafting,
        doing,
        chunk,
        tuned,
    )
    runner.warmup()
    # the sessions before the collection below: what the first session's programs held before they were linked
    # again goes with it, not into the objects `gc.freeze` keeps
    t = time.perf_counter()
    contexts, _ = s_flash.build(runner, args.sessions)
    registry = Registry()  # the media handler's: every session's runner takes pictures from it
    runners = [(cls or FlashVisionSessionRunner)(runner, contexts, i, registry=registry) for i in range(args.sessions)]
    built = time.perf_counter() - t
    # the batched programs: loaded, or built on the sessions while they hold nothing; what they take of the memory
    # is taken from the sessions' positions (not what building them backed of the sessions' positions, which the
    # pool counts)
    from tinygrad import Device

    from ugollm.tg import default_device, synchronize

    allocator = Device[default_device()].allocator
    synchronize()
    gc.collect()
    allocator.free_cache()
    pool = contexts.pool
    assert pool is not None
    # the first positions `build` backed for every session it had room for, given up but the first session's: the
    # batched programs back theirs again (`VerifyBatch.capture`, sessions 0 .. B - 1), and what the programs take
    # comes on top; on top of 16 sessions' first positions it took the machine below the floor (docs/07 19, 21)
    for i in range(1, len(runners)):
        pool.release(i)
    free, backed, t = s_flash.available(), pool.used(), time.perf_counter()
    base = None if args.program_cache == "0" else args.program_cache or tl_programs.directory()
    batch = VerifyBatch(runner, contexts, runners, None if base is None else Path(base).expanduser() / "verify")
    made = batch.capture()
    stored = batch.programs.save() if made else False
    batch_seconds = time.perf_counter() - t
    synchronize()
    gc.collect()
    allocator.free_cache()
    taken = max(0, free - s_flash.available() - (pool.used() - backed))
    special = tokenizer.special_tokens
    seen = _vision(
        args, runner, contexts, runners, special, base, s_flash.SHARED, s_flash.DEMAND, s_flash.READERS, s_flash
    )
    gc.collect()
    gc.freeze()
    gc.enable()
    log.info("%s in %.1fs", "ready" if saved.restored else "compiled", runner.warmup_seconds)
    log.info("  %s", ", ".join(f"{name} {seconds:.0f}s" for name, seconds in runner.warmup_stages.items()))
    if not saved.restored:
        early = [name for name, jit in saved.jits.items() if jit.early]
        again = [name for name, jit in saved.jits.items() if jit.again]
        if early or again:
            log.info("  %d programs captured by their first call%s", len(early), f"; twice: {again}" if again else "")
        # a program the warm-up never ran is built in the first request that needs it, and is not saved
        idle = [name for name, jit in saved.jits.items() if jit.captured is None]
        if session._ple is not None and "cycle" in idle:
            idle.remove("cycle")  # with an n-gram embedding a cycle is two programs, never the one-program cycle
        if idle:
            log.warning("  not run while warming up (built when first needed, not saved): %s", ", ".join(idle))
    if not saved.restored and saved.path is not None:
        if saved.note:
            log.warning("programs %s: the next start compiles them again", saved.note)
        else:
            log.info(
                "programs saved to %s (%.0f MB, %.1fs): the next start loads them",
                saved.path,
                saved.bytes / 1e6,
                saved.seconds,
            )
    if runner.checkpoints.slots:
        size = session.checkpoint_bytes / 2**20
        log.info("%d state checkpoints of %.0f MiB for prompt reuse", runner.checkpoints.slots, size)
    pool.budget = max(0, pool.budget - taken)
    _report(args, runner, contexts, batch, stored, batch_seconds, taken, built, seen, yarn)
    return Made(runner, contexts, runners, batch, tokenizer, template, seen["vision"], registry, special,
                seen["copies"], {**seen, "chunk": chunk, "yarn": yarn})  # fmt: skip


def _vision(
    args: argparse.Namespace,
    runner: Any,
    contexts: Any,
    runners: list[Any],
    special: Mapping[str, int],
    base: Any,
    shared: Any,
    demand: Any,
    readers: Any,
    model_sessions: Any,
) -> dict[str, Any]:
    """The vision parts, added once the batched programs are loaded or built (module docstring): made on the first
    session, their set loaded or built and saved, checked, copied for every session; what they take of the
    machine's memory is measured as for the batched programs. Returns what `_report` logs."""
    from tinygrad import Device

    from ugollm.tg import default_device, synchronize
    from ugollm.vision.request import IMAGE_PAD
    from ugollm.vision_sessions import grid as vs_grid
    from ugollm.vision_sessions.programs import Copies, check

    allocator = Device[default_device()].allocator
    pool = contexts.pool
    first = runners[0]
    first._hold()  # the vision programs hold the first session's buffers, which is backed from its first position
    free, backed, t = model_sessions.available(), pool.used(), time.perf_counter()
    folder = None if base is None else Path(base).expanduser() / "vision"
    vision = first.attach(args.mmproj, folder, special[IMAGE_PAD])
    vs_grid.install(vision.encoder)  # the grid tables with a smaller host peak (ugollm.vision_sessions.grid)
    made = vision.programs
    restored, loaded, note = made.restored, len(made.loaded), made.note
    load_seconds = made.seconds
    stages = vision.warmup()
    first.forget()
    made.save()
    holding, problems = check(runner.session, contexts, made.jits, shared, demand, readers, int(vision.tile))
    if problems:
        raise SystemExit("the vision programs cannot be shared by the sessions:\n  " + "\n  ".join(problems))
    copies = Copies(contexts, {name: made.jits[name] for name in holding}, allocator.free_cache)
    for r in runners:
        r.vision, r.image_pad, r.copies = vision, int(special[IMAGE_PAD]), copies
    synchronize()
    import gc

    gc.collect()
    allocator.free_cache()
    taken = max(0, free - model_sessions.available() - (pool.used() - backed))
    pool.budget = max(0, pool.budget - taken)
    return {
        "vision": vision,
        "copies": copies,
        "seconds": time.perf_counter() - t,
        "stages": stages,
        "restored": restored,
        "loaded": loaded,
        "note": note,
        "load_seconds": load_seconds,
        "taken": taken,
        "holding": holding,
    }


def _report(
    args: argparse.Namespace,
    runner: Any,
    contexts: Any,
    batch: Any,
    stored: bool,
    batch_seconds: float,
    taken: int,
    built: float,
    seen: dict[str, Any],
    yarn: Any,
) -> None:
    """The production server's lines on the batched programs, the sessions and their positions, with the vision
    parts' between the sessions' and the positions'."""
    pool = contexts.pool
    note = batch.programs.note
    how = (
        f"loaded from {batch.programs.path}"
        if batch.programs.restored
        else f"built{f', saved to {batch.programs.path}' if stored else ''}{f' ({note})' if note else ''}"
    )
    log.info(
        "batched draft-and-verify cycles from %d requests at once: programs of %s sessions (drafts a session), %s in "
        "%.1fs, %.1f GiB",
        batch.first,
        ", ".join(f"{b} ({batch.K[b]})" for b in batch.counts) or "none",
        how,
        batch_seconds,
        taken / 2**30,
    )
    log.info(
        "%d sessions in %.1fs (%s): %d tensors each, %.1f GiB held and %d regions of %.1f GiB backed as positions "
        "are reached; %d programs copied, sharing arenas of %.1f GiB",
        args.sessions,
        built,
        ", ".join(f"{stage} {seconds:.1f}s" for stage, seconds in contexts.seconds.items()),
        len(contexts.places),
        contexts.bytes(0) / 2**30,
        len(contexts.regions[0]),
        contexts.bytes(0, regions=True) / 2**30,
        len(contexts.programs),
        contexts.arena_bytes / 2**30,
    )
    vision, made = seen["vision"], seen["vision"].programs
    if seen["restored"]:
        doing = f"{seen['loaded']} programs loaded from {made.path} ({seen['load_seconds']:.1f}s)"
    else:
        doing = f"compiled (programs {seen['note']})" if seen["note"] else "compiled"
    log.info(
        "vision encoder from %s (%d weights rounded to float16 inexactly); %s; ready in %.1fs (%s); %s copied for "
        "each session, sharing arenas of %.2f GiB; %.1f GiB taken",
        Path(args.mmproj).name,
        vision.encoder.inexact,
        doing,
        seen["seconds"],
        ", ".join(f"{name} {seconds:.0f}s" for name, seconds in seen["stages"].items()),
        " and ".join(seen["holding"]) or "no program",
        seen["copies"].arena_bytes / 2**30,
        seen["taken"] / 2**30,
    )
    if not seen["restored"] and made.path is not None:
        if made.note:
            log.warning("vision programs %s: the next start compiles them again", made.note)
        else:
            log.info("vision programs saved to %s (%.0f MB, %.1fs)", made.path, made.bytes / 1e6, made.seconds)
    log.info(
        "the sessions' positions: %.1f GiB, %d positions at %.2f KiB each (the native context is %d), %d at a time",
        pool.budget / 2**30,
        pool.budget // pool.per_position,
        pool.per_position / 1024,
        runner.max_context,
        pool.step,
    )


def main(args: argparse.Namespace, path: Path) -> int:
    why = refusal(args, path)
    if why is not None:
        raise SystemExit(why)
    made = make(args, path)
    import uvicorn

    from ugollm import qwen4
    from ugollm.server.app import ServerConfig, create_app
    from ugollm.server.client import EngineClient
    from ugollm.server.serve import sampling_defaults
    from ugollm.vision.request import Images, VisionTokens
    from ugollm.vision_sessions.engine import FlashVisionEngine, Qwen4VisionEngine

    runner, pool = made.runner, made.contexts.pool
    cls = Qwen4VisionEngine if qwen4.handles(path) else FlashVisionEngine
    engine = cls(
        made.runners,
        made.batch,
        max_waiting=args.max_waiting,
        call=made.notes["chunk"],
        pool=pool,
        registry=made.registry,
    )
    images = Images(VisionTokens.of(made.special), made.registry)
    name = args.name or str(runner.kv.get("general.name") or path.stem)
    config = ServerConfig(name, runner.max_context, sampling_defaults(runner.kv), args.api_key, args.queue_timeout)
    app = create_app(EngineClient(engine), made.tokenizer, made.template, config, media=images)  # type: ignore[arg-type]
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning", lifespan="off"))
    http = threading.Thread(target=server.run, name="http", daemon=True)
    http.start()
    log.info("serving %s on http://%s:%d/v1 (context %d), images through %s", name, args.host, args.port,
             runner.max_context, Path(args.mmproj).name)  # fmt: skip
    signal.signal(signal.SIGTERM, lambda *_: engine.stop())  # what service managers send; Ctrl-C raises below
    try:
        engine.run()  # tinygrad's devices and JIT stay on this thread
    except KeyboardInterrupt:
        log.info("stopping")
    finally:
        server.should_exit = True
        http.join(timeout=10)
    return 0
