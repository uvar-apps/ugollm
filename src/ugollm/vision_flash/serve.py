"""`ugollm serve FLASH-NEXT --mmproj FILE`: images on Qwen3.8-Flash-Next (docs/08-vision.md, step V4).

`ugollm.server.serve.main` hands a server started with `--mmproj` on a model other than Qwen4-35B-A3B here. This is
the generic path of `ugollm.server.serve.main` (the one a Flash-Next server without `--sessions` takes), copied, with
the vision parts added after the warm-up as `ugollm.vision.serve` adds them:

- the runner is `ugollm.vision_flash.runner.FlashVisionRunner`, made by `make_runner` with the settings that path
  gives (`ARCH_CHUNK`, `ARCH_BEAM`, `ARCH_DRAFTS`, `ARCH_COPY`, `ARCH_EXTEND`, the MTP block's own file, the native
  context, the program directory), so the server loads the saved program set it loads without `--mmproj`;
- after the warm-up (which saves that set when it built it), the vision parts load or build their own program set,
  in the directory "vision" of the program directory (`ugollm.vision.model`);
- the chat endpoint takes image parts through `ugollm.vision.request.Images`.

This step serves Qwen3.8-Flash-Next, one session, at its native context at most. Each of these is refused with a
message: other models (Qwen4-35B-A3B goes to `ugollm.vision.serve`), `--sessions` above 1 and the batched modes
(step V5), a DFlash2 drafter, YaRN, no MTP block, and an mmproj file whose rows are not the model's width.
"""

from __future__ import annotations

import argparse
import logging
import os
import signal
import threading
import time
from pathlib import Path
from typing import Any

log = logging.getLogger("ugollm.serve")


def refusal(args: argparse.Namespace, path: Path) -> str | None:
    """Why a server cannot take `--mmproj` with these arguments, or None."""
    from ugollm import qwen4
    from ugollm.server.serve import architecture

    if architecture(path) != qwen4.ARCHITECTURE or qwen4.handles(path):
        return f"{path.name}: --mmproj serves Qwen4-35B-A3B and Qwen3.8-Flash-Next in this version"
    if getattr(args, "sessions", 1) > 1 or getattr(args, "batch", False) or getattr(args, "batch_verify", False):
        return "--mmproj runs one session in this version: no --sessions, --batch or --batch-verify yet"
    if args.draft_model:
        return "--mmproj with --draft-model: images are drafted for by the model's MTP block only"
    if args.yarn:
        return "--mmproj with --yarn: images are served at the model's native context in this version"
    mmproj = Path(args.mmproj).expanduser()
    if not mmproj.is_file():
        return f"--mmproj {args.mmproj}: no such file"
    return None


def beam(args: argparse.Namespace, path: Path) -> None:
    """`JITBEAM` as `ugollm.server.serve` sets it, before tinygrad loads (it is read then, and in the program key)."""
    from ugollm.server import serve as base

    arch = base.architecture(path)
    chosen = args.beam if args.beam is not None else base.ARCH_BEAM.get(arch, 0)
    if chosen and "JITBEAM" not in os.environ:
        os.environ["JITBEAM"] = str(chosen)


def make_runner(args: argparse.Namespace, path: Path, cls: Any = None) -> Any:
    """The runner and its session as `ugollm.server.serve.main` makes them for this file without `--mmproj` (no
    drafter, no YaRN), with the host settings it gives the session after; `cls` a subclass of `FlashVisionRunner`
    to make instead (a check's). After `beam` and the device's configuration."""
    from ugollm.server import serve as base
    from ugollm.tg import programs as tl_programs
    from ugollm.vision_flash.runner import FlashVisionRunner
    from ugollm.weights import gguf

    arch = base.architecture(path)
    chunk = args.chunk or base.ARCH_CHUNK.get(arch, base.DEFAULT_CHUNK)
    mtp = None  # the MTP block's own GGUF, for a model that does not carry it
    if not base.has_mtp(path) and args.speculative != 0:
        mtp = Path(args.mtp).expanduser() if args.mtp else base.find_mtp(path)
        if mtp is not None and not base.has_mtp(mtp, arch):
            raise SystemExit(f"{mtp} has no MTP block for {path.name}")
    mtp_drafts, _ = base.ARCH_DRAFTS.get(arch, (base.DEFAULT_DRAFTS, base.DFLASH_DRAFTS))
    default = mtp_drafts if mtp or base.has_mtp(path) else 0
    k = args.speculative if args.speculative is not None else default
    copy = args.copy if args.copy is not None else base.ARCH_COPY.get(arch, 0)
    extend = args.extend if args.extend is not None else base.ARCH_EXTEND.get(arch, 0)
    context = args.ctx or base.default_context(path)
    native = int(gguf.read(path, header_only=True).kv[f"{arch}.context_length"])
    if context > native:
        raise SystemExit(f"--mmproj serves at most the model's native context, {native}")
    runner = (cls or FlashVisionRunner)(
        path,
        context,
        chunk=chunk,
        speculative=k,
        drafter=None,
        checkpoints=args.state_checkpoints,
        mtp_path=mtp if k else None,
        copy=copy if k and mtp else 0,
        programs=None if args.program_cache == "0" else args.program_cache or tl_programs.directory(),
        extend=extend if k and mtp else 0,
        yarn=None,
    )
    if not runner.speculative:
        raise SystemExit("--mmproj needs the MTP block's drafts (--speculative 1 or more, and its file)")
    session = runner.session
    if args.extend_gate is not None and hasattr(session, "extend_gate"):
        session.extend_gate = None if args.extend_gate == "off" else float(args.extend_gate)
    if args.spec_trace and hasattr(runner, "spec_trace"):
        runner.spec_trace = str(Path(args.spec_trace).expanduser())
    if hasattr(session, "draft_temperature"):
        scale = args.draft_temperature if args.draft_temperature is not None else base.DRAFT_TEMPERATURE
        session.draft_temperature = None if scale == "off" else float(scale)
    return runner


def main(args: argparse.Namespace, path: Path) -> int:
    why = refusal(args, path)
    if why is not None:
        raise SystemExit(why)
    beam(args, path)
    from ugollm import device

    device.configure(args.device)
    import uvicorn

    from ugollm.engine.core import Engine
    from ugollm.frontend.template import ChatTemplate
    from ugollm.server.app import ServerConfig, create_app
    from ugollm.server.client import EngineClient
    from ugollm.server.serve import sampling_defaults
    from ugollm.tg import programs as tl_programs
    from ugollm.tg.tokenizer import GGUFTokenizer
    from ugollm.vision.request import IMAGE_PAD, Images, VisionTokens

    start = time.perf_counter()
    runner = make_runner(args, path)
    session = runner.session
    tokenizer = GGUFTokenizer(runner.kv)
    template = None
    if tokenizer.chat_template and not args.no_chat_template:
        template = ChatTemplate(tokenizer.chat_template, tokenizer.bos_token, tokenizer.eos_token)
    drafting = f", {runner.speculative} MTP drafts per step"
    rows = getattr(session, "draft_head_rows", None)
    drafting += f" from the head's first {rows:,} tokens" if rows else ""
    more = int(getattr(session, "extend", 0))
    if more and getattr(session, "extend_gate", None) is not None:
        drafting += f", {more} more when each has p >= {session.extend_gate:g}"
    if getattr(runner, "takes_draws", False):
        drafting += f", sampled requests' drafts drawn at {session.draft_temperature:g}x their temperature"
    drafting += f", copied blocks of {runner.copy}" if runner.copy else ""
    tuned = f", BEAM {os.environ['JITBEAM']} for tinygrad's kernels" if os.environ.get("JITBEAM") else ""
    saved = session.programs
    if saved.restored:
        doing = f"{len(saved.loaded)} programs loaded from {saved.path} ({saved.seconds:.1f}s), running each once"
    else:
        doing = f"compiling (programs {saved.note})" if saved.note else "compiling"
    log.info("loaded %s in %.1fs%s; %s (prefill chunks of %d%s)", path.name, time.perf_counter() - start, drafting,
             doing, runner.chunk, tuned)  # fmt: skip
    runner.warmup()
    log.info("%s in %.1fs", "ready" if saved.restored else "compiled", runner.warmup_seconds)
    log.info("  %s", ", ".join(f"{name} {seconds:.0f}s" for name, seconds in runner.warmup_stages.items()))
    if not saved.restored and saved.path is not None:
        if saved.note:
            log.warning("programs %s: the next start compiles them again", saved.note)
        else:
            log.info("programs saved to %s (%.0f MB, %.1fs)", saved.path, saved.bytes / 1e6, saved.seconds)

    # the vision parts, after the session's own set is loaded or saved (ugollm.vision.model)
    t = time.perf_counter()
    special = tokenizer.special_tokens
    folder = None if args.program_cache == "0" else args.program_cache or tl_programs.directory()
    base = None if folder is None else Path(folder).expanduser()
    vision = runner.attach(args.mmproj, None if base is None else base / "vision", special[IMAGE_PAD])
    made = vision.programs
    if made.restored:
        doing = f"{len(made.loaded)} programs loaded from {made.path} ({made.seconds:.1f}s)"
    else:
        doing = f"compiling (programs {made.note})" if made.note else "compiling"
    log.info("vision encoder from %s (%d weights rounded to float16 inexactly); %s", Path(args.mmproj).name,
             vision.encoder.inexact, doing)  # fmt: skip
    stages = vision.warmup()
    runner.forget()
    made.save()
    log.info(
        "vision %s in %.1fs (%s)",
        "ready" if made.restored else "compiled",
        time.perf_counter() - t,
        ", ".join(f"{name} {seconds:.0f}s" for name, seconds in stages.items()),
    )
    if not made.restored and made.path is not None:
        if made.note:
            log.warning("vision programs %s: the next start compiles them again", made.note)
        else:
            log.info("vision programs saved to %s (%.0f MB, %.1fs)", made.path, made.bytes / 1e6, made.seconds)
    if runner.checkpoints.slots:
        size = session.checkpoint_bytes / 2**20
        log.info("%d state checkpoints of %.0f MiB for prompt reuse", runner.checkpoints.slots, size)

    images = Images(VisionTokens.of(special), runner.registry)
    engine = Engine(runner, max_waiting=args.max_waiting, prefill_slice=runner.chunk * args.prefill_chunks)
    name = args.name or str(runner.kv.get("general.name") or path.stem)
    config = ServerConfig(name, runner.max_context, sampling_defaults(runner.kv), args.api_key, args.queue_timeout)
    app = create_app(EngineClient(engine), tokenizer, template, config, media=images)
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
