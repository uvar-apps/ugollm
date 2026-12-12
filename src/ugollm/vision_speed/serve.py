"""`ugollm serve MODEL --mmproj FILE`, every mode (docs/08-vision.md, step V7): the servers of step V6
(`ugollm.vision_reuse.serve`, copied) with the runners of `ugollm.vision_speed.runner`, whose vision encoder fuses
attention into one kernel per block of queries.

`ugollm.server.serve.main` hands every server started with `--mmproj` here. Each mode is an earlier step's server,
copied where it makes its runner itself, with that one change:

  --sessions N --batch-verify    `ugollm.vision_sessions.serve.main` (V5), its sessions' runners
                                 `SpeedVisionSessionRunner` or `SpeedFlashVisionSessionRunner`, made by its `make`
  one session, Qwen3.8-Flash-Next  `ugollm.vision_flash.serve.main` (V4), its runner `SpeedFlashVisionRunner`, made
                                 by its `make_runner`
  one session, Qwen4-35B-A3B     `ugollm.vision.serve.main` (V3), its runner `SpeedVisionRunner`

Each refuses what that step's server refuses, with its messages (`refusal` of each module).
"""

from __future__ import annotations

import argparse
import gc
import logging
import os
import signal
import threading
import time
from pathlib import Path

log = logging.getLogger("ugollm.serve")


def main(args: argparse.Namespace, path: Path) -> int:
    from ugollm import qwen4

    if getattr(args, "sessions", 1) > 1 or getattr(args, "batch", False) or getattr(args, "batch_verify", False):
        return _sessions(args, path)
    if qwen4.handles(path):
        return _one_qwen4(args, path)
    return _one_flash(args, path)


def _sessions(args: argparse.Namespace, path: Path) -> int:
    """`ugollm.vision_sessions.serve.main`, its sessions' runners `Speed*SessionRunner`."""
    from ugollm import qwen4
    from ugollm.vision_sessions.serve import make, refusal
    from ugollm.vision_speed.runner import SpeedFlashVisionSessionRunner, SpeedVisionSessionRunner

    why = refusal(args, path)
    if why is not None:
        raise SystemExit(why)
    made = make(args, path, cls=SpeedVisionSessionRunner if qwen4.handles(path) else SpeedFlashVisionSessionRunner)
    import uvicorn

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


def _one_flash(args: argparse.Namespace, path: Path) -> int:
    """`ugollm.vision_flash.serve.main`, its runner `SpeedFlashVisionRunner`."""
    from ugollm.vision_flash.serve import beam, make_runner, refusal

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
    from ugollm.vision_speed.runner import SpeedFlashVisionRunner

    start = time.perf_counter()
    runner = make_runner(args, path, cls=SpeedFlashVisionRunner)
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


def _one_qwen4(args: argparse.Namespace, path: Path) -> int:
    """`ugollm.vision.serve.main`, its runner `SpeedVisionRunner`."""
    from ugollm.qwen4.serve import BEAM, CHUNK, COPY, DRAFTS, EXTEND, program_directory
    from ugollm.server.serve import DRAFT_TEMPERATURE, sampling_defaults
    from ugollm.vision.serve import refusal

    why = refusal(args, path)
    if why is not None:
        raise SystemExit(why)
    if args.mtp:
        raise SystemExit(f"{path.name}: Qwen4-35B-A3B's MTP block is in its own file")
    chunk = args.chunk or CHUNK
    beam = args.beam if args.beam is not None else BEAM
    if beam and "JITBEAM" not in os.environ:  # read by tinygrad when it compiles the programs
        os.environ["JITBEAM"] = str(beam)
    from ugollm import device

    device.configure(args.device)
    import uvicorn

    from ugollm.engine.core import Engine
    from ugollm.qwen4.tg.tokenizer import Qwen4Template, Qwen4Tokenizer
    from ugollm.server.app import ServerConfig, create_app
    from ugollm.server.client import EngineClient
    from ugollm.vision.request import IMAGE_PAD, Images, VisionTokens
    from ugollm.vision_speed.runner import SpeedVisionRunner
    from ugollm.weights import gguf

    gc.disable()  # until the warm-up is done (ugollm.qwen4.serve)
    start = time.perf_counter()
    kv = gguf.read(path, header_only=True).kv
    arch = str(kv.get("general.architecture", ""))
    k = args.speculative if args.speculative is not None else DRAFTS
    copy = args.copy if args.copy is not None else COPY
    extend = args.extend if args.extend is not None else EXTEND
    context = args.ctx or int(kv[f"{arch}.context_length"])
    if context > int(kv[f"{arch}.context_length"]):
        raise SystemExit(f"--mmproj serves at most the model's native context, {int(kv[f'{arch}.context_length'])}")
    base = None if args.program_cache == "0" else args.program_cache or program_directory()
    runner = SpeedVisionRunner(
        path,
        context,
        chunk=chunk,
        speculative=k,
        checkpoints=args.state_checkpoints,
        copy=copy if k else 0,
        programs=base,
        extend=extend if k else 0,
        yarn=None,
    )
    session = runner.session
    if not runner.speculative:
        raise SystemExit("--mmproj needs the MTP block's drafts (--speculative 1 or more)")
    if args.extend_gate is not None:
        session.extend_gate = None if args.extend_gate == "off" else float(args.extend_gate)
    if args.spec_trace:
        runner.spec_trace = str(Path(args.spec_trace).expanduser())
    scale = args.draft_temperature if args.draft_temperature is not None else DRAFT_TEMPERATURE
    session.draft_temperature = None if scale == "off" else float(scale)
    tokenizer = Qwen4Tokenizer(runner.kv)
    template = None if args.no_chat_template else Qwen4Template(tokenizer)
    saved = session.programs
    if saved.restored:
        doing = f"{len(saved.loaded)} programs loaded from {saved.path} ({saved.seconds:.1f}s), running each once"
    else:
        doing = f"compiling (programs {saved.note})" if saved.note else "compiling"
    tuned = f", BEAM {os.environ['JITBEAM']} for tinygrad's kernels" if os.environ.get("JITBEAM") else ""
    log.info(
        "loaded %s in %.1fs (Qwen4-35B-A3B's own code, ugollm.qwen4: %s), %d MTP drafts per step; %s "
        "(prefill chunks of %d%s)",
        path.name,
        time.perf_counter() - start,
        ", ".join(f"{n} {name}" for name, n in session.adopted.items()),
        runner.speculative,
        doing,
        chunk,
        tuned,
    )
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
    vision = runner.attach(
        args.mmproj, None if base is None else Path(base).expanduser() / "vision", special[IMAGE_PAD]
    )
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
    gc.collect()
    gc.freeze()
    gc.enable()
    if runner.checkpoints.slots:
        size = session.checkpoint_bytes / 2**20
        log.info("%d state checkpoints of %.0f MiB for prompt reuse", runner.checkpoints.slots, size)

    images = Images(VisionTokens.of(special), runner.registry)
    engine = Engine(runner, max_waiting=args.max_waiting, prefill_slice=chunk * args.prefill_chunks)
    name = args.name or str(runner.kv.get("general.name") or path.stem)
    config = ServerConfig(name, runner.max_context, sampling_defaults(runner.kv), args.api_key, args.queue_timeout)
    app = create_app(EngineClient(engine), tokenizer, template, config, media=images)  # type: ignore[arg-type]
    server = uvicorn.Server(uvicorn.Config(app, host=args.host, port=args.port, log_level="warning", lifespan="off"))
    http = threading.Thread(target=server.run, name="http", daemon=True)
    http.start()
    log.info("serving %s on http://%s:%d/v1 (context %d), images through %s", name, args.host, args.port,
             runner.max_context, Path(args.mmproj).name)  # fmt: skip
    signal.signal(signal.SIGTERM, lambda *_: engine.stop())
    try:
        engine.run()
    except KeyboardInterrupt:
        log.info("stopping")
    finally:
        server.should_exit = True
        http.join(timeout=10)
    return 0
