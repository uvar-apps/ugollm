"""Build the programs of the ugollm entries of a llama-swap config ahead of time, so that llama-swap's starts load them.

A server builds its programs in its warm-up and saves them before it answers /health; a later start with the same
model file, flags and sources loads them. The first start after an update (a change under `src/ugollm/tg`,
`src/ugollm/qwen4`, the vision packages or tinygrad) builds them again, which can take longer than llama-swap's
`healthCheckTimeout`. This runs each entry's own command once, by hand, and stops it as soon as it is ready:

    uv run --with pyyaml tools/prebuild.py                       # each ugollm entry of ~/.config/llama-swap/config.yaml
    uv run --with pyyaml tools/prebuild.py ugollm-qwen4-35b-a3b  # only these entries
    uv run --with pyyaml tools/prebuild.py --dry-run             # what it would run

- **The command** is the entry's own, with `${PORT}` a free port and the entry's `env`. Variables of this shell that
  choose programs or a source tree (`UGOLLM_*`, `BEAM*`, `JITBEAM*`, `AMD*`, `HCQ*`, `KFD*`, `DEV`, `PYTHONPATH`) are
  left out: llama-swap's service does not have them, and with them the programs would be saved under another key.
- **In stages:** an entry with `--sessions`, `--batch-verify` or `--batch` starts first without them, one with
  `--mmproj` without it, then with each in turn, so that no start builds two sets at once (on Flash-Next
  `UD-Q4_K_XL` that took the machine under 8 GiB free). A stage whose programs are saved only loads them.
- **One start at a time,** each under `tools/guard.sh`: it refuses to start while anything holds the GPU (a model
  llama-swap has loaded included), and kills the server if free memory falls under the floor (`--floor`; default
  10 GiB for Qwen4-35B-A3B, 5 for the other models).
- Programs the warm-up never runs are built by the first request that needs them, at any start, and are not saved.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import re
import shlex
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]
GUARD = REPO / "tools" / "guard.sh"
CONFIG = "~/.config/llama-swap/config.yaml"
KEYED = ("UGOLLM_", "BEAM", "JITBEAM", "AMD", "HCQ", "KFD")  # prefixes of variables that choose programs
UNSET = ("DEV", "PYTHONPATH")
SESSIONS = {"--sessions": True, "--batch-verify": False, "--batch": False}  # flag: whether it takes a value
IMAGES = {"--mmproj": True}
NOTED = ("loaded from", "saved to", "not loaded", "next start compiles")  # the log's lines about saved programs


@dataclass
class Entry:
    name: str
    argv: list[str]
    env: dict[str, str]


@dataclass
class Result:
    entry: str
    stage: str
    ok: bool
    seconds: float
    built: bool
    lines: list[str]
    log: Path


def entries(config: dict[str, Any]) -> list[Entry]:
    """The entries of a llama-swap config whose command is `ugollm serve`, in the config's order."""
    found = []
    for name, model in (config.get("models") or {}).items():
        model = model or {}
        argv = shlex.split(str(model.get("cmd", "")).replace("\\\n", " "))
        if not is_ugollm_serve(argv):
            continue
        env = dict(str(item).split("=", 1) for item in model.get("env") or [] if "=" in str(item))
        found.append(Entry(str(name), argv, env))
    return found


def is_ugollm_serve(argv: list[str]) -> bool:
    """Whether `argv` runs `ugollm serve`: the `ugollm` command, or `python -m ugollm.cli`."""
    if "serve" not in argv:
        return False
    head = argv[: argv.index("serve")]
    return any(Path(a).name == "ugollm" for a in head) or "ugollm.cli" in head


def without(argv: list[str], flags: dict[str, bool]) -> list[str]:
    """`argv` without `flags` (and the value of those that take one, as `--flag V` or `--flag=V`)."""
    kept: list[str] = []
    skip = False
    for a in argv:
        if skip:
            skip = False
            continue
        name = a.split("=", 1)[0]
        if name in flags:
            skip = flags[name] and "=" not in a
            continue
        kept.append(a)
    return kept


def stages(argv: list[str]) -> list[tuple[str, list[str]]]:
    """The starts that build an entry's sets one at a time: the model's own, the sessions', the images'. A stage
    that would run the same command as the one before is left out."""
    model, sessions = without(without(argv, SESSIONS), IMAGES), without(argv, IMAGES)
    staged = [("model", model), ("sessions", sessions), ("images", argv)]
    kept: list[tuple[str, list[str]]] = []
    for label, a in staged:
        if all(a != b for _, b in kept):
            kept.append((label, a))
    return kept


def environment(base: dict[str, str], entry: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    """`base` without the variables that choose programs or a source tree, then the entry's own; and the names left
    out."""
    dropped = sorted(k for k in base if k.startswith(KEYED) or k in UNSET)
    env = {k: v for k, v in base.items() if k not in dropped}
    env.update(entry)
    return env, [k for k in dropped if k not in entry]


def with_port(argv: list[str], port: int) -> list[str]:
    return [a.replace("${PORT}", str(port)) for a in argv]


def with_programs(argv: list[str], directory: str | None) -> list[str]:
    """`argv` with `--program-cache DIRECTORY`, replacing one it has (None: as it is)."""
    if directory is None:
        return argv
    return [*without(argv, {"--program-cache": True}), "--program-cache", directory]


def option(argv: list[str], flag: str) -> str | None:
    for i, a in enumerate(argv):
        if a == flag and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(flag + "="):
            return a.split("=", 1)[1]
    return None


def model_path(argv: list[str]) -> Path:
    """The model file, as `ugollm serve`'s own parser reads `argv`."""
    from ugollm.cli import build_parser

    return Path(build_parser().parse_args(with_port(argv, 8000)[argv.index("serve") :]).model).expanduser()


def short(path: str) -> str:
    """A path's last part, with the folder of the batched or vision sets before it."""
    parts = path.rstrip("/").split("/")
    return "/".join(parts[-2:]) if len(parts) > 1 and parts[-2] in ("verify", "vision") else parts[-1]


def summarize(text: str) -> tuple[bool, list[str]]:
    """Whether a server's log says it built and saved programs, and the clauses of its lines about saved programs,
    with each path's last part."""
    lines = []
    for line in text.splitlines():
        if not any(n in line for n in NOTED):
            continue
        line = re.sub(r"^\d\d:\d\d:\d\d ugollm\.\w+ ", "", line)
        line = re.sub(r"/[^\s()]+", lambda m: short(m.group(0)), line)
        at = min(line.find(n) for n in NOTED if n in line)
        cut = max(line.rfind("; ", 0, at), line.rfind(": ", 0, at))
        lines.append((line[cut + 2 :] if cut >= 0 else line).split("; ")[0][:200])
    return any("saved to" in line for line in lines), lines


def floor(argv: list[str]) -> float:
    """The guard's memory floor for a first start, in GiB: 10 for Qwen4-35B-A3B, 5 for the other models (10 when
    the model file cannot be read)."""
    try:
        from ugollm import qwen4

        return 5.0 if not qwen4.handles(model_path(argv)) else 10.0
    except (Exception, SystemExit):
        return 10.0


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def ready(host: str, port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2) as r:
            return int(r.status) == 200
    except OSError:
        return False


def run(entry: str, stage: str, argv: list[str], env: dict[str, str], logs: Path, timeout: float) -> Result:
    """Start one command under the guard, wait until it serves, stop it, and read what its log says."""
    port = free_port()
    command = with_port(argv, port)
    host = option(command, "--host") or "127.0.0.1"
    host = "127.0.0.1" if host in ("0.0.0.0", "::") else host
    log = logs / f"{entry}-{stage}.log"
    said = logs / f"{entry}-{stage}.guard.txt"
    print(f"\n== {entry}, {stage}: {shlex.join(command)}", flush=True)
    start = time.monotonic()
    with open(said, "w") as out:
        guard = subprocess.Popen([str(GUARD), str(log), "--", *command], env=env, stdout=out, stderr=subprocess.STDOUT)
    job: int | None = None
    ok = False
    try:
        while guard.poll() is None:
            text = log.read_text(errors="replace") if log.exists() else ""
            if job is None and (m := re.search(r"job pid (\d+)", text)):
                job = int(m.group(1))
            if " serving " in text and ready(host, port):
                ok = True
                break
            if time.monotonic() - start > timeout:
                print(f"   not ready after {timeout:.0f} s: stopped", flush=True)
                break
            time.sleep(2)
    finally:
        seconds = time.monotonic() - start
        _stop(guard, job)
    text = log.read_text(errors="replace") if log.exists() else ""
    built, lines = summarize(text)
    if "KILLED by the watchdog" in text:
        ok = False
    if not ok:  # the guard's refusals are in its own output only; its other lines are in the log too
        refused = [x for x in said.read_text(errors="replace").splitlines() if x and x not in text]
        print("", *refused, *text.splitlines()[-15:], sep="\n   ", flush=True)
    return Result(entry, stage, ok and not any("next start compiles" in x for x in lines), seconds, built, lines, log)


def _stop(guard: subprocess.Popen[bytes], job: int | None) -> None:
    """Stop the server (it exits in about a second on SIGTERM), then its process group if it is still there."""
    if guard.poll() is not None:
        return
    if job is None:  # not started yet (the guard waits for its lock): the guard alone
        guard.terminate()
        guard.wait()
        return
    with contextlib.suppress(ProcessLookupError):
        os.kill(job, signal.SIGTERM)
    try:
        guard.wait(timeout=120)
    except subprocess.TimeoutExpired:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(job, signal.SIGKILL)
        guard.wait()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    p.add_argument("names", nargs="*", help="entries to build (default: every ugollm entry of the config)")
    p.add_argument("--config", default=CONFIG, help=f"llama-swap's config (default {CONFIG})")
    p.add_argument("--logs", default=str(REPO / "out" / "prebuild"), help="where each start's log goes")
    p.add_argument("--floor", type=float, default=None, help="the guard's memory floor in GiB (default per model)")
    p.add_argument("--timeout", type=float, default=3600, help="seconds a start may take to be ready (default 3600)")
    p.add_argument(
        "--program-cache",
        default=None,
        metavar="DIR",
        help="add --program-cache DIR to every command: for a test on a copy (llama-swap's starts use the default)",
    )
    p.add_argument("--dry-run", action="store_true", help="print the starts it would make, and make none")
    args = p.parse_args(argv)
    try:
        import yaml  # type: ignore[import-untyped]
    except ImportError:
        print("needs PyYAML: uv run --with pyyaml tools/prebuild.py", file=sys.stderr)
        return 2
    config = yaml.safe_load(Path(args.config).expanduser().read_text()) or {}
    found = entries(config)
    if unknown := [n for n in args.names if n not in {e.name for e in found}]:
        names = ", ".join(e.name for e in found) or "none"
        print(f"not ugollm entries of {args.config}: {', '.join(unknown)} (they are: {names})", file=sys.stderr)
        return 2
    chosen = [e for e in found if not args.names or e.name in args.names]
    if not chosen:
        print(f"no ugollm entry in {args.config}", file=sys.stderr)
        return 2
    plan = []
    for e in chosen:
        env, dropped = environment(dict(os.environ), e.env)
        if dropped:
            print(f"{e.name}: without {', '.join(dropped)} from this shell (llama-swap's service does not set them)")
        gib = args.floor if args.floor is not None else floor(e.argv)
        for stage, a in stages(e.argv):
            plan.append((e.name, stage, with_programs(a, args.program_cache), dict(env, FLOOR_GIB=f"{gib:g}")))
    for name, stage, a, env in plan:
        print(f"{name}, {stage} (floor {env['FLOOR_GIB']} GiB): {shlex.join(a)}")
    if args.dry_run:
        return 0
    logs = Path(args.logs).expanduser()
    logs.mkdir(parents=True, exist_ok=True)
    results: list[Result] = []
    for name, stage, a, env in plan:
        r = run(name, stage, a, env, logs, args.timeout)
        results.append(r)
        state = "built and saved" if r.built else "loaded"
        print(f"   {'ready' if r.ok else 'FAILED'} after {r.seconds:.0f} s; {state if r.ok else 'see ' + str(r.log)}")
        for line in r.lines:
            print(f"     {line}")
        if not r.ok:
            break
    print("\nSummary:")
    for r in results:
        what = f"{'built' if r.built else 'loaded'} in {r.seconds:.0f} s" if r.ok else f"FAILED ({r.log})"
        print(f"  {r.entry}, {r.stage}: {what}")
    if len(results) < len(plan):
        print(f"  {len(plan) - len(results)} later starts not made")
    return 0 if all(r.ok for r in results) and len(results) == len(plan) else 1


if __name__ == "__main__":
    sys.exit(main())
