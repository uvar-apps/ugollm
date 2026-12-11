"""Each session's copy of the vision programs that hold a session's state (docs/08-vision.md, step V5).

The vision parts (`ugollm.vision.model.VisionModel`) are made after the sessions, while the session object holds one
of them, so their image prefill and rotation programs hold that session's buffers: its caches (regions the sessions'
pool backs on demand), its recurrent and convolution state, the MTP block's cache and `_vh`. `Copies` makes a copy
of each for every session, linked to that session's buffers as `ugollm.sessions.Contexts` links the model's own
programs: one arena (`ugollm.sessions.scratch`) shared by the copies, the holding session's copy linked to it, the
others from that one with only the session's buffers swapped. The encoder's programs hold no session's buffer and
are shared as they are.

`check` refuses a start where a vision program holds a buffer that is another session's, or neither the holding
session's, nor shared (the model's pattern of shared places, or the vision parts' own), nor the program's own; and
where the image prefill program's kernels touch the caches backed on demand other than as the model's own programs
do (`ugollm.sessions.qwen4.places`: the attention's reads, the cache stores' writes). The rotation reads and writes
whole tiles of the vision parts' `tile` slots (a masked write): `check` refuses a pool that does not back whole
tiles, and the runner checks before each rotation that its session is backed to the end of the last tile it touches
(`ugollm.vision_sessions.runner`).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from ugollm import sessions

VISION = re.compile(r"^session\.vision\.")  # the vision parts' own: the encoder's weights, the calls' inputs
ROTATION = "rotation"  # its tiles are checked at each call, not by its kernels


def _fold(shown: str) -> str:
    return re.sub(r"\[\d+\]", "[N]", shown)


def _own(contexts: Any, index: int) -> set[Any]:
    """The buffers of session `index`'s own tensors."""
    return {u for t in contexts.contexts[index].tensors for u in sessions.buffers(t)}


def check(
    session: Any,
    contexts: Any,
    programs: Mapping[str, Any],
    shared: re.Pattern[str],
    demand: Sequence[str],
    readers: Sequence[str],
    tile: int,
) -> tuple[list[str], list[str]]:
    """The vision programs that hold the session object's current session's buffers, by name, and the problems:
    `shared` matches the places of buffers the model's programs share, `demand` names the places backed on demand
    and `readers` the kernels that may read them (the model's sessions module's `SHARED`, `DEMAND`, `READERS`)."""
    from ugollm.tg import programs as tl_programs

    snapshot = tl_programs._Snapshot.of(session)
    active = contexts.active
    own = _own(contexts, active)
    others: set[Any] = set()
    for i in range(len(contexts.contexts)):
        if i != active:
            others |= _own(contexts, i)
    holding: list[str] = []
    problems: list[str] = []
    for name, program in programs.items():
        if program.captured is None:
            problems.append(f"vision program {name} was not captured while warming up")
            continue
        held = [u for u in program.captured._jit_bufs if u.arg.buffer is not None]
        if any(u in own for u in held):
            holding.append(name)
        for u in held:
            if u in own:
                continue
            if u in others:
                problems.append(f"vision program {name} holds another session's buffer")
            elif u in snapshot.buffers:  # else the program's own (its output, its arena)
                shown = _fold(tl_programs._show(snapshot.buffers[u][0]))
                if not (shared.search(shown) or VISION.search(shown)):
                    problems.append(f"{shown}: in vision program {name}")
    watched: dict[Any, str] = {}
    for k, place in enumerate(contexts.places):
        if place.name in demand:
            for u in sessions.buffers(contexts.contexts[active].tensors[k]):
                watched[u] = _fold(place.shown)
    audited = [(name, programs[name].captured) for name in holding if name != ROTATION]
    try:
        used = sessions.kernels(audited, watched)
    except ValueError as e:
        problems.append(f"the vision programs' kernels could not be read: {e}")
        used = {}
    for (name, kernel, access), _ in sorted(used.items()):
        if not access.startswith(("reads ", "writes ")) or (access.startswith("reads ") and kernel not in readers):
            problems.append(f"vision program {name}: {kernel} {access}, which only {', '.join(readers)} may")
    pool = contexts.pool
    if pool is not None and (pool.step % tile or pool.length % tile):
        problems.append(f"the pool backs {pool.step} positions at a time of {pool.length}: not whole tiles of {tile}")
    return holding, problems


class Copies:
    """A copy of each of `programs` (by name) for every session of `contexts`, linked to its buffers; the programs
    hold the current session's when this is made. `activate(i)` hands each program session i's copy. `free` as for
    `ugollm.sessions.Contexts`: called as each program's first arena is freed."""

    def __init__(self, contexts: Any, programs: Mapping[str, Any], free: Callable[[], None] = lambda: None) -> None:
        self.programs = dict(programs)
        active = contexts.active
        mine = contexts.contexts[active].tensors
        swaps: list[dict[Any, Any]] = []
        for i, context in enumerate(contexts.contexts):
            swap: dict[Any, Any] = {}
            if i != active:
                for a, b in zip(mine, context.tensors, strict=True):
                    ua, ub = sessions.buffers(a), sessions.buffers(b)
                    if len(ua) != len(ub) or any(
                        x.arg.buffer.nbytes != y.arg.buffer.nbytes for x, y in zip(ua, ub, strict=True)
                    ):
                        raise ValueError(f"session {i}'s buffers differ from session {active}'s")
                    swap.update(zip(ua, ub, strict=True))
            swaps.append(swap)
        self.copies: list[dict[str, Any]] = [{} for _ in contexts.contexts]
        self.arena_bytes = 0
        for name, program in self.programs.items():
            arena = sessions.scratch(program.captured)
            self.arena_bytes += sum(int(u.arg.buffer.nbytes) for u in arena.values())
            first = sessions.relink(program.captured, arena)
            program.captured = first  # the first link's arena is freed with it
            free()
            for i, swap in enumerate(swaps):
                if i == active:
                    self.copies[i][name] = first
                else:
                    self.copies[i][name] = sessions.relink(first, {u: swap[u] for u in first._jit_bufs if u in swap})
        self.held = active

    def activate(self, index: int) -> None:
        """Hand each program session `index`'s copy."""
        for name, program in self.programs.items():
            program.captured = self.copies[index][name]
        self.held = index
