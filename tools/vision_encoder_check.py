"""The tinygrad vision encoder (`ugollm.vision.encoder`) against the float64 reference (`tools/vision_reference.py`),
docs/08-vision.md, step V1. Runs on the GPU: through `tools/guard.sh`, with `DEV=KFD+AMD` and a `FLOOR_GIB`.

For each image, three passes:
- **end to end:** the encoder alone; the residual after the embedding and after each kept layer, and the output
  tokens, compared with the reference's;
- **fed:** each kept layer (and the head) run from the reference's own input, so each shows its own rounding only;
- **timed:** whole encodes, the first (which builds the programs, if the image is the first) apart.

`--fused` runs step V7's encoder (`ugollm.vision_speed.encoder`), its attention one kernel per block of queries.

Each comparison gives the relative RMS error over the whole stage (`rel`), the same after a per-row normalisation
(`norm`, which keeps the residual's few very large channels from hiding the rest) and the largest |difference| over
the stage's RMS (`max`).

Images: a PNG of `tests/golden/vision/images` (normalised as the processor does), `NAME@SIDE` for that PNG
repeated up to SIDE x SIDE pixels, or `rainbow-N` (llama-mtmd-debug's raw input). The reference's stages are kept
in `--cache` (float32), since the large ones take minutes on the CPU.

Gates (`GATES`): each comparison's `rel` against its limit, set from the errors measured on both families at 64 to
16,384 tokens with a margin (docs/08-vision.md, section 16). The exit status is 1 when any image misses one.

`--control swap_xy` exchanges the encoder's rotary rows and columns, to show the gates see a mistake.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

TOOLS = Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))
import vision_reference as ref  # noqa: E402  (sets OPENBLAS_NUM_THREADS before numpy loads)

# relative RMS error against the float64 reference: the embedding, any layer's residual and the output tokens end to
# end; one layer, and the head, run from the reference's own input. Each is 3 to 5 times the largest measured on both
# families at 64 to 16,384 tokens (docs/08-vision.md, section 16.2); end to end, 1.5e-2 is also the error of
# llama.cpp's own CPU encoder against float64 (`tools/vision_reference.py mimic`).
GATES = {"embed": 2e-6, "layer": 1.5e-2, "embeddings": 1.5e-2, "fed layer": 1e-3, "fed head": 1e-3}


def gate(e2e: dict[str, dict[str, float]], fed: dict[str, dict[str, float]]) -> list[str]:
    """The comparisons over their gate, or not finite."""
    failed = []
    for part, results in (("end to end", e2e), ("fed", fed)):
        for name, c in results.items():
            if part == "end to end":
                kind = name if name in ("embed", "embeddings") else "layer"
            else:
                kind = "fed head" if name == "head" else "fed layer"
            if not c["finite"] or not c["rel"] <= GATES[kind]:
                failed.append(f"{part} {name}: rel {c['rel']:.2e} over {GATES[kind]:.1e}")
    return failed


def kept_layers(n_patches: int, layers: int) -> list[int]:
    if n_patches <= 4096:
        return list(range(layers))
    return sorted({0, 1, 6, 7, 13, 14, 20, 21, layers - 2, layers - 1})


def load_image(spec: str, s: Any) -> Any:
    import numpy as np
    from vision_capture import read_png

    if spec.startswith("rainbow-"):
        return ref.raw_rainbow(int(spec.split("-", 1)[1]))
    name, _, side = spec.partition("@")
    rgb = read_png(ref.IMAGES / name)
    if side:
        reps = (-(-int(side) // rgb.shape[0]), -(-int(side) // rgb.shape[1]), 1)
        rgb = np.tile(rgb, reps)[: int(side), : int(side)]
    return ref.normalise(rgb, s)


def reference_stages(family: str, spec: str, image: Any, w: Any, keep: list[int], cache: Path | None) -> dict[str, Any]:
    import numpy as np

    path = cache / f"{family}.{spec.replace('/', '_')}.npz" if cache else None
    if path is not None and path.exists():
        with np.load(path) as z:
            return dict(z)
    names = {"inp_pos_emb", "embeddings"} | {f"layer_out-{i}" for i in keep}
    t0 = time.time()
    out = ref.encode(w, image.astype(np.float64), keep=lambda n: n in names)
    print(f"    reference: {time.time() - t0:.1f} s on the CPU")
    stages = {k: v.astype(np.float32) for k, v in out.items()}
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **stages)
    return stages


def compare(a: Any, r: Any) -> dict[str, float]:
    import numpy as np

    a64, r64 = a.astype(np.float64), r.astype(np.float64)

    def rows(x: Any) -> Any:
        return (x - x.mean(-1, keepdims=True)) / (x.std(-1, keepdims=True) + 1e-12)

    def rel(x: Any, y: Any) -> float:
        return float(np.linalg.norm(x - y) / max(np.linalg.norm(y), 1e-30))

    rms = float(np.sqrt(np.mean(r64 * r64)))
    finite = bool(np.isfinite(a64).all())
    return {
        "rel": rel(a64, r64),
        "norm": rel(rows(a64), rows(r64)),
        "max": float(np.abs(a64 - r64).max() / max(rms, 1e-30)),
        "finite": float(finite),
    }


def show(label: str, c: dict[str, float]) -> str:
    bad = "" if c["finite"] else " NOT FINITE"
    return f"{label} rel {c['rel']:.2e} norm {c['norm']:.2e} max {c['max']:.2e}{bad}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("family", choices=sorted(ref.FAMILIES))
    ap.add_argument("--images", default="rainbow-256,shapes_256x256.png,site_1184x608.png")
    ap.add_argument("--cache", type=Path, help="keep the reference's stages here")
    ap.add_argument("--repeats", type=int, default=3, help="timed encodes after the first")
    ap.add_argument("--no-check", action="store_true", help="time only (no reference, no stage passes)")
    ap.add_argument("--beam", action="store_true", help="JITBEAM=2, as the servers set it")
    ap.add_argument("--control", choices=["swap_xy"])
    ap.add_argument("--phases", action="store_true", help="time each program kind apart")
    ap.add_argument("--keys", help="keys per attention step, largest first (comma-separated), instead of the default")
    ap.add_argument("--fused", action="store_true", help="V7's encoder: attention fused (ugollm.vision_speed.encoder)")
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    if args.beam:
        os.environ.setdefault("JITBEAM", "2")

    from ugollm import device

    device.configure(None)
    import numpy as np

    from ugollm.tg import set_polling_wait
    from ugollm.vision import encoder as venc
    from ugollm.vision import mmproj

    set_polling_wait()
    m = mmproj.read(ref.mmproj_path(args.family))
    if args.control == "swap_xy":
        rotary = venc.grid.rotary

        def swapped(order: Any, pw: int, head_dim: int) -> tuple[Any, Any]:
            c, s = rotary(order, pw, head_dim)
            q = head_dim // 4
            return np.concatenate([c[:, q:], c[:, :q]], 1), np.concatenate([s[:, q:], s[:, :q]], 1)

        venc.grid.rotary = swapped  # type: ignore[assignment]
    t0 = time.time()
    if args.keys:
        venc.KEYS = tuple(int(k) for k in args.keys.split(","))
    if args.fused:
        from ugollm.vision_speed import encoder as fused

        enc: Any = fused.Encoder(m)
    else:
        enc = venc.Encoder(m)
    from tinygrad.helpers import GlobalCounters

    reserved = enc.state_bytes(enc.max_patches)
    print(
        f"{m.path}: encoder loaded in {time.time() - t0:.1f} s, {enc.inexact} weights not exact in float16, "
        f"state for {enc.max_patches} patches ({reserved / 2**30:.2f} GiB, "
        f"{'backed per image' if enc.regions else 'allocated'}), tinygrad buffers "
        f"{GlobalCounters.mem_used / 2**30:.2f} GiB; JITBEAM={os.environ.get('JITBEAM', '')!r}"
    )
    w = None if args.no_check else ref.Weights.load(m)
    layers = m.settings.layers
    results: dict[str, Any] = {
        "family": args.family,
        "jitbeam": os.environ.get("JITBEAM", ""),
        "fused": args.fused,
        "max_patches": enc.max_patches,
        "state_reserved": reserved,
        "loaded_bytes": GlobalCounters.mem_used,
        "images": {},
    }
    missed = 0  # images that missed a gate
    for spec in args.images.split(","):
        image = load_image(spec, m.settings)
        n = (image.shape[0] // 16) * (image.shape[1] // 16)
        print(f"{spec}: {image.shape[1]}x{image.shape[0]}, {n} patches, {n // 4} tokens")
        res: dict[str, Any] = {"patches": n}
        if w is not None:
            keep = kept_layers(n, layers)
            R = reference_stages(args.family, spec, image, w, keep, args.cache)
            enc.prepare(image)
            e2e: dict[str, dict[str, float]] = {}
            enc.embed()
            e2e["embed"] = compare(enc.residual(), R["inp_pos_emb"])
            for i in range(layers):
                enc.layer(i)
                if i in keep:
                    e2e[f"layer {i}"] = compare(enc.residual(), R[f"layer_out-{i}"])
            enc.head()
            e2e["embeddings"] = compare(enc.embeddings(), R["embeddings"])
            fed: dict[str, dict[str, float]] = {}
            for i in keep:
                before = "inp_pos_emb" if i == 0 else f"layer_out-{i - 1}"
                if before not in R:
                    continue
                enc.set_residual(R[before])
                enc.layer(i)
                fed[f"layer {i}"] = compare(enc.residual(), R[f"layer_out-{i}"])
            enc.set_residual(R[f"layer_out-{layers - 1}"])
            enc.head()
            fed["head"] = compare(enc.embeddings(), R["embeddings"])
            res |= {"end_to_end": e2e, "fed": fed}
            print("    end to end: " + show("embed", e2e["embed"]))
            for i in (0, 1, layers // 2, layers - 1):
                if f"layer {i}" in e2e:
                    print("        " + show(f"layer {i}", e2e[f"layer {i}"]))
            print("        " + show("embeddings", e2e["embeddings"]))
            worst = max(((k, v) for k, v in fed.items() if k != "head"), key=lambda kv: kv[1]["rel"])
            print("    fed: " + show(f"worst {worst[0]}", worst[1]) + "; " + show("head", fed["head"]))
            failed = gate(e2e, fed)
            res["gate_failed"] = failed
            missed += bool(failed)
            print("    gate: " + ("passed" if not failed else "MISSED: " + "; ".join(failed)))
        times = []
        for _ in range(1 + args.repeats):
            t0 = time.perf_counter()
            out = enc.encode(image)
            times.append(time.perf_counter() - t0)
        if args.phases:  # wall clock per program kind, the device waited for after each kind's calls
            from ugollm.tg import synchronize

            phase: dict[str, float] = {"embed": 0.0, "pre": 0.0, "attend": 0.0, "post": 0.0, "head": 0.0}
            enc.prepare(image)
            synchronize()
            for kind in ["embed"] + ["pre", "attend", "post"] * layers + ["head"]:
                t0 = time.perf_counter()
                if kind == "embed":
                    enc.embed()
                    layer = 0
                elif kind == "head":
                    enc.head()
                elif kind == "attend":
                    enc.attend()
                elif kind == "pre":
                    enc.pre(layer)
                else:
                    enc.post(layer)
                    layer += 1
                synchronize()
                phase[kind] += time.perf_counter() - t0
            res["phases"] = phase
            print("    phases: " + ", ".join(f"{k} {v:.3f} s" for k, v in phase.items()))
        ok = bool(np.isfinite(out).all())
        res |= {"seconds": times, "finite": ok, "out_rms": float(np.sqrt(np.mean(out.astype(np.float64) ** 2)))}
        rest = sorted(times[1:])
        median = rest[len(rest) // 2] if rest else float("nan")
        res |= {"state_bytes": enc.state_bytes(enc.padded), "tinygrad_bytes": GlobalCounters.mem_used}
        print(
            f"    encode: first {times[0]:.3f} s, then median {median:.3f} s of {len(rest)}; output finite {ok}, "
            f"rms {res['out_rms']:.4f}; state {res['state_bytes'] / 2**30:.3f} GiB, tinygrad buffers "
            f"{res['tinygrad_bytes'] / 2**30:.2f} GiB"
        )
        results["images"][spec] = res
    if args.out:
        args.out.write_text(json.dumps(results, indent=1))
        print(f"wrote {args.out}")
    return 1 if missed else 0


if __name__ == "__main__":
    raise SystemExit(main())
