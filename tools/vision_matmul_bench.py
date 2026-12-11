"""Why the vision encoder's programs have static shapes (docs/08-vision.md, section 9.3; `ugollm.vision.encoder`).

One half-precision product with float32 accumulation, the encoder's FFN up projection on a block of 4,096 patches
(4,096 x 1,152 by 1,152 x 4,304), built with JITBEAM=2 as the servers build, in four forms:
- `static`: whole buffers, static shapes;
- `symbolic rows`: the row count a bound variable (128 to 4,096), as a program over a symbolic patch count would be;
- `static at an offset`: 4,096 rows at a symbolic offset into a buffer of 16,384, as the encoder's blocks run;
- `512 at an offset`: the same with 512 rows, the encoder's smaller block.

Each is timed over 20 calls after 3 warm-up calls, the device waited for (polling). Run on the GPU through the
guard: `DEV=KFD+AMD tools/guard.sh LOG -- uv run python tools/vision_matmul_bench.py`.
"""

from __future__ import annotations

import os
import sys
import time

os.environ.setdefault("JITBEAM", "2")


def main() -> int:
    sys.stdout.reconfigure(line_buffering=True)  # type: ignore[union-attr]
    from ugollm import device

    device.configure(None)
    from ugollm.tg import Tensor, TinyJit, UOp, dtypes, set_polling_wait, synchronize

    set_polling_wait()
    R, K, N, SMALL = 4096, 1152, 4304, 512
    x = Tensor.randn(R, K).cast(dtypes.half).contiguous().realize()
    big = Tensor.randn(4 * R, K).cast(dtypes.half).contiguous().realize()
    w = Tensor.randn(N, K).cast(dtypes.half).contiguous().realize()
    out = Tensor.zeros(R, N).contiguous().realize()
    big_out = Tensor.zeros(4 * R, N).contiguous().realize()
    rows = UOp.variable("bench_rows", 128, R)
    at = UOp.variable("bench_at", 0, 3 * R)

    @TinyJit
    def static() -> None:
        out.assign(x.matmul(w.T, dtype=dtypes.float)).realize()

    @TinyJit
    def symbolic(r: UOp) -> None:
        out[:r].assign(x[:r].matmul(w.T, dtype=dtypes.float)).realize()

    @TinyJit
    def offset(lo: UOp) -> None:
        big_out[lo : lo + R].assign(big[lo : lo + R].matmul(w.T, dtype=dtypes.float)).realize()

    @TinyJit
    def small(lo: UOp) -> None:
        big_out[lo : lo + SMALL].assign(big[lo : lo + SMALL].matmul(w.T, dtype=dtypes.float)).realize()

    forms = (
        ("static", static, (), R),
        ("symbolic rows", symbolic, (rows.bind(R),), R),
        ("static at an offset", offset, (at.bind(R),), R),
        ("512 at an offset", small, (at.bind(R),), SMALL),
    )
    for name, fn, args, n in forms:
        for _ in range(3):
            fn(*args)
        synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            fn(*args)
        synchronize()
        dt = (time.perf_counter() - t0) / 20
        print(f"{name}: {dt * 1e3:.2f} ms, {2 * n * K * N / dt / 1e12:.1f} TFLOP/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
