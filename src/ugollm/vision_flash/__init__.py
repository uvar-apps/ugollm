"""Images on Qwen3.8-Flash-Next (docs/08-vision.md, step V4): `ugollm.vision`'s parts over the session a server
without `--mmproj` runs on Flash-Next.

- `runner`: `FlashVisionRunner`, `ugollm.vision.runner.VisionRunner` over `UpstreamRunner`'s own session and warm-up.
- `serve`: `ugollm serve FLASH-NEXT --mmproj FILE`, the generic path of `ugollm.server.serve` with the vision parts.

The package lives outside `ugollm.vision`, whose sources key the vision program sets (`ugollm.vision.model`): a file
added there would move Qwen4-35B-A3B's vision key, and its next start with `--mmproj` would build its set again. What
these files do shapes no program: the programs are `ugollm.vision`'s, keyed on its sources and on the session's key.
"""
