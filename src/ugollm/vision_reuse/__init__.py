"""Images with prompt reuse (docs/08-vision.md, step V6): every `ugollm serve MODEL --mmproj FILE` server, one
session or `--sessions N --batch-verify`, on Qwen4-35B-A3B and Qwen3.8-Flash-Next.

A prompt that does not extend what a session holds resumes from a checkpoint, as text does, with the cached keys
rotated to the frame of the images before it (`reuse`), through the runners earlier steps made (`runner`) and their
servers (`serve`).

The package lives outside `ugollm.vision`, whose sources key the saved vision program sets, and leaves V3's to V5's
packages unchanged: it shapes no program, so every saved set loads as it did.
"""
