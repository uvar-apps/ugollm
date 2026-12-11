"""Images with sessions (docs/08-vision.md, step V5): `ugollm serve MODEL --mmproj FILE --sessions N --batch-verify`
on Qwen4-35B-A3B and Qwen3.8-Flash-Next.

The server makes the model's runner, its sessions and their batched programs as the production server makes them
without `--mmproj` (`ugollm.sessions.qwen4_verify_serve`, `ugollm.sessions.flash_verify_serve`), and only then adds
the vision parts (`serve`): each session gets its own copy of the vision programs that hold a session's state
(`programs`), a runner with the vision runner's methods over the session's (`runner`), and an engine that counts the
vision encoder's memory before the call that encodes (`engine`).

The package lives outside `ugollm.vision`, whose sources key the saved vision program sets: files there would move
Qwen4-35B-A3B's key, and rebuild its set, for code that shapes no program. The cost is the same as for
`ugollm.vision_flash`: an edit here does not invalidate a saved set.
"""
