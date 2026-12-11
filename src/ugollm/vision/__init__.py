"""Images through an mmproj file (docs/08-vision.md): the Qwen3-VL vision encoder of Qwen4-35B-A3B and
Qwen3.8-Flash-Next.

This package lives outside `ugollm.tg` and `ugollm.qwen4`, so nothing here moves the program key of an existing
model (docs/08, section 8). No server imports it yet.

- `mmproj`: reading the file's settings and weights, with numpy; opens no device.
- `grid`: what depends on an image's patch grid only: the merge order, the encoder's 2-D rotary and the
  interpolated position table, computed on the host.
- `encoder`: the encoder in tinygrad.
"""
