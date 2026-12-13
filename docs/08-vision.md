# Vision: images through the mmproj files

Status: plan, 2026-12-10; all twelve decisions of section 13 answered by 2026-12-12. V0 to V4 done on 2026-12-11
(sections 15–19): `ugollm serve --mmproj` takes images on Qwen4-35B-A3B and Qwen3.8-Flash-Next, one session, held to
the state gate as decision 8 restated it. V5 done on 2026-12-12 (section 20): images at the production flags,
`--sessions N --batch-verify`; with `--mmproj` the sessions' positions fall below the native context on Flash-Next
and Qwen4 `UD-Q8_K_XL`, accepted and documented (decision 9). V6 done on 2026-12-12 (section 21): a prompt that
does not extend what a session holds resumes from a checkpoint with images held, its keys turned to the frame; its
gate is V3's reference gate for each variant, which every variant meets, two Flash-Next near ties further from the
cold run than the rest (decision 10). V7 done on 2026-12-12 (section 22): the encoder's attention in one kernel
per block of queries and image calls at the session's fixed lengths; an image request's first token comes 1.6 to
2.0 times sooner than in V6, and Gufo's numbers on the same images are measured (decisions 11 and 12). V8 done on
2026-12-13 (section 23): the README, HANDOFF.md and the website cover images. Without `--mmproj` a server refuses
media parts with a 400 (since V2).
Sections 1–7 are the analysis, 8–9 the design, section 11 the steps (V0–V8), section 13 the decisions, sections
15–23 the results.

Focus: Qwen4-35B-A3B `UD-Q4_K_XL` and `UD-Q8_K_XL`, and Qwen3.8-Flash-Next `UD-Q4_K_XL` (the user, 2026-12-10).
Every step is done when all three files have passed its checks. Flash-Next `UD-IQ4_XS` is out of scope, like the
27B: no vision work, no proofs, not deleted (decision 1, decided 2026-12-10). Positions use the frame shift of
section 9.5 (decision 2), and images become 64 to 16,384 tokens each (decision 3), both decided 2026-12-10.
Images arrive as `data:` URLs only (decision 4), video is out of this phase (decision 5), and the mmproj file
served and tested is `mmproj-BF16.gguf` (decision 6), all decided 2026-12-11. A server without `--mmproj` refuses
images with a 400 instead of dropping them (decision 7, approved 2026-12-11).

Sources:
- the mmproj files' own headers, read on 2026-12-10;
- llama.cpp v1.1.1 in `.ref/v1.1.1`, the reference. The file and line numbers below are from that tree;
- Gufo's documents on branch `gufo-org` (616aafff), read with `git show`. Its Flash-Next and 27B documents
  describe image support; only those were read.

The FLOP and time estimates in section 10 are inferred, not measured. V1 measures them.

## 1. Summary

- **The mmproj files hold a Qwen3-VL vision encoder.** For both models it has 27 layers, width 1,152, 16-pixel
  patches and a 2×2 merger. Only the merger's last projection differs: to 2,048 for Qwen4 and to 2,560 for
  Flash-Next, each model's width. There is no deepstack: the image's embeddings go in at the input only.
- **Today ugollm drops images without saying so.** Both chat templates render an image part as one
  `<|image_pad|>` token, and the model gets that token's embedding instead of the image. Nothing returns an error.
- **The encoder is the easy part.** It is a plain ViT, about 1 TFLOP for a 512×512 image and 5.5 TFLOP for
  1024×1024 (inferred, section 10).
- **The hard part is positions.** An image of `gh × gw` tokens takes `gh·gw` cache slots, but it advances the
  rotary position by only `max(gh, gw)` (M-RoPE). Everything in ugollm indexes the cache and the rotary table with
  the same position, in every program:
  - prefill, decode, verify and MTP;
  - the batched sessions;
  - the indexer's block keys.
- **The proposed design changes no existing program** (section 9.5).
  - After each image, the keys already cached before it are rotated once, by the positions the image saved. From
    then on, text after an image needs exactly the rotary rows it uses today.
  - Image rows get their own rotary rows only during the call that writes them.
  - A server started with `--mmproj` loads the saved program sets it loads today. It builds only the encoder and
    one prefill program that takes embeddings.
  - A text-only request on it runs the same programs as on main.
- **Prompt reuse is keyed on token ids.** Two different images of the same size give the same ids. The design
  gives each image ids of its own for matching (section 9.6), without touching `runner/checkpoints.py`.
- **The switch is `--mmproj PATH`, opt-in.** Without it, nothing a server runs changes, except the one dispatch
  line in `server/serve.py`.

## 2. What the files hold

Read from each file's header on 2026-12-10. The tensors are listed by group; `N` is the layer index, 0–26.

| | Qwen4-35B-A3B | Qwen3.8-Flash-Next |
|---|---|---|
| Files | `mmproj-BF16.gguf` 903 MB, `mmproj-F16.gguf` 899 MB, `mmproj-F32.gguf` 1.79 GB | `mmproj-BF16.gguf` 908 MB, `mmproj-F16.gguf` 904 MB |
| Where | `~/.cache/models/Qwen4-35B-A3B-GGUF/` (next to the quant folders) | `~/.cache/models/Qwen3.8-Flash-Next/` |
| `clip.projector_type` | `qwen3vl_merger` | `qwen3vl_merger` |
| Encoder | 27 layers, width 1,152, 16 heads (72 each), FFN 4,304, GELU | the same |
| Patches | 16 px, spatial merge 2 (one token per 32×32 pixels) | the same |
| Learned position table | 48×48 × 1,152 (`v.position_embd.weight`), interpolated per image | the same |
| `clip.vision.image_size` | 768 (the table's native grid; images take any aligned size) | 768 |
| Normalisation | mean 0.5, std 0.5 on every channel | the same |
| LayerNorm eps | 1e-6 | 1e-6 |
| Deepstack | none (`is_deepstack_layers` all false) | none |
| Merger | `mm.0` 4,608 → 4,608, GELU, `mm.2` 4,608 → **2,048** | `mm.0` 4,608 → 4,608, GELU, `mm.2` 4,608 → **2,560** |
| Size label | 447M | 449M |

Tensors per layer: `ln1`, `ln2` (weight and bias, F32), `attn_qkv` (1,152 → 3,456, BF16, with bias), `attn_out`
(1,152 → 1,152), `ffn_up` (1,152 → 4,304), `ffn_down` (4,304 → 1,152), each with an F32 bias. The rest:
- `v.patch_embd.weight` and `v.patch_embd.weight.1`: two 16×16×3 → 1,152 kernels, one for each frame of a
  two-frame video patch. A still image goes through both, and the results are added;
- `v.patch_embd.bias`;
- `v.post_ln`.

There is no `pre_ln`.

**On the language models' side** (their GGUF headers):
- **Image tokens:** both vocabularies have `<|vision_start|>` 248053, `<|vision_end|>` 248054 and
  `<|image_pad|>` 248056.
- **N-gram embedding:** both set `qwen4exp.ple.image_token_id = 248056`. That is the id the per-layer n-gram
  embedding uses at an image's positions.
- **Rotary layout:** `rope.dimension_sections = [11, 11, 10, 0]` over `rope.dimension_count = 64`. llama.cpp runs
  `qwen4exp` with interleaved M-RoPE (`LLAMA_ROPE_TYPE_IMROPE`, `src/llama-model.cpp:3987`).
- **Attention blocks** (the only blocks that use positions): Qwen4 has 11 (blocks 3, 7, …, 39 and 40),
  Flash-Next 12 (3, 7, …, 47). Both also have the MTP block's attention. The DeltaNet blocks have no positions.

## 3. The reference: how llama.cpp runs these models with an image

**Preprocessing** (`tools/mtmd/mtmd-image.cpp`, `mtmd-model.cpp:656–680`):
- **Target size:** each side is rounded to a multiple of 32, with Python's rounding, keeping the aspect ratio.
- **Token bounds:** the size is then scaled into a token range. llama.cpp's default is 8 to 4,096 tokens per
  image (`set_limit_image_tokens(8, 4096)`, `mtmd-model.cpp:672`), set by `--image-min-tokens` and
  `--image-max-tokens`, which llama-server passes on (`tools/server/server-context.cpp:1287`). An mmproj file can
  carry its own limits (`clip.vision.image_min_pixels`, `image_max_pixels`); these files carry none. The model's
  own processor, as Gufo documents it, allows 64 to 16,384. ugollm uses 64 to 16,384 (decision 3).
- **Resize:** bicubic, a port of Pillow's resampling (`mtmd-image.cpp:201`), with no padding.
- **Normalisation:** to `(x/255 − 0.5)/0.5`.

**Encoder** (`tools/mtmd/models/qwen3vl.cpp`):
1. **Patch embedding:** both patch kernels run on the same image and are added, plus the patch bias.
2. **Merge order:** patches are reordered so that each 2×2 merge group is contiguous: merge row, merge column,
   then the patch's row and column inside the group.
3. **Position table:** the learned table is bilinearly interpolated to the patch grid (align corners), reordered
   the same way, and added.
4. **Layers, 27 times:** LayerNorm, QKV, 2-D rotary, full non-causal attention over all patches, output
   projection, residual. Then LayerNorm, up projection, GELU (tanh form, `FFN_GELU`), down projection, residual.
5. **Output:** the post LayerNorm, then groups of 4 patches concatenated (4,608) and passed through the merger:
   `mm.0`, GELU, `mm.2`.

**The encoder's 2-D rotary** (`GGML_ROPE_TYPE_VISION`; `ggml/src/ggml-cpu/ops.cpp:6351`, positions at
`mtmd-subcontext.cpp:1154`):
- Each patch has positions (y, x, y, x), and the pairs are (i, i+36) over the 72-dim head.
- Pairs 0–17 rotate by y·10000^(−2i/36), pairs 18–35 by x·10000^(−2(i−18)/36). The frequency restarts at each
  section.

**Into the language model** (`mtmd.cpp:5106`, `mtmd-helper.cpp:125–190`):
- **Wrap tokens:** the image goes in as `<|vision_start|>`, its embeddings, `<|vision_end|>`. mtmd adds the two
  wrap tokens around the media marker itself.
- **Image positions:** the t component is s for every image token, h is s + row and w is s + column, where s is
  the position after `<|vision_start|>`. The next text token is at s + max(gh, gw).
- **Text positions:** text tokens get (p, p, p, 0) (`src/llama-batch.cpp:205`).
- **Interleaved M-RoPE** (`ops.cpp:6387`): pair i of the 32 takes its angle from t when i mod 3 = 0, from h when
  i mod 3 = 1, and from w when i mod 3 = 2 (w only for i < 30). The frequency is 10^7^(−2i/64) and runs on without
  restarting, and the pairs are (i, i+32) within the 64 rotated dims. With equal components this is the ordinary
  rotary that ugollm runs today.
- **Embedding input:** an embedding batch replaces the token lookup. The wide residual starts as copies of it, as
  for tokens (`src/models/qwen4exp.cpp:485`).
- **N-gram embedding:** it uses id 248056 at image positions (`src/llama-kv-cache.cpp:1204`). These are the ids
  already in the prompt there.
- **Attention mask:** image tokens are masked among themselves by (row, column) order (`is_2d_gt`), which is
  sequence order. Qwen-VL images are decoded causally (`mtmd_decode_use_non_causal` is false for them).
- **Indexer blocks:** these go by sequence order, whatever the positions (`indexer_kpool_by_order = true`,
  `qwen4exp.cpp:82`; `llama-memory-hybrid-idx.cpp:447`). A block's pooled key is rotated to the M-RoPE position
  of its first member (`qwen4exp.cpp:862`).
- **MTP:** the MTP graph takes the batch's embeddings when the batch has no token ids (`qwen4exp.cpp:615`).
  Whether llama-server passes image batches to the drafter was not checked. Gufo's predictor instead "embeds
  shifted text IDs; visual information comes from target hidden states and mRoPE".

## 4. What ugollm does today

- **Images are dropped silently.** `qwen4/chat.py:354` renders an `image_url` part as
  `<|vision_start|><|image_pad|><|vision_end|>`. Flash-Next's own Jinja template does the same, and refuses images
  in a system message. One placeholder token stands for the image.
- **One position for cache and rotary.** Every attention call site indexes the cache and `block.freqs_cis` with
  the same start position:
  - tinygrad's `TransformerBlock`;
  - `qwen4/tg/kernels/qsa.py:360` and its block keys at :372;
  - `sessions/qwen4_batch.py:165`, `qwen4_verify.py:299`, `flash_batch.py:167` and `flash_verify.py:300`.
- **The rotary table is a realised device buffer** that the saved programs find among the session's objects
  (`qwen4/tg/session.py:276`). It is 269 MB at Qwen4's 1,048,576 positions. The programs read it at run time, so
  rows written into it change what they compute.
- **Keys are cached after rotation:** the attention caches are half, the indexer's block keys float32
  (`tg/kernels/qsa.py:1092`). An indexer block's key is recomputed, from unrotated raw keys and the table row of
  its first member, by every call whose positions fall in that block (`update_block_keys`).
- **Image tokens can only arrive in prefill calls.** Verify cycles also hold several new positions, but only
  drafted text. The sessions engine runs one session's prefill call at a time and never mixes it with other
  sessions' rows (`sessions/engine.py`, docstring).
- **Prompt reuse compares token ids:** `runner.checkpoints.common_prefix`, and the sessions engine's `_choose`.
- **The production configuration** (the user's llama-swap, docs/07): `--sessions 8 --batch-verify` on Qwen4,
  `--sessions 4 --batch-verify` on Flash-Next `UD-Q4_K_XL`. So vision has to work with sessions, not only alone.

## 5. How Gufo does it (its documents)

- **The sidecar:** `mmproj-BF16.gguf` is found next to the model or given with `--mmproj`. Its weights are
  uploaded before the server reports ready.
- **Image limits:** `detail: low` fits the image in 512×512 and up to 256 tokens. Otherwise 64 to 16,384 tokens.
- **Image state** takes part in prefill, decode, verification, multi-turn reuse and the disk cache's identity.
  Changing or moving an earlier image invalidates later checkpoints. A new image gets a checkpoint before the
  assistant framing.
- **Pixel cache:** decoded and resized pixels are reused, under a 128 MiB budget per model.
- **The MTP predictor** gets the shifted token ids at image positions, not the image embeddings.
- **Accuracy:** Gufo's BF16 encoder is 6.47% (relative L2) from Transformers' BF16 on a 1024×1024 texture, above
  its own 5% limit. Each is about 8% from FP32. llama.cpp was not compared. So an encoder in BF16 arithmetic cannot
  be held to tight tolerances; the tolerances here are set by measurement (section 7).

No image timing was found in its documents.

## 6. The design problem: positions

For an image of gh × gw tokens starting after cache slot s − 1:
- **cache slots:** the image takes s … s + n − 1, with n = gh·gw;
- **rotary positions:** its tokens have t = s, h = s + row, w = s + column;
- **the text after it:** it continues at slot s + n but at position s + m, with m = max(gh, gw).

So after an image, a text token's position is its slot minus D = n − m, for the rest of the sequence. A
1024×1024 image is 32×32 tokens: n = 1,024, m = 32, D = 992.

**Moving the cache slots cannot fix it.** For text before and after the image to have position = slot, the image's
n tokens would have to fit in the m slots between them. Gaps make slots larger, not smaller.

**Two ways remain:**
- **(a) A rotary position apart from the slot, everywhere.** This is llama.cpp's way. Every call site in section 4
  takes a second position, or an offset per row:
  - prefill, decode, verify and MTP;
  - the batched decode and verify of both models;
  - the indexer's block keys.

  Each is a copy (rule 3). Each of the three files then needs whole new program sets, a vision set per mode, at 13
  to 21 minutes of build each. A text-only request on such a server runs other programs than main's, so the replay
  proof could legitimately differ.
- **(b) Shift the frame instead (proposed, section 9.5).** Attention depends only on position differences. So
  when an image arrives, rotate the keys already cached before it forward by D. Then the image and everything after
  it can use positions equal to their slots, with the existing table and programs.

  Only the call that writes the image needs rows other than the table's. That call is a prefill call of one
  session, which runs alone.

## 7. Exactness and tolerances

- **The reference for the encoder:** a numpy float64 implementation from the GGUF (`tools/vision_reference.py`),
  written from section 3 and independent of ugollm's tinygrad code. llama.cpp's stage dumps (`llama-mtmd-debug`,
  built in `.ref`) check the reference itself, stage by stage, on one image.
- **The reference for the language model with images:** llama-server, CPU-only, with `--mmproj`. It gives top-k
  log-probabilities through `/completion` with `{"prompt_string": …, "multimodal_data": [base64]}`, with the
  marker `<__media__>`, and `n_probs`. This is the same comparison as today's golden records (`ugollm.oracle`).
  Test images are PNGs already at a 32-aligned size, so that no resize happens on either side. Resize is checked
  apart, on unaligned images.
- **Tolerances are set from measurements, stage by stage, not assumed.** Each stage's error is measured against
  float64, then the gate is set from it:
  - patch embedding;
  - each layer's output;
  - post LayerNorm;
  - merger;
  - the language model's first-token log-probabilities and greedy continuations.

  Gufo's BF16 encoder was 6–8% off FP32 (section 5). ugollm's encoder computes in float16 with float32
  accumulation and residual (section 9.3), which should be closer, but that is to be measured.
- **The frame shift adds a half-precision rounding** to every key it rotates, each time it rotates it. Every
  later image rotates all earlier keys again, and every cut rotates them back. So a conversation with many images
  rounds its earliest keys many times. V0 measures the effect after 1, 8 and 64 rotations (there and back) against
  an unshifted run and the run-to-run spread. If it grows with the count, the measurement goes to the maintainer
  with option (a) as the alternative (decision 2).
- **Images larger than one prefill call.** Both models prefill in calls of 2,048 tokens (`ARCH_CHUNK` in
  `server/serve.py`), so any image above 2,048 tokens spans several calls, each with its own frame rows. A
  resume-versus-cold check alone cannot catch a wrong frame there, since both runs would share the error. So:
  - V0 captures one reference image of 4,096 tokens (2048×2048), which spans three calls, and V3 and V4 are gated
    on it;
  - llama-server's peak memory for it is measured, with a `FLOOR_GIB` guard, first on Qwen4 `UD-Q4_K_XL`. On
    Flash-Next (104 GiB of weights on the CPU) the largest size that fits is taken, at least one above 2,048
    tokens. If none fits, that is reported, and Flash-Next's multi-call check rests on Qwen4's reference plus its
    own resume-versus-cold check;
  - sizes above the largest reference, up to 16,384 tokens, are gated on the encoder's agreement with the float64
    reference at that size (run in tiles; inferred 10 to 30 minutes on the CPU), and on the multi-call path the
    referenced image has already checked. They run the same code over more calls.
- **The reference's image size is checked, not assumed.** llama-server would cap `--image-max-tokens` to its
  batch only for a non-causal or mixed-batch model (`tools/server/server-context.cpp:1411–1426`). Qwen3-VL on these models is
  neither (`mtmd.cpp:4683`). V0 still asserts that every reference's image token count equals the expected grid,
  and that its log has no "cap image_max_tokens" line.

## 8. Layout, switch and what stays untouched

- **The switch:** `ugollm serve MODEL --mmproj PATH`, opt-in, never auto-discovered. Auto-discovery would change
  what an existing server loads and builds (rule 3). The file served and tested is each model's
  `mmproj-BF16.gguf` (decision 6). The F16 and F32 files load too, but the references and gates are measured on
  BF16 only.
- **New code** lives in a new package `src/ugollm/vision`, outside `src/ugollm/tg` and `src/ugollm/qwen4`, so no
  existing program key moves (rule 4). Its own program directory is `<base>/vision`, keyed by its own sources plus
  the base key, as the batched sets in `verify/` are. `KEPT = 4` then never evicts a text set. V4's Flash-Next files
  are in a package of their own, `ugollm.vision_flash`, so that Qwen4's vision key does not move either (19.1).
- **The model sessions are subclassed, not edited.** The prefill program that takes embeddings is a separate
  method that only the vision set captures. A first start that has to build the base sets builds them from the
  base methods, unchanged.
- **Templates are wrapped, not edited.** Both templates already emit exactly one `<|image_pad|>` per image part.
  The vision layer expands each one to the image's n tokens after rendering, pairing them in order with the images
  it took from the messages. Editing `qwen4/chat.py` would move Qwen4's key.
- **One dispatch** in `server/serve.py`, plus the `--mmproj` argument: if `--mmproj` is given, hand over to
  `ugollm.vision`. As for `--sessions`, the dispatch imports the package only when the flag is given, because
  imports can create tinygrad `ContextVar`s, which the key hashes.
- **A 400 for media without `--mmproj`** (decision 7). The chat endpoint in `server/app.py` refuses image, video
  and audio parts before it renders the messages, unless the vision layer has installed its handler. The error says
  the server was started without `--mmproj`. `/v1/chat/completions` is the only endpoint that takes content parts.
  - Besides the dispatch, this is the one change to code every model runs. `app.py` is not hashed, so no program
    key moves.
  - It is a commit of its own in V2, proven by the replay on the three files. Text requests take the same path as
    before.
- **The proof at each step** (section 3.3 of HANDOFF.md):
  - without `--mmproj`, each of the three files replays main's request lines IDENTICALLY, loads main's saved sets
    and passes its goldens;
  - with `--mmproj`, a text-only agent replay is IDENTICAL to main's.

**Footprint by step**: the files touched, the program keys they move, and which existing models run them.

| Step | Existing files touched | Program keys moved | Models running them |
|---|---|---|---|
| V0 | none (tools, `.ref` build) | none | — |
| V1–V2 | none (`src/ugollm/vision`, tools, tests); V2 adds Pillow to `pyproject.toml` and `uv.lock` | none (the vision set's own key) | — |
| V2, decision 7 | `server/app.py`: media parts refused without a handler | none (`app.py` is not hashed) | all, so the replay proof on the three files |
| V3–V6 | `server/serve.py`: the argument and one dispatch | none (`serve.py` is not hashed) | all, so the replay proof on the three files |
| V7 | `server/serve.py`: the dispatch to `ugollm.vision_speed` | none (`serve.py` is not hashed) | all, so the replay proof on the three files |
| V8 | README, HANDOFF.md, site | none | — |

## 9. Design

### 9.1 Request path

1. **Messages:** an OpenAI chat request carries `image_url` parts, given as `data:` URLs (decision 4: the server
   never fetches a remote URL).
   The vision layer takes the images out in order, decodes them (Pillow, PNG and JPEG) and preprocesses them.
2. **Render:** the model's template renders the messages as today. Each image part becomes one `<|image_pad|>`.
3. **Expand:** each `<|image_pad|>` becomes n tokens. The engine sees them as identity ids (section 9.6). The
   session gets id 248056 at those positions.
4. **Encode:** images are encoded at admission, before their first prefill call, then kept for the request.
5. **Prefill:** a call that contains image tokens runs the embedding prefill program under the frame shift
   (section 9.5). The other calls run the existing programs.
6. **Decode, verify, drafting and batching:** unchanged.

### 9.2 Preprocessing

- **Size:** llama.cpp's `calc_size_preserved_ratio` with rounding half to even, factor 32, and the token bounds of
  decision 3: 64 to 16,384 tokens per image, so up to about 4096×4096 pixels at full detail.
- **Resize:** Pillow's bicubic, which llama.cpp's resize ports (`mtmd-image.cpp:201`). V2 found the pixels
  bit-identical on unaligned images; PNG decoding agrees too, JPEG decoding differs by a few levels (17.1).
- **Patches:** cut into 16×16×3 patches in the merge order of section 3, as a float array of (patches, 768).
- **Host-side tables:**
  - each patch's 2-D rotary rows, (patches, 72);
  - the bilinear interpolation of the 48×48 position table, (patches, 1,152);
  - the M-RoPE positions of each image token.

  All depend only on the grid, and are cached by grid. V1 built the first two (`ugollm.vision.grid`), and V2
  measured them as most of the host's time per image (17.5). The M-RoPE positions and the cache come with V3.

### 9.3 The encoder in tinygrad

As built in V1 (`ugollm.vision`, section 16 for the measurements):

- **Weights:** read by `ugollm.vision.mmproj`, its own reader of the GGUF header (the shared `weights/gguf.py` does
  not give the data's start and stays untouched). It takes BF16 (type 30) and the 4-D patch kernels.
  - The two patch kernels are summed once at load, for still images. They stay float32.
  - The product weights (QKV, output, up, down and the merger's two) are converted to float16. A few tiny values are
    not exact (0.04%) and none overflows. LayerNorm weights and biases stay float32.
- **Arithmetic:** float16 inputs to the matrix products with float32 accumulation. Residual stream, LayerNorm,
  rotary, softmax and GELU in float32. The attention weights are rounded to float16 for their product with V.
- **Shapes:** static shapes at symbolic offsets, not a symbolic patch count.
  - With `JITBEAM=2`, a half-precision product of 4,096 rows ran at 24 TFLOP/s with a static row count and at 3 with
    a symbolic one. A symbolic size also makes tinygrad hold a program's intermediates at the variable's largest
    value.
  - An image's patches are padded to a multiple of 512 and covered by blocks of 4,096 and 512 patches, largest
    first. Padded keys are masked out and padded rows dropped.
  - One program per block size and kind: the embedding; LayerNorm, QKV and rotary; the output projection and the
    FFN; the post LayerNorm and the merger. A layer's weights are the programs' arguments, so the same programs run
    all 27 layers.
- **Attention:** full and non-causal, with head 72, 16 heads and no grouping.
  - The largest image, 16,384 tokens, has 65,536 patches. Its score matrix would hold 16 × 65,536² values per
    layer (275 GB in float32). So it is never materialised whole.
  - Query tiles of 512 run over key blocks of 512 with an online softmax: the running maximum, sum and weighted
    values in float32. One step's scores take 16 MiB.
  - 512-key steps ran 2.3× faster than 4,096-key steps and 1.5× faster than 1,024. tinygrad writes the scores out
    between its kernels; that 16 MiB of them stay in the GPU's cache is inferred, not measured.
  - It reaches about 5 TFLOP/s. That calls for V7's flash-style kernel (section 16.4).
- **Memory** is sized by the image (rule 8: no artificial limit).
  - The state between programs is held in regions (`ugollm.sessions.regions`, imported unchanged): the inputs, the
    residual, Q, K, V, attention's output and the output. That is address space reserved for the largest image,
    1.44 GiB.
  - Memory is backed for the image's patches before the first program and freed after the encode.
  - An image whose state does not fit gets an error that says so.
  - The weights, the rotary tables and the programs' own buffers stay allocated.

### 9.4 Image rows into the language model

- **One new prefill program per model,** a variable-length call like today's symbolic prefill. It takes the token
  ids as now, plus an embedding buffer (rows, width) and a row mask:
  `x = where(mask, image_rows, lookup(tokens))`.
  - Everything after the lookup is today's graph: the wide residual, blocks, MTP and head.
  - Text rows go through the same arithmetic as in the base program. Whether they are bit-identical across the two
    programs is measured, not assumed.
- **Embedding and n-gram ids:** the session's ids at image positions are 248056, so the n-gram embedding sees
  llama.cpp's ids.
- **MTP:** it gets those ids too, Gufo's choice, so the MTP block runs its existing code. That affects only how
  many drafts are accepted, never the output.
- **DFlash2:** Flash-Next's drafter has its own rotary positions and KV ring. `--mmproj` refuses `--draft-model`
  in this phase.

### 9.5 Positions: the frame shift

Keep text at position = slot, always. When an image arrives at slot s, with D = n − m:

1. **Rotate the past.** Rotate the session's keys cached before the call starts forward by D.
   - This is the ordinary rotary by D, even where an earlier image is among those keys: adding D to every
     component adds D·θ to every pair's angle, whatever the components were.
   - **With YaRN the table's rows carry its concentration scale** as well as the angle, so a key rotated with them
     holds that scale once. The rotation must not apply it a second time: it takes each key back with its old row
     and rotates it with its new one, dividing the old scale out (`tl_yarn.rerotated(x, old, new)`, already used
     by `tl_yarn.Rotation` when a dynamic session changes its factor). A plain rotary with the rows of D would
     scale every rotated key once more.
   - It covers every attention block's K cache (the 64 rotated dims; the cache is half), the MTP block's K cache,
     and the indexer's block keys (float32) for blocks that end before the call.
   - The indexer's raw keys are stored unrotated and need nothing.
   - **Bounded by the session's slots.** It runs over the session's cached slots only, never over a whole tensor.
     With `--sessions` the caches are backed on demand, and a kernel that touches an unbacked position faults the
     GPU that drives the display (`sessions/regions.py`, header).
2. **The image call's rows.** In the new frame the image's tokens have t = s + D, h = s + D + row and
   w = s + D + column. Their table rows are gathered column by column from the table's own rows (bit-exact values,
   with YaRN when on). The call's text rows before the image take the rows of slot + D.
3. **Overwrite only for that call.**
   - The rows for the call's slots, plus the up-to-3 rows before it that share its first indexer block, are written
     into the table before the call.
   - The original rows are saved and written back after it.
   - Both writes are device copies on the call's queue, so they are ordered with it.
   - Other sessions never run during the call (section 4), so they never see these rows.
4. **End the image call on an indexer block boundary** (a multiple of 4 slots): it takes the up-to-3 text tokens
   after the image (`<|vision_end|>` and what follows). No later call then recomputes a block whose first member
   is an image token from a plain row. The chat format always gives more than 3 tokens after an image. A raw prompt
   that ends sooner is refused.
5. **Then everything is as today.** The text after the image sits at position = slot, in the existing table.
   Decode, verify, MTP, batched cycles and later text prefill all run the existing programs.

**Bookkeeping per session:** a list of the images in its state, each with its first slot s, grid, D and identity.
The current frame of every cached slot follows from it:
- a text slot p sits at position p + the sum of the D's of the listed images that start after p;
- image k's tokens sit at t = s_k + D_k + the sum of the D's of the listed images after it, with h and w offset by
  row and column.

The rules:
- **Each image is rotated for once,** when it joins the list: the first call that writes its first token at that
  slot. A call that holds tokens of an image already on the list never rotates. That covers an image larger than
  one call, a turn that resumes from a checkpoint inside the image or in the 3 tokens after it, and a stretch the
  runner runs again. Its rows are rebuilt from the list.
- **Every call writes table rows from the list wherever a slot's frame row differs from the table's row:** image
  tokens, and text before a listed image. This applies to the call's own slots and to the earlier slots of the
  indexer block it starts in, since the call recomputes that block's key. A call over text after the last listed
  image writes nothing, so decode and plain prefill are untouched. A stretch the runner runs again before a listed
  image, or a block that straddles an image's start, gets its rows this way.
- **When a prompt reuses the state only up to slot L** (prompt reuse, a restored checkpoint, a session taken over):
  - the images whose first slot is at L or beyond leave the list;
  - the keys at 0 … L−1 are rotated back by the sum of their D's.

  An image that starts before L stays: the reused prefix holds its identity ids, so the new prompt has the same
  image there.
- **A session's state forgotten** clears its list.

The checkpoints sit on a 256-slot grid, and one is taken just before each prompt's last prefill call
(`tg/upstream.py`, `checkpoint_row` and `prefill_call`; `runner/checkpoints.py`, `plan`). For a 1,024-token image,
a turn that re-sends it will often resume inside it. V6's gate covers that case.

**Cost:** one pass over the session's cached K before each image, on 64 of the 256 dims of 11 or 12 blocks plus
MTP. At 100,000 cached tokens that is about 0.6 GB read and written (inferred: about 3 ms at 200 GB/s).

**Checked in V0, before anything else is built,** with text only (results in section 15.1):
- **Run A:** a prompt run as today.
- **Run B:** the same prompt, with its first part prefilled at shifted rows (table rows of slot + D, written
  before those calls and restored after). Then those keys are rotated back by −D, and the rest runs as today.
- **What B tests:** its continuation's log-probabilities must equal A's within the half-precision rounding the
  rotation adds. If any rotated state were missed (a cache, the block keys, MTP), B would differ beyond that.
- **Repeated rounds:** B is also run with 1, 8 and 64 rotations there and back before the continuation
  (section 7).

  V0 runs it on Qwen4 and Flash-Next, alone and as production runs: `--sessions 2 --batch-verify`, with the other
  session decoding between B's shifted calls. That session's request lines must equal those of the same run
  without B's shifts. The split falls at a slot that is not a multiple of 4.

### 9.6 Prompt reuse, identity and caching

- **Identity ids for matching.** The engine and `common_prefix` see one id per image, repeated for its n tokens:
  2^24 plus a serial from a registry of images by content hash (built in V2 as `ugollm.vision.request`, 17.2;
  the plan had the vocabulary size as the base).
  - So two different images never match, and the same image in the next turn does.
  - The vision runner turns the ids back into 248056 for the session, and finds the image (its embeddings and
    grid) in the registry.
  - No shared engine file changes.
  - Section 17.3 lists every place prompt ids reach (V2). Those that read the vocabulary are all below the
    runner's calls into the session, where the mapping to 248056 is mandatory. Identity ids reach the engine with
    V3's first image request.
- **Prefill slices.** The engine hands prompts out in slices (`prefill_slice`). The vision runner splits them at
  image boundaries and at the block rule of 9.5. If the runner's contract cannot take fewer tokens than it was
  handed, that is resolved in V5 (section 14).
- **Embedding cache.** Re-sending the same image after its state was lost re-encodes it in the first version. A
  cache of embeddings by content hash comes in V7, once the cost of an encode is measured.

### 9.7 API and templates

- **Image parts:** `image_url` in user messages, as `data:image/png` or `data:image/jpeg` URLs only (decision 4).
  The server makes no outgoing requests.
- **Several images per message and per conversation** are in scope. Video is not (decision 5): a video or audio
  part gets a 400 that says the server takes still images only.
- **`add_vision_id`** ("Picture 1:") is passed through to Flash-Next's template, which supports it. Qwen4's
  encoder has no such option, and none is added.
- **Errors:** each of these returns a 400 that says what is wrong:
  - an image that cannot be decoded;
  - an `image_url` that is not a `data:` URL, an `http(s)` link included;
  - an image in a system message (Flash-Next's template refuses it; Qwen4's is made to match). As built in V2,
    images are taken from user messages only, so an image in a system, assistant or tool message is a 400;
  - an image whose sides differ by more than 200 times (17.1);
  - a count of placeholders that does not match the images;
  - an image whose scratch does not fit.

### 9.8 Program sets, build time, disk

- **Text sets:** the vision server loads the existing saved sets as they are (base and `verify/`). No rebuild.
- **The vision set,** per model file, holds:
  - the encoder programs, shared by the three files apart from the merger's last projection, so one set per model;
  - the embedding prefill program;
  - the table-copy and rotation programs.
- **Build minutes and disk,** measured in V3 (18.5): Qwen4's vision set builds in 104 to 126 s and takes 3.3 to
  3.5 MB per file, and loads in 7 s. For comparison, a whole Qwen4 set takes 13 to 21 minutes, and
  `programs-qwen4` with both quants and `verify/` holds 149 MB. The encoder's programs alone took 4.2 to 4.9 minutes
  with an empty kernel cache (section 10). Flash-Next's, measured in V4 (19.5): 140 s and 3.8 MB, loaded in 12 s.
- **The vision set's key** must cover `ugollm/vision`: the program store's key hashes `ugollm/tg` only, and Qwen4's
  adds `ugollm/qwen4`.
- **First starts with `--mmproj`** add the encoder's weights (0.9 GB) and its scratch to memory (1.2 GiB with its
  programs' buffers, plus 0.11 to 1.47 GiB of state while an image encodes: section 10). They run under the
  guard with `FLOOR_GIB` (rule 2), Flash-Next `UD-Q4_K_XL` at 4 sessions first, since its margin is the smallest.

## 10. Encode times and memory (measured in V1, 2026-12-11)

Measured with `tools/vision_encoder_check.py --beam --phases` on both families, through the guard (section 16).
Programs built with `JITBEAM=2` as the servers build, from the kernel searches in tinygrad's shared cache
(`~/.cache/tinygrad/cache.db`, which these runs added to; see the build bullet for a fresh search). The encode is
the median of 3 replays after the build (1 at
16,384 tokens), waited for by polling. Attention is its share of the same encode, timed apart. State is the memory
backed for the image (9.3).

| Image | Tokens | Patches (padded) | Encode, Qwen4 | Encode, Flash-Next | Attention | State |
|---|---:|---:|---:|---:|---:|---:|
| 256×256 | 64 | 256 (512) | 0.046 s | 0.046 s | 0.010 s | 0.11 GiB |
| 512×512 | 256 | 1,024 | 0.101 s | 0.101 s | 0.031 s | 0.11 GiB |
| 1184×608 | 703 | 2,812 (3,072) | 0.427 s | 0.431 s | 0.24 s | 0.12 GiB |
| 1024×1024 | 1,024 | 4,096 | 0.622 s | 0.626 s | 0.42 s | 0.13 GiB |
| 2048×2048 | 4,096 | 16,384 | 7.65 s | 7.66 s | 6.8 s | 0.36 GiB |
| 4096×4096 | 16,384 | 65,536 | 109.1 s | 108.8 s | 105.6 s | 1.44 to 1.47 GiB |

- **The matrix products ran at about 20 TFLOP/s,** as estimated.
  - Per patch they are about 840 MFLOP: 27 layers of 30.4 MFLOP (QKV, output, up, down), the patch embedding and a
    quarter of the merger.
  - At 1,024 tokens, 3.4 TFLOP took 0.16 s. At 16,384 tokens, 55 TFLOP took 2.7 s.
- **Attention ran at about 5 TFLOP/s,** a quarter of the estimate's rate.
  - It adds 124,416·N² FLOP for N patches: 2.1 TFLOP took 0.42 s and 534 TFLOP took 105.6 s.
  - It is 67% of the encode at 1,024 tokens, 89% at 4,096 and 97% at 16,384.
  - The estimate was 0.3 s for 1,024 tokens, 2.4 s for 4,096 and 30 s for 16,384. The measured times are 0.62 s,
    7.65 s and 109 s.
  - V7's fused kernel is the remedy (16.4).
- **Memory beside the state:**
  - weights and fixed buffers: 0.91 GiB at load, by tinygrad's count;
  - the programs' own buffers bring that to 0.95 to 1.08 GiB with the 512-patch programs and 1.1 to 1.23 GiB with
    the 4,096-patch ones as well, whatever the image.
  - System-wide, GPU-only runs went down 3.7 GiB (16,384 patches) to 6.3 GiB (the largest image) from their start.
    That includes tinygrad's compile workers and the host's copies of the image's tables.
- **Build:** with an empty kernel cache (a scratch `CACHEDB`), the programs took about 4.9 minutes for Qwen4 and
  4.2 for Flash-Next. That is the first two encodes of a 703-token and a 1,024-token image, less their steady time.
  - Those builds' programs then ran 11 to 33% slower than the table's. Only attention moved: 0.60 s against 0.42
    at 1,024 tokens on Qwen4 and 0.51 against 0.42 on Flash-Next, and 9.4 s against 6.8 s at 4,096 tokens on Qwen4.
    Products and the rest were unchanged.
  - Re-timed in a new process from the same kernel cache, without searching again, attention stayed as slow. So the
    fresh search picked slower attention kernels; the machine's state after a build was not the cause.
  - A first start's own search may therefore give encodes up to a third slower than the table's: 0.73 to 0.81 s
    at 1,024 tokens and 10.2 s at 4,096 on Qwen4. V7's kernel replaces these.
  - The vision set is not saved between starts yet; it is built at each start until V3 (9.8).
- **The language model's prefill of the image tokens comes on top** (inferred, V3 and V4 measure it). It runs at
  today's rates. The README's agent
  replay (2026-12-10, each step's new part of 1.3k to 4.8k tokens) gives Qwen4 `UD-Q4_K_XL` 2,135 tok/s,
  `UD-Q8_K_XL` 1,900 and Flash-Next `UD-Q4_K_XL` 1,122. So 1,024 image tokens take about 0.5 s on Qwen4 and 0.9 s
  on Flash-Next. The largest image, 16,384 tokens, would take about 8 s on Qwen4 `UD-Q4_K_XL` and 15 s on
  Flash-Next at those rates, on top of its encoding.

## 11. Plan

| Step | Work | Done when |
|---|---|---|
| V0. Reference and probes (done, section 15) | No serving code. (1) **Reference capture:** llama-server (CPU) with `--mmproj`, `--image-min-tokens 64` and `--image-max-tokens 16384` on each of the three files. Top-8 log-probabilities and a 16-token greedy continuation, for 7 image prompts: synthetic aligned PNGs at 64, 256, 1,024 and 4,096 tokens (the last spans three prefill calls; section 7 says how its size is chosen on Flash-Next), one 4:3 image, one aligned crop of a real screenshot, and one prompt with two images. Each reference's image token count is asserted against the expected grid. CPU time per image recorded. Stored as golden records under `tests/golden/vision/`. (2) **Encoder stages:** build `llama-mtmd-debug` in a separate build directory of `.ref` (the reference `llama-server` build is not reconfigured) and dump one image's stages. (3) **The frame-shift probe** of 9.5 (runs A and B, and 1, 8 and 64 rounds), on Qwen4 `UD-Q4_K_XL` and Flash-Next `UD-Q4_K_XL`, alone and with `--sessions 2 --batch-verify` and a second session decoding between B's shifted calls. (4) Confirm on Flash-Next that its table is a buffer the loaded programs read, as on Qwen4. (5) Read the original model's preprocessor configuration to confirm the bounds of decision 3 (64 to 16,384); a difference goes to the maintainer. | References stored for the three files. The probe's B equals A within a gate set from A's run-to-run spread, on both models, alone and in sessions, and the second session's request lines are unchanged. The rounding after 64 rounds is stated. Or the probe shows what else holds positions, and section 9.5 is revised before V1. |
| V1. Encoder (done, section 16) | `ugollm.vision`: GGUF loading, the encoder in static blocks at symbolic offsets (9.3), attention in query tiles, its programs (saved from V3). `tools/vision_reference.py` (numpy float64). Encode times at 256, 1,024, 4,096 and 16,384 tokens. | Every stage within a gate set from its measured error against float64. The reference itself agrees with llama.cpp's stage dumps. Times and memory per size in section 10, replacing the estimates. |
| V2. Preprocessing and requests (done, section 17) | Decoding, sizing, resize, patches, host tables. Image parts in messages, expansion of `<|image_pad|>`, identity ids, and the list of every place prompt ids reach (9.6). In a commit of its own, the 400 for media parts without `--mmproj` (decision 7, section 8). CPU tests. | Pixel-for-pixel agreement with llama.cpp's resize on unaligned images (or the gap measured and stated). No place indexes the vocabulary with a prompt id, or each one that does is handled. CPU suite green. Without `--mmproj`, an image, video or audio part gets a 400 and text requests are unchanged: the replay on the three files is IDENTICAL to main's. |
| V3. Qwen4, one session (done, section 18) | Subclass of the Qwen4 session: the embedding prefill program, the frame shift, the vision runner. `--mmproj` dispatch. | V0's references on `UD-Q4_K_XL`, then `UD-Q8_K_XL`, within the measured gate (top-1 and log-probabilities, as the golden records do), the image that spans three prefill calls included. Proof of section 8 on the three files. Build time and disk of the vision set stated. |
| V4. Flash-Next, one session (done, section 19) | The same for Flash-Next `UD-Q4_K_XL`, copied, not shared, where it differs. | As V3, on Flash-Next, with its largest multi-call reference (section 7). |
| V5. Sessions (done, section 20; decision 9) | The vision runner on `--sessions N --batch-verify` for both models. Admission counts image tokens. | An image request beside text requests: the text requests' lines equal those of the same run without the image request, as far as the decision of 2026-12-07 (docs/07, 8) allows. The image request's output equals V3's and V4's alone within the gate. First start at the production session counts under `FLOOR_GIB`. |
| V6. Reuse (done, section 21; decision 10) | Identity ids through the engine, rotation back on reuse, a session taken over, checkpoints. | A second turn after an image runs only its new tokens. A turn that resumes from a checkpoint inside an image, or in the 3 tokens after it, gives the same output as a cold run, within the gate, with no second rotation. An edit before an image gives the same output as a cold run of the edited prompt, within the gate. A different image of the same size is never reused. |
| V7. Speed (done, section 22; decisions 11 and 12) | Flash-style encoder attention if V1 calls for it. Embedding cache. Gufo's numbers on the same images, if a Gufo build is at hand. | Per-request medians stated beside totals, with dates and sources (rule 7). |
| V8. Documents (done, section 23) | README section, HANDOFF.md, website. | README covers `--mmproj` before any tag or push, and says that Flash-Next `UD-IQ4_XS` is no longer re-verified, and that with `--mmproj` the sessions' positions fall below the native context on Flash-Next and Qwen4 `UD-Q8_K_XL` (decision 9). |

## 12. Order and reasons

- **V0 first,** because the whole design rests on the frame shift being complete. The probe tests it on today's
  code, with text, in an afternoon. The references are needed by every later step and need no ugollm code.
- **The encoder (V1) before integration.** It is self-contained and has its own reference. Its speed decides
  whether V7's kernel is needed.
- **Qwen4 before Flash-Next.** It has the most memory left (docs/07, 10), and docs/06 made it the model whose
  code Flash-Next's copies follow.
- **One session before sessions,** as in docs/07: the state, the frame and the program come first; batching adds
  only scheduling, since the image call runs alone anyway.

## 13. Decisions (all answered)

1. **Flash-Next `UD-IQ4_XS`.** The focus is now three files. Does `UD-IQ4_XS` still have to pass the replay proof
   at each step, as rule 8 of AGENTS.md says today? Or does it take the 27B's status: no work, no proofs, not
   deleted?
   **Decided on 2026-12-10: it takes the 27B's status.** No vision work, no proofs, not deleted. AGENTS.md rule 8
   and HANDOFF.md section 1 say so.
2. **Positions.** The frame shift (b, recommended, section 9.5) or rotary positions apart from slots in every
   program (a, section 6).
   **Decided on 2026-12-10: the frame shift.** If V0's probe fails, or its 64-round run drifts beyond the gate,
   the results go to the maintainer before anything else is built: moving to (a) re-opens this decision.
3. **Image token bounds.** The model's own processor's 64 to 16,384 (Gufo's; rule 8 points here) or llama.cpp's
   default 8 to 4,096. Whichever is chosen, the reference capture uses the same bounds.
   **Decided on 2026-12-10: 64 to 16,384.** V0 confirms the bounds from the model's own preprocessor
   configuration, and the reference capture passes them to llama-server.
4. **Image sources.** `data:` URLs only (recommended: the server makes no outgoing requests), or `http(s)` URLs
   fetched by the server as well.
   **Decided on 2026-12-11: `data:` URLs only.** Any other URL gets a 400 that says so (section 9.7).
5. **Video.** Out of this phase (recommended), or planned after V8.
   **Decided on 2026-12-11: out of this phase.** Video can be planned once V0–V8 are done. It would then keep the
   two patch kernels apart, which a still image sums at load (section 9.3), and give each frame its time
   position.
6. **Which mmproj file.** BF16 (the converted original, Gufo's default) recommended. F16 and, for Qwen4, F32 are
   accepted too.
   **Decided on 2026-12-11: BF16.** V0's references, V1's gates and every step's checks use `mmproj-BF16.gguf`.
7. **Without `--mmproj`.** Today an image is dropped silently. Return a 400 instead? That changes code every
   working model runs, so it needs your approval on its own. It would be a separate commit with its own proof.
   **Approved on 2026-12-11: return a 400.** Image, video and audio parts are refused in `server/app.py` (section
   8), in a commit of its own in V2, proven by the replay on the three files.
8. **The state gate's rotated lines** (asked after V3, section 18.3). V3's rotation by the same two rows for every
   slot rounds as the float32 table's angles do, which V0's fixed lines (1e-3, 1e-6) do not allow at the
   workload's positions. Restate those lines to the table's rounding (recommended), or make the rotation exact with
   each slot's own rows.
   **Decided on 2026-12-11: restate,** with the llama.cpp yardstick taken at the frame's positions, where the keys
   are (asked after the first restated runs: at llama.cpp's own positions, a short prompt with large images failed
   it, section 18.3). Section 15.1 gives the restated gate; V3 and V4 are held to it.
9. **Positions with `--mmproj` at the production flags** (asked after V5, section 20.6). The vision parts take 2.0
   to 4.0 GiB off the sessions' positions. On Flash-Next `UD-Q4_K_XL` (226,080 to 238,386 of 262,144) and Qwen4
   `UD-Q8_K_XL` (914,592 to 916,382 of 1,048,576) that leaves fewer than the native context. Lay the image
   prefill's arena over the model's programs' arenas (inferred: about 33,000 and 95,000 positions back, still short
   on `UD-Q8_K_XL` and at Flash-Next's lowest starts), or accept it and document it.
   **Decided on 2026-12-12: accept and document.** No arena sharing. A request longer than the sessions' positions
   ends with "no memory for positions up to N", as without `--mmproj`. The README says so (V8).
10. **"The same output as a cold run, within the gate"** (asked after V6, section 21.4). On Flash-Next an edit
    before an image moves two prompts whose first token is a near tie in llama.cpp itself (`board_4096`,
    `bars_4x3`) to KL 0.16 to 0.34 from the cold run, and flips `board_4096`'s first token; the state is what a
    round trip should leave. Read "within the gate" as V3's reference gate applied to each variant, which every
    variant meets on every file (recommended), or start over instead of turning keys back at a load (bit for bit
    the cold run, at the cost of running every token before the edit again).
    **Decided on 2026-12-12: the gate for each variant.** The near ties are documented (21.4); starting over
    instead is not built.
11. **An embedding cache, and splitting encodes** (asked at the start of V7). Keep an image's rows after its
    request, so that a later request with the same picture skips its encode; and split a long encode across engine
    rounds, so that the other sessions decode meanwhile.
    **Decided on 2026-12-12: neither in V7.** Recorded with the numbers in 22.7.
12. **The jump case's gate** (asked after V7's checks, section 22.6). On Qwen4 `UD-Q4_K_XL` the resume check's jump
    scored KL 0.0102 to a cold run against its line of 0.01, while what the load puts in place is a cold run's bit
    for bit; only the text slots the jump re-runs (V6's design) round otherwise. Gate the case on the load, the KL
    reported (recommended), or keep the line.
    **Decided on 2026-12-12: gate on the load.** `tools/vision_check.py` since 079622e (the indexer's block keys
    held too since 3671a96).

## 14. Risks and open questions

- **The frame shift is new.** If V0 finds another place that holds positions, section 9.5 is revised, or option
  (a) is brought back to the maintainer (decision 2). V0 found none (section 15.1): the attention keys, the block
  keys and the MTP keys are the only ones, all three rotated, and its state check gates V3 and V4.
- **Rounding that accumulates.** Keys are rounded again at every rotation, and a long conversation with many
  images rotates its earliest keys many times (section 7). If V0's 64-round run drifts beyond the gate, the
  results go to the maintainer with option (a) as the alternative (decision 2). It did not: 64 rounds leave 3.6e-4
  relative RMS on the keys (under 3× one round) and 0.9% at the worst slot (15.1).
- **Positions backed on demand.** With `--sessions`, the rotation and the table writes must stay within the
  session's backed slots (9.5, step 1).
- **Text rows in the embedding program** might round differently from the base program. That would only matter
  for calls that hold both text and image rows, and it is measured in V3.
- **The engine's prefill slices:** whether the runner can take fewer tokens than handed (9.6). If not, the vision
  runner needs its own engine loop, a copy of `sessions/engine.py`.
- **Memory on Flash-Next `UD-Q4_K_XL`.** Its margin at 4 sessions is small (HANDOFF.md, 2.6). Encoder scratch for
  a large image may not fit beside it. Scratch is sized by the image, and an image that does not fit is refused
  with a message. That is measured in V5, not set as a limit.
- **Encoder precision.** float16 weights and inputs with float32 accumulation should beat BF16 (section 5). If a
  layer's activations exceed float16's range, those products stay in float32. V1 measured it (16.2): no product's
  input comes near float16's range. On the same two images, the output is 7 to 10 times closer to float64 than
  llama.cpp's BF16 roundings put it (16.1).
- **The CPU reference is slow on large images.** V1 measured it: 240 s at 4,096 tokens and 1,909 s at 16,384, so
  every size has a whole reference.

## 15. V0 results (2026-12-11)

V0 passed. The frame shift holds on Qwen4 `UD-Q4_K_XL` and Flash-Next `UD-Q4_K_XL`, alone and in sessions
(`UD-Q8_K_XL` runs Qwen4's code). The references of the three files, the encoder dumps and the bounds are in place.
Nothing in V0 calls for revising section 9.5 before V1.

### 15.1 The frame-shift probe (V0, items 3 and 4)

`tools/vision_shift_probe.py`, run on 2026-12-11. Each run went through the guard, on scratch copies of the saved
program sets (loaded, nothing rebuilt), with production's constants (`CHUNK`, `DRAFTS`, `COPY`, `EXTEND`,
`JITBEAM=2`). The numbers below are from the committed probe's last runs. YaRN was off (native context), so the
YaRN bullet of section 9.5 is design, not yet measured.

- **The prompt:** about 11,440 tokens of this repository's documents, with a question about their first rule,
  rendered with each model's own template.
- **The shifted part:** from slot 0 to 13 tokens before the prompt's end. It ends off the 4-slot grid.
- **V2, an image mid-block:** the first part ends 2,001 tokens earlier. The second part starts there, off the grid,
  with its block's earlier rows in the frame.
- **The readout:**
  - 128 positions: after the prompt, then after each token of A's greedy reply, fed in every run;
  - the state after the shifted part: each attention block's cached keys and block keys, and the MTP block's.

**The tables (item 4).** Each model has one table buffer for all its attention blocks, the MTP block's included:
- Qwen4: 1,050,623 × 64, for 11 blocks;
- Flash-Next: 264,191 × 64, for 13 blocks.

On Qwen4 it is also the session's own `_rope`. B's result below shows that the loaded programs read it on both
models: had they read rows of their own, B's keys rotated back by −D would be off by D.

**The criterion, changed from the plan.** Section 11 asked that "B equals A within a gate set from A's run-to-run
spread". That spread is zero: A run twice in one process is bit-identical. Yet B's output differs from A's by a KL
of 1e-3 to 1e-2, the same as A run in other calls, and that KL varied up to tenfold from one process to the next.
The output also barely sees a missed rotation:
- a whole context shifted by D reads to the model like a gap of D tokens, which it tolerates;
- at 11k tokens the sparse attention keeps most blocks whatever their keys.

So the gate is the state after the shifted part, compared with A's, in two parts.

**1. The first attention block: exact.** Only position-free layers come before it. So with the same calls, B's
inputs to it are A's bit for bit, and only the rotation's rounding may differ:

| Run (first attention block) | Never-rotated key dims, max abs diff | Rotated key dims, relative RMS / worst slot | Block keys, relative RMS / worst block |
|---|---|---|---|
| Qwen4: B, D = 992 | **0** | 3.5e-4 / 5.2e-4 | 6.5e-8 / 1.4e-7 |
| Qwen4: V2, D = 992 | **0** | 1.9e-4 / 5.0e-4 | 9.0e-8 / 1.7e-7 |
| Qwen4: B, D = 16,256 | **0** | 3.5e-4 / 5.7e-4 | 6.6e-8 / 1.2e-7 |
| Qwen4: V2, D = 16,256 | **0** | 1.9e-4 / 4.9e-4 | 9.0e-8 / 1.7e-7 |
| Qwen4: keys not rotated | 0 | **1.07 / 1.29** | 6.5e-8 / 1.4e-7 |
| Qwen4: block keys not rotated | 0 | 3.5e-4 / 5.2e-4 | **0.86 / 1.2** |
| Qwen4: A in other calls (3 instead of 2) | 0.39 | 1.3e-3 / 6.3e-2 | 1.1e-3 / 2.0e-2 |
| Flash-Next: B, D = 992 | **0** | 3.5e-4 / 5.2e-4 | 6.6e-8 / 1.1e-7 |
| Flash-Next: V2, D = 992 | **0** | 1.9e-4 / 5.1e-4 | 8.9e-8 / 1.5e-7 |
| Flash-Next: B, D = 16,256 | **0** | 3.5e-4 / 5.4e-4 | 6.6e-8 / 1.0e-7 |
| Flash-Next: V2, D = 16,256 | **0** | 1.9e-4 / 4.8e-4 | 8.9e-8 / 1.6e-7 |
| Flash-Next: keys not rotated | 0 | **1.07 / 1.24** | 6.6e-8 / 1.1e-7 |
| Flash-Next: block keys not rotated | 0 | 3.5e-4 / 5.4e-4 | **0.95 / 1.2** |
| Flash-Next: A in other calls | 0.20 | 6.5e-4 / 2.4e-2 | 5.9e-4 / 8.8e-3 |

- **Every slot is at rounding level,** including those around V2's mid-block start: half precision's step is
  2⁻¹¹ ≈ 4.9e-4 relative, and the block keys are float32.
- **A missed family is near 1.** A whole-range RMS cannot hide an error confined to a few slots here, since the worst
  slot is reported.
- **A in other calls** is not exact even in the first block: other call lengths compute the earlier layers in other
  chunks.

**2. The deeper blocks and MTP: alike.** After the first block, B's inputs differ from A's by rounding. Rounding
moves an expert choice here and there, and a token routed differently has different keys. So each block's rotated
and never-rotated dimensions are compared as a ratio of their relative RMS differences from A. That ratio is the
largest over the blocks after the first:

| Run | Keys | Block keys | MTP keys |
|---|---|---|---|
| Qwen4: A in other calls | 1.27 | 1.47 | 1.09 |
| Qwen4: B and V2, both D | 1.25–1.27 | 1.40–1.49 | 1.10–1.13 |
| Qwen4: the family not rotated | **233** | **357** | **4.3** |
| Flash-Next: A in other calls | 1.01 | 1.23 | 6.1 |
| Flash-Next: B and V2, both D | 1.01–1.04 | 1.24–1.25 | 5.8–6.4 |
| Flash-Next: the family not rotated | **477** | **730** | **62** |

- The places that hold positions are the attention keys, the block keys and the MTP keys. All three are rotated.
- The raw keys of the sparse attention need nothing.
- Flash-Next's MTP keys differ more in their rotated dimensions in every run, A's own included.

**Controls:** A run again, and B with D = 0 (the table writes alone), are bit-identical to A on both models.

**Rounding that accumulates** (section 7). On A's own state, the keys were rotated by +992 and back n times
between the calls. First attention block, relative RMS / worst slot:

| | 1 round | 8 rounds | 64 rounds |
|---|---|---|---|
| Qwen4 keys (half) | 1.3e-4 / 3.1e-4 | 1.8e-4 / 1.2e-3 | 3.6e-4 / 9.1e-3 |
| Qwen4 block keys (float32) | 9.4e-8 / 1.7e-7 | 6.5e-7 / 1.2e-6 | 4.5e-6 / 8.9e-6 |
| Flash-Next keys | 1.3e-4 / 2.8e-4 | 1.8e-4 / 1.1e-3 | 3.4e-4 / 6.8e-3 |
| Flash-Next block keys | 9.4e-8 / 1.5e-7 | 6.5e-7 / 1.2e-6 | 4.4e-6 / 9.2e-6 |

- **The RMS** grows slowly: 64 rounds give under 3× one round.
- **The worst slot** grows faster: to 0.9% on Qwen4 and 0.7% on Flash-Next after 64 rounds. That is the cost of 64
  images before a key, or 64 cuts there and back.
- **The output:** after 64 rounds it stays within the range of the B runs (KL 3.1e-3 on Qwen4, 6.6e-4 on
  Flash-Next).
- So the accumulation does not call for option (a). The worst slot is the number to watch if a conversation with
  very many images shows trouble.

**In sessions** (`--sessions`):
- **Setup:** two sessions made as `ugollm serve --sessions 2` makes them, their caches regions backed by the pool.
- **The schedule:**
  - session 0 runs B with its shifted part in calls of 2,048 tokens;
  - each call's frame rows are written before it and put back after it, and its keys are rotated back after the
    last;
  - session 1 decodes 4 steps between the calls, 41 steps in all.
- **Results, on both models at D = 992 and 16,256:**
  - session 1's logits are bit-identical to those of the same schedule without shifts;
  - session 0's numbers equal the single-session run's to the last digit;
  - the rotation touched backed positions only (no fault).
- **Not covered by this run** (item 3 named `--batch-verify` and request lines):
  - session 1 decoded with the single-session decode program, not in batched draft-and-verify cycles;
  - its full logits were compared, not request lines;
  - the batched cycles read the same table, which holds the model's own rows between calls. Their check falls to
    V4, which runs the server. (V4 runs one session, so it falls to V5: section 19.7.)

**Gate for V3 and V4:**
- **The first attention block:**
  - the never-rotated dimensions equal at every image layout;
  - every slot's rotated dimensions within 1e-3 relative: twice half's step, against 1.07 for a miss;
  - every block key within 1e-6.
- **The deeper blocks:** each family's ratio at most 1.2× that of A in other calls (B: at most 1.04×; a miss:
  4× to 590×).
- **Memory:** the lowest free memory was 42.6 GiB on Qwen4 and 14.5 GiB on Flash-Next, in sessions.

**The rotated lines, restated on 2026-12-11** (decision 8, section 18.3). V0's probe turned its keys back with each
slot's own rows, which undo a rotation exactly; V3's runner turns all keys by the same two rows, which round as the
float32 table's angles do, more at higher positions. The first block's rotated lines are now:
- in each segment of the prompt (cut at each image's first slot), every slot's rotated dimensions within 1e-3, and
  every block key within 1e-6, each plus the angle error the float32 table's rounding gives it there. The tool
  computes that angle by replaying the run's writes and rotations on the table's own rows;
- and that angle under the table's own difference from llama.cpp's float32 angles at the frame's positions, where
  the keys are. At llama.cpp's own positions the yardstick would be too small whenever the images' savings are large
  against the positions: the frame puts the keys where float32 angles round more coarsely.

The never-rotated line, the deeper line and the controls stay. Where a prompt's "A in other calls" is bit for bit A
(a short text before the image), the deeper line takes V0's ratios above.

### 15.2 The encoder's stages (V0, item 2)

- **The tool:** `llama-mtmd-debug`, built from v1.1.1 in its own directory, `.ref/v1.1.1/llama.cpp/build-mtmd`.
  The reference `llama-server` build was not reconfigured. The build commands are in `tools/vision_capture.py`.
  Its `encoder MODEL` runs the tool and writes the dump; a rerun reproduced both dumps stage for stage.
- **The input:** its synthetic "rainbow" image at 256×256 (256 patches, 64 tokens).
- **The dumps:** for each file's `mmproj-BF16.gguf`, the 610 computing stages. Each stage keeps its first and last
  3 entries along every axis and its sum. Stored as `tests/golden/vision/encoder/*.rainbow-256.txt.gz` (178 KB
  each). Reshapes, permutes and copies are left out.
- **What they show:**
  - **The two encoders differ.** Both have 27 layers at width 1,152, but the weights differ (the patch embedding's
    sum is 5,270 on Qwen4 and 6,802 on Flash-Next). The merger projects to 2,048 on Qwen4 and 2,560 on
    Flash-Next. V1 checks both.
  - **No deepstack branch:** the merger reads only the last layer, after `post_ln`.
  - **The patch kernels:** llama.cpp unfolds the image into float16 before the two patch products (`IM2COL`, f16),
    and adds the two products after.
  - **Position embedding:** the 48×48 table is resized by `UPSCALE` to the patch grid.
  - **Merging:** groups of 2×2 patches become rows of 4,608 for `mm.0` (4,608 → 4,608), then GELU and `mm.2`.
- **Next:** V1's float64 reference is checked against these entries and sums.
  - The tool feeds its image raw, in [0, 1], without the processor's mean and std. The reference must be fed the
    same way for this comparison.
  - The entries are printed to 4 decimals and the sums in float32. So the dumps check the reference's structure
    and scale, not a tolerance. The tolerances come from float64 (section 7).
- **A warning in llama.cpp's log:** "Qwen-VL models require at minimum 1024 image tokens to function correctly on
  grounding tasks" (github.com/ggml-org/llama.cpp/issues/16842). That concerns grounding (boxes and coordinates),
  not the bounds. Decision 3 keeps the model's own 64.

### 15.3 The references (V0, item 1)

- **The tool:** `tools/vision_capture.py`: `images` writes the test images, and `capture MODEL` writes a record.
- **The server:** llama-server v1.1.1 on the CPU (16 threads), with:
  - `--mmproj mmproj-BF16.gguf`;
  - `--image-min-tokens 64 --image-max-tokens 16384`;
  - each prompt through `/completion` with its image as `multimodal_data`.
- **The prompt text:** what ugollm's templates render today for an image part,
  `<|vision_start|><|image_pad|><|vision_end|>`, with llama-server's media marker in its place.
  - That marker is random at each start; the tool reads it from `/props`.
  - mtmd adds the wrap tokens around the image itself.
- **The record:** for each prompt, the top 8 log-probabilities of 16 greedy tokens and the CPU time. Stored as
  `tests/golden/vision/<file>.json`, with the images in `tests/golden/vision/images/`.
- **Checks:**
  - every prompt's evaluated token count equals its text's tokens plus each image's grid and 2 wrap tokens: true
    for all 21;
  - no server log has a "cap image_max_tokens" line;
  - `tests/test_vision_records.py` checks the records against the images.

The images are 32-aligned, so neither side resizes. Resize is checked apart, in V2:

| Prompt | Image | Tokens | Qwen4 Q4 | Qwen4 Q8 | Flash-Next Q4 |
|---|---|---|---|---|---|
| `shapes_64` | shapes, 256×256 | 64 | 1.7 s | 2.0 s | 55.4 s (first: weights paged in) |
| `shapes_256` | shapes, 512×512 | 256 | 2.8 s | 3.2 s | 26.8 s |
| `landscape_1024` | a house under the sun, 1024×1024 | 1,024 | 9.7 s | 9.6 s | 40.3 s |
| `board_4096` | chessboard and disk, 2048×2048 | 4,096 | 55.7 s | 53.7 s | 99.6 s |
| `bars_4x3` | bars and disk, 1024×768 | 768 | 7.1 s | 7.2 s | 15.2 s |
| `site_crop` | the website's preview image (text), 1184×608 crop | 703 | 6.7 s | 6.8 s | 17.7 s |
| `two_images` | 512×512 and 256×256 | 256 + 64 | 3.5 s | 3.8 s | 7.6 s |

- **The times** are the whole request: encoding, prefill and 16 tokens.
- **`board_4096`** spans three of ugollm's 2,048-token prefill calls. It fits on all three files, Flash-Next too:
  - the lowest free memory during a capture was 106.8 GiB on Qwen4 `UD-Q4_K_XL`, 113.6 GiB on `UD-Q8_K_XL` and
    71.6 GiB on Flash-Next;
  - so the multi-call check of section 7 has a reference on each file.
- **The crop** is of the project's own website preview (`site/img/og.png`), a rendered page of text and figures,
  in place of a screenshot.
- **The greedy text** starts each reply's reasoning, for example "The user wants the text extracted from the image.
  I need to transcribe everything". V3 compares log-probabilities, not text.

### 15.4 The token bounds (V0, item 5)

Both original models' `preprocessor_config.json`, read on Hugging Face on 2026-12-11 (`Qwen/Qwen4-35B-A3B` and
`Qwen/Qwen3.8-Flash-Next`), give the same settings:
- `size`: `shortest_edge` 65,536 and `longest_edge` 16,777,216 pixels;
- `patch_size` 16, `merge_size` 2, `temporal_patch_size` 2;
- `image_mean` and `image_std` 0.5.

At 32×32 pixels a token, that is 64 to 16,384 tokens: decision 3, confirmed.

## 16. V1 results (2026-12-11)

V1 passed on both encoders (Qwen4's, which `UD-Q4_K_XL` and `UD-Q8_K_XL` share, and Flash-Next's):
- **The reference reproduces llama.cpp's dumps** with llama.cpp's own roundings (16.1).
- **The tinygrad encoder is within its gates** against float64 at every size from 64 to 16,384 tokens (16,384 on
  Qwen4), stage by stage (16.2).
- **Times and memory per size** are in section 10. The products run at about 20 TFLOP/s, as estimated, but
  attention runs at about 5. So the largest image takes 109 s, not 30, and V7's kernel is called for (16.4).
- **Nothing under `ugollm/tg`, `ugollm/qwen4`, `sessions/` or `server/` changed.** The encoder imports
  `ugollm.sessions.regions` and `ugollm.tg` as they are, and no server imports `ugollm.vision` yet.

### 16.1 The reference against llama.cpp's dumps

`tools/vision_reference.py dumps FAMILY` feeds the dumped rainbow image (256×256, raw in [0, 1]) to the float64
reference and compares every named stage with the dump's printed entries. The measure is the largest difference
less the print precision (5e-5), over the stage's RMS. With `mimic` (llama.cpp's own CPU roundings, section 7),
the reference reproduces the dumps:

| Part | Qwen4, mimic | Qwen4, float64 | Flash-Next, mimic | Flash-Next, float64 |
|---|---:|---:|---:|---:|
| input (patch embedding, position table) | 0 | 1.5e-4 | 0 | 1.6e-4 |
| layer 0, all stages | 4.5e-4 | 1.7e-2 | 9.5e-4 | 1.8e-2 |
| layers 1 to 26, all stages | 3.7e-2 | 4.9e-2 | 3.6e-2 | 6.6e-2 |
| each layer's output | 2.5e-4 to 7.8e-3 | 1.2e-3 to 1.6e-2 | 2.9e-4 to 7.8e-3 | 1.1e-3 to 1.6e-2 |
| post LayerNorm | 1.9e-2 | 3.2e-2 | 8.2e-3 | 1.2e-2 |
| merger (the output) | 1.1e-2 | 4.2e-2 | 8.5e-3 | 1.9e-2 |

- **The input stages are exact** to the print. Layer 0's first stages differ by the print precision alone (Qwen4's
  rotated Q differs by 5.0e-5 at most).
- **The rest grows with depth** as rounding does. The largest values in "layers 1 to 26" are tiny GELU inputs,
  where the print precision weighs most.
- **Each control is caught at every part after the input:** 1.5 to 18 within the layers and 1.1 to 6.7 at the
  merger, against 0.01 to 0.04 for the reference. The controls are `swap_xy`, `row_major`, `no_patch_bias`,
  `one_kernel` and `pos_transposed` (the module's docstring says what each changes).
- **Not covered by the dump:** a non-square grid. The merge order and the position table's orientation are checked
  on non-square grids by `tests/test_vision.py` (transcriptions of ggml's permutes, a table whose values are their
  own coordinates). llama.cpp's own outputs on non-square images (`bars_4x3`, `site_crop`) gate V3.
- **GELU** is the tanh form, as in llama.cpp. Whether the original model uses the exact (erf) form was not checked.
- **llama.cpp's roundings against float64:** the reference with `mimic`, which reproduces the dumps above, against
  the reference without it. In the relative RMS measure of 16.2 (`vision_reference.py mimic`, on `shapes_256x256`
  and `site_1184x608`; llama.cpp itself was not run on these images):
  - the output tokens: 1.0e-2 to 1.5e-2 on both families;
  - the last layer's residual: 0.9e-2 to 1.3e-2;
  - layer 0: 0.8e-3 to 1.0e-3.

  This is the BF16 rounding of every product's input, the one difference from float64 that matters.

### 16.2 The tinygrad encoder against float64

`tools/vision_encoder_check.py FAMILY --beam` runs `ugollm.vision.encoder` on the GPU (`DEV=KFD+AMD`, through the
guard) and compares it with the float64 reference on each image. There are three passes:
- **End to end:** the encoder alone. The residual after the embedding and after each layer (above 4,096 patches,
  layers 0, 1, 6, 7, 13, 14, 20, 21, 25 and 26), then the output tokens.
- **Fed:** each kept layer, and the head (post LayerNorm and merger together), run from the reference's own input,
  so each shows its own rounding only.
- **Timed:** whole encodes (section 10).

The measure is the relative RMS error over the whole stage. The tool also prints it after a per-row normalisation
and the largest difference over the stage's RMS. Images: the V0 test images, `rainbow-256`, and
`landscape_1024x1024` tiled to 4096×4096 for the largest size. The worst over every image of each family:

| Comparison | Qwen4 | Flash-Next | Gate |
|---|---:|---:|---:|
| end to end: embedding | 4.3e-7 | 4.4e-7 | 2e-6 |
| end to end: any layer's residual | 4.2e-3 | 3.0e-3 | 1.5e-2 |
| end to end: output tokens | 3.7e-3 | 3.7e-3 | 1.5e-2 |
| fed: one layer | 3.2e-4 | 2.4e-4 | 1e-3 |
| fed: the head | 1.9e-4 | 1.4e-4 | 1e-3 |

- **Images:** 64 tokens (`rainbow-256`, `shapes_256x256`), 256 (`shapes_512x512`), 703 (`site_1184x608`, padded
  from 2,812 to 3,072 patches), 768 (`bars_1024x768`, 4:3), 1,024 (`landscape_1024x1024`), 4,096
  (`board_2048x2048`) and, on Qwen4, 16,384.
  - On Flash-Next the largest size was timed (output finite) but not compared. Its reference takes 32 minutes, and
    the code is the same as Qwen4's but for the merger's width.
- **The error does not grow with the image.** The output tokens are 1.3e-3 to 3.7e-3 at every size, 16,384 tokens
  included (3.5e-3), though the softmax there sums over 128 key blocks.
- **The gates** (`GATES` in the tool) are 3 to 5 times the worst measured. The tool exits with 1 when an image
  misses a gate.
  - End to end, 1.5e-2 is also the largest error measured for llama.cpp's roundings against float64 (16.1). That
    is the reference run with llama.cpp's CPU roundings (`mimic`), which reproduces llama.cpp's dumps; llama.cpp
    itself was not run on these images.
  - So an encoder within the gates is about as close to float64 as llama.cpp's CPU encoder, or closer.
  - On the two images `mimic` ran on (`shapes_256x256`, `site_1184x608`), this one is 7 to 10 times closer:
    1.3e-3 to 1.5e-3 against 1.0e-2 to 1.5e-2.
- **The control:** with `--control swap_xy` the gates are missed on `shapes_256x256` and `site_1184x608`:
  - the fed layers are 0.31 and 0.38 off;
  - the output tokens are 1.1 and 1.35 off;
  - the first layer end to end is 2.0e-2 and 4.9e-2 off, just over its gate. The fed gate catches a single
    layer's mistake by the widest margin.
- **float16 weights:** 186,817 of Qwen4's 441.7 M BF16 values and 174,402 of Flash-Next's 444.1 M are not exact in
  float16 (0.04%). None overflows, and all are tiny.
- **Activation ranges** (`vision_reference.py stats`, the largest |value| over test images):
  - the products' inputs stay well inside float16: GELU outputs up to 729 (Qwen4) and 814 (Flash-Next), the second
    LayerNorm up to 189 and 203, Q, K and V up to 23;
  - the residual reaches 1.06e4 on both, and stays float32.
- **CPU tests** (`tests/test_vision.py`) run the same encoder on a miniature mmproj against the reference: one
  image padded within one block, and one that spans both block sizes and several key blocks.

### 16.3 The measurements behind the design (9.3)

- **Static shapes** (`tools/vision_matmul_bench.py`: the FFN up projection, 4,096 × 1,152 by 1,152 × 4,304, in
  half precision with `JITBEAM=2`):

  | Form | Time | Rate |
  |---|---:|---:|
  | static | 1.66 ms | 24.4 TFLOP/s |
  | symbolic row count | 12.23 ms | 3.3 TFLOP/s |
  | 4,096 rows at a symbolic offset | 1.74 ms | 23.3 TFLOP/s |
  | 512 rows at a symbolic offset | 0.24 ms | 20.8 TFLOP/s |

  A first version over a symbolic patch count encoded 1,024 tokens in 5.3 s. With static blocks it took 1.17 s with
  4,096-key steps, then 0.62 s with 512-key steps.
- **Key steps** (attention per encode, Qwen4, `--keys`):

  | Keys per step | 4,096 patches | 16,384 patches |
  |---|---:|---:|
  | 512 | 0.42 s | 6.8 s |
  | 1,024 | 0.66 s | 10.5 s |
  | 2,048 | 1.03 s | |
  | 4,096 | 0.98 s | |

  A 512-key step's scores are 16 MiB, and tinygrad writes them out between its kernels. Why smaller steps are
  faster was not measured: the scores staying in the GPU's cache is inferred. Whether attention is bound by bytes
  or by calls is for V7 to find.
- **The state's layout:** Q, K and V are (patches, heads, 72). Head-major, their ranges could not end on the 2 MiB
  pieces that regions back. Moving them changed attention's time by under 1% (0.419 s against 0.417 s).

### 16.4 What V1 leaves

- **Attention is the encoder's time.** It ran at about 5 TFLOP/s: 67% of a 1,024-token encode and 97% of the
  largest. That calls for V7's flash-style kernel, which keeps the scores on chip. At the products' 20 TFLOP/s,
  attention at 16,384 tokens would take about 27 s instead of 106 s (inferred).
- **The vision program set** is built at each start (4.2 to 4.9 minutes with an empty kernel cache) until V3 saves
  it, keyed on `ugollm/vision` as well.
  - The existing sets' keys do not cover `ugollm/vision`, and nothing V1 adds is under `ugollm/tg` or
    `ugollm/qwen4`.
  - Each saved set's key parts were recomputed after V1: the sources under `tg/` and `qwen4/`, and both batched
    sets' sources. They equal those recorded in the maintainer's saved sets, so no set rebuilds.
- **The state's memory** comes from regions outside the session pool's budget. V5 counts it in admission.
- **Not compared apart:** the post LayerNorm (gated with the merger, as the head) and Flash-Next's largest image
  (above).

## 17. V2 results (2026-12-11)

V2 passed, with one replay that needed repeating and one existing open item (17.6):
- **Images are prepared as llama.cpp prepares them** (17.1).
  - Sizes agree on all 12,469 source sizes compared.
  - Resizing unaligned images gives the same pixels and the same float32 encoder input, bit for bit.
  - Every PNG colour type decodes to llama.cpp's pixels. JPEG does not: Pillow's decoder and llama.cpp's stb_image
    differ by up to 3 levels, and by 13 on 4:2:2 chroma.
- **Requests** (17.2): image parts are taken from user messages, and each template placeholder becomes the image's
  tokens, all one identity id. `<|image_pad|>` written in a message's text stays one plain token, as on a server
  without `--mmproj`.
- **Every place prompt ids reach is listed** (17.3).
  - Those that read the vocabulary all sit below the runner's calls into the session, where V3's vision runner must
    turn identity ids back into 248056.
  - The sampler already skips ids outside the vocabulary, and no place turns prompt ids back into text.
  - With the handler, a raw `/v1/completions` prompt cannot send identity ids.
- **Without `--mmproj`, media parts get a 400** (17.4), in a commit of its own.
  - The replay is IDENTICAL to main's on Qwen4 `UD-Q4_K_XL` and `UD-Q8_K_XL`.
  - On Flash-Next `UD-Q4_K_XL`, one of the change's two starts differed from request 1 on. Main's two starts and
    the change's other start were identical, so the cause is taken to be the variation between starts that
    HANDOFF.md records (inferred).
  - The one GPU test that goes through `app.py` passes.
- **Host time per image** (17.5) is about 1 s at the largest size, under 1% of its encode, and 16 to 77 ms up to
  about 1,000 tokens. Two thirds of it is the grid tables, which V3 caches by grid.
- **Pillow 13.0.0** is the one new dependency, the only change to `uv.lock`. Only `ugollm.vision` imports it, and
  only when it decodes or resizes an image.

### 17.1 Preparation against llama.cpp's own code

- **The tool:** `tools/vision_pixels.py capture`, run through the guard on 2026-12-11.
  - It builds `tools/vision_pixels.cpp` against the static libraries of the reference's `build-mtmd` directory
    (v1.1.1, 1579b02), into `.cache/vision-pixels`. The reference tree is not touched.
  - That program decodes with llama.cpp's stb_image, called as `mtmd_helper_bitmap_init_from_buf` calls it, and
    prepares with `mtmd_image_preprocessor_qwen3vl`, the class `mtmd.cpp` makes for `qwen3vl_merger`.
  - Its settings are set by hand, copied from `mtmd-model.cpp`'s QWEN3VL case: 16-pixel patches merged 2×2,
    bicubic, no padding, half-to-even rounding, mean and std 0.5, and the bounds of decision 3.
  - The results are stored in `tests/golden/vision/pixels/`, so `tests/test_vision_image.py` checks them on the
    CPU without `.ref`.
- **Sizes:** 13,000 source sizes went through llama.cpp's `target_size` and ugollm's `target_size` (llama.cpp's
  `calc_size_preserved_ratio`, ported in float32). They cover:
  - every size from 1×1 to 96×96 (tiny images, upscaling, the ties at 16, 48 and 80 pixels);
  - every side that ends in a .5 tie up to 9,600 pixels;
  - both pixel bounds (64 and 16,384 tokens);
  - extreme aspect ratios and 3,000 random sizes.

  All 12,469 whose sides differ at most 200 times give the same size. The other 531 are refused (below).
- **Resize:** 12 synthetic images (gradients, block edges, hashed noise), each fed to both sides as the same RGB
  pixels. The resized pixels and the float32 input are identical in every case:

  | Source | Resized | What it tests |
  |---|---|---|
  | 300×200, 17×17 | 320×224, 256×256 | upscaled to the 64-token floor |
  | 37×1000, 100×5000, 5000×100 | 64×1344, 96×4992, 4992×96 | thin images, one side far from the grid |
  | 1000×750, 1023×767, 2000×1999 | 992×736, 1024×768, 1984×1984 | rounded down and up |
  | 1920×1080 | 1920×1088 | one side changed |
  | 1024×1024 | 1024×1024 | unchanged (a copy on both sides) |
  | 4100×4100, 6000×4000 | 4096×4096, 4992×3328 | scaled down to the 16,384-token cap |

- **Decoding:** files written by Pillow (and one 16-bit RGB PNG by the tool), 333×250, decoded by stb_image and by
  Pillow:

  | File | Pixels | Differing values | Largest difference |
  |---|---|---|---|
  | PNG: RGB, RGBA, gray, gray + alpha, palette, palette with transparency, 1-bit, 16-bit gray, 16-bit RGB | identical | 0 | 0 |
  | JPEG 4:4:4 | differ | 1.9% | 3 |
  | JPEG 4:2:0, progressive 4:2:0 | differ | 3.7% | 3 |
  | JPEG 4:2:2 | differ | 11.6% | 13 |
  | JPEG gray | differ | 0.8% | 1 |
  | JPEG CMYK | differ | 0.8% | 1 |

  - Alpha is dropped without compositing and 16-bit samples keep their high byte, on both sides.
  - Neither side applies EXIF orientation. That is read from the code: stb_image has no EXIF support, and
    `ugollm.vision.image` does not call `ImageOps.exif_transpose`. No test file carries an orientation tag.
  - The JPEG gap is between decoders: Pillow's libjpeg-turbo against stb_image. Matching stb would mean decoding
    with stb in ugollm. A JPEG's pixels then differ by a few levels from what llama.cpp feeds the encoder; the gap
    is stated here, not removed. V3's references are PNGs, so they are not affected.
- **Aspect ratio:** an image whose sides differ by more than 200 times is refused with a 400, as the model's own
  processor refuses it (`smart_resize` in Qwen2-VL's image processor, which Qwen3-VL's uses).
  - llama.cpp has no such check: of the 531 such sizes in the sweep, it gives 1,000,000×10 and 10×1,000,000 a
    1,295,264×32 image, 40,477 tokens, past the 16,384-token cap of decision 3.
  - Within the ratio, no size in the sweep left the bounds. `prepare` also checks the bounds after sizing.
- **Decompression bombs:** Pillow refuses an image of more than 178,956,970 pixels, its own default; that error is a
  400.

### 17.2 Requests (`ugollm.vision.request`)

- **The parts:** images are taken from user messages only, as OpenAI's API has them:
  - `image_url` parts, whose `image_url` is `{"url": ...}` or the URL itself, or `image` parts holding the URL;
  - a video or audio part is a 400 that says the server takes still images only (decision 5);
  - so is an image in a system, assistant or tool message.

  The order of the user messages is the order both templates render them in, so the k-th image is the k-th
  placeholder. Qwen4's encoder reorders tool results only.
- **The placeholders:** both templates render an image part as `<|vision_start|><|image_pad|><|vision_end|>`.
  - On Flash-Next the whole rendered text is tokenized, so `<|image_pad|>` written in any text of the request
    (a message, a tool's description) becomes token 248056 too. A coding agent working on ugollm sends exactly
    that.
  - Such a token stays one token, as on a server without `--mmproj`. Only the template's own placeholders are
    expanded.
  - To tell them apart, the request is rendered a second time with that text respelled at the same length
    (`<|image_pa_|>`), in its messages and its tools. The template's placeholders keep their offsets, and only they
    remain in the second render.
  - The second render runs only when the rendered text holds more `<|image_pad|>` than the request has images.
  - Qwen4's encoder never makes the token from message text; the same rule holds for it.
  - A count that still does not match is a 400. Flash-Next's template, for instance, takes a bare string item that
    contains "image" for an image (`'image' in item`).
- **Identity ids:**
  - Each placeholder becomes the image's n tokens, all one id: 2^24 plus a serial that the registry gives the
    image's content, the sha256 of its resized pixels and size.
  - The same pixels always get the same id. Different pixels never share one, and a serial is never given twice.
  - The ids are far above both vocabularies: 248,320 tokens, and 248,320 rows of embedding and output on all three
    files (17.3).
  - The registry keeps each prepared picture for the vision runner until it releases it (V3).
- **The handler:** `Images`, the `MediaHandler` that `--mmproj` gives the server from V3 on.
  - A request without images takes exactly the path it takes without `--mmproj`: one render, one encode.
  - Decoding and resizing run off the event loop (`asyncio.to_thread`).
  - `tests/test_vision_request.py` runs it with Flash-Next's own template (stored, from the `UD-Q4_K_XL` GGUF) and
    Qwen4's encoder, both directly and through the HTTP server.
  - A text request that spells `<|image_pad|>` reaches the engine with the same ids with and without the handler.

### 17.3 Where prompt ids reach

Traced from `EngineRequest.prompt` through:
- the single-session engine (`engine/core.py`);
- the sessions engines (`sessions/engine.py` and the batched engines);
- their runners: `runner/upstream.py`, which `sessions/flash.py` and `sessions/qwen4.py` subclass;
- the batched steps (`flash_batch.py`, `flash_verify*.py`, `qwen4_batch*.py`, `qwen4_verify*.py`);
- the model code.

Qwen4's session (`qwen4/tg/session.py`) subclasses `UpstreamSession` and drafts with `tg/mtp.py`'s block, so the
session rows hold for all three files.

| Place | What it does with the ids | Reads the vocabulary? | With identity ids |
|---|---|---|---|
| `server/app.py`: `limits`, `usage` | counts them | no | image tokens count toward the context and the usage, as llama.cpp counts them |
| engines: slices, admission, `_choose` | slices, lengths, the longest common prefix | no | a different image breaks the prefix (the intent) |
| `engine/sampling.py`: `Sampler.seen` | the repetition penalty indexes the logits with the prompt's ids | only ids in [0, logits width) | skipped. At 248056 they would penalise generating `<|image_pad|>` itself |
| `runner/upstream.py`: `begin`, `feed`, `_owned`, `common_prefix` | compares them with the held tokens and the cache's owners | no | as above |
| `runner/checkpoints.py` | stores prompt prefixes and compares them | no | as above |
| `frontend/output.py`, `StepRecord`, the cycle trace | text from generated tokens only; counts | no | never see prompt ids |
| session: `step`, `prefill` | the token embedding on the GPU (`tg/embedding.py`, `lookup`) | **yes** | the vision runner maps them to 248056 (V3) |
| session: n-gram rows (`_history`, `tl_ngram.row_ids`) | hashes the ids before each position into table rows | **yes**, by hash | the same; llama.cpp hashes 248056 there |
| batched cycles: `flash_verify_step.py`, `qwen4_verify_step.py` | read the session's `_history` for the n-gram rows of their drafts | **yes**, by hash | the same: the session fills `_history` from what it is fed |
| session: `following`, MTP drafts (`tg/mtp.py`) | the next prompt token's embedding for the MTP block's KV | **yes** | the same: the token after a call can be an image's first |
| session: `load_state(..., history)` | a checkpoint's ids become the n-gram history and the copy history (`_text`) | **yes** (both above) | the same |
| session: copied drafts (`_text`) | proposes earlier ids as drafts | through the embedding | the same |
| batched steps' own embedding (`flash_batch.py`, `qwen4_batch.py`, the verify files) | embeds decode tokens and drafts | **yes** | never prompt ids: sampled and drafted tokens only |
| DFlash2 drafter (`tg/dflash.py`) | embeds the ids | **yes** | `--mmproj` is to refuse `--draft-model` (9.4, built in V3) |
| `/v1/completions` token lists | the client's ids go to the engine as they are | through all of the above | `Images.check` refuses ids from 2^24 up |

- **What V3 must do:**
  - The vision runner keeps identity ids wherever ids are compared (`begin`, `feed`, the checkpoints).
  - It maps them to 248056 in every call into the session: the tokens of `step` and `prefill`, `following`, and
    `load_state`'s history.
  - It asserts that no id from 2^24 up reaches the session. This is mandatory, not a safeguard: what the embedding
    reads for such an id is unknown (below).
- **Ids outside the vocabulary today:** a raw `/v1/completions` prompt can already send them, on every server.
  - `app.py` takes the list as `int(t)`, with no bound; negative ids pass too.
  - What the embedding then reads is unknown. tinygrad's lookup (`_embedding_fwd`) is written as a masked sum, which
    would give a zero row. But tinygrad's scheduler turns it into a gather for one token (`tg/mtp.py`), and whether
    that gather keeps the bound was neither checked nor run.
  - The n-gram hash stays within its table (a modulo), and the sampler skips the id.
  - This was there before V2, and V2 does not change it without `--mmproj`. It is an open item for the maintainer
    (17.6).
- **The tables, read from the files' headers:** all three have 248,320 rows of token embedding and of output.
  - Flash-Next `UD-Q4_K_XL` and Qwen4 `UD-Q8_K_XL` hold both as Q8_0.
  - Qwen4 `UD-Q4_K_XL` holds its embedding as IQ4_NL and its output as Q6_K. IQ4_NL is a codebook type, so
    `tg/embedding.py` reads that table's packed rows through the same lookup, then decodes them.

### 17.4 The 400 without `--mmproj` (decision 7)

- **The change** (`server/app.py`, its own commit), additive:
  - `create_app` takes a `media` handler, None by default. No existing call changes.
  - Without a handler, `/v1/chat/completions` refuses any media part in any role before rendering, with a 400 that
    says the server was started without `--mmproj`.
  - A part is media if its `type` says so (Qwen4's encoder goes by it) or if it holds an `image`, `image_url`,
    `video`, `video_url`, `audio`, `audio_url` or `input_audio` key (Flash-Next's template goes by keys).
  - With a handler, the handler builds the prompt (`MediaHandler.prompt`), and `/v1/completions` asks it about raw
    token lists (`MediaHandler.check`). V3 does not need to change `app.py` again.
  - `app.py` imports nothing of `ugollm.vision`, and is not hashed: no program key moves.
  - **Unchanged:** a content item that is a bare string, not a part, is not looked at. Flash-Next's template
    renders such an item as an image placeholder if it contains "image", without `--mmproj` as before V2. With the
    handler it is a 400 (17.2).
- **Who runs it:** every server, so every model: `server/serve.py`, `qwen4/serve.py`, `sessions/serve.py` and the
  sessions servers (`flash_serve.py`, `flash_verify_serve.py`, `qwen4_verify_serve.py`, `qwen4_batch_serve.py`).
- **GPU tests:** `tests/test_serve_gpu.py` is the one GPU test that goes through `app.py`: the OpenAI SDK checks
  against `ugollm serve` on the dev model, through a start that builds programs and one that loads them. It
  passed on 2026-12-11 with the three commits (58.7 s through the guard). The golden records drive the model, not the server, so they were not run.
- **The proof** (HANDOFF.md, 3.3), run on 2026-12-11.
  - Main (10257b5) and the change were each served from their own tree, one after the other, with the
    maintainer's production flags.
  - Each server loaded the same scratch copy of the saved sets, batched sets included. Nothing was built.
  - Each got `tools/agent_bench.py`'s 8 greedy steps, prompts of 4k to 23k tokens.
  - On the change's servers the replay ran first, then an image part and an audio part, each answered with the
    400.

  | File | Flags | Request lines | Per-request median prefill, main / change | Decode, main / change |
  |---|---|---|---|---|
  | Qwen4 `UD-Q4_K_XL` | `--sessions 8 --batch-verify` | **IDENTICAL**, 8 of 8 | 2,088 / 2,202 tok/s | 77.5 / 83.0 tok/s |
  | Qwen4 `UD-Q8_K_XL` | `--sessions 8 --batch-verify` | **IDENTICAL**, 8 of 8 | 1,892 / 1,893 tok/s | 55.2 / 55.2 tok/s |
  | Flash-Next `UD-Q4_K_XL` | `--draft-temperature 1 --sessions 4 --batch-verify` | the change's first start **differed** from request 1 on; its second start was **IDENTICAL**, 8 of 8, to both of main's | 1,131 and 1,100 / 1,112 and 1,114 tok/s | 57.1 and 56.8 / 57.3 and 56.9 tok/s |

  - **Flash-Next took four starts.**
    - The change's first start differed from main's from request 1 on. Request 1 had the same prompt and the same
      cached tokens; only its decode differed (drafts accepted, copied blocks), and with it the reply and every
      later prompt.
    - As HANDOFF.md says, main was replayed twice, and its two starts were identical.
    - The change was then replayed again, and that start was identical to both of main's.
    - So the change's code gave two different results from two starts (measured).
    - That this is the variation between starts that HANDOFF.md records, not the change, is inferred. The change
      builds the same prompt ids for text requests and takes no part in decoding.
    - Earlier cases on Flash-Next:
      - docs/04 records about 3 in 45 replays, parting late in long replies;
      - docs/07 records `UD-IQ4_XS` main's first start differing in its last request.
    - This one parted in request 1, in a 400-token reply. It is the first case recorded with
      `--sessions 4 --batch-verify`.
  - **Rates** vary between starts and prove nothing. They are given as the per-request medians of the server logs.
  - **Memory on Flash-Next:** its first start under the guard's default floor (8 GiB) was stopped by the watchdog
    at 7.5 GiB available. HANDOFF.md asks for `FLOOR_GIB=5` on this file with `--batch-verify`, and the later starts
    used it. Their lowest available memory was 7.2 to 7.5 GiB.

### 17.5 Host time per image

The host's share of an image request before the encoder: the data URL, decoding, sizing and resize (with the
content digest), normalisation, and the encoder's grid tables. The tables are the patches in merge order, the
rotary rows and the interpolated position table, with the code V1 built and checked (`ugollm.vision.grid`).

Measured on 2026-12-11 through the guard, with the GPU idle. Unaligned photo-like images (side + 37 by side + 29)
were resized down to the grid. Times are in ms, the median of 3:

| Tokens | Format | Bytes | URL | Decode | Resize | Normalise | Tables | Total | Encode (section 10) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 289 | PNG / JPEG | 572k / 98k | 0.6 / 0.1 | 3.4 / 1.3 | 3.2 | 0.4 | 11–12 | 20 / 16 | about 0.1 s at 256 |
| 1,089 | PNG / JPEG | 2.1M / 0.36M | 2.1 / 0.4 | 11.0 / 4.0 | 11.6 | 1.4 | 51 | 77 / 68 | 0.62 s at 1,024 |
| 4,225 | PNG / JPEG | 7.6M / 1.4M | 7.5 / 1.3 | 37.5 / 15.2 | 44.8 | 8.9 | 171 | 270 / 242 | 7.65 s at 4,096 |
| 16,256 | PNG / JPEG | 28M / 5.3M | 27 / 4.6 | 139 / 59 | 180 | 32 | 625 | 1,002 / 903 | 109 s at 16,384 |

- **The tables are most of it:** 60 to 75% of the host time at every size. They depend only on the grid, so V3
  builds the plan's cache by grid (9.2). A coding agent's screenshots repeat their grid.
- **Against the encode,** the host adds about 15–20% for the smallest images, 11–12% at about 1,000 tokens, 3–4%
  at about 4,000, and under 1% at the largest.
- **Under GPU load** the CPU clock falls to about a third after a few seconds. So these times may triple while the
  GPU serves other sessions (inferred from earlier measurements of host work, not measured here).
- Decoding and resizing run off the event loop; V3 decides where the tables are built.

### 17.6 What V2 leaves

- **An existing open item, for the maintainer:** `/v1/completions` passes token ids to the model without bounding
  them by the vocabulary (17.3), on every server, since before V2. Not changed unasked.
- **For V3:**
  - the mapping of identity ids to 248056 in every call into the session, and the assertion (17.3);
  - the cache of grid tables (17.5);
  - the M-RoPE positions of image tokens (9.2), which belong to the frame shift's runner;
  - releasing pictures from the registry;
  - refusing `--draft-model` with `--mmproj` (9.4).
- **For V5:** the host memory of an image is not measured.
  - A decoded image at Pillow's limit is about 0.5 GiB, before its resized and float32 copies. The largest resized
    image's float32 copy is 192 MiB.
  - Flash-Next `UD-Q4_K_XL` serves with about 7 GiB free at `--sessions 4 --batch-verify`, so admission must count
    it.
- **The JPEG gap** stays (17.1).

## 18. V3 results (2026-12-11)

V3 is done: `ugollm serve --mmproj` takes images on Qwen4-35B-A3B, one session. One line of V0's state gate was
missed, by a cause that was measured, and the maintainer restated it (decision 8, 18.3).
- **The references pass on both files** (18.2): `UD-Q4_K_XL` has llama.cpp's most likely token at 110 of 112
  positions, mean log-probability difference 0.031; `UD-Q8_K_XL` 112 of 112, 0.011. The gates are 102 of 112 and
  0.22, and 103 of 112 and 0.11. `board_4096`, which spans three calls, is within them on both.
- **The state gate** (18.3), on `two_images` and on a 17,862-token layout made by the tool, on both files, passes
  as restated by decision 8:
  - the first attention block's never-rotated dimensions are equal;
  - every slot's and block's rotated dimensions are within 1e-3 and 1e-6 plus the angle error the float32 table's
    rounding gives them, which the tool computes by replaying the run's writes and rotations. That angle (at most
    5.9e-4 rad) is under the table's own difference from llama.cpp's float32 angles at the frame's positions;
  - the deeper blocks are within 1.2× of "A in other calls";
  - every control fails as it must.

  Under V0's fixed lines the block keys missed 1e-6: 9.7e-6 on `two_images` and 2.4e-4 on the long layout. V3's
  rotation turns every key by the same two rows, which round as the float32 table's angles do, more at higher
  positions, where V0's probe turned each slot by its own rows.
- **Text through the vision runner** (18.4) is bit-identical to the session alone, logits and state, over 1,000
  tokens. A text request after an image starts over and equals a cold run bit for bit. A second turn that extends an
  image request runs only its new tokens.
- **The vision set** (18.5) builds in 101 to 126 s, takes 3.5 MB on `UD-Q4_K_XL` and 3.3 MB on `UD-Q8_K_XL`,
  loads in about 7 s, and gives the same numbers loaded as built.
- **The proofs of section 8** (18.6):
  - without `--mmproj`, the replay is IDENTICAL to main's on the three files with production flags, every saved
    set loaded;
  - with `--mmproj`, the text-only replay is IDENTICAL to main's single session on `UD-Q8_K_XL`. On `UD-Q4_K_XL`
    main's own three starts differ from each other, and the change's two starts are identical to each other and to
    main's third;
  - an image request through the server gives llama.cpp's 16 greedy tokens exactly, on both files;
  - the goldens were not run: they import nothing V3 changes (18.6).

### 18.1 What was built

- **`ugollm.vision.frame`** (host only): the frame of 9.5.
  - `Frame` holds the images the state holds (first slot, rows, columns). It gives each slot's llama.cpp position
    (t, h, w) and its frame position (the same plus the savings of the held images that start after it).
  - `components` maps each of the 32 rotary pairs to t, h or w as llama.cpp's IMROPE does (sections 11, 11, 10).
  - `rows` builds a slot's table row from the table's own rows: pair i's cos and sin come from the row of its
    component's position. A text slot's row is the table's row, bit for bit.
  - `stretches` and `next_call` cut a prompt into calls. An image's stretch runs from its first token to the next
    multiple of 4 after it (images that close to each other share one stretch), so the text programs always start
    on an indexer block. A slice of the engine may end among image tokens; one that ends in a stretch's tail runs on
    to its end (at most 3 tokens ahead).
- **`ugollm.vision.model.VisionModel`**: what images need on the device, made after the session's own set is loaded
  or built and saved (that set is not touched):
  - the encoder (V1), its programs now made through the vision set;
  - the image prefill program: the session's speculative prefill (`_prefill_mtp`) with a symbolic length up to a
    chunk, whose rows are the image's embeddings where a mask says so and token embeddings elsewhere;
  - the rotation program: tiles of 16,384 slots at a symbolic offset, over every attention block's keys (first 64
    dimensions, half), the MTP block's, and the indexer's block keys (float32). Each key is taken back with the
    table's row 0 and forward with row D (`tl_yarn.rerotated`), the same pair of rows for every slot;
  - row copies to and from the table (plain buffer copies, no program). A call with image tokens reads rows written
    for its slots from 4·⌊a/4⌋ on, and they are put back after it, in a `finally`.
- **`ugollm.vision.runner.VisionRunner`**, a `Qwen4Runner` with five methods copied:
  - `begin`: while the state holds an image, a prompt that does not extend what the state holds starts over (reuse
    is V6). It takes the prompt's pictures from the registry. What is wrong with the prompt's images is kept for
    `feed` to raise, since `begin` runs outside the engine's error handling;
  - `forget` also forgets the frame;
  - `_load`, `_run_prompt` and `feed` hand the session model ids: identity ids become 248056 in a call's tokens,
    the token after it and a checkpoint's history. An identity id in a text call is an error;
  - `_advance` runs each call `next_call` gives. Text goes through the session's own programs. Stretches go
    through `_image_call`, which encodes first, then joins the images that start in the call, rotates the keys
    cached before it by their savings, writes the window's rows, runs the call and puts the rows back. A failure
    after the rotation forgets the state.
- **`ugollm.vision.serve`**: `ugollm.qwen4.serve.main` copied, with the vision parts after the warm-up and the media
  handler. It refuses other models (Flash-Next is V4), `--sessions` above 1 and the batched modes (V5),
  `--draft-model`, `--yarn`, a missing mmproj file, and a merger whose width is not the model's.
- **`server/serve.py`**, in a commit of its own: `--mmproj`, and one dispatch before Qwen4's.
- **V2's leftovers:**
  - the identity ids' mapping and its assertion (above);
  - the grid tables, cached by grid (`Encoder.grid_tables`, at most 256 MiB, least recently used out);
  - the M-RoPE positions (`Frame`);
  - the registry, which counts each request's use of a picture; the runner claims it at `begin`;
  - `--draft-model`, refused.
- **The vision set** (`ugollm.tg.programs.Programs`, like the batched sets) lives in the directory `vision` of the
  program directory. Its key covers the session's key, the sources of `ugollm.vision` (hashed), the mmproj file
  and the shapes. Its root is the session, to which the vision parts are attached before it is restored. Paths are
  among the classes whose attributes it does not save: Python caches a path's parts in attributes after the set's
  snapshot, and a set that saved them could not be loaded (found by V3's first load).
- **`tools/vision_check.py`**: the checks below, on the runner a server builds, on a scratch program directory.
- **Tests (CPU):** `tests/test_vision_frame.py` (positions against llama.cpp's formula, rows against float64,
  stretches and calls, and the rotation program on a miniature session), `tests/test_vision_serve.py` (the
  refusals, the dispatch), and the registry's counts in `tests/test_vision_request.py`.

### 18.2 The references

`tools/vision_check.py refs`, 2026-12-11, through the guard, on scratch copies of main's saved sets (loaded). Each
prompt is fed as the engine feeds it, then llama.cpp's 16 greedy tokens are fed one at a time. At each position:
whether our most likely token is llama.cpp's, and the difference of the log-probabilities of llama.cpp's token.

**The gate**, set from the text records against the same llama.cpp (docs/05) before any image ran: the share of
positions with llama.cpp's top token at least the text record's less 5 points (107/112 and 108/112, so at least
102 and 103 of 112), and the mean difference at most twice the text record's (0.110 and 0.055).

`UD-Q4_K_XL` (110/112, mean 0.031, max 0.92: passed):

| Prompt | Tokens | Image tokens | Same top | Mean \|Δ log p\| | Max | Top-8 overlap | Encode s | Prefill s |
|---|---|---|---|---|---|---|---|---|
| `shapes_64` | 95 | 64 | 16/16 | 0.008 | 0.09 | 0.91 | 0.04 | 0.82 |
| `shapes_256` | 287 | 256 | 16/16 | 0.020 | 0.18 | 0.88 | 0.13 | 0.98 |
| `landscape_1024` | 1,055 | 1,024 | 16/16 | 0.034 | 0.27 | 0.90 | 0.59 | 1.81 |
| `board_4096` | 4,127 | 4,096 | 15/16 | 0.024 | 0.23 | 0.91 | 7.55 | 11.19 |
| `bars_4x3` | 799 | 768 | 16/16 | 0.054 | 0.57 | 0.84 | 0.52 | 1.64 |
| `site_crop` | 734 | 703 | 16/16 | 0.010 | 0.13 | 0.92 | 0.47 | 1.56 |
| `two_images` | 356 | 256 + 64 | 15/16 | 0.067 | 0.92 | 0.93 | 0.16 | 1.12 |

`UD-Q8_K_XL` (112/112, mean 0.011, max 0.26: passed):

| Prompt | Tokens | Image tokens | Same top | Mean \|Δ log p\| | Max | Top-8 overlap | Encode s | Prefill s |
|---|---|---|---|---|---|---|---|---|
| `shapes_64` | 95 | 64 | 16/16 | 0.006 | 0.06 | 0.90 | 0.14 | 1.50 |
| `shapes_256` | 287 | 256 | 16/16 | 0.012 | 0.16 | 0.94 | 0.55 | 1.59 |
| `landscape_1024` | 1,055 | 1,024 | 16/16 | 0.024 | 0.26 | 0.88 | 0.66 | 1.96 |
| `board_4096` | 4,127 | 4,096 | 16/16 | 0.007 | 0.07 | 0.91 | 7.83 | 11.56 |
| `bars_4x3` | 799 | 768 | 16/16 | 0.015 | 0.19 | 0.89 | 0.55 | 1.76 |
| `site_crop` | 734 | 703 | 16/16 | 0.007 | 0.05 | 0.91 | 0.46 | 1.70 |
| `two_images` | 356 | 256 + 64 | 16/16 | 0.009 | 0.11 | 0.93 | 0.14 | 1.28 |

- **The prompts' 7 rotations** took 15 and 14 ms in all.
- **Loaded and built agree:** with the vision set loaded instead of built, `shapes_64` and `board_4096` gave the same
  numbers to the last digit on both files.
- **The times are one run each, not speed claims** (rule 7; V7 measures speed). Prefill is the whole prompt fed
  through the runner, with its encode. The image program has a symbolic length, and tinygrad gives elementwise
  kernels no workgroup at a symbolic length, so its FFN gate runs several times slower than the static programs'
  (inferred from the kernels' launch shapes, not timed apart). `board_4096` takes 11.2 s, 7.6 s of it encoding.

### 18.3 The state gate

`tools/vision_check.py state`, 2026-12-11, on two layouts. A makes the same calls with every call's rows written at
llama.cpp's positions and no rotation. B is the production run, rotated back by the frame's total afterwards. The
deeper ratio is the largest over the blocks after the first.
- **`two_images`:** 356 tokens; images of 256 and 64 tokens two slots apart (one call), the first at slot 17.
- **`long`**, made by the tool, at the workload's positions:
  - 16,518 tokens of `HANDOFF.md`, `AGENTS.md` and this document, ending off the 4-slot grid;
  - `landscape_1024`'s image (1,024 tokens), then 39 tokens of text;
  - `shapes_256`'s image (256 tokens) at slot 17,579, then a question; 17,862 tokens in all.

  Each image's rotation spans two tiles of 16,384 slots, the second image's turns the first image's keys, and the
  positions reach 17,861.

| Run | First block: never-rotated dims | Rotated dims, worst slot | Block keys, worst block | Keys ratio | Block keys ratio | MTP keys ratio |
|---|---|---|---|---|---|---|
| Q4 `two_images`: B | **0** | 7.3e-4 | **9.7e-6** | 1.06 | 1.25 | 1.07 |
| Q8 `two_images`: B | **0** | 8.6e-4 | **9.7e-6** | 1.11 | 1.25 | 0.99 |
| Q4 `long`: B | **0** | 8.3e-4 | **2.4e-4** | 1.18 | 1.30 | 1.03 |
| Q8 `long`: B | **0** | 8.2e-4 | **2.4e-4** | 1.16 | 1.27 | 1.03 |
| Q4 `long`: A in other calls | 0.54 | 7.1e-2 | 2.6e-2 | 1.22 | 1.31 | 1.06 |
| Q8 `long`: A in other calls | 0.39 | 5.7e-2 | 2.2e-2 | 1.21 | 1.32 | 1.06 |
| Q4 `long`: image rows left as `<\|image_pad\|>` | 6.8 | 1.03 | 1.02 | 1.21 | 1.31 | 0.99 |
| Q4 `long`: the past not rotated | 0 | 1.39 | 1.32 | 84 | 135 | 2.8 |
| Q4 `long`: rows and columns swapped | 0 | 1.97 | 1.70 | 12.6 | 27.9 | 1.00 |
| Q4 `long`: image tokens at plain rows | 0 | 1.93 | 1.61 | 11.3 | 19.8 | 1.00 |
| V0's gate (15.1), `long` | 0 | 1e-3 | 1e-6 | ≤ 1.46 | ≤ 1.57 | ≤ 1.27 |

Against V0's fixed lines, as the first runs were judged:
- **Passed:** the never-rotated dimensions, every slot's rotated dimensions (worst 8.6e-4), and the deeper blocks.
  On `long` the deeper line is met as written, against this run's own "A in other calls" (1.2× of 1.22, 1.31 and
  1.06 on Q4; 1.21, 1.32 and 1.06 on Q8). On `two_images` that baseline is degenerate: its text before the image is
  17 tokens, and A in two calls was bit-identical to A. B is within 1.2× of V0's ratios there.
- **Every control fails,** in the first block (all) and in the deeper ratios (all but the pad rows). Q8's controls
  fail by the same margins (within 10% of Q4's). The MTP block keys' ratio, not in the table, catches the swapped and
  plain rows (2.3 to 2.5 against at most 1.03 for B).
- **Missed: the block keys' line,** 9.7e-6 and 2.4e-4 against 1e-6, on both files. What follows explains it; the
  gate restated by decision 8 (below) is met.

**Why the block keys miss.** V3's runner turns every cached key by D with the same two rows for every slot: back
with row 0 and forward with row D. A key written at position p then holds the angle fl(p·f) + fl(D·f), where
llama.cpp's position p + D gives fl((p + D)·f). The two differ by the float32 table's rounding of its angles,
which grows with the angle. V0's probe turned its keys back with each slot's own rows (old row p + D, new row p),
which undo the forward rotation exactly. That is why it measured 1.4e-7 and the gate says 1e-6.
- **The tool predicts each segment's angle error** from the table's own rows, after B's run. A key is written at its
  frame position at its call, turned by each later image's saving, and turned back by the total. The worst over the
  32 pairs, per segment of `long` (Q4; Q8's are the same to two digits):

| Segment of `long` | Half keys, worst slot | Block keys, worst block | Predicted angle: keys / block keys |
|---|---|---|---|
| Before image 1 (slots 0 to 16,517) | 5.2e-4 | 4.7e-6 | 6.5e-6 / 6.5e-6 |
| From image 1 | 8.3e-4 | 2.4e-4 | 5.9e-4 / 3.9e-4 |
| From image 2 | 8.2e-4 | 1.2e-4 | 4.9e-4 / 2.2e-4 |

  - Every measured block key is within its predicted angle. A rotated pair's relative error is at most its angle
    error.
  - Before image 1, two images turned the keys by 992 and 240, and the check turned them back by 1,232. So the
    angles are no longer a round trip of the same rows.
  - On `two_images`, the keys before the image, turned there and back by the same rows, are within 5.4e-8. Those
    from the image on are within 9.7e-6, against a predicted 1.5e-5.
  - The half keys stay within 1e-3, since half's step (4.9e-4) is the larger part.
- **The yardstick, at the same positions:**
  - our own table's angles differ from float64 (p times the frequency) by up to 9.1e-4 rad;
  - they differ from llama.cpp's float32 angles by up to 9.8e-4 rad. These are its running product in
    `ggml_mrope_cache_init` (`ggml-cpu/ops.cpp:6351–6418`, 6503), emulated on the host.

  The frame shift adds at most 5.9e-4 rad, under the table's own difference from llama.cpp's angles. A is itself
  that far from the reference.
- **At larger positions** (inferred from the formula, not run):
  - both grow with the angle, since half an ulp of the largest angle is about 3e-8 times the position: about 0.03 rad
    at the native context's end;
  - the half keys' line (8.3e-4 at 17.9k against 1e-3) would be missed from a few tens of thousands of positions on,
    by the same cause.

**Decision 8: the gate restated** (the maintainer, 2026-12-11; section 15.1). The other option was an exact
rotation with each slot's own rows, as V0's probe made them. The first restated runs measured the llama.cpp
yardstick at llama.cpp's positions, and `two_images` failed it: its llama.cpp positions stay under 60, while the
frame puts the same keys at up to 355, where float32 angles round about 8 times more coarsely. The yardstick is now
taken at the frame's positions (decided the same day). The prediction now replays the run's own writes and
rotations; two images in one call turn the past once, by their summed saving.

**Under the restated gate**, 2026-12-11, both layouts pass on both files, and every control fails:

| Layout | Frame's added angle, worst | Table vs llama.cpp, at the frame's positions | At llama.cpp's positions | One float32 ulp, largest frame angle | B |
|---|---|---|---|---|---|
| `long` (positions to 17,861) | 5.9e-4 | 9.8e-4 | 9.8e-4 | 2.0e-3 | PASS on Q4 and Q8 |
| `two_images` (positions to 355) | 1.5e-5 | 1.8e-5 | 2.2e-6 | 3.1e-5 | PASS on Q4 and Q8 |

- Every segment's measured slots and blocks are within 1e-3 and 1e-6 plus their predicted angle (the tables
  above).
- The deeper line is met against `long`'s own "A in other calls", and against V0's ratios on `two_images`.
- **`long` varies from one process to the next,** unlike `two_images`, which was bit-identical across processes.
  The runs above are the second of each file. Their keys / block keys / MTP keys ratios were 1.19 / 1.33 / 1.04 on
  Q4 (A in other calls 1.21 / 1.33 / 1.05) and 1.24 / 1.37 / 1.07 on Q8 (1.19 / 1.31 / 1.05). The first runs'
  ratios are in the first table. B stays within 1.05× of its own run's A in other calls. The cause is taken to be
  Qwen4's variation between starts (18.6), inferred, not traced.
- The cost the gate accepts: on a short prompt with large images, the frame's keys round more than llama.cpp's own
  (1.5e-5 rad on `two_images`), as any float32 table does at the frame's positions.

### 18.4 Text through the vision runner, and reuse

- **Bitwise:** 1,000 tokens of `AGENTS.md` through the vision runner's image program, against the session's own
  symbolic program at the same length: logits and every cache bit-identical, on both files.
- **A text request after an image request,** sharing its first tokens (the system prompt): the state holds rotated
  keys, so the runner starts over (0 tokens reused). Its logits equal a cold run's bit for bit, on both files.
- **A second turn that extends an image request** (the image prompt, 8 generated tokens, then 25 new ones): 103 of
  128 tokens reused, the same top token as a cold run of the whole, KL 3.5e-6 on `UD-Q4_K_XL` and 2.9e-4 on
  `UD-Q8_K_XL`. The cold run makes other calls, so the two differ by rounding.
- **The registry** holds no picture after the checks: each was claimed by the prompt that brought it.

### 18.5 The vision set: build time, disk, load

`UD-Q4_K_XL` and `UD-Q8_K_XL`, 2026-12-11, by `tools/vision_check.py`, each built into an empty `vision` directory,
on a copy of the shared tinygrad kernel cache:

| File | Built in | Encoder | Image prefill | Rotation | On disk | Loaded in |
|---|---|---|---|---|---|---|
| `UD-Q4_K_XL` | 110.5 s | 8.8 s | 95.8 s | 0.5 s | 3.5 MB | 7.4 s |
| `UD-Q8_K_XL` | 103.5 s | 8.8 s | 89.7 s | 0.4 s | 3.3 MB | 6.6 s |

- **V3's first build,** before its kernels were in that copy, took 125.5 s (rotation 6.4 s).
- **Most of the build is the image prefill program** (87 to 101 s). What takes that time with its kernels in the
  cache is not measured apart. With an empty kernel cache the encoder's programs took 4.2 to 4.9 minutes
  (section 10).
- **A server's first start with `--mmproj`** (18.6) built the same set, under the same key as the tool's: 110.7 s
  on `UD-Q4_K_XL` and 101.1 s on `UD-Q8_K_XL`, saved in 0.1 s. The next start loaded it in 7.7 s.
- **The text sets load as they are:** the base set's key is unchanged by V3, and every run loaded main's sets.

### 18.6 The proofs of section 8

HANDOFF.md, 3.3, on 2026-12-11. Main before V3 (d5b690c, a worktree run with main's venv) against the change (main
with V3's commits), one server at a time, on one scratch copy of main's saved sets (`programs-qwen4` and
`programs`, `verify/` included). Each server took the 8 greedy requests of `tools/agent_bench.py`.

| File | Flags | Request lines |
|---|---|---|
| Qwen4 `UD-Q4_K_XL` | `--sessions 8 --batch-verify` | IDENTICAL |
| Qwen4 `UD-Q8_K_XL` | `--sessions 8 --batch-verify` | IDENTICAL |
| Flash-Next `UD-Q4_K_XL` | `--draft-temperature 1 --sessions 4 --batch-verify` | IDENTICAL |
| Qwen4 `UD-Q8_K_XL` | one session; the change with `--mmproj` | IDENTICAL |
| Qwen4 `UD-Q4_K_XL` | one session; the change with `--mmproj` | main's 3 starts differ from each other; the change's 2 starts equal each other and main's third |

- **Saved sets:** every server loaded main's base set, and the batched ones their `verify/` sets. None built any.
- **Qwen4 `UD-Q4_K_XL`, one session:** main's starts part from request 4 or 5 on, by a cycle or a few accepted
  drafts, then in output. This is the variation between starts that HANDOFF.md records. The change's lines equal
  one of main's starts, so no difference is left to the change.
- **The image request** after each `--mmproj` replay: `shapes_64` through `/v1/chat/completions`, greedy,
  16 tokens. Its reasoning text is llama.cpp's 16 tokens exactly, on both files. The first two requests sent a
  system turn of their own, which Qwen4's chat format adds anyway: 108 prompt tokens instead of 95, and the same
  16 tokens. The third sent none: 95 tokens, as llama.cpp's.
- **Memory** (`FLOOR_GIB=10`): the lowest free memory with `--mmproj` was 40.2 GiB on `UD-Q4_K_XL` and 26.7 GiB on
  `UD-Q8_K_XL`, against 45.3 and 31.3 GiB for main's single session.
- **The goldens were not run.** The golden tests (`tests/test_model.py`, `tests/test_qwen4_gpu.py`) import
  neither `ugollm.server.serve` nor `ugollm.vision`, the only places V3 changes. Of the GPU tests, only
  `tests/test_serve_gpu.py` runs the changed `server/serve.py` (it starts `ugollm serve`), and
  `tests/test_kernels.py` and `tests/test_programs.py` import its unchanged `find_mtp`. They were not run either.
  The replays above run `server/serve.py`'s `main` on all three files. The vision tests are CPU tests.
- **The CPU suite:** 437 passed, with ruff, the format check and mypy, before the commits.

### 18.7 What V3 leaves

- **Positions beyond the long layout's 17,861** were not run. The restated gate scales with them (inferred: about
  0.03 rad of rounding at the native context's end, for the frame and for any float32 table alike).
- **For V5:** a request that never starts (refused by a full queue, cancelled or timed out while waiting) leaves its
  pictures' counts in the registry, and their pixels with them. They are to be freed when the engine drops a
  request.
- **Not V3's:** Qwen4's single session varies from start to start (18.6), on main as before.
- **For V6:** a prompt that does not extend the state starts over when the state holds an image.
- **For V7:** the image program's symbolic length (18.2).
- **For V4:** Flash-Next, copied where it differs (done, section 19).

## 19. V4 results (2026-12-11)

V4 is done: `ugollm serve --mmproj` takes images on Qwen3.8-Flash-Next `UD-Q4_K_XL`, one session, through
`ugollm.vision`'s parts unchanged.
- **The references pass** (19.2): llama.cpp's most likely token at 111 of 112 positions, mean log-probability
  difference 0.021. The gate, set before any image ran on Flash-Next, is 103 of 112 and 0.084. `board_4096`, which
  spans three calls, is 16 of 16.
- **The state gate** (19.3), as decision 8 restated it, passes on `two_images` and on the tool's long layout
  (17,891 tokens), and every control fails. On Flash-Next, "A in other calls" is a real baseline on both layouts:
  its longer system turn puts text before the first image.
- **Text through the vision runner** (19.4) is bit-identical to the session alone, logits and state. A text request
  after an image starts over and equals a cold run bit for bit; a second turn that extends an image request runs
  only its new tokens.
- **The vision set** (19.5) builds in 140 s, takes 3.8 MB, loads in 12 s, and reads the session's rotary table by
  its place, not a copy.
- **The proofs of section 8** (19.6):
  - without `--mmproj`, the replay is IDENTICAL to main's on the three files with production flags, every saved
    set loaded;
  - with `--mmproj`, Flash-Next's text-only replay is IDENTICAL to main's single session, over two starts of each,
    and Qwen4's runs through V4's dispatch equal V3's;
  - an image request through the server gives llama.cpp's 16 greedy tokens exactly, on the three files;
  - the goldens were not run: they import nothing V4 changes.
- **Qwen4's vision path is untouched:** V4's code lives in `ugollm.vision_flash`, outside `ugollm.vision`, whose
  sources key the vision sets. Qwen4's vision keys did not move, and its next start with `--mmproj` loads the set
  V3 built.

### 19.1 What was built

- **`ugollm.vision_flash.runner.FlashVisionRunner`**, a subclass of `ugollm.vision.runner.VisionRunner`:
  - `VisionRunner` derives from `Qwen4Runner`, which changes two of `UpstreamRunner`'s methods, `__init__` and
    `warmup`. Here both are `UpstreamRunner`'s again: an `UpstreamSession` with the MTP block from its own file, and
    the warm-up a Flash-Next server without `--mmproj` runs. `VisionRunner`'s attributes are copied after it.
  - Its other methods are `VisionRunner`'s as they are: they are `UpstreamRunner`'s with the identity ids kept from
    the session, the same on both models.
  - `attach` adds one step. `VisionModel` takes the rotary table from the session's `_rope`, which `Qwen4Session`
    makes and `UpstreamSession` has not. On Flash-Next the 13 attention blocks (12 and the MTP block's) read one
    table (section 15.1); `attach` finds it among them, asserts that it is one buffer, and gives it to the session
    under that name. `UpstreamSession` never reads `_rope`, and its attributes are not program state.
- **`ugollm.vision_flash.serve`**: the generic path of `server/serve.py` (the one a Flash-Next server without
  `--sessions` takes), copied, with the vision parts after the warm-up as `ugollm.vision.serve` adds them.
  - `make_runner` gives the runner what that path gives `UpstreamRunner`: `ARCH_CHUNK`, `ARCH_DRAFTS`, `ARCH_COPY`,
    `ARCH_EXTEND`, the MTP file `find_mtp` picks, the native context and the program directory, and after it the
    extend gate, the trace and the draft temperature. `beam` sets `JITBEAM` from `ARCH_BEAM` before tinygrad loads.
  - It refuses other models (Qwen4-35B-A3B goes to `ugollm.vision.serve`), `--sessions` above 1 and the batched
    modes (V5), `--draft-model`, `--yarn`, a context above the native one, no MTP block, and a missing mmproj file;
    `VisionModel` refuses a merger whose width is not the model's.
- **`server/serve.py`**: the `--mmproj` dispatch splits by model. Qwen4-35B-A3B goes to `ugollm.vision.serve` as
  in V3; any other model goes to `ugollm.vision_flash.serve`, which serves Flash-Next and refuses the rest.
- **Not in `ugollm.vision`.** Section 8 put new code there "so no existing program key moves". At V4, Qwen4's
  vision key is an existing key, and it hashes every source file of `ugollm.vision`. So V4's files are a package
  of their own, which no program key hashes. What they do shapes no program: the programs are `ugollm.vision`'s,
  keyed on its sources and on the session's key.
- **`tools/vision_check.py`** takes Flash-Next. It builds the runner with `make_runner` from the arguments
  `ugollm serve MODEL --mmproj FILE --program-cache DIR` parses to, so the check runs what a server runs. Flash-Next
  has its own references gate and V0 ratios (19.2, 19.3). The long layout takes its chat turns from the model's
  `two_images` reference, which leaves Qwen4's layout as it was: rerun on `UD-Q8_K_XL` with the changed tool, it
  has V3's first image slot (16,518) and positions (to 17,861), B passes and every control fails.
- **Tests (CPU),** `tests/test_vision_flash.py`:
  - the refusals;
  - the dispatch: Flash-Next with `--mmproj` to `ugollm.vision_flash.serve`, Qwen4 to `ugollm.vision.serve`, and
    Flash-Next without it to the path it took before;
  - `make_runner`'s arguments equal those `server/serve.py` gives `UpstreamRunner` for the same file and flags
    without `--mmproj`, at production's settings and two others;
  - the runner's class: every method `Qwen4Runner` defines is replaced by `UpstreamRunner`'s, the others are
    `VisionRunner`'s, and `__init__` sets `VisionRunner`'s attributes.

### 19.2 The references

`tools/vision_check.py refs`, 2026-12-11, through the guard, on a scratch copy of main's saved set (loaded) and the
vision set loaded.

**The gate**, set by V3's rule before any image ran on Flash-Next: Flash-Next's stored `UD-Q4_K_XL` record scores
108 of 112 same top token against llama.cpp v1.1.1, mean log-probability difference 0.0418 (docs/05, Q1). So at
least 103 of 112, and at most 0.084. Its record with 2,048-token calls scores 105 to 106 of 112 and 0.051 against
b12675 (docs/04); the result passes either line.

`UD-Q4_K_XL` (111/112, mean 0.021, max 0.63: passed):

| Prompt | Tokens | Image tokens | Same top | Mean \|Δ log p\| | Max | Top-8 overlap | Encode s | Prefill s |
|---|---|---|---|---|---|---|---|---|
| `shapes_64` | 125 | 64 | 16/16 | 0.021 | 0.12 | 0.91 | 0.05 | 1.51 |
| `shapes_256` | 317 | 256 | 16/16 | 0.021 | 0.15 | 0.91 | 0.17 | 1.70 |
| `landscape_1024` | 1,085 | 1,024 | 16/16 | 0.020 | 0.17 | 0.92 | 0.66 | 2.86 |
| `board_4096` | 4,157 | 4,096 | 16/16 | 0.012 | 0.15 | 0.88 | 14.09 | 20.11 |
| `bars_4x3` | 829 | 768 | 15/16 | 0.044 | 0.63 | 0.88 | 0.73 | 2.74 |
| `site_crop` | 764 | 703 | 16/16 | 0.018 | 0.10 | 0.93 | 0.90 | 2.86 |
| `two_images` | 386 | 256 + 64 | 16/16 | 0.014 | 0.12 | 0.91 | 0.18 | 2.67 |

- **Flash-Next's prompts are 30 tokens longer** than Qwen4's: its chat format's default system turn ("Reasoning
  effort is set to xhigh. Please think carefully…") is longer.
- **`board_4096`'s encode took 14.1 s,** against 7.6 s on Qwen4 `UD-Q4_K_XL` (18.2), with the same encoder and the
  same image. Not looked into. Encode time is not gated.

### 19.3 The state gate

`tools/vision_check.py state`, 2026-12-11, with the gate of section 15.1 as decision 8 restated it, on the loaded
vision set. A, B and the controls are those of 18.3.
- **`two_images`:** 386 tokens; images of 256 and 64 tokens in one call, the first at slot 46.
- **`long`:** the documents, `landscape_1024`'s image at slot 16,546, text, `shapes_256`'s image, a question;
  17,891 tokens, positions up to 17,890.

| Run | First block: never-rotated dims | Rotated dims, worst slot | Block keys, worst block | Keys ratio | Block keys ratio | MTP keys ratio |
|---|---|---|---|---|---|---|
| `two_images`: B | **0** | 5.2e-4 | 4.5e-6 | 0.87 | 1.28 | 6.92 |
| `two_images`: A in other calls | 0.0039 | 5.0e-4 | 4.2e-4 | 0.85 | 1.25 | 6.81 |
| `long`: B | **0** | 5.5e-4 | 1.4e-4 | 0.97 | 1.21 | 5.89 |
| `long`: A in other calls | 0.18 | 2.4e-2 | 7.9e-3 | 0.99 | 1.21 | 5.71 |
| `long`: image rows left as `<\|image_pad\|>` | 8.2 | 1.7 | 1.6 | 1.24 | 1.38 | 6.59 |
| `long`: the past not rotated | 0 | 1.3 | 1.3 | 70.3 | 88.5 | 29.3 |
| `long`: rows and columns swapped | 0 | 0.89 | 1.0 | 20.4 | 38.4 | 5.72 |
| `long`: image tokens at plain rows | 0 | 1.3 | 1.3 | 8.37 | 10.7 | 5.80 |

The first block's rotated lines, per segment: measured, and the gate (1e-3 or 1e-6 plus the predicted angle).

| Layout | Segment | Worst slot | Its gate | Worst block | Its gate |
|---|---|---|---|---|---|
| `two_images` | before image 1 | 3.9e-4 | 1.0e-3 | 2.6e-6 | 9.9e-6 |
| `two_images` | from image 1 | 5.0e-4 | 1.0e-3 | 3.2e-6 | 1.3e-5 |
| `two_images` | from image 2 | 5.2e-4 | 1.0e-3 | 4.5e-6 | 1.6e-5 |
| `long` | before image 1 | 4.9e-4 | 1.0e-3 | 3.5e-6 | 7.5e-6 |
| `long` | from image 1 | 5.5e-4 | 1.7e-3 | 1.4e-4 | 6.0e-4 |
| `long` | from image 2 | 5.1e-4 | 1.2e-3 | 5.4e-5 | 2.3e-4 |

- **The predicted angle stays under the yardstick:** at most 1.5e-5 rad on `two_images` against 1.8e-5 (our table
  against llama.cpp's float32 angles at the frame's positions), and 7.1e-4 on `long` against 9.8e-4.
- **The deeper line** is met against each run's own "A in other calls" (1.2× of it). On Flash-Next that baseline is
  not degenerate on `two_images` either: 46 tokens come before the first image token, and A in two calls differs
  from A.
- **The MTP keys' ratio is near 6 in every run,** A's own included, as V0 found (section 15.1).
- **Every control fails** in the first block. The pad rows pass the deeper line, as on Qwen4; the others fail it
  too.
- **Under V0's fixed lines** the block keys would miss 1e-6, as on Qwen4 (18.3).

The `two_images` controls fail by the same margins (first block: 0.78 to 1.48 in the rotated dimensions, 7.2 in the
never-rotated ones for the pad rows).

### 19.4 Text through the vision runner, and reuse

- **Bitwise:** 1,000 tokens of `AGENTS.md` through the image program, against the session's own symbolic program
  at the same length: logits and every cache bit-identical. This is the run that built the vision set.
- **A text request after an image request,** sharing its first tokens: the runner starts over (0 tokens reused),
  and its logits equal a cold run's bit for bit.
- **A second turn that extends an image request:** 133 of 158 tokens reused, the same top token as a cold run of the
  whole, KL 3.0e-3. The cold run makes other calls, so the two differ by rounding.
- **The registry** holds no picture after any of the three runs.

### 19.5 The vision set: build time, disk, load

`tools/vision_check.py`, 2026-12-11, into an empty `vision` directory, on the copy of the shared tinygrad kernel
cache V3 used (which holds Qwen4's encoder kernels):

| File | Built in | Encoder | Image prefill | Rotation | On disk | Loaded in |
|---|---|---|---|---|---|---|
| Flash-Next `UD-Q4_K_XL` | 140.2 s | 10.3 s | 116.1 s | 5.7 s | 3.8 MB | 11.5 to 11.6 s |

- **The table is read by its place.** The set's manifest lists no buffer saved with its contents. Had the table not
  been found among the session's objects, it would have been saved by value (68 MB, under the limit), and a loaded
  set would read a copy that the row writes never reach. The state check with its controls ran on the loaded set.
- **A first start on the maintainer's kernel cache was not measured.** V3's and V4's runs used a copy of it, so the
  kernels they built are not in it. The encoder's kernels alone took 4.2 to 4.9 minutes with an empty cache
  (section 10), so that first start can take several minutes more than 140 s (inferred).
- **Memory** (`FLOOR_GIB=8`): the lowest free memory was 10.4 GiB while the set was built, 12.6 to 12.7 GiB in the
  checks.

### 19.6 The proofs of section 8

HANDOFF.md, 3.3, on 2026-12-11. Main before V4 (137f781, a worktree run with main's venv) against the change (main's
tree with V4's files), one server at a time, on scratch copies of main's saved sets (`programs-qwen4` and
`programs`, `verify/` included). Each server took the 8 greedy requests of `tools/agent_bench.py`.

| File | Flags | Request lines |
|---|---|---|
| Qwen4 `UD-Q4_K_XL` | `--sessions 8 --batch-verify` | IDENTICAL |
| Qwen4 `UD-Q8_K_XL` | `--sessions 8 --batch-verify` | IDENTICAL |
| Flash-Next `UD-Q4_K_XL` | `--draft-temperature 1 --sessions 4 --batch-verify` | IDENTICAL, and to V3's main lines |
| Flash-Next `UD-Q4_K_XL` | one session, `--draft-temperature 1`; the change with `--mmproj` | main's two starts and the change's two: all four IDENTICAL |
| Qwen4 `UD-Q8_K_XL` | one session; the change with `--mmproj` | IDENTICAL to V3's main and `--mmproj` runs |
| Qwen4 `UD-Q4_K_XL` | one session; the change with `--mmproj` | IDENTICAL to V3's two `--mmproj` starts and to main's third start (main's three differ, 18.6) |

- **Saved sets:** every server loaded main's base set, and the batched ones their `verify/` sets.
  - Flash-Next's first start with `--mmproj` built its vision set in 137.7 s, under the tool's key
    (`a297172bbf26e5f0`), and saved it in 0.8 s. The second start loaded it in 12.1 s.
  - Qwen4's servers loaded V3's vision sets under V3's keys (`0d23d6e2f7052d10`, `25002ad2a46aebe6`): V4 moved no
    Qwen4 key.
- **The Qwen4 runs with `--mmproj`** were compared with V3's lines, not with new runs of main. Of what Qwen4 runs,
  V4 changes only the model test in the `--mmproj` dispatch.
- **The image request** after each `--mmproj` replay: `shapes_64` through `/v1/chat/completions`, greedy, 16 tokens,
  no system message. Its reasoning text is llama.cpp's 16 tokens exactly on the three files. The prompt is 125
  tokens on Flash-Next (its chat format adds its system turn) and 95 on Qwen4, as llama.cpp's.
- **Memory:** Flash-Next one session (`FLOOR_GIB=8`): the lowest free memory was 11.2 GiB at the first start with
  `--mmproj` (the vision set built) and 13.1 GiB at the second, against 15.2 GiB for main's single session.
  Qwen4 with `--mmproj` (`FLOOR_GIB=10`): 27.9 GiB on `UD-Q8_K_XL`, 41.1 GiB on `UD-Q4_K_XL`.
- **The goldens were not run.** The golden tests (`tests/test_model.py`, `tests/test_qwen4_gpu.py`) import neither
  `ugollm.server.serve` nor `ugollm.vision_flash`. Of the GPU tests, only `tests/test_serve_gpu.py` runs the changed
  `server/serve.py`, whose change is under `--mmproj`; it was not run either. The replays above run
  `server/serve.py`'s `main` on all three files.
- **The CPU suite:** 444 passed, with ruff, the format check and mypy.

### 19.7 What V4 leaves

- **For V5:** both models' sessions with images; Flash-Next's production runs `--sessions 4 --batch-verify`, where
  memory is smallest (about 7 GiB free, HANDOFF.md, 2.6). With it, the check V0 left to V4 (section 15.1, "In
  sessions"): batched cycles read the table between image calls, which only sessions run.
- **`ugollm.vision.serve`'s texts still say Flash-Next comes next** (its module docstring, and its refusal of other
  models, which the dispatch no longer sends there). Changing them moves Qwen4's vision key; left for V8, with the
  maintainer's approval.
- **The encode time on Flash-Next** (19.2) is about twice Qwen4's at 4,096 tokens, not looked into.
- **Not V4's:** the items 18.7 gives V5 to V7.

## 20. V5 results (2026-12-11 to 2026-12-12)

V5's checks passed: `ugollm serve --mmproj` takes images at the production flags, `--sessions 8 --batch-verify` on
Qwen4-35B-A3B and `--draft-temperature 1 --sessions 4 --batch-verify` on Qwen3.8-Flash-Next. One finding needs the
maintainer's decision (20.6): with `--mmproj`, the sessions' positions fall below the native context on Flash-Next
`UD-Q4_K_XL` and Qwen4 `UD-Q8_K_XL`.
- **On a session other than the first** (20.2), every check of V3 and V4 gives V3's and V4's numbers: the references
  (111/112, 110/112, 112/112), the state gate on `two_images` and on the long layout (not run on `UD-Q8_K_XL`) with
  every control failing, text through the image program bit for bit, and reuse.
- **Image calls between batched cycles** (20.2, `beside`): two text sessions, the first among them, decode in
  batched cycles between an image session's calls of the long layout (9 calls, two of them rotating 16,384 slots of
  the past). Their rows equal, bit for bit, the same schedule's without the image calls, on the three files; the
  image session's logits equal those of its calls run alone.
- **At the server** (20.4): the agent replay with image requests beside it (`max_tokens` 1, never decoding; on
  Flash-Next 57, 8 of them 16,384-token images, and 60 on the committed code; 409 on Qwen4 `UD-Q4_K_XL`, 60 on
  `UD-Q8_K_XL`): the replay's request lines are IDENTICAL to main's on the three files. Every image reply is the
  token the runner gives alone, and a 16-token image request after each replay is llama.cpp's 16 tokens.
- **Admission counts an image's memory** (20.3), measured: an encode of a 16,384-token image took 4.5 GiB on
  Flash-Next, 2.6 GiB of it the host's grid tables. Those are now made a band of rows at a time, bit for bit the same
  (`ugollm.vision_sessions.grid`): the encode takes 2.6 GiB, and four 16,384-token requests sent at once with two
  text requests all finish, one encode at a time, the machine's free memory at least 8.7 GiB, on the committed code
  too.
- **The vision set** (20.5) is built by a sessions server in 135 s under the key a single-session server uses, and
  loads in both.
- **Without `--mmproj`** (20.7) the replay is IDENTICAL to main's on the three files at production flags.

### 20.1 What was built

All in `ugollm.vision_sessions`, a package of its own for the reason V4's is (19.1): Qwen4's vision key hashes every
source of `ugollm.vision`, and V3's and V4's vision sets load unchanged in a sessions server. Nothing a server
without `--mmproj` runs is changed, except the dispatch.
- **`serve`**: `make` is each model's production server copied (`ugollm.sessions.qwen4_verify_serve`,
  `flash_verify_serve`) up to the engine, with two changes. The sessions' runners are the vision ones, made over the
  same plain runner and sessions and handed to the batched programs. And once the batched programs are loaded and
  what they take is measured, `_vision` adds the vision parts:
  - made on the first session as `ugollm.vision.serve` makes them, their set loaded or built and saved under the
    same key;
  - checked (`programs.check`): the programs holding the session's own buffers are the image prefill and the
    rotation; they hold no other session's buffer and nothing outside the shared places; every read of a place
    backed on demand is by an attention kernel (`READERS`), the rotation aside, which reads and writes whole tiles;
    the pool's step and length are whole tiles (16,384 positions, the rotation's tile);
  - copied for every session (`programs.Copies`, as `ugollm.sessions` copies the model's programs: one arena a
    program, shared by the sessions' copies);
  - what they take of the machine's memory is taken from the sessions' positions, as for the batched programs.
  It refuses other models, `--batch`, `--sessions` without `--batch-verify`, a DFlash2 drafter, YaRN, a context past
  the native one, no MTP drafts, and a missing mmproj file.
- **`runner`**: `VisionSessionRunner` (Qwen4) is `ugollm.sessions.qwen4.SessionRunner` before
  `ugollm.vision.runner.VisionRunner`; `FlashVisionSessionRunner` is `ugollm.sessions.flash.SessionRunner` before
  `FlashVisionRunner`. `Seeing`, before both:
  - `_hold` hands the vision programs this session's copies every time (`Contexts.activate` returns early for the
    session it holds, and batched cycles switch sessions too);
  - `_image_call` refuses a call whose rotation would reach a tile the session has not backed: a kernel that touches
    an unbacked position faults the GPU that drives the display;
  - `feed` drops the prompt's embeddings and pictures once it is fed;
  - `encoding` and `encode_peak`: what an encode takes (20.3).
- **`engine`**: each model's engine of batched cycles, with `Seeing` before it:
  - before a call that encodes, room for the encode beside the sessions' positions: within the positions' budget and
    above the machine's floor (8 GiB). When short, idle sessions give their positions up, the one idle longest first;
    a request that still finds no room waits while others run, and ends with an error that says so when it runs
    alone. Each estimate is logged;
  - a request with images is refused (429) when the machine is already under its floor as it arrives, and its
    pictures freed. A picture holds its pixels, 3 KiB an image token, from the media handler until its prompt is
    fed; the queue holds 16 requests beyond those running. So the waiting requests' pictures take at most what was
    free above the floor, and the pictures of the requests that arrive while one is checked;
  - the pictures of a request that never starts (refused, cancelled or timed out while waiting) are counted off the
    registry (18.7).
- **`grid`**: the encoder's grid tables with a smaller host peak (20.3), installed on the sessions' encoder.
- **`server/serve.py`**: `--mmproj` with `--sessions` above 1, `--batch` or `--batch-verify` goes to
  `ugollm.vision_sessions.serve`, for both models; without them, as in V4.
- **`tools/vision_check.py --sessions N`** builds the sessions, runners, batched programs and vision parts with
  `ugollm.vision_sessions.serve.make`, and runs the checks on session `--session` (1 by default), backed before each
  call as the engine backs it. Its new check, `beside`, is described in 20.2.
- **Tests (CPU),** `tests/test_vision_sessions.py`: the refusals; the dispatch; the runners made with the production
  server's settings; the classes' method order and attributes; each session's own frame; `Seeing`'s methods;
  `encoding` and `encode_peak` against the measured peaks; the refusal under the floor; the registry's count-off;
  the room for an encode; the banded tables equal `ugollm.vision.grid.positions` bit for bit on seven grids.

### 20.2 The checks on a session other than the first

`tools/vision_check.py --sessions N`, 2026-12-11, on session 1 (the vision parts are made on session 0), on scratch
copies of V4's program directories (every set loaded), through the guard. These ran before the banded grid tables;
the tables are the same bit for bit (20.3), and a 16,384-token image's 16-token reply is the same text with either.

| File | Sessions | Refs: same top, mean, max | State gate, `two_images` | Long layout | Bitwise | Reuse |
|---|---|---|---|---|---|---|
| Flash-Next `UD-Q4_K_XL` | 4 | 111/112, 0.021, 0.63 | B passes, 4 controls fail | B passes, 4 controls fail | identical | 133 of 158 reused, KL 3.0e-3 |
| Qwen4 `UD-Q4_K_XL` | 8 | 110/112, 0.031, 0.92 | B passes, 4 controls fail | B passes, 4 controls fail | identical | 103 of 128 reused, KL 3.5e-6 |
| Qwen4 `UD-Q8_K_XL` | 8 | 112/112, 0.011, 0.26 | B passes, 4 controls fail | not run | identical | 103 of 128 reused, KL 2.9e-4 |

- **The references are V3's and V4's** (18.2, 19.2), to the digits shown. The one miss on Flash-Next is
  `bars_4x3`'s first token, a near tie in llama.cpp's own run ("Thinking" −0.53 against "The" −0.92), as alone.
- **The state gate's numbers are V3's and V4's.** Flash-Next's long layout: worst slot 5.6e-4, worst block 1.4e-4
  (19.3: 5.5e-4, 1.4e-4). Qwen4 `UD-Q4_K_XL`'s: 8.3e-4 and 2.4e-4, as V3's (18.3); the deeper ratios 1.18, 1.32
  and 1.05 (V3: 1.18, 1.30 and 1.03).
- **`beside`**, the check V0 left for sessions (15.1, "In sessions"): an image session feeds an image prompt in calls
  of a chunk, as the engine feeds it, and after each call two text sessions (session 0, where the vision parts were
  made, and session 2) take 4 batched cycles. Three runs of the same schedule: with both, without the image calls,
  and without the cycles.

| File | Image prompt | Calls | Cycles | Text tokens | Text rows without the image calls | Image logits without the cycles |
|---|---|---|---|---|---|---|
| Flash-Next `UD-Q4_K_XL` | `board_4096` | 3 | 3 | 12 | identical | identical |
| Flash-Next `UD-Q4_K_XL` | long layout, 17,891 tokens | 9 | 36 | 180 | identical | identical |
| Qwen4 `UD-Q4_K_XL` | long layout, 17,862 tokens | 9 | 36 | 142 | identical | identical |
| Qwen4 `UD-Q8_K_XL` | long layout, 17,862 tokens | 9 | 36 | 137 | identical | identical |

  The long layout's image calls write the table's rows and put them back, and two of them rotate the 16,384 slots
  before them (19.3). (The first `board_4096` run took one cycle a call and text sessions 2 and 3; the check was
  then made to take session 0 and 4 cycles.)

### 20.3 Admission: the encoder's memory

A sessions server admits an encode against the machine's free memory above its floor, which on Flash-Next at four
sessions is about 4.5 to 5 GiB. `Seeing.encoding` first counted the encoder's state, the tokens and three copies of
the pixels: 2.2 GiB for a 16,384-token image. In the first replay with such images beside it (20.4) the machine's
free memory fell to 6.8 GiB, under the 8 GiB floor: the encode takes more.

**The host's peak, measured** (`tracemalloc` over what `Encoder.prepare` computes on the host, Flash-Next's encoder,
a random image and table of the file's shapes):

| Image tokens | Patches | Grid tables, whole grid | Grid tables, banded | Patch rows after |
|---|---:|---:|---:|---:|
| 64 | 256 | 33.8 MiB | 35.0 MiB | 4.6 MiB |
| 256 | 1,024 | 61.0 MiB | 65.6 MiB | 13.8 MiB |
| 1,024 | 4,096 | 183.4 MiB | 165.5 MiB | 55.2 MiB |
| 4,096 | 16,384 | 672.9 MiB | 286.0 MiB | 220.6 MiB |
| 9,216 | 36,864 | 1,488.7 MiB | 375.2 MiB | 496.4 MiB |
| 16,384 | 65,536 | 2,630.8 MiB | 516.3 MiB | 882.5 MiB |

- `ugollm.vision.grid.positions` interpolates the learned position table over the whole grid in float64: about
  five (patches, 1,152) float64 arrays at once, 42 KB a patch at the largest image. It runs after the encoder's
  state is backed (1.47 GiB at 65,536 patches).
- **`ugollm.vision_sessions.grid.positions`** makes the same table a band of grid rows at a time (32 MiB a band) and
  puts each row at its place in the merge order. Each value is the same float64 products and sums of the same
  operands, cast to float32, so the table is the same bit for bit; the CPU tests compare the bits on seven grids, the
  model's width at 128×128 patches among them. Installed on the sessions' encoder only: `ugollm.vision` is
  unchanged, so no vision key moves, and the single-session servers keep the whole-grid tables.
- **`encode_peak`** counts, for the largest image of the call: the state; the normalised image the caller holds;
  the larger of the grid tables' phase (the learned table in float64 and its gathered rows, the temporaries, the
  tables kept) and the patch rows' phase (the tables kept, the image's float32 copy, its patch rows and their padded
  copy); and 256 MiB of slack (below). `encoding` adds every image's tokens. A test holds `encode_peak` at or
  above each measured peak, and within 25% of it at the largest image.

**On the GPU**, Flash-Next `UD-Q4_K_XL` at production flags with `--mmproj` (2026-12-11), `MemAvailable` sampled
every 20 ms around lone requests:

| Request | Estimate (logged) | Free before | Lowest | The encode's drop |
|---|---:|---:|---:|---:|
| 4,096 tokens, whole-grid tables | 1.36 GiB | 12.93 GiB | 11.87 GiB | 1.06 GiB |
| 16,384 tokens, whole-grid tables | 5.32 GiB | about 13.9 GiB (inferred, below) | 9.42 GiB | about 4.5 GiB |
| 4,096 tokens, banded | 0.94 GiB | 13.02 GiB | 12.23 GiB | 0.78 GiB |
| 16,384 tokens, banded | 2.67 GiB | 12.17 GiB (after the request's first positions) | 9.53 GiB | 2.64 GiB |

- **The whole-grid row's start is inferred** from the logged figures: 12.57 GiB free before the request, less its
  first 16,384 positions (0.46 GiB), plus the 1.8 GiB an idle session gave up when the estimate did not fit. The
  banded rows' requests found room without it: 12.63 GiB less the first positions.
- The banded tables cut the largest encode from about 4.5 to 2.6 GiB. The encode measured 0.13 GiB more than the host
  terms count; the estimate covered it only through the image's tokens, which are written after the peak. So
  `encode_peak` adds 256 MiB of slack (the driver's staging of the writes, the allocator), after these runs:
  2.92 GiB at 16,384 tokens.
- **The worst case:** four 16,384-token requests (`max_tokens` 1) and two text requests (300 tokens) sent at once.
  - With the whole-grid tables (estimate 5.32 GiB) each 16,384-token request reached its first call with no other
    running and no idle session to take positions from, and ended with the error: "no memory for the vision
    encoder: the images of the next call need 5.32 GiB; 5.57 GiB are left beside the sessions' positions, 4.91 GiB
    free above the machine's floor". The text requests finished.
  - Banded (2.67 GiB): all six finished; the four encodes ran one at a time (116.6, 114.1, 114.7 and 116.3 s) and
    the image requests ended after 141, 277, 416 and 554 s. The lowest free memory was 8.71 GiB.
  - On the committed code (18a95dd, 2.92 GiB with the slack), 2026-12-12: all six finished. The first encode found
    no room within the positions' budget and idle session 0 gave its 16,384 positions up; the encodes ran one at a
    time (114.9, 115.7, 116.2 and 115.2 s), the image requests ended after 138, 288, 425 and 561 s, and the lowest
    free memory was 8.73 GiB. (The text requests' replies differ from the run before in a word, as decision 3 of
    docs/07 allows: they decode beside other requests.)
- **The 16,384-token picture's 16-token reply** (a synthetic 4096×4096 PNG: a gradient, four shapes, stripes) is the
  same text with the whole-grid and the banded tables ("Thinking Process:\n1.  **Analyze the Request:** The user
  wants"). No llama.cpp reference was captured for it (its CPU run takes about 32 minutes, 16.1).

### 20.4 At the server: images beside the agent replay

HANDOFF.md, 3.3: the change's tree at production flags with `--mmproj`, the 8 greedy requests of
`tools/agent_bench.py`, and beside them one client sending V0's reference prompts as image requests (`max_tokens` 1,
greedy, one at a time, back to back), until the replay ends or the client is stopped. Then, alone, the 16-token
`shapes_64` request and the 16,384-token picture. The replay's lines are filtered by request id and compared with
main's (V4's batch 1, the same lines main and V4's tree gave). The first two Flash-Next runs preceded the banded
tables and the slack (20.3); the Qwen4 runs and the third Flash-Next run ran the server code as committed.

| File | Image requests beside | During steps | Replay's lines | Image replies as alone | 16-token request | 16,384-token picture alone |
|---|---|---|---|---|---|---|
| Flash-Next `UD-Q4_K_XL` (first start: the set built) | 57, eight of them 16,384 tokens | 0–3 | IDENTICAL | 57 of 57 | llama.cpp's | 143.6 s |
| Flash-Next `UD-Q4_K_XL` (text only after start) | none | — | IDENTICAL | — | llama.cpp's | — |
| Flash-Next `UD-Q4_K_XL` (committed code, 18a95dd) | 60 | 0–1 | IDENTICAL | 60 of 60 | llama.cpp's | 138.0 s |
| Qwen4 `UD-Q4_K_XL` | 409 | 0–5 | IDENTICAL | 409 of 409 | llama.cpp's | 122.6 s |
| Qwen4 `UD-Q8_K_XL` | 60 | 0–1 | IDENTICAL | 60 of 60 | llama.cpp's | 122.5 s |

- **"As alone":** every reply is llama.cpp's first token except `bars_4x3` on Flash-Next, all seven of whose replies
  are "The", the near tie of 20.2 that the runner gives alone.
- **Prompt reuse held:** the replay's cached counts are main's, with image requests on every session in between.
- **The client was stopped early on two runs.** On Flash-Next the 16,384-token images stall the server about 85% of
  the time, and on Qwen4 `UD-Q4_K_XL` the stream of image prompts slowed the replay's decoding to 1.2 tok/s (below);
  the replay's later steps ran without images beside. The `UD-Q8_K_XL` client stopped after 60 requests.
- **What images beside cost the text requests** (measured, not gated):
  - **An encode stalls every session.** The engine runs one call at a time; a 16,384-token encode took 115 to 128 s
    on Flash-Next and 109 s on Qwen4. On Flash-Next the replay's first request waited 121.4 s for its first token,
    and the replay's per-request decode median was 28.9 tok/s against main's 57.1 (prefill 1,046 against 1,134).
  - **A stream of image prompts slows decoding** on Qwen4 `UD-Q4_K_XL` to 1.1 to 2.6 tok/s for steps 0 to 5 (median
    1.25 against main's 83.0), and on `UD-Q8_K_XL` to 1.2 and 3.0 tok/s for steps 0 and 1. The engine runs one prefill call each round, then decode steps, and a client sending
    image prompts back to back keeps a prefill call in every round. This is the production engine's order with any
    stream of new prompts, images or not (inferred: not measured with text prompts).
- **Memory** (`FLOOR_GIB` 5 on Flash-Next, 10 on Qwen4): the lowest free memory was 6.8 GiB on Flash-Next's first
  start (the old estimate, and 1.85 GiB of compile workers, 20.5), 8.8 GiB on the committed code (in the worst case
  after the replay, 20.3), 40.5 GiB on `UD-Q4_K_XL` and 25.5 GiB on `UD-Q8_K_XL`.

### 20.5 The vision set: built by a sessions server, loaded by both

- **Built:** Flash-Next's first start at production flags with `--mmproj` on a program directory without a vision
  set built it in 134.9 s (encoder 9 s, image prefill 114 s, rotation 1 s), on V3's copy of the kernel cache, and
  saved it in 0.1 s (4 MB) under `a297172bbf26e5f0`, V4's key.
- **Loaded:** the next sessions start on that directory loaded it, and so did a single-session start with
  `--mmproj`, whose 16-token image request was llama.cpp's tokens.
- **What the first start takes:** 4.1 GiB for the vision parts, against 2.0 to 2.2 GiB in the starts that loaded the
  set. 17 worker processes held 1.85 GiB after the build (tinygrad's compile workers). So that start served 169,414
  positions until it was stopped, against about 231,000 to 238,000 (20.6). Every start, production's without
  `--mmproj` included, ends 16 compile workers when it stops.

### 20.6 Memory and positions (decision 9: accepted, documented)

The vision parts take, at production flags: the encoder's weights (about 0.9 GiB, float16), the image prefill's arena
(0.92 GiB on Flash-Next, 2.25 GiB on Qwen4, shared by the sessions' copies) and smaller buffers. What is taken comes
off the sessions' positions, as for the batched programs.

| File | Taken | Positions without `--mmproj` | Positions with `--mmproj` | Native context |
|---|---:|---:|---:|---:|
| Flash-Next `UD-Q4_K_XL` | 2.0–2.2 GiB | 303,471–315,538 | 226,080–238,386 | 262,144 |
| Qwen4 `UD-Q4_K_XL` | 3.9–4.0 GiB | 1,752,516–1,760,115 | 1,580,727–1,584,711 | 1,048,576 |
| Qwen4 `UD-Q8_K_XL` | 3.7 GiB | 1,073,606–1,082,562 | 914,592–916,382 | 1,048,576 |

The sessions' positions vary between starts with the machine's free memory at start. Without `--mmproj`: V4's proof
starts (19.6) and this step's (20.7). With it: every start of 20.2 to 20.4 that loaded the vision set (the start that
built it, 20.5, served 169,414 on Flash-Next). Each position takes 29.25 KiB on Flash-Next and 24.75 KiB on
`UD-Q8_K_XL`.

- **On Flash-Next and Qwen4 `UD-Q8_K_XL` the sessions' positions with `--mmproj` are fewer than the native
  context.** A request longer than the sessions' positions takes positions from younger requests and then ends with
  "no memory for positions up to N" (`ugollm.sessions.engine._room`). Without `--mmproj` both files keep more than
  their native context.
- **What could be recovered,** inferred from the measured sizes, not built: laying the image prefill's arena over
  the model's programs' arenas (no two of these programs run at once) would give back about 33,000 positions on
  Flash-Next (0.92 GiB: to about 259,000 to 271,000, short of the native context at the lowest start) and about
  95,000 on `UD-Q8_K_XL` (2.25 GiB: to about 1.01 million, still short). The encoder's weights alone (about 0.9 GiB)
  take more than `UD-Q8_K_XL` has above its native context without `--mmproj` (0.6 to 0.8 GiB).
- **Decided on 2026-12-12 (decision 9): accepted and documented,** no arena sharing. V8's README says it.

### 20.7 The proofs of section 8

HANDOFF.md, 3.3, on 2026-12-12: the change's tree (main with V5's files) at production flags without `--mmproj`, the
8 greedy requests of `tools/agent_bench.py`, one server at a time, on scratch copies of V4's program directories.
Main's lines are V4's batch 1 (main at 137f781), which V4's tree gave too (19.6); V4's commits after it changed
nothing these servers run.

| File | Flags | Request lines |
|---|---|---|
| Flash-Next `UD-Q4_K_XL` | `--draft-temperature 1 --sessions 4 --batch-verify` | IDENTICAL |
| Qwen4 `UD-Q4_K_XL` | `--sessions 8 --batch-verify` | IDENTICAL |
| Qwen4 `UD-Q8_K_XL` | `--sessions 8 --batch-verify` | IDENTICAL |

- **Saved sets:** every server loaded its base set and its `verify/` set.
- **With `--mmproj`:** 20.4's replays, IDENTICAL to the same lines, with image requests beside them.
- **The goldens were not run.** They import neither `ugollm.server.serve` nor `ugollm.vision_sessions`; V5 changes
  `server/serve.py` only under `--mmproj`. `tests/test_serve_gpu.py` was not run either.
- **The CPU suite:** 482 passed, with ruff, the format check and mypy.

### 20.8 What V5 leaves

- **The positions below the native context with `--mmproj`** (20.6): accepted (decision 9); V8's README says it.
- **An encode stalls every session** (20.4): 109 to 128 s at 16,384 tokens, 97% of it the encoder's attention
  (16.3). V7's fused attention is the remedy planned; splitting an encode across rounds is another.
- **A request that waits for room to encode** waits while others run, and takes no positions from younger requests;
  under a steady load it can wait long. Not measured.
- **A first start that builds the vision set** serves fewer positions until restarted (20.5).
- **The waiting requests' pictures** are bounded by the floor check at arrival, not counted against an encode's
  room. That refusal (a 429 under the floor) never fired on a server in these runs; a CPU test covers it.
- **Flash-Next's encode time** (19.7): 7.4 to 10.6 s at 4,096 tokens here, against 14.1 s in V4's check; 114 to 128 s
  at 16,384 tokens, against Qwen4's 109 s. Not looked into.
- **Not V5's:** the items 18.7 gives V6 and V7.

## 21. V6 results (2026-12-12)

V6 is done: its checks passed on the three files, at the production flags and with one session. On Flash-Next, an
edit before an image moves two near-tie prompts further from the cold run than the rest of the check; the maintainer
read "within the gate" as V3's reference gate for each variant, which every variant meets (decision 10, 21.4).
- **Reuse with images** (`ugollm.vision_reuse`, 21.1): a prompt that does not extend what a session holds resumes
  from a checkpoint, as text does, with the cached keys turned to the frame of the images before it. Until V6 it
  started over whenever the state held an image (18.7).
- **A second turn after an image runs only its new tokens** (21.5): at the server every later turn resumed past its
  image's last token, 120 of 120 at the production flags and 42 of 42 with one session (0.23 to 0.53 s, against
  1.2 to 19.8 s for the first turns). On V5's code, 4 of 7 third turns ran the image again.
- **From a checkpoint inside an image or at the end of its stretch** (21.3): no image joins the frame again (no
  second rotation), the logits are the cold run's bit for bit from the stretch end and within KL 4.4e-5 from inside
  an image, within the gate. In a server no checkpoint lies inside an image (21.1).
- **An edit before an image, and another image of the same size** (never reused), turn the keys back at the load:
  within the gate on every file, and the state is what a round trip should leave, against a control with the same
  calls, down to the first block's keys. On Flash-Next `board_4096`'s first token flips, a near tie in llama.cpp
  itself (21.4).
- **A side request, then the conversation again** jumps past the image; **another conversation** taking the session
  over starts over, bit for bit a cold run.
- **The proofs of section 8** (21.6): without `--mmproj` the replay is IDENTICAL to main's on the three files; with
  `--mmproj` and image conversations beside it, IDENTICAL on the three (on `UD-Q8_K_XL` the first of two runs
  differed in one request's draft counts, its text the same).

### 21.1 What was built

All in `ugollm.vision_reuse`, a package of its own for the reason V4's and V5's are (19.1, 20.1): Qwen4's vision key
hashes every source of `ugollm.vision`, and the vision sets of V3 to V5 load unchanged. Nothing a server without
`--mmproj` runs is changed, except the dispatch.
- **`reuse`**: `Reusing`, the methods put before each vision runner's, and `Offsets`, its record.
  - **The record.** A key is cached at llama.cpp's position plus an offset: the savings of the images the state held
    when the key was written, plus every rotation since. The held prefix's keys are all at the frame's total (9.5).
    So only positions outside the held prefix need a record, which a later prompt may still use: `Offsets` keeps
    [lo, hi) ranges, each with its offset. The held prefix's offset is written for its positions whenever the state
    leaves it: at `begin` of a prompt that does not extend what is held, and at a jump (a checkpoint loaded in the
    middle of a prompt, `ugollm.runner.checkpoints.plan`).
  - **A load** (`_load`, which replaces V3's, which refused a state holding an image): the frame becomes the
    prompt's images whose first slot lies before the checkpoint, an image the checkpoint lies inside or just after
    among them, so its remaining tokens' call rotates nothing again; the keys before the checkpoint are rotated,
    range by range, by that frame's total less their recorded offset. That is section 9.5's rule ("the images
    whose first slot is at L or beyond leave the list; the keys at 0 … L−1 are rotated back by the sum of their
    D's") for one load, and forward where a jump passes images.
  - **Nothing fails half way in `begin`.** `begin` runs outside both engines' error handling: a raise there would
    stop the engine. So it first computes the base runner's plan for the prompt, reading only, and starts over when
    a load would need an offset no record holds, a jump would start in the up to 3 tokens a stretch runs past its
    last image (the image call there would run past the jump), an image's grid is not known, or a rotation would
    reach a tile the session has not backed. A rotation that fails all the same forgets the state, and the request
    ends at its first `feed` with the reason.
  - **Checkpoints** stay as they are: one before or inside each prompt's last prefill call, and one every 256
    generated tokens. An image call takes none, and a prompt's last call is text (the chat template puts at least
    the assistant's tag after the last image's stretch). So in a server a load lands before an image or at the end
    of an image's stretch, never inside an image or in a stretch's tail: the case of section 9.5 ("a turn that
    re-sends it will often resume inside it") does not arise. The check takes a checkpoint inside an image itself,
    as V6's row asks, and the pre-flight still refuses a jump into a stretch's tail.
- **`runner`**: `ReuseVisionRunner`, `ReuseFlashVisionRunner`, `ReuseVisionSessionRunner` and
  `ReuseFlashVisionSessionRunner`: `Reusing` before V3's, V4's and V5's runners.
- **`serve`**: every server started with `--mmproj`. Each mode is the earlier step's server with the runner's class
  changed: V5's (`ugollm.vision_sessions.serve`, made by its `make`) with `--sessions`, `--batch` or
  `--batch-verify`; V4's (`ugollm.vision_flash.serve`, by its `make_runner`) for one Flash-Next session; V3's
  (`ugollm.vision.serve`) for one Qwen4 session. Each refuses what its step refuses, with its messages.
- **`server/serve.py`**: `--mmproj` goes to `ugollm.vision_reuse.serve`, in every mode.
- **`tools/vision_check.py`** builds V6's runners, starts each `refs` prompt from a forgotten state (V3 to V5 started
  each over), brings a prompt's pictures again to either runner as a request's media handler does, and has a new
  check, `resume` (21.2).
- **Tests (CPU),** `tests/test_vision_reuse.py`: `Offsets`; the real runner classes over a fake session and vision
  model in which every cache position holds one integer, its offset: a write stamps the frame's total, a rotation
  adds its shift. After every `begin` and `feed`, every held position must sit at the frame's total and the frame
  must list the held tokens' images: a second turn after an image (nothing rotated), an edit before an image (back
  and forward), a different image of the same size (never reused), a side request then the conversation again (a
  jump), a jump into a stretch's tail (refused), a failed rotation (the request fails at its first `feed`), and 120
  random requests (asserted: at least 20 loads at a start, 3 jumps and 10 loads that rotated). Also: each mode's
  server equals its step's `main` line for line apart from the runner's class and its imports; the dispatch; the
  classes' method order.

### 21.2 The resume check

`tools/vision_check.py resume`, on the runner a server with `--mmproj` runs (one session, or a session other than
the first at production flags). Every prompt is fed as the engine feeds it, in slices of 4 chunks.

**A. The reference prompts, resumed** (V0's seven, on each file). For each: a run at llama.cpp's positions with
nothing rotated (A, the state check's), a cold run, then five variants. In each variant an earlier request leaves a
checkpoint, then the reference prompt runs from it, then llama.cpp's 16 greedy tokens are fed one at a time. Each
variant is held to the reference gate of V3 over its seven prompts (same top token on at least the text record's
share less 5 points of the 112 positions, the mean log-probability difference at most twice the text record's), and
each prompt's logits after the prompt are compared with the cold run's, with A's and, for the edit and the other
image, with the control's (same top token, KL).
- **At the stretch end:** the earlier request is the prompt up to the end of its last image's stretch (the image's
  last token plus up to 3), then another question. The server's own checkpoint before that request's last call lies
  there; the tool takes it there too. This is a second turn whose earlier turn the chat template re-renders.
- **Inside an image:** the earlier request is the prompt itself, fed with a slice that ends in the middle of its
  first image, where the tool takes a checkpoint (as `_checkpoint` takes them; a server takes none inside an image,
  21.1); the request's other checkpoints are dropped, as if evicted.
- **Text before the images** (the control): the earlier request is the prompt's system turn and a short text
  question, with no image; the checkpoint lies where its user turn starts. The reference prompt then runs from there
  as the next two variants do, the same calls, with nothing to rotate back.
- **Edit before the images:** the earlier request had one more user message before the image's; the tool takes a
  checkpoint where they part. The load rotates the keys before it back by the earlier request's frame total; the
  images then join again.
- **Another image:** in the earlier request the first image's place held another image of the same size (the image
  mirrored: another identity, the same grid). Checkpoint as above.

In every variant: where `begin` put the state (expected: the checkpoint), no image whose first slot lies before it
may join the frame again (the "second rotation"), and the frame must hold every image of the prompt. The edit must
rotate at its load, the control must not.

The edit is also compared, down to the cached state, with what a rotation there and back should leave:
- **the keys at the load,** before the checkpoint: as the earlier request wrote them before its images rotated
  them, against the same keys after the load rotated them back. The never-rotated dimensions bit for bit; the
  rotated dimensions within 1e-3 a slot and the block keys within 1e-6 a block, each plus the angle error the
  float32 table's rows leave (decision 8, 18.3): the earlier request's images turned the keys by each image's saving
  and the load turned them back by their sum, and with two images those rows do not cancel. The tool computes that
  angle from the table's own rows and the rotations the earlier request logged. With one image it is 0.
- **the state after the prompt,** against the control's (the same checkpoint, the same calls, only the keys before
  the checkpoint taken there and back): in the first attention block (only layers without positions before it) every
  key from the checkpoint on and the block keys of the blocks that start there bit for bit; before it, the lines
  above; deeper, each family's rotated against never-rotated ratio within 1.2 times V0's (15.1), as the state check.

**B. Conversations built here** (`HANDOFF.md`'s text, `shapes_512x512.png`):
- **A side request, then the conversation again:** a conversation with 1,000 tokens of text, then the image, then a
  question, 8 tokens generated; a short request sharing its system turn, 4 generated; then the conversation's next
  turn. The plan starts over, runs the positions the side request overwrote, then jumps to the conversation's
  checkpoint past the image: the keys before the jump are rotated forward by the image's saving. Against a cold
  run: same top token, KL at most 1e-2 (V0's spread of A in other calls, 15.1).
- **Another conversation takes the session over:** a conversation with an image held, then a request of another
  conversation with another image: it starts over, bit for bit a cold run.
- **The keys before an edit:** a conversation of 700 tokens of text, the image, a question; the tool takes a
  checkpoint 400 tokens in and keeps the keys there before the image rotates them. Then the same conversation edited
  50 tokens after the checkpoint: its load rotates the keys back by the image's saving. Those keys against the ones
  kept, over every attention block and MTP: the never-rotated dimensions bit for bit, the rotated dimensions' worst
  slot within 1e-3 and the block keys' worst block within 1e-6 (V0's lines for one round, 15.1). Controls that must
  fail: the load's rotation skipped, and doubled.
- **8 rounds** of that edit there and back (each round a rotation back at the load and forward at the image): the
  same comparison after each, against V0's accumulation (15.1: 8 rounds of ±992 gave a worst slot of 1.2e-3 and
  block keys of 1.2e-6 on Qwen4).

### 21.3 The resume check's results

`tools/vision_check.py resume` on the three files, at the production flags (`--sessions 8` on Qwen4, `--sessions 4`
on Flash-Next, on a session other than the first; ff19f2b) and with one session (153e6a0). The two runners gave the
same numbers to the last digit printed; the tables are the production flags'. The checks of V3 to
V5 (`refs`, `state`, `bitwise`, `reuse`) ran with V6's runners on 7982ab5 (production flags) and ff19f2b (one
session) and gave V5's numbers: the references 111/112, 110/112, 112/112, the state gate met with every control
failing, text bit for bit. Of the commits after them, ff19f2b changes only the resume check, and 153e6a0 brings a
picture again to a prompt where neither the registry nor the runner keeps it: a case those checks never met (an
image call without its picture raises, and they passed), so they were not run again. Not run with V6's runners:
the state check's long layout (its B above is `two_images`') and `beside` (20.2); V6 changes neither the image call
nor the text call.

**A. The reference prompts, resumed:** same top token as llama.cpp at how many of 112 positions, the mean
log-probability difference, and the largest KL to the cold run's logits after the prompt. The gate is 103 of 112
and 0.084 on Flash-Next, 102 and 0.22 on `UD-Q4_K_XL`, 103 and 0.11 on `UD-Q8_K_XL`: every variant is within it on
every file.

| File | Cold | At the stretch end | Inside an image | Text before (control) | Edit before | Another image |
|---|---|---|---|---|---|---|
| Flash-Next `UD-Q4_K_XL` | 111, 0.021 | 111, 0.021, KL 0 | 111, 0.023, KL ≤ 1.4e-5 | 111, 0.019, KL ≤ 4.0e-2 | 110, 0.036, KL ≤ 3.4e-1 | 110, 0.036, KL ≤ 3.4e-1 |
| Qwen4 `UD-Q4_K_XL` | 110, 0.031 | 110, 0.031, KL 0 | 110, 0.027, KL ≤ 4.4e-5 | 108, 0.041, KL ≤ 7.0e-6 | 108, 0.036, KL ≤ 1.6e-5 | 108, 0.036, KL ≤ 1.6e-5 |
| Qwen4 `UD-Q8_K_XL` | 112, 0.011 | 112, 0.011, KL 0 | 111, 0.020, KL ≤ 4.4e-5 | 112, 0.011, KL 0 | 109, 0.033, KL ≤ 1.5e-5 | 110, 0.026, KL ≤ 1.5e-5 |

- **No second rotation, the state where expected:** every row starts at its checkpoint, no image whose first slot
  lies before it joins the frame again, and the frame holds every image of the prompt.

| File | Rows as expected | Starts at the checkpoint | Images joined again | Loads that rotated (edit / another / control) |
|---|---|---|---|---|
| Flash-Next `UD-Q4_K_XL` | 35 of 35 | 35 of 35 | 0 | 7 / 7 / 0 of 7 |
| Qwen4 `UD-Q4_K_XL` | 35 of 35 | 35 of 35 | 0 | 7 / 7 / 0 of 7 |
| Qwen4 `UD-Q8_K_XL` | 35 of 35 | 35 of 35 | 0 | 7 / 7 / 0 of 7 |

- **At the stretch end** (a second turn) and **inside an image:** the logits equal the cold run's bit for bit at
  the stretch end on every prompt, and within KL 4.4e-5 from inside an image (whose calls differ from the cold
  run's). Nothing rotates: the load lists the images before the checkpoint and the keys are already at their total.
- **"In the 3 tokens after it"** (the row): the stretch-end variant resumes 0 to 3 tokens after the last image
  token (0, 2 and 3 on Flash-Next's prompts, 0, 1 and 3 on Qwen4's). No checkpoint can lie strictly inside a
  stretch's tail, in a server or in the tool: an image call always runs to its stretch's end, so a checkpoint taken
  in the tail is taken there. The pre-flight still starts over rather than jump into one (21.1).
- **An edit before the images** and **another image of the same size** rotate the keys before the checkpoint back
  at the load, then forward as the images join again. The two give the same logits: the earlier requests' images
  have the same savings, so the keys before the checkpoint are the same. The other image is never reused: the
  reference prompt starts at or before its first image, and every one of its images joins after the load.
- **The state, against the control:**

  | File | Edit: keys at the load, worst slot / block (two_images: + angle) | Against the control: from the checkpoint | before it | deeper ratios (keys, block, mtp, mtp block) |
  |---|---|---|---|---|
  | Flash-Next `UD-Q4_K_XL` | 4.4e-4 / 3.2e-6 (angle 8.9e-6) | bit for bit | 3.8e-4 / 2.6e-6 | 0.85, 1.38, 6.77, 1.25 |
  | Qwen4 `UD-Q4_K_XL` | 4.2e-4 / 2.2e-6 (angle 8.9e-6) | bit for bit | 4.2e-4 / 1.1e-6 | 1.16, 1.36, 1.12, 1.33 |
  | Qwen4 `UD-Q8_K_XL` | 4.2e-4 / 2.2e-6 (angle 8.9e-6) | bit for bit | 4.3e-4 / 1.0e-6 | 1.18, 1.50, 1.17, 1.20 |

  - From the checkpoint on, the first attention block's keys and block keys are the control's bit for bit: the
    calls are the same, only the keys before the checkpoint went there and back.
  - Before it, the round trip's rounding: one image turns the keys by its saving and the load by its negation,
    whose rows cancel (angle 0); `two_images` turns them by 240 and 56, and the load by −296, whose float32 rows
    leave 8.9e-6 rad. Its block keys (2.2e-6 to 3.2e-6) are within 1e-6 plus that angle (decision 8, 18.3), not
    within V0's fixed 1e-6. The resume check applied V0's fixed lines on its first run and missed there on the
    three files; it now applies the restated lines, as the state check does.
  - Deeper, each family's ratio is within 1.2 times V0's (Flash-Next's MTP keys: 6.77 against 7.3).

**B. Conversations built here:**

| File | Side request then the conversation: run, KL | Taken over | Keys before an edit: worst slot / block | skipped / doubled worst slot | 8 rounds: worst slot / RMS / block, KL |
|---|---|---|---|---|---|
| Flash-Next `UD-Q4_K_XL` | 116 of 1358, 1.4e-3 | bit for bit | 2.8e-4 / 1.1e-7 | 0.96 / 0.96 | 1.7e-3 / 1.8e-4 / 8.5e-7, 9.0e-3 |
| Qwen4 `UD-Q4_K_XL` | 83 of 1327, 6.9e-3 | bit for bit | 2.7e-4 / 1.2e-7 | 0.92 / 0.92 | 1.4e-3 / 1.6e-4 / 8.6e-7, 2.1e-6 |
| Qwen4 `UD-Q8_K_XL` | 83 of 1327, 2.5e-5 | bit for bit | 2.6e-4 / 1.1e-7 | 0.92 / 0.92 | 1.8e-3 / 1.7e-4 / 8.3e-7, 9.9e-6 |

- **A side request, then the conversation again:** the plan runs the positions the side request overwrote and jumps
  past the image, rotating the keys before the jump forward by the image's saving: 83 to 116 positions run of 1,327
  to 1,358, same top token as the cold run, KL 2.5e-5 to 6.9e-3 (line: 1e-2). That line cannot see a wrong
  rotation: on Qwen4 the edit's controls below, with the rotation skipped or doubled, give KL 2.9e-6 to 1.2e-4. What
  covers the jump's rotation is the CPU test (every held position at the frame's total after a jump) and the edit's
  state check, through the same load (`_load`).
- **Another conversation takes the session over:** it starts over, bit for bit a cold run.
- **The keys before an edit:** within V0's lines for one round (worst slot 2.6e-4 to 2.8e-4, block keys 1.1e-7 to
  1.2e-7, never-rotated dimensions bit for bit). The controls fail: with the load's rotation skipped or doubled the
  worst slot is 0.92 to 0.96.
- **8 rounds** there and back: the worst slot grows about linearly, to 1.4e-3 to 1.8e-3 after 8 rounds, against
  V0's 1.1e-3 to 1.2e-3 on its own prompt; the RMS (1.6e-4 to 1.8e-4) and the block keys (8.3e-7 to 8.6e-7) are at
  or under V0's (1.8e-4, 1.2e-6). After the eighth round: same top token as the cold run, KL 2.1e-6 to 9.0e-3.
  Measured, not gated (V0's lines are for one round).

### 21.4 Two near ties on Flash-Next

On Flash-Next, an edit before the images moves two prompts' logits further from the cold run's than anything else in
the check, and flips `board_4096`'s first token. These are the prompts whose first token is a near tie in llama.cpp
itself (19.2): 0.64 against 0.35 on `board_4096`, 0.59 against 0.40 on `bars_4x3`. On Qwen4 the same prompts' first
tokens have p ≈ 1.0 and every KL to the cold run is at most 4.4e-5.

| Flash-Next, KL of the logits after the prompt | `board_4096` | `bars_4x3` | the five other prompts |
|---|---:|---:|---:|
| The cold run against A (llama.cpp's positions, nothing rotated): the frame shift's own effect | 0.050 | 0.028 | ≤ 2.6e-3 |
| The control against the cold run: the same tokens, other calls, nothing rotated | 0.040 | 1.4e-3 | ≤ 1.5e-3 |
| The edit against the control: only the keys before the checkpoint taken there and back | 0.158 (top flips) | 0.191 | ≤ 3.3e-4 |
| The edit against the cold run | 0.342 (top flips) | 0.157 | ≤ 3.0e-3 |

- **The state is what a round trip should leave** (21.3): the keys from the checkpoint on bit for bit the
  control's, those before it within the round trip's rounding (relative 3.4e-4 at the worst slot, 9.1e-8 a block on
  `board_4096`), and the deeper blocks within V0's ratios. So the difference grows downstream of the keys, at a
  near tie; inferred, not traced to a layer.
- **The 16 positions:** the edit agrees with llama.cpp at 15 of 16 on both prompts (the cold run: 16 and 15), and
  each variant is within the gate.
- **KL to the cold run follows the prompt more than the keys' error:** in B, Flash-Next's built conversation with
  the load's rotation skipped (keys off by 0.96) gives KL 1.0e-2 to its cold run, under the correct edit's 0.16 and
  0.19 here. So no KL line separates a wrong rotation from a near tie; the state check does (21.3).
- **What would remove it,** not built: a load that would rotate keys back starts over instead. An edit before an
  image would then equal the cold run bit for bit, at the cost of running again every token before the edit.
- **Decided on 2026-12-12 (decision 10):** "within the gate" is V3's reference gate applied to each variant, which
  every variant meets on every file. The near ties stay as documented here; starting over instead is not built.

### 21.5 At the server

**One session** (`--mmproj`, nothing else; the committed code, 153e6a0). A client holds seven conversations, one
after another, one per reference prompt: the prompt (16 tokens), then two more user turns (8 tokens each) with the
replies in the history, as a chat client sends them. Then, alone, the 16-token `shapes_64` request.

| File | First turns: llama.cpp's 16 tokens | Later turns: cached past the last image token | First turn / later turns | 16-token request |
|---|---|---|---|---|
| Flash-Next `UD-Q4_K_XL` | 6 of 7 | 14 of 14 | 1.8–19.8 s / 0.40–0.53 s | llama.cpp's |
| Qwen4 `UD-Q4_K_XL` | 6 of 7 | 14 of 14 | 1.2–11.6 s / 0.23–0.36 s | llama.cpp's |
| Qwen4 `UD-Q8_K_XL` | 5 of 7 | 14 of 14 | 1.4–11.8 s / 0.29–0.39 s | llama.cpp's |

- **The first turns** are cold (0 cached). Each one that is not llama.cpp's 16 tokens parts from them at a near tie
  in llama.cpp's own run: `bars_4x3`'s first token on Flash-Next (0.59 against 0.40, 20.2), `two_images`' sixth on
  Qwen4 (0.77 against 0.23 in `UD-Q4_K_XL`'s record, the references' miss there, 18.2; 0.65 against 0.35 in
  `UD-Q8_K_XL`'s) and `board_4096`'s ninth on `UD-Q8_K_XL` (0.58 against 0.42). Teacher-forced (the references),
  `UD-Q8_K_XL` agrees at those positions; the server's decode takes the other token.
- **Against V5's code** (a73b6db, `UD-Q8_K_XL`, the same client): the first turns' replies are the same, the two
  misses included. V5's second turns extend what is held, as V6's do. Its third turns started over in 4 of 7
  conversations, where the chat template re-renders the earlier turn, running the image again: 1.1 to 3.9 s against
  V6's 0.35 to 0.37 s, which resume at the end of the image's stretch. One of those replies differs (`shapes_256`'s,
  from the fifth token): V6 resumes past keys that the first turn's decoding wrote, which V5 prefilled again. Text
  reuse on main resumes past decoded keys too (inferred as the cause, not traced).

**At the production flags** (`--draft-temperature 1 --sessions 4 --batch-verify` on Flash-Next, `--sessions 8
--batch-verify` on Qwen4): the agent replay (HANDOFF.md, 3.3) with the client's conversations beside it, six of the
prompts (not `board_4096`), until the replay ends; then, alone, the 16-token request. The replay's request lines
are compared with main's (V4's batch 1, as in 20.4).

| File | Conversations beside | Later turns past the image | Replay's lines | 16-token request alone | Lowest free memory |
|---|---|---|---|---|---|
| Flash-Next `UD-Q4_K_XL` | 20, 60 requests | 40 of 40 | IDENTICAL | llama.cpp's, resumed at 112 | 12.3 GiB |
| Qwen4 `UD-Q4_K_XL` | 20, 60 requests | 40 of 40 | IDENTICAL | llama.cpp's, resumed at 84 | 42.9 GiB |
| Qwen4 `UD-Q8_K_XL`, first run | 20, 60 requests | 40 of 40 | one request's draft counts differ, its text the same | llama.cpp's, resumed at 84 | 29.4 GiB |
| Qwen4 `UD-Q8_K_XL`, second run | 20, 60 requests | 40 of 40 | IDENTICAL | llama.cpp's, resumed at 84 | 29.0 GiB |

- **Every request of the conversations takes one token** (`max_tokens` 1), so none decodes beside the replay, as in
  20.4. Their first turns are llama.cpp's first token, except `bars_4x3`'s three on Flash-Next ("The", the near tie
  the runner gives alone, 20.4). 12 first turns on Qwen4 and 5 on Flash-Next resumed from an earlier conversation's
  state, as a repeated prompt does.
- **`UD-Q8_K_XL`'s first run:** the replay's second request gave 366 tokens, as main's, and the third request's
  prompt and cached tokens are main's, so its text is the same; its counts are not: 4 copied tokens against 1, 157
  cycles against 158, 209 of 381 drafts accepted against 208 of 383. The rest of the replay is main's. Not traced;
  the second run, on the same server code, is IDENTICAL. A request decoding alone takes C1's cycle with its copied
  blocks, batched cycles when enough requests decode (`ugollm.sessions.qwen4_verify_engine`), so what else runs in
  a round can move these counts (inferred).
- **With the conversations decoding** (16 tokens, then 8; the first run of this kind), the replay's replies differed
  from main's on the three files: from the first request on `UD-Q4_K_XL` (67 tokens against 71) and the second on
  `UD-Q8_K_XL` and Flash-Next. Docs/07's decision 3 allows it: a request's rows round apart in batched cycles
  beside decoding neighbours. Inferred as the cause, from the one-token runs being IDENTICAL. The later turns
  resumed past the image there too, 40 of 40 on each file.
- **The replay's rates** (per-request medians, reported, not gated): decode 55.4 tok/s on Flash-Next (main 57.1),
  77.8 on `UD-Q4_K_XL` (83.0), 54.5 and 55.1 on `UD-Q8_K_XL` (55.6), the encodes beside it taking their turns.

### 21.6 The proofs of section 8

HANDOFF.md, 3.3, on 2026-12-12: the committed code (153e6a0) at production flags without `--mmproj`, the 8 greedy
requests of `tools/agent_bench.py`, one server at a time, on V5's scratch program directories. Main's lines are V4's
batch 1, as in 20.7.

| File | Flags | Request lines |
|---|---|---|
| Flash-Next `UD-Q4_K_XL` | `--draft-temperature 1 --sessions 4 --batch-verify` | IDENTICAL |
| Qwen4 `UD-Q4_K_XL` | `--sessions 8 --batch-verify` | IDENTICAL |
| Qwen4 `UD-Q8_K_XL` | `--sessions 8 --batch-verify` | IDENTICAL |

- **Saved sets:** every server, with or without `--mmproj`, loaded its base set and its batched set, and with
  `--mmproj` its vision set (V4's and V3's keys): nothing was built.
- **With `--mmproj`:** 21.5's replays with image conversations beside them, IDENTICAL to the same lines on the three
  files (on `UD-Q8_K_XL` the second of two runs; the first differed in one request's draft counts).
- **The goldens were not run.** They import neither `ugollm.server.serve` nor `ugollm.vision_reuse`; V6 changes
  `server/serve.py` only under `--mmproj`. `tests/test_serve_gpu.py` was not run either.
- **The CPU suite:** 494 passed, with ruff, the format check and mypy.
- **Program sets:** no file under `src/ugollm/tg`, `src/ugollm/qwen4` or `src/ugollm/vision` changed, so every saved
  set of V5 loads, the vision sets included: no rebuild at the next start.

### 21.7 What V6 leaves

- **The near ties of 21.4:** within the gate for each variant (decision 10). On Flash-Next an edit before an image
  can flip a near-tie first token that the cold run keeps.
- **No server run turned keys at a load.** Every later turn resumed at the end of an image's stretch, where nothing
  turns; loads that turn keys back (an edit) or forward (a jump) ran in the tool and the CPU tests only.
- **Image requests that decode beside a request change its text**, as any decoding neighbour does (docs/07, decision
  3): the replay with 16-token conversations beside it (21.5).
- **Rounding that accumulates:** 8 edits there and back leave a worst slot of 1.4e-3 to 1.8e-3, growing about
  linearly (21.3). Not gated. V0's 64 rounds gave 0.7% to 0.9%, the output still within its B runs' range (15.1).
- **Not V6's:** the positions below the native context with `--mmproj` (decision 9), an encode stalling every session
  (20.8, for V7), the image program's symbolic length (18.7, for V7).

## 22. V7 results (2026-12-12)

V7 is done: its checks and proofs pass on the three files (22.6), the jump case gated on what its load puts in
place (decision 12). Scope, decided on 2026-12-12: the fused encoder attention, image calls at fixed lengths (the
symbolic program 18.7 left), and Gufo's numbers; no embedding cache and no splitting of encodes (decision 11, 22.7).
- **An image request's first token comes 1.6 to 2.0 times sooner** (22.4, loaded starts, 5 requests a size,
  per-request medians): on Qwen4 `UD-Q4_K_XL` 1.17 / 2.47 / 5.04 / 17.16 s for images of 1,002 / 2,042 / 3,602 /
  8,162 tokens, against V6's 1.89 / 4.43 / 9.36 / 34.58 s; on Flash-Next 1.78 / 3.55 / 6.75 / 22.78 s against
  2.90 / 6.39 / 12.29 / 42.45 s. The median of all 20 requests: 3.81 s against 6.94 s, and 5.14 s against 9.25 s.
- **The encoder's attention is one kernel per block of queries** (22.1): encodes take half the time, 13.0 s for
  8,160 tokens on Qwen4 against 28.3 s.
- **Image calls run at the session's fixed lengths** (22.2): a call of 1,003 rows took 0.93 s through the symbolic
  program and takes 0.46 s padded to 1,024. Beyond its encode, an image request now costs 0.14 to 0.30 s more than
  the same number of tokens sent as text on Qwen4 (0.7 to 2.4 s more in V6), 0.37 to 0.55 s on Flash-Next (1.2 to
  4.4 s, 22.4).
- **Memory** (22.3): the eleven image prefill programs share one arena, so a start that loads the vision set holds
  what V6's did (positions from 1.1% below to 2.4% above V6's, two loaded starts of each file). A start that builds
  it holds 3.9 GiB more on Flash-Next until the next start, and takes about 10.5 minutes more.
- **Gufo on the same images** (22.5): level in total on Qwen4 (130.3 s against 129.7 s) and ahead per request
  (median 3.39 s against 3.81 s: ahead at the three smaller sizes, behind at 8,162 tokens); on Flash-Next ahead at
  every size (median 4.42 s against 5.14 s, total 156.0 s against 174.2 s).
- **The proofs of section 8** (22.6): every check passes on the three files once an image call of fewer rows than
  the DeltaNet convolution's reach runs through the symbolic program (22.2; two of the first runs stopped on a GPU
  fault). Without `--mmproj` the replay is IDENTICAL to main's; with image conversations beside it, IDENTICAL
  apart from the session index, as in V6.

### 22.1 What was built

All in `ugollm.vision_speed`, a package of its own for the reason of the earlier steps (21.1): the vision sets of
V3 to V6 load unchanged. Nothing a server without `--mmproj` runs is changed, except the dispatch.
- **`attention`**: the encoder's attention for one block of 64 queries in one kernel, tinygrad's RDNA flash
  attention changed for the encoder: no causal mask (keys past the image's patches masked), the encoder's
  patch-major layout, the head width 72 padded to 80, WMMA 16×16×16, 4 waves of 16 query rows, Q held in registers,
  64 keys a round with 16-byte loads, the probabilities in LDS of their own. V1's attention ran a tile of 512
  queries at a time through three programs (`att_init`, `att_step` over blocks of 512 keys, `att_finish`), its
  running softmax in memory between the steps.
- **`encoder`**: V1's encoder with that attention: one program per block size (`attend4096`, `attend512`) in place
  of V1's three; the encoder's other programs are V1's.
- **`model`**: `SpeedVisionModel`, V3's vision model with the fused encoder and the fixed-length image calls (22.2,
  22.3). The vision set's key covers this package's sources and the lengths, so no set saved by V3 to V6 is loaded
  here, nor this one's there.
- **`runner`**: `Speeding` before each of V6's four runners: it makes `SpeedVisionModel` and wraps the image call
  (22.2). Each call is logged with its rows, its padding and its seconds, its encode apart.
- **`serve`**: V6's servers in every mode, with the runners' classes changed.
- **`server/serve.py`**: `--mmproj` goes to `ugollm.vision_speed.serve`, in every mode.
- **Tools:** `tools/vision_encoder_check.py --fused` holds the fused encoder to V1's gates against float64;
  `tools/vision_bench.py` (new) times image requests against any server, `--text` the same requests as plain text;
  `tools/vision_check.py --speed` runs every check on V7's runners (22.6), `--symbolic` with every image call
  through the symbolic program; its jump case also compares what the load put in place with a cold run's.
- **Tests (CPU),** `tests/test_vision_speed.py`: the encoder makes one attention program per block; the vision
  model's constructor is V3's with only the listed changes; the length rule; the room and written end of an image
  call; the real runner over V6's fake session with side requests of every length before a jump (the padding never
  reaches the keys the jump reuses; the test fails when the room is ignored); the class order; each mode's server
  equals V6's apart from the runner; the dispatch.

### 22.2 Image calls at fixed lengths

An image call ran in one program of a symbolic length, up to the chunk (18.2). At a symbolic length tinygrad gives
elementwise kernels no workgroup, and ugollm's kernels compute at the largest length: on Qwen4 a call of 1,003 rows
took 0.93 s, one of 2,031 rows 1.37 s, and one of 12 rows 0.55 s (one request per size, the server's log,
2026-12-12). The session already has prefill programs at fixed lengths for a prompt's last stretch (384 to the
chunk, 2,048), padded past the call's own rows.

- **The call** runs in the shortest of those lengths that takes it, through `_image_prefill_padded`: V3's image
  program inside `UpstreamSession._prefill_padded`'s padding (the rows past the call's own read zeros, the logits
  and the hidden kept for the first draft are the last real row's, Flash-Next's recurrent state is taken at the
  last real row). The padding writes cache entries past the call's rows; the runner records how far
  (`_written_end`), as for a padded text call, so no later prompt takes them for its own.
- **Never over keys a prompt reuses.** A prompt that resumes past an earlier request's keys jumps to a checkpoint
  once it reaches the jump's slot (21.1). The runner gives the model that slot (`room`) during an image call, and a
  call pads only up to it; where no length fits, the call runs through the symbolic program, as it does past the
  context's end. In a sessions server the padding stays inside what `feed` backed: two chunks past the prompt.
- **Never fewer rows than the convolution's reach.** The fused DeltaNet prefill keeps the convolution's state from
  the call's last 3 real rows and reads only the call's own rows (`ugollm.tg.kernels.deltafuse.prefill`). The first
  checks (22.6) stopped on Flash-Next and `UD-Q8_K_XL` right after an image call of 2 rows padded to 384: an MMU
  fault on an address no buffer holds, then the next text call's read timed out (the store window started a row
  before the call's rows). A call of fewer rows than the reach (taken from the model's blocks) now runs through the
  symbolic program. On Flash-Next a 4,096-token image's stretch ends 1 or 2 rows past two whole chunks, and that
  call now runs symbolic, 0.79 to 0.88 s each, as in V6 (9 of the resume check's 118 image calls; 1 of 110 on
  Qwen4). The benches of 22.4 had no such call (their shortest image calls: 12 rows on Qwen4, 16 on Flash-Next);
  repeated on the fixed code, they gave the same times within 2% (22.4).
- **Times on Qwen4** (one request per size): 1,003 rows padded to 1,024 0.46 to 0.48 s (0.93 s symbolic), 2,031 to
  2,048 0.81 to 0.83 s (1.37 s), 12 to 384 0.20 s (0.55 s), 1,572 to 1,792 0.80 s. On Flash-Next 1,002 to 1,024
  0.83 to 0.91 s (1.64 s symbolic), 2,002 to 2,048 1.44 to 1.55 s (2.27 s), 40 to 384 0.39 s (0.90 s).

### 22.3 Memory: one arena for the image programs

tinygrad plans each program's intermediates as views into one arena. On Qwen4 the image prefill programs' arenas
are 2.20 GiB (symbolic), then 2.24 GiB at 2,048 rows down to 0.43 GiB at 384: 12.0 GiB more for the ten fixed
lengths, 5.5 GiB on Flash-Next. Image calls never run at once (each is awaited, and the sessions' copies of the
image program share one arena already, 20.1). So once the set is saved, the eleven programs are linked to one
arena as large as the largest: 2.24 GiB on Qwen4, 0.86 GiB on Flash-Next. They share it with no other program:
decision 9 (no image arena over the model's programs') stands.

- **The first build fell below the floor on Flash-Next** (the guard stopped it at 4.9 GiB available): until the
  save, each captured program held its arena, and each capture's own run freed its intermediates into the
  allocator's cache, at sizes no other length reuses. The warm-up now gives both back after each program is
  captured. The builds since kept at least 7.3 GiB available on Flash-Next, 26.0 GiB on `UD-Q8_K_XL` and 39.3 GiB on
  `UD-Q4_K_XL`.
- **A program planned otherwise stops the start** (its intermediates not int8 arenas): an arena each would take
  Flash-Next below its floor.

| File | Vision parts taken, loaded start | V6 | Positions, loaded start | V6 | Taken / positions, start that builds |
|---|---|---|---|---|---|
| Flash-Next `UD-Q4_K_XL` | 2.3 GiB | 2.2 GiB | 241,503 | 240,131 | 6.2 GiB / 106,620 |
| Qwen4 `UD-Q4_K_XL` | 4.1 GiB | 3.8 GiB | 1,602,789 | 1,593,031 | 8.1 GiB / 1,426,857 |
| Qwen4 `UD-Q8_K_XL` | 4.0 GiB | 3.9 GiB | 928,071 | 912,165 | 6.7 GiB / 813,993 |

- **A start that builds the set** takes 562 to 644 s for it (the fused encoder alone: 115 s on Qwen4, 139 s on
  Flash-Next), 428 to 495 s of that for the ten fixed-length programs (every build of this step), and holds more
  until the server stops: on Flash-Next the server's process 2.7 GiB and the compile workers 1.1 GiB more than on a
  loaded start (their proportional set sizes once ready), which is the 3.9 GiB more taken. Host memory left by
  compiling, not device buffers (inferred: what each process holds, not traced inside it). The pool's budget is set
  from what is taken, so that start serves fewer positions; the next start loads the set. V6's starts that built
  held 1.5 GiB more than its loaded ones on Flash-Next.
- Every "available" figure here is about 7 GB below a clean machine's: the scratch files of this work took 7.4 GB of
  the memory-backed `/tmp` throughout, the V6 baseline included.

### 22.4 At the server

`tools/vision_bench.py` against a test server at the production flags with `--mmproj` (`--sessions 8
--batch-verify` on Qwen4, `--draft-temperature 1 --sessions 4 --batch-verify` on Flash-Next): screenshot-like
pictures of an editor window (a different excerpt of this repository's source each request) at four sizes, a new
conversation each, `max_tokens` 1, one request at a time, 5 rounds after one unmeasured request. Time to first token
at the client, per-request medians (lowest to highest). V6: HEAD 0f0c743, 2026-12-12 15:30 to 16:00; V7: 26c6de3
with the dispatch (22.6), 19:46 to 19:59, each a start that loaded its sets.

| File | Image | V6 | V7 | V7 lowest to highest |
|---|---|---|---|---|
| Qwen4 `UD-Q4_K_XL` | 1280×800, 1,002 tokens | 1.89 s | 1.17 s | 1.16 to 1.33 s |
| | 1920×1080, 2,042 | 4.43 s | 2.47 s | 2.46 to 2.60 s |
| | 2560×1440, 3,602 | 9.36 s | 5.04 s | 5.02 to 5.19 s |
| | 3840×2160, 8,162 | 34.58 s | 17.16 s | 17.03 to 17.26 s |
| | all 20: median; total | 6.94 s; 251.7 s | 3.81 s; 129.7 s | 576 prompt tok/s |
| Qwen4 `UD-Q8_K_XL` | 1,002 | 1.99 s | 1.30 s | 1.30 to 1.47 s |
| | 2,042 | 4.53 s | 2.67 s | 2.64 to 2.83 s |
| | 3,602 | 9.48 s | 5.31 s | 5.26 to 5.48 s |
| | 8,162 | 34.84 s | 17.51 s | 17.35 to 17.95 s |
| | all 20 | 7.08 s; 255.0 s | 4.04 s; 135.1 s | 553 tok/s |
| Flash-Next `UD-Q4_K_XL` | 1,002 | 2.90 s | 1.78 s | 1.69 to 2.16 s |
| | 2,042 | 6.39 s | 3.55 s | 3.50 to 3.59 s |
| | 3,602 | 12.29 s | 6.75 s | 6.69 to 7.15 s |
| | 8,162 | 42.45 s | 22.78 s | 22.08 to 23.08 s |
| | all 20 | 9.25 s; 320.7 s | 5.14 s; 174.2 s | 432 tok/s |

- **Again on the fixed code** (3671a96, after 22.2's fix, the same run with loaded starts, 23:06 to 23:19): Qwen4
  `UD-Q4_K_XL` 1.19 / 2.47 / 5.04 / 16.93 s, median 3.79 s, total 128.7 s; `UD-Q8_K_XL` 1.31 / 2.68 / 5.31 / 17.76
  s, 4.02 s, 135.8 s; Flash-Next 1.78 / 3.54 / 6.64 / 22.45 s, 5.06 s, 172.2 s. Within 2% of the table at every
  size, every reply "The". The table and 22.5 keep the first run's times. Positions at those starts: 237,579 on
  Flash-Next, 1,606,336 and 933,631 on Qwen4 (22.3's table: the first starts).

**Where the time goes** (the server's log: the encode, and the rest of the time to first token; medians):

| File | Image tokens | Encode V6 | Encode V7 | Rest V6 | Rest V7 | The same tokens as text (control) |
|---|---|---|---|---|---|---|
| Qwen4 `UD-Q4_K_XL` | 1,000 | 0.67 s | 0.38 s | 1.27 s | 0.83 s | 0.55 s |
| | 2,040 | 2.16 s | 1.12 s | 2.23 s | 1.32 s | 1.02 s |
| | 3,600 | 6.38 s | 3.10 s | 2.94 s | 1.91 s | 1.73 s |
| | 8,160 | 28.26 s | 13.03 s | 6.17 s | 3.95 s | 3.81 s |
| Flash-Next `UD-Q4_K_XL` | 1,000 | 0.74 s | 0.41 s | 2.14 s | 1.36 s | 0.99 s |
| | 2,040 | 2.50 s | 1.15 s | 3.79 s | 2.36 s | 1.81 s |
| | 3,600 | 7.25 s | 3.32 s | 4.95 s | 3.42 s | 3.03 s |
| | 8,160 | 31.39 s | 15.55 s | 10.97 s | 7.08 s | 6.61 s |

- **The control:** `vision_bench.py --text`, the question after an excerpt of the same sources as plain text, 3
  rounds of four lengths, 1,084 to 10,083 tokens (V6's servers, 16:26 to 16:30; 1,829 to 2,254 tok/s on Qwen4, 994
  to 1,282 on Flash-Next). The column is a straight line fitted to its 12 requests (time against tokens) at each
  image's token count: an estimate, not a measurement at those counts. `UD-Q8_K_XL` was not run as text.
- **What remains beyond the text:** 0.14 to 0.30 s on Qwen4 and 0.37 to 0.55 s on Flash-Next (V6: 0.7 to 2.4 s and
  1.2 to 4.4 s). In each image
  request a short text call comes before the image's stretch (17 tokens on Qwen4, 46 on Flash-Next) and one after
  it (the prompt's last stretch): 0.15 s and 0.29 s on Qwen4, 0.27 s and 0.23 s on Flash-Next (the server's log,
  one request). And the engine's slices of 4 chunks end at multiples of 2,048, which splits a stretch there: the
  2,042-token image runs as 2,031 rows and 12 (0.81 s and 0.20 s on Qwen4). Not changed in V7 (22.8).
- **The encode is the larger share** at every size from 2,040 tokens: 46% to 76% on Qwen4, 33% to 69% on
  Flash-Next. Host preparation (decoding, resizing, patches) takes at most 0.1 s of it.

### 22.5 Gufo on the same images

Gufo 616aafff (2026-12-06, built from the maintainer's checkout as for the earlier comparisons) with its vision
sidecar (`--mmproj`, the same BF16 file) and MTP drafting (Qwen4: the model's own MTP weights; Flash-Next:
`mtp-Qwen3.8-Flash-Next-shared-Q8_0.gguf`, the block ugollm drafts with), at the native context. That build refuses
8 sessions there (each holds 31.0 GiB of state on Qwen4, 9.6 GiB on Flash-Next), so it ran with the most that fit:
2 on Qwen4, 3 on Flash-Next. The requests come one at a time, so the session count should not enter their times
(inferred). The same `vision_bench.py` run as 22.4 (the same pictures and questions, 5 rounds after one unmeasured
request), 2026-12-12 22:07 to 22:13. Gufo counted the same prompt tokens as ugollm (74,700 and 75,300 over the 20
requests), and every reply on both servers is "The". Its log gives the whole request only, not the encode apart.

| File | Image tokens | ugollm V7 | Gufo | ugollm / Gufo |
|---|---|---|---|---|
| Qwen4 `UD-Q4_K_XL` | 1,002 | 1.17 s | 0.86 s | 1.36 |
| | 2,042 | 2.47 s | 2.06 s | 1.20 |
| | 3,602 | 5.04 s | 4.74 s | 1.06 |
| | 8,162 | 17.16 s | 18.46 s | 0.93 |
| | all 20: median; total | 3.81 s; 129.7 s | 3.39 s; 130.3 s | 1.12; 1.00 |
| Flash-Next `UD-Q4_K_XL` | 1,002 | 1.78 s | 1.30 s | 1.37 |
| | 2,042 | 3.55 s | 2.76 s | 1.29 |
| | 3,602 | 6.75 s | 5.98 s | 1.13 |
| | 8,162 | 22.78 s | 21.15 s | 1.08 |
| | all 20 | 5.14 s; 174.2 s | 4.42 s; 156.0 s | 1.16; 1.12 |

- **On Qwen4 the totals are level** (129.7 s against 130.3 s), the largest image weighing most. Per request, Gufo
  is ahead: median 3.39 s against 3.81 s, and at the three smaller sizes (by 0.31 s at 1,002 tokens), while
  ugollm is ahead by 1.3 s at 8,162 tokens.
- **On Flash-Next Gufo is ahead at every size**, by 0.48 s at 1,002 tokens and 1.63 s at 8,162: median 4.42 s
  against 5.14 s, total 156.0 s against 174.2 s.
- V6 took 1.9 to 2.2 times Gufo's time on Qwen4 and 2.0 to 2.3 times on Flash-Next (V6's times in 22.4 against
  these).
- Where Gufo's lead at the smaller sizes comes from is not known: its log does not split the encode from the
  rest. At 1,002 tokens on Qwen4, its whole request (0.86 s) is shorter than ugollm's encode (0.38 s) and the same
  tokens as text (0.55 s, 22.4) together.

### 22.6 The proofs of section 8

**The checks** (`tools/vision_check.py --speed`, V6's checks on V7's runners, at the production session flags,
session 1; after the fix of 22.2, 2026-12-12 20:50 to 21:48; each file's vision set built by its first run):

| File | refs | state | bitwise | reuse | resume | beside |
|---|---|---|---|---|---|---|
| Flash-Next `UD-Q4_K_XL` | PASS: same top 110 of 112, mean \|Δlogprob\| 0.024 | PASS, the 4 controls fail | identical, symbolic and padded to 1,024 | identical; second turn KL 4.1e-4 | PASS; the jump's KL 0.0031 | PASS |
| Qwen4 `UD-Q4_K_XL` | PASS: 110 of 112, 0.031 | PASS, the controls fail | identical, both | identical; 1.5e-6 | PASS; the jump's KL 0.0102 | PASS |
| Qwen4 `UD-Q8_K_XL` | PASS: 109 of 112, 0.020 | PASS, the controls fail | identical, both | identical; 1.9e-5 | PASS; the jump's KL 7.8e-4 | PASS |

- **The jump on `UD-Q4_K_XL`** (a side request sharing the conversation's first 16 tokens wrote over the slots after
  them; the conversation again re-runs slots 0 to 31 and loads the checkpoint at 1,276, past the image): KL 0.0102
  to a cold run, the same top token. V6 gave 6.9e-3 on this file, 2.5e-5 on `UD-Q8_K_XL` and 1.4e-3 on Flash-Next
  (21.3). What the load puts in place was compared with a cold run cut at 1,276 (the cut leaves the cold logits bit
  for bit): the recurrent states are identical, and so are the keys of slots 32 to 1,275, the image's among them.
  Only the re-run slots differ (keys of slots 0 to 31 by at most 0.30): a call of 32 rows rounds otherwise than the
  cold run's call of 1,024. With every image call through the symbolic program (`--symbolic`) the same comparison is
  identical and the KL 0.0060; the padded image calls change the rounding the re-run is amplified by, not what is
  loaded. The run before the fix gave the same 0.0102. The check gated this case on KL 0.01 (V0's spread of a prompt
  cut into other calls, 15.1); the maintainer moved the gate to the load (decision 12): what the load puts in place
  a cold run's bit for bit (the recurrent states, every attention key from where the re-run ends, and the indexer's
  block keys past it), the cold logits unchanged by a cut there, and the same top token, the KL reported. The resume
  check ran again with it on the three files (079622e, 22:18 to 22:33; with the block keys, 3671a96, 22:51 to
  23:06): PASS on each.
- **Before the fix** the checks stopped on Flash-Next (in refs, `board_4096`) and on `UD-Q8_K_XL` (in resume) after
  an image call of 2 rows padded to 384 (22.2).
- **No image call ran with a jump pending** in the resume check (110 image calls on Qwen4, 118 on Flash-Next, 109
  padded): the jumps there re-run text only. The padding's bound at a jump is proven on the CPU (22.1's test, which
  fails when the bound is ignored).

**Without `--mmproj`** (c1fd399, the production flags, 21:48 to 21:55): the agent replay is IDENTICAL to main's on
the three files, every saved set loaded.

**With `--mmproj`, the replay with image conversations beside it** (21.5's client and prompts, `max_tokens` 1,
22:00 to 22:06):

| File | Conversations beside | Later turns past the image | Replay's lines | 16-token request alone | Lowest free memory |
|---|---|---|---|---|---|
| Flash-Next `UD-Q4_K_XL` | 20, 60 requests | 40 of 40 | IDENTICAL | llama.cpp's, resumed at 112 | 12.5 GiB |
| Qwen4 `UD-Q4_K_XL` | 20, 60 requests | 40 of 40 | IDENTICAL | llama.cpp's, resumed at 84 | 43.3 GiB |
| Qwen4 `UD-Q8_K_XL` | 20, 60 requests | 40 of 40 | IDENTICAL | llama.cpp's, resumed at 84 | 29.5 GiB |

- The replay's lines equal main's in everything but the session index: the replay ran in session 2, the
  conversations having taken the sessions before it, where main's ran alone in session 0. 21.5's IDENTICAL has the
  same difference: its kept lines show the replay in session 2 (inferred that it compared without the index). With
  it, V7's lines are V6's exactly (V6's second run on `UD-Q8_K_XL`).
- The first turns are llama.cpp's first token, except `bars_4x3`'s three on Flash-Next ("The", the near tie of
  20.4, as in V6). 10 first turns on Qwen4 and 5 on Flash-Next resumed from an earlier conversation's state.

### 22.7 Decision 11: no embedding cache, no splitting of encodes

Both were left out of V7 by the maintainer on 2026-12-12 ("neither"), to be recorded here with the numbers.
- **An embedding cache** would keep an image's rows after its request, so that a later request with the same image
  skips the encode. V6 already skips it in what matters most: a later turn of the same conversation resumes past the
  image (21.5, 120 of 120 later turns), so the image is neither encoded nor run again. A cache would help a new
  conversation that sends the same picture: 13.0 s on Qwen4 for an 8,160-token image, 0.38 s for a 1,000-token
  one, for the memory of the image's rows (float32 at the model's width, as the image calls read them).
- **Splitting an encode** across engine rounds would let the other sessions decode while a large image encodes: an
  encode holds up every session (20.8), 13.0 s for 8,160 tokens on Qwen4 and 15.6 s on Flash-Next. The fused
  attention halved that stall. Splitting would cut it into pieces of the encoder's blocks or attention tiles; each
  piece's state must stay resident between rounds (the encoder's state is backed per image, 20.3).

### 22.8 What V7 leaves

- **A start that builds the vision set** takes about 10.5 minutes more than V6's and holds 3.9 GiB more host memory
  on Flash-Next until the server stops, so it serves fewer positions (106,620 against 241,503); the next start loads
  the set (22.3). Freeing it (returning the compiler's heap to the system, ending the compile workers after a
  build) was not tried.
- **The text calls around an image** (0.15 to 0.3 s each) and **the slice boundary** that splits a stretch at
  multiples of 2,048 (a 12-row call, 0.20 s on Qwen4), with the call of 1 or 2 rows that ends a 4,096-token image's
  stretch on Flash-Next (0.8 s through the symbolic program, 22.2), are the engine's call plan, which V7 did not
  change (22.4).
- **The encode** is now the larger share of an image request's time (22.4) and still holds up every session.
- **Gufo is ahead per request** at the smaller sizes on both models and at every size on Flash-Next (22.5); where
  its lead comes from is not traced.
- **The padding's bound at a jump is proven on the CPU only:** no image call ran with a jump pending in the GPU
  checks (22.6).
- **Not V7's:** the positions below the native context with `--mmproj` (decision 9).

## 23. V8 results (2026-12-13)

V8 is done: the README, HANDOFF.md and the website cover images. No code changed, so no program set moves. The
numbers they give are V7's and V6's (sections 21 and 22). V7 had run its checks at the production session flags
only, so V8 ran them with one session too, a mode the README documents (23.1).
- **The README** has a section of its own, Images:
  - how to start a server with `--mmproj` and send an image from the OpenAI SDK;
  - the file (each model's own `mmproj-BF16.gguf`, given as a path), the modes and what `--mmproj` refuses;
  - the requests (`data:` URLs of PNG or JPEG in user messages, the 400s), the sizes (64 to 16,384 tokens of
    32×32 pixels), conversations resuming past their images and the Flash-Next near tie (21.4);
  - the references against llama.cpp (22.6), the time to first token at four sizes beside Gufo's (22.4, 22.5),
    with medians and totals and where the time goes;
  - the first start's build and memory (22.3), and the positions below the native context on Flash-Next
    `UD-Q4_K_XL` and Qwen4 `UD-Q8_K_XL` (decision 9, with V7's loaded starts: 237,579 to 241,503 and 928,071 to
    933,631);
  - the vision tools.

  It says that Flash-Next `UD-IQ4_XS` and the 27B are no longer re-verified, that the 27B refuses `--mmproj`, and
  that `UD-IQ4_XS` takes it but was never checked with images. Its introduction, its list of what is built and its
  layout name images too.
- **HANDOFF.md:** images in what is built, the comparison with Gufo, the mmproj files and their download, the
  first `--mmproj` start (3.9 GiB more on Flash-Next until a restart), how to check a vision change (its section
  3.4: `tools/vision_check.py`, the two proofs, `max_tokens` 1 beside the replay), the vision packages, the vision
  set's key, what vision leaves (its item 11, from 22.8) and decisions 9 to 12.
- **The website:** feature F-07 and the mmproj file on the home page, an Images section in the guide, Table 8 on
  the performance page (each file's times with Gufo's in brackets). `tests/test_site.py` passes, and the pages
  were looked at in headless Firefox at 1,280 and 390 pixels wide (`tools/site/shoot.sh`). The site is not
  published: that takes a push and the hand-started workflow (HANDOFF.md, section 8).
- **The release:** images are on `main` after `phase-2.1`, and the README and the site say so. Whether and when to
  tag a release is the maintainer's to decide; `tests/test_version.py` ties the version to the tag.

### 23.1 One session on V7's code

V7's checks (22.6) all ran with `--sessions`. A server with `--mmproj` and one session runs V7's one-session runners
(`Speeding` before V6's `ReuseVisionRunner` and `ReuseFlashVisionRunner`), which V6 had checked on its own code
(21.3) but no GPU run had reached on V7's. `tools/vision_check.py --speed refs state bitwise reuse resume` without
`--sessions`, 2026-12-13 09:22 to 09:36, on the code of 3671a96 (the tree held only these documents' edits), on the
scratch program directories of 22.6. Each file loaded the vision set its sessions runs had built: the two modes
share one key.

| File | refs | state | bitwise | reuse | resume | Took |
|---|---|---|---|---|---|---|
| Qwen4 `UD-Q4_K_XL` | PASS: 110 of 112, mean \|Δlogprob\| 0.031 | PASS, the 4 controls fail | identical, symbolic and padded to 1,024 | identical; second turn KL 1.5e-6 | PASS; the jump's KL 6.3e-4 | 3.3 min |
| Qwen4 `UD-Q8_K_XL` | PASS: 109 of 112, 0.020 | PASS, the controls fail | identical, both | identical; 1.9e-5 | PASS; 5.0e-3 | 3.6 min |
| Flash-Next `UD-Q4_K_XL` | PASS: 110 of 112, 0.024 | PASS, the controls fail | identical, both | identical; 4.1e-4 | PASS; 5.3e-3 | 6.2 min |

- **resume:** every variant passes on each file (the stretch end, inside an image, the text control, an edit, another
  image, the jump, a takeover); the edit's controls (skipped, doubled) fail. Image calls: 110 on each Qwen4 file
  and 118 on Flash-Next, 109 of them padded on each, none with a jump pending (as at the production flags, 22.6).
- **Lowest free memory:** 38.9 GiB on `UD-Q4_K_XL`, 25.9 GiB on `UD-Q8_K_XL`, 12.2 GiB on Flash-Next.
- **Not run with one session:** the proofs of section 8 (the dispatch is the same for every mode, 22.6) and the
  bench.

### 23.2 What V8 leaves

- **An outdated text in code:** `ugollm.vision.serve`'s module text and its refusal of other models (19.7). Editing
  them moves every vision set's key: about 10 minutes of building per file at the next `--mmproj` start. The other
  one, the `--mmproj` help in `server/serve.py`, was corrected after V8 with the maintainer's approval (23.3).
- **What V7 left** (22.8) stands: the call plan around an image, the encode holding up every session, Gufo's lead
  per request, the first start's memory, the padding's bound at a jump proven on the CPU only.

### 23.3 The `--mmproj` help (2026-12-13)

The help of `ugollm serve --mmproj` said "Qwen4-35B-A3B, one session, at its native context in this version" (V3's).
It now says "Qwen4-35B-A3B and Qwen3.8-Flash-Next, one session or --sessions N --batch-verify; not with --batch,
--draft-model or --yarn": what `ugollm.vision_speed.serve` accepts and refuses. "At its native context" went: the
positions fall below it on two files (decision 9). `src/ugollm/server/serve.py` runs in every server, so the
maintainer approved the change (AGENTS.md, rule 3), proved as HANDOFF.md 3.3 describes:

- **What changed:** the two files' syntax trees are equal apart from that help string. `ugollm serve --help` from
  each tree printed its own text, which shows that the change's tree, first on the path, was the one running.
- **The replay without `--mmproj`** (main 1711663 against a worktree holding the change, 12:32 to 12:45, the
  production flags, the scratch program directories of 22.6): IDENTICAL on Qwen4 `UD-Q4_K_XL`, `UD-Q8_K_XL` and
  Flash-Next `UD-Q4_K_XL`, 8 requests each. Every server loaded its saved programs.
- **Not run:** the golden records, which run `ugollm oracle check`: it builds the parser but never prints the help,
  and nothing else changed. No `--mmproj` server was started: that no vision set's key moves is inferred from the key
  code, which hashes `src/ugollm/vision` and `src/ugollm/vision_speed`, not `src/ugollm/server`.

