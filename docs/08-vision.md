# Vision: images through the mmproj files

Status: plan, 2026-12-10; all seven decisions of section 13 answered by 2026-12-11. Nothing in it is built yet.
Sections 1–7 are the analysis, 8–9 the design, section 11 the steps (V0–V8), section 13 the decisions.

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
  the base key, as the batched sets in `verify/` are. `KEPT = 4` then never evicts a text set.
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
| V1–V2 | none (`src/ugollm/vision`, tools, tests) | none (the vision set's own key) | — |
| V2, decision 7 | `server/app.py`: media parts refused without a handler | none (`app.py` is not hashed) | all, so the replay proof on the three files |
| V3–V6 | `server/serve.py`: the argument and one dispatch | none (`serve.py` is not hashed) | all, so the replay proof on the three files |
| V7 | none | none | — |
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
- **Resize:** Pillow's bicubic, which llama.cpp's resize ports (`mtmd-image.cpp:201`). V2 checks that the pixels
  agree.
- **Patches:** cut into 16×16×3 patches in the merge order of section 3, as a float array of (patches, 768).
- **Host-side tables:**
  - each patch's 2-D rotary rows, (patches, 72);
  - the bilinear interpolation of the 48×48 position table, (patches, 1,152);
  - the M-RoPE positions of each image token.

  All depend only on the grid, and are cached by grid.

### 9.3 The encoder in tinygrad

- **Weights:** loaded from the GGUF with tinygrad's reader, which takes BF16 (type 30) and the 4-D patch kernels.
  - The two patch kernels are summed once at load, for still images.
  - Weights are converted to float16 when every value converts exactly (V1 counts those that don't). BF16's range
    is wider than float16's.
- **Arithmetic:** float16 inputs to the matrix products with float32 accumulation. Residual stream, LayerNorm,
  softmax and GELU in float32.
- **Shapes:** one program set over a symbolic patch count, padded to a multiple of 64, with masks, not one program
  per image size.
- **Attention:** full and non-causal, with head 72, 16 heads and no grouping.
  - The largest image, 16,384 tokens, has 65,536 patches. Its score matrix would hold 16 × 65,536² values per
    layer (275 GB in float32), and even 4,096 tokens' 16,384 patches would need 17 GB. So it is never
    materialised whole.
  - The first version loops over query tiles sized by the work (a tile's scores within a fixed fraction of free
    memory).
  - A flash-style kernel follows in V7 if V1's numbers call for it.
- **Memory** is sized by the image, not by a preset. An image whose scratch does not fit gets an error that says
  so (rule 8: no artificial limit).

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

**Checked in V0, before anything else is built,** with text only:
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
  the vocabulary size plus a serial from a registry of images by content hash.
  - So two different images never match, and the same image in the next turn does.
  - The vision runner turns the ids back into 248056 for the session, and finds the image (its embeddings and
    grid) in the registry.
  - No shared engine file changes.
  - V2 lists every place prompt ids reach (sampling penalties, logging, metrics), and checks that none indexes
    the vocabulary with them. Identity ids reach the engine with V3's first image request.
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
  - an image in a system message (Flash-Next's template refuses it; Qwen4's is made to match);
  - a count of placeholders that does not match the images;
  - an image whose scratch does not fit.

### 9.8 Program sets, build time, disk

- **Text sets:** the vision server loads the existing saved sets as they are (base and `verify/`). No rebuild.
- **The vision set,** per model file, holds:
  - the encoder programs, shared by the three files apart from the merger's last projection, so one set per model;
  - the embedding prefill program;
  - the table-copy and rotation programs.
- **Build minutes and disk** are measured in V3–V4 and written here. For comparison, a whole Qwen4 set takes 13 to
  21 minutes, and `programs-qwen4` with both quants and `verify/` holds 149 MB.
- **First starts with `--mmproj`** add the encoder's weights (0.9 GB) and its scratch to memory. They run under the
  guard with `FLOOR_GIB` (rule 2), Flash-Next `UD-Q4_K_XL` at 4 sessions first, since its margin is the smallest.

## 10. Estimates (inferred, to be measured in V1)

Per patch, the encoder's matrix products are about 840 MFLOP:
- 27 layers of 30.4 MFLOP (QKV, output, up, down);
- the patch embedding;
- a quarter of the merger.

Attention adds 124,416·N² FLOP for N patches.

| Image | Tokens | Patches N | Products | Attention | Total |
|---|---:|---:|---:|---:|---:|
| 512×512 | 256 | 1,024 | 0.86 TFLOP | 0.13 TFLOP | ~1.0 TFLOP |
| 1024×1024 | 1,024 | 4,096 | 3.4 TFLOP | 2.1 TFLOP | ~5.5 TFLOP |
| 2048×2048 | 4,096 | 16,384 | 13.8 TFLOP | 33 TFLOP | ~47 TFLOP |
| 4096×4096 | 16,384 | 65,536 | 55 TFLOP | 534 TFLOP | ~590 TFLOP |

- **Encode time:** at an assumed 20 TFLOP/s sustained, a 1024×1024 image would encode in about 0.3 s and a
  2048×2048 one in about 2.4 s. The largest image is dominated by attention: about 30 s. The sustained rate is an
  assumption, not a measurement; V1 measures it.
- **The language model's prefill of the image tokens comes on top.** It runs at today's rates. The README's agent
  replay (2026-12-10, each step's new part of 1.3k to 4.8k tokens) gives Qwen4 `UD-Q4_K_XL` 2,135 tok/s,
  `UD-Q8_K_XL` 1,900 and Flash-Next `UD-Q4_K_XL` 1,122. So 1,024 image tokens take about 0.5 s on Qwen4 and 0.9 s
  on Flash-Next. The largest image, 16,384 tokens, would take about 8 s on Qwen4 `UD-Q4_K_XL` and 15 s on
  Flash-Next at those rates, on top of its encoding.

## 11. Plan

| Step | Work | Done when |
|---|---|---|
| V0. Reference and probes | No serving code. (1) **Reference capture:** llama-server (CPU) with `--mmproj`, `--image-min-tokens 64` and `--image-max-tokens 16384` on each of the three files. Top-8 log-probabilities and a 16-token greedy continuation, for 7 image prompts: synthetic aligned PNGs at 64, 256, 1,024 and 4,096 tokens (the last spans three prefill calls; section 7 says how its size is chosen on Flash-Next), one 4:3 image, one aligned crop of a real screenshot, and one prompt with two images. Each reference's image token count is asserted against the expected grid. CPU time per image recorded. Stored as golden records under `tests/golden/vision/`. (2) **Encoder stages:** build `llama-mtmd-debug` in a separate build directory of `.ref` (the reference `llama-server` build is not reconfigured) and dump one image's stages. (3) **The frame-shift probe** of 9.5 (runs A and B, and 1, 8 and 64 rounds), on Qwen4 `UD-Q4_K_XL` and Flash-Next `UD-Q4_K_XL`, alone and with `--sessions 2 --batch-verify` and a second session decoding between B's shifted calls. (4) Confirm on Flash-Next that its table is a buffer the loaded programs read, as on Qwen4. (5) Read the original model's preprocessor configuration to confirm the bounds of decision 3 (64 to 16,384); a difference goes to the maintainer. | References stored for the three files. The probe's B equals A within a gate set from A's run-to-run spread, on both models, alone and in sessions, and the second session's request lines are unchanged. The rounding after 64 rounds is stated. Or the probe shows what else holds positions, and section 9.5 is revised before V1. |
| V1. Encoder | `ugollm.vision`: GGUF loading, the encoder over a symbolic patch count, attention in query tiles, its program set. `tools/vision_reference.py` (numpy float64). Encode times at 256, 1,024, 4,096 and 16,384 tokens. | Every stage within a gate set from its measured error against float64. The reference itself agrees with llama.cpp's stage dumps. Times and memory per size in section 10, replacing the estimates. |
| V2. Preprocessing and requests | Decoding, sizing, resize, patches, host tables. Image parts in messages, expansion of `<|image_pad|>`, identity ids, and the list of every place prompt ids reach (9.6). In a commit of its own, the 400 for media parts without `--mmproj` (decision 7, section 8). CPU tests. | Pixel-for-pixel agreement with llama.cpp's resize on unaligned images (or the gap measured and stated). No place indexes the vocabulary with a prompt id, or each one that does is handled. CPU suite green. Without `--mmproj`, an image, video or audio part gets a 400 and text requests are unchanged: the replay on the three files is IDENTICAL to main's. |
| V3. Qwen4, one session | Subclass of the Qwen4 session: the embedding prefill program, the frame shift, the vision runner. `--mmproj` dispatch. | V0's references on `UD-Q4_K_XL`, then `UD-Q8_K_XL`, within the measured gate (top-1 and log-probabilities, as the golden records do), the image that spans three prefill calls included. Proof of section 8 on the three files. Build time and disk of the vision set stated. |
| V4. Flash-Next, one session | The same for Flash-Next `UD-Q4_K_XL`, copied, not shared, where it differs. | As V3, on Flash-Next, with its largest multi-call reference (section 7). |
| V5. Sessions | The vision runner on `--sessions N --batch-verify` for both models. Admission counts image tokens. | An image request beside text requests: the text requests' lines equal those of the same run without the image request, as far as the decision of 2026-12-07 (docs/07, 8) allows. The image request's output equals V3's and V4's alone within the gate. First start at the production session counts under `FLOOR_GIB`. |
| V6. Reuse | Identity ids through the engine, rotation back on reuse, a session taken over, checkpoints. | A second turn after an image runs only its new tokens. A turn that resumes from a checkpoint inside an image, or in the 3 tokens after it, gives the same output as a cold run, within the gate, with no second rotation. An edit before an image gives the same output as a cold run of the edited prompt, within the gate. A different image of the same size is never reused. |
| V7. Speed | Flash-style encoder attention if V1 calls for it. Embedding cache. Gufo's numbers on the same images, if a Gufo build is at hand. | Per-request medians stated beside totals, with dates and sources (rule 7). |
| V8. Documents | README section, HANDOFF.md, website. | README covers `--mmproj` before any tag or push, and says that Flash-Next `UD-IQ4_XS` is no longer re-verified. |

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

## 14. Risks and open questions

- **The frame shift is new.** If V0 finds another place that holds positions, section 9.5 is revised, or option
  (a) is brought back to the maintainer (decision 2).
- **Rounding that accumulates.** Keys are rounded again at every rotation, and a long conversation with many
  images rotates its earliest keys many times (section 7). If V0's 64-round run drifts beyond the gate, the
  results go to the maintainer with option (a) as the alternative (decision 2).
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
  layer's activations exceed float16's range, those products stay in float32. V1 measures this.
- **The CPU reference is slow on large images.** V0 records how slow, and the references stay at sizes it can do.
