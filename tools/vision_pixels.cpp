// llama.cpp's own image decoding and Qwen3-VL image preprocessing, dumped to files for `tools/vision_capture.py
// pixels` (docs/08-vision.md, V2). It is built against the static libraries of the reference llama.cpp's
// `build-mtmd` directory (V0) by that command, never inside the reference tree.
//
// - Decoding is stb_image's, as `mtmd_helper_bitmap_init_from_buf` calls it: `stbi_load_from_memory(..., 3)`.
//   stb is compiled here from the same vendored header with the same (default) options, as static functions.
// - Preprocessing is llama.cpp's `mtmd_image_preprocessor_qwen3vl`, the class `mtmd.cpp` makes for the
//   `qwen3vl_merger` projector. Its settings are set by hand, copied from `mtmd-model.cpp`'s QWEN3VL case: 16-pixel
//   patches merged 2x2, bicubic, no padding, sizes rounded half to even, mean and std 0.5 (both mmproj files' own
//   values), and the token bounds given on the command line as `--image-min-tokens` and `--image-max-tokens` set
//   them.
//
// Modes:
//   sizes MIN MAX                  pairs "W H" on stdin -> "W H TW TH" on stdout: the preprocessed image's size
//   decode MIN MAX FILE OUT        FILE decoded -> OUT.rgb (H*W*3 bytes); prints "W H CHANNELS", then preprocesses
//   raw MIN MAX W H FILE OUT       FILE holds H*W*3 bytes of RGB, preprocessed
// Preprocessing writes OUT.f32, the normalised image as float32 (H*W*3, row-major RGB), and prints "TW TH".

#define STB_IMAGE_STATIC
#define STB_IMAGE_IMPLEMENTATION
#include "stb/stb_image.h"

#include "mtmd-image.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>

static mtmd_hparams settings(int min_tokens, int max_tokens) {
    mtmd_hparams h;
    h.patch_size = 16;
    h.n_merge = 2;
    const int patch_area = h.patch_size * h.patch_size * h.n_merge * h.n_merge;  // set_limit_image_tokens
    h.image_min_pixels = min_tokens * patch_area;
    h.image_max_pixels = max_tokens * patch_area;
    h.image_resize_algo = RESIZE_ALGO_BICUBIC;
    h.image_resize_pad = PAD_NONE;
    h.image_round_half_even = true;
    for (int i = 0; i < 3; i++) {
        h.image_mean[i] = 0.5f;
        h.image_std[i] = 0.5f;
    }
    return h;
}

static std::vector<uint8_t> slurp(const std::string & path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "cannot read %s\n", path.c_str());
        std::exit(1);
    }
    return std::vector<uint8_t>(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
}

static void dump(const std::string & path, const void * data, size_t bytes) {
    std::ofstream f(path, std::ios::binary);
    f.write(static_cast<const char *>(data), static_cast<std::streamsize>(bytes));
    if (!f) {
        std::fprintf(stderr, "cannot write %s\n", path.c_str());
        std::exit(1);
    }
}

static void preprocess(const mtmd_hparams & h, int w, int ht, const std::vector<uint8_t> & rgb, const std::string & out) {
    mtmd_image_preprocessor_qwen3vl pre(h);
    mtmd_image_u8 img;
    img.set_size({w, ht}, false);
    img.cpy_buf(rgb);
    mtmd_image_preproc_out result = pre.preprocess(img);
    const mtmd_image_f32 & entry = result.entries.at(0);
    const std::vector<float> & buf = entry.get_ro_buf();
    dump(out + ".f32", buf.data(), buf.size() * sizeof(float));
    std::printf("%d %d\n", entry.nx(), entry.ny());
}

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s sizes|decode|raw MIN MAX ...\n", argv[0]);
        return 2;
    }
    const std::string mode = argv[1];
    const mtmd_hparams h = settings(std::atoi(argv[2]), std::atoi(argv[3]));
    if (mode == "sizes") {
        mtmd_image_preprocessor_qwen3vl pre(h);
        int w, ht;
        while (std::cin >> w >> ht) {
            const mtmd_image_size s = pre.target_size({w, ht});
            std::printf("%d %d %d %d\n", w, ht, s.width, s.height);
        }
        return 0;
    }
    if (mode == "decode" && argc == 6) {
        const std::vector<uint8_t> file = slurp(argv[4]);
        int w, ht, channels;
        uint8_t * data = stbi_load_from_memory(file.data(), static_cast<int>(file.size()), &w, &ht, &channels, 3);
        if (!data) {
            std::fprintf(stderr, "stb_image cannot decode %s: %s\n", argv[4], stbi_failure_reason());
            return 1;
        }
        std::vector<uint8_t> rgb(data, data + static_cast<size_t>(w) * ht * 3);
        stbi_image_free(data);
        dump(std::string(argv[5]) + ".rgb", rgb.data(), rgb.size());
        std::printf("%d %d %d\n", w, ht, channels);
        preprocess(h, w, ht, rgb, argv[5]);
        return 0;
    }
    if (mode == "raw" && argc == 8) {
        const int w = std::atoi(argv[4]), ht = std::atoi(argv[5]);
        const std::vector<uint8_t> rgb = slurp(argv[6]);
        if (rgb.size() != static_cast<size_t>(w) * ht * 3) {
            std::fprintf(stderr, "%s holds %zu bytes, not %dx%dx3\n", argv[6], rgb.size(), w, ht);
            return 1;
        }
        preprocess(h, w, ht, rgb, argv[7]);
        return 0;
    }
    std::fprintf(stderr, "bad arguments for mode %s\n", mode.c_str());
    return 2;
}
