"""The image reference records of docs/08-vision.md, step V0 (tests/golden/vision, `tools/vision_capture.py`): each
record names images that are there, at the grid their size gives, within the token bounds of decision 3."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import pytest

GOLDEN = Path(__file__).parent / "golden" / "vision"
RECORDS = sorted(GOLDEN.glob("*.json"))
WRAP = "<|vision_start|><|image_pad|><|vision_end|>"
FILES = {"qwen4-35b-a3b-ud-q4_k_xl.json", "qwen4-35b-a3b-ud-q8_k_xl.json", "qwen3.8-flash-next-ud-q4_k_xl.json"}


def png_size(path: Path) -> tuple[int, int]:
    """(width, height) from a PNG's header."""
    head = path.read_bytes()[:24]
    assert head[:8] == b"\x89PNG\r\n\x1a\n" and head[12:16] == b"IHDR", path
    width, height = struct.unpack(">II", head[16:24])
    return int(width), int(height)


def test_a_record_per_file_in_scope() -> None:
    assert {p.name for p in RECORDS} == FILES


@pytest.mark.parametrize("path", RECORDS, ids=lambda p: p.stem)
def test_record(path: Path) -> None:
    record = json.loads(path.read_text())
    assert record["mmproj"] == "mmproj-BF16.gguf"  # decision 6
    assert record["bounds"] == [64, 16_384]  # decision 3
    assert record["llama_cpp"].startswith("v1.1.1 ")
    assert len(record["prompts"]) == 7
    for name, prompt in record["prompts"].items():
        assert prompt["text"].count(WRAP) == len(prompt["images"]), name
        for image in prompt["images"]:
            width, height = png_size(GOLDEN / "images" / image["file"])
            assert width % 32 == 0 and height % 32 == 0, image  # aligned: neither side resizes
            assert image["grid"] == [height // 32, width // 32], image
            assert image["tokens"] == image["grid"][0] * image["grid"][1]
            assert 64 <= image["tokens"] <= 16_384, image
        assert prompt["evaluated"] > sum(i["tokens"] + 2 for i in prompt["images"]), name
        assert len(prompt["steps"]) == 16, name
        for step in prompt["steps"]:
            assert len(step["top"]) == 8 and step["top"][0][0] == step["token"], name  # greedy


def test_one_image_spans_several_prefill_calls() -> None:
    """Section 7: a reference image above 2,048 tokens on every file."""
    for path in RECORDS:
        largest = max(i["tokens"] for p in json.loads(path.read_text())["prompts"].values() for i in p["images"])
        assert largest > 2_048, path.name
