"""tools/prebuild.py on the CPU: the entries it finds in a llama-swap config, the starts it makes of each, the
environment it gives them and what it reads in their logs."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

from conftest import REPO

_spec = importlib.util.spec_from_file_location("prebuild", REPO / "tools" / "prebuild.py")
assert _spec is not None and _spec.loader is not None
prebuild = importlib.util.module_from_spec(_spec)
sys.modules["prebuild"] = prebuild
_spec.loader.exec_module(prebuild)

UGOLLM = "/home/u/projects/tinyllm/.venv/bin/ugollm"
FLASH = "/m/Qwen3.8-Flash-Next/UD-Q4_K_XL/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf"
QWEN4 = "/m/Qwen4-35B-A3B-GGUF/UD-Q4_K_XL/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
MMPROJ = "/m/Qwen3.8-Flash-Next/mmproj-BF16.gguf"

# shaped like the maintainer's config: folded commands for ugollm, a podman entry with continued lines, env lists
CONFIG = {
    "healthCheckTimeout": 600,
    "models": {
        "halogen": {
            "cmd": "podman run --rm --name h-${PORT} -p ${PORT}:8731 \\\n  --device /dev/kfd \\\n  image:0.21\n",
            "proxy": "http://127.0.0.1:${PORT}",
        },
        "ugollm-flash": {
            "cmd": f"{UGOLLM} serve\n{FLASH}\n--host 127.0.0.1 --port ${{PORT}} --draft-temperature 1 --sessions 4"
            f" --batch-verify\n--mmproj {MMPROJ}\n",
            "env": ["DEV=KFD+AMD"],
        },
        "ugollm-qwen4": {
            "cmd": f"{UGOLLM} serve {QWEN4} --host 127.0.0.1 --port ${{PORT}} --sessions 8 --batch-verify\n",
            "env": ["DEV=KFD+AMD"],
        },
        "module-form": {"cmd": f"/venv/bin/python -m ugollm.cli serve {QWEN4} --port ${{PORT}}"},
        "maya": {"cmd": "/venv/bin/python /serve/server.py --port ${PORT}"},
        "empty": None,
    },
}


def test_only_ugollm_serve_entries_are_found_in_order() -> None:
    found = prebuild.entries(CONFIG)
    assert [e.name for e in found] == ["ugollm-flash", "ugollm-qwen4", "module-form"]
    flash = found[0]
    assert flash.argv[:3] == [UGOLLM, "serve", FLASH]
    assert flash.argv[-2:] == ["--mmproj", MMPROJ]
    assert flash.env == {"DEV": "KFD+AMD"}
    assert found[2].env == {}


def test_an_entry_is_built_a_set_at_a_time() -> None:
    flash, qwen4, plain = prebuild.entries(CONFIG)
    staged = prebuild.stages(flash.argv)
    assert [label for label, _ in staged] == ["model", "sessions", "images"]
    model, sessions, images = (a for _, a in staged)
    assert model == [UGOLLM, "serve", FLASH, "--host", "127.0.0.1", "--port", "${PORT}", "--draft-temperature", "1"]
    assert sessions == [*model, "--sessions", "4", "--batch-verify"]
    assert images == flash.argv
    assert [label for label, _ in prebuild.stages(qwen4.argv)] == ["model", "sessions"]
    assert prebuild.stages(plain.argv) == [("model", plain.argv)]
    only_images = [UGOLLM, "serve", FLASH, "--mmproj", MMPROJ]
    assert prebuild.stages(only_images) == [("model", [UGOLLM, "serve", FLASH]), ("images", only_images)]


def test_flags_are_removed_in_either_form() -> None:
    argv = ["ugollm", "serve", "m.gguf", "--sessions=4", "--batch", "--mmproj", "x.gguf", "--ctx", "8192"]
    assert prebuild.without(argv, prebuild.SESSIONS | prebuild.IMAGES) == ["ugollm", "serve", "m.gguf", "--ctx", "8192"]


def test_the_shell_variables_that_choose_programs_are_left_out() -> None:
    shell = {
        "PATH": "/usr/bin",
        "HOME": "/home/u",
        "UGOLLM_PROGRAM_CACHE": "/scratch",
        "BEAM": "2",
        "JITBEAM": "2",
        "AMD_LLVM": "1",
        "HCQ_VISIBLE": "0",
        "KFD_X": "1",
        "DEV": "CPU",
        "PYTHONPATH": "/other/tree/src",
        "DEVICE_NAME": "kept",
    }
    env, dropped = prebuild.environment(shell, {"DEV": "KFD+AMD"})
    assert env == {"PATH": "/usr/bin", "HOME": "/home/u", "DEVICE_NAME": "kept", "DEV": "KFD+AMD"}
    assert dropped == ["AMD_LLVM", "BEAM", "HCQ_VISIBLE", "JITBEAM", "KFD_X", "PYTHONPATH", "UGOLLM_PROGRAM_CACHE"]


def test_the_port_and_a_test_program_directory() -> None:
    argv = ["ugollm", "serve", "m.gguf", "--port", "${PORT}"]
    assert prebuild.with_port(argv, 5810) == ["ugollm", "serve", "m.gguf", "--port", "5810"]
    assert prebuild.with_programs(argv, None) == argv
    assert prebuild.with_programs([*argv, "--program-cache", "/a"], "/b") == [*argv, "--program-cache", "/b"]
    assert prebuild.option([*argv, "--host=0.0.0.0"], "--host") == "0.0.0.0"


def test_the_model_file_as_ugollm_reads_it() -> None:
    flash = prebuild.entries(CONFIG)[0]
    assert prebuild.model_path(flash.argv) == Path(FLASH)
    assert prebuild.floor([UGOLLM, "serve", "/no/such/file.gguf"]) == 10.0  # unreadable: the higher floor


def test_the_log_says_what_was_loaded_and_what_was_built() -> None:
    loaded = """23:06:26 start: /venv/bin/python -m ugollm.cli serve /m/Qwen4.gguf --port 8011
23:07:56 ugollm.serve batched draft-and-verify cycles from 2 requests at once: programs of 2 (1) sessions, loaded \
from /s/progs-qwen4/verify/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002-verify-ab12 (0.4s)
23:07:56 ugollm.serve vision encoder from mmproj-BF16.gguf; 22 programs loaded from \
/s/progs-qwen4/vision/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002-vision-5ef9c7dcdd2d101f (0.2s)
23:07:56 ugollm.serve serving Qwen4-35B-A3B on http://127.0.0.1:8011/v1 (context 1048576)"""
    built, lines = prebuild.summarize(loaded)
    assert not built
    assert lines == [
        "programs of 2 (1) sessions, loaded from verify/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002-verify-ab12 (0.4s)",
        "22 programs loaded from vision/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002-vision-5ef9c7dcdd2d101f (0.2s)",
    ]
    model = (
        "14:32:21 ugollm.serve loaded Qwen4.gguf in 20.4s (own code, ugollm.qwen4: 30 Delta), 2 MTP drafts per step,"
        " copied blocks of 15; 38 programs loaded from /s/progs-qwen4/Qwen4-UD-Q4_K_XL-5de30fd7a9c05861 (1.7s),"
        " running each once"
    )
    assert prebuild.summarize(model) == (
        False,
        ["38 programs loaded from Qwen4-UD-Q4_K_XL-5de30fd7a9c05861 (1.7s), running each once"],
    )
    saved = """19:45:00 ugollm.serve vision encoder from mmproj-BF16.gguf; compiled (programs not loaded: none saved \
for this model, these settings and these sources); ready in 640.8s
19:45:00 ugollm.serve vision programs saved to /s/progs-flash/vision/Flash-vision-1e03 (24 MB, 0.3s)"""
    built, lines = prebuild.summarize(saved)
    assert built
    assert lines == [
        "compiled (programs not loaded: none saved for this model, these settings and these sources)",
        "vision programs saved to vision/Flash-vision-1e03 (24 MB, 0.3s)",
    ]
