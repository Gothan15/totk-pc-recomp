"""The Legion 1080p/144 preset's backup, apply and exact restore, in production cfg.c.

    python tests/legion_preset_check.py --cc clang --out build/legion-preset-check

Compiles runtime/cfg.c and runtime/input_map.c with the synthetic platform adapters of
tests/legion_preset_check.c and runs it in a scratch folder: applying copies totk.ini to
totk.ini.before-legion first and applies nothing without that verified copy, applying twice
keeps the first copy, restoring returns every preset key to its exact prior state (value or
unset) and keeps unrelated settings, and an environment-set preset key refuses both
directions. No game files, no build of the game.
"""
import argparse
import os
from pathlib import Path
import subprocess


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cc", default="clang")
    parser.add_argument("--source", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, default=None,
                        help="scratch folder to build and run in (default: build/legion-preset-check)")
    args = parser.parse_args()
    source = args.source.resolve()
    out = (args.out or source / "build" / "legion-preset-check").resolve()
    if not any(out.is_relative_to(source / p) for p in ("build", "generated")):
        parser.error("--out must be under the selected checkout's build/ or generated/")
    out.mkdir(parents=True, exist_ok=True)
    exe = out / "legion_preset_check.exe"
    subprocess.run([
        args.cc, "-std=gnu11", "-Wall", "-Wextra", "-Werror", "-I", str(source / "runtime"),
        str(Path(__file__).with_suffix(".c")), str(source / "runtime/cfg.c"),
        str(source / "runtime/input_map.c"), "-lm", "-o", str(exe),
    ], check=True)
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith("TOTK_")}
    env["TOTK_DEVICE_PROFILE"] = "desktop"
    run = subprocess.run([str(exe)], cwd=out, env=env)
    raise SystemExit(run.returncode)


if __name__ == "__main__":
    main()
