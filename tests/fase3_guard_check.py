"""Fase 3 guard: switches, defaults and the FG floor/pacing stay as shipped. No game files."""
import pathlib, re, sys
R = pathlib.Path(__file__).resolve().parent.parent
def read(p): return (R/p).read_text(encoding="utf-8")
cfg = read("runtime/cfg.c")
problems = []
for key, default in [("FG_PACING","symmetric"),("FG_MIN_DRAWN","50"),("HITCH_SPREAD","1"),("WB_ASYNC","0")]:
    if not re.search(rf'\{{"{key}", "{default}",', cfg): problems.append(f"{key} default is not {default}")
    if cfg.count(f'"{key}",') < 2: problems.append(f"{key} missing from known[] or metas[]")
if 'rt_knob("CHUNK_LEAN", "0")' not in read("runtime/vk_exec.c"): problems.append("chunk_lean not off by default")
if "replay config:" not in read("runtime/vk_exec.c"): problems.append("replay A/B config line missing")
fg = read("runtime/vk_fg.cpp")
for s in ["TOTK_FG_MIN_DRAWN", "suspended below", "min_drawn + 5"]:
    if s not in fg: problems.append(f"vk_fg.cpp missing {s}")
be = read("runtime/vk_backend.c")
for s in ["TOTK_FG_PACING", "fs_last_real"]:
    if s not in be: problems.append(f"vk_backend.c missing {s}")
if "TOTK_HITCH_SPREAD" not in read("runtime/vk_memory.c"): problems.append("hitch spread missing")
wb = read("runtime/vk_texture.c")
if "TOTK_WB_ASYNC" not in wb or "plat_thread_join" not in wb: problems.append("wb_async join missing")
for p in problems: print(p)
print(f"fase3 guard: {len(problems)} problems")
sys.exit(1 if problems else 0)
