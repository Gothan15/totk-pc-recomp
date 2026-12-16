"""Fase 3 guard: switches, defaults and the FG floor/pacing stay as shipped. No game files."""
import pathlib, re, sys
R = pathlib.Path(__file__).resolve().parent.parent
def read(p): return (R/p).read_text(encoding="utf-8")
cfg = read("runtime/cfg.c")
problems = []
for key, default in [("HITCH_SPREAD","1")]:
    if not re.search(rf'\{{"{key}", "{default}",', cfg): problems.append(f"{key} default is not {default}")
    if cfg.count(f'"{key}",') < 2: problems.append(f"{key} missing from known[] or metas[]")
if 'rt_knob("CHUNK_LEAN", "0")' not in read("runtime/vk_exec.c"): problems.append("chunk_lean not off by default")
if "replay config:" not in read("runtime/vk_exec.c"): problems.append("replay A/B config line missing")
if "TOTK_HITCH_SPREAD" not in read("runtime/vk_memory.c"): problems.append("hitch spread missing")
for p in problems: print(p)
print(f"fase3 guard: {len(problems)} problems")
sys.exit(1 if problems else 0)
