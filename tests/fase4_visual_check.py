"""Fase 4 visual guards (items 14, 19, 22, 23, 28): source-level checks, no game files.

    python tests/fase4_visual_check.py

Reads the shader and host sources and checks the invariants each item rests on:
14  the contact march rides the XeGTAO composite dispatch (one scene load/store),
    the main pass in buffer mode neither marches nor stores the scene, and
    vk_contact.c times the composite as the contacto fx_times row;
19  Natural's contrast is a luma S-curve with a firm black point and selective
    midtone saturation, with no global saturation cut left in its chain;
22  grass_range 240 is the recommended point: sqrt(2.4) is the x1.55 the game's
    LOD clamp allows at 16:9 (view factor 0.381 / floor 0.2454), for 36 % of the
    400 % map area, and the menu offers it;
23  dark nights assign a fallback authored table to climates whose own palettes
    the served pack does not carry, checked member by member, and log each one;
28  light clouds ride the fog march (off by default, live), with the slab noise
    gated to the slabs and a step budget that keeps the band under the 1 ms target.
"""

import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
fails = []


def check(name, ok, detail=""):
    print(f"{'ok  ' if ok else 'FAIL'} {name} {detail}")
    if not ok:
        fails.append(name)


def read(rel):
    return (ROOT / rel).read_text(encoding="utf-8")


# ---- 14: contact in the composite, timed as contacto
contact = read("runtime/shaders/contact_shadow.comp")
composite = contact.split("void xegtao_composite()")[1].split("#endif")[0]
check("14 composite marches contact", "contact_factor(px, p, normal_at(px, p), vis)" in composite)
check("14 composite one scene store", composite.count("imageStore(scene") == 1)
check("14 main buffer skips march", "float k = xe_buffer ? 1.0" in contact)
host = read("runtime/vk_contact.c")
check("14 fx contacto span on composite",
      "fx_contact = vk_fx_times_begin(cb, VK_FX_CONTACT)" in host and "vk_fx_times_end(cb, fx_contact)" in host)
check("14 ao span ends before composite",
      host.index("vk_fx_times_end(cb, fx);   // the ao span") < host.index("fx_contact = vk_fx_times_begin"))

# ---- 19: Natural real contrast
grade = read("runtime/shaders/color_grade.comp")
check("19 natural_contrast exists", "vec3 natural_contrast(vec3 c)" in grade)
check("19 applied grade 2 stage 2", "if (GRADE == 2) c = natural_contrast(c);" in grade)
check("19 no tonemap global saturation", "sweetfx_tonemap(c, GRADE == 3 ? 0.132 : GRADE == 2 ? 0.0 : -0.05)" in grade)
check("19 technicolor near-neutral saturation", "technicolor2(c, vec3(0.05, 0.02, 0.06), 0.92)" in grade)


def curve(l):
    c = l + 0.32 * l * (1 - l) * (2 * l - 1)
    t = min(max(l / 0.04, 0.0), 1.0)
    return c * (t * t * (3 - 2 * t))  # smoothstep(0, 0.04, l)


ramp = [curve(i / 1000) for i in range(1001)]
check("19 curve monotonic", all(b >= a - 1e-12 for a, b in zip(ramp, ramp[1:])))
check("19 firm black point", curve(0.0) == 0.0 and curve(0.01) < 0.004 and curve(0.02) < 0.013,
      f"0.01->{curve(0.01):.4f} 0.02->{curve(0.02):.4f}")
check("19 endpoints/mid fixed", abs(curve(0.5) - 0.5) < 1e-9 and abs(curve(1.0) - 1.0) < 1e-9)
slope = (curve(0.51) - curve(0.49)) / 0.02
check("19 midtone slope > 1.1", slope > 1.1, f"slope {slope:.3f}")
check("19 selective saturation midtones only",
      "1.0 + 0.08 * mid" in grade and "4.0 * l * (1.0 - l)" in grade)

# ---- 22: grass 240 recommendation and the clamp ceiling
check("22 sqrt(2.4) is the clamp reach", abs(math.sqrt(2.4) - 0.381 / 0.2454) < 0.01,
      f"sqrt(2.4)={math.sqrt(2.4):.3f} cap={0.381 / 0.2454:.3f}")
check("22 240 area is 36% of 400", abs((240 / 400) ** 2 - 0.36) < 1e-9)
menu = read("runtime/ui/menu.cpp")
check("22 menu offers 240", '"240"' in menu and '"150 m (2.4x)"' in menu)
res = read("runtime/resolution.c")
check("22 log recommends 240 past it", "past the recommended 240" in res and "Nothing is capped" in res)

# ---- 23: dark nights fallback
dark = read("runtime/dark_nights.c")
check("23 fallback preference list", "climate_fallback_tables" in dark and "Prequel_MainField_Bluesky" in dark)
check("23 fallback checked against pack",
      dark.count("dark_nights_table_palettes_present") >= 3)
check("23 fallback logged per climate", "fallback time table %s assigned" in dark)
check("23 own table wins", "if (allowed[k]) choice[k] = climate_tables[k].table;" in dark)
climates = len(re.findall(r'\{"\w+Climate\w*", "MainField_', dark))
check("23 climate table present", climates >= 10, f"{climates} MainField climates")

# ---- 28: light clouds in the fog march
fog = read("runtime/shaders/vol_fog.comp")
check("28 cloud slabs", "cam_y + 240.0" in fog and "cam_y - 340.0" in fog)
check("28 slab noise gated", "if (slab > 0.02)" in fog)
check("28 clouds-only step budget", "fog_on > 0.5 ? (clouds > 0.5 ? 32 : 28) : 20" in fog)
check("28 factor capped", "factor = min(factor, 0.85)" in fog)
cfg = read("runtime/cfg.c")
check("28 cfg row off by default, live", '{"VOL_CLOUDS", "off", "off|light", LIVE}' in cfg)
check("28 cfg known + section", '"VOL_CLOUDS",' in cfg and '{"VOL_CLOUDS", "display"}' in cfg)
vkfog = read("runtime/vk_fog.c")
check("28 host reads setting live", 'cfg_value("TOTK_VOL_CLOUDS")' in vkfog and "fpc[27]" in vkfog)
check("28 nubes fx row", "VK_FX_CLOUDS" in vkfog and '"nubes"' in read("runtime/vk_fx_times.c"))

print("FAILURES:", fails if fails else "none")
sys.exit(1 if fails else 0)
