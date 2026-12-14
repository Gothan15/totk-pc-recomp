"""Check runtime/grass_lod.c: the normal view keeps the scope's grass and shadow reach.

Compiles the actual file with stub cfg.h/host.h/patches.h (no game data, no runtime build) and drives its host
callback with the view LOD factor measured in play at 16:9 in the normal view (0.3810) and a scope factor below
the game's 0.2454 product clamp, which is not the scope's f: the first zoom teaches the reference (lod_fov_ref),
and only then does the normal view scale by f over that reference instead of f over the clamp. The requested page
factor is 0.5 (grass_range 400 %, blades 200 %), the far-ring fade factors are 0.5, 1, 1, 1 (ring 0's
sqrt(100 / 400)) and the cascade ends are shadow_range 300 %'s 60, 120, 240 and 480 m. The scope factor is the
0.0875 a real session learned, so the normal view's scale is the measured 0.3810 / 0.0875 = 4.35, under the 4.5
cap. At grass_range 400 % the product f * page +168 is under the clamp before and after scaling, so the ring
fade factors -- divided by the scale -- are the write that moves the far grass; they are checked beside the
page factor and the cascade ends.

Usage: grass_lod_check.py --cc <clang> --out <new-directory>
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STUBS = {
    'cfg.h': '#pragma once\nint cfg_bool(const char *name);\ndouble cfg_double(const char *name);\nvoid cfg_set(const char *name, const char *value);\nint cfg_save(void);\n',
    'host.h': """#pragma once
#include <stdint.h>
typedef struct { uint64_t x[31]; uint64_t v[32]; } Cpu;
extern const int rt_game_version;
void rt_log(const char *fmt, ...);
void *rt_patch_page(void);
void rt_register_host(uint64_t addr, void (*fn)(Cpu *));
""",
    'patches.h': '#pragma once\n#define RT_PATCH_PAGE 0x7003adf000ULL\n',
}

MAIN = r'''
#include "cfg.h"
#include "host.h"
#include <math.h>
#include <stdio.h>
#include <string.h>

const int rt_game_version = 143;
static unsigned char page[4096];
static void (*host_fn)(Cpu *);
int cfg_bool(const char *name) { (void)name; return 1; }
double cfg_double(const char *name) { (void)name; return 0; }   // no learned reference yet
static char saved_ref[32];
void cfg_set(const char *name, const char *value) {
    if (!strcmp(name, "TOTK_LOD_FOV_REF")) snprintf(saved_ref, sizeof saved_ref, "%s", value);
}
int cfg_save(void) { return 1; }
void rt_log(const char *fmt, ...) { (void)fmt; }
void *rt_patch_page(void) { return page; }
void rt_register_host(uint64_t addr, void (*fn)(Cpu *)) { (void)addr; host_fn = fn; }

#include "grass_lod.c"

static float page_f(int off) { float f; memcpy(&f, page + off, sizeof f); return f; }
static void page_put(int off, float f) { memcpy(page + off, &f, sizeof f); }

static unsigned failures;
static void check(const char *what, float got, float want) {
    int ok = fabsf(got - want) < 0.01f;
    printf("%s %s: got %.4f want %.4f\n", ok ? "PASS" : "FAIL", what, got, want);
    failures += !ok;
}

int main(void) {
    static unsigned char view[0x80];
    Cpu c;
    memset(&c, 0, sizeof c);
    c.x[9] = (uint64_t)(uintptr_t)view;
    float f, s3;

    // An unwritten page first: the capture must not latch want_page at 0 for the whole run.
    f = 0.3810f;
    memcpy(view + 0x4c, &f, sizeof f);
    host_fn(&c);
    check("unwritten page factor", page_f(168), 0);

    page_put(168, 0.5f);
    page_put(172, 0.5f); page_put(176, 1); page_put(180, 1); page_put(184, 1);
    page_put(64, 60); page_put(68, 120); page_put(72, 240); page_put(76, 480);

    // Normal view before any zoom: the reference is still the 0.2454 clamp proxy, scale 0.3810 / 0.2454.
    host_fn(&c);
    memcpy(&s3, &c.v[3], sizeof s3);
    check("proxy page factor", page_f(168), 0.5f / 1.5526f);
    check("proxy effective factor", s3, 0.1227f);
    check("proxy ring 0 fade factor", page_f(172), 0.5f / 1.5526f);
    check("proxy ring 1 fade factor", page_f(176), 1.0f / 1.5526f);
    check("proxy cascade far end", page_f(76), 480 * 0.3810f / 0.2454f);

    // Through the scope f falls below the clamp: that f is learned and persisted as the reference, the scale
    // is 1 zoomed in, and the requested values are back on the page.
    f = 0.0875f;
    memcpy(view + 0x4c, &f, sizeof f);
    host_fn(&c);
    memcpy(&s3, &c.v[3], sizeof s3);
    check("scope page factor", page_f(168), 0.5f);
    check("scope effective factor", s3, 0.04375f);
    check("scope ring 0 fade factor", page_f(172), 0.5f);
    check("scope ring 1 fade factor", page_f(176), 1.0f);
    check("scope cascade far end", page_f(76), 480);
    printf("%s learned reference persisted: got %s want 0.0875\n",
           !strcmp(saved_ref, "0.0875") ? "PASS" : "FAIL", saved_ref);
    failures += strcmp(saved_ref, "0.0875") != 0;

    // Back in the normal view the scale is f over the learned reference: the measured 0.3810 / 0.0875 = 4.354,
    // under the 4.5 cap (the old 2.5 cap left this at 57 % of the scope's reach). The product stays under the
    // clamp either way, so the ring fade factors carry the far grass and the cascade ends carry the shadows.
    f = 0.3810f;
    memcpy(view + 0x4c, &f, sizeof f);
    host_fn(&c);
    memcpy(&s3, &c.v[3], sizeof s3);
    check("learned page factor", page_f(168), 0.5f / 4.3543f);
    check("learned effective factor", s3, 0.3810f * 0.5f / 4.3543f);
    check("learned ring 0 fade factor", page_f(172), 0.5f / 4.3543f);
    check("learned ring 1 fade factor", page_f(176), 1.0f / 4.3543f);
    check("learned cascade near end", page_f(64), 60 * 4.3543f);
    check("learned cascade far end", page_f(76), 480 * 4.3543f);

    // A page reset under the same scale is rewritten on the next call, not left at the requested factor.
    page_put(168, 0.5f);
    page_put(172, 0.5f);
    page_put(76, 480);
    host_fn(&c);
    check("reset page factor rewritten", page_f(168), 0.5f / 4.3543f);
    check("reset ring 0 fade factor rewritten", page_f(172), 0.5f / 4.3543f);
    check("reset cascade far end rewritten", page_f(76), 480 * 4.3543f);

    printf("Grass LOD FOV normalisation: %u failures\n", failures);
    return failures ? 1 : 0;
}
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cc', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    for name, text in STUBS.items():
        (out / name).write_text(text)
    (out / 'main.c').write_text(MAIN)
    shutil.copy(ROOT / 'runtime' / 'grass_lod.c', out / 'grass_lod.c')
    exe = out / 'grass_lod_check'
    subprocess.run([args.cc, '-std=c11', '-Wall', '-Wextra', '-Werror', '-I', str(out),
                    str(out / 'main.c'), '-o', str(exe), '-lm'],
                   check=True)
    return subprocess.run([str(exe)]).returncode


if __name__ == '__main__':
    sys.exit(main())
