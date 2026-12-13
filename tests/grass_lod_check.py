"""Check runtime/grass_lod.c: the normal view keeps the scope's grass and shadow reach.

Compiles the actual file with stub cfg.h/host.h/patches.h (no game data, no runtime build) and drives its host
callback with the view LOD factors measured in play: 0.3810 at 16:9 in the normal view, the game's 0.2454 clamp
floor zoomed in, and about 0.6 at 21:9. The requested page factor is 0.5 (grass_range 400 %, blades 200 %) and the
cascade ends are shadow_range 300 %'s 60, 120, 240 and 480 m.

Usage: grass_lod_check.py --cc <clang> --out <new-directory>
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

STUBS = {
    'cfg.h': '#pragma once\nint cfg_bool(const char *name);\n',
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
#include <math.h>
#include <stdio.h>
#include <string.h>

const int rt_game_version = 143;
static unsigned char page[4096];
static void (*host_fn)(Cpu *);
int cfg_bool(const char *name) { (void)name; return 1; }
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
    page_put(168, 0.5f);
    page_put(64, 60); page_put(68, 120); page_put(72, 240); page_put(76, 480);

    // Normal view at 16:9: scale 0.3810 / 0.2454 = 1.5526, effective factor the scope's 0.2454 * 0.5.
    float f = 0.3810f;
    memcpy(view + 0x4c, &f, sizeof f);
    host_grass_lod(&c);
    float s3;
    memcpy(&s3, &c.v[3], sizeof s3);
    check("normal page factor", page_f(168), 0.5f / 1.5526f);
    check("normal effective factor", s3, 0.1227f);
    check("normal cascade far end", page_f(76), 480 * 1.5526f);

    // Zoomed in at the clamp floor: scale 1, the requested values back, same effective factor.
    f = 0.2454f;
    memcpy(view + 0x4c, &f, sizeof f);
    host_grass_lod(&c);
    memcpy(&s3, &c.v[3], sizeof s3);
    check("scope page factor", page_f(168), 0.5f);
    check("scope effective factor", s3, 0.1227f);
    check("scope cascade far end", page_f(76), 480);

    // Wider shape: the scale caps at 1.6 instead of 0.6 / 0.2454 = 2.445.
    f = 0.6f;
    memcpy(view + 0x4c, &f, sizeof f);
    host_grass_lod(&c);
    check("wide page factor", page_f(168), 0.5f / 1.6f);
    check("wide cascade far end", page_f(76), 480 * 1.6f);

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
