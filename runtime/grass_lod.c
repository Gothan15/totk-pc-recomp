// The 1.4.3 far-grass uniform builder's view LOD factor load (patch set "grass", recomp/patches-v143.txt).
//
// Every other grass site multiplies the factor it loads by page +168 in place. This one, main+0xe77284
// (ldr s3, [x9, #0x4c]), is a host call instead, so the first factor the game actually uses can be logged once:
// the blade reach follows grass_range, but the game clamps view factor times page factor to at least 0.2454, and the view
// factor at 16:9 was unmeasured (about 0.6 at 21:9), so the log says where the clamp starts eating the requested
// reach. The callback performs the displaced load and the same multiplication, and writes no register but s3; the
// enclosing function saves x30 in its prologue, so the bl's link write is harmless. It runs once per far ring per
// frame while the grass set is on, and after the first log it is a load, a multiply and an atomic test.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#if __has_include("layout.h")
#include "layout.h"
#endif

#if __has_include("patches.h")
#include "patches.h"
#endif

#ifdef RT_PATCH_PAGE

#define HOST_GRASS_LOD (RT_PATCH_PAGE + 0xf40)
#define GRASS_LOD_CLAMP 0.2454f

// Experimental clamp probe (grass_clamp_probe, Graphics, restart): the exact clamp instructions after each
// grass load are not in this repo -- the patch sites only carry the load word -- so patching the clamp blind
// would mean guessing its length and registers. With the probe on, the first far-ring call reads the guest
// words around every known grass load site (recomp/patches-v143.txt, set grass) from main's image and logs
// them, flagging the clamp pattern other ports found: a mov/movk pair building 0x3e7b5003 (0.2454224), an
// fmax, an fmov from a general register, or a literal load of the constant. One log from a real 1.4.3 main
// pins each clamp site's address, length and registers, which is what a bypass patch needs. Nothing on
// screen changes; the scan runs once and only while the toggle is on. The 2026-12-17 logs pinned 22 of
// 23 load sites (set grassclamp in patches-v143.txt); the window runs to +192, and to +1024 for
// main+0xe75aa8 alone: that site loads scaled f into callee-saved s8, calls through a singleton and
// builds an object with no fcmp/fcsel in +192, so its clamp (if any) is later in the function or in a
// callee that receives the stored value. Chunked lines keep each log line inside the buffer.
static const uint32_t grass_load_sites[] = {
    0xe6a388, 0xe6c43c, 0xe6ea8c, 0xe7109c, 0xe73748, 0xe73fe0, 0xe7577c, 0xe75aa8,
    0xe75d24, 0xe77284, 0xe77988, 0xe797a0, 0x1f06158, 0x1f062ec, 0x1f06dec, 0x1f06f84,
    0x1f0788c, 0x1f07d54, 0x1f085fc, 0x1f086b8, 0x1f08784, 0x1f08850, 0x1f08cb0,
};
static const char *grass_clamp_word_kind(uint32_t w) {
    if ((w & 0xffffffe0u) == 0x528a0060u || (w & 0xffffffe0u) == 0x72a7cf60u) return " const0.2454";
    if ((w & 0xff20fc00u) == 0x1e204800u) return " fmax";
    if ((w & 0xfffffc00u) == 0x1e270000u) return " fmov-s-w";
    if ((w & 0xff000000u) == 0x1c000000u) return " ldr-s-lit";
    if ((w & 0xff20fc00u) == 0x1e202000u) return " fcmp";
    if ((w & 0xff200c00u) == 0x1e200c00u) return " fcsel";
    return "";
}
static void grass_clamp_probe(void) {
    static volatile int32_t done;
    if (__atomic_exchange_n(&done, 1, __ATOMIC_RELAXED)) return;
    if (!cfg_int("TOTK_GRASS_CLAMP_PROBE")) return;
#ifdef MOD_MAIN_BASE
    for (size_t i = 0; i < sizeof grass_load_sites / sizeof *grass_load_sites; i++) {
        uint32_t site = grass_load_sites[i];
        // Solo main+0xe75aa8 sigue sin clamp localizado: su s8 es callee-saved y la ventana +192 solo
        // ve la llamada virtual y la construcción del objeto, así que ese sitio se registra hasta +1024
        // en trozos del tamaño de la ventana normal para no truncar la línea del log.
        int last = site == 0xe75aa8 ? 1024 : 192;
        for (int start = -16; start <= last; start += 208) {
            char line[2048];
            int n = snprintf(line, sizeof line, "grass clamp probe: site main+%x:", site);
            int end = start + 204 < last ? start + 204 : last;
            for (int off = start; off <= end && n > 0 && (size_t)n < sizeof line - 24; off += 4) {
                uint32_t w;
                memcpy(&w, (const void *)(uintptr_t)(MOD_MAIN_BASE + site + (int64_t)off), sizeof w); // off is signed: a uint32 cast would add ~4 GiB for -16
                n += snprintf(line + n, sizeof line - (size_t)n, " %+d:%08x%s", off, w,
                              off == 0 ? " load" : grass_clamp_word_kind(w));
            }
            rt_log("%s", line);
        }
    }
    rt_log("grass clamp probe: done, %zu sites; send this log back, then turn grass_clamp_probe off",
           sizeof grass_load_sites / sizeof *grass_load_sites);
#else
    rt_log("grass clamp probe: no layout.h in this build, cannot read main's image");
#endif
}

static void host_grass_lod(Cpu *c) {
    grass_clamp_probe();
    float view, page;
    memcpy(&view, (const void *)(uintptr_t)(c->x[9] + 0x4c), sizeof view);
    memcpy(&page, (const uint8_t *)rt_patch_page() + 168, sizeof page);
    static volatile int32_t logged;
    if (view > 0 && page > 0 && !__atomic_exchange_n(&logged, 1, __ATOMIC_RELAXED)) {
        float product = view * page;
        int bypass = cfg_int("TOTK_GRASS_CLAMP_BYPASS");
        float effective = bypass || product > GRASS_LOD_CLAMP ? 1.0f / page : view / GRASS_LOD_CLAMP;
        rt_log("grass: view LOD factor f=%.4f observed, page factor %.3f, product %.4f (clamp %.4f); blade reach "
               "x%.2f effective of x%.2f requested%s",
               view, page, product, GRASS_LOD_CLAMP, effective, 1.0f / page,
               bypass ? " (grass_clamp_bypass on: 22 of 23 clamp sites removed, one builder still floors)"
               : product > GRASS_LOD_CLAMP ? "" : ", the clamp is capping the requested reach "
               "(grass_range 240 % asks exactly this reach for 36 % of the 400 % map area)");
    }
    float scaled = view * page;
    memcpy(&c->v[3], &scaled, sizeof scaled);
}

__attribute__((constructor)) static void grass_lod_register(void) {
    if (rt_game_version == 143) rt_register_host(HOST_GRASS_LOD, host_grass_lod);
}

#endif
