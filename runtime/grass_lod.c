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

static void host_grass_lod(Cpu *c) {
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
               bypass ? " (grass_clamp_bypass on: all 23 clamp sites removed)"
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
