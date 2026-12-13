// The 1.4.3 far-grass uniform builder's view LOD factor load (patch set "grass", recomp/patches-v143.txt), and the
// FOV normalisation of the grass and shadow-cascade reach (TOTK_LOD_FOV_MATCH, on by default).
//
// Every other grass site multiplies the factor it loads by page +168 in place. This one, main+0xe77284
// (ldr s3, [x9, #0x4c]), is a host call instead, so the factor the game actually uses is seen here once per far ring
// per frame while the grass set is on.
//
// The view factor f is the game's screen-size LOD term: grass distances divide by it, so a narrower field of view
// (the scope, a bow aim) lowers f and the same grass reaches further, and the shadow controller's cascade
// boundaries, computed from the camera each frame, move out with it. Measured at 16:9 in normal play f is 0.3810,
// while the game clamps the factor the grass code uses to at least 0.2454: zoomed in, f falls to that floor and the
// reach is f_normal / 0.2454 = 1.55 times the normal view's, before any preset factor. That is why grass tufts and
// tree shadows cover a marked stone or a tree line through the scope and stop short of them without it, even at
// grass_range 400 % (blades 200 %, page factor 0.5, product 0.1905 under the clamp) and shadow_range 300 %.
//
// Normalisation: keep the effective factor at the zoomed value. While f is above the clamp floor, page +168 is
// written as the requested factor divided by min(f / 0.2454, 1.6), so f times page +168 stays at
// 0.2454 times the requested factor -- the scope's effective factor -- in the normal view too, and the other grass
// sites pick the written value up from the page. The 1.6 cap bounds the extra reach (and with it the blade and
// far-ring area, which grows with its square) at wider shapes, where f is larger (about 0.6 at 21:9): there the
// normal view gets 1.6 of the 2.44 the scope would give. Zoomed in (f at or below the floor) the scale is 1 and
// nothing changes. The same scale multiplies the shadow cascade ends on page +64..+76 when shadow_range wrote them
// (the cascade set), so the boundaries the controller stores each frame move out by the scope's factor in the
// normal view as well; at shadow_range 100 the page holds no cascade ends and they stay the game's.
//
// The callback performs the displaced load and the multiplication, and writes no register but s3; the enclosing
// function saves x30 in its prologue, so the bl's link write is harmless. After the first calls it is a load, a
// divide, two compares and, only when the scale moved, the page writes.
#include <stdint.h>
#include <string.h>

#include "cfg.h"
#include "host.h"

#if __has_include("patches.h")
#include "patches.h"
#endif

#ifdef RT_PATCH_PAGE

#define HOST_GRASS_LOD (RT_PATCH_PAGE + 0xf40)
#define GRASS_LOD_CLAMP 0.2454f
#define LOD_FOV_SCALE_MAX 1.6f

// The reach scale for a view factor: 1 zoomed in, f over the clamp floor in the normal view, capped.
static float lod_fov_scale(float view) {
    if (!(view > GRASS_LOD_CLAMP)) return 1.0f;
    float scale = view / GRASS_LOD_CLAMP;
    return scale > LOD_FOV_SCALE_MAX ? LOD_FOV_SCALE_MAX : scale;
}

static void host_grass_lod(Cpu *c) {
    float view;
    memcpy(&view, (const void *)(uintptr_t)(c->x[9] + 0x4c), sizeof view);
    uint8_t *page = rt_patch_page();
    float requested;
    memcpy(&requested, page + 168, sizeof requested);

    // First call: remember what resolution.c asked for (the page factor and, when shadow_range is not 100, the
    // cascade ends), before the normalisation starts rewriting the page. Both settings are read at start, so the
    // remembered values stay the requested ones for the run.
    static float want_page, want_cascade[4], last_scale, logged_scale;
    static int match = -1, have_cascade, logged_zoom;
    if (match < 0) {
        match = cfg_bool("TOTK_LOD_FOV_MATCH");
        want_page = requested;
        memcpy(want_cascade, page + 64, sizeof want_cascade);
        have_cascade = want_cascade[0] > 0 && want_cascade[1] > want_cascade[0] &&
                       want_cascade[2] > want_cascade[1] && want_cascade[3] > want_cascade[2];
        last_scale = 0;
        logged_scale = 0;
    }
    if (!(view > 0) || !(want_page > 0)) {
        float scaled = view * requested;
        memcpy(&c->v[3], &scaled, sizeof scaled);
        return;
    }

    float scale = match ? lod_fov_scale(view) : 1.0f;
    float page_factor = want_page / scale;
    if (scale != last_scale) {
        last_scale = scale;
        memcpy(page + 168, &page_factor, sizeof page_factor);
        if (have_cascade) {
            float ends[4];
            for (int i = 0; i < 4; i++) ends[i] = want_cascade[i] * scale;
            memcpy(page + 64, ends, sizeof ends);
        }
    }
    // Log the first factor, each move of the scale worth a quarter (entering or leaving the scope), and the first
    // factor at or below the clamp floor, which is the scope's own f.
    float moved = scale - logged_scale;
    if (moved < 0) moved = -moved;
    if (!logged_scale || moved > 0.25f) {
        logged_scale = scale;
        rt_log("grass: view LOD factor f=%.4f observed, requested page factor %.3f, FOV normalisation x%.2f "
               "(page factor %.3f, effective %.4f, clamp %.4f)%s",
               view, want_page, scale, page_factor, view * page_factor, GRASS_LOD_CLAMP,
               match ? "" : ", off (TOTK_LOD_FOV_MATCH=0)");
    }
    if (view <= GRASS_LOD_CLAMP && !logged_zoom) {
        logged_zoom = 1;
        rt_log("grass: view LOD factor f=%.4f at or below the clamp %.4f (zoomed view); the normal view is "
               "normalised to this reach",
               view, GRASS_LOD_CLAMP);
    }
    float scaled = view * page_factor;
    memcpy(&c->v[3], &scaled, sizeof scaled);
}

__attribute__((constructor)) static void grass_lod_register(void) {
    if (rt_game_version == 143) rt_register_host(HOST_GRASS_LOD, host_grass_lod);
}

#endif
