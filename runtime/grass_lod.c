// The 1.4.3 far-grass uniform builder's view LOD factor load (patch set "grass", recomp/patches-v143.txt), and the
// FOV normalisation of the grass and shadow-cascade reach (TOTK_LOD_FOV_MATCH, on by default).
//
// Every other grass site multiplies the factor it loads by page +168 in place. This one, main+0xe77284
// (ldr s3, [x9, #0x4c]), is a host call instead, so the factor the game actually uses is seen here once per far ring
// per frame while the grass set is on (resolution.c switches that set on for the normalisation even at
// grass_range 100, with the game's own page values).
//
// The view factor f is the game's screen-size LOD term: grass distances divide by it, so a narrower field of view
// (the scope, a bow aim) lowers f and the same grass reaches further, and the shadow controller's cascade
// boundaries, computed from the camera each frame, move out with it. Measured at 16:9 in normal play f is 0.3810.
//
// What 0.2454 is, and is not: it is the floor the game clamps the PRODUCT f * page +168 to (the clamp sits after
// the load every grass site multiplies at), so the clamped blade reach tops out at f / 0.2454 times the game's
// (1.55 at 16:9) however small the page factor goes -- at grass_range 400 % (page factor 0.5) the product is
// 0.1905 in the normal view and lower still zoomed in, clamped to 0.2454 in both, so the blades already reach as
// far without the scope as with it. It is NOT the scope's f: no session has measured that yet, and treating the
// clamp as the zoomed f (the first version of this normalisation) scaled the far ring and the cascades by
// f / 0.2454 = 1.55 and no more, while the scope's own ratio f_normal / f_scope is larger -- the normal view
// stayed short of the scope, which is what was reported.
//
// Normalisation: keep the reach at the zoomed value. The reference is the smallest f a zoom has shown
// this install: learned here when f falls below the reference in effect, kept in totk.ini (lod_fov_ref, written
// by cfg_set) so the next start starts calibrated, and 0.2454 only as the proxy before any zoom has been seen.
// While f is above the reference, page +168 is written as the requested factor divided by
// min(f / reference, 4.5), so f times page +168 stays at reference times the requested factor -- the scope's
// effective factor -- in the normal view too, and the other grass sites pick the written value up from the page.
// Zoomed in (f at or below the reference) the scale is 1 and nothing changes. The same scale multiplies the
// shadow cascade ends on page +64..+76 (resolution.c writes the game's 20/40/80/160 there at shadow_range 100
// when the normalisation is on, so the cascades are normalised at every shadow_range), so the boundaries the
// controller stores each frame move out by the scope's factor in the normal view as well.
//
// Why page +168 alone did not move the grass in play (the session after this normalisation shipped, grass_range
// 400 %, shadow_range 300 %): the log read f=0.3810, reference 0.0875 learned, scale capped at 2.50, page +168
// read back 0.2000, product 0.0762, clamped 0.2454, cascade far end read back 1200 m -- and the reach stayed
// where it was. At grass_range 400 % the requested product is already 0.3810 * 0.5 = 0.1905, under the clamp,
// so every grass site that clamps the product reads 0.2454 before and after the rewrite: dividing page +168
// further changes a value the clamp then erases. The far rings have a second lever that no clamp sits on: the
// fade-out pair of each ring is multiplied by page +172 + 4 * ring (the e772a0 site; resolution.c puts
// sqrt(100 / grass_range) there for ring 0 and 1 for the rest, which is how grass_range itself moves ring 0),
// and the uniform's distances grow as that factor shrinks. So the normalisation divides the ring factors on
// page +172..+184 by the same scale: that is the write that moves the far grass in the normal view, by the
// scale, whatever the product clamp does to page +168. Page +168 keeps its scaling for the sites and the
// grass_range values where the product is above the clamp and the factor still bites.
//
// The cap is 4.5, not 2.5: the learned reference in that same session is 0.0875, so the scope's own ratio is
// 0.3810 / 0.0875 = 4.35 and a 2.5 cap left the normal view at 57 % of the scope's reach even where the scale
// did bite (the cascades). 4.5 admits the measured scope ratio and still bounds a deeper zoom -- the Purah Pad
// camera at full zoom teaching a reference far below the scope's -- with LOD_FOV_REF_MIN under it. The cost is
// the one the cap was bounding, now paid in full: far-ring area grows with the square of the scale and the
// cascade texel with the scale, so a dense meadow at grass_range 400 % and shadow_range 300 % is the expensive
// case; lod_fov_match = 0 remains the way back.
//
// The log is the proof of application, not of intention: each line reads page +168, the ring 0 fade factor and
// the cascade ends back after writing them, and prints the product and its clamped value, so a session log shows the factor the grass
// sites and the cascade controller actually picked up, the reference in effect and whether it was learned or is
// still the clamp proxy.
//
// The callback performs the displaced load and the multiplication, and writes no register but s3; the enclosing
// function saves x30 in its prologue, so the bl's link write is harmless. A spin lock serialises the statics:
// the far ring builder can run on more than one guest thread, and two first calls must not capture each other's
// rewritten page as the requested values.
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "cfg.h"
#include "host.h"

#if __has_include("patches.h")
#include "patches.h"
#endif

#ifdef RT_PATCH_PAGE

#define HOST_GRASS_LOD (RT_PATCH_PAGE + 0xf40)
#define GRASS_LOD_CLAMP 0.2454f   // floor on f * page +168 in the grass code; not the scope's f (see above)
#define LOD_FOV_SCALE_MAX 4.5f   // admits the measured scope ratio 0.3810 / 0.0875 = 4.35 (see above)
#define LOD_FOV_REF_MIN 0.05f     // a learned reference below this is a cutscene's f, not a zoom's

static volatile int32_t lod_lock;
static void lod_lock_take(void) {
    while (__atomic_exchange_n(&lod_lock, 1, __ATOMIC_ACQUIRE)) {
    }
}
static void lod_lock_drop(void) { __atomic_store_n(&lod_lock, 0, __ATOMIC_RELEASE); }

// The reach scale for a view factor against the zoom reference: 1 zoomed in, f over the reference in the normal
// view, capped.
static float lod_fov_scale(float view, float reference) {
    if (!(view > reference)) return 1.0f;
    float scale = view / reference;
    return scale > LOD_FOV_SCALE_MAX ? LOD_FOV_SCALE_MAX : scale;
}

static void host_grass_lod(Cpu *c) {
    float view;
    memcpy(&view, (const void *)(uintptr_t)(c->x[9] + 0x4c), sizeof view);
    uint8_t *page = rt_patch_page();

    lod_lock_take();
    // First call: the switch, the reference in effect, and what resolution.c asked for (the page factor and the
    // cascade ends), before the normalisation starts rewriting the page. Both settings are read at start, so the
    // remembered values stay the requested ones for the run. The capture retries until the page factor is there:
    // a first call that saw an unwritten page must not latch want_page at 0 and disable the normalisation for
    // the whole run.
    static float want_page, want_cascade[4], want_ring[4], reference, logged_scale;
    static int match = -1, have_cascade, have_ring, captured, learned;
    if (match < 0) {
        match = cfg_bool("TOTK_LOD_FOV_MATCH");
        double ref = cfg_double("TOTK_LOD_FOV_REF");
        learned = ref >= LOD_FOV_REF_MIN && ref < GRASS_LOD_CLAMP;
        reference = learned ? (float)ref : GRASS_LOD_CLAMP;
    }
    if (!captured) {
        float requested;
        memcpy(&requested, page + 168, sizeof requested);
        if (requested > 0) {
            want_page = requested;
            memcpy(want_cascade, page + 64, sizeof want_cascade);
            have_cascade = want_cascade[0] > 0 && want_cascade[1] > want_cascade[0] &&
                           want_cascade[2] > want_cascade[1] && want_cascade[3] > want_cascade[2];
            memcpy(want_ring, page + 172, sizeof want_ring);
            have_ring = want_ring[0] > 0 && want_ring[1] > 0 && want_ring[2] > 0 && want_ring[3] > 0;
            captured = 1;
        }
    }
    if (!(view > 0) || !captured) {
        float requested;
        memcpy(&requested, page + 168, sizeof requested);
        float scaled = view * requested;
        memcpy(&c->v[3], &scaled, sizeof scaled);
        lod_lock_drop();
        return;
    }

    // Learn the zoom reference: a view factor well under the one in effect is a deeper zoom than any seen
    // before. Persist it so the next start is calibrated before the first scope use; the save is a few lines
    // of totk.ini, once per new minimum.
    if (match && view >= LOD_FOV_REF_MIN && view < reference * 0.98f) {
        reference = view;
        learned = 1;
        char value[32];
        snprintf(value, sizeof value, "%.4f", (double)reference);
        cfg_set("TOTK_LOD_FOV_REF", value);
        cfg_save();
        rt_log("grass: zoom view LOD factor f=%.4f learned as the FOV reference (lod_fov_ref=%s); the normal "
               "view is normalised to this reach",
               view, value);
        logged_scale = 0;   // the next line proves the new scale on the page
    }

    float scale = match ? lod_fov_scale(view, reference) : 1.0f;
    float page_factor = want_page / scale;
    // Write whenever the page does not already hold the factor in effect, not only when the scale moved: a
    // reset page (or a first call at the zoomed scale) must not leave the sites reading the requested factor
    // while this callback returns the normalised one.
    float on_page;
    memcpy(&on_page, page + 168, sizeof on_page);
    if (on_page != page_factor) memcpy(page + 168, &page_factor, sizeof page_factor);
    if (have_cascade) {
        float ends[4], on_page_ends[4];
        for (int i = 0; i < 4; i++) ends[i] = want_cascade[i] * scale;
        memcpy(on_page_ends, page + 64, sizeof on_page_ends);
        if (memcmp(on_page_ends, ends, sizeof ends)) memcpy(page + 64, ends, sizeof ends);
    }
    // The far-ring fade factors: the lever the product clamp does not erase (see the header). Dividing them by
    // the scale moves every ring's fade-out out by the scale in the normal view and restores the requested
    // factors zoomed in, where the scale is 1.
    if (have_ring) {
        float rings[4], on_page_rings[4];
        for (int i = 0; i < 4; i++) rings[i] = want_ring[i] / scale;
        memcpy(on_page_rings, page + 172, sizeof on_page_rings);
        if (memcmp(on_page_rings, rings, sizeof rings)) memcpy(page + 172, rings, sizeof rings);
    }
    // Log the first factor and each move of the scale worth a quarter (entering or leaving the scope), reading
    // the page back after the writes: the values printed are the ones the grass sites and the cascade
    // controller pick up, and the clamped product is what the blade code's floor makes of them.
    float moved = scale - logged_scale;
    if (moved < 0) moved = -moved;
    if (!logged_scale || moved > 0.25f) {
        logged_scale = scale;
        float read_page, read_ring, read_near, read_far, product = view * page_factor;
        memcpy(&read_page, page + 168, sizeof read_page);
        memcpy(&read_ring, page + 172, sizeof read_ring);
        memcpy(&read_near, page + 64, sizeof read_near);
        memcpy(&read_far, page + 76, sizeof read_far);
        rt_log("grass: view LOD factor f=%.4f, reference %.4f (%s), FOV normalisation x%.2f applied: page +168 "
               "read back %.4f (requested %.3f), product %.4f, clamped %.4f, far-ring fade factor read back %.4f "
               "(requested %.3f), cascade ends read back %.0f..%.0f m%s",
               view, reference, learned ? "learned zoom" : "clamp proxy, no zoom seen yet", scale, read_page,
               want_page, product, product > GRASS_LOD_CLAMP ? product : GRASS_LOD_CLAMP, read_ring,
               have_ring ? want_ring[0] : 0.0f, read_near, read_far,
               match ? "" : ", off (TOTK_LOD_FOV_MATCH=0)");
    }
    float scaled = view * page_factor;
    memcpy(&c->v[3], &scaled, sizeof scaled);
    lod_lock_drop();
}

__attribute__((constructor)) static void grass_lod_register(void) {
    if (rt_game_version == 143) rt_register_host(HOST_GRASS_LOD, host_grass_lod);
}

#endif
