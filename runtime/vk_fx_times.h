// GPU timestamps for the host effects (TOTK_FX_TIMES=1, default off): contact shadows/AO, the own far
// shadows (vk_shadow_own.c), SSR, god rays,
// SMAA, the AA temporal resolve/debug split (vk_smaa.c), the depth capture of the depth-aware sharpening
// (vk_color.c; its sharpening, the chromatic aberration and the film grain ride the colour pass below) and
// the present colour pass (the game's
// picture and frame generation's generated picture separately).
// A begin/end pair brackets the commands an effect records; the results are read back later, without waiting,
// and a summary line (mean/max per effect) is logged about every ten seconds. With the knob off, begin returns
// an invalid token at once and records nothing: no queries and no extra barriers.
#pragma once

#include <vulkan/vulkan.h>

enum {
    VK_FX_CONTACT,   // contact march: alone, or the XeGTAO composite dispatch that carries it (vk_contact.c)
    VK_FX_AO,        // AO chain: prefilter, horizons and a-trous (in place, the contact march rides it)
    VK_FX_SHADOW_FAR,   // the own far shadow map and its composite (vk_shadow_own.c)
    VK_FX_SSR,
    VK_FX_GODRAYS,
    VK_FX_FOG,   // the volumetric fog raymarch and its blend (vk_fog.c; with clouds too, the shared march)
    VK_FX_CLOUDS,   // the light cloud band alone, fog vanilla (vk_fog.c)
    VK_FX_SMAA,
    VK_FX_AA,   // the SMAA T2x resolve and the AA debug split, after the SMAA passes
    VK_FX_SHARPEN_DEPTH,   // the linear-depth copy the depth-aware sharpening reads (vk_color.c)
    VK_FX_COLOR_REAL,
    VK_FX_COLOR_GENERATED,
    VK_FX_N
};

// One in-flight measurement. effect < 0: not timed (knob off, no timestamps on the queue, or every slot of the
// effect still awaiting its result); end then does nothing.
typedef struct {
    int effect;
    int slot;
    unsigned generation;
} VkFxTime;

// Records the opening timestamp into cb (through the recorder thread when it owns cb, as every vkCmd* here does).
// Call it only once the effect is sure to record its work, so an early return cannot strand the slot.
VkFxTime vk_fx_times_begin(VkCommandBuffer cb, int effect);
// Records the closing timestamp and queues the pair for deferred readback.
void vk_fx_times_end(VkCommandBuffer cb, VkFxTime t);
// Before the device goes away (the query pool's life, as frame generation's): reads back what is ready, logs a
// last summary if any samples are unreported, and destroys the pool. Idempotent.
void vk_fx_times_release(void);
