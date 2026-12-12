// GPU timestamps for the host effects (TOTK_FX_TIMES=1, default off): contact shadows/AO, water, SSR, god rays,
// volumetric fog,
// SMAA and the present colour pass (the game's picture and frame generation's generated picture separately).
// A begin/end pair brackets the commands an effect records; the results are read back later, without waiting,
// and a summary line (mean/max per effect) is logged about every ten seconds. With the knob off, begin returns
// an invalid token at once and records nothing: no queries and no extra barriers.
#pragma once

#include <vulkan/vulkan.h>

enum {
    VK_FX_CONTACT,
    VK_FX_WATER,
    VK_FX_SSR,
    VK_FX_GODRAYS,
    VK_FX_FOG,
    VK_FX_GI,
    VK_FX_PARTICLES,
    VK_FX_SMAA,
    VK_FX_WET,
    VK_FX_COLOR_REAL,
    VK_FX_COLOR_GENERATED,
    VK_FX_DOF,
    VK_FX_GRASS_FAR,
    VK_FX_SHADOW_FAR,
    VK_FX_FAR_DETAIL,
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
