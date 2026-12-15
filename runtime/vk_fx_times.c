// GPU timestamps for the host effects (vk_fx_times.h). The pattern follows frame generation's timing
// (vk_fg.cpp vk_fg_mark: ALL_COMMANDS timestamps, results read back frames later, never waited for) and the ASTC
// decode timing (vk_astc.c: a slot is reset on the host after its read, so its availability bit can never be a
// stale one from the slot's previous use). That host reset needs hostQueryReset; without it, or without
// timestamps on the graphics queue, the knob logs once and nothing is measured.
//
// Each summary is followed by one "fx context:" line with the settings the window ran under (colour profile and
// its four values, auto exposure, god rays, volumetric fog, AO, AA, far shadows, water, dark nights), read at
// the summary, so a window can be compared with another without guessing what was on. There is no host-side
// weather/rain source to log: the game's weather state lives in guest memory (the thunderstorm patch reads it
// in recomp/patches-v143.txt) and nothing in the runtime tracks it, so the line says weather=unknown and the
// route label of the run (tools/perf_bench.py) is what records rain. Inventing a value here would poison every
// comparison built on the line.
//
// Slots are per effect: a begin takes a free one, an end queues it for readback, and later begins harvest the
// oldest queued pairs whose results are ready (a bounded number each, so the recording threads never stall on
// the GPU). An effect whose slots are all still awaiting results simply goes untimed that once, counted as
// skipped in the summary. Recording the two timestamps happens under the lock, so release cannot destroy the
// pool between a begin and its end; the commands themselves go through the recorder thread when it owns the
// command buffer (vk_rec.h, included by vk.h), in order with the effect's own commands.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_fx_times.h"

#define SLOTS 64                       // measurements of one effect awaiting readback before it goes untimed
#define LOG_EVERY_NS 10000000000ull    // a summary line about every ten seconds of play
#define HARVEST_MAX 64                 // pairs read back per begin, at most

static const char *const fx_names[VK_FX_N] = {"contacto", "ao", "sombras lejanas", "ssr", "godrays", "niebla", "nubes",
                                              "smaa", "aa", "nitidez profundidad", "color real", "color generado"};

enum { ST_UNKNOWN, ST_OFF, ST_ON, ST_UNAVAILABLE };
enum { SLOT_FREE, SLOT_RECORDING, SLOT_PENDING };

static PlatMutex fx_lock = PLAT_MUTEX_INIT;
static volatile int fx_state = ST_UNKNOWN;
static VkQueryPool fx_pool;
static VkDevice fx_device;
static double fx_ms_per_tick;
static uint64_t fx_mask;               // the queue's valid timestamp bits
static unsigned fx_generation;         // bumped by release, so a token from before it cannot end into a new pool
static uint8_t fx_slot_state[VK_FX_N][SLOTS];
static int fx_next[VK_FX_N];           // where the slot search of each effect starts
static struct {
    int effect, slot;
} fx_pending[VK_FX_N * SLOTS + 1];     // ended pairs awaiting readback, oldest first (+1: full is not empty)
static unsigned fx_pend_head, fx_pend_tail;
static struct {
    double sum_ms, max_ms;
    uint64_t n;
} fx_stats[VK_FX_N];
static uint64_t fx_skipped;            // occurrences left untimed in the interval (no free slot)
static uint64_t fx_last_log_ns;

static uint32_t query_index(int effect, int slot) { return ((uint32_t)effect * SLOTS + (uint32_t)slot) * 2; }

// The knob and the pool, once (fx_lock held). 1 when timing is on for this device.
static int fx_init_locked(VkCtx *c) {
    if (fx_state == ST_OFF || fx_state == ST_UNAVAILABLE) return 0;
    if (fx_state == ST_ON && fx_pool && fx_device == c->device) return 1;
    if (fx_state == ST_UNKNOWN) {
        const char *e = cfg_get("TOTK_FX_TIMES");
        if (!e || !*e || !strcmp(e, "0")) {
            __atomic_store_n(&fx_state, ST_OFF, __ATOMIC_RELEASE);
            return 0;
        }
    }
    // A new device (a shutdown that never reached release): the old pool went with it, so only the bookkeeping
    // is dropped here, never destroyed through the wrong device.
    fx_pool = VK_NULL_HANDLE;
    memset(fx_slot_state, 0, sizeof fx_slot_state);
    memset(fx_next, 0, sizeof fx_next);
    memset(fx_stats, 0, sizeof fx_stats);
    fx_pend_head = fx_pend_tail = 0;
    fx_skipped = 0;
    fx_last_log_ns = plat_now_ns();

    VkPhysicalDeviceVulkan12Features f12 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceFeatures2 f2 = {.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, .pNext = &f12};
    vkGetPhysicalDeviceFeatures2(c->phys, &f2);
    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &nq, NULL);
    VkQueueFamilyProperties *qp = calloc(nq ? nq : 1, sizeof *qp);
    if (qp) vkGetPhysicalDeviceQueueFamilyProperties(c->phys, &nq, qp);
    uint32_t bits = qp && c->gfx_family < nq ? qp[c->gfx_family].timestampValidBits : 0;
    free(qp);
    float period = c->props.limits.timestampPeriod;
    VkQueryPoolCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
                                .queryType = VK_QUERY_TYPE_TIMESTAMP,
                                .queryCount = VK_FX_N * SLOTS * 2};
    if (!f12.hostQueryReset || !bits || !(period > 0) ||
        vkCreateQueryPool(c->device, &qi, NULL, &fx_pool) != VK_SUCCESS) {
        rt_log("fx times: TOTK_FX_TIMES=1 but the queue has no usable timestamps (hostQueryReset %d, valid bits "
               "%u, period %.3f ns): effects not timed",
               (int)f12.hostQueryReset, bits, (double)period);
        fx_pool = VK_NULL_HANDLE;
        __atomic_store_n(&fx_state, ST_UNAVAILABLE, __ATOMIC_RELEASE);
        return 0;
    }
    vkResetQueryPool(c->device, fx_pool, 0, VK_FX_N * SLOTS * 2);
    fx_device = c->device;
    fx_ms_per_tick = (double)period / 1e6;
    fx_mask = bits >= 64 ? ~0ull : (1ull << bits) - 1;
    __atomic_store_n(&fx_state, ST_ON, __ATOMIC_RELEASE);
    rt_log("fx times: GPU timestamps on for contacto, ao, sombras lejanas, ssr, godrays, niebla, nubes, smaa, aa, nitidez "
           "profundidad and the present "
           "colour pass (TOTK_FX_TIMES=1); a summary every ~10 s");
    return 1;
}

// Takes in the oldest ended pairs whose results are ready (fx_lock held), at most max of them. Never waits:
// a pair the GPU has not reached yet stays queued for a later begin.
static void fx_harvest_locked(VkCtx *c, unsigned max) {
    while (max-- && fx_pend_head != fx_pend_tail) {
        int effect = fx_pending[fx_pend_head].effect, slot = fx_pending[fx_pend_head].slot;
        uint64_t r[4];   // result and availability of the pair, 64-bit each
        if (vkGetQueryPoolResults(c->device, fx_pool, query_index(effect, slot), 2, sizeof r, r, 16,
                                  VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT) != VK_SUCCESS ||
            !r[1] || !r[3])
            return;
        double ms = (double)((r[2] - r[0]) & fx_mask) * fx_ms_per_tick;
        fx_stats[effect].sum_ms += ms;
        if (ms > fx_stats[effect].max_ms) fx_stats[effect].max_ms = ms;
        fx_stats[effect].n++;
        vkResetQueryPool(c->device, fx_pool, query_index(effect, slot), 2);
        fx_slot_state[effect][slot] = SLOT_FREE;
        fx_pend_head = (fx_pend_head + 1) % (VK_FX_N * SLOTS + 1);
    }
}

// The interval's summary (fx_lock held): builds the line and clears the interval; the caller logs it after
// unlocking. An empty string when no effect ran in the interval.
static void fx_summary_locked(char *line, size_t size) {
    line[0] = 0;
    size_t at = 0;
    for (int e = 0; e < VK_FX_N; e++) {
        if (!fx_stats[e].n) continue;
        int wrote = snprintf(line + at, size - at, "%s%s %.3f/%.3f ms (n=%llu)", at ? ", " : "fx times: ",
                             fx_names[e], fx_stats[e].sum_ms / (double)fx_stats[e].n, fx_stats[e].max_ms,
                             (unsigned long long)fx_stats[e].n);
        if (wrote < 0 || (size_t)wrote >= size - at) break;
        at += (size_t)wrote;
    }
    if (at && fx_skipped) snprintf(line + at, size - at, ", omitidas %llu", (unsigned long long)fx_skipped);
    memset(fx_stats, 0, sizeof fx_stats);
    fx_skipped = 0;
    fx_last_log_ns = plat_now_ns();
}

// The settings of the window just summarised, one line (see the header comment). Every key read here has a row
// in cfg.c metas[], so cfg_value/cfg_double/cfg_bool cannot stop the game on an unset key.
static void fx_context_log(void) {
    rt_log("fx context: color_preset=%s brightness=%.0f contrast=%.0f saturation=%.0f gamma=%.2f "
           "auto_exposure=%s speed=%.0f comp=%+.0f god_rays=%s vol_fog=%s ao=%s/%s strength=%.0f radius=%.0f "
           "aa=%s shadow_far=%s water=%s dark_nights=%s weather=unknown (no host source; label the route)",
           cfg_value("TOTK_COLOR_PRESET"), cfg_double("TOTK_COLOR_BRIGHTNESS"), cfg_double("TOTK_COLOR_CONTRAST"),
           cfg_double("TOTK_COLOR_SATURATION"), cfg_double("TOTK_COLOR_GAMMA"),
           cfg_bool("TOTK_COLOR_AUTO_EXPOSURE") ? "on" : "off", cfg_double("TOTK_COLOR_AUTO_EXPOSURE_SPEED"),
           cfg_double("TOTK_COLOR_AUTO_EXPOSURE_COMP"), cfg_value("TOTK_GOD_RAYS"), cfg_value("TOTK_VOL_FOG"),
           cfg_value("TOTK_AO_MODE"), cfg_value("TOTK_AO_QUALITY"), cfg_double("TOTK_AO_STRENGTH"),
           cfg_double("TOTK_AO_RADIUS"), cfg_value("TOTK_FXAA"), cfg_value("TOTK_SHADOW_FAR"),
           cfg_value("TOTK_WATER_REFLECTIONS"), cfg_value("TOTK_DARK_NIGHTS"));
}

VkFxTime vk_fx_times_begin(VkCommandBuffer cb, int effect) {
    VkFxTime none = {-1, -1, 0};
    if (effect < 0 || effect >= VK_FX_N) return none;
    int state = __atomic_load_n(&fx_state, __ATOMIC_ACQUIRE);
    if (state == ST_OFF || state == ST_UNAVAILABLE) return none;   // the knob off: nothing recorded, no lock
    VkCtx *c = vk_ctx();
    if (!c) return none;
    char line[512];
    line[0] = 0;
    VkFxTime t = none;
    plat_mutex_lock(&fx_lock);
    if (fx_init_locked(c)) {
        fx_harvest_locked(c, HARVEST_MAX);
        if (plat_now_ns() - fx_last_log_ns >= LOG_EVERY_NS) fx_summary_locked(line, sizeof line);
        for (int i = 0; i < SLOTS; i++) {
            int slot = (fx_next[effect] + i) % SLOTS;
            if (fx_slot_state[effect][slot] != SLOT_FREE) continue;
            fx_slot_state[effect][slot] = SLOT_RECORDING;
            fx_next[effect] = (slot + 1) % SLOTS;
            t = (VkFxTime){effect, slot, fx_generation};
            vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, fx_pool, query_index(effect, slot));
            break;
        }
        if (t.effect < 0) fx_skipped++;
    }
    plat_mutex_unlock(&fx_lock);
    if (line[0]) rt_log("%s", line), fx_context_log();
    return t;
}

void vk_fx_times_end(VkCommandBuffer cb, VkFxTime t) {
    if (t.effect < 0) return;
    plat_mutex_lock(&fx_lock);
    if (fx_pool && t.generation == fx_generation && fx_slot_state[t.effect][t.slot] == SLOT_RECORDING) {
        vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, fx_pool, query_index(t.effect, t.slot) + 1);
        fx_slot_state[t.effect][t.slot] = SLOT_PENDING;
        fx_pending[fx_pend_tail].effect = t.effect, fx_pending[fx_pend_tail].slot = t.slot;
        fx_pend_tail = (fx_pend_tail + 1) % (VK_FX_N * SLOTS + 1);
    }
    plat_mutex_unlock(&fx_lock);
}

void vk_fx_times_release(void) {
    if (__atomic_load_n(&fx_state, __ATOMIC_ACQUIRE) != ST_ON) return;
    VkCtx *c = vk_ctx();
    char line[512];
    line[0] = 0;
    plat_mutex_lock(&fx_lock);
    if (fx_pool && c && fx_device == c->device) {
        fx_harvest_locked(c, VK_FX_N * SLOTS);   // the device is idle here: what is ready is all there will be
        fx_summary_locked(line, sizeof line);
        vkDestroyQueryPool(c->device, fx_pool, NULL);
    }
    fx_pool = VK_NULL_HANDLE;
    fx_device = VK_NULL_HANDLE;
    fx_generation++;
    memset(fx_slot_state, 0, sizeof fx_slot_state);
    memset(fx_next, 0, sizeof fx_next);
    fx_pend_head = fx_pend_tail = 0;
    plat_mutex_unlock(&fx_lock);
    if (line[0]) rt_log("%s", line), fx_context_log();
}
