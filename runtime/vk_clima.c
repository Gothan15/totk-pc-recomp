// Shared weather/biome signal: what the weather is doing, for wet surfaces, ambient particles and the
// volumetric fog, which until now each inferred it alone (wet surfaces from the sky's grey, particles by
// hand). One probe replaces the three guesses.
//
// Why inference at all: the guest exposes no weather state to the host, and the EnvPalette/CavePalette
// tables the port already intercepts (clarity.c, dark_nights.c) are static per climate and hour, served
// once at start; which palette the game blends this frame never reaches the host. What does reach it is
// the frame: at the contact shadows' point the far-plane pixels hold the game's fog/background colour for
// the current climate and hour, the half-resolution lighting target carries the sun's visibility, the
// enclosure cube says when rock covers the camera, and the camera block gives the world position for the
// biome. clima_probe.comp reduces that to sixteen numbers on a coarse grid; this file reads them back
// through the completion thread (never waiting), scores them (clima_classify.h), smooths the scores and
// applies hysteresis so the state does not flicker at a boundary. Every change is logged with the numbers
// behind it, so a play session's log is the calibration data.
//
// Cost: one 512-invocation dispatch and a 64-byte copy every PROBE_EVERY frames; nothing is drawn and the
// picture is untouched. TOTK_CLIMA=0 turns it off (consumers then read despejado, confianza 0),
// TOTK_CLIMA_FORCE=<name> pins a weather for testing (despejado, nublado, lluvia, tormenta, nieve, ceniza,
// niebla), TOTK_CLIMA_DEBUG=1 logs every probe's numbers.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "clima_classify.h"
#include "clima_probe_spv.h"
#include "host.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_rec.h"

#define PROBE_EVERY 15   // frames between probes: weather changes over seconds, not frames
#define SLOTS 4          // readback slots in flight

static const char *const names[VK_CLIMA_N] = {"despejado", "nublado", "lluvia", "tormenta",
                                              "nieve",     "ceniza",  "niebla"};

const char *vk_clima_name(int clima) {
    return clima >= 0 && clima < VK_CLIMA_N ? names[clima] : "?";
}

typedef struct {
    float *mapped;      // the staging buffer's sixteen floats, host-coherent
    float cam[3], sol_elev;
    int busy;
} Slot;

static struct {
    int ok;             // -1 not built, 0 failed/off, 1 ready
    int enabled, debug, force;   // force: enum VkClima, or -1
    unsigned frame;              // execs seen, for the probe cadence
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkSampler nearest;
    VkBuffer stats, staging[SLOTS];
    VmaAllocation stats_mem, staging_mem[SLOTS];
    Slot slot[SLOTS];
    PlatMutex lock;              // state, scores, candidate: completion thread writes, any thread reads
    VkClimaState state;
    float scores[VK_CLIMA_N];    // smoothed
    int candidate, candidate_n;  // hysteresis: challenger and probes it has held
    float last_sky_lum;
} K = {.ok = -1, .force = -1, .candidate = -1, .last_sky_lum = -1.0f};

void vk_clima_frame(void) {
    const char *on = cfg_get("TOTK_CLIMA");
    K.enabled = !on || strcmp(on, "0");
    const char *d = cfg_get("TOTK_CLIMA_DEBUG");
    K.debug = d && *d && strcmp(d, "0");
    const char *f = cfg_get("TOTK_CLIMA_FORCE");
    K.force = -1;
    if (f && *f)
        for (int i = 0; i < VK_CLIMA_N; i++)
            if (!strcmp(f, names[i])) K.force = i;
    if (K.force >= 0) {
        plat_mutex_lock(&K.lock);
        if (K.state.clima != K.force) {
            K.state.clima = K.force;
            K.state.confianza = 1.0f;
            K.state.intensidad = 1.0f;
            K.state.cambios++;
            rt_log("clima: %s (forced, TOTK_CLIMA_FORCE)", names[K.force]);
        }
        plat_mutex_unlock(&K.lock);
    }
}

int vk_clima_wanted(void) { return K.ok != 0 && K.enabled; }

VkClimaState vk_clima_state(void) {
    plat_mutex_lock(&K.lock);
    VkClimaState s = K.state;
    plat_mutex_unlock(&K.lock);
    return s;
}

static int init(void) {
    if (K.ok >= 0) return K.ok;
    K.ok = 0;
    const VkCtx *c = vk_ctx();
    VkDescriptorSetLayoutBinding b[5];
    for (uint32_t i = 0; i < 5; i++)
        b[i] = (VkDescriptorSetLayoutBinding){i,
                                              i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                    : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                              1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 5, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkSamplerCreateInfo sn = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    if (!vk_pipeline_push_fn() || vkCreateDescriptorSetLayout(c->device, &dci, NULL, &K.dsl) != VK_SUCCESS) goto fail;
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &K.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    if (vkCreatePipelineLayout(c->device, &li, NULL, &K.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sn, NULL, &K.nearest) != VK_SUCCESS)
        goto fail;
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize = sizeof clima_probe_spv, .pCode = clima_probe_spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) goto fail;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = K.layout};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &K.pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    if (r != VK_SUCCESS) goto fail;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 64,
                             .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateBuffer(c->vma, &bi, &ai, &K.stats, &K.stats_mem, NULL) != VK_SUCCESS) goto fail;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    ai.requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    for (int i = 0; i < SLOTS; i++) {
        VmaAllocationInfo info;
        if (vmaCreateBuffer(c->vma, &bi, &ai, &K.staging[i], &K.staging_mem[i], &info) != VK_SUCCESS) goto fail;
        K.slot[i].mapped = info.pMappedData;
    }
    rt_log("clima: weather probe on (every %d frames; TOTK_CLIMA=0 off, TOTK_CLIMA_FORCE pins a weather)",
           PROBE_EVERY);
    return K.ok = 1;
fail:
    rt_log("clima: weather probe off: its pass could not be set up");
    return 0;
}

// One probe's numbers, on the completion thread: score, smooth, hysteresis, log the change.
static void harvest(void *arg) {
    Slot *s = arg;
    const float *v = s->mapped;
    ClimaProbe p = {.sky_frac = v[0], .sky_lum = v[1], .sky_sat = v[2], .sky_rgb = {v[3], v[4], v[5]},
                    .sun_sky = v[6], .sun_gnd = v[7], .far_frac = v[8], .far_lum = v[9], .far_sat = v[10],
                    .gnd_lum = v[11], .gnd_sat = v[12], .contrast = v[13], .covered = v[14]};
    plat_mutex_lock(&K.lock);
    float flash = K.last_sky_lum >= 0.0f ? fabsf(p.sky_lum - K.last_sky_lum) : 0.0f;
    K.last_sky_lum = p.sky_lum;
    float raw[VK_CLIMA_N];
    clima_scores(&p, s->cam, s->sol_elev, flash, raw);
    int best = 0;
    for (int i = 0; i < VK_CLIMA_N; i++) {
        K.scores[i] += (raw[i] - K.scores[i]) * 0.35f;   // ~1 s to settle at the probe cadence
        if (K.scores[i] > K.scores[best]) best = i;
    }
    float second = 0.0f;
    for (int i = 0; i < VK_CLIMA_N; i++)
        if (i != best && K.scores[i] > second) second = K.scores[i];
    int interior = p.covered > 0.6f || s->cam[1] < -50.0f;
    if (K.debug)
        rt_log("clima: probe sky %.2f lum %.3f sat %.2f vis %.2f/%.2f far %.2f/%.3f gnd %.3f/%.2f con %.3f "
               "cov %.2f cam %.0f %.0f %.0f sol %.2f -> %s %.2f (raw %.2f)",
               p.sky_frac, p.sky_lum, p.sky_sat, p.sun_sky, p.sun_gnd, p.far_frac, p.far_lum, p.gnd_lum,
               p.gnd_sat, p.contrast, p.covered, s->cam[0], s->cam[1], s->cam[2], s->sol_elev, names[best],
               K.scores[best], raw[best]);
    // Hysteresis: a challenger must beat the current state by a margin for three probes in a row.
    if (best != K.state.clima && K.scores[best] > K.scores[K.state.clima] + 0.08f) {
        if (K.candidate == best) K.candidate_n++;
        else K.candidate = best, K.candidate_n = 1;
        if (K.candidate_n >= 3 && K.force < 0) {
            rt_log("clima: %s -> %s (confianza %.2f, cam %.0f %.0f %.0f, sol %.2f, cielo lum %.3f sat %.2f "
                   "vis %.2f, contraste %.3f%s)",
                   names[K.state.clima], names[best], clima_clamp01(K.scores[best] - second), s->cam[0],
                   s->cam[1], s->cam[2], s->sol_elev, p.sky_lum, p.sky_sat, p.sun_sky, p.contrast,
                   interior ? ", interior" : "");
            K.state.clima = best;
            K.state.cambios++;
            K.candidate = -1, K.candidate_n = 0;
        }
    } else {
        K.candidate = -1, K.candidate_n = 0;
    }
    if (K.force < 0) {
        K.state.confianza = clima_clamp01(K.scores[K.state.clima] - second + 0.25f);
        K.state.intensidad = clima_clamp01(K.scores[K.state.clima]);
    }
    K.state.interior = interior;
    K.state.noche = s->sol_elev < -0.02f;
    memcpy(K.state.cam, s->cam, sizeof K.state.cam);
    K.state.sol_elev = s->sol_elev;
    s->busy = 0;
    plat_mutex_unlock(&K.lock);
}

void vk_clima_exec(VkExec *ex, const VkExecJob *j) {
    if (!K.enabled || K.force >= 0 || !init()) return;
    if (K.frame++ % PROBE_EVERY) return;
    const VkExecTarget *scene = &j->scene, *depth = &j->depth;
    if (!scene->img || !depth->img) return;
    Slot *s = NULL;
    int slot = -1;
    for (int i = 0; i < SLOTS; i++)
        if (!K.slot[i].busy) {
            s = &K.slot[i], slot = i;
            break;
        }
    if (!s) return;   // every slot still in flight: skip this probe, the next one lands
    VkImageView sv = vk_exec_target_view(scene->img, scene->format, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, 0, scene->base_layer, 1, 0);
    VkImageView dv = vk_exec_target_view(depth->img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, depth->level, depth->base_layer, 1, 0);
    VkImageView uv = j->sun.img ? vk_exec_target_view(j->sun.img, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                                      VK_IMAGE_ASPECT_COLOR_BIT, 0, j->sun.base_layer, 1, 0)
                                : VK_NULL_HANDLE;
    VkImageView ev = j->encl.img ? vk_exec_target_view(j->encl.img, VK_FORMAT_R16_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                                       VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 1, 0)
                                 : VK_NULL_HANDLE;
    if (!sv || !dv) return;
    // Camera world position and sun elevation from the inverse-view axes, as the water surface takes them:
    // each axis row's w is the camera's coordinate along that world axis.
    s->cam[0] = j->water_axes[0][3];
    s->cam[1] = j->water_axes[2][3];
    s->cam[2] = j->water_axes[1][3];
    float sun[3], len = 0;
    for (int axis = 0; axis < 3; axis++) {
        const float *row = j->water_axes[axis];
        sun[axis] = row[0] * j->pc[4] + row[1] * j->pc[5] + row[2] * j->pc[6];
        len += sun[axis] * sun[axis];
    }
    s->sol_elev = len > 0 ? sun[2] / sqrtf(len) : 0.0f;   // water_axes order is X, Z, Y: sun[2] is up
    vk_exec_barrier(ex);
    VkCommandBuffer cb = ex->cb;
    VkDescriptorImageInfo ii[4] = {{K.nearest, sv, VK_IMAGE_LAYOUT_GENERAL},
                                   {K.nearest, dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {K.nearest, uv ? uv : dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {K.nearest, ev ? ev : dv, VK_IMAGE_LAYOUT_GENERAL}};
    VkDescriptorBufferInfo bi = {K.stats, 0, 64};
    VkWriteDescriptorSet wr[5];
    for (uint32_t i = 0; i < 5; i++)
        wr[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1,
                                       .descriptorType = i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                               : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                                       .pImageInfo = i < 4 ? &ii[i] : NULL,
                                       .pBufferInfo = i < 4 ? NULL : &bi};
    float pc[4] = {(float)scene->width, (float)scene->height, (float)((uv ? 1 : 0) | (ev ? 2 : 0)), 0};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, K.pipe);
    rec_push(vk_pipeline_push_fn(), cb, VK_PIPELINE_BIND_POINT_COMPUTE, K.layout, 0, 5, wr);
    vkCmdPushConstants(cb, K.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(cb, 1, 1, 1);
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                           .dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
    VkBufferCopy copy = {0, 0, 64};
    vkCmdCopyBuffer(cb, K.stats, K.staging[slot], 1, &copy);
    ex->recorded += 4;
    s->busy = 1;
    vk_completion_add(ex->fence, harvest, s);
    vk_exec_draw_new_cb(ex);
}

void vk_clima_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || K.ok < 0) return;
    for (int i = 0; i < SLOTS; i++)
        if (K.staging[i]) vmaDestroyBuffer(c->vma, K.staging[i], K.staging_mem[i]);
    if (K.stats) vmaDestroyBuffer(c->vma, K.stats, K.stats_mem);
    if (K.pipe) vkDestroyPipeline(c->device, K.pipe, NULL);
    if (K.nearest) vkDestroySampler(c->device, K.nearest, NULL);
    if (K.layout) vkDestroyPipelineLayout(c->device, K.layout, NULL);
    if (K.dsl) vkDestroyDescriptorSetLayout(c->device, K.dsl, NULL);
    memset(&K, 0, sizeof K);
    K.ok = -1, K.force = -1, K.candidate = -1, K.last_sky_lum = -1.0f;
}
