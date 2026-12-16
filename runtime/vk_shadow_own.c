// The own far shadow map (shadow_far = own|own_plus): two cascades of our own past the game's, P1 for
// receivers 120-320 m out and P2 for 320-640 m, each 2048 D16, refreshed by turns (own: P1 every 2 frames,
// P2 every 4, never the same frame; own_plus: every 1 and 2) so the re-draw cost is amortised. In a refresh
// frame the guest's far-cascade casters (guest cascades 3 and 4, the D16 array layers 2 and 3) are captured
// during the replay and re-recorded into our map before the lighting composite, with our cascade matrix
// patched into a copy of one of their uniform blocks (vk_exec_draw.c, the per-object motion machinery).
// The composite (shaders/shadow_own.comp) then darkens the scene colour only where the game's sun
// visibility says full sun, with PCF, a normal bias and band cross-fades; the menu gate and fade are the
// contact plan's (vk_contact.c), which also hands over the scene, the linear depth, the visibility target
// and the sun direction.
//
// Census v2 (2026-12-13, build c0b9e53, 21 sampled frames, cascades ending 60/120/240/480 m) identified
// the matrix: every caster family binds the same 2368-byte block in v1 and f1, one copy per cascade, and
// the ranges that change between cascades in over 90 % of paired draws are exactly the camera block's
// cascade-dependent rows -- [0x30+128) the view-projection (rows 3-6) and projection (rows 7-10),
// [0xe0+64) rows 14-17 (row 14 is the light camera's near/far, e.g. 595/738 m in cascade 0 against
// 471/952 m in cascade 1) and [0x180+128) rows 24-31 -- while the view rows 0-2 never change, as they
// should not: one light view, four projection boxes. So v1 is the light camera's block and the matrix a
// caster reads is its view-projection at offset 48, world space to cascade clip space, row-major; that
// is the default shadow_far_patch ("v1:48"). The matrix written is therefore world-to-clip: the map's
// view-space matrix (own_matrix, the one the composite samples receivers with) composed with the scene
// camera's view rows 0-2, which the contact plan hands over each frame (VkExecJob.cam_view) and this
// file keeps for the next frame's capture decision, like the sun direction. Two limits remain: the map
// is anchored in the refresh frame's view space, so between refreshes a moving camera makes the sampled
// shadow lag the world by that movement, faded out by age; and captures only re-record in the submission
// that captured them (the descriptor copies live in that submission's scratch, as the per-object
// motion's do), so if the cascades and the composite ever land in different submissions the refresh is
// dropped and counted in the log instead of recorded stale. Setting shadow_far_patch to none returns
// to counting casters only, which is the escape hatch if a caster family turns out to read its
// projection rows instead of the view-projection.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "input.h"
#include "nvn_api.h"
#include "platform/platform.h"
#include "shadow_own_spv.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_fx_times.h"
#include "vk_rec.h"
#include "vk_shadow_own.h"

#define OWN_SIZE 2048
#define OWN_CASCADES 2
// Per own cascade: the guest cascade its casters come from, the receiver band, the map box (centre ahead of
// the camera and half extent, metres; the texel is 2*half/2048) and the depth half extent along the sun.
static const struct {
    int guest;
    float near_m, fade_end_m, far_m, centre_m, half_m, depth_half_m;
} OWN[OWN_CASCADES] = {
    {2, 120.0f, 160.0f, 320.0f, 200.0f, 170.0f, 400.0f},   // P1: texel ~17 cm
    {3, 320.0f, 320.0f, 640.0f, 460.0f, 340.0f, 700.0f},   // P2: texel ~33 cm
};
// Refresh periods by level (1 own, 2 own_plus) and cascade; P2 is offset a frame so the two refreshes
// never land together at own.
static const int OWN_PERIOD[3][OWN_CASCADES] = {{0, 0}, {2, 4}, {1, 2}};

typedef struct {
    int set, stage, slot, bytes, transpose;
    uint32_t offset;
    char raw[64];
} OwnPatch;

static PlatMutex own_lock = PLAT_MUTEX_INIT;
static struct {
    int ok;                 // -1 not built, 0 failed, 1 ready (the composite pipeline and maps)
    int level;              // shadow_far at the last present: 0 off, 1 own, 2 own_plus
    unsigned cfg_seen;      // cfg_version leída, + 1 (0: nunca): sin cambio no se reparsea ni se toma el mutex
    int debug;              // shadow_far_debug 0..3
    float strength, bias;   // shadow_far_strength percent, shadow_far_bias percent, as factors
    OwnPatch patch;
    int logged_patch, logged_nopatch, logged_nostorage, logged_nosun;
    // The sun direction (view space, toward the sun) and the scene camera's view rows 0-2 from the last
    // composite, and each cascade's refresh state. Guarded by own_lock: capture decisions happen on the
    // recording threads.
    float sun[3];
    int sun_known;
    float view[12];
    int view_known;
    uint64_t decision_frame;      // the frame due[] and pending_m were decided for
    int due[OWN_CASCADES];        // mode per cascade this frame (VkShadowOwnWant.mode)
    float pending_m[OWN_CASCADES][16];
    float pending_patch_m[OWN_CASCADES][16];   // pending_m composed with the scene view: world to clip
    float active_m[OWN_CASCADES][16];   // the matrix the map on the GPU was recorded with
    uint64_t refreshed[OWN_CASCADES];   // frame of the last recorded refresh, 0 none
    float refreshed_sun[OWN_CASCADES][3];
    uint64_t seen[OWN_CASCADES], listed[OWN_CASCADES], emitted[OWN_CASCADES], skipped[5];
    uint64_t execs;
    // The composite's Vulkan objects, made once (init).
    PFN_vkCmdPushDescriptorSetKHR push;
    VkSampler nearest;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    struct {
        VkImage img;
        VmaAllocation mem;
        VkImageView view;
        int fresh;   // layout barrier from UNDEFINED still to record
    } map[OWN_CASCADES];
    VkBuffer ubo;            // the composite parameters, 8 rotating slots of 256 bytes, host coherent
    VmaAllocation ubo_mem;
    void *ubo_map;
} S = {.ok = -1};

static void own_parse_patch(const char *raw, OwnPatch *p) {
    memset(p, 0, sizeof *p);
    // An empty value is a leftover from before the v1:48 default existed (the 2026-12-14 log ran
    // own_plus with it and recorded nothing): it means the default, so Own/Own+ in the menu can
    // never silently count casters only. The explicit escape hatch is shadow_far_patch = none.
    if (!raw || !*raw) raw = "v1:48";
    snprintf(p->raw, sizeof p->raw, "%s", raw);
    if (!strcmp(raw, "none") || !strcmp(raw, "off")) return;
    // v<slot>:<offset>[:<bytes>][:t] or f<slot>:...; the census's slot numbering.
    char stage = 0, tail[16] = "";
    int slot = -1;
    unsigned offset = 0;
    if (sscanf(raw, "%c%d:%u:%15s", &stage, &slot, &offset, tail) < 3 ||
        (stage != 'v' && stage != 'f') || slot < 0 || slot > 17 || offset % 4 || offset > 8192) {
        rt_log("shadow_far: shadow_far_patch \"%s\" is not v<slot>:<offset>[:48|64][:t]; no patch, map stays off",
               raw);
        return;
    }
    p->bytes = 64;
    for (char *t = strtok(tail, ":"); t; t = strtok(NULL, ":")) {
        if (!strcmp(t, "t")) p->transpose = 1;
        else if (!strcmp(t, "48") || !strcmp(t, "64")) p->bytes = atoi(t);
        else {
            rt_log("shadow_far: shadow_far_patch \"%s\": unknown part \"%s\"; no patch, map stays off", raw, t);
            memset(p, 0, sizeof *p);
            return;
        }
    }
    p->set = 1, p->stage = stage == 'f' ? 1 : 0, p->slot = slot, p->offset = offset;
}

// Flag para el caller de cada draw (vk_exec_draw.c): con shadow_far apagado ni se llama a la captura.
// Lo escribe vk_shadow_own_frame en cada present donde la config cambió; antes del primero vale 0, como S.level.
volatile int vk_shadow_own_on;

void vk_shadow_own_frame(void) {
    // Cacheado por cfg_version: cada present leía cinco claves, reparseaba shadow_far_patch (sscanf/strtok)
    // y tomaba own_lock aunque nada hubiera cambiado.
    unsigned ver = cfg_version();
    if (S.cfg_seen == ver + 1) return;
    S.cfg_seen = ver + 1;
    const char *v = cfg_value("TOTK_SHADOW_FAR");
    int level = !strcmp(v, "own") ? 1 : !strcmp(v, "own_plus") ? 2 : 0;
    OwnPatch patch;
    own_parse_patch(cfg_get("TOTK_SHADOW_FAR_PATCH"), &patch);
    plat_mutex_lock(&own_lock);
    int changed = level != S.level || strcmp(patch.raw, S.patch.raw);
    __atomic_store_n(&S.level, level, __ATOMIC_RELAXED);
    __atomic_store_n(&vk_shadow_own_on, level > 0, __ATOMIC_RELAXED);
    S.debug = cfg_int("TOTK_SHADOW_FAR_DEBUG");
    if (S.debug < 0 || S.debug > 3) S.debug = 0;
    int strength = cfg_int("TOTK_SHADOW_FAR_STRENGTH");
    S.strength = (strength < 0 ? 0 : strength > 100 ? 100 : strength) / 100.0f;
    int bias = cfg_int("TOTK_SHADOW_FAR_BIAS");
    S.bias = (bias < 0 ? 0 : bias > 400 ? 400 : bias) / 100.0f;
    S.patch = patch;
    if (changed && level) {
        rt_log("shadow_far: %s, P1 %g-%g m and P2 %g-%g m at %d D16, refresh every %d/%d frames; %s",
               level == 2 ? "own_plus" : "own", OWN[0].near_m, OWN[0].far_m, OWN[1].near_m, OWN[1].far_m,
               OWN_SIZE, OWN_PERIOD[level][0], OWN_PERIOD[level][1],
               patch.set ? "casters re-drawn with the matrix patch from shadow_far_patch"
                         : "no matrix patch configured (shadow_far_patch = none): casters counted only, "
                           "the map is not recorded");
        S.logged_nopatch = patch.set;
    }
    plat_mutex_unlock(&own_lock);
}

int vk_shadow_own_wanted(void) {
    // Asked at every far-cascade draw and every pass begin: atomic, no lock (frame stores it under the lock).
    return __atomic_load_n(&S.level, __ATOMIC_RELAXED) > 0;
}

// The own cascade matrix for a refresh: view space to clip space, rows u, v, depth, w, depth 0 toward the
// sun and 1 away from it (the composite's compare and the clear value follow). The box is centred ahead of
// the camera along the view axis, its axes the sun's, the centre snapped to the texel grid in light space
// so a still camera's refreshes agree texel for texel. Anchored in view space only: see the file comment.
static void own_matrix(int cascade, const float sun[3], float m[16]) {
    float zl[3] = {sun[0], sun[1], sun[2]};   // toward the sun
    float xl[3] = {zl[2], 0.0f, -zl[0]};     // cross((0,1,0), zl), flattened: a stable right axis
    float len = sqrtf(xl[0] * xl[0] + xl[2] * xl[2]);
    if (len < 1e-4f) xl[0] = 1.0f, xl[2] = 0.0f, len = 1.0f;
    xl[0] /= len, xl[2] /= len;
    float yl[3] = {zl[1] * xl[2] - zl[2] * xl[1], zl[2] * xl[0] - zl[0] * xl[2],
                   zl[0] * xl[1] - zl[1] * xl[0]};   // cross(zl, xl)
    float centre[3] = {0.0f, 0.0f, -OWN[cascade].centre_m};
    float texel = 2.0f * OWN[cascade].half_m / OWN_SIZE;
    for (int axis = 0; axis < 2; axis++) {
        const float *a = axis ? yl : xl;
        float c = centre[0] * a[0] + centre[1] * a[1] + centre[2] * a[2];
        float snapped = floorf(c / texel + 0.5f) * texel;
        for (int i = 0; i < 3; i++) centre[i] += a[i] * (snapped - c);
    }
    float half = OWN[cascade].half_m, dh = OWN[cascade].depth_half_m;
    const float *rows[3] = {xl, yl, zl};
    float scale[3] = {1.0f / half, 1.0f / half, -1.0f / (2.0f * dh)};
    for (int r = 0; r < 3; r++) {
        float dot = centre[0] * rows[r][0] + centre[1] * rows[r][1] + centre[2] * rows[r][2];
        for (int i = 0; i < 3; i++) m[r * 4 + i] = rows[r][i] * scale[r];
        m[r * 4 + 3] = (r == 2 ? 0.5f : 0.0f) - dot * scale[r];
    }
    m[12] = m[13] = m[14] = 0.0f, m[15] = 1.0f;
}

// The frame's refresh decision, once (own_lock held): which cascades are due, and their matrices. A cascade
// is due on its turn, when it has never refreshed, after a long gap (a load or teleport leaves the map
// describing another place), or when the sun has swung more than about two degrees in view space since its
// last refresh (a fast camera turn; translation has no signal yet, see the file comment).
static void own_decide(uint64_t frame) {
    S.decision_frame = frame;
    for (int c = 0; c < OWN_CASCADES; c++) {
        S.due[c] = 0;
        if (!S.level) continue;
        int period = OWN_PERIOD[S.level][c];
        int due = frame % (uint64_t)period == (uint64_t)(c ? 1 % period : 0);
        // Not "never refreshed": a refresh that keeps failing to land (stale submission) must stay on its
        // turn, not capture both cascades every frame. The turn comes within one period anyway.
        if (S.refreshed[c] && frame - S.refreshed[c] > (uint64_t)period * 4) due = 1;
        if (S.sun_known && S.refreshed[c]) {
            float dot = S.sun[0] * S.refreshed_sun[c][0] + S.sun[1] * S.refreshed_sun[c][1] +
                        S.sun[2] * S.refreshed_sun[c][2];
            if (dot < 0.99939f) due = 1;   // cos(2 degrees)
        }
        if (!due) continue;
        if (!S.patch.set || !S.sun_known || !S.view_known || menu_fx_blocked()) {
            S.due[c] = 1;   // counted only: no patch, no sun or scene view yet, or a menu is up
            continue;
        }
        S.due[c] = 2;
        own_matrix(c, S.sun, S.pending_m[c]);
        // The casters' view-projection (v1 offset 48, census v2) takes world positions, so the matrix
        // patched over it is the map's view-space matrix composed with the scene view (rows 0-2, the
        // fourth row implicit): patch = pending * view, both row-major. The v row is negated on the
        // way in: the re-draw's viewport has a negative height (NDC +y at row 0, as every replay
        // viewport), while the composite samples the map at uv = clip * 0.5 + 0.5, so without the
        // negation the recorded map would be mirrored against the receivers' lookup.
        for (int r = 0; r < 4; r++)
            for (int col = 0; col < 4; col++) {
                float v = col < 3 ? S.pending_m[c][r * 4 + 0] * S.view[0 * 4 + col] +
                                        S.pending_m[c][r * 4 + 1] * S.view[1 * 4 + col] +
                                        S.pending_m[c][r * 4 + 2] * S.view[2 * 4 + col]
                                  : S.pending_m[c][r * 4 + 3];
                if (col == 3)
                    v += S.pending_m[c][r * 4 + 0] * S.view[0 * 4 + 3] +
                         S.pending_m[c][r * 4 + 1] * S.view[1 * 4 + 3] +
                         S.pending_m[c][r * 4 + 2] * S.view[2 * 4 + 3];
                S.pending_patch_m[c][r * 4 + col] = r == 1 ? -v : v;
            }
    }
}

VkShadowOwnWant vk_shadow_own_want(int guest, uint64_t frame) {
    VkShadowOwnWant want = {0};
    int cascade = guest - 2;
    if (cascade < 0 || cascade >= OWN_CASCADES) return want;
    plat_mutex_lock(&own_lock);
    if (S.level) {
        S.seen[cascade]++;
        if (S.decision_frame != frame) own_decide(frame);
        want.mode = S.due[cascade];
        if (want.mode == 2) {
            want.stage = S.patch.stage, want.slot = S.patch.slot, want.offset = S.patch.offset;
            want.bytes = (uint32_t)S.patch.bytes, want.transpose = S.patch.transpose;
            memcpy(want.m, S.pending_patch_m[cascade], sizeof want.m);
        }
    }
    plat_mutex_unlock(&own_lock);
    return want;
}

void vk_shadow_own_note(int cascade, int listed, int reason) {
    plat_mutex_lock(&own_lock);
    if (listed) S.listed[cascade]++;
    else if (reason >= 0 && reason < 5) S.skipped[reason]++;
    plat_mutex_unlock(&own_lock);
}

static void mem_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1,
                           .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
}

// Once, at the first composite with a patch configured: the maps, the parameter buffer and the composite
// pipeline. A device that cannot sample D16, store into the scene colour format or push descriptors keeps
// the game's picture and says so once.
static int init(void) {
    if (S.ok >= 0) return S.ok;
    S.ok = 0;
    const VkCtx *c = vk_ctx();
    VkFormatProperties d16, scene;
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_D16_UNORM, &d16);
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_B10G11R11_UFLOAT_PACK32, &scene);
    VkFormatFeatureFlags need_d16 = VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT |
                                    VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT;
    if ((d16.optimalTilingFeatures & need_d16) != need_d16 ||
        !(scene.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) {
        rt_log("shadow_far: off: the device cannot render and sample D16 or store into the scene colour");
        return 0;
    }
    S.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    static const VkDescriptorType types[6] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                              VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER};
    VkDescriptorSetLayoutBinding b[6];
    for (int i = 0; i < 6; i++)
        b[i] = (VkDescriptorSetLayoutBinding){.binding = (uint32_t)i, .descriptorType = types[i],
                                              .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 6, .pBindings = b};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &S.dsl};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize = sizeof shadow_own_spv, .pCode = shadow_own_spv};
    VkShaderModule module = VK_NULL_HANDLE;
    int ok = S.push && vkCreateSampler(c->device, &si, NULL, &S.nearest) == VK_SUCCESS &&
             vkCreateDescriptorSetLayout(c->device, &dci, NULL, &S.dsl) == VK_SUCCESS &&
             vkCreatePipelineLayout(c->device, &li, NULL, &S.layout) == VK_SUCCESS &&
             vkCreateShaderModule(c->device, &mi, NULL, &module) == VK_SUCCESS;
    if (ok) {
        VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                          .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                    .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = module,
                                                    .pName = "main"},
                                          .layout = S.layout};
        ok = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &S.pipe) == VK_SUCCESS;
        vkDestroyShaderModule(c->device, module, NULL);
    }
    for (int i = 0; ok && i < OWN_CASCADES; i++) {
        VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                                .format = VK_FORMAT_D16_UNORM, .extent = {OWN_SIZE, OWN_SIZE, 1}, .mipLevels = 1,
                                .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                                .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
                                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        ok = vmaCreateImage(c->vma, &ii, &ai, &S.map[i].img, &S.map[i].mem, NULL) == VK_SUCCESS;
        if (ok) {
            VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = S.map[i].img,
                                        .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_D16_UNORM,
                                        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}};
            ok = vkCreateImageView(c->device, &vi, NULL, &S.map[i].view) == VK_SUCCESS;
            S.map[i].fresh = 1;
        }
    }
    if (ok) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = 8 * 256,
                                 .usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                      .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                               VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                      .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
        VmaAllocationInfo info;
        ok = vmaCreateBuffer(c->vma, &bi, &ai, &S.ubo, &S.ubo_mem, &info) == VK_SUCCESS;
        S.ubo_map = ok ? info.pMappedData : NULL;
    }
    if (!ok) {
        rt_log("shadow_far: off: the own maps or the composite pass could not be set up");
        return 0;
    }
    rt_log("shadow_far: own maps ready, %dx%d D16 each (%.0f MiB for the pair)", OWN_SIZE, OWN_SIZE,
           2.0 * OWN_SIZE * OWN_SIZE * 2 / 1048576.0);
    return S.ok = 1;
}

void vk_shadow_own_exec(VkExec *ex, const VkExecJob *j) {
    plat_mutex_lock(&own_lock);
    int level = S.level, debug = S.debug, patch_set = S.patch.set;
    float strength = S.strength, bias = S.bias;
    plat_mutex_unlock(&own_lock);
    if (!level) return;
    // The sun direction for the next captures (this frame's captures already used the previous one; the
    // matrix is self-consistent either way, see own_matrix).
    if (j->pc[4] != 0.0f || j->pc[5] != 0.0f || j->pc[6] != 0.0f) {
        plat_mutex_lock(&own_lock);
        S.sun[0] = j->pc[4], S.sun[1] = j->pc[5], S.sun[2] = j->pc[6], S.sun_known = 1;
        plat_mutex_unlock(&own_lock);
    }
    // The scene view for the next captures, kept only when its rows look like a view basis (unit,
    // finite): a torn read of the camera block must not patch casters with a nonsense matrix.
    {
        int ok = 1;
        for (int r = 0; r < 3 && ok; r++) {
            float len2 = 0.0f;
            for (int i = 0; i < 4; i++) {
                float v = j->cam_view[r * 4 + i];
                if (!isfinite(v)) ok = 0;
                if (i < 3) len2 += v * v;
            }
            if (!(len2 > 0.81f && len2 < 1.21f)) ok = 0;
        }
        if (ok) {
            plat_mutex_lock(&own_lock);
            memcpy(S.view, j->cam_view, sizeof S.view), S.view_known = 1;
            plat_mutex_unlock(&own_lock);
        }
    }
    uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    plat_mutex_lock(&own_lock);
    S.execs++;
    int log_stats = S.execs % 600 == 0;
    uint64_t seen[2] = {S.seen[0], S.seen[1]}, listed[2] = {S.listed[0], S.listed[1]},
             emitted[2] = {S.emitted[0], S.emitted[1]};
    uint64_t skipped[5];
    memcpy(skipped, S.skipped, sizeof skipped);
    plat_mutex_unlock(&own_lock);
    if (log_stats)
        rt_log("shadow_far: casters seen %llu/%llu, listed %llu/%llu, re-drawn %llu/%llu; left out: pipeline "
               "%llu, descriptors %llu, patch block %llu, primitive %llu, stale submission %llu",
               (unsigned long long)seen[0], (unsigned long long)seen[1], (unsigned long long)listed[0],
               (unsigned long long)listed[1], (unsigned long long)emitted[0], (unsigned long long)emitted[1],
               (unsigned long long)skipped[0], (unsigned long long)skipped[1], (unsigned long long)skipped[2],
               (unsigned long long)skipped[3], (unsigned long long)skipped[4]);
    if (!patch_set) {
        if (!S.logged_nopatch) {
            S.logged_nopatch = 1;
            rt_log("shadow_far: no matrix patch configured (shadow_far_patch = none): the far casters are "
                   "counted only and the own map is not recorded");
        }
        return;
    }
    if (j->fx_fade <= 0.0f || !init()) return;   // menus: the plan's gate already held the job back there
    VkCommandBuffer cb = ex->cb;
    VkFxTime fx = vk_fx_times_begin(cb, VK_FX_SHADOW_FAR);
    vk_exec_barrier(ex);   // ends the open pass; the maps and the scene are final at this point
    for (int c = 0; c < OWN_CASCADES; c++) {
        if (S.map[c].fresh) {
            S.map[c].fresh = 0;
            VkImageMemoryBarrier2 ib = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                                        .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = S.map[c].img,
                                        .subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1}};
            VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                                   .pImageMemoryBarriers = &ib};
            vkCmdPipelineBarrier2(cb, &di);
            ex->recorded++;
        }
    }
    // Refresh the cascades due this frame from the casters captured during its replay.
    plat_mutex_lock(&own_lock);
    int due[OWN_CASCADES] = {S.decision_frame == frame ? S.due[0] : 0, S.decision_frame == frame ? S.due[1] : 0};
    plat_mutex_unlock(&own_lock);
    for (int c = 0; c < OWN_CASCADES; c++) {
        if (due[c] != 2) continue;
        int draws = vk_shadow_own_emit(ex, c, S.map[c].view);
        if (draws > 0) {
            plat_mutex_lock(&own_lock);
            memcpy(S.active_m[c], S.pending_m[c], sizeof S.active_m[c]);
            S.refreshed[c] = frame;
            memcpy(S.refreshed_sun[c], S.sun, sizeof S.sun);
            S.emitted[c] += (uint64_t)draws;
            plat_mutex_unlock(&own_lock);
        }
    }
    // The composite, where the scene colour can be written in place and the visibility is this frame's.
    int in_place = vk_exec_scene_in_place(&j->scene);
    if (!in_place && !S.logged_nostorage) {
        S.logged_nostorage = 1;
        rt_log("shadow_far: the scene colour has no storage usage (shadow_far was off at start); the maps "
               "refresh but the composite waits for a restart");
    }
    if (!j->sun.img && debug != 2 && !S.logged_nosun) {
        S.logged_nosun = 1;
        rt_log("shadow_far: no sun visibility target this frame; the composite is held off until it returns");
    }
    if (in_place && (j->sun.img || debug == 2)) {
        VkImageView scene = vk_exec_target_view(j->scene.img, j->scene.format, VK_IMAGE_VIEW_TYPE_2D,
                                                VK_IMAGE_ASPECT_COLOR_BIT, 0, j->scene.base_layer, 1, 0);
        VkImageView depth = vk_exec_target_view(j->depth.img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                                VK_IMAGE_ASPECT_COLOR_BIT, 0, j->depth.base_layer, 1, 0);
        VkImageView sun = j->sun.img ? vk_exec_target_view(j->sun.img, VK_FORMAT_R8G8B8A8_UNORM,
                                                           VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                                           j->sun.base_layer, 1, 0)
                                     : depth;   // not read in the map debug view
        if (scene && depth && sun) {
            // Parameters into this frame's rotating slot (the GPU is never eight frames behind the replay).
            float *u = (float *)((char *)S.ubo_map + (frame % 8) * 256);
            plat_mutex_lock(&own_lock);
            for (int c = 0; c < OWN_CASCADES; c++)
                for (int col = 0; col < 4; col++)
                    for (int row = 0; row < 4; row++)
                        u[c * 16 + col * 4 + row] = S.active_m[c][row * 4 + col];   // GLSL mat4 is column-major
            float age_fade[OWN_CASCADES], valid[OWN_CASCADES];
            for (int c = 0; c < OWN_CASCADES; c++) {
                int period = OWN_PERIOD[level][c];
                uint64_t age = S.refreshed[c] ? frame - S.refreshed[c] : UINT64_MAX;
                valid[c] = S.refreshed[c] ? 1.0f : 0.0f;
                age_fade[c] = age <= (uint64_t)period ? 1.0f
                              : age >= (uint64_t)period * 3 ? 0.0f
                                                            : 1.0f - (float)(age - (uint64_t)period) /
                                                                         (float)(period * 2);
            }
            plat_mutex_unlock(&own_lock);
            float w = (float)j->scene.width, h = (float)j->scene.height;
            float rest[24] = {j->pc[0], j->pc[1], j->pc[2], j->znear,
                              w, h, 1.0f / w, 1.0f / h,
                              j->pc[4], j->pc[5], j->pc[6], strength * j->fx_fade,
                              (float)debug, bias, age_fade[0], age_fade[1],
                              OWN[0].near_m, OWN[0].fade_end_m, OWN[0].far_m, OWN[1].far_m,
                              2.0f * OWN[0].half_m / OWN_SIZE, 2.0f * OWN[1].half_m / OWN_SIZE,
                              valid[0], valid[1]};
            memcpy(u + 32, rest, sizeof rest);
            mem_barrier(cb);   // the re-drawn maps are final for the composite's reads
            VkDescriptorImageInfo ii[5] = {{VK_NULL_HANDLE, scene, VK_IMAGE_LAYOUT_GENERAL},
                                           {S.nearest, depth, VK_IMAGE_LAYOUT_GENERAL},
                                           {S.nearest, sun, VK_IMAGE_LAYOUT_GENERAL},
                                           {S.nearest, S.map[0].view, VK_IMAGE_LAYOUT_GENERAL},
                                           {S.nearest, S.map[1].view, VK_IMAGE_LAYOUT_GENERAL}};
            VkDescriptorBufferInfo bi = {S.ubo, (frame % 8) * 256, 224};
            VkWriteDescriptorSet writes[6];
            for (int i = 0; i < 6; i++)
                writes[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                                                   .dstBinding = (uint32_t)i, .descriptorCount = 1,
                                                   .descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                   : i < 5 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                                           : VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                                   .pImageInfo = i < 5 ? &ii[i] : NULL,
                                                   .pBufferInfo = i == 5 ? &bi : NULL};
            vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.pipe);
            rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.layout, 0, 6, writes);
            vkCmdDispatch(cb, (j->scene.width + 7) / 8, (j->scene.height + 7) / 8, 1);
            mem_barrier(cb);
            vk_texture_storage_written(j->scene.img);
            ex->recorded += 5;
        }
    }
    vk_fx_times_end(cb, fx);
    vk_exec_draw_new_cb(ex);   // the re-draw and the composite replaced the game's bound state
    ex->dirty = VK_EXEC_DIRTY_ALL;
}

void vk_shadow_own_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || S.ok < 0) return;
    for (int i = 0; i < OWN_CASCADES; i++) {
        if (S.map[i].view) vkDestroyImageView(c->device, S.map[i].view, NULL);
        if (S.map[i].img) vmaDestroyImage(c->vma, S.map[i].img, S.map[i].mem);
    }
    if (S.ubo) vmaDestroyBuffer(c->vma, S.ubo, S.ubo_mem);
    if (S.pipe) vkDestroyPipeline(c->device, S.pipe, NULL);
    if (S.nearest) vkDestroySampler(c->device, S.nearest, NULL);
    if (S.layout) vkDestroyPipelineLayout(c->device, S.layout, NULL);
    if (S.dsl) vkDestroyDescriptorSetLayout(c->device, S.dsl, NULL);
    int level = S.level;
    memset(&S, 0, sizeof S);
    S.ok = -1, S.level = level;
}
