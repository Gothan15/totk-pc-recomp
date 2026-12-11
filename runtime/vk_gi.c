// Approximate global illumination from an irradiance probe grid (TOTK_GLOBAL_ILLUMINATION: off, light or
// strong, read at each present). Experimental: this is not the ray-traced GI of the emulator shader packs and
// needs no RT cores. A toroidal grid of probes (16x8x16) is snapped around the camera in world space; a
// rotating slice updates each frame by casting a small set of screen-space rays per probe against the linear
// depth and gathering the lit colour of what they hit, scaled by the game's sun visibility (gi_probes.comp).
// The apply pass (gi_apply.comp) then adds the trilinearly interpolated bounce over the composed scene colour,
// weighted by probe confidence, by the pixel normal against each probe's dominant bounce direction and by an
// occlusion term from the probes' mean hit distance, stronger in shade than in direct sun and faded under
// rock overhead by the enclosure cube. Grass tints the stone beside it, warm sand lifts a shaded wall: that
// colour bleed is the point. The limits are the screen's: only geometry the camera has seen can bounce, light
// can leak around thin walls the occlusion term cannot see, and a fast camera turn outruns the amortised
// update for a few frames. With the setting off the picture is the game's, untouched.
//
// Where it runs: at the point of the contact shadows (vk_contact.c), after the march, the water and the
// reflections and before the god rays, which add their shafts over the bounced light as over everything else.
// The plan hands over the scene colour, the linear depth, the half-resolution lighting target, the enclosure
// cube and the inverse-view axes (the same snapshot the water takes). The probe images persist across frames
// in GENERAL; the work image for the apply pass only grows, as the god rays' does. No temporal history beyond
// the probes themselves, whose blend is slow enough not to ghost behind frame generation: the generated
// picture interpolates a scene that already holds the bounce.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "gi_apply_spv.h"
#include "gi_probes_spv.h"
#include "host.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_fx_times.h"
#include "vk_rec.h"

#define GI_DX 16
#define GI_DY 8
#define GI_DZ 16

static struct {
    int ok;                      // -1 not built, 0 failed, 1 ready
    int level;                   // the setting as of the last present (vk_gi_frame): 0 off, 1 light, 2 strong
    int logged;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkSampler nearest, linear;
    struct { VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkPipeline pipe; } update, apply, apply_scene;
    struct Work {
        uint32_t w, h;           // the scene size the out image covers (it only grows)
        VkImage irr, dir, out;
        VmaAllocation irr_mem, dir_mem, out_mem;
        VkImageView irr_view, dir_view, out_view;
        int probes_ready;        // the probe images exist and sit in GENERAL
    } work;
    int origin[3], prev_origin[3], have_origin;
    unsigned frame;
    uint64_t runs;
} S = {.ok = -1};

void vk_gi_frame(void) {
    const char *v = cfg_value("TOTK_GLOBAL_ILLUMINATION");
    S.level = !strcmp(v, "light") ? 1 : !strcmp(v, "strong") ? 2 : 0;
}

int vk_gi_wanted(void) { return S.ok != 0 && S.level > 0; }

static int image(uint32_t w, uint32_t h, uint32_t d, VkFormat format, VkImageUsageFlags usage, VkImage *img,
                 VmaAllocation *mem, VkImageView *view) {
    const VkCtx *c = vk_ctx();
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO,
                            .imageType = d > 1 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D,
                            .format = format, .extent = {w, h, d}, .mipLevels = 1,
                            .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = usage, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, img, mem, NULL) != VK_SUCCESS) return 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = *img,
                                .viewType = d > 1 ? VK_IMAGE_VIEW_TYPE_3D : VK_IMAGE_VIEW_TYPE_2D, .format = format,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    return vkCreateImageView(c->device, &vi, NULL, view) == VK_SUCCESS;
}

static void mem_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
}

static VkDescriptorSetLayout make_dsl(const VkCtx *c, const VkDescriptorType *types, uint32_t n) {
    VkDescriptorSetLayoutBinding b[8];
    for (uint32_t i = 0; i < n; i++)
        b[i] = (VkDescriptorSetLayoutBinding){.binding = i, .descriptorType = types[i], .descriptorCount = 1,
                                              .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = n, .pBindings = b};
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    vkCreateDescriptorSetLayout(c->device, &dci, NULL, &dsl);
    return dsl;
}

static int make_pipe(const VkCtx *c, VkDescriptorSetLayout dsl, uint32_t push_size, const uint32_t *spv,
                     size_t spv_size, VkPipelineLayout *layout, VkPipeline *pipe) {
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, push_size};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_size,
                                   .pCode = spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (!dsl || vkCreatePipelineLayout(c->device, &li, NULL, layout) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS)
        return 0;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = *layout};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    return r == VK_SUCCESS;
}

// Once, at the first frame with the setting on.
static int init(void) {
    if (S.ok >= 0) return S.ok;
    S.ok = 0;
    const VkCtx *c = vk_ctx();
    VkFormatProperties rgba, r11;
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_R16G16B16A16_SFLOAT, &rgba);
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_B10G11R11_UFLOAT_PACK32, &r11);
    VkFormatFeatureFlags work = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT |
                                VK_FORMAT_FEATURE_BLIT_DST_BIT;
    VkFormatFeatureFlags scene = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                                 VK_FORMAT_FEATURE_BLIT_DST_BIT | VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT;
    if ((rgba.optimalTilingFeatures & work) != work || (r11.optimalTilingFeatures & scene) != scene) {
        rt_log("global illumination: off: the device cannot store into, filter or blit the float formats it works in");
        return 0;
    }
    S.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    VkSamplerCreateInfo sn = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    VkSamplerCreateInfo sl = sn;
    sl.magFilter = sl.minFilter = VK_FILTER_LINEAR;
    static const VkDescriptorType upd_t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkDescriptorType app_t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkDescriptorType app_scene_t[] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                                   VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                   VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                   VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                   VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                   VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
    if (!S.push || vkCreateSampler(c->device, &sn, NULL, &S.nearest) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sl, NULL, &S.linear) != VK_SUCCESS ||
        !make_pipe(c, S.update.dsl = make_dsl(c, upd_t, 5), 128, gi_probes_spv, sizeof gi_probes_spv,
                   &S.update.layout, &S.update.pipe) ||
        !make_pipe(c, S.apply.dsl = make_dsl(c, app_t, 7), 112, gi_apply_spv, sizeof gi_apply_spv,
                   &S.apply.layout, &S.apply.pipe) ||
        !make_pipe(c, S.apply_scene.dsl = make_dsl(c, app_scene_t, 6), 112, gi_apply_scene_spv,
                   sizeof gi_apply_scene_spv, &S.apply_scene.layout, &S.apply_scene.pipe)) {
        rt_log("global illumination: off: its passes could not be set up");
        return 0;
    }
    return S.ok = 1;
}

static void out_free(void *arg) {
    struct Work *k = arg;
    const VkCtx *c = vk_ctx();
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    free(k);
}

// The probe images (fixed size, created once, cleared so confidence starts at 0) and an out image covering a
// w x h scene, all in GENERAL. 0: no memory.
static int work_for(VkExec *ex, uint32_t w, uint32_t h) {
    struct Work *k = &S.work;
    VkImageUsageFlags xfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    int fresh_probes = 0;
    if (!k->probes_ready) {
        if (!image(GI_DX, GI_DY, GI_DZ, VK_FORMAT_R16G16B16A16_SFLOAT,
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   &k->irr, &k->irr_mem, &k->irr_view) ||
            !image(GI_DX, GI_DY, GI_DZ, VK_FORMAT_R16G16B16A16_SFLOAT,
                   VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   &k->dir, &k->dir_mem, &k->dir_view))
            return 0;
        fresh_probes = 1;
    }
    int fresh_out = 0;
    if (!k->out || k->w < w || k->h < h) {
        struct Work n = {.w = k->w > w ? k->w : w, .h = k->h > h ? k->h : h};
        struct Work *old = malloc(sizeof *old);
        if (!old || !image(n.w, n.h, 1, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | xfer,
                           &n.out, &n.out_mem, &n.out_view)) {
            if (old) *old = n, out_free(old);
            return 0;
        }
        *old = *k, k->w = n.w, k->h = n.h, k->out = n.out, k->out_mem = n.out_mem, k->out_view = n.out_view;
        if (old->out) vk_completion_add(ex->fence, out_free, old);
        else free(old);
        fresh_out = 1;
    }
    if (fresh_probes || fresh_out) {
        VkImageMemoryBarrier2 ib[3];
        VkImage im[3] = {k->irr, k->dir, k->out};
        int count = 0;
        for (int i = 0; i < 3; i++) {
            if ((i < 2 && !fresh_probes) || (i == 2 && !fresh_out)) continue;
            ib[count++] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                                  .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                                  .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                                  .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                                  .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                                                  .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                                  .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                                  .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = im[i],
                                                  .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        }
        VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = count,
                               .pImageMemoryBarriers = ib};
        vkCmdPipelineBarrier2(ex->cb, &di);
        ex->recorded++;
        if (fresh_probes) {
            VkClearColorValue zero = {{0, 0, 0, 0}};
            VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            vkCmdClearColorImage(ex->cb, k->irr, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
            vkCmdClearColorImage(ex->cb, k->dir, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
            ex->recorded += 2;
            k->probes_ready = 1;
            S.have_origin = 0;
        }
    }
    return 1;
}

void vk_gi_exec(VkExec *ex, const VkExecJob *j) {
    if (!S.level || !init()) return;
    const VkExecTarget *scene = &j->scene, *depth = &j->depth, *sun = &j->sun;
    if (!scene->img || !depth->img || !sun->img) return;   // no sun visibility this frame: no bounce gathered
    const float *x = j->water_axes[0], *z = j->water_axes[1], *up = j->water_axes[2];
    float xx = x[0] * x[0] + x[1] * x[1] + x[2] * x[2], zz = z[0] * z[0] + z[1] * z[1] + z[2] * z[2];
    float yy = up[0] * up[0] + up[1] * up[1] + up[2] * up[2];
    if (fabsf(xx - 1) > .02f || fabsf(zz - 1) > .02f || fabsf(yy - 1) > .02f || !isfinite(x[3]) ||
        !isfinite(z[3]) || !isfinite(up[3]))
        return;   // no usable camera snapshot: the grid cannot be anchored
    uint32_t w = scene->width, h = scene->height;
    if (!work_for(ex, w, h)) {
        rt_log("global illumination: off: no memory for a %ux%u scene", w, h);
        S.ok = 0;
        return;
    }
    const struct Work *k = &S.work;
    VkImageView sv = vk_exec_target_view(scene->img, scene->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT,
                                         0, scene->base_layer, 1, 0);
    VkImageView dv = vk_exec_target_view(depth->img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, 0, depth->base_layer, 1, 0);
    VkImageView uv = vk_exec_target_view(sun->img, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, 0, sun->base_layer, 1, 0);
    VkImageView upv = j->encl.img ? vk_exec_target_view(j->encl.img, VK_FORMAT_R16_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                                        VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 1, 0)
                                  : VK_NULL_HANDLE;
    int in_place = vk_exec_scene_in_place(scene);
    VkImageView ov = in_place ? vk_exec_target_view(scene->img, scene->format, VK_IMAGE_VIEW_TYPE_2D,
                                                    VK_IMAGE_ASPECT_COLOR_BIT, 0, scene->base_layer, 1, 0)
                              : k->out_view;
    if (!sv || !dv || !uv || !ov) return;

    // The grid snapped around the camera: light reaches about 32 m at Light (4 m cells), 24 m at Strong
    // (3 m cells, denser probes, more rays, a slice a quarter of the grid each frame instead of a sixth).
    float cell = S.level == 2 ? 3.0f : 4.0f;
    float cam[3] = {x[3], up[3], z[3]};
    int dims[3] = {GI_DX, GI_DY, GI_DZ};
    memcpy(S.prev_origin, S.origin, sizeof S.origin);
    for (int i = 0; i < 3; i++)
        S.origin[i] = (int)floorf(cam[i] / cell) - dims[i] / 2;
    if (!S.have_origin) {
        memcpy(S.prev_origin, S.origin, sizeof S.origin);
        S.have_origin = 1;
    }
    int slices = S.level == 2 ? 4 : 6;
    float axes[12] = {x[0], x[1], x[2], cam[0], z[0], z[1], z[2], cam[1], up[0], up[1], up[2], cam[2]};

    VkFxTime fx = vk_fx_times_begin(ex->cb, VK_FX_GI);
    vk_exec_barrier(ex);   // scene and depth final and out of the feedback layout, as the march takes them
    VkCommandBuffer cb = ex->cb;

    // 1. update this frame's slice of the probe grid
    VkDescriptorImageInfo ui[5] = {{S.linear, sv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.linear, uv, VK_IMAGE_LAYOUT_GENERAL},
                                   {VK_NULL_HANDLE, k->irr_view, VK_IMAGE_LAYOUT_GENERAL},
                                   {VK_NULL_HANDLE, k->dir_view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet uw[5];
    for (uint32_t i = 0; i < 5; i++)
        uw[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1,
                                       .descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                               : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                       .pImageInfo = &ui[i]};
    float upc[32] = {j->pc[0], j->pc[1], j->pc[2], j->znear,
                     (float)w, (float)h, cell, S.level == 2 ? 0.35f : 0.25f};
    memcpy(upc + 8, axes, sizeof axes);
    upc[20] = (float)S.origin[0], upc[21] = (float)S.origin[1], upc[22] = (float)S.origin[2];
    upc[23] = (float)(S.frame % (unsigned)slices);
    upc[24] = (float)S.prev_origin[0], upc[25] = (float)S.prev_origin[1], upc[26] = (float)S.prev_origin[2];
    upc[27] = S.level == 2 ? 40.0f : 24.0f;   // rays per probe
    upc[28] = GI_DX, upc[29] = GI_DY, upc[30] = GI_DZ, upc[31] = (float)slices;
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.update.pipe);
    rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.update.layout, 0, 5, uw);
    vkCmdPushConstants(cb, S.update.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof upc, upc);
    vkCmdDispatch(cb, GI_DX / 4, GI_DY / 4, GI_DZ / 4);
    mem_barrier(cb);

    // 2. apply the bounce over the scene colour, in place or through the work image
    float apc[28] = {j->pc[0], j->pc[1], j->pc[2], j->znear,
                     (float)w, (float)h, (S.level == 2 ? 0.60f : 0.35f) * j->fx_fade, upv ? 1.0f : 0.0f};
    memcpy(apc + 8, axes, sizeof axes);
    apc[20] = (float)S.origin[0], apc[21] = (float)S.origin[1], apc[22] = (float)S.origin[2], apc[23] = cell;
    apc[24] = GI_DX, apc[25] = GI_DY, apc[26] = GI_DZ, apc[27] = 0;
    VkDescriptorImageInfo ai[7] = {{in_place ? VK_NULL_HANDLE : S.nearest, ov, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.linear, uv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, k->irr_view, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, k->dir_view, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.linear, upv ? upv : dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {VK_NULL_HANDLE, k->out_view, VK_IMAGE_LAYOUT_GENERAL}};
    uint32_t nbind = in_place ? 6 : 7;
    VkWriteDescriptorSet aw[7];
    for (uint32_t i = 0; i < nbind; i++)
        aw[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1,
                                       .descriptorType = (i == 0 && in_place) || i == 6
                                                             ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                             : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                       .pImageInfo = &ai[i]};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, in_place ? S.apply_scene.pipe : S.apply.pipe);
    rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, in_place ? S.apply_scene.layout : S.apply.layout, 0,
             nbind, aw);
    vkCmdPushConstants(cb, in_place ? S.apply_scene.layout : S.apply.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof apc, apc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    mem_barrier(cb);
    if (!in_place) {
        VkImageBlit b = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                         .srcOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
                         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, scene->base_layer, 1},
                         .dstOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}}};
        vkCmdBlitImage(cb, k->out, VK_IMAGE_LAYOUT_GENERAL, scene->image, VK_IMAGE_LAYOUT_GENERAL, 1, &b,
                       VK_FILTER_NEAREST);
    }
    vk_texture_storage_written(scene->img);
    vk_fx_times_end(cb, fx);
    ex->recorded += in_place ? 9 : 10;
    S.frame++;
    if (!S.runs++)
        rt_log("global illumination: probe grid %dx%dx%d of %.0f m cells on a %ux%u scene, level %s, %s "
               "(experimental)", GI_DX, GI_DY, GI_DZ, cell, w, h, S.level == 2 ? "strong" : "light",
               in_place ? "applied in place" : "through a work image (no storage usage on the scene colour)");
    vk_exec_draw_new_cb(ex);
}

void vk_gi_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || S.ok < 0) return;
    struct Work *k = &S.work;
    if (k->irr_view) vkDestroyImageView(c->device, k->irr_view, NULL);
    if (k->dir_view) vkDestroyImageView(c->device, k->dir_view, NULL);
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->irr) vmaDestroyImage(c->vma, k->irr, k->irr_mem);
    if (k->dir) vmaDestroyImage(c->vma, k->dir, k->dir_mem);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    if (S.update.pipe) vkDestroyPipeline(c->device, S.update.pipe, NULL);
    if (S.apply.pipe) vkDestroyPipeline(c->device, S.apply.pipe, NULL);
    if (S.apply_scene.pipe) vkDestroyPipeline(c->device, S.apply_scene.pipe, NULL);
    if (S.nearest) vkDestroySampler(c->device, S.nearest, NULL);
    if (S.linear) vkDestroySampler(c->device, S.linear, NULL);
    if (S.update.layout) vkDestroyPipelineLayout(c->device, S.update.layout, NULL);
    if (S.apply.layout) vkDestroyPipelineLayout(c->device, S.apply.layout, NULL);
    if (S.apply_scene.layout) vkDestroyPipelineLayout(c->device, S.apply_scene.layout, NULL);
    if (S.update.dsl) vkDestroyDescriptorSetLayout(c->device, S.update.dsl, NULL);
    if (S.apply.dsl) vkDestroyDescriptorSetLayout(c->device, S.apply.dsl, NULL);
    if (S.apply_scene.dsl) vkDestroyDescriptorSetLayout(c->device, S.apply_scene.dsl, NULL);
    memset(&S, 0, sizeof S);
    S.ok = -1;
}
