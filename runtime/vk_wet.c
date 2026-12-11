// Wet surfaces and puddles in the rain (TOTK_WET_SURFACES: off, natural, strong; read at each present): the
// ground darkens and takes a sky sheen, droplets bead on upward faces and flat patches become puddles with a
// rippled reflection. What it shades and how the rain is inferred: runtime/shaders/wet_surface.comp.
//
// Where it runs: at the point of the contact shadows (vk_contact.c), after the water and the reflections and
// before the god rays: after the pass that composes the game's lighting into the scene colour and before the sky,
// the transparents and the bloom. vk_contact_plan hands over the scene colour, the linear depth, the G-buffer's
// targets 0 (object classes) and 3 (normal and smoothness), the half-resolution lighting target (sun visibility),
// the enclosure cube and the inverse-view axes, and vk_contact_exec calls vk_wet_exec.
//
// The passes, recorded like the reflections': the lit scene is copied into W.copy (B10G11R11, the scene's own
// format) with three blurred mips, and wet_surface.comp writes every pixel, wet where it applies, into the scene
// colour itself when it has storage usage (vk_exec_scene_in_place), else into W.out (RGBA16F), blitted back.
// The persistent wetness lives in a one-texel R32F storage image the shader integrates; it is cleared when the
// setting is switched off, so turning it back on starts dry and soaks again. The images only grow, as the
// reflections' do. With the setting off nothing is recorded and the picture is the game's.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "vk_clima.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_fx_times.h"
#include "vk_rec.h"
#include "wet_surface_spv.h"

#define MIPS 4u          // the copy's levels: full size and three blurred ones (the sky sheen reads the last)

static struct {
    int ok;                      // -1 not built, 0 failed, 1 ready
    int level, logged;           // the setting as of the last present (vk_wet_frame): 0 off, 1 natural, 2 strong
    float force;                 // TOTK_WET_FORCE: -1 infer the rain, else the wetness itself (testing)
    int debug;                   // TOTK_WET_DEBUG=1: wetness, soak and puddle in RGB
    int no_gbuf;                 // the G-buffer lacked target 0 or 3: logged once
    int state_dirty;             // the wetness texel wants clearing before the next run
    int64_t last_us;             // the world clock at the last run, for the wetness integral's step
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe, pipe_scene;   // the work image's RGBA16F result, and the scene colour written in place
    VkSampler nearest, linear;
    struct Work {
        uint32_t w, h, mips;
        VkImage copy, out, state;
        VmaAllocation copy_mem, out_mem, state_mem;
        VkImageView copy_view, out_view, state_view;
    } work;
    uint64_t runs;
} W = {.ok = -1, .logged = -1, .force = -1.0f, .last_us = -1};

void vk_wet_frame(void) {
    const char *v = cfg_value("TOTK_WET_SURFACES");
    int level = !strcmp(v, "natural") ? 1 : !strcmp(v, "strong") ? 2 : 0;
    if (level != W.level && !level) W.state_dirty = 1;   // switched off: the next run starts dry
    W.level = level;
    const char *f = cfg_get("TOTK_WET_FORCE");
    W.force = f && *f ? (float)atof(f) : -1.0f;
    const char *d = cfg_get("TOTK_WET_DEBUG");
    W.debug = d && *d ? atoi(d) : 0;
}

int vk_wet_wanted(void) { return W.ok != 0 && W.level > 0; }

static int image2d(uint32_t w, uint32_t h, uint32_t mips, VkFormat format, VkImageUsageFlags usage, VkImage *img,
                   VmaAllocation *mem, VkImageView *view) {
    const VkCtx *c = vk_ctx();
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = format, .extent = {w, h, 1}, .mipLevels = mips,
                            .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = usage, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, img, mem, NULL) != VK_SUCCESS) return 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = *img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1}};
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

// Once, at the first frame with the setting on, as the reflections set up: the copy is filtered and blitted from
// and to, the work result stored into and blitted into the scene colour, the wetness texel stored into. A device
// whose formats cannot do that keeps the game's picture.
static int init(void) {
    if (W.ok >= 0) return W.ok;
    W.ok = 0;
    const VkCtx *c = vk_ctx();
    VkFormatProperties rgba, r11, r32;
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_R16G16B16A16_SFLOAT, &rgba);
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_B10G11R11_UFLOAT_PACK32, &r11);
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_R32_SFLOAT, &r32);
    VkFormatFeatureFlags work = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT;
    VkFormatFeatureFlags copy = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT | VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                                VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    if ((rgba.optimalTilingFeatures & work) != work || (r11.optimalTilingFeatures & copy) != copy ||
        !(r32.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT)) {
        rt_log("wet: surfaces off: the device cannot store into, filter or blit the float formats they work in");
        return 0;
    }
    VkDescriptorSetLayoutBinding b[8];
    for (uint32_t i = 0; i < 8; i++)
        b[i] = (VkDescriptorSetLayoutBinding){i,
                                             i < 6 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                   : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                             1, VK_SHADER_STAGE_COMPUTE_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 8, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 96};
    VkSamplerCreateInfo sn = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkSamplerCreateInfo sl = sn;
    sl.magFilter = sl.minFilter = VK_FILTER_LINEAR, sl.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sl.maxLod = VK_LOD_CLAMP_NONE;
    if (!vk_pipeline_push_fn() || vkCreateDescriptorSetLayout(c->device, &dci, NULL, &W.dsl) != VK_SUCCESS) goto fail;
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &W.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    if (vkCreatePipelineLayout(c->device, &li, NULL, &W.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sn, NULL, &W.nearest) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sl, NULL, &W.linear) != VK_SUCCESS)
        goto fail;
    const struct { const uint32_t *spv; size_t size; VkPipeline *pipe; } pipes[2] = {
        {wet_surface_spv, sizeof wet_surface_spv, &W.pipe},
        {wet_surface_scene_spv, sizeof wet_surface_scene_spv, &W.pipe_scene}};
    for (int i = 0; i < 2; i++) {
        VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = pipes[i].size,
                                       .pCode = pipes[i].spv};
        VkShaderModule m = VK_NULL_HANDLE;
        if (vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) goto fail;
        VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                          .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                    .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                          .layout = W.layout};
        VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, pipes[i].pipe);
        vkDestroyShaderModule(c->device, m, NULL);
        if (r != VK_SUCCESS) goto fail;
    }
    return W.ok = 1;
fail:
    rt_log("wet: surfaces off: their pass could not be set up");
    return 0;
}

static void work_free(void *arg) {
    struct Work *k = arg;
    const VkCtx *c = vk_ctx();
    if (k->copy_view) vkDestroyImageView(c->device, k->copy_view, NULL);
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->state_view) vkDestroyImageView(c->device, k->state_view, NULL);
    if (k->copy) vmaDestroyImage(c->vma, k->copy, k->copy_mem);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    if (k->state) vmaDestroyImage(c->vma, k->state, k->state_mem);
    free(k);
}

// W.work large enough for a w x h scene, in GENERAL, as the reflections keep theirs. The wetness texel is made
// once and carried over a resize: the soak survives the scene changing size.
static int work_for(VkExec *ex, uint32_t w, uint32_t h) {
    struct Work *k = &W.work;
    if (k->copy && k->w >= w && k->h >= h) return 1;
    struct Work n = {.w = k->w > w ? k->w : w, .h = k->h > h ? k->h : h, .mips = MIPS,
                     .state = k->state, .state_mem = k->state_mem, .state_view = k->state_view};
    while (n.mips > 1 && ((n.w >> (n.mips - 1)) == 0 || (n.h >> (n.mips - 1)) == 0)) n.mips--;
    struct Work *old = malloc(sizeof *old);
    VkImageUsageFlags xfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!old ||
        !image2d(n.w, n.h, n.mips, VK_FORMAT_B10G11R11_UFLOAT_PACK32, VK_IMAGE_USAGE_SAMPLED_BIT | xfer, &n.copy,
                 &n.copy_mem, &n.copy_view) ||
        !image2d(n.w, n.h, 1, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | xfer, &n.out, &n.out_mem,
                 &n.out_view) ||
        (!n.state && !image2d(1, 1, 1, VK_FORMAT_R32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | xfer, &n.state,
                              &n.state_mem, &n.state_view))) {
        if (old) {
            struct Work drop = n;
            drop.state = k->state ? VK_NULL_HANDLE : n.state;   // a carried texel is not ours to drop
            *old = drop, work_free(old);
        }
        return 0;
    }
    int fresh_state = !k->state;
    *old = *k, old->state = VK_NULL_HANDLE, old->state_view = VK_NULL_HANDLE;   // carried into n
    *k = n;
    if (fresh_state) W.state_dirty = 1;
    if (old->copy) vk_completion_add(ex->fence, work_free, old);
    else free(old);
    VkImageMemoryBarrier2 ib[3];
    VkImage im[3] = {k->copy, k->out, k->state};
    int nim = fresh_state ? 3 : 2;
    for (int i = 0; i < nim; i++)
        ib[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = im[i],
                                        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = (uint32_t)nim,
                           .pImageMemoryBarriers = ib};
    vkCmdPipelineBarrier2(ex->cb, &di);
    ex->recorded++;
    return 1;
}

static void blit(VkCommandBuffer cb, VkImage src, uint32_t sl, uint32_t slayer, uint32_t sw, uint32_t sh, VkImage dst,
                 uint32_t dl, uint32_t dlayer, uint32_t dw, uint32_t dh, VkFilter f) {
    VkImageBlit b = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, sl, slayer, 1},
                     .srcOffsets = {{0, 0, 0}, {(int32_t)sw, (int32_t)sh, 1}},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dl, dlayer, 1},
                     .dstOffsets = {{0, 0, 0}, {(int32_t)dw, (int32_t)dh, 1}}};
    vkCmdBlitImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &b, f);
    mem_barrier(cb);
}

void vk_wet_exec(VkExec *ex, const VkExecJob *j) {
    int level = W.level;
    if (level != W.logged) {
        static const char *const names[3] = {"off", "natural", "strong"};
        if (W.logged >= 0 || level) rt_log("wet: surfaces %s (rain inferred from the sky; TOTK_WET_FORCE overrides)", names[level]);
        W.logged = level;
    }
    if (!level || !init()) return;
    const VkExecTarget *scene = &j->scene, *depth = &j->depth, *cls = &j->aux[0], *nrm = &j->aux[1];
    if (!scene->img || !depth->img || !cls->img || !nrm->img) {
        if (!W.no_gbuf) rt_log("wet: no wet surfaces: the G-buffer has no RGBA8 target 0 (object classes) or 3 (normal)");
        W.no_gbuf = 1;
        return;
    }
    uint32_t w = scene->width, h = scene->height;
    if (!work_for(ex, w, h)) {
        rt_log("wet: surfaces off: no memory for a %ux%u scene", w, h);
        W.ok = 0;
        return;
    }
    const struct Work *k = &W.work;
    VkImageView dv = vk_exec_target_view(depth->img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT,
                                         depth->level, depth->base_layer, 1, 0);
    VkImageView cv = vk_exec_target_view(cls->img, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, 0, cls->base_layer, 1, 0);
    VkImageView nv = vk_exec_target_view(nrm->img, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, 0, nrm->base_layer, 1, 0);
    VkImageView sv = j->sun.img ? vk_exec_target_view(j->sun.img, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                                      VK_IMAGE_ASPECT_COLOR_BIT, 0, j->sun.base_layer, 1, 0)
                                : VK_NULL_HANDLE;
    VkImageView uv = j->encl.img ? vk_exec_target_view(j->encl.img, VK_FORMAT_R16_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                                       VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 1, 0)
                                 : VK_NULL_HANDLE;
    int in_place = vk_exec_scene_in_place(scene);
    VkImageView ov = in_place ? vk_exec_target_view(scene->img, scene->format, VK_IMAGE_VIEW_TYPE_2D,
                                                    VK_IMAGE_ASPECT_COLOR_BIT, 0, scene->base_layer, 1, 0)
                              : k->out_view;
    if (!dv || !cv || !nv || !ov) return;
    VkFxTime fx = vk_fx_times_begin(ex->cb, VK_FX_WET);
    vk_exec_barrier(ex);
    VkCommandBuffer cb = ex->cb;
    if (W.state_dirty) {
        VkClearColorValue zero = {{0.0f, 0.0f, 0.0f, 0.0f}};
        VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(cb, k->state, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
        mem_barrier(cb);
        W.state_dirty = 0;
        W.last_us = -1;
    }
    // The lit scene into the copy, and its blurred mips for the sky sheen and the puddle mirror.
    blit(cb, scene->image, 0, scene->base_layer, w, h, k->copy, 0, 0, w, h, VK_FILTER_NEAREST);
    for (uint32_t l = 1; l < k->mips && (w >> l) && (h >> l); l++)
        blit(cb, k->copy, l - 1, 0, w >> (l - 1), h >> (l - 1), k->copy, l, 0, w >> l, h >> l, VK_FILTER_LINEAR);
    VkDescriptorImageInfo infos_[8] = {
        {W.linear, k->copy_view, VK_IMAGE_LAYOUT_GENERAL},
        {W.nearest, dv, VK_IMAGE_LAYOUT_GENERAL},
        {W.nearest, cv, VK_IMAGE_LAYOUT_GENERAL},
        {W.nearest, nv, VK_IMAGE_LAYOUT_GENERAL},
        {W.nearest, sv ? sv : dv, VK_IMAGE_LAYOUT_GENERAL},   // not read without a sun view (the flags say so)
        {W.nearest, uv ? uv : dv, VK_IMAGE_LAYOUT_GENERAL},   // not read without the enclosure cube
        {VK_NULL_HANDLE, k->state_view, VK_IMAGE_LAYOUT_GENERAL},
        {VK_NULL_HANDLE, ov, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet wr[8];
    for (uint32_t i = 0; i < 8; i++)
        wr[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1,
                                       .descriptorType = i < 6 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                               : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                       .pImageInfo = &infos_[i]};
    // The wetness integral's step from the world clock, clamped: a load or a menu pause is not a minute of rain.
    int64_t now = frame_step_world_us();
    float dt = 1.0f / 60.0f;
    if (now >= 0 && W.last_us >= 0 && now > W.last_us)
        dt = fminf(0.25f, (float)(now - W.last_us) * 1e-6f);
    if (now >= 0) W.last_us = now;
    float pc[24] = {j->pc[0], j->pc[1], j->pc[2], j->znear,
                    (float)w, (float)h, 1.0f / (float)k->w, 1.0f / (float)k->h};
    memcpy(pc + 8, j->water_axes[0], 4 * sizeof(float));
    memcpy(pc + 12, j->water_axes[1], 4 * sizeof(float));
    // The sun in world space, as the water surface takes it; a zero sun leaves the rain proxy off in the shader.
    float sun[3], len = 0;
    for (int axis = 0; axis < 3; axis++) {
        const float *row = j->water_axes[axis];
        sun[axis] = row[0] * j->pc[4] + row[1] * j->pc[5] + row[2] * j->pc[6];
        len += sun[axis] * sun[axis];
    }
    len = len > 0 ? 1.0f / sqrtf(len) : 0;
    pc[16] = sun[0] * len, pc[17] = sun[1] * len, pc[18] = sun[2] * len;
    pc[19] = now > 0 ? (float)(now % 3600000000LL) * 1e-6f : 0;
    pc[20] = (float)level, pc[21] = dt, pc[22] = W.force;
    if (W.force < 0) {
        // The shared weather signal feeds the rain integral alongside the shader's own sky proxy, night
        // rain included: encoded as -2-rain so the shader tells it from plain inference (-1) and from a
        // forced wetness (0..1). Confidence scales it; indoors the proxy alone decides.
        VkClimaState clima = vk_clima_state();
        if (!clima.interior && (clima.clima == VK_CLIMA_LLUVIA || clima.clima == VK_CLIMA_TORMENTA))
            pc[22] = -2.0f - clima.confianza * (0.35f + 0.65f * clima.intensidad);
    }
    pc[23] = (float)((sv ? 1 : 0) | (uv ? 2 : 0) | (W.debug ? 4 : 0));
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, in_place ? W.pipe_scene : W.pipe);
    rec_push(vk_pipeline_push_fn(), cb, VK_PIPELINE_BIND_POINT_COMPUTE, W.layout, 0, 8, wr);
    vkCmdPushConstants(cb, W.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    mem_barrier(cb);
    if (!in_place) blit(cb, k->out, 0, 0, w, h, scene->image, 0, scene->base_layer, w, h, VK_FILTER_NEAREST);
    vk_texture_storage_written(scene->img);
    vk_fx_times_end(cb, fx);
    ex->recorded += in_place ? 10 : 12;
    if (!W.runs++)
        rt_log("wet: surfaces on a %ux%u scene, %s", w, h,
               in_place ? "written in place" : "through a work image (no storage usage on the scene colour)");
    vk_exec_draw_new_cb(ex);
}

void vk_wet_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || W.ok < 0) return;
    struct Work *k = &W.work;
    if (k->copy_view) vkDestroyImageView(c->device, k->copy_view, NULL);
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->state_view) vkDestroyImageView(c->device, k->state_view, NULL);
    if (k->copy) vmaDestroyImage(c->vma, k->copy, k->copy_mem);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    if (k->state) vmaDestroyImage(c->vma, k->state, k->state_mem);
    if (W.pipe) vkDestroyPipeline(c->device, W.pipe, NULL);
    if (W.pipe_scene) vkDestroyPipeline(c->device, W.pipe_scene, NULL);
    if (W.nearest) vkDestroySampler(c->device, W.nearest, NULL);
    if (W.linear) vkDestroySampler(c->device, W.linear, NULL);
    if (W.layout) vkDestroyPipelineLayout(c->device, W.layout, NULL);
    if (W.dsl) vkDestroyDescriptorSetLayout(c->device, W.dsl, NULL);
    memset(&W, 0, sizeof W);
    W.ok = W.logged = -1;
    W.force = -1.0f;
    W.last_us = -1;
}
