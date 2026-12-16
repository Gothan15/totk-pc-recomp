// Volumetric fog of our own (TOTK_VOL_FOG: vanilla, light or strong) and light volumetric clouds
// (TOTK_VOL_CLOUDS: off or light, live) riding the same march, replacing the game's fog instead of
// adding to it, as the water surface replaces the native water. Two halves:
//
//   1. The native fog off. The open world's fog lives in the EnvPalette tables (FogStart/FogEnd distance
//      fog, the Y-fog alpha and the volume-mask intensity), served once at start by romfs.c. With the
//      setting at light or strong, vol_fog_overlay (romfs.c) serves the pack patched by dark_nights.c's
//      fog-off walk (vol_fog_pack_build): the distances pushed a thousandfold out, the Y-fog and the
//      volume mask zeroed, in the BYML v2 and v7 tables alike. That is why the setting is read at
//      start, like dark nights: the palette pack is the game's to load once. The cave palettes are
//      left alone, and this pass fades out under rock (the enclosure cube), so caves keep their
//      authored fog and only the open world changes hands. Dark nights composes under it: its night
//      colours stay, the fog fields are overridden by the fog-off patch served after it.
//   2. Our fog in its place, at the point of the contact shadows (vk_contact.c): after the lighting
//      composite, the march, the water and the reflections, before the light shafts, the sky, the
//      transparents and the bloom. vol_fog.comp at half the scene's size writes the in-scatter and factor
//      (density by distance and low ground, world-space noise drifting, sky tint from the scene itself,
//      Henyey-Greenstein phase toward the sun scaled by the game's sun visibility); vol_fog_blend.comp
//      mixes it over the scene colour at full size with a depth-guided upsample, in place when the scene
//      colour has storage usage, else through a work image blitted back, as the shafts do.
//
// The horizon is this pass's responsibility once the native fog is off: the factor reaches near-full at the
// horizon band of the far plane, so geometry stopping at draw distance fades into fog instead of ending
// against the sky. With god rays also on, the sun phase here is gentler (the shader is told): the shafts
// add that light themselves, and the two together must not double it. No temporal history: the noise is
// world-anchored and drifts slowly, so there is nothing to ghost under frame generation.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_fx_times.h"
#include "vk_rec.h"
#include "vol_fog_blend_spv.h"
#include "vol_fog_spv.h"

static struct {
    int ok;                      // -1 not built, 0 failed, 1 ready
    int level;                   // the setting as of the last present (vk_fog_frame): 0 vanilla, 1 light, 2 strong
    int clouds;                  // TOTK_VOL_CLOUDS=light as of the last present: the cloud band in the same march
    unsigned cfg_seen;           // cfg_version leída, + 1 (0: nunca): sin cambio de ajustes no se relee la config
    PFN_vkCmdPushDescriptorSetKHR push;
    VkSampler nearest, linear;
    struct { VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkPipeline pipe; } fog, blend, blend_scene;
    struct Work {
        uint32_t w, h;           // the scene size the images cover (they only grow)
        VkImage fog, out;
        VmaAllocation fog_mem, out_mem;
        VkImageView fog_view, out_view;
    } work;
    uint64_t runs;
} S = {.ok = -1};

void vk_fog_frame(void) {
    // Cacheado por cfg_version (como SMAA y color): cada present releía dos claves aunque nada hubiera cambiado.
    unsigned ver = cfg_version();
    if (S.cfg_seen == ver + 1) return;
    S.cfg_seen = ver + 1;
    const char *v = cfg_value("TOTK_VOL_FOG");
    S.level = !strcmp(v, "light") ? 1 : !strcmp(v, "strong") ? 2 : 0;
    S.clouds = !strcmp(cfg_value("TOTK_VOL_CLOUDS"), "light");
}

int vk_fog_wanted(void) { return S.ok != 0 && (S.level > 0 || S.clouds); }

// The palette half, read where romfs.c serves the packs: 1 when the native open-world fog is to be turned
// off at start because our fog replaces it.
int vol_fog_replaces_native(void) {
    const char *v = cfg_value("TOTK_VOL_FOG");
    return !strcmp(v, "light") || !strcmp(v, "strong");
}

static int image2d(uint32_t w, uint32_t h, VkFormat format, VkImageUsageFlags usage, VkImage *img,
                   VmaAllocation *mem, VkImageView *view) {
    const VkCtx *c = vk_ctx();
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = format, .extent = {w, h, 1}, .mipLevels = 1,
                            .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = usage, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, img, mem, NULL) != VK_SUCCESS) return 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = *img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format,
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
    VkDescriptorSetLayoutBinding b[5];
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

// Once, at the first frame with the setting on. The work images are filtered, stored into and blitted; a
// device whose formats cannot do that keeps the game's picture (and, the native fog being off, a clearer
// one: the log says so).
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
        rt_log("volumetric fog: off: the device cannot store into, filter or blit the float formats it works in");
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
    static const VkDescriptorType fog_t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkDescriptorType blend_t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkDescriptorType blend_scene_t[] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
    if (!S.push || vkCreateSampler(c->device, &sn, NULL, &S.nearest) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sl, NULL, &S.linear) != VK_SUCCESS ||
        !make_pipe(c, S.fog.dsl = make_dsl(c, fog_t, 5), 112, vol_fog_spv, sizeof vol_fog_spv, &S.fog.layout,
                   &S.fog.pipe) ||
        !make_pipe(c, S.blend.dsl = make_dsl(c, blend_t, 4), 16, vol_fog_blend_spv, sizeof vol_fog_blend_spv,
                   &S.blend.layout, &S.blend.pipe) ||
        !make_pipe(c, S.blend_scene.dsl = make_dsl(c, blend_scene_t, 3), 16, vol_fog_blend_scene_spv,
                   sizeof vol_fog_blend_scene_spv, &S.blend_scene.layout, &S.blend_scene.pipe)) {
        rt_log("volumetric fog: off: its passes could not be set up");
        return 0;
    }
    return S.ok = 1;
}

static void work_free(void *arg) {
    struct Work *k = arg;
    const VkCtx *c = vk_ctx();
    if (k->fog_view) vkDestroyImageView(c->device, k->fog_view, NULL);
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->fog) vmaDestroyImage(c->vma, k->fog, k->fog_mem);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    free(k);
}

// S.work large enough for a w x h scene, in GENERAL: as it is, or new images that cover both sizes. The ones
// they replace were read by the frames before this one, so they go when the GPU has finished this submission,
// as the shafts' do. 0: no memory.
static int work_for(VkExec *ex, uint32_t w, uint32_t h) {
    struct Work *k = &S.work;
    if (k->out && k->w >= w && k->h >= h) return 1;
    struct Work n = {.w = k->w > w ? k->w : w, .h = k->h > h ? k->h : h};
    struct Work *old = malloc(sizeof *old);
    VkImageUsageFlags xfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!old ||
        !image2d((n.w + 1) / 2, (n.h + 1) / 2, VK_FORMAT_R16G16B16A16_SFLOAT,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, &n.fog, &n.fog_mem, &n.fog_view) ||
        !image2d(n.w, n.h, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | xfer, &n.out, &n.out_mem,
                 &n.out_view)) {
        if (old) *old = n, work_free(old);
        return 0;
    }
    *old = *k, *k = n;
    if (old->out) vk_completion_add(ex->fence, work_free, old);
    else free(old);
    VkImageMemoryBarrier2 ib[2];
    VkImage im[2] = {k->fog, k->out};
    for (int i = 0; i < 2; i++)
        ib[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                        .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = im[i],
                                        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 2,
                           .pImageMemoryBarriers = ib};
    vkCmdPipelineBarrier2(ex->cb, &di);
    ex->recorded++;
    return 1;
}

void vk_fog_exec(VkExec *ex, const VkExecJob *j) {
    if ((!S.level && !S.clouds) || !init()) return;
    const VkExecTarget *scene = &j->scene, *depth = &j->depth, *sun = &j->sun;
    if (!scene->img || !depth->img) return;
    uint32_t w = scene->width, h = scene->height;
    if (!work_for(ex, w, h)) {
        rt_log("volumetric fog: off: no memory for a %ux%u scene", w, h);
        S.ok = 0;
        return;
    }
    const struct Work *k = &S.work;
    VkImageView sv = vk_exec_target_view(scene->img, scene->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT,
                                         0, scene->base_layer, 1, 0);
    VkImageView dv = vk_exec_target_view(depth->img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, 0, depth->base_layer, 1, 0);
    // No lighting target this frame: the visibility reads as the depth's own values through a dummy binding
    // and the shader's sun term is scaled by it; a frame without it fogs unlit rather than not at all, the
    // native fog being off.
    VkImageView uv = sun->img ? vk_exec_target_view(sun->img, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                                    VK_IMAGE_ASPECT_COLOR_BIT, 0, sun->base_layer, 1, 0)
                              : VK_NULL_HANDLE;
    VkImageView up = VK_NULL_HANDLE;
    if (j->encl.use_seq) {   // the cube may be gone by now: the weak reference says so instead of a stale pin
        vk_texture_lock();
        const VkTexImage *cube = vk_texture_resolve_locked(j->encl);
        if (cube) up = vk_exec_target_view(cube, VK_FORMAT_R16_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                           VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 1, 0);   // layer 2: +Y, up
        vk_texture_unlock();
    }
    int in_place = vk_exec_scene_in_place(scene);
    VkImageView ov = in_place ? vk_exec_target_view(scene->img, scene->format, VK_IMAGE_VIEW_TYPE_2D,
                                                    VK_IMAGE_ASPECT_COLOR_BIT, 0, scene->base_layer, 1, 0)
                              : k->out_view;
    if (!sv || !dv || !ov) return;
    // The nubes row prices the clouds alone; with the fog on too, the shared march is the niebla row.
    VkFxTime fx = vk_fx_times_begin(ex->cb, S.clouds && !S.level ? VK_FX_CLOUDS : VK_FX_FOG);
    vk_exec_barrier(ex);   // as the march and the shafts: final images, out of the feedback layout
    VkCommandBuffer cb = ex->cb;
    uint32_t hw = (w + 1) / 2, hh = (h + 1) / 2;
    // 1. the fog itself, at half the scene's size
    VkDescriptorImageInfo fi[5] = {{S.linear, sv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.linear, uv ? uv : dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.linear, up ? up : dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {VK_NULL_HANDLE, k->fog_view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet fw[5];
    for (uint32_t i = 0; i < 5; i++)
        fw[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1,
                                       .descriptorType = i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                               : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                       .pImageInfo = &fi[i]};
    float fpc[28] = {j->pc[0], j->pc[1], j->pc[2], j->znear,
                     j->pc[4], j->pc[5], j->pc[6], (float)S.level,
                     (float)w, (float)h, (float)hw, (float)hh};
    // Inverse-view rows from the camera block's view rows the plan hands over (j->cam_view, world to
    // view): axis k of the world is column k of the rotation, its offset the camera's position along it.
    // up (world Y, w the camera's height) at 12, axis_x at 16, axis_z at 20, as vol_fog.comp reads them.
    for (int i = 0; i < 3; i++) {
        int k = i == 0 ? 1 : i == 1 ? 0 : 2;
        float *axis = fpc + 12 + i * 4;
        axis[0] = j->cam_view[k], axis[1] = j->cam_view[4 + k], axis[2] = j->cam_view[8 + k];
        axis[3] = -(axis[0] * j->cam_view[3] + axis[1] * j->cam_view[7] + axis[2] * j->cam_view[11]);
    }
    fpc[24] = (float)(plat_now_ns() % 3600000000000ull) / 1e9f;   // the drift clock, wrapping hourly
    fpc[25] = up ? 1.0f : 0.0f;
    fpc[26] = vk_godrays_wanted() ? 1.0f : 0.0f;   // the shafts add the sun's light too: gentler phase, and
                                                    // their mask reads the cloud-blended scene, so banks cut them
    fpc[27] = S.clouds ? 1.0f : 0.0f;              // the light cloud band in the same march (vol_fog.comp)
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.fog.pipe);
    rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.fog.layout, 0, 5, fw);
    vkCmdPushConstants(cb, S.fog.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof fpc, fpc);
    vkCmdDispatch(cb, (hw + 7) / 8, (hh + 7) / 8, 1);
    mem_barrier(cb);
    // 2. the blend, at the scene's size: in place, or into the work image
    float bpc[4] = {(float)w, (float)h, (float)((k->w + 1) / 2), (float)((k->h + 1) / 2)};
    if (in_place) {
        VkDescriptorImageInfo bi[3] = {{VK_NULL_HANDLE, ov, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.nearest, k->fog_view, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.nearest, dv, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet bw[3];
        for (uint32_t i = 0; i < 3; i++)
            bw[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                           .descriptorCount = 1,
                                           .descriptorType = i < 1 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                   : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                           .pImageInfo = &bi[i]};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.blend_scene.pipe);
        rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.blend_scene.layout, 0, 3, bw);
        vkCmdPushConstants(cb, S.blend_scene.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof bpc, bpc);
    } else {
        VkDescriptorImageInfo bi[4] = {{S.nearest, sv, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.nearest, k->fog_view, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.nearest, dv, VK_IMAGE_LAYOUT_GENERAL},
                                       {VK_NULL_HANDLE, ov, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet bw[4];
        for (uint32_t i = 0; i < 4; i++)
            bw[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                           .descriptorCount = 1,
                                           .descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                                   : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                           .pImageInfo = &bi[i]};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.blend.pipe);
        rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.blend.layout, 0, 4, bw);
        vkCmdPushConstants(cb, S.blend.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof bpc, bpc);
    }
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    mem_barrier(cb);
    // 3. without storage usage on the scene colour, the picture back into it from the work image
    if (!in_place) {
        VkImageBlit b = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                         .srcOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
                         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, scene->base_layer, 1},
                         .dstOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}}};
        vkCmdBlitImage(cb, k->out, VK_IMAGE_LAYOUT_GENERAL, scene->image, VK_IMAGE_LAYOUT_GENERAL, 1, &b,
                       VK_FILTER_NEAREST);
    }
    vk_texture_storage_written(scene->img);   // as the march does: a fence write-back snapshot made before is stale
    vk_fx_times_end(cb, fx);
    ex->recorded += in_place ? 8 : 9;
    if (!S.runs++)
        rt_log("volumetric fog: %s%s on a %ux%u scene, %s, %s", S.level == 2 ? "strong" : S.level ? "light" : "vanilla",
               S.clouds ? " with light clouds" : "", w, h,
               S.level ? "replacing the native fog" : "clouds alone, native fog untouched",
               in_place ? "blended in place" : "through a work image (no storage usage on the scene colour)");
    vk_exec_draw_new_cb(ex);   // the game's bound compute pipeline and descriptors were replaced: bind them again
}

void vk_fog_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || S.ok < 0) return;
    struct Work *k = &S.work;
    if (k->fog_view) vkDestroyImageView(c->device, k->fog_view, NULL);
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->fog) vmaDestroyImage(c->vma, k->fog, k->fog_mem);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    if (S.fog.pipe) vkDestroyPipeline(c->device, S.fog.pipe, NULL);
    if (S.blend.pipe) vkDestroyPipeline(c->device, S.blend.pipe, NULL);
    if (S.blend_scene.pipe) vkDestroyPipeline(c->device, S.blend_scene.pipe, NULL);
    if (S.nearest) vkDestroySampler(c->device, S.nearest, NULL);
    if (S.linear) vkDestroySampler(c->device, S.linear, NULL);
    if (S.fog.layout) vkDestroyPipelineLayout(c->device, S.fog.layout, NULL);
    if (S.blend.layout) vkDestroyPipelineLayout(c->device, S.blend.layout, NULL);
    if (S.blend_scene.layout) vkDestroyPipelineLayout(c->device, S.blend_scene.layout, NULL);
    if (S.fog.dsl) vkDestroyDescriptorSetLayout(c->device, S.fog.dsl, NULL);
    if (S.blend.dsl) vkDestroyDescriptorSetLayout(c->device, S.blend.dsl, NULL);
    if (S.blend_scene.dsl) vkDestroyDescriptorSetLayout(c->device, S.blend_scene.dsl, NULL);
    memset(&S, 0, sizeof S);
    S.ok = -1;
}
