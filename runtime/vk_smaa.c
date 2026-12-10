// SMAA 1x (Enhanced Subpixel Morphological Antialiasing), the FXAA setting's third mode (TOTK_FXAA:
// off, the game's own FXAA, or smaa, live). Where the game's FXAA would draw, its draw is skipped
// (vk_dlaa.c vk_dlaa_skip_draw, which knows the shader) and these three compute passes run over the
// scene's light target instead, before the game's tonemap draws over it: luma edge detection, blending
// weight calculation (the reference's area and search lookup textures, smaa_tables.h) and neighborhood
// blending into a scratch image of the scene's format, copied back over the scene. The passes are the
// reference SMAA's (iryoku/smaa, SMAA_PRESET_HIGH: threshold 0.1, 32 search steps, 16 diagonal steps,
// corner rounding 25), ported to GLSL in runtime/shaders/smaa_*.comp; predication is the one reference
// feature left out, as it needs a second buffer to predicate on, which this point of the frame does not
// offer. An upscaler's picture (DLSS or FSR, in place or scaled) is already anti-aliased, so the mode
// then behaves as the game's FXAA, and with the game's own scaling (a scene smaller than the output,
// drawn by the FXAA shader without the depth attachment) the scaling draw likewise stays the game's.
//
// Two recordings, as with frame generation's HUD copy (vk_dlaa.c): the sequential replay runs the
// passes at the FXAA draw itself (vk_smaa_run, the pass ended and begun again around them); a chunked
// replay plans a record in its scan (vk_smaa_plan, vk_exec.c scan_draw) due before the game's tonemap
// draw, the first draw into the light target without the scene depth after the FXAA's pass, and
// vk_exec.c run_job records it there (vk_smaa_exec). The scan cannot see fragment shaders, so the plan
// counts the draws into the light target with the scene depth attached once the scene has ended
// (vk_dlaa_scene_ended): the bloom composite is the first, the FXAA's pass the second. The scene
// target must be the game's RGBA16F light target at its base level and layer; anything else leaves
// the frame to the game's FXAA.
#include <stdlib.h>
#include <string.h>
#include <zstd.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "smaa_blend_spv.h"
#include "smaa_edges_spv.h"
#include "smaa_tables.h"
#include "smaa_weights_spv.h"
#include "vk.h"
#include "vk_dlaa.h"
#include "vk_exec.h"
#include "vk_fx_times.h"
#include "vk_smaa.h"

enum { PASS_EDGES, PASS_WEIGHTS, PASS_BLEND, PASS_N };
enum { OLD_MAX = 8 };
static struct {
    PlatMutex lk;
    int ok, failed, logged;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkSampler point, linear;
    struct { VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkPipeline pipe; } pass[PASS_N];
    VkImage area_img, search_img;           // the lookup textures, in SHADER_READ_ONLY_OPTIMAL once uploaded
    VmaAllocation area_alloc, search_alloc;
    VkImageView area_view, search_view;
    VkBuffer stage;                         // the lookup textures' upload source, kept with the device
    VmaAllocation stage_alloc;
    int uploaded;
    VkImage img[3];                         // edges, weights, blend output, at w x h
    VmaAllocation alloc[3];
    VkImageView view[3];
    uint32_t w, h;
    int laid_out;                           // img[] have been taken out of UNDEFINED once
    struct { VkImage img[3]; VmaAllocation alloc[3]; VkImageView view[3]; } old[OLD_MAX];
    int nold;
    // vk_smaa_plan's counting (the submitting thread's, as the scan is): draws into the light target
    // with the scene depth since the scene ended, and the record armed by the FXAA's pass.
    int seen, pending;
    VkExecTarget target;
} S = {.lk = PLAT_MUTEX_INIT};

int vk_smaa_mode(void) {
    static unsigned seen;   // the cfg_version read, + 1 (0: never)
    static int mode = 1;
    unsigned v = cfg_version();
    if (seen != v + 1) {
        seen = v + 1;
        const char *s = cfg_value("TOTK_FXAA");
        mode = !strcmp(s, "0") || !strcmp(s, "off") ? 0 : !strcmp(s, "smaa") ? 2 : 1;
    }
    return mode;
}

int vk_smaa_fits(const VkExecTarget *t) {
    return t->image && t->format == VK_FORMAT_R16G16B16A16_SFLOAT && !t->level && !t->base_layer &&
           t->samples <= 1 && !t->is3d;
}

static VkDescriptorSetLayout make_dsl(VkCtx *c, const VkDescriptorType *types, uint32_t n) {
    VkDescriptorSetLayoutBinding b[4];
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

static int make_pass(VkCtx *c, int i, const VkDescriptorType *types, uint32_t n, const uint32_t *spv, size_t spv_size) {
    S.pass[i].dsl = make_dsl(c, types, n);
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &S.pass[i].dsl, .pushConstantRangeCount = 1,
                                     .pPushConstantRanges = &pr};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_size,
                                   .pCode = spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (!S.pass[i].dsl || vkCreatePipelineLayout(c->device, &li, NULL, &S.pass[i].layout) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS)
        return 0;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = S.pass[i].layout};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &S.pass[i].pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    return r == VK_SUCCESS;
}

static int make_image(VkCtx *c, VkFormat format, uint32_t w, uint32_t h, VkImageUsageFlags usage, VkImage *img,
                      VmaAllocation *alloc, VkImageView *view) {
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = format, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL, .usage = usage};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, img, alloc, NULL) != VK_SUCCESS) return 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = *img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = format,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, view) != VK_SUCCESS) return 0;
    return 1;
}

// The pipelines, the samplers and the lookup textures (their upload waits for a command buffer,
// upload_tables). The area texture is zstd-compressed in smaa_tables.h: 179,200 bytes of smooth
// gradients and empty patterns, decompressed here into the staging buffer.
static int init(VkCtx *c) {
    if (!c || !c->device) return 0;
    S.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    if (!S.push || vkCreateSampler(c->device, &si, NULL, &S.point) != VK_SUCCESS) return 0;
    si.magFilter = si.minFilter = VK_FILTER_LINEAR;
    if (vkCreateSampler(c->device, &si, NULL, &S.linear) != VK_SUCCESS) return 0;
    static const VkDescriptorType edges_t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkDescriptorType weights_t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                 VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkDescriptorType blend_t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    if (!make_pass(c, PASS_EDGES, edges_t, 2, smaa_edges_spv, sizeof smaa_edges_spv) ||
        !make_pass(c, PASS_WEIGHTS, weights_t, 4, smaa_weights_spv, sizeof smaa_weights_spv) ||
        !make_pass(c, PASS_BLEND, blend_t, 3, smaa_blend_spv, sizeof smaa_blend_spv))
        return 0;
    if (!make_image(c, VK_FORMAT_R8G8_UNORM, SMAA_AREA_TEX_W, SMAA_AREA_TEX_H,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &S.area_img, &S.area_alloc,
                    &S.area_view) ||
        !make_image(c, VK_FORMAT_R8_UNORM, SMAA_SEARCH_TEX_W, SMAA_SEARCH_TEX_H,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &S.search_img, &S.search_alloc,
                    &S.search_view))
        return 0;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
                             .size = SMAA_AREA_TEX_SIZE + SMAA_SEARCH_TEX_W * SMAA_SEARCH_TEX_H,
                             .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
    VmaAllocationCreateInfo ai = {.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT,
                                  .usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST};
    void *data = NULL;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &S.stage, &S.stage_alloc, NULL) != VK_SUCCESS ||
        vmaMapMemory(c->vma, S.stage_alloc, &data) != VK_SUCCESS)
        return 0;
    size_t got = ZSTD_decompress(data, SMAA_AREA_TEX_SIZE, smaa_area_zstd, sizeof smaa_area_zstd);
    memcpy((char *)data + SMAA_AREA_TEX_SIZE, smaa_search_bytes, sizeof smaa_search_bytes);
    vmaUnmapMemory(c->vma, S.stage_alloc);
    if (got != SMAA_AREA_TEX_SIZE) {
        rt_log("smaa: the area texture decompresses to %zu bytes, not %d: SMAA is off", got, SMAA_AREA_TEX_SIZE);
        return 0;
    }
    return S.ok = 1;
}

int vk_smaa_ready(void) {
    if (S.ok) return 1;
    if (S.failed) return 0;
    plat_mutex_lock(&S.lk);
    if (!S.ok && !S.failed) {
        if (!init(vk_ctx())) {
            S.failed = 1;
            rt_log("smaa: off, its pipelines or textures could not be created: the game's FXAA stands");
        }
    }
    plat_mutex_unlock(&S.lk);
    return S.ok;
}

static void image_barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkImageLayout to,
                          VkPipelineStageFlags2 s0, VkAccessFlags2 a0, VkPipelineStageFlags2 s1, VkAccessFlags2 a1) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = s0,
                               .srcAccessMask = a0, .dstStageMask = s1, .dstAccessMask = a1, .oldLayout = from,
                               .newLayout = to, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img,
                               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                          .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

static void upload_tables(VkCommandBuffer cb) {
    VkImageMemoryBarrier2 b[2] = {
        {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = S.area_img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}},
        {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
         .dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT, .dstAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
         .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
         .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
         .image = S.search_img, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 2,
                          .pImageMemoryBarriers = b};
    vkCmdPipelineBarrier2(cb, &d);
    VkBufferImageCopy cp[2] = {
        {.bufferOffset = 0, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {SMAA_AREA_TEX_W, SMAA_AREA_TEX_H, 1}},
        {.bufferOffset = SMAA_AREA_TEX_SIZE, .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
         .imageExtent = {SMAA_SEARCH_TEX_W, SMAA_SEARCH_TEX_H, 1}}};
    vkCmdCopyBufferToImage(cb, S.stage, S.area_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp[0]);
    vkCmdCopyBufferToImage(cb, S.stage, S.search_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &cp[1]);
    for (int i = 0; i < 2; i++) {
        b[i].srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT, b[i].srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        b[i].dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
        b[i].dstAccessMask = VK_ACCESS_2_SHADER_SAMPLED_READ_BIT;
        b[i].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, b[i].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }
    vkCmdPipelineBarrier2(cb, &d);
    S.uploaded = 1;
}

static int ensure_size(VkCtx *c, uint32_t w, uint32_t h) {
    if (S.img[0] && S.w == w && S.h == h) return 1;
    if (S.img[0]) {   // a resolution change: the old set stays until the device goes, as a record of an
                      // earlier chunk may still read it
        if (S.nold < OLD_MAX) {
            for (int i = 0; i < 3; i++)
                S.old[S.nold].img[i] = S.img[i], S.old[S.nold].alloc[i] = S.alloc[i],
                S.old[S.nold].view[i] = S.view[i];
            S.nold++;
        }
        S.img[0] = VK_NULL_HANDLE;
    }
    static const VkFormat formats[3] = {VK_FORMAT_R8G8B8A8_UNORM, VK_FORMAT_R8G8B8A8_UNORM,
                                        VK_FORMAT_R16G16B16A16_SFLOAT};
    for (int i = 0; i < 3; i++) {
        VkImageUsageFlags usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT;
        if (i == 2) usage |= VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (!make_image(c, formats[i], w, h, usage, &S.img[i], &S.alloc[i], &S.view[i])) {
            S.img[0] = VK_NULL_HANDLE;
            return 0;
        }
    }
    S.w = w, S.h = h, S.laid_out = 0;
    return 1;
}

static void dispatch(VkCommandBuffer cb, int pass, const VkWriteDescriptorSet *w, uint32_t nw, const float pc[4],
                     uint32_t gw, uint32_t gh) {
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.pass[pass].pipe);
    rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.pass[pass].layout, 0, nw, w);
    vkCmdPushConstants(cb, S.pass[pass].layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 16, pc);
    vkCmdDispatch(cb, gw, gh, 1);
}

// The three passes over the scene target and the copy back, on the caller's command buffer (no pass is
// open). The scene target rests in GENERAL, as the exec keeps its targets.
static void record(VkExec *ex, const VkExecTarget *t) {
    VkCtx *c = vk_ctx();
    if (!ensure_size(c, t->width, t->height)) return;
    VkImageView scene = vk_exec_target_view(t->img, t->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT,
                                            t->level, t->base_layer, 1, 0);
    if (!scene) return;
    if (!S.logged) {
        S.logged = 1;
        rt_log("smaa: SMAA 1x over the %ux%u scene in the game's FXAA's place (threshold 0.1, 32 search steps)",
               t->width, t->height);
    }
    VkCommandBuffer cb = ex->cb;
    vk_exec_barrier(ex);   // what drew the scene is done, and it back in GENERAL
    if (!S.uploaded) upload_tables(cb);
    if (!S.laid_out) {
        for (int i = 0; i < 3; i++)
            image_barrier(cb, S.img[i], VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                          VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                          VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        S.laid_out = 1;
    }
    // After the one-time table upload and layout transitions above: the steady-state passes and the copy back.
    VkFxTime fx = vk_fx_times_begin(cb, VK_FX_SMAA);
    float pc[4] = {1.0f / (float)t->width, 1.0f / (float)t->height, (float)t->width, (float)t->height};
    uint32_t gw = (t->width + 7) / 8, gh = (t->height + 7) / 8;

    VkDescriptorImageInfo ii[4];
    VkWriteDescriptorSet w[4];
    // 1. Luma edge detection: the scene through the point sampler, as the reference's SamplePoint.
    ii[0] = (VkDescriptorImageInfo){S.point, scene, VK_IMAGE_LAYOUT_GENERAL};
    ii[1] = (VkDescriptorImageInfo){VK_NULL_HANDLE, S.view[0], VK_IMAGE_LAYOUT_GENERAL};
    w[0] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0,
                                  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                  .pImageInfo = &ii[0]};
    w[1] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1,
                                  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                  .pImageInfo = &ii[1]};
    dispatch(cb, PASS_EDGES, w, 2, pc, gw, gh);
    image_barrier(cb, S.img[0], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    // 2. Blending weights: the edges, the area and search textures, all bilinear.
    ii[0] = (VkDescriptorImageInfo){S.linear, S.view[0], VK_IMAGE_LAYOUT_GENERAL};
    ii[1] = (VkDescriptorImageInfo){S.linear, S.area_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    ii[2] = (VkDescriptorImageInfo){S.linear, S.search_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    ii[3] = (VkDescriptorImageInfo){VK_NULL_HANDLE, S.view[1], VK_IMAGE_LAYOUT_GENERAL};
    for (int i = 0; i < 3; i++)
        w[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = (uint32_t)i,
                                      .descriptorCount = 1,
                                      .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii[i]};
    w[3] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3,
                                  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                  .pImageInfo = &ii[3]};
    dispatch(cb, PASS_WEIGHTS, w, 4, pc, gw, gh);
    image_barrier(cb, S.img[1], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    // 3. Neighborhood blending into the scratch image, then back over the scene.
    ii[0] = (VkDescriptorImageInfo){S.linear, scene, VK_IMAGE_LAYOUT_GENERAL};
    ii[1] = (VkDescriptorImageInfo){S.linear, S.view[1], VK_IMAGE_LAYOUT_GENERAL};
    ii[2] = (VkDescriptorImageInfo){VK_NULL_HANDLE, S.view[2], VK_IMAGE_LAYOUT_GENERAL};
    w[0].pImageInfo = &ii[0], w[1].pImageInfo = &ii[1];
    w[2] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2,
                                  .descriptorCount = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                  .pImageInfo = &ii[2]};
    dispatch(cb, PASS_BLEND, w, 3, pc, gw, gh);
    image_barrier(cb, S.img[2], VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
    image_barrier(cb, t->image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                  VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageCopy cp = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                      .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, t->level, t->base_layer, 1},
                      .extent = {t->width, t->height, 1}};
    vkCmdCopyImage(cb, S.img[2], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                   1, &cp);
    image_barrier(cb, t->image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                  VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                  VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT);
    image_barrier(cb, S.img[2], VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                  VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                  VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);   // the blend output rests in GENERAL for the next frame
    vk_fx_times_end(cb, fx);
    ex->recorded += 10;
    vk_exec_draw_new_cb(ex);   // the passes bound pipelines and descriptors of their own
}

void vk_smaa_run(VkExec *ex, const VkExecTarget *scene) {
    vk_exec_pass_end(ex);
    record(ex, scene);
    ex->dirty = VK_EXEC_DIRTY_ALL;
    vk_exec_pass_begin(ex);
}

int vk_smaa_plan(const VkExec *ex, VkExecJob *j) {
    const VkExecTarget *lit;
    int up, fsr;
    if (vk_smaa_mode() != 2 || !vk_smaa_ready() || !vk_dlaa_scene_ended(&lit, &up, &fsr) || up || fsr ||
        !vk_smaa_fits(lit)) {
        S.seen = 0, S.pending = 0;
        return 0;
    }
    const VkExecTarget *c = &ex->color[0];
    if (ex->pass_ncolor != 1 || !c->image || c->image != lit->image) return 0;
    if (ex->depth.image) {   // the bloom composite is the first such draw, the FXAA's pass the second
        if (++S.seen == 2) S.pending = 1, S.target = *lit;
        return 0;
    }
    if (!S.pending) return 0;
    S.pending = 0, S.seen = 0;
    *j = (VkExecJob){.kind = VK_JOB_SMAA, .scene = S.target};
    return 1;
}

void vk_smaa_exec(VkExec *ex, const VkExecJob *j) {
    VkExecTarget t = j->scene;
    const VkTexImage *i = t.tex ? vk_texture_get(t.tex) : NULL;
    if (!i) return;
    t.img = i, t.image = i->image;
    record(ex, &t);
}
