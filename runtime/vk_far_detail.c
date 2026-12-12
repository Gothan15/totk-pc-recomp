// Far detail (TOTK_FAR_DETAIL: off, soft, strong; read at each present): contrast, saturation, cavity
// and macro relief for the distance band, composed after the fog and the far-grass carpet so it
// restores what the haze and the coarse far LOD wash out (far_detail.comp says how, and what it cannot
// do: the guest owns the far geometry, so no impostors and no silhouettes it culled). It always goes
// through a work image blitted back, never in place: the ring taps read neighbouring scene pixels, and
// an in-place storage image would race its own writes. Off records nothing.
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_fx_times.h"
#include "vk_rec.h"
#include "far_detail_spv.h"

static struct {
    int ok;      // -1 not built, 0 failed, 1 ready
    int level;   // the setting as of the last present (vk_far_detail_frame): 0 off, 1 soft, 2 strong
    PFN_vkCmdPushDescriptorSetKHR push;
    VkSampler nearest;
    struct { VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkPipeline pipe; } pass;
    struct Work {
        uint32_t w, h;
        VkImage out;
        VmaAllocation out_mem;
        VkImageView out_view;
    } work;
    uint64_t runs;
} S = {.ok = -1};

void vk_far_detail_frame(void) {
    const char *v = cfg_value("TOTK_FAR_DETAIL");
    S.level = !strcmp(v, "soft") ? 1 : !strcmp(v, "strong") ? 2 : 0;
}

int vk_far_detail_wanted(void) { return S.ok != 0 && S.level > 0; }

static void mem_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &di);
}

static int init(void) {
    if (S.ok >= 0) return S.ok;
    S.ok = 0;
    const VkCtx *c = vk_ctx();
    VkFormatProperties rgba, r11;
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_R16G16B16A16_SFLOAT, &rgba);
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_B10G11R11_UFLOAT_PACK32, &r11);
    VkFormatFeatureFlags work = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT;
    VkFormatFeatureFlags scene = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    if ((rgba.optimalTilingFeatures & work) != work || (r11.optimalTilingFeatures & scene) != scene) {
        rt_log("far detail: off: the device cannot store into or blit the float formats it works in");
        return 0;
    }
    S.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    VkSamplerCreateInfo sn = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    static const VkDescriptorType types[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    VkDescriptorSetLayoutBinding b[6];
    for (uint32_t i = 0; i < 6; i++)
        b[i] = (VkDescriptorSetLayoutBinding){.binding = i, .descriptorType = types[i], .descriptorCount = 1,
                                              .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 6, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &S.pass.dsl, .pushConstantRangeCount = 1,
                                     .pPushConstantRanges = &pr};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
                                   .codeSize = sizeof far_detail_spv, .pCode = far_detail_spv};
    VkShaderModule m = VK_NULL_HANDLE;
    VkResult r = VK_ERROR_INITIALIZATION_FAILED;
    if (S.push && vkCreateSampler(c->device, &sn, NULL, &S.nearest) == VK_SUCCESS &&
        vkCreateDescriptorSetLayout(c->device, &dci, NULL, &S.pass.dsl) == VK_SUCCESS &&
        vkCreatePipelineLayout(c->device, &li, NULL, &S.pass.layout) == VK_SUCCESS &&
        vkCreateShaderModule(c->device, &mi, NULL, &m) == VK_SUCCESS) {
        VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                          .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                    .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m,
                                                    .pName = "main"},
                                          .layout = S.pass.layout};
        r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &S.pass.pipe);
    }
    if (m) vkDestroyShaderModule(c->device, m, NULL);
    if (r != VK_SUCCESS) {
        rt_log("far detail: off: its pass could not be set up");
        return 0;
    }
    return S.ok = 1;
}

static void work_free(void *arg) {
    struct Work *k = arg;
    const VkCtx *c = vk_ctx();
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    free(k);
}

// S.work large enough for a w x h scene, in GENERAL; replaced images go when the GPU finishes this
// submission, as the far grass's do. 0: no memory.
static int work_for(VkExec *ex, uint32_t w, uint32_t h) {
    struct Work *k = &S.work;
    if (k->out && k->w >= w && k->h >= h) return 1;
    struct Work n = {.w = k->w > w ? k->w : w, .h = k->h > h ? k->h : h};
    struct Work *old = malloc(sizeof *old);
    const VkCtx *c = vk_ctx();
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R16G16B16A16_SFLOAT, .extent = {n.w, n.h, 1}, .mipLevels = 1,
                            .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (!old || vmaCreateImage(c->vma, &ii, &ai, &n.out, &n.out_mem, NULL) != VK_SUCCESS ||
        (vi.image = n.out, vkCreateImageView(c->device, &vi, NULL, &n.out_view) != VK_SUCCESS)) {
        if (old) *old = n, work_free(old);
        return 0;
    }
    *old = *k, *k = n;
    if (old->out) vk_completion_add(ex->fence, work_free, old);
    else free(old);
    VkImageMemoryBarrier2 ib = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = k->out,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                           .pImageMemoryBarriers = &ib};
    vkCmdPipelineBarrier2(ex->cb, &di);
    ex->recorded++;
    return 1;
}

void vk_far_detail_exec(VkExec *ex, const VkExecJob *j) {
    if (!S.level || !init()) return;
    const VkExecTarget *scene = &j->scene, *depth = &j->depth, *cls = &j->aux[0];
    if (!scene->img || !depth->img || !cls->img) return;
    uint32_t w = scene->width, h = scene->height;
    if (!work_for(ex, w, h)) {
        rt_log("far detail: off: no memory for a %ux%u scene", w, h);
        S.ok = 0;
        return;
    }
    VkImageView sv = vk_exec_target_view(scene->img, scene->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT,
                                         0, scene->base_layer, 1, 0);
    VkImageView dv = vk_exec_target_view(depth->img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, 0, depth->base_layer, 1, 0);
    VkImageView cv = vk_exec_target_view(cls->img, cls->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                         cls->base_layer, 1, 0);
    VkImageView sun = j->sun.img ? vk_exec_target_view(j->sun.img, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                                       VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0)
                                 : VK_NULL_HANDLE;
    VkImageView up = j->encl.img ? vk_exec_target_view(j->encl.img, VK_FORMAT_R16_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                                       VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 1, 0)
                                 : VK_NULL_HANDLE;
    if (!sv || !dv || !cv) return;
    VkFxTime fx = vk_fx_times_begin(ex->cb, VK_FX_FAR_DETAIL);
    vk_exec_barrier(ex);
    VkCommandBuffer cb = ex->cb;
    // The sun toward (view space) rides in the job's push constants, as the far shadows read it; world
    // up in view space is the inverse-view Y row the water axes carry.
    float pc[16] = {j->pc[0], j->pc[1], j->pc[2], j->znear,
                    (float)w, (float)h, (float)S.level, up ? 1.0f : 0.0f,
                    j->pc[4], j->pc[5], j->pc[6], sun ? 1.0f : 0.0f,
                    j->water_axes[2][0], j->water_axes[2][1], j->water_axes[2][2], j->fx_fade};
    VkDescriptorImageInfo ii[6] = {{S.nearest, sv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, cv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, sun ? sun : dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, up ? up : dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {VK_NULL_HANDLE, S.work.out_view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet wr[6];
    for (uint32_t i = 0; i < 6; i++)
        wr[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1,
                                       .descriptorType = i < 5 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                               : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                       .pImageInfo = &ii[i]};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.pass.pipe);
    rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.pass.layout, 0, 6, wr);
    vkCmdPushConstants(cb, S.pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    mem_barrier(cb);
    VkImageBlit b = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .srcOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, scene->base_layer, 1},
                     .dstOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}}};
    vkCmdBlitImage(cb, S.work.out, VK_IMAGE_LAYOUT_GENERAL, scene->image, VK_IMAGE_LAYOUT_GENERAL, 1, &b,
                   VK_FILTER_NEAREST);
    vk_texture_storage_written(scene->img);
    vk_fx_times_end(cb, fx);
    ex->recorded += 6;
    if (!S.runs++)
        rt_log("far detail: %s on a %ux%u scene, contrast and relief past the near field", S.level == 2 ? "strong" : "soft",
               w, h);
    vk_exec_draw_new_cb(ex);
}

void vk_far_detail_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || S.ok < 0) return;
    struct Work *k = &S.work;
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    if (S.pass.pipe) vkDestroyPipeline(c->device, S.pass.pipe, NULL);
    if (S.pass.layout) vkDestroyPipelineLayout(c->device, S.pass.layout, NULL);
    if (S.pass.dsl) vkDestroyDescriptorSetLayout(c->device, S.pass.dsl, NULL);
    if (S.nearest) vkDestroySampler(c->device, S.nearest, NULL);
    memset(&S, 0, sizeof S);
    S.ok = -1;
}
