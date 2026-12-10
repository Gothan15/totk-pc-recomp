// Screen-space light shafts (god rays): TOTK_GOD_RAYS (off, light or strong, read at each present). The sun's
// (or the moon's: the game's main light's) shafts, in the manner of the radial-blur shafts of GPU Gems 3, over
// the lit scene. NOT real volumetric raymarching: no froxels, no density is added to the air, and the game's own
// volumetric fog, which the lighting pass already put into the scene colour, is left exactly as it is; this is a
// screen-space glow along the light's direction, a different effect that composes after it.
//
// Where it runs: at the point of the contact shadows (vk_contact.c), which follows the frame for it as for the
// reflections: after the pass that composes the game's lighting into the scene colour, after the contact march,
// the water and the reflections, and before whatever comes next (the sky, the transparents, the bloom, DLSS).
// vk_contact_plan hands over the scene colour, the linear depth and the half-resolution lighting target, with
// the projection and the main light's view-space direction (the composite's uniform block, the same values the
// contact march reads), and vk_contact_exec calls vk_godrays_exec last.
//
// The record, in order:
//   1. vk_exec_barrier: the scene colour and the depth are final at this point, and out of the feedback layout.
//   2. godrays.comp at half the scene's size: each pixel walks 32 steps toward the light's screen position and
//      gathers the mask there — the scene colour above 0.55, kept only where the linear depth is the far plane
//      (open sky), scaled by the lighting target's alpha, the main light's visibility, so a light the game puts
//      in shadow or underground casts nothing. Stored into the half-size shafts image (RGBA16F).
//   3. godrays_blend.comp at the scene's size: the shafts, bilinearly upsampled, added over the scene colour
//      into the full-size work image (RGBA16F).
//   4. The work image blitted back into the game's scene colour, and vk_texture_storage_written said, as the
//      march and the reflections do.
// The game's scene colour is never written in place (it has no storage usage unless contact shadows were on at
// start, and this setting switches while the game runs); the work images only grow, as the reflections' do.
// No temporal history: the radial integral is smooth from frame to frame, so there is nothing to accumulate and
// nothing to ghost. Frames with no usable light (no direction in the block, the light behind the camera, no
// lighting target this frame, night underground where the visibility is 0) record nothing, and with the setting
// off the picture is the game's, untouched: the fallback is the original render.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "godrays_blend_spv.h"
#include "godrays_spv.h"
#include "host.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_fx_times.h"
#include "vk_rec.h"

#define TAPS_CAL 0.35f   // the accumulation's calibration: the weighted mean of the mask, scaled to a shaft

static struct {
    int ok;                      // -1 not built, 0 failed, 1 ready
    int level;                   // the setting as of the last present (vk_godrays_frame): 0 off, 1 light, 2 strong
    int logged;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkSampler nearest, linear;
    struct { VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkPipeline pipe; } acc, blend;
    struct Work {
        uint32_t w, h;           // the scene size the images cover (they only grow)
        VkImage shafts, out;
        VmaAllocation shafts_mem, out_mem;
        VkImageView shafts_view, out_view;
    } work;
    uint64_t runs;
} S = {.ok = -1};

void vk_godrays_frame(void) {
    const char *v = cfg_value("TOTK_GOD_RAYS");
    S.level = !strcmp(v, "light") ? 1 : !strcmp(v, "strong") ? 2 : 0;
}

int vk_godrays_wanted(void) { return S.ok != 0 && S.level > 0; }

static int image2d(uint32_t w, uint32_t h, VkImageUsageFlags usage, VkImage *img, VmaAllocation *mem,
                   VkImageView *view) {
    const VkCtx *c = vk_ctx();
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R16G16B16A16_SFLOAT, .extent = {w, h, 1}, .mipLevels = 1,
                            .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = usage, .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, img, mem, NULL) != VK_SUCCESS) return 0;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = *img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R16G16B16A16_SFLOAT,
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

// Once, at the first frame with the setting on. The work images are filtered, stored into and blitted; a device
// whose formats cannot do that keeps the game's picture.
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
                                 VK_FORMAT_FEATURE_BLIT_DST_BIT;
    if ((rgba.optimalTilingFeatures & work) != work || (r11.optimalTilingFeatures & scene) != scene) {
        rt_log("god rays: off: the device cannot store into, filter or blit the float formats they work in");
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
    static const VkDescriptorType acc_t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkDescriptorType blend_t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    if (!S.push || vkCreateSampler(c->device, &sn, NULL, &S.nearest) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sl, NULL, &S.linear) != VK_SUCCESS ||
        !make_pipe(c, S.acc.dsl = make_dsl(c, acc_t, 4), 32, godrays_spv, sizeof godrays_spv, &S.acc.layout,
                   &S.acc.pipe) ||
        !make_pipe(c, S.blend.dsl = make_dsl(c, blend_t, 3), 20, godrays_blend_spv, sizeof godrays_blend_spv,
                   &S.blend.layout, &S.blend.pipe)) {
        rt_log("god rays: off: their passes could not be set up");
        return 0;
    }
    return S.ok = 1;
}

static void work_free(void *arg) {
    struct Work *k = arg;
    const VkCtx *c = vk_ctx();
    if (k->shafts_view) vkDestroyImageView(c->device, k->shafts_view, NULL);
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->shafts) vmaDestroyImage(c->vma, k->shafts, k->shafts_mem);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    free(k);
}

// S.work large enough for a w x h scene, in GENERAL: as it is, or new images that cover both sizes. The ones
// they replace were read by the frames before this one, so they go when the GPU has finished this submission,
// as the reflections' do. 0: no memory.
static int work_for(VkExec *ex, uint32_t w, uint32_t h) {
    struct Work *k = &S.work;
    if (k->out && k->w >= w && k->h >= h) return 1;
    struct Work n = {.w = k->w > w ? k->w : w, .h = k->h > h ? k->h : h};
    struct Work *old = malloc(sizeof *old);
    VkImageUsageFlags xfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!old ||
        !image2d((n.w + 1) / 2, (n.h + 1) / 2, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, &n.shafts,
                 &n.shafts_mem, &n.shafts_view) ||
        !image2d(n.w, n.h, VK_IMAGE_USAGE_STORAGE_BIT | xfer, &n.out, &n.out_mem, &n.out_view)) {
        if (old) *old = n, work_free(old);
        return 0;
    }
    *old = *k, *k = n;
    if (old->out) vk_completion_add(ex->fence, work_free, old);
    else free(old);
    VkImageMemoryBarrier2 ib[2];
    VkImage im[2] = {k->shafts, k->out};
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

void vk_godrays_exec(VkExec *ex, const VkExecJob *j) {
    if (!S.level || !init()) return;
    const VkExecTarget *scene = &j->scene, *depth = &j->depth, *sun = &j->sun;
    if (!scene->img || !depth->img || !sun->img) return;   // no lighting target this frame: no visibility, no shafts
    float lx = j->pc[4], ly = j->pc[5], lz = j->pc[6];
    if ((lx == 0.0f && ly == 0.0f && lz == 0.0f) || lz >= -0.02f) return;   // no light known, or it is behind the camera
    float inv = -lz;
    float sun_u = 0.5f + 0.5f * lx * j->pc[0] / inv, sun_v = 0.5f - 0.5f * ly * j->pc[1] / inv;
    if (sun_u < -2.0f || sun_u > 3.0f || sun_v < -2.0f || sun_v > 3.0f) return;   // far off-axis: nothing to gather
    float fade = inv / 0.25f;
    if (fade > 1.0f) fade = 1.0f;
    uint32_t w = scene->width, h = scene->height;
    if (!work_for(ex, w, h)) {
        rt_log("god rays: off: no memory for a %ux%u scene", w, h);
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
    if (!sv || !dv || !uv) return;
    VkFxTime fx = vk_fx_times_begin(ex->cb, VK_FX_GODRAYS);
    // A full barrier that also takes the G-buffer's images out of the feedback layout (vk_contact_exec says why).
    vk_exec_barrier(ex);
    VkCommandBuffer cb = ex->cb;
    uint32_t hw = (w + 1) / 2, hh = (h + 1) / 2;
    // 1. the accumulation, at half the scene's size
    VkDescriptorImageInfo ai[4] = {{S.linear, sv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.linear, uv, VK_IMAGE_LAYOUT_GENERAL},
                                   {VK_NULL_HANDLE, k->shafts_view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet aw[4];
    for (uint32_t i = 0; i < 4; i++)
        aw[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1,
                                       .descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                               : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                       .pImageInfo = &ai[i]};
    float apc[8] = {sun_u, sun_v, fade, TAPS_CAL, (float)w, (float)h, (float)hw, (float)hh};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.acc.pipe);
    rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.acc.layout, 0, 4, aw);
    vkCmdPushConstants(cb, S.acc.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof apc, apc);
    vkCmdDispatch(cb, (hw + 7) / 8, (hh + 7) / 8, 1);
    mem_barrier(cb);
    // 2. the blend, at the scene's size, into the work image
    VkDescriptorImageInfo bi[3] = {{S.nearest, sv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.linear, k->shafts_view, VK_IMAGE_LAYOUT_GENERAL},
                                   {VK_NULL_HANDLE, k->out_view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet bw[3];
    for (uint32_t i = 0; i < 3; i++)
        bw[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1,
                                       .descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                               : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                       .pImageInfo = &bi[i]};
    float bpc[5] = {(float)w, (float)h, (float)((k->w + 1) / 2), (float)((k->h + 1) / 2),
                    S.level == 2 ? 1.2f : 0.6f};   // the shafts image's size, for the blend's uv mapping
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.blend.pipe);
    rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.blend.layout, 0, 3, bw);
    vkCmdPushConstants(cb, S.blend.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof bpc, bpc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    mem_barrier(cb);
    // 3. the picture back into the game's scene colour
    VkImageBlit b = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                     .srcOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, scene->base_layer, 1},
                     .dstOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}}};
    vkCmdBlitImage(cb, k->out, VK_IMAGE_LAYOUT_GENERAL, scene->image, VK_IMAGE_LAYOUT_GENERAL, 1, &b, VK_FILTER_NEAREST);
    vk_texture_storage_written(scene->img);   // as the march does: a fence write-back snapshot made before is stale
    vk_fx_times_end(cb, fx);
    ex->recorded += 8;
    if (!S.runs++)
        rt_log("god rays: shafts on a %ux%u scene, the light toward %.3f %.3f %.3f (view space), level %s", w, h, lx, ly,
               lz, S.level == 2 ? "strong" : "light");
    vk_exec_draw_new_cb(ex);   // the game's bound compute pipeline and descriptors were replaced: bind them again
}

void vk_godrays_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || S.ok < 0) return;
    struct Work *k = &S.work;
    if (k->shafts_view) vkDestroyImageView(c->device, k->shafts_view, NULL);
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->shafts) vmaDestroyImage(c->vma, k->shafts, k->shafts_mem);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    if (S.acc.pipe) vkDestroyPipeline(c->device, S.acc.pipe, NULL);
    if (S.blend.pipe) vkDestroyPipeline(c->device, S.blend.pipe, NULL);
    if (S.nearest) vkDestroySampler(c->device, S.nearest, NULL);
    if (S.linear) vkDestroySampler(c->device, S.linear, NULL);
    if (S.acc.layout) vkDestroyPipelineLayout(c->device, S.acc.layout, NULL);
    if (S.blend.layout) vkDestroyPipelineLayout(c->device, S.blend.layout, NULL);
    if (S.acc.dsl) vkDestroyDescriptorSetLayout(c->device, S.acc.dsl, NULL);
    if (S.blend.dsl) vkDestroyDescriptorSetLayout(c->device, S.blend.dsl, NULL);
    memset(&S, 0, sizeof S);
    S.ok = -1;
}
