// Far-grass carpet (TOTK_GRASS_FAR: off, carpet, deep; read at each present): the cheapest level of a
// Voxy-style hierarchy for grass. Voxy (Minecraft) keeps the world in a hierarchical voxel octree and
// draws, per region, only the one level whose detail matches its distance. The guest owns its meshes
// here, so no octree of the world is ours to draw; what transfers is the selection principle applied
// to our own layers: the game's real blades near (extended by grass_blade_range), and beyond their
// rings grass_far.comp lays a procedural tuft carpet over green upward ground, cross-faded at the
// band seams. Deep widens the band, as a coarser level drawn for a wider ring. The same principle for
// shadows would be cascades of falling resolution with simplified far casters; the game's shadow map
// is one map the guest fills (shadow_res fixes its size), and a far cascade of our own would need the
// guest's casters re-drawn by us, which is guest-draw territory: documented in the pull request, not
// built here. What this pass is: one full-screen dispatch at the contact shadows' point, after the
// fog and the wet ground, in place when the scene colour has storage usage, else through a work image
// blitted back, as the fog's blend does. Off records nothing.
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
#include "grass_far_spv.h"

static struct {
    int ok;      // -1 not built, 0 failed, 1 ready
    int level;   // the setting as of the last present (vk_grass_far_frame): 0 off, 1 carpet, 2 deep
    float reach; // where the game's blades end, metres: the carpet's fade-in is chained to it
    PFN_vkCmdPushDescriptorSetKHR push;
    VkSampler nearest;
    struct { VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkPipeline pipe; } pass, pass_scene;
    struct Work {
        uint32_t w, h;
        VkImage out;
        VmaAllocation out_mem;
        VkImageView out_view;
    } work;
    uint64_t runs;
} S = {.ok = -1};

void vk_grass_far_frame(void) {
    const char *v = cfg_value("TOTK_GRASS_FAR");
    S.level = !strcmp(v, "carpet") ? 1 : !strcmp(v, "deep") ? 2 : 0;
    // The blade reach the carpet chains to, as resolution.c computes it: grass_blade_range percent of
    // the game's 62.5 m, with "auto" deriving it from the grass map (sqrt on 1.4.3). Read live here so
    // the seam follows the setting; the blade range itself is a restart setting, so in practice this
    // only moves when the ini does. The game's own LOD clamp can cap the real reach below this, which
    // only widens the overlap, never opens a gap.
    int map = cfg_int("TOTK_GRASS_RANGE");
    map = map < 50 ? 50 : map > 400 ? 400 : map;
    const char *b = cfg_value("TOTK_GRASS_BLADE_RANGE");
    char *end = NULL;
    double blade = strcmp(b, "auto") ? strtod(b, &end) : 0;
    if (!strcmp(b, "auto") || end == b || (end && *end) || !(blade > 0)) blade = 10.0 * sqrt((double)map);
    blade = blade < 50 ? 50 : blade > 400 ? 400 : blade;
    S.reach = (float)(62.5 * blade / 100.0);
}

int vk_grass_far_wanted(void) { return S.ok != 0 && S.level > 0; }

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

static int make_pipe(const VkCtx *c, VkDescriptorSetLayout dsl, const uint32_t *spv, size_t spv_size,
                     VkPipelineLayout *layout, VkPipeline *pipe) {
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 96};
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
        rt_log("far grass: off: the device cannot store into or blit the float formats it works in");
        return 0;
    }
    S.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    VkSamplerCreateInfo sn = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    static const VkDescriptorType t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkDescriptorType t_scene[] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
    if (!S.push || vkCreateSampler(c->device, &sn, NULL, &S.nearest) != VK_SUCCESS ||
        !make_pipe(c, S.pass.dsl = make_dsl(c, t, 5), grass_far_spv, sizeof grass_far_spv, &S.pass.layout,
                   &S.pass.pipe) ||
        !make_pipe(c, S.pass_scene.dsl = make_dsl(c, t_scene, 4), grass_far_scene_spv,
                   sizeof grass_far_scene_spv, &S.pass_scene.layout, &S.pass_scene.pipe)) {
        rt_log("far grass: off: its pass could not be set up");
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
// submission, as the fog's do. 0: no memory.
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

void vk_grass_far_exec(VkExec *ex, const VkExecJob *j) {
    if (!S.level || !init()) return;
    const VkExecTarget *scene = &j->scene, *depth = &j->depth, *cls = &j->aux[0];
    if (!scene->img || !depth->img || !cls->img) return;
    uint32_t w = scene->width, h = scene->height;
    int in_place = vk_exec_scene_in_place(scene);
    if (!in_place && !work_for(ex, w, h)) {
        rt_log("far grass: off: no memory for a %ux%u scene", w, h);
        S.ok = 0;
        return;
    }
    VkImageView sv = vk_exec_target_view(scene->img, scene->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT,
                                         0, scene->base_layer, 1, 0);
    VkImageView dv = vk_exec_target_view(depth->img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, 0, depth->base_layer, 1, 0);
    VkImageView cv = vk_exec_target_view(cls->img, cls->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT, 0,
                                         cls->base_layer, 1, 0);
    VkImageView up = j->encl.img ? vk_exec_target_view(j->encl.img, VK_FORMAT_R16_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                                       VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 1, 0)
                                 : VK_NULL_HANDLE;
    if (!sv || !dv || !cv) return;
    VkFxTime fx = vk_fx_times_begin(ex->cb, VK_FX_GRASS_FAR);
    vk_exec_barrier(ex);
    VkCommandBuffer cb = ex->cb;
    float pc[24] = {j->pc[0], j->pc[1], j->pc[2], j->znear, (float)w, (float)h, (float)S.level, up ? 1.0f : 0.0f};
    memcpy(pc + 8, j->water_axes[0], 4 * sizeof(float));    // axis_x and the camera's world x
    memcpy(pc + 12, j->water_axes[1], 4 * sizeof(float));   // axis_z and the camera's world z
    memcpy(pc + 16, j->water_axes[2], 3 * sizeof(float));   // axis_up
    pc[19] = (float)(plat_now_ns() % 3600000000000ull) / 1e9f;   // the sway clock, wrapping hourly
    // The chained band: in across the far blade ring's thinning ground, full where the blades end
    // (S.reach), out before the horizon; deep holds the wider ring.
    pc[20] = 0.45f * S.reach, pc[21] = 1.05f * S.reach;
    pc[22] = S.level == 2 ? 650.0f : 420.0f, pc[23] = S.level == 2 ? 1100.0f : 750.0f;
    if (in_place) {
        VkDescriptorImageInfo ii[4] = {{VK_NULL_HANDLE, sv, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.nearest, dv, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.nearest, cv, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.nearest, up ? up : dv, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet wr[4];
        for (uint32_t i = 0; i < 4; i++)
            wr[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                           .descriptorCount = 1,
                                           .descriptorType = i == 0 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                    : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                           .pImageInfo = &ii[i]};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.pass_scene.pipe);
        rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.pass_scene.layout, 0, 4, wr);
        vkCmdPushConstants(cb, S.pass_scene.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    } else {
        VkDescriptorImageInfo ii[5] = {{S.nearest, sv, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.nearest, dv, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.nearest, cv, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.nearest, up ? up : dv, VK_IMAGE_LAYOUT_GENERAL},
                                       {VK_NULL_HANDLE, S.work.out_view, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet wr[5];
        for (uint32_t i = 0; i < 5; i++)
            wr[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                           .descriptorCount = 1,
                                           .descriptorType = i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                                   : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                           .pImageInfo = &ii[i]};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.pass.pipe);
        rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.pass.layout, 0, 5, wr);
        vkCmdPushConstants(cb, S.pass.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    }
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    mem_barrier(cb);
    if (!in_place) {
        VkImageBlit b = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                         .srcOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}},
                         .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, scene->base_layer, 1},
                         .dstOffsets = {{0, 0, 0}, {(int32_t)w, (int32_t)h, 1}}};
        vkCmdBlitImage(cb, S.work.out, VK_IMAGE_LAYOUT_GENERAL, scene->image, VK_IMAGE_LAYOUT_GENERAL, 1, &b,
                       VK_FILTER_NEAREST);
    }
    vk_texture_storage_written(scene->img);
    vk_fx_times_end(cb, fx);
    ex->recorded += in_place ? 5 : 6;
    if (!S.runs++)
        rt_log("far grass: %s on a %ux%u scene, chained to the blades at %.0f m (in %.0f-%.0f m, out %.0f-%.0f m), %s",
               S.level == 2 ? "deep" : "carpet", w, h, S.reach, pc[20], pc[21], pc[22], pc[23],
               in_place ? "in place" : "through a work image (no storage usage on the scene colour)");
    vk_exec_draw_new_cb(ex);
}

void vk_grass_far_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || S.ok < 0) return;
    struct Work *k = &S.work;
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    if (S.pass.pipe) vkDestroyPipeline(c->device, S.pass.pipe, NULL);
    if (S.pass_scene.pipe) vkDestroyPipeline(c->device, S.pass_scene.pipe, NULL);
    if (S.nearest) vkDestroySampler(c->device, S.nearest, NULL);
    if (S.pass.layout) vkDestroyPipelineLayout(c->device, S.pass.layout, NULL);
    if (S.pass_scene.layout) vkDestroyPipelineLayout(c->device, S.pass_scene.layout, NULL);
    if (S.pass.dsl) vkDestroyDescriptorSetLayout(c->device, S.pass.dsl, NULL);
    if (S.pass_scene.dsl) vkDestroyDescriptorSetLayout(c->device, S.pass_scene.dsl, NULL);
    memset(&S, 0, sizeof S);
    S.ok = -1;
}
