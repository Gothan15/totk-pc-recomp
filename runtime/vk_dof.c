// Depth of field with bokeh (TOTK_DOF off, game or photo, TOTK_DOF_FOCUS_MODE auto or manual,
// TOTK_DOF_FOCUS metres, TOTK_DOF_STRENGTH, TOTK_DOF_SHAPE circle or hexagon, TOTK_DOF_FOREGROUND
// and TOTK_DOF_BACKGROUND percents, all read at each present and live): a thin-lens blur over the
// composed scene colour at the contact shadows' point. "game", the default, stands in only where
// the game itself blurs (menu_cursor.c menu_dof_vanilla: dialogue, the Purah Pad camera, a
// cutscene), with centre autofocus, as the game frames its subject there; normal play is never
// blurred. "photo" forces it in play. The vanilla pass itself is not identified or suppressed:
// no pass or constant this port reads names it, so in a vanilla moment both blurs compose and
// the game mode therefore runs at a gentler aperture. State changes go to the log for calibration.
// (vk_contact.c), last of the host effects, before the sky, the transparents and the bloom, so the HUD and
// frame generation's HUD-less picture stay clean and the generated frames carry the real frame's blur.
//
// dof_down.comp halves the scene with the signed circle of confusion in alpha (nearest depth of each 2x2, so
// a foreground silhouette keeps its own CoC); dof_gather.comp collects it at full resolution over a disc or
// hexagon of each pixel's CoC, foreground and background apart, guided by the full-resolution depth. A tap
// counts only as far as its own CoC reaches, which is what keeps Link's edge free of background halo.
//
// Focus: manual takes TOTK_DOF_FOCUS; auto reads the centre of the linear depth back through a small staging
// ring (16x16 texels, median, smoothed), a few frames behind and never waiting on the GPU. The bokeh shape
// is procedural (circle, hexagon); a player-supplied shape texture replaces shape_w() in dof_gather.comp,
// which is the one place that knows the shape. With the setting off the picture is the game's, untouched.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "dof_down_spv.h"
#include "dof_gather_spv.h"
#include "host.h"
#include "input.h"   // menu_dof_vanilla: where the game itself blurs
#include "vk.h"
#include "vk_exec.h"
#include "vk_fx_times.h"
#include "vk_rec.h"

#define AF_SLOTS 4
#define AF_N 16   // the autofocus reads the centre AF_N x AF_N texels of the linear depth

static struct {
    int ok;                 // -1 not built, 0 failed, 1 ready
    int mode;               // 0 off, 1 game (only where the game blurs), 2 photo (forced in play)
    int focus_manual;       // photo focus: 0 centre autofocus, 1 TOTK_DOF_FOCUS metres
    int vanilla;            // menu_dof_vanilla at the last exec, for the transition log
    float focus_m, strength, fg, bg, anamorph, highlight;
    int shape;              // 0 circle, 1 hexagon
    float af_focus;         // the autofocus distance as smoothed, metres; 0: none read yet
    int af_next;            // the staging slot the next copy writes
    PFN_vkCmdPushDescriptorSetKHR push;
    VkSampler nearest, linear;
    struct { VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkPipeline pipe; } down, gather, gather_scene;
    struct Work {
        uint32_t w, h;
        VkImage half, out;
        VmaAllocation half_mem, out_mem;
        VkImageView half_view, out_view;
    } work;
    VkBuffer af_buf[AF_SLOTS];
    VmaAllocation af_mem[AF_SLOTS];
    float *af_mapped[AF_SLOTS];
    int af_filled[AF_SLOTS];
    float af_far[AF_SLOTS], af_near[AF_SLOTS];   // the planes the copy in each slot was taken with
    uint64_t runs;
} S = {.ok = -1, .focus_m = 8.0f, .strength = 1.0f, .fg = 1.0f, .bg = 1.0f};

void vk_dof_frame(void) {
    const char *v = cfg_value("TOTK_DOF");
    // auto/manual are the old spellings of photo, from before the game mode existed
    S.mode = !strcmp(v, "game") ? 1 : !strcmp(v, "photo") || !strcmp(v, "auto") || !strcmp(v, "manual") ? 2 : 0;
    S.focus_manual = !strcmp(v, "manual") || !strcmp(cfg_value("TOTK_DOF_FOCUS_MODE"), "manual");
    double f = cfg_double("TOTK_DOF_FOCUS");
    S.focus_m = (float)(f < 0.5 ? 0.5 : f > 200 ? 200 : f);
    double s = cfg_double("TOTK_DOF_STRENGTH");
    S.strength = (float)(s < 0 ? 0 : s > 300 ? 300 : s) * 0.01f;
    double fg = cfg_double("TOTK_DOF_FOREGROUND"), bg = cfg_double("TOTK_DOF_BACKGROUND");
    S.fg = (float)(fg < 0 ? 0 : fg > 300 ? 300 : fg) * 0.01f;
    S.bg = (float)(bg < 0 ? 0 : bg > 300 ? 300 : bg) * 0.01f;
    S.shape = !strcmp(cfg_value("TOTK_DOF_SHAPE"), "hexagon") ? 1 : 0;
    double an = cfg_double("TOTK_DOF_ANAMORPH"), hi = cfg_double("TOTK_DOF_HIGHLIGHT");
    S.anamorph = (float)(an < 50 ? 50 : an > 200 ? 200 : an) * 0.01f;
    S.highlight = (float)(hi < 0 ? 0 : hi > 300 ? 300 : hi) * 0.01f;
}

int vk_dof_wanted(void) {
    if (S.ok == 0 || !S.mode || S.strength <= 0.0f || (S.fg <= 0.0f && S.bg <= 0.0f)) return 0;
    return S.mode == 2 || menu_dof_vanilla() != 0;   // game mode: only in a vanilla moment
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
        rt_log("depth of field: off: the device cannot store into, filter or blit the float formats it works in");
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
    static const VkDescriptorType down_t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                              VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                              VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkDescriptorType gather_t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkDescriptorType gather_scene_t[] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                                      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                                      VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
    if (!S.push || vkCreateSampler(c->device, &sn, NULL, &S.nearest) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sl, NULL, &S.linear) != VK_SUCCESS ||
        !make_pipe(c, S.down.dsl = make_dsl(c, down_t, 3), 48, dof_down_spv, sizeof dof_down_spv, &S.down.layout,
                   &S.down.pipe) ||
        !make_pipe(c, S.gather.dsl = make_dsl(c, gather_t, 4), 64, dof_gather_spv, sizeof dof_gather_spv,
                   &S.gather.layout, &S.gather.pipe) ||
        !make_pipe(c, S.gather_scene.dsl = make_dsl(c, gather_scene_t, 3), 64, dof_gather_scene_spv,
                   sizeof dof_gather_scene_spv, &S.gather_scene.layout, &S.gather_scene.pipe)) {
        rt_log("depth of field: off: its passes could not be set up");
        return 0;
    }
    // The autofocus staging ring: host-visible, mapped for good, written by a centre copy each frame and read
    // AF_SLOTS frames later, by when the submission that wrote it is long done.
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = AF_N * AF_N * 4,
                             .usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                                           VMA_ALLOCATION_CREATE_MAPPED_BIT,
                                  .requiredFlags = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                                   VK_MEMORY_PROPERTY_HOST_COHERENT_BIT};
    for (int i = 0; i < AF_SLOTS; i++) {
        VmaAllocationInfo info;
        if (vmaCreateBuffer(c->vma, &bi, &ai, &S.af_buf[i], &S.af_mem[i], &info) != VK_SUCCESS) {
            rt_log("depth of field: off: no staging memory for the autofocus");
            return 0;
        }
        S.af_mapped[i] = info.pMappedData;
    }
    return S.ok = 1;
}

static void work_free(void *arg) {
    struct Work *k = arg;
    const VkCtx *c = vk_ctx();
    if (k->half_view) vkDestroyImageView(c->device, k->half_view, NULL);
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->half) vmaDestroyImage(c->vma, k->half, k->half_mem);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    free(k);
}

static int work_for(VkExec *ex, uint32_t w, uint32_t h) {
    struct Work *k = &S.work;
    if (k->out && k->w >= w && k->h >= h) return 1;
    struct Work n = {.w = k->w > w ? k->w : w, .h = k->h > h ? k->h : h};
    struct Work *old = malloc(sizeof *old);
    VkImageUsageFlags xfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!old ||
        !image2d((n.w + 1) / 2, (n.h + 1) / 2, VK_FORMAT_R16G16B16A16_SFLOAT,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT, &n.half, &n.half_mem, &n.half_view) ||
        !image2d(n.w, n.h, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | xfer, &n.out, &n.out_mem,
                 &n.out_view)) {
        if (old) *old = n, work_free(old);
        return 0;
    }
    *old = *k, *k = n;
    if (old->out) vk_completion_add(ex->fence, work_free, old);
    else free(old);
    VkImageMemoryBarrier2 ib[2];
    VkImage im[2] = {k->half, k->out};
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

// The autofocus distance from the oldest staging slot: the median centre depth in metres, smoothed toward
// the running value so the focus plane glides instead of hunting. Sky at the centre holds the last focus.
static float autofocus_read(void) {
    int slot = S.af_next;   // the slot about to be overwritten holds the oldest copy
    if (!S.af_filled[slot]) return S.af_focus;
    float v[AF_N * AF_N];
    int n = 0;
    for (int i = 0; i < AF_N * AF_N; i++) {
        float d = S.af_mapped[slot][i];
        if (isfinite(d) && d > 0.0f && d < 0.999f) v[n++] = d;
    }
    if (n < AF_N * AF_N / 4) return S.af_focus;   // mostly sky or nothing: keep the last focus
    for (int i = 1; i < n; i++) {                // insertion sort, 256 values at most
        float x = v[i];
        int k = i - 1;
        while (k >= 0 && v[k] > x) v[k + 1] = v[k], k--;
        v[k + 1] = x;
    }
    float z = S.af_near[slot] + v[n / 2] * (S.af_far[slot] - S.af_near[slot]);
    if (!(z > 0.1f) || !isfinite(z)) return S.af_focus;
    if (S.af_focus <= 0.0f) S.af_focus = z;
    else S.af_focus += (z - S.af_focus) * 0.08f;
    return S.af_focus;
}

void vk_dof_exec(VkExec *ex, const VkExecJob *j) {
    if (!S.mode || S.strength <= 0.0f) return;
    int vanilla = S.mode == 1 ? menu_dof_vanilla() : 0;
    if (S.mode == 1 && vanilla != S.vanilla) {
        static const char *const names[] = {"play (sharp)", "dialogue", "Purah camera", "cutscene"};
        rt_log("depth of field: game mode: %s", names[vanilla & 3]);
        S.vanilla = vanilla;
    }
    if (S.mode == 1 && !vanilla) return;   // normal play: the picture is the game's, sharp
    if (!init()) return;
    const VkExecTarget *scene = &j->scene, *depth = &j->depth;
    if (!scene->img || !depth->img) return;
    uint32_t w = scene->width, h = scene->height;
    if (!work_for(ex, w, h)) {
        rt_log("depth of field: off: no memory for a %ux%u scene", w, h);
        S.ok = 0;
        return;
    }
    const struct Work *k = &S.work;
    VkImageView sv = vk_exec_target_view(scene->img, scene->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT,
                                         0, scene->base_layer, 1, 0);
    VkImageView dv = vk_exec_target_view(depth->img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, 0, depth->base_layer, 1, 0);
    int in_place = vk_exec_scene_in_place(scene);
    VkImageView ov = in_place ? sv : k->out_view;
    if (!sv || !dv || !ov) return;
    float far_m = j->pc[2], near_m = j->znear > 0.0f ? j->znear : 0.1f;
    float focus = S.mode == 2 && S.focus_manual ? S.focus_m : autofocus_read();
    if (focus <= 0.0f) focus = S.focus_m;   // auto before its first read: the manual distance stands in
    // Aperture scale: half-res pixels of CoC per dioptre. At strength 1 a background at infinity behind an
    // 8 m focus blurs about 6 half-res px (12 full-res), a portrait look without washing the scene out.
    // In a vanilla moment the game's own blur composes with ours, so game mode opens gentler.
    float aperture = 48.0f * S.strength * (S.mode == 1 ? 0.6f : 1.0f) * (float)h / 1080.0f;
    float max_coc = 18.0f * (float)h / 1080.0f;
    VkFxTime fx = vk_fx_times_begin(ex->cb, VK_FX_DOF);
    vk_exec_barrier(ex);
    VkCommandBuffer cb = ex->cb;
    uint32_t hw = (w + 1) / 2, hh = (h + 1) / 2;
    // 0. autofocus: the centre of the linear depth into the next staging slot
    if (!(S.mode == 2 && S.focus_manual) && w >= AF_N && h >= AF_N) {
        VkBufferImageCopy cp = {.bufferOffset = 0, .bufferRowLength = 0, .bufferImageHeight = 0,
                                .imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, depth->base_layer, 1},
                                .imageOffset = {(int32_t)(w / 2 - AF_N / 2), (int32_t)(h / 2 - AF_N / 2), 0},
                                .imageExtent = {AF_N, AF_N, 1}};
        vkCmdCopyImageToBuffer(cb, depth->image, VK_IMAGE_LAYOUT_GENERAL, S.af_buf[S.af_next], 1, &cp);
        S.af_far[S.af_next] = far_m, S.af_near[S.af_next] = near_m;
        S.af_filled[S.af_next] = 1;
        S.af_next = (S.af_next + 1) % AF_SLOTS;
        mem_barrier(cb);
    }
    // 1. the half-resolution colour and signed CoC
    VkDescriptorImageInfo di[3] = {{S.nearest, sv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {VK_NULL_HANDLE, k->half_view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet dw[3];
    for (uint32_t i = 0; i < 3; i++)
        dw[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1,
                                       .descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                               : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                       .pImageInfo = &di[i]};
    float pc[16] = {(float)w, (float)h, (float)hw, (float)hh,
                    far_m, near_m, focus, aperture,
                    S.fg, S.bg, max_coc, (float)S.shape,
                    j->fx_fade, S.anamorph > 0.0f ? S.anamorph : 1.0f, S.highlight, 0};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.down.pipe);
    rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.down.layout, 0, 3, dw);
    vkCmdPushConstants(cb, S.down.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, 48, pc);
    vkCmdDispatch(cb, (hw + 7) / 8, (hh + 7) / 8, 1);
    mem_barrier(cb);
    // 2. the gather, in place or through the work image
    if (in_place) {
        VkDescriptorImageInfo gi[3] = {{VK_NULL_HANDLE, ov, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.linear, k->half_view, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.nearest, dv, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet gw[3];
        for (uint32_t i = 0; i < 3; i++)
            gw[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                           .descriptorCount = 1,
                                           .descriptorType = i < 1 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                   : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                           .pImageInfo = &gi[i]};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.gather_scene.pipe);
        rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.gather_scene.layout, 0, 3, gw);
    } else {
        VkDescriptorImageInfo gi[4] = {{S.nearest, sv, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.linear, k->half_view, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.nearest, dv, VK_IMAGE_LAYOUT_GENERAL},
                                       {VK_NULL_HANDLE, ov, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet gw[4];
        for (uint32_t i = 0; i < 4; i++)
            gw[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                           .descriptorCount = 1,
                                           .descriptorType = i < 3 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                                   : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                           .pImageInfo = &gi[i]};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.gather.pipe);
        rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.gather.layout, 0, 4, gw);
    }
    vkCmdPushConstants(cb, in_place ? S.gather_scene.layout : S.gather.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                       sizeof pc, pc);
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
    ex->recorded += in_place ? 7 : 8;
    if (!S.runs++)
        rt_log("depth of field: %s, %s focus %.1f m on a %ux%u scene, shape %s, %s",
               S.mode == 1 ? "game mode" : "photo", S.mode == 2 && S.focus_manual ? "manual" : "auto",
               focus, w, h, S.shape ? "hexagon" : "circle",
               in_place ? "gathered in place" : "through a work image (no storage usage on the scene colour)");
    vk_exec_draw_new_cb(ex);
}

void vk_dof_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || S.ok < 0) return;
    struct Work *k = &S.work;
    if (k->half_view) vkDestroyImageView(c->device, k->half_view, NULL);
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->half) vmaDestroyImage(c->vma, k->half, k->half_mem);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    for (int i = 0; i < AF_SLOTS; i++)
        if (S.af_buf[i]) vmaDestroyBuffer(c->vma, S.af_buf[i], S.af_mem[i]);
    if (S.down.pipe) vkDestroyPipeline(c->device, S.down.pipe, NULL);
    if (S.gather.pipe) vkDestroyPipeline(c->device, S.gather.pipe, NULL);
    if (S.gather_scene.pipe) vkDestroyPipeline(c->device, S.gather_scene.pipe, NULL);
    if (S.nearest) vkDestroySampler(c->device, S.nearest, NULL);
    if (S.linear) vkDestroySampler(c->device, S.linear, NULL);
    if (S.down.layout) vkDestroyPipelineLayout(c->device, S.down.layout, NULL);
    if (S.gather.layout) vkDestroyPipelineLayout(c->device, S.gather.layout, NULL);
    if (S.gather_scene.layout) vkDestroyPipelineLayout(c->device, S.gather_scene.layout, NULL);
    if (S.down.dsl) vkDestroyDescriptorSetLayout(c->device, S.down.dsl, NULL);
    if (S.gather.dsl) vkDestroyDescriptorSetLayout(c->device, S.gather.dsl, NULL);
    if (S.gather_scene.dsl) vkDestroyDescriptorSetLayout(c->device, S.gather_scene.dsl, NULL);
    memset(&S, 0, sizeof S);
    S.ok = -1;
    S.focus_m = 8.0f, S.strength = S.fg = S.bg = S.anamorph = S.highlight = 1.0f;
}
