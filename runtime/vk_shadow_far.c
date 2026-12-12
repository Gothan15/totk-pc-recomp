// Far shadows, the cheap level (TOTK_SHADOW_FAR: off, soft, strong; read at each present): screen-space
// sun occlusion marched on the linear depth at half resolution (shadow_far.comp), blended over the
// composed scene before the fog, so distant shadow washes into haze instead of staying black. The
// alternative, stretching the game's cascades with shadow_range, makes the guest re-draw every caster
// into a bigger map and the drawn frames feel it; this pass draws nothing and costs a half-resolution
// march plus a blend. It only darkens where the game's sun visibility says sunlit and fades in across
// the band where the far cascade turns coarse (scaled by shadow_range, so the two never double), which
// makes it an extension of the vanilla shadow, not a replacement. Casters off screen cast nothing here.
//
// The same file holds phase 1 of the own-shadow-map plan (docs in the pull request): the caster census
// behind shadow_census = 1 in totk.ini ([diagnostics], or TOTK_SHADOW_CENSUS=1 in the environment, which
// overrides the file), log only, no cost in normal play. It counts the guest's depth-only shadow
// passes per cascade -- draws, instances, estimated triangles, program families, and which uniform
// blocks change between cascades for the same family (the cascade-matrix candidates a re-draw would
// patch). If the families are few and a slot isolates, re-drawing casters into our own far cascades is
// viable; if they are hundreds or nothing isolates, the screen-space level above stays the product.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "nvn_api.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_clima.h"
#include "vk_exec.h"
#include "vk_fx_times.h"
#include "vk_rec.h"
#include "shadow_far_spv.h"
#include "shadow_far_blend_spv.h"

static struct {
    int ok;      // -1 not built, 0 failed, 1 ready
    int level;   // the setting as of the last present (vk_shadow_far_frame): 0 off, 1 soft, 2 strong
    float range; // shadow_range as a factor: the fade band follows the vanilla cascades' reach
    PFN_vkCmdPushDescriptorSetKHR push;
    VkSampler nearest, linear;
    struct Pipe { VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkPipeline pipe; } march, blend, blend_scene;
    struct Work {
        uint32_t w, h;
        VkImage out;
        VmaAllocation out_mem;
        VkImageView out_view;
    } occ, work;
    uint64_t runs;
} S = {.ok = -1};

static void census_resolve(void);   // below, with the census; the first present logs whether it is on

void vk_shadow_far_frame(void) {
    census_resolve();
    const char *v = cfg_value("TOTK_SHADOW_FAR");
    S.level = !strcmp(v, "soft") ? 1 : !strcmp(v, "strong") ? 2 : 0;
    int pct = cfg_int("TOTK_SHADOW_RANGE");
    S.range = (pct < 50 ? 50 : pct > 400 ? 400 : pct) / 100.0f;
}

int vk_shadow_far_wanted(void) { return S.ok != 0 && S.level > 0; }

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
                     uint32_t pc_bytes, VkPipelineLayout *layout, VkPipeline *pipe) {
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, pc_bytes};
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

static VkSampler make_sampler(const VkCtx *c, VkFilter f) {
    VkSamplerCreateInfo sn = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = f, .minFilter = f,
                              .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    VkSampler s = VK_NULL_HANDLE;
    vkCreateSampler(c->device, &sn, NULL, &s);
    return s;
}

static int init(void) {
    if (S.ok >= 0) return S.ok;
    S.ok = 0;
    const VkCtx *c = vk_ctx();
    VkFormatProperties rgba, r11, r16;
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_R16G16B16A16_SFLOAT, &rgba);
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_B10G11R11_UFLOAT_PACK32, &r11);
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_R16_SFLOAT, &r16);
    VkFormatFeatureFlags work = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_SRC_BIT;
    VkFormatFeatureFlags scene = VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    if ((rgba.optimalTilingFeatures & work) != work || (r11.optimalTilingFeatures & scene) != scene ||
        !(r16.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT) ||
        !(r16.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT)) {
        rt_log("far shadows: off: the device cannot store into or filter the float formats it works in");
        return 0;
    }
    S.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    static const VkDescriptorType t_march[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkDescriptorType t_blend[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkDescriptorType t_blend_scene[] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
    S.nearest = make_sampler(c, VK_FILTER_NEAREST);
    S.linear = make_sampler(c, VK_FILTER_LINEAR);
    if (!S.push || !S.nearest || !S.linear ||
        !make_pipe(c, S.march.dsl = make_dsl(c, t_march, 5), shadow_far_spv, sizeof shadow_far_spv, 64,
                   &S.march.layout, &S.march.pipe) ||
        !make_pipe(c, S.blend.dsl = make_dsl(c, t_blend, 3), shadow_far_blend_spv, sizeof shadow_far_blend_spv, 16,
                   &S.blend.layout, &S.blend.pipe) ||
        !make_pipe(c, S.blend_scene.dsl = make_dsl(c, t_blend_scene, 2), shadow_far_blend_scene_spv,
                   sizeof shadow_far_blend_scene_spv, 16, &S.blend_scene.layout, &S.blend_scene.pipe)) {
        rt_log("far shadows: off: its passes could not be set up");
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

// A work image of at least w x h in GENERAL, as the far grass's; replaced images go when the GPU
// finishes this submission. 0: no memory.
static int work_for(VkExec *ex, struct Work *k, VkFormat fmt, uint32_t w, uint32_t h) {
    if (k->out && k->w >= w && k->h >= h) return 1;
    struct Work n = {.w = k->w > w ? k->w : w, .h = k->h > h ? k->h : h};
    struct Work *old = malloc(sizeof *old);
    const VkCtx *c = vk_ctx();
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = fmt, .extent = {n.w, n.h, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                     VK_IMAGE_USAGE_SAMPLED_BIT,
                            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                .format = fmt, .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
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

static void push_set(VkCommandBuffer cb, VkPipelineLayout layout, const VkDescriptorImageInfo *ii,
                     const VkDescriptorType *types, uint32_t n) {
    VkWriteDescriptorSet wr[5];
    for (uint32_t i = 0; i < n; i++)
        wr[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1, .descriptorType = types[i], .pImageInfo = &ii[i]};
    rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, layout, 0, n, wr);
}

void vk_shadow_far_exec(VkExec *ex, const VkExecJob *j) {
    if (!S.level || !init()) return;
    const VkExecTarget *scene = &j->scene, *depth = &j->depth, *cls = &j->aux[0];
    if (!scene->img || !depth->img || !cls->img) return;
    // The sun in view space rides in the march's push constants (vk_contact.c); no sun, no shadow.
    float lx = j->pc[4], ly = j->pc[5], lz = j->pc[6];
    if (lx * lx + ly * ly + lz * lz < 0.5f) return;
    // Weather and night: direct sun is what we remove, so scale by the shared climate signal. Before
    // its first probe confianza is 0 and the weather factor stays neutral.
    VkClimaState cl = vk_clima_state();
    float weather = 1.0f;
    if (cl.confianza > 0.2f && (cl.clima == VK_CLIMA_LLUVIA || cl.clima == VK_CLIMA_TORMENTA ||
                                cl.clima == VK_CLIMA_NUBLADO))
        weather = 1.0f - 0.75f * cl.confianza * (0.4f + 0.6f * cl.intensidad);
    float day = cl.sol_elev > 0.02f ? fminf(1.0f, cl.sol_elev / 0.12f) : (cl.cambios ? 0.0f : 1.0f);
    float strength = (S.level == 2 ? 1.0f : 0.75f) * weather * day * j->fx_fade;
    if (strength <= 0.01f || cl.interior) return;
    uint32_t w = scene->width, h = scene->height, hw = (w + 1) / 2, hh = (h + 1) / 2;
    int in_place = vk_exec_scene_in_place(scene);
    if (!work_for(ex, &S.occ, VK_FORMAT_R16_SFLOAT, hw, hh) ||
        (!in_place && !work_for(ex, &S.work, VK_FORMAT_R16G16B16A16_SFLOAT, w, h))) {
        rt_log("far shadows: off: no memory for a %ux%u scene", w, h);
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
    VkFxTime fx = vk_fx_times_begin(ex->cb, VK_FX_SHADOW_FAR);
    vk_exec_barrier(ex);
    VkCommandBuffer cb = ex->cb;
    // The fade band is chained to the vanilla cascades: the last cascade covers 80-160 m of
    // range-scaled distance and turns coarse across it, so the march fades in over that same ground
    // (70-155) and is at full strength where the game's shadow ends. The two levels overlap and
    // cross-fade at the seam; because the march only darkens where the game says sunlit, the overlap
    // never doubles a shadow the cascade already drew. The ray marches about 340 m.
    float pc[16] = {j->pc[0], j->pc[1], j->pc[2], j->znear,
                    (float)w, (float)h, (float)S.level, up ? 1.0f : 0.0f,
                    lx, ly, lz, strength,
                    70.0f * S.range, 155.0f * S.range, 340.0f, sun ? 1.0f : 0.0f};
    static const VkDescriptorType t_march[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    VkDescriptorImageInfo mi[5] = {{S.nearest, dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, sun ? sun : dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, cv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, up ? up : dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {VK_NULL_HANDLE, S.occ.out_view, VK_IMAGE_LAYOUT_GENERAL}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.march.pipe);
    push_set(cb, S.march.layout, mi, t_march, 5);
    vkCmdPushConstants(cb, S.march.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(cb, (hw + 7) / 8, (hh + 7) / 8, 1);
    mem_barrier(cb);
    float bp[4] = {(float)w, (float)h, strength, 0.0f};
    if (in_place) {
        static const VkDescriptorType t[] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
        VkDescriptorImageInfo ii[2] = {{VK_NULL_HANDLE, sv, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.linear, S.occ.out_view, VK_IMAGE_LAYOUT_GENERAL}};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.blend_scene.pipe);
        push_set(cb, S.blend_scene.layout, ii, t, 2);
        vkCmdPushConstants(cb, S.blend_scene.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof bp, bp);
    } else {
        static const VkDescriptorType t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                             VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
        VkDescriptorImageInfo ii[3] = {{S.nearest, sv, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.linear, S.occ.out_view, VK_IMAGE_LAYOUT_GENERAL},
                                       {VK_NULL_HANDLE, S.work.out_view, VK_IMAGE_LAYOUT_GENERAL}};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.blend.pipe);
        push_set(cb, S.blend.layout, ii, t, 3);
        vkCmdPushConstants(cb, S.blend.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof bp, bp);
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
    ex->recorded += in_place ? 8 : 9;
    if (!S.runs++)
        rt_log("far shadows: %s on a %ux%u scene, half-resolution sun march past %.0f m, %s",
               S.level == 2 ? "strong" : "soft", w, h, pc[12], in_place ? "in place" : "through a work image");
    vk_exec_draw_new_cb(ex);
}

void vk_shadow_far_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || S.ok < 0) return;
    struct Work *ws[2] = {&S.occ, &S.work};
    for (int i = 0; i < 2; i++) {
        if (ws[i]->out_view) vkDestroyImageView(c->device, ws[i]->out_view, NULL);
        if (ws[i]->out) vmaDestroyImage(c->vma, ws[i]->out, ws[i]->out_mem);
    }
    struct Pipe *ps[3] = {&S.march, &S.blend,
                                                                                              &S.blend_scene};
    for (int i = 0; i < 3; i++) {
        if (ps[i]->pipe) vkDestroyPipeline(c->device, ps[i]->pipe, NULL);
        if (ps[i]->layout) vkDestroyPipelineLayout(c->device, ps[i]->layout, NULL);
        if (ps[i]->dsl) vkDestroyDescriptorSetLayout(c->device, ps[i]->dsl, NULL);
    }
    if (S.nearest) vkDestroySampler(c->device, S.nearest, NULL);
    if (S.linear) vkDestroySampler(c->device, S.linear, NULL);
    memset(&S, 0, sizeof S);
    S.ok = -1;
}

// ---- the caster census (shadow_census = 1, or TOTK_SHADOW_CENSUS=1): phase 1 of the own-shadow-map plan ----
// Called from the draw ops (vk_exec_draw.c) after a draw is prepared, so the pass signature is the one
// the draw really recorded into. A shadow pass is depth-only into a layer of a four-or-more-layer D16
// array (the sun cascades); other depth-only passes are counted by signature too, so the log itself
// says whether the identification is clean. Per program family and cascade: draws, instances, estimated
// triangles, and a hash of each bound uniform block (vertex and fragment stages, first draw seen per
// family and cascade). A slot whose hash changes between cascades while its size holds is a candidate
// for the cascade matrix a re-draw would patch; a slot that never changes is object or camera data.
#define CENSUS_FAMILIES 1024
#define CENSUS_SLOTS 36   // vertex slots 0..17, then fragment slots 0..17
typedef struct {
    uint64_t serial;
    uint64_t draws[4], inst[4], tris[4];
    uint64_t ubo_hash[4][CENSUS_SLOTS];
    uint32_t ubo_size[CENSUS_SLOTS];
    uint8_t sampled[4];
} CensusFamily;
static struct {
    int on;   // -1 not read, 0 off, 1 on
    PlatMutex lock;
    CensusFamily fam[CENSUS_FAMILIES];
    int nfam, overflow;
    uint64_t shadow_draws[4], other_depth_draws;
    uint32_t pass_w[4], pass_h[4];
    uint64_t last_log_frame;
} CS = {.on = -1, .lock = PLAT_MUTEX_INIT};

// Read the setting once, at the first present (vk_shadow_far_frame) or the first draw, whichever comes first,
// and say in the log whether the census is on and which way it was set: an environment variable that never
// reaches the process (a launcher that does not pass it on) otherwise fails silently, with no census lines
// and nothing saying why. The menu toggle writes the totk.ini key, so it reads as the file here.
static void census_resolve(void) {
    if (CS.on >= 0) return;
    plat_mutex_lock(&CS.lock);
    if (CS.on < 0) {
        CS.on = cfg_bool("TOTK_SHADOW_CENSUS") ? 1 : 0;
        const char *via = cfg_from_env("TOTK_SHADOW_CENSUS") ? "TOTK_SHADOW_CENSUS in the environment"
                          : cfg_is_set("TOTK_SHADOW_CENSUS") ? "shadow_census in totk.ini"
                                                             : "shadow_census unset, the default";
        if (CS.on)
            rt_log("shadow census: on (%s), logging the guest's shadow passes", via);
        else
            rt_log("shadow census: off (%s); set shadow_census = 1 under [diagnostics] in totk.ini, or "
                   "TOTK_SHADOW_CENSUS=1 in the environment, and restart", via);
    }
    plat_mutex_unlock(&CS.lock);
}

static uint64_t census_hash(const void *p, uint64_t n) {
    const uint8_t *b = p;
    uint64_t h = 1469598103934665603ull;
    for (uint64_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

static void census_log_locked(uint64_t frame) {
    rt_log("shadow census: frame %llu, %d program families in the sun cascades%s; draws per cascade "
           "%llu %llu %llu %llu, other depth-only draws %llu; cascade sizes %ux%u %ux%u %ux%u %ux%u",
           (unsigned long long)frame, CS.nfam, CS.overflow ? " (table full, more not recorded)" : "",
           (unsigned long long)CS.shadow_draws[0], (unsigned long long)CS.shadow_draws[1],
           (unsigned long long)CS.shadow_draws[2], (unsigned long long)CS.shadow_draws[3],
           (unsigned long long)CS.other_depth_draws, CS.pass_w[0], CS.pass_h[0], CS.pass_w[1], CS.pass_h[1],
           CS.pass_w[2], CS.pass_h[2], CS.pass_w[3], CS.pass_h[3]);
    int shown = 0;
    for (int i = 0; i < CS.nfam && shown < 40; i++) {
        CensusFamily *f = &CS.fam[i];
        uint64_t draws = f->draws[0] + f->draws[1] + f->draws[2] + f->draws[3];
        if (!draws) continue;
        // Slots whose contents change between cascades: the cascade-matrix candidates.
        char cand[256] = "";
        int ncand = 0;
        for (int s = 0; s < CENSUS_SLOTS; s++) {
            uint64_t h0 = 0;
            int differ = 0, seen = 0;
            for (int c = 0; c < 4; c++) {
                if (!f->sampled[c] || !f->ubo_size[s]) continue;
                if (!seen) h0 = f->ubo_hash[c][s], seen = 1;
                else if (f->ubo_hash[c][s] != h0) differ = 1;
            }
            if (differ && ncand < 12) {
                char one[24];
                snprintf(one, sizeof one, " %c%d(%uB)", s < 18 ? 'v' : 'f', s % 18, f->ubo_size[s]);
                strncat(cand, one, sizeof cand - strlen(cand) - 1);
                ncand++;
            }
        }
        rt_log("shadow census: family %llu draws %llu/%llu/%llu/%llu inst %llu tris~%llu matrix candidates:%s",
               (unsigned long long)f->serial, (unsigned long long)f->draws[0], (unsigned long long)f->draws[1],
               (unsigned long long)f->draws[2], (unsigned long long)f->draws[3],
               (unsigned long long)(f->inst[0] + f->inst[1] + f->inst[2] + f->inst[3]),
               (unsigned long long)(f->tris[0] + f->tris[1] + f->tris[2] + f->tris[3]),
               ncand ? cand : " none");
        shown++;
    }
    if (CS.nfam > shown) rt_log("shadow census: %d more families not listed", CS.nfam - shown);
}

void vk_shadow_census_draw(VkExec *ex, uint32_t count, uint32_t instances) {
    census_resolve();
    if (!CS.on || !ex->in_pass || ex->pass_ncolor) return;
    int cascade = -1;
    if (ex->pass_depth == VK_FORMAT_D16_UNORM && ex->depth.img && ex->depth.img->layers >= 4 &&
        ex->depth.base_layer < 4)
        cascade = (int)ex->depth.base_layer;
    plat_mutex_lock(&CS.lock);
    if (cascade < 0) {
        CS.other_depth_draws++;
        plat_mutex_unlock(&CS.lock);
        return;
    }
    CS.shadow_draws[cascade]++;
    CS.pass_w[cascade] = ex->pass_w, CS.pass_h[cascade] = ex->pass_h;
    uint64_t serial = ex->prog_serial ? ex->prog_serial : (uint64_t)(uintptr_t)ex->prog;
    CensusFamily *f = NULL;
    for (int i = 0; i < CS.nfam; i++)
        if (CS.fam[i].serial == serial) { f = &CS.fam[i]; break; }
    if (!f && CS.nfam < CENSUS_FAMILIES) {
        f = &CS.fam[CS.nfam++];
        memset(f, 0, sizeof *f);
        f->serial = serial;
    }
    if (!f) CS.overflow = 1;
    if (f) {
        f->draws[cascade]++;
        f->inst[cascade] += instances;
        f->tris[cascade] += (uint64_t)(count / 3) * instances;
        if (!f->sampled[cascade]) {
            f->sampled[cascade] = 1;
            static const int stages[2] = {0, 4};   // GFX_STAGE_VS, GFX_STAGE_FS (gfx.h)
            for (int s = 0; s < 2; s++)
                for (int slot = 0; slot < 18; slot++) {
                    const p_bind_buf *b = &ex->ubo[stages[s]][slot];
                    int k = s * 18 + slot;
                    if (!b->addr || !b->size) continue;
                    f->ubo_size[k] = (uint32_t)b->size;
                    uint64_t n = b->size < 512 ? b->size : 512;
                    f->ubo_hash[cascade][k] = census_hash((const void *)(uintptr_t)b->addr, n);
                }
        }
    }
    uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (frame > 600 && frame - CS.last_log_frame >= 1800) {
        CS.last_log_frame = frame;
        census_log_locked(frame);
    }
    plat_mutex_unlock(&CS.lock);
}
