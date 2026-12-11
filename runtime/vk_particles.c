// Ambient particles (TOTK_AMBIENT_PARTICLES off, light or strong, TOTK_AMBIENT_DENSITY percent and
// TOTK_AMBIENT_WEATHER auto, rain, snow, ash or off, all read at each present and live): fireflies at night,
// butterflies and drifting leaves by day, and reinforced rain, snow or ash and embers when the weather asks.
// One compute invocation per particle (runtime/shaders/ambient_particles.comp) splats a soft footprint into a
// half-resolution accumulation image, depth-tested texel by texel against the game's linear depth, and
// ambient_blend.comp lays it over the lit scene colour. It runs at the contact shadows' point
// (vk_contact.c), after the march, the water, the reflections and the god rays, before the sky, the
// transparents and the bloom, so the HUD and frame generation's HUD-less picture stay clean: the generated
// frames carry the real frame's particles, as they carry the rest of the composed scene.
//
// The field is world-anchored: cells of 4 m in a box around the camera, eight slots a cell, each slot seeded
// by its cell's world coordinates, positions a closed form of the world clock. No temporal history, nothing
// to ghost, and a particle keeps its identity while its cell is in the box.
//
// What decides the kind is what the frame honestly offers, no more: the sun's world elevation (the light
// direction through the inverse-view axes, as the water reads it) gates fireflies to the night and butterflies
// and leaves to the day; the enclosure cube's up face fades the field under rock; the sun visibility shades
// the day kinds. Weather in auto comes from the shared signal (runtime/vk_clima.c: rain, storm, snow and ash
// inferred from the frame and the biome, weighted by its confidence); the player's word
// (TOTK_AMBIENT_WEATHER) still overrides it, and snow high up stays as the altitude fallback.
// With the setting off the picture is the game's, untouched.
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "ambient_blend_spv.h"
#include "ambient_particles_spv.h"
#include "cfg.h"
#include "host.h"
#include "vk_clima.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_fx_times.h"
#include "vk_rec.h"

static struct {
    int ok;                      // -1 not built, 0 failed, 1 ready
    int level;                   // the setting as of the last present: 0 off, 1 light, 2 strong
    float density;               // 0..2, the fraction of slots kept
    int weather;                 // 0 auto, 1 rain, 2 snow, 3 ash, 4 off
    PFN_vkCmdPushDescriptorSetKHR push;
    VkSampler nearest, linear;
    struct { VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkPipeline pipe; } splat, blend, blend_scene;
    struct Work {
        uint32_t w, h;           // the scene size the images cover (they only grow)
        VkImage accum, out;
        VmaAllocation accum_mem, out_mem;
        VkImageView accum_view, out_view;
    } work;
    uint64_t runs;
} S = {.ok = -1};

void vk_particles_frame(void) {
    const char *v = cfg_value("TOTK_AMBIENT_PARTICLES");
    S.level = !strcmp(v, "light") ? 1 : !strcmp(v, "strong") ? 2 : 0;
    double d = cfg_double("TOTK_AMBIENT_DENSITY");
    S.density = (float)(d < 0 ? 0 : d > 200 ? 200 : d) * 0.01f;
    const char *w = cfg_value("TOTK_AMBIENT_WEATHER");
    S.weather = !strcmp(w, "rain") ? 1 : !strcmp(w, "snow") ? 2 : !strcmp(w, "ash") ? 3 : !strcmp(w, "off") ? 4 : 0;
}

int vk_particles_wanted(void) { return S.ok != 0 && S.level > 0 && S.density > 0.0f; }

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
        rt_log("ambient particles: off: the device cannot store into, filter or blit the float formats they work in");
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
    static const VkDescriptorType splat_t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkDescriptorType blend_t[] = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                               VK_DESCRIPTOR_TYPE_STORAGE_IMAGE};
    static const VkDescriptorType blend_scene_t[] = {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                                     VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER};
    if (!S.push || vkCreateSampler(c->device, &sn, NULL, &S.nearest) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sl, NULL, &S.linear) != VK_SUCCESS ||
        !make_pipe(c, S.splat.dsl = make_dsl(c, splat_t, 5), 128, ambient_particles_spv,
                   sizeof ambient_particles_spv, &S.splat.layout, &S.splat.pipe) ||
        !make_pipe(c, S.blend.dsl = make_dsl(c, blend_t, 3), 16, ambient_blend_spv, sizeof ambient_blend_spv,
                   &S.blend.layout, &S.blend.pipe) ||
        !make_pipe(c, S.blend_scene.dsl = make_dsl(c, blend_scene_t, 2), 16, ambient_blend_scene_spv,
                   sizeof ambient_blend_scene_spv, &S.blend_scene.layout, &S.blend_scene.pipe)) {
        rt_log("ambient particles: off: their passes could not be set up");
        return 0;
    }
    return S.ok = 1;
}

static void work_free(void *arg) {
    struct Work *k = arg;
    const VkCtx *c = vk_ctx();
    if (k->accum_view) vkDestroyImageView(c->device, k->accum_view, NULL);
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->accum) vmaDestroyImage(c->vma, k->accum, k->accum_mem);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    free(k);
}

// S.work large enough for a w x h scene, in GENERAL; the ones it replaces go when the GPU has finished this
// submission, as the god rays' do. 0: no memory.
static int work_for(VkExec *ex, uint32_t w, uint32_t h) {
    struct Work *k = &S.work;
    if (k->out && k->w >= w && k->h >= h) return 1;
    struct Work n = {.w = k->w > w ? k->w : w, .h = k->h > h ? k->h : h};
    struct Work *old = malloc(sizeof *old);
    VkImageUsageFlags xfer = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (!old ||
        !image2d((n.w + 1) / 2, (n.h + 1) / 2, VK_FORMAT_R16G16B16A16_SFLOAT,
                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, &n.accum,
                 &n.accum_mem, &n.accum_view) ||
        !image2d(n.w, n.h, VK_FORMAT_R16G16B16A16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT | xfer, &n.out, &n.out_mem,
                 &n.out_view)) {
        if (old) *old = n, work_free(old);
        return 0;
    }
    *old = *k, *k = n;
    if (old->out) vk_completion_add(ex->fence, work_free, old);
    else free(old);
    VkImageMemoryBarrier2 ib[2];
    VkImage im[2] = {k->accum, k->out};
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

static float clamp01(float x) { return x < 0 ? 0 : x > 1 ? 1 : x; }
static float smooth(float a, float b, float x) {
    float t = clamp01((x - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

void vk_particles_exec(VkExec *ex, const VkExecJob *j) {
    if (!S.level || S.density <= 0.0f || !init()) return;
    const VkExecTarget *scene = &j->scene, *depth = &j->depth, *sun = &j->sun;
    if (!scene->img || !depth->img) return;
    int64_t world_us = frame_step_world_us();
    if (world_us < 0) return;   // no world clock yet: the field has no time to move in
    // The inverse-view axes the plan captured with this scene, validated as the water validates them.
    const float *ax = j->water_axes[0], *az = j->water_axes[1], *ay = j->water_axes[2];
    float xx = ax[0] * ax[0] + ax[1] * ax[1] + ax[2] * ax[2], zz = az[0] * az[0] + az[1] * az[1] + az[2] * az[2];
    float yy = ay[0] * ay[0] + ay[1] * ay[1] + ay[2] * ay[2];
    if (fabsf(xx - 1) > 0.02f || fabsf(zz - 1) > 0.02f || fabsf(yy - 1) > 0.02f || !isfinite(ax[3]) ||
        !isfinite(ay[3]) || !isfinite(az[3]))
        return;
    // The sun in world space, as the water reads it; its Y is the elevation the kinds are gated by. A frame
    // with no light known reads as dusk: leaves only, nothing that needs the sun or the dark.
    float sun_w[3], len = 0;
    for (int axis = 0; axis < 3; axis++) {
        const float *row = j->water_axes[axis];
        sun_w[axis] = row[0] * j->pc[4] + row[1] * j->pc[5] + row[2] * j->pc[6];
        len += sun_w[axis] * sun_w[axis];
    }
    float elev = len > 1e-6f ? sun_w[1] / sqrtf(len) : 0.0f;
    float night = smooth(0.06f, -0.05f, elev), day = smooth(0.0f, 0.16f, elev);
    int weather = S.weather;
    float weather_w = 0.0f;
    if (weather >= 1 && weather <= 3) weather_w = 2.4f;
    else if (weather == 0) {
        // Auto: the shared weather signal names the kind; its confidence and intensity set the weight, so a
        // doubtful reading fades in instead of switching. Indoors there is no weather to reinforce.
        VkClimaState clima = vk_clima_state();
        if (!clima.interior && clima.confianza > 0.35f) {
            weather = clima.clima == VK_CLIMA_LLUVIA || clima.clima == VK_CLIMA_TORMENTA ? 1
                      : clima.clima == VK_CLIMA_NIEVE                                  ? 2
                      : clima.clima == VK_CLIMA_CENIZA                                 ? 3
                                                                                       : 0;
            if (weather) weather_w = 2.4f * clima.confianza * (0.35f + 0.65f * clima.intensidad);
        }
        if (!weather && ay[3] > 300.0f) weather = 2, weather_w = 2.4f * smooth(300.0f, 380.0f, ay[3]);
    }
    float weights[4] = {night * 1.2f, day * 0.38f, 0.12f + day * 0.22f, weather_w};
    for (int i = 0; i < 4; i++) weights[i] *= j->fx_fade;   // the menu fade (vk_contact.c)
    if (weights[0] + weights[1] + weights[2] + weights[3] < 0.01f) return;
    uint32_t w = scene->width, h = scene->height;
    if (!work_for(ex, w, h)) {
        rt_log("ambient particles: off: no memory for a %ux%u scene", w, h);
        S.ok = 0;
        return;
    }
    const struct Work *k = &S.work;
    VkImageView sv = vk_exec_target_view(scene->img, scene->format, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT,
                                         0, scene->base_layer, 1, 0);
    VkImageView dv = vk_exec_target_view(depth->img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, 0, depth->base_layer, 1, 0);
    VkImageView uv = sun->img ? vk_exec_target_view(sun->img, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                                    VK_IMAGE_ASPECT_COLOR_BIT, 0, sun->base_layer, 1, 0)
                              : dv;   // no visibility this frame: bound but read as shade only, the field stays
    VkImageView ev = j->encl.img ? vk_exec_target_view(j->encl.img, VK_FORMAT_R16_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                                       VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 1, 0)
                                 : dv;
    int in_place = vk_exec_scene_in_place(scene);
    VkImageView ov = in_place ? vk_exec_target_view(scene->img, scene->format, VK_IMAGE_VIEW_TYPE_2D,
                                                    VK_IMAGE_ASPECT_COLOR_BIT, 0, scene->base_layer, 1, 0)
                              : k->out_view;
    if (!sv || !dv || !uv || !ev || !ov) return;
    VkFxTime fx = vk_fx_times_begin(ex->cb, VK_FX_PARTICLES);
    vk_exec_barrier(ex);   // the scene colour and depth final, out of the feedback layout, as the march takes them
    VkCommandBuffer cb = ex->cb;
    uint32_t hw = (w + 1) / 2, hh = (h + 1) / 2;
    // 1. the accumulation cleared, then one invocation per particle splatting into it
    VkClearColorValue zero = {{0, 0, 0, 0}};
    VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vkCmdClearColorImage(cb, k->accum, VK_IMAGE_LAYOUT_GENERAL, &zero, 1, &range);
    mem_barrier(cb);
    VkDescriptorImageInfo si[5] = {{S.linear, sv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.nearest, dv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.linear, uv, VK_IMAGE_LAYOUT_GENERAL},
                                   {S.linear, ev, VK_IMAGE_LAYOUT_GENERAL},
                                   {VK_NULL_HANDLE, k->accum_view, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet sw[5];
    for (uint32_t i = 0; i < 5; i++)
        sw[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                       .descriptorCount = 1,
                                       .descriptorType = i < 4 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                               : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                       .pImageInfo = &si[i]};
    float pc[32] = {j->pc[0], j->pc[1], j->pc[2], j->znear,
                    (float)w, (float)h, (float)hw, (float)hh,
                    ax[0], ax[1], ax[2], ax[3],
                    ay[0], ay[1], ay[2], ay[3],
                    az[0], az[1], az[2], az[3],
                    (float)(world_us % 3600000000LL) * 1e-6f,
                    S.density > 1.0f ? 1.0f : S.density, j->encl.img ? 1.0f : 0.0f,
                    (S.level == 2 ? 1.25f : 0.85f) * (S.density > 1.0f ? S.density : 1.0f),
                    weights[0], weights[1], weights[2], weights[3],
                    (float)weather, elev, 0, 0};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.splat.pipe);
    rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.splat.layout, 0, 5, sw);
    vkCmdPushConstants(cb, S.splat.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(cb, S.level == 2 ? 128 : 48, 1, 1);   // 8192 or 3072 particles, eight slots a cell
    mem_barrier(cb);
    // 2. the blend over the scene colour, in place or through the work image
    float bpc[4] = {(float)w, (float)h, (float)((k->w + 1) / 2), (float)((k->h + 1) / 2)};
    if (in_place) {
        VkDescriptorImageInfo bi[2] = {{VK_NULL_HANDLE, ov, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.linear, k->accum_view, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet bw[2];
        for (uint32_t i = 0; i < 2; i++)
            bw[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                           .descriptorCount = 1,
                                           .descriptorType = i < 1 ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                                                   : VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER,
                                           .pImageInfo = &bi[i]};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.blend_scene.pipe);
        rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.blend_scene.layout, 0, 2, bw);
        vkCmdPushConstants(cb, S.blend_scene.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof bpc, bpc);
    } else {
        VkDescriptorImageInfo bi[3] = {{S.nearest, sv, VK_IMAGE_LAYOUT_GENERAL},
                                       {S.linear, k->accum_view, VK_IMAGE_LAYOUT_GENERAL},
                                       {VK_NULL_HANDLE, ov, VK_IMAGE_LAYOUT_GENERAL}};
        VkWriteDescriptorSet bw[3];
        for (uint32_t i = 0; i < 3; i++)
            bw[i] = (VkWriteDescriptorSet){.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = i,
                                           .descriptorCount = 1,
                                           .descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                                                                   : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                           .pImageInfo = &bi[i]};
        vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.blend.pipe);
        rec_push(S.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, S.blend.layout, 0, 3, bw);
        vkCmdPushConstants(cb, S.blend.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof bpc, bpc);
    }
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
    if (!S.runs++)
        rt_log("ambient particles: on a %ux%u scene, level %s, weather %s, sun elevation %.3f, %s", w, h,
               S.level == 2 ? "strong" : "light",
               weather == 1 ? "rain" : weather == 2 ? "snow" : weather == 3 ? "ash" : "none", elev,
               in_place ? "blended in place" : "through a work image (no storage usage on the scene colour)");
    vk_exec_draw_new_cb(ex);
}

void vk_particles_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || S.ok < 0) return;
    struct Work *k = &S.work;
    if (k->accum_view) vkDestroyImageView(c->device, k->accum_view, NULL);
    if (k->out_view) vkDestroyImageView(c->device, k->out_view, NULL);
    if (k->accum) vmaDestroyImage(c->vma, k->accum, k->accum_mem);
    if (k->out) vmaDestroyImage(c->vma, k->out, k->out_mem);
    if (S.splat.pipe) vkDestroyPipeline(c->device, S.splat.pipe, NULL);
    if (S.blend.pipe) vkDestroyPipeline(c->device, S.blend.pipe, NULL);
    if (S.blend_scene.pipe) vkDestroyPipeline(c->device, S.blend_scene.pipe, NULL);
    if (S.nearest) vkDestroySampler(c->device, S.nearest, NULL);
    if (S.linear) vkDestroySampler(c->device, S.linear, NULL);
    if (S.splat.layout) vkDestroyPipelineLayout(c->device, S.splat.layout, NULL);
    if (S.blend.layout) vkDestroyPipelineLayout(c->device, S.blend.layout, NULL);
    if (S.blend_scene.layout) vkDestroyPipelineLayout(c->device, S.blend_scene.layout, NULL);
    if (S.splat.dsl) vkDestroyDescriptorSetLayout(c->device, S.splat.dsl, NULL);
    if (S.blend.dsl) vkDestroyDescriptorSetLayout(c->device, S.blend.dsl, NULL);
    if (S.blend_scene.dsl) vkDestroyDescriptorSetLayout(c->device, S.blend_scene.dsl, NULL);
    memset(&S, 0, sizeof S);
    S.ok = -1;
}
