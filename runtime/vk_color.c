// Colour adjustment on the present (vk_color.h): brightness, contrast, saturation and gamma of the game's picture, after
// the game and before the FSR 1 pass or the blit scale it to the window. Settings TOTK_COLOR_BRIGHTNESS (-30..30, %
// added), TOTK_COLOR_CONTRAST and TOTK_COLOR_SATURATION (%, 100 = unchanged) and TOTK_COLOR_GAMMA (exponent, 1 =
// unchanged), read when the settings change; the menu's colour profiles only write these four. At the default values
// nothing is recorded and the present is what it was. Design and preset values: STS78721's colour profiles (issue #136).
//
// Fork addition: the naturalfrio, natural and awakened profiles (COLOR_PRESET) record the pass even at the
// default four values and run the colour chain of shaders/color_grade.comp (the same effects; naturalfrio
// pushed blue, natural neutral, awakened the BotW Awakened 0.9 preset at its own values with its
// AmbientLight glow as a third stage), whose Clarity needs a blurred luma of the picture after its Deband
// and Technicolor2.
// That mode records in stages: the grade shader's stage 1 into an intermediate image, four separable blur passes
// (shaders/color_blur.comp) at half, half, quarter and quarter size into r16f images, and the grade shader's
// stage 2 from the intermediate and the blurred luma into the output. The other modes keep the single dispatch.
// With frame generation the generated picture's present reuses the blurred luma the previous real frame's present
// computed (the generated picture interpolates from that frame, and Clarity's contrast is a soft local effect), so
// its cascade does not run; the real frame's present, recorded and submitted after it on the same queue, is the one
// that rewrites the luma images, and its first cascade barrier orders that after the generated picture's reads.
//
// Dark nights (dark_nights.c) also ask for the pass: their crushed sky gradients band around the moon and the
// clouds, so the final stage adds a static triangular shadow dither of one 8-bit step (shaders/
// color_grade.comp shadow_dither), fading out by quarter tone.
//
// One compute pass (shaders/color_grade.comp) reads the crop rectangle of the game's image and writes an RGBA16F image
// of its size, which present_image then hands to FSR or the blit in place of the game's image. The HUD is part of that
// picture and is adjusted with it; the in-game menu is drawn later, straight into the swapchain image, and is not.
// The source view of slot s is destroyed when slot s records again (present_image has waited for that slot's fence);
// the output image is shared by all slots, and each frame's first barrier orders it after the previous frame's reads.
#include "vk.h"

#include <string.h>

#include "ambient_blur_spv.h"
#include "ambient_dirt.h"
#include "cfg.h"
#include "color_blur_spv.h"
#include "color_grade_spv.h"
#include "host.h"
#include "input.h"
#include "platform/platform.h"
#include "vk_exec.h"
#include "vk_fx_times.h"

#define SLOTS 8

typedef struct {
    VkImage img;
    VmaAllocation alloc;
    VkImageView view;
    uint32_t w, h;
} CImg;

static struct {
    int tried, ok;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    // The grade shader's pipelines by specialization (color_grade.comp GRADE/STAGE/DITHER), made on
    // first use: only the combinations a player's settings actually ask for are ever built, each
    // carrying only its own effects' code.
    VkPipeline pipe[4][4][2];   // grade 0..3 (3 awakened), stage 0..3 (3 AmbientLight), dither on/off
    int pipe_failed[4][4][2];
    VkSampler sampler;
    VkSampler sampler_lin;         // the blur cascade samples with this one
    VkDescriptorSetLayout bdsl;    // the blur cascade (the grade chain)
    VkPipelineLayout blayout;
    VkPipeline bpipe[2];           // by LUMA_IN (color_blur.comp)
    VkPipeline apipe;              // AmbientLight's highlight field (shaders/ambient_blur.comp), grade 3
    int ambient_ok;                // its pipeline and the dirt overlay below could be made
    VkImage dirt_img;              // the DirtOVR overlay (ambient_dirt.h), uploaded on first use
    VmaAllocation dirt_alloc;
    VkImageView dirt_view;
    VkBuffer dirt_stage;
    VmaAllocation dirt_stage_alloc;
    int dirt_uploaded;
    VkImage img;                   // the adjusted picture, RGBA16F at the crop size
    VmaAllocation alloc;
    VkImageView view;
    uint32_t w, h;
    CImg mid, ba, bb, bc, bd;      // grade modes: the intermediate and the blurred luma at half, half, quarter, quarter
    CImg mid2, ala, alb, almean;   // grade 3: the second intermediate, AmbientLight's field at a sixteenth
                                   // (ping-pong) and its 1x1 mean colour
    int luma_valid;                // bd holds a finished blurred luma a generated present may reuse
    int luma_crop[4];              // the crop rectangle that luma was computed for
    unsigned luma_seen;            // cfg_version when it was computed (a settings change retires it)
    VkImageView src_view[SLOTS];   // the source view each slot's last frame read
    unsigned seen;                 // cfg_version the values below were read at
    float adj[4];                  // brightness (added), contrast, saturation, gamma
    int grade;                     // COLOR_PRESET at the last read: 1 naturalfrio, 2 natural, 3 awakened, 0 plain
    float dither;                  // 1 while dark nights are on: shadow dither against sky banding
} C = {.seen = ~0u};

static int init_pipeline_spec(VkCtx *c, const uint32_t *spv, size_t spv_size, VkPipelineLayout layout,
                              const int32_t *spec, uint32_t nspec, VkPipeline *pipe) {
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_size,
                                   .pCode = spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) return 0;
    VkSpecializationMapEntry entries[3];
    for (uint32_t i = 0; i < nspec; i++)
        entries[i] = (VkSpecializationMapEntry){.constantID = i, .offset = i * sizeof(int32_t),
                                                .size = sizeof(int32_t)};
    VkSpecializationInfo si = {.mapEntryCount = nspec, .pMapEntries = entries,
                               .dataSize = nspec * sizeof(int32_t), .pData = spec};
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main",
                                                .pSpecializationInfo = nspec ? &si : NULL},
                                      .layout = layout};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    return r == VK_SUCCESS;
}

static int init_pipeline(VkCtx *c, const uint32_t *spv, size_t spv_size, VkPipelineLayout layout, VkPipeline *pipe) {
    return init_pipeline_spec(c, spv, spv_size, layout, NULL, 0, pipe);
}

// The grade pipeline for this dispatch's combination, built on first use. VK_NULL_HANDLE when it could
// not be built: the caller then records no colour pass and the present keeps the game's picture.
static VkPipeline grade_pipe(int stage) {
    int g = C.grade, s = stage;
    int last = s != 1 && !(g == 3 && s == 2);   // the dither lands in the final stage only
    int di = last && C.dither > 0.0f;
    VkPipeline *slot = &C.pipe[g][s][di];
    if (*slot || C.pipe_failed[g][s][di]) return *slot;
    int32_t spec[3] = {g, s, di};
    if (!init_pipeline_spec(vk_ctx(), color_grade_spv, sizeof color_grade_spv, C.layout, spec, 3, slot)) {
        C.pipe_failed[g][s][di] = 1;
        rt_log("color: a grade pipeline variant could not be created; the picture is left unadjusted");
        return VK_NULL_HANDLE;
    }
    return *slot;
}

// Grade 3's AmbientLight pieces: its blur pipeline (the blur cascade's layout serves: a sampled source, a
// stored destination, push constants) and the dirt overlay image with its staging buffer, uploaded by the
// first awakened present that records. A failure here only retires the awakened profile (adjusting falls
// back to natural), never the whole colour pass.
static void init_ambient(VkCtx *c) {
    if (!init_pipeline(c, ambient_blur_spv, sizeof ambient_blur_spv, C.blayout, &C.apipe)) goto fail;
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R8G8B8A8_UNORM, .extent = {AMBIENT_DIRT_W, AMBIENT_DIRT_H, 1},
                            .mipLevels = 1, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                            .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, &C.dirt_img, &C.dirt_alloc, NULL) != VK_SUCCESS) goto fail;
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = C.dirt_img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R8G8B8A8_UNORM,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &C.dirt_view) != VK_SUCCESS) goto fail;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = sizeof ambient_dirt_rgba,
                             .usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT};
    VmaAllocationCreateInfo hi = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
                                           VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &hi, &C.dirt_stage, &C.dirt_stage_alloc, &info) != VK_SUCCESS ||
        !info.pMappedData)
        goto fail;
    memcpy(info.pMappedData, ambient_dirt_rgba, sizeof ambient_dirt_rgba);
    C.ambient_ok = 1;
    return;
fail:
    rt_log("vk: colour profile awakened unavailable (its AmbientLight pieces could not be created); "
           "natural stands in for it");
}

static int init(VkCtx *c) {
    C.tried = 1;
    C.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    VkDescriptorSetLayoutBinding b[5] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},   // grade 3 stage 3: AmbientLight's 1x1 mean colour
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT}};   // grade 3 stage 3: the dirt overlay
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 5, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 44};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &C.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST,
                              .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    VkSamplerCreateInfo sl = si;
    sl.magFilter = VK_FILTER_LINEAR, sl.minFilter = VK_FILTER_LINEAR;
    VkDescriptorSetLayoutBinding bb[2] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo bdci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                            .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                            .bindingCount = 2, .pBindings = bb};
    VkPushConstantRange bpr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 32};
    VkPipelineLayoutCreateInfo bli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                      .pSetLayouts = &C.bdsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &bpr};
    if (!C.push || vkCreateDescriptorSetLayout(c->device, &dci, NULL, &C.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &C.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &C.sampler) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sl, NULL, &C.sampler_lin) != VK_SUCCESS ||
        vkCreateDescriptorSetLayout(c->device, &bdci, NULL, &C.bdsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &bli, NULL, &C.blayout) != VK_SUCCESS ||
        !init_pipeline_spec(c, color_blur_spv, sizeof color_blur_spv, C.blayout, (int32_t[]){0}, 1, &C.bpipe[0]) ||
        !init_pipeline_spec(c, color_blur_spv, sizeof color_blur_spv, C.blayout, (int32_t[]){1}, 1, &C.bpipe[1])) {
        rt_log("vk: colour adjustment off: its pipeline could not be created");
        return 0;
    }
    init_ambient(c);
    return C.ok = 1;
}

static void free_cimg(VkCtx *c, CImg *im) {
    if (im->view) vkDestroyImageView(c->device, im->view, NULL);
    if (im->img) vmaDestroyImage(c->vma, im->img, im->alloc);
    im->view = VK_NULL_HANDLE, im->img = VK_NULL_HANDLE, im->w = im->h = 0;
}

static void free_image(VkCtx *c) {
    if (C.view) vkDestroyImageView(c->device, C.view, NULL);
    if (C.img) vmaDestroyImage(c->vma, C.img, C.alloc);
    C.view = VK_NULL_HANDLE, C.img = VK_NULL_HANDLE, C.w = C.h = 0;
    free_cimg(c, &C.mid), free_cimg(c, &C.ba), free_cimg(c, &C.bb), free_cimg(c, &C.bc), free_cimg(c, &C.bd);
    free_cimg(c, &C.mid2), free_cimg(c, &C.ala), free_cimg(c, &C.alb), free_cimg(c, &C.almean);
    C.luma_valid = 0;
}

static int ensure_cimg(VkCtx *c, CImg *im, uint32_t w, uint32_t h, VkFormat fmt) {
    if (im->img && im->w == w && im->h == h) return 1;
    free_cimg(c, im);
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = fmt, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, &im->img, &im->alloc, NULL) != VK_SUCCESS) {
        im->img = VK_NULL_HANDLE;
        return 0;
    }
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = im->img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &im->view) != VK_SUCCESS) {
        im->view = VK_NULL_HANDLE;
        free_cimg(c, im);
        return 0;
    }
    im->w = w, im->h = h;
    return 1;
}

static int ensure_image(VkCtx *c, uint32_t w, uint32_t h) {
    if (C.img && C.w == w && C.h == h) return 1;
    // another crop size (a resolution change): earlier presents may still read the old image
    vk_queue_lock();
    vkDeviceWaitIdle(c->device);
    vk_queue_unlock();
    free_image(c);
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R16G16B16A16_SFLOAT, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, &C.img, &C.alloc, NULL) != VK_SUCCESS) {
        C.img = VK_NULL_HANDLE;
        return 0;
    }
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = C.img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R16G16B16A16_SFLOAT,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &C.view) != VK_SUCCESS) {
        C.view = VK_NULL_HANDLE;
        free_image(c);
        return 0;
    }
    C.w = w, C.h = h;
    return 1;
}

// The four values from the settings, re-read when they change. 1 when any differs from "unchanged".
static int adjusting(void) {
    unsigned v = cfg_version();
    if (v != C.seen) {
        C.seen = v;
        C.adj[0] = (float)cfg_double("TOTK_COLOR_BRIGHTNESS") / 100.0f;
        C.adj[1] = (float)cfg_double("TOTK_COLOR_CONTRAST") / 100.0f;
        C.adj[2] = (float)cfg_double("TOTK_COLOR_SATURATION") / 100.0f;
        C.adj[3] = (float)cfg_double("TOTK_COLOR_GAMMA");
        const char *p = cfg_value("TOTK_COLOR_PRESET");
        C.grade = !strcmp(p, "naturalfrio") ? 1 : !strcmp(p, "natural") ? 2 : !strcmp(p, "awakened") ? 3 : 0;
    }
    C.dither = dark_nights_level() ? 1.0f : 0.0f;
    return C.grade || C.adj[0] != 0.0f || C.adj[1] != 1.0f || C.adj[2] != 1.0f || C.adj[3] != 1.0f ||
           C.dither > 0.0f;
}

static void barrier(VkCommandBuffer cb, VkImage img, VkImageLayout from, VkPipelineStageFlags2 ss, VkAccessFlags2 sa,
                    VkPipelineStageFlags2 ds, VkAccessFlags2 da) {
    VkImageMemoryBarrier2 b = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2, .srcStageMask = ss, .srcAccessMask = sa,
                               .dstStageMask = ds, .dstAccessMask = da, .oldLayout = from,
                               .newLayout = VK_IMAGE_LAYOUT_GENERAL, .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                               .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = img,
                               .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                          .pImageMemoryBarriers = &b};
    vkCmdPipelineBarrier2(cb, &d);
}

static const VkPipelineStageFlags2 CS = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;

// One dispatch of the grade shader: src sampled at binding 0, dst stored at binding 1, the blurred luma
// (grade 3 stage 3: AmbientLight's highlight field) at binding 2 and AmbientLight's 1x1 mean colour at
// binding 3 (the source view again when a mode does not use one). Binding 0 takes the linear sampler: the
// plain texelFetch path ignores filtering, and Deband's texture() references want bilinear at their
// fractional positions, as the ReShade original samples.
static int record_grade(VkCommandBuffer cb, VkImageView src_view, VkImageView dst_view, VkImageView blur_view,
                        VkSampler blur_sampler, VkImageView mean_view, const int crop[4], int stage) {
    VkPipeline pipe = grade_pipe(stage);
    if (!pipe) return 0;
    VkDescriptorImageInfo ii = {C.sampler_lin, src_view, VK_IMAGE_LAYOUT_GENERAL},
                          oi = {VK_NULL_HANDLE, dst_view, VK_IMAGE_LAYOUT_GENERAL},
                          bi = {blur_sampler, blur_view, VK_IMAGE_LAYOUT_GENERAL},
                          di = {C.sampler, mean_view, VK_IMAGE_LAYOUT_GENERAL},
                          ti = {C.sampler_lin, C.dirt_view ? C.dirt_view : src_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[5] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &bi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &di},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ti}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    rec_push(C.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.layout, 0, 5, w);
    struct {
        int32_t offset[2], size[2];
        float adj[4];
        int32_t grade, stage;
        float dither;
    } pc = {{crop[0], crop[1]},
            {crop[2], crop[3]},
            {C.adj[0], C.adj[1], C.adj[2], C.adj[3]},
            C.grade,
            stage,
            stage == 1 || (C.grade == 3 && stage == 2) ? 0.0f : C.dither};
    vkCmdPushConstants(cb, C.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, ((uint32_t)crop[2] + 15) / 16, ((uint32_t)crop[3] + 7) / 8, 1);
    return 1;
}

// One pass of the blur cascade into out (see shaders/color_blur.comp).
static void record_blur(VkCommandBuffer cb, VkImageView src_view, const CImg *out, float step_x, float step_y,
                        int luma_in) {
    VkDescriptorImageInfo ii = {C.sampler_lin, src_view, VK_IMAGE_LAYOUT_GENERAL},
                          oi = {VK_NULL_HANDLE, out->view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.bpipe[luma_in ? 1 : 0]);
    rec_push(C.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.blayout, 0, 2, w);
    struct { int32_t size[2]; float step[2]; int32_t luma_in, pad[3]; } pc = {
        {(int32_t)out->w, (int32_t)out->h}, {step_x, step_y}, luma_in, {0, 0, 0}};
    vkCmdPushConstants(cb, C.blayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (out->w + 15) / 16, (out->h + 7) / 8, 1);
}


// One dispatch of AmbientLight's field shader (shaders/ambient_blur.comp): mode 0 detect-high, 1/2 the
// horizontal/vertical blur pair, 3 the mean colour. The blur cascade's layout and linear sampler serve.
static void record_ambient(VkCommandBuffer cb, VkImageView src_view, const CImg *out, int mode) {
    VkDescriptorImageInfo ii = {C.sampler_lin, src_view, VK_IMAGE_LAYOUT_GENERAL},
                          oi = {VK_NULL_HANDLE, out->view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.apipe);
    rec_push(C.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.blayout, 0, 2, w);
    struct { int32_t size[2]; int32_t mode, pad[5]; } pc = {{(int32_t)out->w, (int32_t)out->h}, mode, {0}};
    vkCmdPushConstants(cb, C.blayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (out->w + 7) / 8, (out->h + 7) / 8, 1);
}

VkImage vk_color_record(VkCommandBuffer cb, unsigned slot, VkImage src, VkFormat fmt, const int crop[4], int generated) {
    // No colour pass over the title or a game menu (menu_cursor.c menu_fx_blocked, as vk_contact.c's gate):
    // the menu keeps the game's own colours, and the pass returns with play.
    if (menu_fx_blocked() || !adjusting()) return VK_NULL_HANDLE;
    VkCtx *c = vk_ctx();
    if (!C.tried) init(c);
    if (!C.ok || !ensure_image(c, (uint32_t)crop[2], (uint32_t)crop[3])) return VK_NULL_HANDLE;
    if (C.grade == 3 && !C.ambient_ok) C.grade = 2;   // init_ambient logged it; natural stands in
    slot %= SLOTS;
    if (C.src_view[slot]) vkDestroyImageView(c->device, C.src_view[slot], NULL);
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = src,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = fmt,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &C.src_view[slot]) != VK_SUCCESS) {
        C.src_view[slot] = VK_NULL_HANDLE;
        return VK_NULL_HANDLE;
    }
    uint32_t w = (uint32_t)crop[2], h = (uint32_t)crop[3];
    // a generated present with a finished luma from the previous real frame at this crop skips the cascade
    int reuse_luma = C.grade != 0 && generated && C.luma_valid && C.luma_seen == C.seen &&
                     !memcmp(C.luma_crop, crop, sizeof C.luma_crop);
    if (C.grade != 0) {
        uint32_t hw = w / 2 ? w / 2 : 1, hh = h / 2 ? h / 2 : 1, qw = w / 4 ? w / 4 : 1, qh = h / 4 ? h / 4 : 1;
        if (!ensure_cimg(c, &C.mid, w, h, VK_FORMAT_R16G16B16A16_SFLOAT) ||
            (!reuse_luma && (!ensure_cimg(c, &C.ba, hw, hh, VK_FORMAT_R16_SFLOAT) ||
                             !ensure_cimg(c, &C.bb, hw, hh, VK_FORMAT_R16_SFLOAT) ||
                             !ensure_cimg(c, &C.bc, qw, qh, VK_FORMAT_R16_SFLOAT))) ||
            !ensure_cimg(c, &C.bd, qw, qh, VK_FORMAT_R16_SFLOAT) ||
            (C.grade == 3 &&
             (!ensure_cimg(c, &C.mid2, w, h, VK_FORMAT_R16G16B16A16_SFLOAT) ||
              !ensure_cimg(c, &C.ala, w / 16 ? w / 16 : 1, h / 16 ? h / 16 : 1, VK_FORMAT_R16G16B16A16_SFLOAT) ||
              !ensure_cimg(c, &C.alb, w / 16 ? w / 16 : 1, h / 16 ? h / 16 : 1, VK_FORMAT_R16G16B16A16_SFLOAT) ||
              !ensure_cimg(c, &C.almean, 1, 1, VK_FORMAT_R16G16B16A16_SFLOAT))))
            return VK_NULL_HANDLE;
    }
    VkFxTime fx = vk_fx_times_begin(cb, generated ? VK_FX_COLOR_GENERATED : VK_FX_COLOR_REAL);
    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    // the game's writes to src are visible; last frame's reads of the output are done (UNDEFINED: its old content goes)
    barrier(cb, src, VK_IMAGE_LAYOUT_GENERAL, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    if (C.grade == 0) {
        barrier(cb, C.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        if (!record_grade(cb, C.src_view[slot], C.view, C.src_view[slot], C.sampler, C.src_view[slot], crop, 0))
            return vk_fx_times_end(cb, fx), VK_NULL_HANDLE;   // no pipeline: the game's picture stands
    } else {
        // stage 1 into the intermediate, the cascade over its luma (unless this generated present reuses the
        // previous real frame's), stage 2 into the output
        barrier(cb, C.mid.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        if (!record_grade(cb, C.src_view[slot], C.mid.view, C.src_view[slot], C.sampler, C.src_view[slot], crop, 1))
            return vk_fx_times_end(cb, fx), VK_NULL_HANDLE;
        barrier(cb, C.mid.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        if (reuse_luma) {
            // the previous present's cascade wrote bd; make that write visible to this stage 2
            barrier(cb, C.bd.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        } else {
            barrier(cb, C.ba.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            record_blur(cb, C.mid.view, &C.ba, 2.0f / (float)w, 0.0f, 1);
            barrier(cb, C.ba.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            barrier(cb, C.bb.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            record_blur(cb, C.ba.view, &C.bb, 0.0f, 2.0f / (float)h, 0);
            barrier(cb, C.bb.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            barrier(cb, C.bc.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            record_blur(cb, C.bb.view, &C.bc, 2.0f / (float)w, 0.0f, 0);
            barrier(cb, C.bc.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            barrier(cb, C.bd.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            record_blur(cb, C.bc.view, &C.bd, 0.0f, 2.0f / (float)h, 0);
            barrier(cb, C.bd.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            C.luma_valid = 1, C.luma_seen = C.seen, memcpy(C.luma_crop, crop, sizeof C.luma_crop);
        }
        // stage 2 reads the intermediate, which is the crop at its own origin: its offset is 0, not the crop's
        // corner in the game's image (with the corner, the plain fetch read shifted, or out of bounds). Grade 3
        // stops at LiftGammaGain into the second intermediate; AmbientLight and the rest are stage 3.
        const int mid_crop[4] = {0, 0, crop[2], crop[3]};
        if (C.grade == 3)
            barrier(cb, C.mid2.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        else
            barrier(cb, C.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        if (!record_grade(cb, C.mid.view, C.grade == 3 ? C.mid2.view : C.view, C.bd.view, C.sampler_lin,
                          C.mid.view, mid_crop, 2))
            return vk_fx_times_end(cb, fx), VK_NULL_HANDLE;   // no pipeline: the game's picture stands
        if (C.grade == 3) {
            // AmbientLight's field from the second intermediate: detect-high at a sixteenth, the original's
            // twelve horizontal/vertical blur pairs ping-ponging ala/alb (the field ends in ala), the mean
            // colour, then stage 3 over the intermediate with the field at binding 2 and the mean at 3.
            barrier(cb, C.mid2.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            barrier(cb, C.ala.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            record_ambient(cb, C.mid2.view, &C.ala, 0);
            for (int i = 0; i < 12; i++) {
                barrier(cb, C.ala.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                barrier(cb, C.alb.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                record_ambient(cb, C.ala.view, &C.alb, 1);
                barrier(cb, C.alb.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                        VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                barrier(cb, C.ala.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS,
                        VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                record_ambient(cb, C.alb.view, &C.ala, 2);
            }
            barrier(cb, C.ala.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            barrier(cb, C.almean.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS,
                    VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            record_ambient(cb, C.mid2.view, &C.almean, 3);
            barrier(cb, C.almean.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                    VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            if (!C.dirt_uploaded) {   // the overlay, once: staging buffer into its image, then GENERAL to sample
                barrier(cb, C.dirt_img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0,
                        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);
                VkBufferImageCopy cp = {.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                                        .imageExtent = {AMBIENT_DIRT_W, AMBIENT_DIRT_H, 1}};
                vkCmdCopyBufferToImage(cb, C.dirt_stage, C.dirt_img, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
                barrier(cb, C.dirt_img, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                        VK_ACCESS_2_TRANSFER_WRITE_BIT, CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                C.dirt_uploaded = 1;
            }
            barrier(cb, C.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            if (!record_grade(cb, C.mid2.view, C.view, C.ala.view, C.sampler_lin, C.almean.view, mid_crop, 3))
                return vk_fx_times_end(cb, fx), VK_NULL_HANDLE;
        }
    }
    // later submissions that write src wait for this read; FSR and the blit read the output
    barrier(cb, src, VK_IMAGE_LAYOUT_GENERAL, CS, 0, ALL, 0);
    barrier(cb, C.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, ALL,
            VK_ACCESS_2_MEMORY_READ_BIT);
    vk_fx_times_end(cb, fx);
    return C.img;
}

void vk_color_release(void) {
    VkCtx *c = vk_ctx();
    for (int i = 0; i < SLOTS; i++)
        if (C.src_view[i]) vkDestroyImageView(c->device, C.src_view[i], NULL), C.src_view[i] = VK_NULL_HANDLE;
    free_image(c);
    for (int g = 0; g < 4; g++)
        for (int s = 0; s < 4; s++)
            for (int d = 0; d < 2; d++)
                if (C.pipe[g][s][d]) vkDestroyPipeline(c->device, C.pipe[g][s][d], NULL);
    memset(C.pipe, 0, sizeof C.pipe);
    memset(C.pipe_failed, 0, sizeof C.pipe_failed);
    for (int i = 0; i < 2; i++)
        if (C.bpipe[i]) vkDestroyPipeline(c->device, C.bpipe[i], NULL);
    if (C.apipe) vkDestroyPipeline(c->device, C.apipe, NULL);
    if (C.dirt_view) vkDestroyImageView(c->device, C.dirt_view, NULL);
    if (C.dirt_img) vmaDestroyImage(c->vma, C.dirt_img, C.dirt_alloc);
    if (C.dirt_stage) vmaDestroyBuffer(c->vma, C.dirt_stage, C.dirt_stage_alloc);
    C.dirt_view = VK_NULL_HANDLE, C.dirt_img = VK_NULL_HANDLE, C.dirt_stage = VK_NULL_HANDLE;
    C.dirt_uploaded = C.ambient_ok = 0;
    if (C.sampler) vkDestroySampler(c->device, C.sampler, NULL);
    if (C.sampler_lin) vkDestroySampler(c->device, C.sampler_lin, NULL);
    if (C.layout) vkDestroyPipelineLayout(c->device, C.layout, NULL);
    if (C.blayout) vkDestroyPipelineLayout(c->device, C.blayout, NULL);
    if (C.dsl) vkDestroyDescriptorSetLayout(c->device, C.dsl, NULL);
    if (C.bdsl) vkDestroyDescriptorSetLayout(c->device, C.bdsl, NULL);
    C.bpipe[0] = C.bpipe[1] = VK_NULL_HANDLE, C.apipe = VK_NULL_HANDLE;
    C.sampler = VK_NULL_HANDLE, C.sampler_lin = VK_NULL_HANDLE;
    C.layout = VK_NULL_HANDLE, C.blayout = VK_NULL_HANDLE;
    C.dsl = VK_NULL_HANDLE, C.bdsl = VK_NULL_HANDLE;
    C.tried = C.ok = 0;
}
