// Colour adjustment on the present (vk_color.h): brightness, contrast, saturation and gamma of the game's picture, after
// the game and before the FSR 1 pass or the blit scale it to the window. Settings TOTK_COLOR_BRIGHTNESS (-30..30, %
// added), TOTK_COLOR_CONTRAST and TOTK_COLOR_SATURATION (%, 100 = unchanged) and TOTK_COLOR_GAMMA (exponent, 1 =
// unchanged), read when the settings change; the menu's colour profiles only write these four. At the default values
// nothing is recorded and the present is what it was. Design and preset values: STS78721's colour profiles (issue #136).
//
// Fork addition: the awakened profile (COLOR_PRESET = awakened) records the pass even at the default four values and
// sets the grade flag in the push constants, which makes the shader run the baked-in Awakened chain around the four
// adjustments (see shaders/color_grade.comp).
//
// Fork addition: the naturalfrio profile (COLOR_PRESET = naturalfrio) runs the Natural Frio chain of
// shaders/color_grade.comp, whose Clarity needs a blurred luma of the picture after its Deband and Technicolor2.
// That mode records in stages: the grade shader's stage 1 into an intermediate image, four separable blur passes
// (shaders/color_blur.comp) at half, half, quarter and quarter size into r16f images, and the grade shader's
// stage 2 from the intermediate and the blurred luma into the output. The other modes keep the single dispatch.
// With frame generation the generated picture's present reuses the blurred luma the previous real frame's present
// computed (the generated picture interpolates from that frame, and Clarity's contrast is a soft local effect), so
// its cascade does not run; the real frame's present, recorded and submitted after it on the same queue, is the one
// that rewrites the luma images, and its first cascade barrier orders that after the generated picture's reads.
//
// One compute pass (shaders/color_grade.comp) reads the crop rectangle of the game's image and writes an RGBA16F image
// of its size, which present_image then hands to FSR or the blit in place of the game's image. The HUD is part of that
// picture and is adjusted with it; the in-game menu is drawn later, straight into the swapchain image, and is not.
// The source view of slot s is destroyed when slot s records again (present_image has waited for that slot's fence);
// the output image is shared by all slots, and each frame's first barrier orders it after the previous frame's reads.
#include "vk.h"

#include <math.h>
#include <string.h>

#include "cfg.h"
#include "color_blur_spv.h"
#include "color_cas_spv.h"
#include "color_hist_spv.h"
#include "color_grade_spv.h"
#include "host.h"
#include "input.h"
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
    VkPipeline pipe;
    VkSampler sampler;
    VkSampler sampler_lin;         // the spatial effects sample with this one
    VkDescriptorSetLayout bdsl;    // the blur cascade (grade mode 2)
    VkPipelineLayout blayout;
    VkPipeline bpipe;
    VkDescriptorSetLayout cdsl;    // CAS sharpening after the grade (shaders/color_cas.comp)
    VkPipelineLayout clayout;
    VkPipeline cpipe;
    VkDescriptorSetLayout hdsl;    // the auto exposure histogram (shaders/color_hist.comp)
    VkPipelineLayout hlayout;
    VkPipeline hpipe;
    CImg cas;                      // the sharpened picture, when CAS is on
    VkBuffer hist_dev[SLOTS], hist_host[SLOTS];   // per-slot histogram and its host copy, read on slot reuse
    VmaAllocation hist_dev_alloc[SLOTS], hist_host_alloc[SLOTS];
    uint32_t *hist_ptr[SLOTS];
    int hist_pending[SLOTS];       // a histogram was recorded for this slot and not yet read back
    int hist_failed;               // buffers could not be made: auto exposure stays at no correction
    float auto_stops;              // the adapted correction, in stops, smoothed towards the histogram's target
    uint64_t auto_seen_ns;         // kern_now_ns of the last adaptation step
    VkImage img;                   // the adjusted picture, RGBA16F at the crop size
    VmaAllocation alloc;
    VkImageView view;
    uint32_t w, h;
    CImg mid, ba, bb, bc, bd;      // grade mode 2: the intermediate and the blurred luma at half, half, quarter, quarter
    int luma_valid;                // bd holds a finished blurred luma a generated present may reuse
    int luma_crop[4];              // the crop rectangle that luma was computed for
    unsigned luma_seen;            // cfg_version when it was computed (a settings change retires it)
    VkImageView src_view[SLOTS];   // the source view each slot's last frame read
    unsigned seen;                 // cfg_version the values below were read at
    float adj[4];                  // brightness (added), contrast, saturation, gamma
    float grade2[4];               // exposure (stops), highlights, shadows, hue (radians)
    float cas_sharp;              // CAS strength 0..1
    int auto_exp;                  // histogram auto exposure on
    float auto_speed;              // adaptation rate, 1..100 from the setting
    float auto_comp;               // compensation in stops
    int grade;                     // COLOR_PRESET at the last read: 1 awakened, 2 naturalfrio
} C = {.seen = ~0u};

static int init_pipeline(VkCtx *c, const uint32_t *spv, size_t spv_size, VkPipelineLayout layout, VkPipeline *pipe) {
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_size,
                                   .pCode = spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) return 0;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"},
                                      .layout = layout};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    return r == VK_SUCCESS;
}

static int init(VkCtx *c) {
    C.tried = 1;
    C.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    VkDescriptorSetLayoutBinding b[3] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 3, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 64};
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
    VkDescriptorSetLayoutBinding hb[2] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo hdci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                            .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                            .bindingCount = 2, .pBindings = hb};
    VkPushConstantRange hpr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo hli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                      .pSetLayouts = &C.hdsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &hpr};
    VkPushConstantRange cpr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo cli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                      .pSetLayouts = &C.cdsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &cpr};
    if (!C.push || vkCreateDescriptorSetLayout(c->device, &dci, NULL, &C.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &C.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &C.sampler) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sl, NULL, &C.sampler_lin) != VK_SUCCESS ||
        vkCreateDescriptorSetLayout(c->device, &bdci, NULL, &C.bdsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &bli, NULL, &C.blayout) != VK_SUCCESS ||
        !init_pipeline(c, color_grade_spv, sizeof color_grade_spv, C.layout, &C.pipe) ||
        !init_pipeline(c, color_blur_spv, sizeof color_blur_spv, C.blayout, &C.bpipe) ||
        vkCreateDescriptorSetLayout(c->device, &bdci, NULL, &C.cdsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &cli, NULL, &C.clayout) != VK_SUCCESS ||
        !init_pipeline(c, color_cas_spv, sizeof color_cas_spv, C.clayout, &C.cpipe) ||
        vkCreateDescriptorSetLayout(c->device, &hdci, NULL, &C.hdsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &hli, NULL, &C.hlayout) != VK_SUCCESS ||
        !init_pipeline(c, color_hist_spv, sizeof color_hist_spv, C.hlayout, &C.hpipe)) {
        rt_log("vk: colour adjustment off: its pipeline could not be created");
        return 0;
    }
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
    free_cimg(c, &C.cas);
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
        C.grade = !strcmp(p, "awakened") ? 1 : !strcmp(p, "naturalfrio") ? 2 : 0;
        C.grade2[0] = (float)cfg_double("TOTK_COLOR_EXPOSURE") / 100.0f;
        C.grade2[1] = (float)cfg_double("TOTK_COLOR_HIGHLIGHTS") / 100.0f;
        C.grade2[2] = (float)cfg_double("TOTK_COLOR_SHADOWS") / 100.0f;
        C.grade2[3] = (float)cfg_double("TOTK_COLOR_HUE") * 0.01745329252f;
        C.cas_sharp = (float)cfg_double("TOTK_COLOR_CAS") / 100.0f;
        C.auto_exp = cfg_bool("TOTK_COLOR_AUTO_EXPOSURE");
        C.auto_speed = (float)cfg_double("TOTK_COLOR_AUTO_EXPOSURE_SPEED");
        C.auto_comp = (float)cfg_double("TOTK_COLOR_AUTO_EXPOSURE_COMP") / 100.0f;
        if (!C.auto_exp) C.auto_stops = 0.0f, C.auto_seen_ns = 0;
    }
    return C.grade || C.adj[0] != 0.0f || C.adj[1] != 1.0f || C.adj[2] != 1.0f || C.adj[3] != 1.0f ||
           C.grade2[0] != 0.0f || C.grade2[1] != 0.0f || C.grade2[2] != 0.0f || C.grade2[3] != 0.0f ||
           C.cas_sharp > 0.0f || C.auto_exp;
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

// One dispatch of the grade shader: src sampled at binding 0, dst stored at binding 1, the blurred luma at
// binding 2 (the source view again when the mode does not use it). neutral writes the picture through
// unchanged (the menu's CAS-only pass, vk_color_record): no adjustments, no preset chain, no auto exposure.
static void record_grade(VkCommandBuffer cb, VkImageView src_view, VkImageView dst_view, VkImageView blur_view,
                         VkSampler blur_sampler, const int crop[4], int stage, int neutral) {
    VkDescriptorImageInfo ii = {C.sampler, src_view, VK_IMAGE_LAYOUT_GENERAL},
                          oi = {VK_NULL_HANDLE, dst_view, VK_IMAGE_LAYOUT_GENERAL},
                          bi = {blur_sampler, blur_view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[3] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &bi}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.pipe);
    rec_push(C.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.layout, 0, 3, w);
    struct { int32_t offset[2], size[2]; float adj[4]; int32_t grade, stage; float grade2[4]; } pc = {
        {crop[0], crop[1]},
        {crop[2], crop[3]},
        {neutral ? 0.0f : C.adj[0], neutral ? 1.0f : C.adj[1], neutral ? 1.0f : C.adj[2],
         neutral ? 1.0f : C.adj[3]},
        neutral ? 0 : C.grade,
        stage,
        {neutral ? 0.0f : C.grade2[0] + (C.auto_exp ? C.auto_stops : 0.0f), neutral ? 0.0f : C.grade2[1],
         neutral ? 0.0f : C.grade2[2], neutral ? 0.0f : C.grade2[3]}};
    vkCmdPushConstants(cb, C.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, ((uint32_t)crop[2] + 7) / 8, ((uint32_t)crop[3] + 7) / 8, 1);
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
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.bpipe);
    rec_push(C.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.blayout, 0, 2, w);
    struct { int32_t size[2]; float step[2]; int32_t luma_in, pad[3]; } pc = {
        {(int32_t)out->w, (int32_t)out->h}, {step_x, step_y}, luma_in, {0, 0, 0}};
    vkCmdPushConstants(cb, C.blayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, (out->w + 7) / 8, (out->h + 7) / 8, 1);
}


// Auto exposure: the histogram of a real frame is recorded into the slot's device buffer and copied to its
// host buffer; when the slot records again its fence has been waited for, so the counts are safe to read and
// the correction adapts towards the target from them. Generated presents neither record nor adapt: they
// interpolate from the previous real frame and take its correction.
#define HIST_BYTES (64 * sizeof(uint32_t))

static int ensure_hist(VkCtx *c, unsigned slot) {
    if (C.hist_dev[slot] && C.hist_host[slot] && C.hist_ptr[slot]) return 1;
    if (C.hist_failed) return 0;
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, .size = HIST_BYTES,
                             .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateBuffer(c->vma, &bi, &ai, &C.hist_dev[slot], &C.hist_dev_alloc[slot], NULL) != VK_SUCCESS)
        goto fail;
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo hi = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
                                  .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT |
                                           VMA_ALLOCATION_CREATE_MAPPED_BIT};
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &hi, &C.hist_host[slot], &C.hist_host_alloc[slot], &info) != VK_SUCCESS ||
        !info.pMappedData)
        goto fail;
    C.hist_ptr[slot] = info.pMappedData;
    return 1;
fail:
    C.hist_failed = 1;
    rt_log("vk: auto exposure off: its histogram buffers could not be created");
    return 0;
}

// Read a finished histogram and step the correction: log-average luma against a 0.30 target, the correction
// clamped to a stop either way, approached at the menu's speed (full swing in about 4 s at 1, 0.2 s at 100).
static void auto_adapt(unsigned slot) {
    if (!C.hist_pending[slot] || !C.hist_ptr[slot]) return;
    C.hist_pending[slot] = 0;
    if (!C.auto_exp) return;
    double sum = 0.0, count = 0.0;
    for (int k = 0; k < 64; k++) {
        double n = C.hist_ptr[slot][k];
        sum += n * (-8.0 + (k + 0.5) / 8.0), count += n;   // log2 luma of the bin's centre
    }
    if (count < 100.0) return;
    double avg = sum / count;                              // log2 of the geometric mean luma
    double target = log2(0.30) + C.auto_comp;              // compensation in stops shifts the target
    double want = target - avg;
    if (want > 1.0) want = 1.0;
    if (want < -1.0) want = -1.0;
    uint64_t now = kern_now_ns();
    double dt = C.auto_seen_ns ? (double)(now - C.auto_seen_ns) / 1e9 : 0.0;
    C.auto_seen_ns = now;
    if (dt <= 0.0 || dt > 1.0) dt = 1.0 / 60.0;
    double rate = 0.25 + (C.auto_speed - 1.0) / 99.0 * 4.75;   // stops per second of approach, exponential
    double a = 1.0 - exp(-rate * dt);
    C.auto_stops += (float)((want - C.auto_stops) * a);
}

static void record_hist(VkCommandBuffer cb, unsigned slot, VkImageView src_view, const int crop[4]) {
    vkCmdFillBuffer(cb, C.hist_dev[slot], 0, HIST_BYTES, 0);
    VkBufferMemoryBarrier2 bb = {.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                                 .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                 .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                 .dstStageMask = CS, .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                 .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                 .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                 .buffer = C.hist_dev[slot], .size = HIST_BYTES};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .bufferMemoryBarrierCount = 1,
                          .pBufferMemoryBarriers = &bb};
    vkCmdPipelineBarrier2(cb, &d);
    VkDescriptorImageInfo ii = {C.sampler, src_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo bi = {C.hist_dev[slot], 0, HIST_BYTES};
    VkWriteDescriptorSet w[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.hpipe);
    rec_push(C.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.hlayout, 0, 2, w);
    struct { int32_t offset[2], size[2]; } pc = {{crop[0], crop[1]}, {crop[2], crop[3]}};
    vkCmdPushConstants(cb, C.hlayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, ((uint32_t)crop[2] / 4 + 7) / 8, ((uint32_t)crop[3] / 4 + 7) / 8, 1);
    bb.srcStageMask = CS, bb.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
    bb.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT, bb.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier2(cb, &d);
    VkBufferCopy copy = {0, 0, HIST_BYTES};
    vkCmdCopyBuffer(cb, C.hist_dev[slot], C.hist_host[slot], 1, &copy);
    // the host read on slot reuse is ordered by that slot's fence, as the source view's life is
    VkBufferMemoryBarrier2 hb = {.sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
                                 .srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT,
                                 .srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                 .dstStageMask = VK_PIPELINE_STAGE_2_HOST_BIT,
                                 .dstAccessMask = VK_ACCESS_2_HOST_READ_BIT,
                                 .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                 .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                 .buffer = C.hist_host[slot], .size = HIST_BYTES};
    VkDependencyInfo hd = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .bufferMemoryBarrierCount = 1,
                           .pBufferMemoryBarriers = &hb};
    vkCmdPipelineBarrier2(cb, &hd);
    C.hist_pending[slot] = 1;
}

// CAS over the graded picture into C.cas (shaders/color_cas.comp).
static void record_cas(VkCommandBuffer cb, const int crop[4]) {
    VkDescriptorImageInfo ii = {C.sampler, C.view, VK_IMAGE_LAYOUT_GENERAL},
                          oi = {VK_NULL_HANDLE, C.cas.view, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[2] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.cpipe);
    rec_push(C.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.clayout, 0, 2, w);
    struct { int32_t size[2]; float sharp, pad; } pc = {{crop[2], crop[3]}, C.cas_sharp, 0.0f};
    vkCmdPushConstants(cb, C.clayout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, &pc);
    vkCmdDispatch(cb, ((uint32_t)crop[2] + 7) / 8, ((uint32_t)crop[3] + 7) / 8, 1);
}

VkImage vk_color_record(VkCommandBuffer cb, unsigned slot, VkImage src, VkFormat fmt, const int crop[4], int generated) {
    // No grade over the title or a game menu (menu_cursor.c menu_fx_blocked, as vk_contact.c's gate): the menu
    // keeps the game's own colours, and the grade returns with play. In a game menu CAS alone stays, like SMAA
    // and the sharp HUD, which the gate never blocked either: the character the inventory draws is part of the
    // scene picture at the scene's own size (its camera is off-centre, vk_dlaa.c cam_offset), beside menu text
    // drawn at the output size, so with the world's sharpening switched off at the menu door the model alone
    // read as a lower-resolution render. In a menu the grade dispatch runs neutral (record_grade) and only CAS
    // applies; auto exposure neither records nor adapts there. The title keeps nothing at all
    // (menu_cursor.c menu_title_open): no scene character stands beside its text, and its picture is the
    // game's own, so CAS stays off there and this pass records nothing.
    int menu = menu_fx_blocked();
    if (menu && menu_title_open()) return VK_NULL_HANDLE;
    if (!adjusting() || (menu && C.cas_sharp <= 0.0f)) return VK_NULL_HANDLE;   // adjusting() re-reads CAS first
    if (menu) {
        static int logged;
        if (!logged)
            logged = 1, rt_log("color: CAS %.0f %% over a game menu at %dx%d (grade off there, sharpening kept)",
                               C.cas_sharp * 100.0f, crop[2], crop[3]);
    }
    VkCtx *c = vk_ctx();
    if (!C.tried) init(c);
    if (!C.ok || !ensure_image(c, (uint32_t)crop[2], (uint32_t)crop[3])) return VK_NULL_HANDLE;
    slot %= SLOTS;
    if (!menu) auto_adapt(slot);   // this slot's fence was waited for: its histogram, if any, is finished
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
    int reuse_luma = !menu && C.grade == 2 && generated && C.luma_valid && C.luma_seen == C.seen &&
                     !memcmp(C.luma_crop, crop, sizeof C.luma_crop);
    if (!menu && C.grade == 2) {
        uint32_t hw = w / 2 ? w / 2 : 1, hh = h / 2 ? h / 2 : 1, qw = w / 4 ? w / 4 : 1, qh = h / 4 ? h / 4 : 1;
        if (!ensure_cimg(c, &C.mid, w, h, VK_FORMAT_R16G16B16A16_SFLOAT) ||
            (!reuse_luma && (!ensure_cimg(c, &C.ba, hw, hh, VK_FORMAT_R16_SFLOAT) ||
                             !ensure_cimg(c, &C.bb, hw, hh, VK_FORMAT_R16_SFLOAT) ||
                             !ensure_cimg(c, &C.bc, qw, qh, VK_FORMAT_R16_SFLOAT))) ||
            !ensure_cimg(c, &C.bd, qw, qh, VK_FORMAT_R16_SFLOAT))
            return VK_NULL_HANDLE;
    }
    int do_hist = !menu && C.auto_exp && !generated && ensure_hist(c, slot);
    int do_cas = C.cas_sharp > 0.0f && ensure_cimg(c, &C.cas, w, h, VK_FORMAT_R16G16B16A16_SFLOAT);
    VkFxTime fx = vk_fx_times_begin(cb, generated ? VK_FX_COLOR_GENERATED : VK_FX_COLOR_REAL);
    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    // the game's writes to src are visible; last frame's reads of the output are done (UNDEFINED: its old content goes)
    barrier(cb, src, VK_IMAGE_LAYOUT_GENERAL, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    if (do_hist) record_hist(cb, slot, C.src_view[slot], crop);
    if (menu || C.grade != 2) {
        barrier(cb, C.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        record_grade(cb, C.src_view[slot], C.view, C.src_view[slot], C.sampler, crop, 0, menu);
    } else {
        // stage 1 into the intermediate, the cascade over its luma (unless this generated present reuses the
        // previous real frame's), stage 2 into the output
        barrier(cb, C.mid.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        record_grade(cb, C.src_view[slot], C.mid.view, C.src_view[slot], C.sampler, crop, 1, 0);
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
        barrier(cb, C.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        record_grade(cb, C.mid.view, C.view, C.bd.view, C.sampler_lin, crop, 2, 0);
    }
    VkImage out = C.img;
    if (do_cas) {
        barrier(cb, C.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        barrier(cb, C.cas.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        record_cas(cb, crop);
        barrier(cb, C.cas.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, ALL,
                VK_ACCESS_2_MEMORY_READ_BIT);
        out = C.cas.img;
    }
    // later submissions that write src wait for this read; FSR and the blit read the output
    barrier(cb, src, VK_IMAGE_LAYOUT_GENERAL, CS, 0, ALL, 0);
    if (!do_cas)
        barrier(cb, C.img, VK_IMAGE_LAYOUT_GENERAL, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT, ALL,
                VK_ACCESS_2_MEMORY_READ_BIT);
    vk_fx_times_end(cb, fx);
    return out;
}

void vk_color_release(void) {
    VkCtx *c = vk_ctx();
    for (int i = 0; i < SLOTS; i++)
        if (C.src_view[i]) vkDestroyImageView(c->device, C.src_view[i], NULL), C.src_view[i] = VK_NULL_HANDLE;
    free_image(c);
    if (C.pipe) vkDestroyPipeline(c->device, C.pipe, NULL);
    if (C.bpipe) vkDestroyPipeline(c->device, C.bpipe, NULL);
    if (C.cpipe) vkDestroyPipeline(c->device, C.cpipe, NULL);
    if (C.hpipe) vkDestroyPipeline(c->device, C.hpipe, NULL);
    for (int i = 0; i < SLOTS; i++) {
        if (C.hist_dev[i]) vmaDestroyBuffer(c->vma, C.hist_dev[i], C.hist_dev_alloc[i]);
        if (C.hist_host[i]) vmaDestroyBuffer(c->vma, C.hist_host[i], C.hist_host_alloc[i]);
        C.hist_dev[i] = C.hist_host[i] = VK_NULL_HANDLE, C.hist_ptr[i] = NULL, C.hist_pending[i] = 0;
    }
    if (C.sampler) vkDestroySampler(c->device, C.sampler, NULL);
    if (C.sampler_lin) vkDestroySampler(c->device, C.sampler_lin, NULL);
    if (C.layout) vkDestroyPipelineLayout(c->device, C.layout, NULL);
    if (C.blayout) vkDestroyPipelineLayout(c->device, C.blayout, NULL);
    if (C.clayout) vkDestroyPipelineLayout(c->device, C.clayout, NULL);
    if (C.hlayout) vkDestroyPipelineLayout(c->device, C.hlayout, NULL);
    if (C.dsl) vkDestroyDescriptorSetLayout(c->device, C.dsl, NULL);
    if (C.bdsl) vkDestroyDescriptorSetLayout(c->device, C.bdsl, NULL);
    if (C.cdsl) vkDestroyDescriptorSetLayout(c->device, C.cdsl, NULL);
    if (C.hdsl) vkDestroyDescriptorSetLayout(c->device, C.hdsl, NULL);
    C.pipe = VK_NULL_HANDLE, C.bpipe = VK_NULL_HANDLE, C.cpipe = VK_NULL_HANDLE, C.hpipe = VK_NULL_HANDLE;
    C.sampler = VK_NULL_HANDLE, C.sampler_lin = VK_NULL_HANDLE;
    C.layout = VK_NULL_HANDLE, C.blayout = VK_NULL_HANDLE, C.clayout = VK_NULL_HANDLE, C.hlayout = VK_NULL_HANDLE;
    C.dsl = VK_NULL_HANDLE, C.bdsl = VK_NULL_HANDLE, C.cdsl = VK_NULL_HANDLE, C.hdsl = VK_NULL_HANDLE;
    C.hist_failed = 0, C.auto_stops = 0.0f, C.auto_seen_ns = 0;
    C.tried = C.ok = 0;
}
