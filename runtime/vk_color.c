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
// Depth-aware sharpening (TOTK_SHARPEN_DEPTH, 0..100, 0 = off, live): the same pass sharpens the source
// colour before the adjustments, by an amount the scene depth sets (shaders/color_grade.comp sharpen_depth:
// full near and in the middle ground, a quarter far away, none on the sky, no halo across depth edges). The
// depth is the G-buffer's R32F linear depth copied at the lighting composite (vk_color_depth_record, from
// vk_contact_exec, the point reshade_depth reads it), into an image of this file's own the present samples by
// picture coordinate; a frame with no fresh copy (a movie, the first frames) is left unsharpened, and the
// title and game menus keep the gate below, so they are never sharpened. The HUD shares the scene's depth:
// only the shader's halo limit keeps its text in check. With frame generation the generated picture sharpens
// with the latest captured depth, as its colour interpolates from that frame. On an HDR10 swapchain the PQ
// encode (vk_hdr.c) takes this pass's place and the sharpening does not run. Its GPU time is the depth copy
// (fx_times nitidez profundidad) plus a few taps inside the colour pass's own timing.
//
// Chromatic aberration (TOTK_CHROMATIC_ABERRATION) and film grain (TOTK_FILM_GRAIN), both 0..100, 0 = off
// (the default), live: the same pass's final stage splits its source fetch radially (red out, blue in, none
// at the centre, most at the corners) and lays animated monochrome grain over the finished picture
// (shaders/color_grade.comp fetch_ca and film_grain). They inherit this pass's gate, so the title and game
// menus get neither and the HUD takes both with the picture; on an HDR10 swapchain they do not run, as the
// sharpening does not. The grain's seed is a present counter advanced on every recorded present, generated
// ones included, so the pattern is new on every displayed frame. Their GPU time rides this pass's fx_times
// entry (color real / color generado). At 0 and 0, with nothing else asking, no pass is recorded. Dark
// nights (dark_nights.c) also ask for the pass: their crushed sky gradients band around the moon and the
// clouds, so the final stage adds a static triangular shadow dither of one 8-bit step (shaders/
// color_grade.comp shadow_dither), fading out by quarter tone.
//
// One compute pass (shaders/color_grade.comp) reads the crop rectangle of the game's image and writes an RGBA16F image
// of its size, which present_image then hands to FSR or the blit in place of the game's image. The HUD is part of that
// picture and is adjusted with it; the in-game menu is drawn later, straight into the swapchain image, and is not.
// The source view of slot s is destroyed when slot s records again (present_image has waited for that slot's fence);
// the output image is shared by all slots, and each frame's first barrier orders it after the previous frame's reads.
#include "vk.h"

#include <math.h>
#include <string.h>

#include "ambient_blur_spv.h"
#include "ambient_dirt.h"
#include "cfg.h"
#include "color_blur_spv.h"
#include "color_hist_spv.h"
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
    // The grade shader's pipelines by specialization (color_grade.comp GRADE/STAGE/SHARPEN/CA/GRAIN/
    // DITHER/EXPOSURE), made on first use: only the combinations a player's settings actually ask for
    // are ever built, each carrying only its own effects' code.
    VkPipeline pipe[4][4][2][2][2][2][2];   // grade 0..3 (3 awakened), stage 0..3 (3 AmbientLight)
    int pipe_failed[4][4][2][2][2][2][2];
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
    VkDescriptorSetLayout hdsl;    // the auto exposure histogram (shaders/color_hist.comp)
    VkPipelineLayout hlayout;
    VkPipeline hpipe;
    VkBuffer hist_dev[SLOTS], hist_host[SLOTS];   // per-slot histogram and its host copy, read on slot reuse
    VmaAllocation hist_dev_alloc[SLOTS], hist_host_alloc[SLOTS];
    uint32_t *hist_ptr[SLOTS];
    int hist_pending[SLOTS];       // a histogram was recorded for this slot and not yet read back
    int hist_failed;               // buffers could not be made: auto exposure stays at no correction
    float auto_stops;              // the adapted correction, in stops, smoothed towards the histogram's target
    uint64_t auto_seen_ns;         // kern_now_ns of the last adaptation step
    uint64_t auto_log_ns;          // kern_now_ns of the last auto exposure log line (bounded diagnostics)
    double auto_mean, auto_want;   // the last histogram's geometric-mean luma and the correction it asked for
    double auto_samples;           // ... and how many samples voted above the black floor
    int auto_valid;                // a histogram has been read since auto exposure was switched on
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
    int auto_exp;                  // histogram auto exposure on
    float auto_speed;              // adaptation rate, 1..100 from the setting
    float auto_comp;               // compensation in stops
    int grade;                     // COLOR_PRESET at the last read: 1 naturalfrio, 2 natural, 3 awakened, 0 plain
    int plain;                     // grade, four values, auto exposure, aberration or grain ask for the pass
    float sharpen;                 // depth-aware sharpening amount 0..0.85 (TOTK_SHARPEN_DEPTH), present-read
    float ca, grain;               // chromatic aberration and film grain 0..1 (their settings / 100)
    float dither;                  // 1 while dark nights are on: shadow dither against sky banding
    unsigned frame;                // present counter seeding the grain, advanced per recorded present
    int sharpen_wanted;            // its intensity above 0 as of the last present (vk_color_frame): the planner's gate
    unsigned sharpen_seen;         // cfg_version leída por vk_color_frame, + 1 (0: nunca)
    PlatMutex depth_lock;          // the depth image below: written by the replay, read by the present
    VkImage depth_img;             // the captured linear depth (R32F, the G-buffer's size), GENERAL between frames
    VmaAllocation depth_alloc;
    VkImageView depth_view;
    uint32_t depth_w, depth_h;
    float depth_znear, depth_zfar; // its near and far planes in metres, as the capture read them
    uint64_t depth_ns;             // kern_now_ns of the last capture (atomic); 0: none yet
    int depth_logged;              // the capture's size was logged (again on a size change)
    struct { VkImage img; VmaAllocation alloc; VkImageView view; } depth_old[8];   // retired on a size change:
    int depth_nold;                // a present may still read one, so they live until the device goes
} C = {.seen = ~0u};

static int init_pipeline_spec(VkCtx *c, const uint32_t *spv, size_t spv_size, VkPipelineLayout layout,
                              const int32_t *spec, uint32_t nspec, VkPipeline *pipe) {
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, .codeSize = spv_size,
                                   .pCode = spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) return 0;
    VkSpecializationMapEntry entries[7];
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
static VkPipeline grade_pipe(int stage, float sharpen) {
    int g = C.grade, s = stage;
    int sh = sharpen > 0.0f, ca = C.ca > 0.0f && (g == 0 || s == 2);
    int last = s != 1 && !(g == 3 && s == 2);   // grain, dither and exposure land in the final stage only
    int gr = last && C.grain > 0.0f, di = last && C.dither > 0.0f;
    int ex = last && C.auto_exp && C.auto_stops != 0.0f;
    VkPipeline *slot = &C.pipe[g][s][sh][ca][gr][di][ex];
    if (*slot || C.pipe_failed[g][s][sh][ca][gr][di][ex]) return *slot;
    int32_t spec[7] = {g, s, sh, ca, gr, di, ex};
    if (!init_pipeline_spec(vk_ctx(), color_grade_spv, sizeof color_grade_spv, C.layout, spec, 7, slot)) {
        C.pipe_failed[g][s][sh][ca][gr][di][ex] = 1;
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
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT}};   // grade 3 stage 3: the dirt overlay
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 5, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 68};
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
    if (!C.push || vkCreateDescriptorSetLayout(c->device, &dci, NULL, &C.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &C.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &C.sampler) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sl, NULL, &C.sampler_lin) != VK_SUCCESS ||
        vkCreateDescriptorSetLayout(c->device, &bdci, NULL, &C.bdsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &bli, NULL, &C.blayout) != VK_SUCCESS ||
        !init_pipeline_spec(c, color_blur_spv, sizeof color_blur_spv, C.blayout, (int32_t[]){0}, 1, &C.bpipe[0]) ||
        !init_pipeline_spec(c, color_blur_spv, sizeof color_blur_spv, C.blayout, (int32_t[]){1}, 1, &C.bpipe[1]) ||
        vkCreateDescriptorSetLayout(c->device, &hdci, NULL, &C.hdsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &hli, NULL, &C.hlayout) != VK_SUCCESS ||
        !init_pipeline(c, color_hist_spv, sizeof color_hist_spv, C.hlayout, &C.hpipe)) {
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
        int was_auto = C.auto_exp;
        C.auto_exp = cfg_bool("TOTK_COLOR_AUTO_EXPOSURE");
        C.auto_speed = (float)cfg_double("TOTK_COLOR_AUTO_EXPOSURE_SPEED");
        C.auto_comp = (float)cfg_double("TOTK_COLOR_AUTO_EXPOSURE_COMP") / 100.0f;
        if (!C.auto_exp) C.auto_stops = 0.0f, C.auto_seen_ns = 0, C.auto_valid = 0;
        if (C.auto_exp != was_auto)
            rt_log("color: auto exposure %s (speed %.0f, compensation %+.2f stops); its correction is logged "
                   "every 5 s while it adapts", C.auto_exp ? "on" : "off", C.auto_speed, C.auto_comp);
        float was_sharpen = C.sharpen;
        double sh = cfg_double("TOTK_SHARPEN_DEPTH");
        C.sharpen = (float)(sh < 0.0 ? 0.0 : sh > 100.0 ? 100.0 : sh) / 100.0f * 0.85f;
        if ((C.sharpen > 0.0f) != (was_sharpen > 0.0f))
            rt_log("color: depth-aware sharpening %s (intensity %.0f)", C.sharpen > 0.0f ? "on" : "off",
                   C.sharpen / 0.85f * 100.0f);
        float was_ca = C.ca, was_grain = C.grain;
        double ca = cfg_double("TOTK_CHROMATIC_ABERRATION"), gr = cfg_double("TOTK_FILM_GRAIN");
        C.ca = (float)(ca < 0.0 ? 0.0 : ca > 100.0 ? 100.0 : ca) / 100.0f;
        C.grain = (float)(gr < 0.0 ? 0.0 : gr > 100.0 ? 100.0 : gr) / 100.0f;
        if ((C.ca > 0.0f) != (was_ca > 0.0f))
            rt_log("color: chromatic aberration %s (intensity %.0f)", C.ca > 0.0f ? "on" : "off", C.ca * 100.0f);
        if ((C.grain > 0.0f) != (was_grain > 0.0f))
            rt_log("color: film grain %s (intensity %.0f)", C.grain > 0.0f ? "on" : "off", C.grain * 100.0f);
    }
    C.dither = dark_nights_level() ? 1.0f : 0.0f;
    C.plain = C.grade || C.adj[0] != 0.0f || C.adj[1] != 1.0f || C.adj[2] != 1.0f || C.adj[3] != 1.0f || C.auto_exp ||
              C.ca > 0.0f || C.grain > 0.0f || C.dither > 0.0f;
    return C.plain || C.sharpen > 0.0f;
}

// The sharpening's setting as of the last present, for vk_contact.c's planner (vk_ssr_frame's pattern): the
// capture is planned in replay order, a frame behind the menu change at worst, and the present reads the
// intensity itself in adjusting() above.
void vk_color_frame(void) {
    // Cacheado por cfg_version: cfg_double parseaba el número (strtod) en cada present sin cambios.
    unsigned v = cfg_version();
    if (C.sharpen_seen == v + 1) return;
    C.sharpen_seen = v + 1;
    C.sharpen_wanted = cfg_double("TOTK_SHARPEN_DEPTH") > 0.0;
}

int vk_sharpen_depth_wanted(void) { return C.sharpen_wanted; }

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
// binding 2 and the captured depth at binding 3 (the source view again when a mode does not use one).
// sharpen is the depth-aware amount for this dispatch (0: none, and the depth binding is not read). Binding 0
// takes the linear sampler: the plain texelFetch path ignores filtering, and the two texture() readers of src
// (Deband's references and the aberration's displaced red/blue) want bilinear at their fractional positions,
// as the ReShade originals sample.
static int record_grade(VkCommandBuffer cb, VkImageView src_view, VkImageView dst_view, VkImageView blur_view,
                        VkSampler blur_sampler, VkImageView depth_view, float sharpen, float znear, float zfar,
                        const int crop[4], int stage) {
    VkPipeline pipe = grade_pipe(stage, sharpen);
    if (!pipe) return 0;
    VkDescriptorImageInfo ii = {C.sampler_lin, src_view, VK_IMAGE_LAYOUT_GENERAL},
                          oi = {VK_NULL_HANDLE, dst_view, VK_IMAGE_LAYOUT_GENERAL},
                          bi = {blur_sampler, blur_view, VK_IMAGE_LAYOUT_GENERAL},
                          di = {C.sampler, depth_view, VK_IMAGE_LAYOUT_GENERAL},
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
        float exposure, sharpen, znear, zfar, ca, grain;
        uint32_t frame;
        float dither;
    } pc = {{crop[0], crop[1]},
            {crop[2], crop[3]},
            {C.adj[0], C.adj[1], C.adj[2], C.adj[3]},
            C.grade,
            stage,
            C.auto_exp ? C.auto_stops : 0.0f,
            sharpen,
            znear,
            zfar,
            stage == 0 || stage == 2 ? C.ca : 0.0f,   // the fetch split, on the stage that reads the picture
            stage == 1 || (C.grade == 3 && stage == 2) ? 0.0f : C.grain,
            C.frame,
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

// Read a finished histogram and step the correction. The correction is deliberately partial: it closes only
// 55 % of the distance from the log-average luma to a 0.38 target, ignores the first 0.12 stops of error
// (deadband, so an ordinary scene is left alone), and clamps asymmetrically to -0.35..+1.0 stops. The old
// form closed the whole distance to a 0.30 target with a symmetric stop-and-a-half clamp, so a bright field
// (geometric-mean luma around 0.45-0.60 once the sky votes) was pulled down 0.6-1.0 stops and the picture
// read far too dark; darkening is now capped at about a third of a stop while lifting a cave keeps a full
// stop. With a grade profile the histogram still reads the game's picture but the correction lands after
// the chain, which darkens shadows and mids a little, so the target rises 0.12 stops to compensate.
// Approached at the menu's speed (full swing in about 4 s at 1, 0.2 s at 100). Bins below a black floor
// (centre under 2^-6) do not vote: a log average over every pixel is dragged to the floor by shadows,
// letterbox-black and the night sky. Diagnostics are bounded: one log line every 5 s with the numbers
// behind the correction, and one when no usable histogram has arrived for 5 s, so a log says whether it acts.
static void auto_adapt(unsigned slot) {
    if (!C.hist_pending[slot] || !C.hist_ptr[slot]) return;
    C.hist_pending[slot] = 0;
    if (!C.auto_exp) return;
    double sum = 0.0, count = 0.0;
    for (int k = 16; k < 64; k++) {   // bin centres from 2^-6 up; below that is the black floor, not the scene
        double n = C.hist_ptr[slot][k];
        sum += n * (-8.0 + (k + 0.5) / 8.0), count += n;   // log2 luma of the bin's centre
    }
    uint64_t now = kern_now_ns();
    if (count < 100.0) {
        if (now - C.auto_log_ns > 5000000000ull) {
            C.auto_log_ns = now;
            rt_log("color: auto exposure: no usable histogram (%.0f samples above the black floor); "
                   "correction %+.2f stops", count, C.auto_stops);
        }
        return;
    }
    double avg = sum / count;                              // log2 of the geometric mean luma
    double target = log2(0.38) + C.auto_comp + (C.grade ? 0.12 : 0.0);
    double err = target - avg;                             // stops to the target, before the partial close
    double want = fabs(err) <= 0.12 ? 0.0 : 0.55 * err;    // deadband, then close only part of the way
    if (want > 1.0) want = 1.0;
    if (want < -0.35) want = -0.35;
    double dt = C.auto_seen_ns ? (double)(now - C.auto_seen_ns) / 1e9 : 0.0;
    C.auto_seen_ns = now;
    if (dt <= 0.0 || dt > 1.0) dt = 1.0 / 60.0;
    double rate = 0.25 + (C.auto_speed - 1.0) / 99.0 * 4.75;   // stops per second of approach, exponential
    double a = 1.0 - exp(-rate * dt);
    C.auto_stops += (float)((want - C.auto_stops) * a);
    C.auto_mean = exp2(avg), C.auto_want = want, C.auto_samples = count, C.auto_valid = 1;
    if (now - C.auto_log_ns > 5000000000ull) {
        C.auto_log_ns = now;
        rt_log("color: auto exposure: mean luma %.3f (target %.3f), wants %+.2f stops, correction %+.2f stops "
               "(%.0f samples)", C.auto_mean, exp2(target), C.auto_want, C.auto_stops, C.auto_samples);
    }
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

// The depth capture (depth_lock held): the image at the G-buffer's size, made on first use and on a size
// change. A retired image is kept until the device goes (depth_old), as vk_reshade.c keeps its own: a
// present recorded before the change may still sample it. Past the retire list's room the device waits idle
// and the retired images go; a size change is a resolution change, where that wait already happens.
static int ensure_depth(VkCtx *c, uint32_t w, uint32_t h) {
    if (C.depth_img && C.depth_w == w && C.depth_h == h) return 1;
    if (C.depth_img) {
        if (C.depth_nold == (int)(sizeof C.depth_old / sizeof *C.depth_old)) {
            vk_queue_lock();
            vkDeviceWaitIdle(c->device);
            vk_queue_unlock();
            for (int i = 0; i < C.depth_nold; i++) {
                vkDestroyImageView(c->device, C.depth_old[i].view, NULL);
                vmaDestroyImage(c->vma, C.depth_old[i].img, C.depth_old[i].alloc);
            }
            C.depth_nold = 0;
        }
        C.depth_old[C.depth_nold].img = C.depth_img;
        C.depth_old[C.depth_nold].alloc = C.depth_alloc;
        C.depth_old[C.depth_nold].view = C.depth_view;
        C.depth_nold++;
        C.depth_img = VK_NULL_HANDLE, C.depth_view = VK_NULL_HANDLE, C.depth_w = C.depth_h = 0;
        __atomic_store_n(&C.depth_ns, 0, __ATOMIC_RELEASE);   // the new image holds nothing until its first copy
    }
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R32_SFLOAT, .extent = {w, h, 1}, .mipLevels = 1, .arrayLayers = 1,
                            .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    if (vmaCreateImage(c->vma, &ii, &ai, &C.depth_img, &C.depth_alloc, NULL) != VK_SUCCESS) {
        C.depth_img = VK_NULL_HANDLE;
        return 0;
    }
    VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = C.depth_img,
                                .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R32_SFLOAT,
                                .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
    if (vkCreateImageView(c->device, &vi, NULL, &C.depth_view) != VK_SUCCESS) {
        vmaDestroyImage(c->vma, C.depth_img, C.depth_alloc);
        C.depth_img = VK_NULL_HANDLE, C.depth_view = VK_NULL_HANDLE;
        return 0;
    }
    C.depth_w = w, C.depth_h = h, C.depth_logged = 0;
    return 1;
}

// The frame's linear depth into the capture image, recorded in replay order at the lighting composite
// (vk_contact_exec), where the depth is final for the frame: a plain image copy, no shader of its own. The
// present's sharpening samples it by picture coordinate; the barriers order the copy against the presents
// that read the image on the same queue, whichever submission lands first, so a present can sharpen with
// the depth of the frame beside its own but never with a half-written copy.
void vk_color_depth_record(VkExec *ex, const VkExecJob *j) {
    if (!j->depth.image || !j->depth.width || !j->depth.height || !(j->pc[2] > 1.0f)) return;
    VkCtx *c = vk_ctx();
    plat_mutex_lock(&C.depth_lock);
    int ok = ensure_depth(c, j->depth.width, j->depth.height);
    VkImage dst = C.depth_img;
    int log = ok && !C.depth_logged;
    if (log) C.depth_logged = 1;
    plat_mutex_unlock(&C.depth_lock);
    if (!ok) return;
    if (log)
        rt_log("color: depth-aware sharpening capturing the linear depth %ux%u (far plane %g m)", j->depth.width,
               j->depth.height, j->pc[2]);
    vk_exec_barrier(ex);   // the linear depth's writes done, and it back in GENERAL (see vk_contact_exec)
    VkCommandBuffer cb = ex->cb;
    VkFxTime fx = vk_fx_times_begin(cb, VK_FX_SHARPEN_DEPTH);
    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    barrier(cb, dst, VK_IMAGE_LAYOUT_GENERAL, ALL, 0, VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT);
    VkImageCopy copy = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                        .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1},
                        .extent = {j->depth.width, j->depth.height, 1}};
    vkCmdCopyImage(cb, j->depth.image, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &copy);
    barrier(cb, dst, VK_IMAGE_LAYOUT_GENERAL, VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
            ALL, VK_ACCESS_2_MEMORY_READ_BIT);
    vk_fx_times_end(cb, fx);
    plat_mutex_lock(&C.depth_lock);
    if (C.depth_img == dst) {   // a size change since the copy was recorded retires it; its depth is not current
        C.depth_znear = j->znear, C.depth_zfar = j->pc[2];
        __atomic_store_n(&C.depth_ns, kern_now_ns(), __ATOMIC_RELEASE);
    }
    plat_mutex_unlock(&C.depth_lock);
    ex->recorded += 4;
}

VkImage vk_color_record(VkCommandBuffer cb, unsigned slot, VkImage src, VkFormat fmt, const int crop[4], int generated) {
    // No colour pass over the title or a game menu (menu_cursor.c menu_fx_blocked, as vk_contact.c's gate):
    // the menu keeps the game's own colours, and the pass returns with play. Auto exposure neither records
    // nor adapts there.
    if (menu_fx_blocked() || !adjusting()) return VK_NULL_HANDLE;
    // The sharpening's depth, when a fresh capture exists: older than 150 ms it belongs to another scene (a
    // movie, a load), and sharpening by it would weight the picture by a depth it does not have.
    VkImage depth_img = VK_NULL_HANDLE;
    VkImageView depth_view = VK_NULL_HANDLE;
    float depth_znear = 0.0f, depth_zfar = 1.0f;
    if (C.sharpen > 0.0f) {
        plat_mutex_lock(&C.depth_lock);
        uint64_t ns = __atomic_load_n(&C.depth_ns, __ATOMIC_ACQUIRE);
        if (C.depth_view && ns && kern_now_ns() - ns < 150000000ull) {
            depth_img = C.depth_img, depth_view = C.depth_view;
            depth_znear = C.depth_znear, depth_zfar = C.depth_zfar;
        }
        plat_mutex_unlock(&C.depth_lock);
    }
    if (!C.plain && !depth_view) return VK_NULL_HANDLE;   // sharpening alone, and no depth to sharpen by yet
    VkCtx *c = vk_ctx();
    if (!C.tried) init(c);
    if (!C.ok || !ensure_image(c, (uint32_t)crop[2], (uint32_t)crop[3])) return VK_NULL_HANDLE;
    if (C.grade == 3 && !C.ambient_ok) C.grade = 2;   // init_ambient logged it; natural stands in
    slot %= SLOTS;
    auto_adapt(slot);   // this slot's fence was waited for: its histogram, if any, is finished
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
    C.frame++;   // the grain's seed: a new pattern on every recorded present, generated ones included
    int do_hist = C.auto_exp && !generated && ensure_hist(c, slot);
    VkFxTime fx = vk_fx_times_begin(cb, generated ? VK_FX_COLOR_GENERATED : VK_FX_COLOR_REAL);
    const VkPipelineStageFlags2 ALL = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    // the game's writes to src are visible; last frame's reads of the output are done (UNDEFINED: its old content goes)
    barrier(cb, src, VK_IMAGE_LAYOUT_GENERAL, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    if (depth_view)   // the capture copy's write visible to the sharpening's reads
        barrier(cb, depth_img, VK_IMAGE_LAYOUT_GENERAL, ALL, VK_ACCESS_2_MEMORY_WRITE_BIT, CS,
                VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    if (do_hist) record_hist(cb, slot, C.src_view[slot], crop);
    if (C.grade == 0) {
        barrier(cb, C.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        if (!record_grade(cb, C.src_view[slot], C.view, C.src_view[slot], C.sampler,
                          depth_view ? depth_view : C.src_view[slot], depth_view ? C.sharpen : 0.0f, depth_znear,
                          depth_zfar, crop, 0))
            return vk_fx_times_end(cb, fx), VK_NULL_HANDLE;   // no pipeline: the game's picture stands
    } else {
        // stage 1 into the intermediate, the cascade over its luma (unless this generated present reuses the
        // previous real frame's), stage 2 into the output
        barrier(cb, C.mid.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        if (!record_grade(cb, C.src_view[slot], C.mid.view, C.src_view[slot], C.sampler, C.src_view[slot], 0.0f,
                          0.0f, 1.0f, crop, 1))   // stage 1 never sharpens: stage 2 does, over its result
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
        // corner in the game's image (the aberration's displaced fetch and the sharpening's neighbours are
        // the readers that notice; the plain centre fetch read shifted, or out of bounds, before). Grade 3
        // stops at LiftGammaGain into the second intermediate; AmbientLight and the rest are stage 3.
        const int mid_crop[4] = {0, 0, crop[2], crop[3]};
        if (C.grade == 3)
            barrier(cb, C.mid2.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        else
            barrier(cb, C.img, VK_IMAGE_LAYOUT_UNDEFINED, ALL, 0, CS, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        if (!record_grade(cb, C.mid.view, C.grade == 3 ? C.mid2.view : C.view, C.bd.view, C.sampler_lin,
                          depth_view ? depth_view : C.mid.view, depth_view ? C.sharpen : 0.0f, depth_znear,
                          depth_zfar, mid_crop, 2))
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
            if (!record_grade(cb, C.mid2.view, C.view, C.ala.view, C.sampler_lin, C.almean.view, 0.0f, 0.0f,
                              1.0f, mid_crop, 3))
                return vk_fx_times_end(cb, fx), VK_NULL_HANDLE;
        }
    }
    // later submissions that write src wait for this read; FSR and the blit read the output
    barrier(cb, src, VK_IMAGE_LAYOUT_GENERAL, CS, 0, ALL, 0);
    if (depth_view)   // and the next capture's copy waits for the sharpening's reads
        barrier(cb, depth_img, VK_IMAGE_LAYOUT_GENERAL, CS, 0, ALL, 0);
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
    plat_mutex_lock(&C.depth_lock);
    if (C.depth_view) vkDestroyImageView(c->device, C.depth_view, NULL);
    if (C.depth_img) vmaDestroyImage(c->vma, C.depth_img, C.depth_alloc);
    for (int i = 0; i < C.depth_nold; i++) {
        vkDestroyImageView(c->device, C.depth_old[i].view, NULL);
        vmaDestroyImage(c->vma, C.depth_old[i].img, C.depth_old[i].alloc);
    }
    C.depth_img = VK_NULL_HANDLE, C.depth_view = VK_NULL_HANDLE, C.depth_w = C.depth_h = 0, C.depth_nold = 0;
    C.depth_logged = 0;
    __atomic_store_n(&C.depth_ns, 0, __ATOMIC_RELEASE);
    plat_mutex_unlock(&C.depth_lock);
    for (int g = 0; g < 4; g++)
        for (int s = 0; s < 4; s++)
            for (int a = 0; a < 2; a++)
                for (int b = 0; b < 2; b++)
                    for (int d = 0; d < 2; d++)
                        for (int e = 0; e < 2; e++)
                            for (int f = 0; f < 2; f++)
                                if (C.pipe[g][s][a][b][d][e][f])
                                    vkDestroyPipeline(c->device, C.pipe[g][s][a][b][d][e][f], NULL);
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
    if (C.hlayout) vkDestroyPipelineLayout(c->device, C.hlayout, NULL);
    if (C.dsl) vkDestroyDescriptorSetLayout(c->device, C.dsl, NULL);
    if (C.bdsl) vkDestroyDescriptorSetLayout(c->device, C.bdsl, NULL);
    if (C.hdsl) vkDestroyDescriptorSetLayout(c->device, C.hdsl, NULL);
    C.bpipe[0] = C.bpipe[1] = VK_NULL_HANDLE, C.hpipe = VK_NULL_HANDLE, C.apipe = VK_NULL_HANDLE;
    C.sampler = VK_NULL_HANDLE, C.sampler_lin = VK_NULL_HANDLE;
    C.layout = VK_NULL_HANDLE, C.blayout = VK_NULL_HANDLE, C.hlayout = VK_NULL_HANDLE;
    C.dsl = VK_NULL_HANDLE, C.bdsl = VK_NULL_HANDLE, C.hdsl = VK_NULL_HANDLE;
    C.hist_failed = 0, C.auto_stops = 0.0f, C.auto_seen_ns = 0;
    C.tried = C.ok = 0;
}
