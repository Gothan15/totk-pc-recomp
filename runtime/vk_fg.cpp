// AMD FSR 3 frame generation (frame_gen = fsr3): the FidelityFX SDK 1.1.4's frame interpolation and optical flow
// (third_party/FidelityFX, MIT) on its Vulkan backend, driven directly instead of through the SDK's frame
// interpolation swapchain (Windows only, and it would own the present).
//
// Ported from Savage Wind (https://github.com/Revivedx/SavageWindRecomp @ bf6146c14c37fee8781a601e5a544b93dff6d75e,
// MIT), runtime/nvn/vulkan/framegen.cpp: the blob lookup, the backend set-up, the contexts as it makes them (what the
// SDK's ffx-api provider, ffx_provider_framegeneration.cpp, does: a shared backend context for the resources the two
// effects exchange, the optical flow context and the frame interpolation context on a second backend interface) and
// the parameters of fg_dispatch's three calls; its exec.c vk_fg_generate for the camera, the cut test and the HUD-less
// copy's encoding.
//
// Per frame, all in the replay's command buffers (vk_dlaa.c finds the places; with replay workers steps 1 and 2 go
// into the chunks that hold their places, one after the other, and step 3 follows the last chunk, so the state below
// is only ever used by one thread at a time):
// 1. vk_fg_prepare at the scene's end: the SDK dilates the scene's depth and the camera motion vectors (made there by
//    vk_dlaa.c mv_pass, at the scene's size), and reconstructs the previous frame's depth from them. With a scene
//    upscaler (FSR 3.1, FSR 4; not beside DLSS yet, vk_dlaa_frame) it runs where the upscaler does, on the upscaler's
//    depth and motion vectors, and the pictures of steps 2 and 3 are the upscaled ones.
// 2. vk_fg_hudless before the HUD's first draw: the game's float picture, drawn texel for texel into an
//    R8G8B8A8_SRGB colour attachment (hudless_draw: the colour output encodes and rounds as the game's last draw into
//    its sRGB window texture does) and copied byte for byte into an RGBA8 UNORM image, which the SDK reads. Its bytes
//    then equal the window texture's wherever the HUD is not, which is how the SDK tells the HUD apart (it compares
//    the two, exactly) and keeps it out of the interpolation. A blit encodes otherwise: on an RX 9070 (1440p field)
//    its bytes were one lower in 10 % of the channels, a quarter of the pixels, and the SDK took each such pixel for
//    HUD and mixed the game's next frame into the generated one there, a noise over the moving picture on every
//    generated frame (#1766). The draw leaves differences at the HUD alone. The blit stays the fallback when the draw
//    cannot be made.
// 3. vk_fg_generate at the end of the submission that drew the window texture: the optical flow over the HUD-less
//    picture, then the interpolation between the last frame and this one, with this frame's window texture as the
//    picture with the HUD, into an RGBA8 image holding bytes as the window texture does (sRGB transfer function).
//    With TOTK_FG_CHAR_MASK (default on) the character mask vk_dlaa.c mv_pass wrote at step 1 from the G-buffer's
//    object classes (where a character is now or just was) is then composited over that generated picture with
//    this frame's real one (char_mask_composite, shaders/fg_char_mask.comp): the interpolation's ghost of Link,
//    whom the camera follows, is replaced by the real pixels, and characters step at the drawn rate in exchange.
// The present (vk_backend.c present_pair) shows it before the frame, through vk_fg_present_gen (TOTK_FG_TEST shows it, or
// the picture before the HUD, in place of the frame instead, for checks only).
//
// On an HDR10 swapchain (vk_hdr.c) the present reads the game's float picture, the one the window texture is copied
// from, so that one is interpolated instead: linear Rec. 709 with the HUD's white at 1.0, which the SDK takes as scRGB
// with a luminance range that puts the display's peak at 1 (hdr_range). The HUD-less picture is then a plain copy of
// the float picture before the HUD (the same bits wherever the HUD is not), the generated frame an RGBA16F image the
// present encodes to PQ as it does the game's. vk_fg_wanted keeps frame generation off with HDR output until this path
// has been tested on an HDR display.
#include "vk_fg.h"
#include "vk_fsr3.h"

#include <malloc.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <FidelityFX/host/backends/vk/ffx_vk.h>
#include <FidelityFX/host/ffx_frameinterpolation.h>
#include <FidelityFX/host/ffx_opticalflow.h>
#include <ffx_shader_blobs.h>

extern "C" {
#include "cfg.h"
#include "host.h"
#include "vk.h"
}

#include "fg_char_mask_spv.h"
#include "fg_hudless_spv.h"
#include "hdr_fullscreen_spv.h"

// The shaders: tools/ffx_shaders.py's blobs (wave32, 32-bit floats; frame interpolation for low-resolution motion
// vectors without jitter, both depth directions) in place of the SDK's FidelityFX_SC permutation tables
#include "ffx_shaders_vk.h"

enum { FI_PERM_DEPTH_INVERTED = 1 << 2 };  // ffx_frameinterpolation_private.h FRAMEINTERPOLATION_SHADER_PERMUTATION_*

extern "C" FfxErrorCode ffxGetPermutationBlobByIndex(FfxEffect effect, FfxPass pass, FfxBindStage, uint32_t options,
                                                     FfxShaderBlob *out) {
    if (effect == FFX_EFFECT_FRAMEINTERPOLATION && pass < FFX_FRAMEINTERPOLATION_PASS_COUNT) {
        memcpy(out, &ffx_fi_blobs[(options & FI_PERM_DEPTH_INVERTED) ? 1 : 0][pass], sizeof *out);
        return FFX_OK;
    }
    if (effect == FFX_EFFECT_OPTICALFLOW && pass < FFX_OPTICALFLOW_PASS_COUNT) {
        memcpy(out, &ffx_of_blobs[pass], sizeof *out);
        return FFX_OK;
    }
    if (effect == FFX_EFFECT_FSR3UPSCALER && vk_fsr3_blob(pass, options, out)) return FFX_OK;   // the upscaler's (vk_fsr3.cpp)
    rt_log("fg: no shader for effect %d pass %d", (int)effect, (int)pass);
    return FFX_ERROR_INVALID_ARGUMENT;
}

extern "C" FfxErrorCode ffxIsWave64(FfxEffect, uint32_t, bool &wave64) {
    wave64 = false;  // (only wave32 blobs: the backend then asks for no subgroup size)
    return FFX_OK;
}

// The backend's hook into its frame interpolation swapchain, which isn't built
FfxErrorCode ffxSetFrameGenerationConfigToSwapchainVK(FfxFrameGenerationConfig const *) { return FFX_OK; }

enum { R_OF_VECTOR, R_OF_SCD, R_DILATED_DEPTH, R_DILATED_MV = R_DILATED_DEPTH + 2, R_PREV_DEPTH = R_DILATED_MV + 2,
       R_COUNT = R_PREV_DEPTH + 2 };

// What the contexts are made for; a change makes them again, but for the scene's size, which only has to fit
// (vk_fg_prepare)
typedef struct {
    uint32_t display_w, display_h;  // the window texture's (the interpolated frame's)
    uint32_t render_w, render_h;    // the largest scene (depth and motion vectors): the output's, or a larger scene's
    VkFormat color_format;          // the window texture's bytes (its UNORM twin); HDR: the float picture's as the SDK
                                    // gets it (hdr_format)
    uint32_t inverted, infinite;
} FgConfig;

struct Img {
    VkImage img;
    VmaAllocation mem;
};

#define TSLOTS 8u           // frames of timestamps in flight: a slot is read when it comes round again
#define CPU_RING 65536u     // frames of replay-thread times kept for the median and p99
#define LOG_EVERY 600u      // generated frames between two summary lines

static struct {
    bool live, failed;
    FgConfig cfg;
    FfxInterface shared, fi_if;
    void *scratch_shared, *scratch_fi;
    uint32_t shared_id;
    FfxOpticalflowContext of;
    FfxFrameInterpolationContext fi;
    FfxResourceInternal res[R_COUNT];
    // The backend destroys the image views of the dispatch FFX_MAX_QUEUED_FRAMES back at the end of each one without
    // knowing the GPU: the submission value of each generate's dispatches, checked as vk_fsr3.cpp wait_ring does
    uint64_t ring[FFX_MAX_QUEUED_FRAMES], ring_n, ring_waits;
    unsigned toggle;
    uint64_t frame_id, last_prep_ns, made;
    // settings read at start (vk_fg_init)
    int hdr, test, debug, times;
    int dt_mode;                    // TOTK_FG_DT: 0 raw (default), 1 ema, 2 step (dt_pick)
    float dt_ema;                   // the ema mode's running value, 0 before its first sample
    // TOTK_FG_TIMES: the measured prepare interval against the game's simulation step, window and run (dt_log)
    struct {
        uint64_t n, gaps, bucket[6];   // |measured - step| under 1, 2, 3, 5, 10 ms, and the rest
        double sum, sq, step_sum, step_sq, diff_sum, diff_sq;
    } dt_win, dt_run;
    uint64_t shot_at;               // TOTK_FG_SHOT: the first present shot, or (shot_w) the first after that world time
    int64_t shot_w;
    char shot_dir[260];
    bool hdr_said;                  // vk_fg_wanted's HDR line logged
    volatile int menu;              // vk_fg_menu
    // this frame
    bool prepared, hl_ok, gen_ok, chain, reset;
    bool hl_hdr;                    // the HUD-less picture is the float picture's (vk_fg_hudless)
    VkFormat pic_fmt;               // with hl_hdr: the float picture's own format
    float lum_max;                  // the scRGB range's top last passed to the SDK, nits (hdr_range)
    float near_m, far_m, fov_y, dt_ms;
    uint32_t rw, rh;                // this frame's scene size (the SDK's renderSize), at most cfg.render_w x render_h
    VkFormat win_fmt;               // the window texture's format as last seen (UNORM twin)
    int k;                          // the pair of hudless/out images this frame writes
    VkImageView char_mask;          // this frame's character mask (VkFgScene), cleared by vk_fg_frame
    VkImage gen_win;                // the window texture this frame's picture was generated against (vk_fg_generate)
    VkImage show_out, show_hl, show_win;   // the frame just ended (vk_fg_frame), for vk_fg_present_swap / _gen
    VkFormat show_out_fmt, show_hl_fmt;
    // images
    uint32_t iw, ih;
    VkFormat ifmt, ofmt;            // hl's and out's formats
    bool iconv;                     // cur exists
    Img hl_srgb, hl[2], out[2];
    VkImageView hl_srgb_view;       // hl_srgb as hudless_draw's colour attachment
    Img cur;                        // HDR, a float picture the SDK cannot take as it is: its RGBA16F copy with the HUD
    // timing
    VkQueryPool qp;
    uint32_t qslot, qmask[TSLOTS];
    double gpu[4];                  // ms summed: camera motion, prepare, hudless copy, optical flow + interpolation
    double gpu_run[4];
    uint64_t timed, timed_run;
    uint64_t cpu_frame;             // ns this frame
    uint32_t *cpu_us;               // per frame with frame generation work, microseconds
    uint64_t ncpu;
    uint64_t gens, resets, skipped, gens_logged, resized;   // resized: prepares at another scene size than the last
    uint64_t char_masked;           // generated frames the character mask was composited over (char_mask_composite)
    uint64_t drain_ns, sdk_ns, split_frames;   // since the last summary: recorder drains, the SDK's own recording
    uint64_t drain_run, sdk_run, prep_ns, prep_run;   // prep: the prepare's share of sdk
} g;

#define TRY(x) do { FfxErrorCode e_ = (x); if (e_ != FFX_OK) { rt_log("fg: %s failed: %#x", #x, (unsigned)e_); return false; } } while (0)

// The backend registers its resources again every dispatch: each registration makes image views and destroys
// them FFX_MAX_QUEUED_FRAMES dispatches later, and each compute job rewrites its descriptor sets with mostly
// the same bindings. The wrappers device_proc hands the backend keep the views of images this file or the
// backend owns (the HUD-less and output pictures, the HDR copy, the SDK's own images; never the game's depth,
// motion vectors or window texture, whose handles another image may reuse) and skip a descriptor write that
// repeats the last one to the same set and binding. A cached view the backend destroys is kept and handed
// back at the next registration with the same parameters; the caches are emptied when the contexts are destroyed
// (sdk_destroy: the device is idle there), the pictures' views alone when those are remade (images_for), and a
// descriptor entry goes when its set is freed or reallocated, its pool destroyed or reset, or the view or buffer
// it names is destroyed.
// TOTK_FG_CACHE=0 turns both caches off (the counters still count, under TOTK_FG_TIMES).
static struct {
    VkDevice device;
    PFN_vkCreateImageView create_view;
    PFN_vkDestroyImageView destroy_view;
    PFN_vkUpdateDescriptorSets update_desc;
    PFN_vkCreateImage create_image;
    PFN_vkDestroyImage destroy_image;
    PFN_vkDestroyBuffer destroy_buffer;
    PFN_vkAllocateDescriptorSets alloc_sets;
    PFN_vkFreeDescriptorSets free_sets;
    PFN_vkDestroyDescriptorPool destroy_pool;
    PFN_vkResetDescriptorPool reset_pool;
    int on;   // -1 not read
    VkImage owned[256];   // images the backend made through the wrapper (its own resources)
    int nowned;
    struct {
        VkImage image;
        VkImageViewType type;
        VkFormat format;
        VkComponentMapping comp;
        VkImageSubresourceRange range;
        VkImageUsageFlags usage;   // VkImageViewUsageCreateInfo's, 0 without one
        VkImageView view;
    } views[256];
    int nviews;
    struct {
        uint8_t state;   // 0 empty, 1 held, 2 emptied (probes pass it)
        VkDescriptorSet set;
        uint32_t binding, elem;
        VkDescriptorType type;
        VkDescriptorImageInfo img;
        VkDescriptorBufferInfo buf;
    } desc[8192];
    uint64_t view_create, view_cached, view_destroy, view_kept, desc_writes, desc_skipped, update_calls;
    uint64_t logged[7];
} FC = {.on = -1};

static bool fc_on(void) {
    if (FC.on < 0) {
        const char *e = cfg_get("TOTK_FG_CACHE");
        FC.on = !e || atoi(e) != 0;
    }
    return FC.on != 0;
}

static bool fc_owned(VkImage img) {
    if (!img) return false;
    if (img == g.hl[0].img || img == g.hl[1].img || img == g.out[0].img || img == g.out[1].img || img == g.cur.img ||
        img == g.hl_srgb.img)
        return true;
    for (int i = 0; i < FC.nowned; i++)
        if (FC.owned[i] == img) return true;
    return false;
}

// Descriptor entries naming a view or buffer that is being destroyed, or a set being freed: emptied, so a
// reused handle is never taken for the old object.
static void fc_desc_purge(VkDescriptorSet set, VkImageView view, VkBuffer buf) {
    for (auto &e : FC.desc) {
        if (e.state != 1) continue;
        bool image_type = e.type == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                          e.type == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE || e.type == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                          e.type == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        if ((set && e.set == set) || (view && image_type && e.img.imageView == view) ||
            (buf && !image_type && e.type != VK_DESCRIPTOR_TYPE_SAMPLER && e.buf.buffer == buf))
            e.state = 2;
    }
}

static void fc_desc_clear(void) {
    for (auto &e : FC.desc) e.state = 0;
}

// Every cached view destroyed and both caches emptied: the contexts are being destroyed and the device is idle
// (sdk_destroy).
static void fc_flush(void) {
    if (FC.device && FC.destroy_view)
        for (int i = 0; i < FC.nviews; i++) FC.destroy_view(FC.device, FC.views[i].view, nullptr);
    FC.nviews = 0, FC.nowned = 0;
    fc_desc_clear();
}

// Only the cached views of this file's pictures (the HUD-less and output pairs, the HDR copy) destroyed, and the
// descriptor entries naming them emptied: images_for is remaking those pictures, but the backend's own images and
// views live on in its contexts, and the prepare recorded just before still names them. Emptying everything here
// destroyed views the backend held (its first registration's, on the frame frame generation is turned on in the
// menu), and the next submission died in the driver on the dead objects.
static void fc_flush_pictures(void) {
    for (int i = 0; i < FC.nviews;) {
        VkImage img = FC.views[i].image;
        if (img == g.hl[0].img || img == g.hl[1].img || img == g.out[0].img || img == g.out[1].img ||
            img == g.cur.img || img == g.hl_srgb.img) {
            fc_desc_purge(VK_NULL_HANDLE, FC.views[i].view, VK_NULL_HANDLE);
            if (FC.device && FC.destroy_view) FC.destroy_view(FC.device, FC.views[i].view, nullptr);
            FC.views[i] = FC.views[--FC.nviews];
        } else
            i++;
    }
}

static VKAPI_ATTR VkResult VKAPI_CALL fc_create_view(VkDevice d, const VkImageViewCreateInfo *ci,
                                                     const VkAllocationCallbacks *ac, VkImageView *out) {
    VkImageUsageFlags usage = 0;
    bool cacheable = fc_on() && !ac && fc_owned(ci->image);
    for (const VkBaseInStructure *p = (const VkBaseInStructure *)ci->pNext; p; p = p->pNext) {
        if (p->sType == VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO)
            usage = ((const VkImageViewUsageCreateInfo *)p)->usage;
        else
            cacheable = false;
    }
    if (cacheable)
        for (int i = 0; i < FC.nviews; i++) {
            auto &v = FC.views[i];
            if (v.image == ci->image && v.type == ci->viewType && v.format == ci->format &&
                !memcmp(&v.comp, &ci->components, sizeof v.comp) &&
                !memcmp(&v.range, &ci->subresourceRange, sizeof v.range) && v.usage == usage) {
                *out = v.view;
                FC.view_cached++;
                return VK_SUCCESS;
            }
        }
    VkResult r = FC.create_view(d, ci, ac, out);
    FC.view_create++;
    if (r == VK_SUCCESS && cacheable && FC.nviews < 256) {
        auto &v = FC.views[FC.nviews++];
        v.image = ci->image, v.type = ci->viewType, v.format = ci->format, v.comp = ci->components;
        v.range = ci->subresourceRange, v.usage = usage, v.view = *out;
    }
    return r;
}

static VKAPI_ATTR void VKAPI_CALL fc_destroy_view(VkDevice d, VkImageView view, const VkAllocationCallbacks *ac) {
    if (fc_on() && !ac)
        for (int i = 0; i < FC.nviews; i++)
            if (FC.views[i].view == view) {
                FC.view_kept++;   // kept for the next registration of the same image
                return;
            }
    FC.view_destroy++;
    fc_desc_purge(VK_NULL_HANDLE, view, VK_NULL_HANDLE);
    FC.destroy_view(d, view, ac);
}

static VKAPI_ATTR VkResult VKAPI_CALL fc_create_image(VkDevice d, const VkImageCreateInfo *ci,
                                                      const VkAllocationCallbacks *ac, VkImage *out) {
    VkResult r = FC.create_image(d, ci, ac, out);
    if (r == VK_SUCCESS && FC.nowned < 256) FC.owned[FC.nowned++] = *out;
    return r;
}

static VKAPI_ATTR void VKAPI_CALL fc_destroy_image(VkDevice d, VkImage img, const VkAllocationCallbacks *ac) {
    for (int i = 0; i < FC.nowned; i++)
        if (FC.owned[i] == img) FC.owned[i] = FC.owned[--FC.nowned];
    for (int i = 0; i < FC.nviews;)
        if (FC.views[i].image == img) {
            fc_desc_purge(VK_NULL_HANDLE, FC.views[i].view, VK_NULL_HANDLE);
            FC.destroy_view(d, FC.views[i].view, nullptr);
            FC.views[i] = FC.views[--FC.nviews];
        } else
            i++;
    FC.destroy_image(d, img, ac);
}

static VKAPI_ATTR void VKAPI_CALL fc_destroy_buffer(VkDevice d, VkBuffer buf, const VkAllocationCallbacks *ac) {
    fc_desc_purge(VK_NULL_HANDLE, VK_NULL_HANDLE, buf);
    FC.destroy_buffer(d, buf, ac);
}

static VKAPI_ATTR VkResult VKAPI_CALL fc_alloc_sets(VkDevice d, const VkDescriptorSetAllocateInfo *ai,
                                                    VkDescriptorSet *out) {
    VkResult r = FC.alloc_sets(d, ai, out);
    if (r == VK_SUCCESS)
        for (uint32_t i = 0; i < ai->descriptorSetCount; i++) fc_desc_purge(out[i], VK_NULL_HANDLE, VK_NULL_HANDLE);
    return r;
}

static VKAPI_ATTR VkResult VKAPI_CALL fc_free_sets(VkDevice d, VkDescriptorPool pool, uint32_t n,
                                                   const VkDescriptorSet *sets) {
    for (uint32_t i = 0; i < n; i++) fc_desc_purge(sets[i], VK_NULL_HANDLE, VK_NULL_HANDLE);
    return FC.free_sets(d, pool, n, sets);
}

static VKAPI_ATTR void VKAPI_CALL fc_destroy_pool(VkDevice d, VkDescriptorPool pool, const VkAllocationCallbacks *ac) {
    fc_desc_clear();
    FC.destroy_pool(d, pool, ac);
}

static VKAPI_ATTR VkResult VKAPI_CALL fc_reset_pool(VkDevice d, VkDescriptorPool pool, VkDescriptorPoolResetFlags f) {
    fc_desc_clear();
    return FC.reset_pool(d, pool, f);
}

// One write the cache can hold: a single descriptor of a type whose info it compares whole.
static bool fc_desc_held(const VkWriteDescriptorSet *w) {
    if (w->pNext || w->descriptorCount != 1) return false;
    switch (w->descriptorType) {
    case VK_DESCRIPTOR_TYPE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER:
    case VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE:
    case VK_DESCRIPTOR_TYPE_STORAGE_IMAGE:
    case VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT:
        return w->pImageInfo != nullptr;
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER:
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER:
    case VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC:
    case VK_DESCRIPTOR_TYPE_STORAGE_BUFFER_DYNAMIC:
        return w->pBufferInfo != nullptr;
    default:
        return false;
    }
}

// The entries a write the cache cannot hold overwrites: emptied, so a later single write is never skipped
// against a value the set no longer holds.
static void fc_desc_purge_write(const VkWriteDescriptorSet *w) {
    for (auto &e : FC.desc)
        if (e.state == 1 && e.set == w->dstSet && e.binding >= w->dstBinding &&
            e.binding < w->dstBinding + w->descriptorCount)
            e.state = 2;
}

static VKAPI_ATTR void VKAPI_CALL fc_update_desc(VkDevice d, uint32_t nw, const VkWriteDescriptorSet *w, uint32_t nc,
                                                 const VkCopyDescriptorSet *c) {
    FC.update_calls++, FC.desc_writes += nw;
    if (!fc_on() || nc || nw > 256) {   // copies and very large updates go as they came, and empty the cache
        if (fc_on()) fc_desc_clear();
        return FC.update_desc(d, nw, w, nc, c);
    }
    VkWriteDescriptorSet kept[256];
    uint32_t nk = 0;
    for (uint32_t i = 0; i < nw; i++) {
        if (!fc_desc_held(&w[i])) {
            fc_desc_purge_write(&w[i]);
            if (nk < 256) kept[nk++] = w[i];
            continue;
        }
        uint32_t h = (uint32_t)(((uintptr_t)w[i].dstSet >> 4) ^ w[i].dstBinding * 0x9E3779B1u ^
                                w[i].dstArrayElement * 0x85EBCA6Bu) &
                     8191;
        int slot = -1;
        for (uint32_t k = 0; k < 8192; k++) {
            auto &e = FC.desc[(h + k) & 8191];
            if (e.state == 1 && e.set == w[i].dstSet && e.binding == w[i].dstBinding && e.elem == w[i].dstArrayElement) {
                slot = (int)((h + k) & 8191);
                break;
            }
            if (e.state != 1 && slot < 0) slot = (int)((h + k) & 8191);
            if (!e.state) break;
        }
        bool image_type = w[i].descriptorType == VK_DESCRIPTOR_TYPE_SAMPLER ||
                          w[i].descriptorType == VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER ||
                          w[i].descriptorType == VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE ||
                          w[i].descriptorType == VK_DESCRIPTOR_TYPE_STORAGE_IMAGE ||
                          w[i].descriptorType == VK_DESCRIPTOR_TYPE_INPUT_ATTACHMENT;
        if (slot >= 0) {
            auto &e = FC.desc[slot];
            if (e.state == 1 && e.type == w[i].descriptorType &&
                (image_type ? !memcmp(&e.img, w[i].pImageInfo, sizeof e.img)
                            : !memcmp(&e.buf, w[i].pBufferInfo, sizeof e.buf))) {
                FC.desc_skipped++;
                continue;   // the set already holds this descriptor
            }
            e.state = 1, e.set = w[i].dstSet, e.binding = w[i].dstBinding, e.elem = w[i].dstArrayElement;
            e.type = w[i].descriptorType;
            if (image_type) e.img = *w[i].pImageInfo;
            else e.buf = *w[i].pBufferInfo;
        }
        if (nk < 256) kept[nk++] = w[i];
    }
    if (nk) FC.update_desc(d, nk, kept, 0, nullptr);
}

// The counters since the last line, a frame (TOTK_FG_TIMES).
static void fc_log(const char *what, uint64_t gens) {
    static uint64_t logged_gens;
    uint64_t frames = gens - logged_gens;
    if (!g.times || !frames) return;
    logged_gens = gens;
    uint64_t now[7] = {FC.view_create, FC.view_cached, FC.view_destroy, FC.view_kept, FC.desc_writes,
                       FC.desc_skipped, FC.update_calls};
    double n = (double)frames;
    rt_log("fg cache %s: image views a frame %.1f made, %.1f from the cache, %.1f destroyed, %.1f kept; descriptor "
           "writes %.1f a frame in %.1f updates, %.1f skipped as repeats%s",
           what, (now[0] - FC.logged[0]) / n, (now[1] - FC.logged[1]) / n, (now[2] - FC.logged[2]) / n,
           (now[3] - FC.logged[3]) / n, (now[4] - FC.logged[4]) / n, (now[6] - FC.logged[6]) / n,
           (now[5] - FC.logged[5]) / n, fc_on() ? "" : " (TOTK_FG_CACHE=0)");
    memcpy(FC.logged, now, sizeof now);
}

// The backend calls a few extension functions unchecked: the debug labels (VK_EXT_debug_utils, an instance
// extension the runtime enables only with validation) and vkGetBufferMemoryRequirements2KHR (core since 1.1 without
// the suffix)
static VKAPI_ATTR void VKAPI_CALL no_label(VkCommandBuffer, const VkDebugUtilsLabelEXT *) {}
// The backend calls a few extension functions unchecked: the debug labels (VK_EXT_debug_utils, an instance
// extension the runtime enables only with validation) and vkGetBufferMemoryRequirements2KHR (core since 1.1 without
// the suffix)
static VKAPI_ATTR void VKAPI_CALL no_label_end(VkCommandBuffer) {}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL device_proc(VkDevice d, const char *name) {
    PFN_vkVoidFunction f = vkGetDeviceProcAddr(d, name);
    if (f) {
        // the view and descriptor caches above, and what invalidates them
        FC.device = d;
        if (!strcmp(name, "vkCreateImageView")) return (PFN_vkVoidFunction)(FC.create_view = (PFN_vkCreateImageView)f,
                                                                            fc_create_view);
        if (!strcmp(name, "vkDestroyImageView")) return (PFN_vkVoidFunction)(FC.destroy_view = (PFN_vkDestroyImageView)f,
                                                                             fc_destroy_view);
        if (!strcmp(name, "vkUpdateDescriptorSets"))
            return (PFN_vkVoidFunction)(FC.update_desc = (PFN_vkUpdateDescriptorSets)f, fc_update_desc);
        if (!strcmp(name, "vkCreateImage")) return (PFN_vkVoidFunction)(FC.create_image = (PFN_vkCreateImage)f,
                                                                        fc_create_image);
        if (!strcmp(name, "vkDestroyImage")) return (PFN_vkVoidFunction)(FC.destroy_image = (PFN_vkDestroyImage)f,
                                                                         fc_destroy_image);
        if (!strcmp(name, "vkDestroyBuffer")) return (PFN_vkVoidFunction)(FC.destroy_buffer = (PFN_vkDestroyBuffer)f,
                                                                          fc_destroy_buffer);
        if (!strcmp(name, "vkAllocateDescriptorSets"))
            return (PFN_vkVoidFunction)(FC.alloc_sets = (PFN_vkAllocateDescriptorSets)f, fc_alloc_sets);
        if (!strcmp(name, "vkFreeDescriptorSets")) return (PFN_vkVoidFunction)(FC.free_sets = (PFN_vkFreeDescriptorSets)f,
                                                                               fc_free_sets);
        if (!strcmp(name, "vkDestroyDescriptorPool"))
            return (PFN_vkVoidFunction)(FC.destroy_pool = (PFN_vkDestroyDescriptorPool)f, fc_destroy_pool);
        if (!strcmp(name, "vkResetDescriptorPool"))
            return (PFN_vkVoidFunction)(FC.reset_pool = (PFN_vkResetDescriptorPool)f, fc_reset_pool);
        return f;
    }
    if (!strcmp(name, "vkGetBufferMemoryRequirements2KHR")) return vkGetDeviceProcAddr(d, "vkGetBufferMemoryRequirements2");
    if (!strcmp(name, "vkCmdBeginDebugUtilsLabelEXT")) return (PFN_vkVoidFunction)no_label;
    if (!strcmp(name, "vkCmdEndDebugUtilsLabelEXT")) return (PFN_vkVoidFunction)no_label_end;
    return nullptr;
}

// (the backend's context in it has members the compiler aligns past malloc's 16 bytes)
static void *scratch_alloc(size_t n) {
#ifdef _WIN32
    void *p = _aligned_malloc(n, 256);
#else
    void *p = aligned_alloc(256, n);
#endif
    if (p) memset(p, 0, n);
    return p;
}

static void scratch_free(void *p) {
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

static bool make_backend(VkCtx *c, FfxInterface *i, void **scratch, size_t contexts) {
    size_t n = (ffxGetScratchMemorySizeVK(c->phys, contexts) + 255) & ~(size_t)255;
    *scratch = scratch_alloc(n);
    if (!*scratch) return false;
    VkDeviceContext dc = {c->device, c->phys, device_proc};
    TRY(ffxGetInterfaceVK(i, ffxGetDeviceVK(&dc), *scratch, n, contexts));
    return true;
}

// The SDK's objects (not this file's images): the device is idle or the contexts were never used.
static void sdk_destroy(void) {
    g.ring_n = 0;   // the next contexts' backend starts with no views
    memset(g.ring, 0, sizeof g.ring);
    if (g.live) {
        for (int i = 0; i < R_COUNT; i++) g.shared.fpDestroyResource(&g.shared, g.res[i], g.shared_id);
        ffxFrameInterpolationContextDestroy(&g.fi);
        ffxOpticalflowContextDestroy(&g.of);
        g.shared.fpDestroyBackendContext(&g.shared, g.shared_id);
    }
    fc_flush();   // the contexts' sets are gone and the device is idle: no cached view or write survives them
    scratch_free(g.scratch_shared);
    scratch_free(g.scratch_fi);
    g.scratch_shared = g.scratch_fi = nullptr;
    memset(&g.of, 0, sizeof g.of);
    memset(&g.fi, 0, sizeof g.fi);
    memset(g.res, 0, sizeof g.res);
    g.live = false;
}

static void img_free(VkCtx *c, Img *m) {
    if (m->img) vmaDestroyImage(c->vma, m->img, m->mem);
    *m = Img{};
}

static void times_log(const char *what, const double *gpu, uint64_t timed);
static void cpu_log(const char *what, uint64_t from);

// hudless_draw's pipeline (made at the first HUD-less copy; failed: the blit does the copy)
static struct {
    bool tried, ok;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
} hd;

static void hudless_draw_release(VkCtx *c) {
    if (hd.pipe) vkDestroyPipeline(c->device, hd.pipe, NULL);
    if (hd.layout) vkDestroyPipelineLayout(c->device, hd.layout, NULL);
    if (hd.dsl) vkDestroyDescriptorSetLayout(c->device, hd.dsl, NULL);
    hd = {};
}

// char_mask_composite's pipeline (made at the first generated frame with a character mask; failed: the generated
// picture goes out as the SDK made it, ghost and all, and frame generation itself stays on)
static struct {
    bool tried, ok;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe;
    VkSampler samp;
} cm;

static void char_mask_release(VkCtx *c) {
    if (cm.pipe) vkDestroyPipeline(c->device, cm.pipe, NULL);
    if (cm.layout) vkDestroyPipelineLayout(c->device, cm.layout, NULL);
    if (cm.dsl) vkDestroyDescriptorSetLayout(c->device, cm.dsl, NULL);
    if (cm.samp) vkDestroySampler(c->device, cm.samp, NULL);
    cm = {};
}

extern "C" void vk_fg_release(void) {
    VkCtx *c = vk_ctx();
    if (!c || !c->device) return;
    if (!g.live && !g.scratch_shared && !g.hl[0].img && !g.qp) return;
    vkDeviceWaitIdle(c->device);
    vk_fg_exit_log();
    if (g.live) rt_log("fg: frame interpolation contexts destroyed");
    sdk_destroy();
    if (g.hl_srgb_view) vkDestroyImageView(c->device, g.hl_srgb_view, NULL);
    img_free(c, &g.hl_srgb), img_free(c, &g.cur);
    for (int i = 0; i < 2; i++) img_free(c, &g.hl[i]), img_free(c, &g.out[i]);
    hudless_draw_release(c);
    char_mask_release(c);
    if (g.qp) vkDestroyQueryPool(c->device, g.qp, NULL);
    free(g.cpu_us);
    memset(&g, 0, sizeof g);
}

static bool is_float(VkFormat f) {
    return f == VK_FORMAT_B10G11R11_UFLOAT_PACK32 || f == VK_FORMAT_R16G16B16A16_SFLOAT;
}

static bool create(VkCtx *c, const FgConfig *cf) {
    g.cfg = *cf;
    if (!make_backend(c, &g.shared, &g.scratch_shared, 1) || !make_backend(c, &g.fi_if, &g.scratch_fi, 2)) return false;
    TRY(g.shared.fpCreateBackendContext(&g.shared, FFX_EFFECT_SHAREDAPIBACKEND, nullptr, &g.shared_id));
    FfxOpticalflowContextDescription od = {};
    od.backendInterface = g.fi_if;
    od.resolution = {cf->display_w, cf->display_h};
    TRY(ffxOpticalflowContextCreate(&g.of, &od));
    FfxFrameInterpolationContextDescription fd = {};
    fd.backendInterface = g.fi_if;
    fd.flags = (cf->inverted ? FFX_FRAMEINTERPOLATION_ENABLE_DEPTH_INVERTED : 0) |
               (cf->infinite ? FFX_FRAMEINTERPOLATION_ENABLE_DEPTH_INFINITE : 0);
    fd.maxRenderSize = {cf->render_w, cf->render_h};
    fd.displaySize = {cf->display_w, cf->display_h};
    fd.backBufferFormat = ffxGetSurfaceFormatVK(cf->color_format);
    // the HUD-less copy's: the SDK copies that picture into an image of this format, so it is the same one
    fd.previousInterpolationSourceFormat = ffxGetSurfaceFormatVK(is_float(cf->color_format) ? cf->color_format
                                                                 : VK_FORMAT_R8G8B8A8_UNORM);
    TRY(ffxFrameInterpolationContextCreate(&g.fi, &fd));
    FfxOpticalflowSharedResourceDescriptions ord = {};
    TRY(ffxOpticalflowGetSharedResourceDescriptions(&g.of, &ord));
    TRY(g.shared.fpCreateResource(&g.shared, &ord.opticalFlowVector, g.shared_id, &g.res[R_OF_VECTOR]));
    TRY(g.shared.fpCreateResource(&g.shared, &ord.opticalFlowSCD, g.shared_id, &g.res[R_OF_SCD]));
    FfxFrameInterpolationSharedResourceDescriptions frd = {};
    TRY(ffxFrameInterpolationGetSharedResourceDescriptions(&g.fi, &frd));
    for (int i = 0; i < 2; i++) {
        TRY(g.shared.fpCreateResource(&g.shared, &frd.dilatedDepth, g.shared_id, &g.res[R_DILATED_DEPTH + i]));
        TRY(g.shared.fpCreateResource(&g.shared, &frd.dilatedMotionVectors, g.shared_id, &g.res[R_DILATED_MV + i]));
        TRY(g.shared.fpCreateResource(&g.shared, &frd.reconstructedPrevNearestDepth, g.shared_id, &g.res[R_PREV_DEPTH + i]));
    }
    g.live = true;
    return true;
}

static int knob_int(const char *key) {
    const char *v = cfg_get(key);
    return v && *v ? atoi(v) : 0;
}

extern "C" VkFgEngine vk_fg_engine(void) {
    static volatile int e = VK_FG_OFF;
    static volatile unsigned seen;   // the cfg_version read, + 1 (0: never)
    unsigned v = cfg_version();
    if (__atomic_load_n(&seen, __ATOMIC_ACQUIRE) != v + 1) {
        const char *s = cfg_value("TOTK_FRAME_GEN");
        int n = !strcmp(s, "fsr3") ? VK_FG_FSR3 : VK_FG_OFF;
        static char said[16];
        if (strncmp(said, s, sizeof said - 1)) {
            snprintf(said, sizeof said, "%s", s);
            if (n == VK_FG_OFF && strcmp(s, "off")) rt_log("fg: frame_gen = %s is not off or fsr3: off", s);
            else if (seen) rt_log("fg: frame_gen = %s", s);
        }
        e = n;
        __atomic_store_n(&seen, v + 1, __ATOMIC_RELEASE);
    }
    return (VkFgEngine)e;
}

// The settings and the contexts, once: at start with frame_gen = fsr3, else at the first frame after the menu turns it
// on (vk_fg_wanted).
static bool started;
static void start(void) {
    started = true;
    VkCtx *c = vk_ctx();
    if (!c) return;
    // The first contexts at the output size from the settings; vk_fg_prepare makes them again for the real scene
    uint32_t w = 1920, h = 1080;
    sscanf(cfg_value("TOTK_OUTPUT_RES"), "%ux%u", &w, &h);
    if (w < 64 || h < 64 || w > 16384 || h > 16384) w = 1920, h = 1080;
    FgConfig cf = {w, h, w, h, VK_FORMAT_R8G8B8A8_UNORM, 0, 0};
    if (!create(c, &cf)) {
        rt_log("fg: frame interpolation unavailable (the contexts could not be made)");
        g.live = false;  // (a half-made set is not destroyed through its context functions: only its memory is freed)
        sdk_destroy();
        g.failed = true;
        return;
    }
    g.win_fmt = VK_FORMAT_R8G8B8A8_UNORM;
    g.hdr = vk_hdr_wanted();
    g.test = knob_int("TOTK_FG_TEST");
    g.debug = knob_int("TOTK_FG_DEBUG");
    g.times = !cfg_get("TOTK_FG_TIMES") || knob_int("TOTK_FG_TIMES");
    const char *dtm = cfg_get("TOTK_FG_DT");
    g.dt_mode = dtm && !strcmp(dtm, "ema") ? 1 : dtm && !strcmp(dtm, "step") ? 2 : 0;
    if (dtm && *dtm && strcmp(dtm, "raw") && !g.dt_mode)
        rt_log("fg: TOTK_FG_DT = %s is not raw, ema or step: raw", dtm);
    const char *sh = cfg_get("TOTK_FG_SHOT");
    if (sh && (sh[0] == 'w' || sh[0] == 'W')) g.shot_w = (int64_t)(atof(sh + 1) * 1e6);
    else g.shot_at = (uint64_t)knob_int("TOTK_FG_SHOT");
    const char *d = cfg_get("TOTK_FG_SHOT_DIR");
    snprintf(g.shot_dir, sizeof g.shot_dir, "%s", d && *d ? d : ".");
    g.cpu_us = (uint32_t *)calloc(CPU_RING, sizeof *g.cpu_us);
    if (g.times) {
        VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, NULL, 0, VK_QUERY_TYPE_TIMESTAMP,
                                    TSLOTS * FG_T_N, 0};
        if (vkCreateQueryPool(c->device, &qi, NULL, &g.qp) != VK_SUCCESS) g.qp = VK_NULL_HANDLE;
    }
    rt_log("fg: FSR 3 frame interpolation contexts created at %ux%u (FidelityFX SDK 1.1.4)%s%s%s", w, h,
           g.test == 1 ? "; TOTK_FG_TEST=1: the generated frame is shown in place of the game's"
           : g.test == 2 ? "; TOTK_FG_TEST=2: the picture before the HUD is shown in place of the game's" : "",
           g.debug ? "; TOTK_FG_DEBUG: the SDK's debug view" : "",
           g.dt_mode == 1 ? "; TOTK_FG_DT=ema" : g.dt_mode == 2 ? "; TOTK_FG_DT=step" : "");
}

extern "C" void vk_fg_init(void) {
    if (vk_fg_engine() == VK_FG_FSR3) start();
}

extern "C" int vk_fg_active(void) { return g.live && vk_fg_engine() != VK_FG_OFF; }

extern "C" void vk_fg_menu(int open) { __atomic_store_n(&g.menu, open, __ATOMIC_RELAXED); }

extern "C" int vk_fg_wanted(void) {
    if (vk_fg_engine() != VK_FG_FSR3) return 0;
    if (!started) start();   // turned on in the menu: the contexts now; the first prepare makes them for the scene
    if (!g.live || g.failed) return 0;
    // sync_ahead only moves the game's frame wait; the replay and the presents keep their order, and the replay's
    // next submission waits until the present thread submitted the blit (vk_backend.c submit_sync, vk_present_drain),
    // so out[] and hl[] alternate safely with it on.
    // HDR output (hdr = 1, read at start) keeps it off for now: the float-picture path below (vk_fg_hudless's hdr,
    // hdr_range, vk_dlaa.c vk_dlaa_sub_end) awaits a test on an HDR display.
    if (g.hdr) {
        if (!g.hdr_said) g.hdr_said = true, rt_log("fg: frame generation off while HDR output (hdr = 1)");
        return 0;
    }
    if (__atomic_load_n(&g.menu, __ATOMIC_RELAXED)) return 0;
    // Fase 3: suelo de fotogramas dibujados (TOTK_FG_MIN_DRAWN, 50 por defecto, 0 = nunca). Por debajo
    // de ~50 dibujados la interpolacion deja estelas y no compensa su coste; se suspende con aviso en el
    // log y se reanuda 5 fps por encima (histeresis, 1 s sostenido), sin forzar: el menu lo baja a 0.
    {
        static uint64_t last_call, below_since, above_since;
        static double iv_ema;
        static int suspended;
        int min_drawn = cfg_int("TOTK_FG_MIN_DRAWN");
        uint64_t now = kern_now_ns();
        if (min_drawn > 0 && last_call && now > last_call && now - last_call < 100000000ull) {
            double iv = (double)(now - last_call);
            iv_ema = iv_ema > 0 ? iv_ema + (iv - iv_ema) * 0.05 : iv;
            double drawn = 1e9 / iv_ema;
            if (!suspended && drawn < min_drawn) {
                if (!below_since) below_since = now;
                else if (now - below_since > 2000000000ull) {
                    suspended = 1, below_since = above_since = 0;
                    rt_log("fg: suspended below %d drawn fps (%.1f drawn): frame generation resumes above %d; "
                           "set fg_min_drawn = 0 to keep it always", min_drawn, drawn, min_drawn + 5);
                }
            } else below_since = 0;
            if (suspended && drawn > min_drawn + 5) {
                if (!above_since) above_since = now;
                else if (now - above_since > 1000000000ull) {
                    suspended = 0, above_since = 0;
                    rt_log("fg: resumed at %.1f drawn fps (fg_min_drawn = %d)", drawn, min_drawn);
                }
            } else above_since = 0;
        }
        if (min_drawn <= 0) suspended = 0;
        last_call = now;
        if (suspended) return 0;
    }
    return 1;
}

// ---------------------------------------------------------------- the camera
static struct {
    bool have, logged;
    float pos[3], fwd[3];
    int inverted, infinite;
} cam;

extern "C" int vk_fg_camera(const float *r, int minus_w, const float dr[2], VkFgScene *s) {
    // rows 0-2: the view, 3x4 by rows (right, up, back; the translation in .w); rows 7-10: the projection
    const float *v0 = r, *v1 = r + 4, *v2 = r + 8, *py = r + 8 * 4, *pz = r + 9 * 4, *pw = r + 10 * 4;
    for (int k = 0; k < 3; k++) {
        s->right[k] = v0[k], s->up[k] = v1[k], s->fwd[k] = -v2[k];
        s->pos[k] = -(v0[k] * v0[3] + v1[k] * v1[3] + v2[k] * v2[3]);
    }
    s->fov_y = 2.0f * atanf(1.0f / (py[1] > 1e-3f ? py[1] : 1.0f));
    // A point on the view axis at distance t: its clip z and w, the depth before the viewport's range (d01) and the
    // device depth the depth image holds
    auto d01 = [&](double t) {
        double zc = -pz[2] * t + pz[3], wc = -pw[2] * t + pw[3];
        double z = wc != 0 ? zc / wc : 0;
        return minus_w ? z * 0.5 + 0.5 : z;
    };
    auto dev = [&](double t) { return dr[0] + (dr[1] - dr[0]) * d01(t); };
    int inv01 = d01(1.0) > d01(100.0);
    s->inverted = dev(1.0) > dev(100.0);
    // the planes: where d01 reaches its near and far ends, in clip z: t = (tz * pw.w - pz.w) / (tz * pw.z - pz.z)
    auto plane = [&](double end) {
        double tz = minus_w ? end * 2 - 1 : end, den = tz * pw[2] - pz[2];
        return fabs(den) > 1e-12 ? (tz * pw[3] - pz[3]) / den : -1.0;
    };
    double tn = plane(inv01 ? 1.0 : 0.0), tf = plane(inv01 ? 0.0 : 1.0);
    s->infinite = !(tf > 0 && tf < 1e7);
    s->near_m = tn > 0 ? (float)tn : 0.1f;
    s->far_m = s->infinite ? 1e7f : (float)tf;
    if (!cam.logged || s->inverted != cam.inverted || s->infinite != cam.infinite) {
        cam.logged = true, cam.inverted = s->inverted, cam.infinite = s->infinite;
        rt_log("fg: camera from the scene block: near %.4g m, far %s%.6g m, vertical field of view %.1f degrees; depth %s "
               "(NVN depth mode %s, viewport depth range %g..%g; device depth at 1 m %.6f, 100 m %.6f, 10 km %.6f); "
               "projection z row %g %g %g %g, w row %g %g %g %g; view axes |right| %.3f |up| %.3f |back| %.3f; camera "
               "at %.1f %.1f %.1f", s->near_m, s->infinite ? "infinite, " : "", tf, s->fov_y * 57.29578f,
               s->inverted ? "inverted (1 near)" : "standard (0 near)", minus_w ? "-w..w" : "0..w", dr[0], dr[1],
               dev(1.0), dev(100.0), dev(10000.0), pz[0], pz[1], pz[2], pz[3], pw[0], pw[1], pw[2], pw[3],
               sqrtf(v0[0] * v0[0] + v0[1] * v0[1] + v0[2] * v0[2]), sqrtf(v1[0] * v1[0] + v1[1] * v1[1] + v1[2] * v1[2]),
               sqrtf(v2[0] * v2[0] + v2[1] * v2[1] + v2[2] * v2[2]), s->pos[0], s->pos[1], s->pos[2]);
        if (!minus_w || fabsf(dr[0]) > 1e-6f || fabsf(dr[1] - 1.0f) > 1e-6f)
            rt_log("fg: the camera motion pass (shaders/dlaa_mv.comp) takes depth as z_ndc * 0.5 + 0.5 over 0..1: this "
                   "depth mode or range does not fit it, its vectors are off for anything the camera moves past");
    }
    // a cut: no history (a jump of over 10 m, or the view turned over ~35 degrees in a frame)
    float dp = 0, dot = 0;
    for (int k = 0; k < 3; k++)
        dp += (s->pos[k] - cam.pos[k]) * (s->pos[k] - cam.pos[k]), dot += s->fwd[k] * cam.fwd[k];
    int cut = !cam.have || dp > 100.0f || dot < 0.82f;
    // Debug de caida (ghosting FG al caer del cielo): velocidad vertical y desplazamiento por frame real.
    // Resumen al terminar la caida, sin spam: frames, vy maxima, desplazamiento maximo, cortes y si FG
    // estaba activo. Se lee junto al video F9 y a las lineas fg: suspended/resumed del mismo tramo.
    {
        static uint64_t last_ns; static float prev_y; static int falling, frames, cuts;
        static float vy_max, dp_max; static uint64_t fall_start;
        uint64_t now = kern_now_ns();
        if (falling && cut) cuts++;
        if (cam.have && last_ns && now > last_ns && now - last_ns < 200000000ull && !cut) {
            double dt = (double)(now - last_ns) / 1e9;
            float vy = (float)((s->pos[1] - prev_y) / dt);   // m/s, negativo cayendo (Y arriba)
            float disp = sqrtf(dp);
            if (vy < -8.0f) {
                if (!falling) { falling = 1; frames = cuts = 0; vy_max = dp_max = 0; fall_start = now;
                    rt_log("fg fall: start vy %.1f m/s disp %.2f m/frame fg_active %d async_flip %d fg_min_drawn %d",
                           vy, disp, vk_fg_active(), cfg_bool("TOTK_FG_ASYNC_FLIP"), cfg_int("TOTK_FG_MIN_DRAWN")); }
                frames++; if (-vy > vy_max) vy_max = -vy; if (disp > dp_max) dp_max = disp;
            } else if (falling && vy > -2.0f) {
                falling = 0;
                rt_log("fg fall: end %.1f s, %d real frames, vy_max %.1f m/s, disp_max %.2f m/frame, cuts %d, "
                       "fg_active %d (ghosting aqui: mira fg suspended/resumed y el video F9 del mismo tramo)",
                       (double)(now - fall_start) / 1e9, frames, vy_max, dp_max, cuts, vk_fg_active());
            }
        }
        last_ns = now; prev_y = s->pos[1];
    }
    cam.have = true;
    memcpy(cam.pos, s->pos, sizeof cam.pos), memcpy(cam.fwd, s->fwd, sizeof cam.fwd);
    return cut;
}

// ---------------------------------------------------------------- timing
static void times_log(const char *what, const double *gpu, uint64_t timed) {
    double n = timed ? (double)timed : 1.0;
    rt_log("fg times %s: gpu camera motion %.3f ms, prepare %.3f ms, HUD-less copy %.3f ms, optical flow + "
           "interpolation %.3f ms (%llu frames timed)", what, gpu[0] / n, gpu[1] / n, gpu[2] / n, gpu[3] / n,
           (unsigned long long)timed);
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}

static void cpu_log(const char *what, uint64_t from) {
    uint64_t n = g.ncpu - from;
    if (!n || !g.cpu_us) return;
    if (n > CPU_RING) n = CPU_RING, from = g.ncpu - n;
    uint32_t *v = (uint32_t *)malloc(n * sizeof *v);
    if (!v) return;
    for (uint64_t i = 0; i < n; i++) v[i] = g.cpu_us[(from + i) % CPU_RING];
    qsort(v, n, sizeof *v, cmp_u32);
    rt_log("fg cpu %s: replay-thread recording %.3f ms median, %.3f ms p99, %.3f ms max a frame (%llu frames)", what,
           v[n / 2] / 1e3, v[n * 99 / 100] / 1e3, v[n - 1] / 1e3, (unsigned long long)n);
    free(v);
}

extern "C" void vk_fg_mark(VkCommandBuffer cb, int which) {
    if (!g.qp) return;
    if (which == FG_T_MV0) {   // the frame's slot: its last frame's results are read, then it is reset
        g.qslot = (g.qslot + 1) % TSLOTS;
        if (g.qmask[g.qslot] == (1u << FG_T_N) - 1) {
            uint64_t q[FG_T_N];
            if (vkGetQueryPoolResults(vk_ctx()->device, g.qp, g.qslot * FG_T_N, FG_T_N, sizeof q, q, sizeof q[0],
                                      VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
                double ms = vk_ctx()->props.limits.timestampPeriod / 1e6;
                double d[4] = {(double)(q[FG_T_MV1] - q[FG_T_MV0]) * ms, (double)(q[FG_T_PREP1] - q[FG_T_PREP0]) * ms,
                               (double)(q[FG_T_HL1] - q[FG_T_HL0]) * ms, (double)(q[FG_T_FI1] - q[FG_T_FI0]) * ms};
                for (int i = 0; i < 4; i++) g.gpu[i] += d[i], g.gpu_run[i] += d[i];
                g.timed++, g.timed_run++;
            }
        }
        g.qmask[g.qslot] = 0;
        vkCmdResetQueryPool(cb, g.qp, g.qslot * FG_T_N, FG_T_N);
    }
    vkCmdWriteTimestamp2(cb, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, g.qp, g.qslot * FG_T_N + (uint32_t)which);
    g.qmask[g.qslot] |= 1u << which;
}

extern "C" void vk_fg_cpu(uint64_t ns) { g.cpu_frame += ns; }

// ---------------------------------------------------------------- images
static void full_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, NULL, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_MEMORY_WRITE_BIT, VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, di.memoryBarrierCount = 1, di.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cb, &di);
}

static bool img_make(VkCtx *c, VkCommandBuffer cb, Img *m, uint32_t w, uint32_t h, VkFormat f, VkImageUsageFlags u) {
    VkImageCreateInfo ii = {};
    ii.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, ii.imageType = VK_IMAGE_TYPE_2D, ii.format = f;
    ii.extent = {w, h, 1}, ii.mipLevels = 1, ii.arrayLayers = 1, ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL, ii.usage = u, ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VmaAllocationCreateInfo ai = {};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
    if (vmaCreateImage(c->vma, &ii, &ai, &m->img, &m->mem, NULL) != VK_SUCCESS) return m->img = VK_NULL_HANDLE, false;
    VkImageMemoryBarrier2 b = {};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    b.srcStageMask = b.dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
    b.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;
    b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
    b.srcQueueFamilyIndex = b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = m->img, b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    VkDependencyInfo di = {};
    di.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, di.imageMemoryBarrierCount = 1, di.pImageMemoryBarriers = &b;
    vkCmdPipelineBarrier2(cb, &di);
    return true;
}

// The HUD-less copies and the generated frames at w x h, two of each (the present of the frame before may still read
// the other pair). Another size or format: the old ones go once every present and submission before is done.
// hl_fmt RGBA8 UNORM: the window texture's bytes, through hl_srgb. A float hl_fmt (HDR): the float picture's values,
// the generated frame in RGBA16F (the SDK keeps a weight in the output's alpha between its passes, so a format without
// alpha will not do), and with conv the image for the float picture's RGBA16F copy.
static bool images_for(VkCommandBuffer cb, uint32_t w, uint32_t h, VkFormat hl_fmt, bool conv) {
    if (g.hl[0].img && g.iw == w && g.ih == h && g.ifmt == hl_fmt && g.iconv == conv) return true;
    VkCtx *c = vk_ctx();
    if (g.hl[0].img) {
        vk_present_drain();
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        g.show_out = g.show_hl = VK_NULL_HANDLE;
    }
    fc_flush_pictures();   // the pictures are being remade: their cached views go before the images do
    if (g.hl_srgb_view) vkDestroyImageView(c->device, g.hl_srgb_view, NULL), g.hl_srgb_view = VK_NULL_HANDLE;
    img_free(c, &g.hl_srgb), img_free(c, &g.cur);
    for (int i = 0; i < 2; i++) img_free(c, &g.hl[i]), img_free(c, &g.out[i]);
    const VkImageUsageFlags t = VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    bool hdr = is_float(hl_fmt);
    VkFormat out_fmt = hdr ? VK_FORMAT_R16G16B16A16_SFLOAT : VK_FORMAT_R8G8B8A8_UNORM;
    bool ok = hdr || img_make(c, cb, &g.hl_srgb, w, h, VK_FORMAT_R8G8B8A8_SRGB, t | VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT);
    if (ok && !hdr) {   // (no view: hudless_draw falls back to the blit)
        VkImageViewCreateInfo vi = {};
        vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, vi.image = g.hl_srgb.img;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D, vi.format = VK_FORMAT_R8G8B8A8_SRGB;
        vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        if (vkCreateImageView(c->device, &vi, NULL, &g.hl_srgb_view) != VK_SUCCESS) g.hl_srgb_view = VK_NULL_HANDLE;
    }
    if (ok && conv) ok = img_make(c, cb, &g.cur, w, h, VK_FORMAT_R16G16B16A16_SFLOAT, t | VK_IMAGE_USAGE_SAMPLED_BIT);
    for (int i = 0; i < 2 && ok; i++)
        ok = img_make(c, cb, &g.hl[i], w, h, hl_fmt, t | VK_IMAGE_USAGE_SAMPLED_BIT) &&
             img_make(c, cb, &g.out[i], w, h, out_fmt, t | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT);
    if (!ok) {
        rt_log("fg: no memory for the %ux%u pictures: frame generation off for this run", w, h);
        g.failed = true;
        return false;
    }
    g.iw = w, g.ih = h, g.ifmt = hl_fmt, g.ofmt = out_fmt, g.iconv = conv;
    return true;
}

// The format the SDK gets a float picture in: its own when the device can make the SDK's copy of it (a storage image,
// which Vulkan does not require of B10G11R11), else RGBA16F, which holds every value of the smaller float formats.
static VkFormat hdr_format(VkFormat pic) {
    static VkFormat asked, answer;
    if (pic == asked) return answer;
    asked = pic, answer = VK_FORMAT_R16G16B16A16_SFLOAT;
    VkImageFormatProperties ip;
    if (is_float(pic) &&
        vkGetPhysicalDeviceImageFormatProperties(vk_ctx()->phys, pic, VK_IMAGE_TYPE_2D, VK_IMAGE_TILING_OPTIMAL,
                                                 VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                                                 VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT, 0,
                                                 &ip) == VK_SUCCESS)
        answer = pic;
    else
        rt_log("fg: HDR: the device makes no storage image of the float picture's format %d: it is interpolated as "
               "RGBA16F copies", (int)pic);
    return answer;
}

// The scRGB luminance range for the float picture, in nits where scRGB's 1.0 is 80: the SDK takes
// (value - min / 80) / ((max - min) / 80) as linear light, and its optical flow stores L* of that times 255 in a byte,
// so the brightest value has to come out at 1 or below. shaders/hdr_tonemap.frag rolls off at peak / ui times the HUD's
// white per Rec. 2020 channel; its gamma correction per Rec. 709 channel and the game's passes after it are not held
// to that, hence the headroom.
#define HDR_HEADROOM 1.25f
static float hdr_range(void) {
    float s[4];
    vk_hdr_support(s);
    return 80.0f * s[0] * s[1] * HDR_HEADROOM;
}

static FfxResource res(VkImage img, VkFormat f, uint32_t w, uint32_t h, bool write, const wchar_t *name) {
    VkImageCreateInfo ci = {};
    ci.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ci.imageType = VK_IMAGE_TYPE_2D;
    ci.format = f;
    ci.extent = {w, h, 1};
    ci.mipLevels = 1;
    ci.arrayLayers = 1;
    ci.samples = VK_SAMPLE_COUNT_1_BIT;
    ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT | (write ? VK_IMAGE_USAGE_STORAGE_BIT : 0);
    // (every image of the runtime is in GENERAL: the backend takes both states as GENERAL and leaves them so)
    return ffxGetResourceVK((void *)img, ffxGetImageResourceDescriptionVK(img, ci, write ? FFX_RESOURCE_USAGE_UAV
                            : FFX_RESOURCE_USAGE_READ_ONLY), name, write ? FFX_RESOURCE_STATE_UNORDERED_ACCESS
                            : FFX_RESOURCE_STATE_GENERIC_READ);
}

static FfxResource shared(int i) { return g.shared.fpGetResource(&g.shared, g.res[i]); }

static VkFormat unorm_of(VkFormat f) {  // (the bytes as written: an sRGB image is interpolated as stored)
    return f == VK_FORMAT_R8G8B8A8_SRGB ? VK_FORMAT_R8G8B8A8_UNORM : f == VK_FORMAT_B8G8R8A8_SRGB ? VK_FORMAT_B8G8R8A8_UNORM : f;
}

// The frameTimeDelta both SDK calls get (prepare's the SDK ignores; the dispatch's is the one it weighs history by).
// Measured between prepares it is wall time on the replay thread: with replay workers the prepare runs after variable
// chunk contention, so a stall gives one long dt and the catch-up frames short ones, while the game simulated smoothed
// steps (frame_rate.c) and the motion vectors belong to that step. TOTK_FG_DT picks what the SDK is told instead:
// raw, the measured interval (the default, as before); ema, an exponential average of it (alpha 0.2); step, the
// simulation step itself (frame_step_now_s). A pause of 30-99 ms passes through raw and ema as it is; at 100 ms and
// over, and on the first frame, every mode falls back to 16.67 ms and the ema reseeds. vk_dlaa.c fsr_evaluate applies
// the same knob to the scene upscaler's delta, with an ema of its own.
static float dt_pick(double dt) {
    double step = frame_step_now_s() * 1000.0;
    if (!(dt > 0.0 && dt < 100.0)) {
        g.dt_ema = 0;
        if (g.times && dt >= 100.0) g.dt_win.gaps++, g.dt_run.gaps++;
        return 16.67f;
    }
    if (g.times) {   // how far the measured interval strays from the step the motion vectors belong to (dt_log)
        double diff = dt - step, a = fabs(diff);
        int b = a < 1 ? 0 : a < 2 ? 1 : a < 3 ? 2 : a < 5 ? 3 : a < 10 ? 4 : 5;
        for (int i = 0; i < 2; i++) {
            auto &s = i ? g.dt_run : g.dt_win;
            s.n++, s.bucket[b]++, s.sum += dt, s.sq += dt * dt, s.step_sum += step, s.step_sq += step * step,
                s.diff_sum += diff, s.diff_sq += diff * diff;
        }
    }
    g.dt_ema = g.dt_ema ? g.dt_ema + 0.2f * ((float)dt - g.dt_ema) : (float)dt;
    if (g.dt_mode == 1) return g.dt_ema;
    if (g.dt_mode == 2 && step > 0.0 && step < 100.0) return (float)step;
    return (float)dt;
}

static void dt_log(const char *what) {
    auto &s = !strcmp(what, "over the run") ? g.dt_run : g.dt_win;
    if (!s.n) return;
    double n = (double)s.n, mean = s.sum / n, step = s.step_sum / n, diff = s.diff_sum / n;
    auto sd = [&](double sq, double m) { double v = sq / n - m * m; return v > 0 ? sqrt(v) : 0.0; };
    rt_log("fg dt %s: mode %s, measured %.3f+-%.3f ms, sim step %.3f+-%.3f ms, diff %+.3f+-%.3f ms, |diff| under "
           "1/2/3/5/10 ms and over: %llu/%llu/%llu/%llu/%llu/%llu (%llu frames, %llu gaps of 100 ms and over)", what,
           g.dt_mode == 1 ? "ema" : g.dt_mode == 2 ? "step" : "raw", mean, sd(s.sq, mean), step, sd(s.step_sq, step),
           diff, sd(s.diff_sq, diff), (unsigned long long)s.bucket[0], (unsigned long long)s.bucket[1],
           (unsigned long long)s.bucket[2], (unsigned long long)s.bucket[3], (unsigned long long)s.bucket[4],
           (unsigned long long)s.bucket[5], (unsigned long long)s.n, (unsigned long long)s.gaps);
}

// ---------------------------------------------------------------- the frame
extern "C" int vk_fg_prepare(VkCommandBuffer cb, const VkFgScene *s) {
    g.prepared = false;
    g.char_mask = s->char_mask;   // read by this frame's vk_fg_generate, cleared by vk_fg_frame
    if (g.failed || !g.scratch_shared) return 0;
    // The game's dynamic resolution moves the scene between sizes (1600x896, 1432x808 and 1280x720 under a 1920x1080
    // output, seen within seconds in the town) and each remake waits for the device to idle (89 ms measured). The
    // contexts are made for a largest scene, the output's size (or a larger scene's, once one comes), and each frame
    // passes its own size as the SDK's renderSize: the SDK sizes its own images by maxRenderSize, dispatches over
    // renderSize and divides the motion vector scale by it, as its dynamic resolution path intends.
    FgConfig want = {s->ow, s->oh, s->w > s->ow ? s->w : s->ow, s->h > s->oh ? s->h : s->oh, g.win_fmt,
                     (uint32_t)s->inverted, (uint32_t)s->infinite};
    if (g.live) {   // a scene the contexts hold keeps them; a larger one makes them for the largest of both
        if (g.cfg.render_w > want.render_w) want.render_w = g.cfg.render_w;
        if (g.cfg.render_h > want.render_h) want.render_h = g.cfg.render_h;
    }
    if (!g.live || memcmp(&g.cfg, &want, sizeof want)) {
        // what the old contexts recorded is queued or submitted: every submission done before they go
        VkCtx *c = vk_ctx();
        vk_queue_lock();
        vkDeviceWaitIdle(c->device);
        vk_queue_unlock();
        sdk_destroy();
        if (!create(c, &want)) {
            rt_log("fg: the contexts could not be made again: frame generation off for this run");
            sdk_destroy();
            g.failed = true;
            return 0;
        }
        g.chain = false;
        rt_log("fg: contexts %llu made for a %ux%u output from scenes up to %ux%u, %s depth%s, window texture format %d",
               (unsigned long long)++g.made, want.display_w, want.display_h, want.render_w, want.render_h,
               want.inverted ? "inverted" : "standard", want.infinite ? " without a far plane" : "", (int)want.color_format);
    }
    uint64_t now = kern_now_ns();
    double dt = g.last_prep_ns ? (double)(now - g.last_prep_ns) / 1e6 : 0.0;
    g.last_prep_ns = now;
    g.dt_ms = dt_pick(dt);   // raw, ema or the sim step (TOTK_FG_DT); the dispatch reads the same g.dt_ms
    g.near_m = s->near_m, g.far_m = s->far_m, g.fov_y = s->fov_y;
    // a frame at another scene size than the last: last frame's dilated depth and vectors are of the other size, and
    // the interpolation starts over from this one
    bool resized = s->w != g.rw || s->h != g.rh;
    g.rw = s->w, g.rh = s->h;
    g.toggle ^= 1;
    FfxFrameInterpolationPrepareDescription pd = {};
    pd.commandList = ffxGetCommandListVK(cb);
    pd.renderSize = {s->w, s->h};
    // the vectors are last frame's window position minus this frame's in scene pixels, y down: the SDK's convention
    // at a scale of one (its constant divides by the render size)
    pd.motionVectorScale = {1.0f, 1.0f};
    pd.jitterOffset = {s->jx, s->jy};
    pd.frameTimeDelta = g.dt_ms;
    pd.cameraNear = s->near_m;
    pd.cameraFar = s->far_m;
    pd.viewSpaceToMetersFactor = 1;  // (TotK's units are metres)
    pd.cameraFovAngleVertical = s->fov_y;
    pd.depth = res(s->depth, VK_FORMAT_D32_SFLOAT, s->w, s->h, false, L"FG_Depth");
    pd.motionVectors = res(s->mv, VK_FORMAT_R16G16_SFLOAT, s->w, s->h, false, L"FG_MotionVectors");
    pd.frameID = ++g.frame_id;
    pd.dilatedDepth = shared(R_DILATED_DEPTH + g.toggle);
    pd.dilatedMotionVectors = shared(R_DILATED_MV + g.toggle);
    pd.reconstructedPrevDepth = shared(R_PREV_DEPTH + g.toggle);
    memcpy(pd.cameraPosition, s->pos, sizeof pd.cameraPosition);
    memcpy(pd.cameraUp, s->up, sizeof pd.cameraUp);
    memcpy(pd.cameraRight, s->right, sizeof pd.cameraRight);
    memcpy(pd.cameraForward, s->fwd, sizeof pd.cameraForward);
    vk_fg_mark(cb, FG_T_PREP0);
    uint64_t t0 = kern_now_ns();
    rec_drain();   // the SDK records into cb itself: the recorder must have made every call queued before
    uint64_t t1 = kern_now_ns();
    FfxErrorCode e = ffxFrameInterpolationPrepare(&g.fi, &pd);
    uint64_t t2 = kern_now_ns();
    g.drain_ns += t1 - t0, g.sdk_ns += t2 - t1, g.prep_ns += t2 - t1;
    vk_fg_mark(cb, FG_T_PREP1);
    if (e != FFX_OK) {
        rt_log("fg: the SDK's prepare failed (%#x): frame generation off for this run", (unsigned)e);
        g.failed = true;
        return 0;
    }
    g.reset = s->reset || !g.chain || resized;
    g.resized += resized && g.chain;
    g.prepared = true;
    return 1;
}

static void blit_whole(VkCommandBuffer cb, VkImage src, uint32_t level, uint32_t layer, VkImage dst, uint32_t w, uint32_t h) {
    VkImageBlit b = {};
    b.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1};
    b.srcOffsets[1] = {(int32_t)w, (int32_t)h, 1};
    b.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    b.dstOffsets[1] = {(int32_t)w, (int32_t)h, 1};
    vkCmdBlitImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &b, VK_FILTER_NEAREST);
    full_barrier(cb);
}

static void copy_whole(VkCommandBuffer cb, VkImage src, uint32_t level, uint32_t layer, VkImage dst, uint32_t w, uint32_t h) {
    VkImageCopy cp = {};
    cp.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, layer, 1};
    cp.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    cp.extent = {w, h, 1};
    vkCmdCopyImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &cp);
    full_barrier(cb);
}

static bool hudless_pipeline(VkCtx *c) {
    if (hd.tried) return hd.ok;
    hd.tried = true;
    hd.push = vk_pipeline_push_fn();
    VkDescriptorSetLayoutBinding b = {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_FRAGMENT_BIT, NULL};
    VkDescriptorSetLayoutCreateInfo dci = {};
    dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, dci.bindingCount = 1, dci.pBindings = &b;
    VkPipelineLayoutCreateInfo lci = {};
    lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, lci.setLayoutCount = 1, lci.pSetLayouts = &hd.dsl;
    VkShaderModuleCreateInfo vmi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof hdr_fullscreen_spv,
                                    hdr_fullscreen_spv};
    VkShaderModuleCreateInfo fmi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof fg_hudless_spv,
                                    fg_hudless_spv};
    VkShaderModule vs = VK_NULL_HANDLE, fs = VK_NULL_HANDLE;
    bool ok = hd.push && vkCreateDescriptorSetLayout(c->device, &dci, NULL, &hd.dsl) == VK_SUCCESS &&
              vkCreatePipelineLayout(c->device, &lci, NULL, &hd.layout) == VK_SUCCESS &&
              vkCreateShaderModule(c->device, &vmi, NULL, &vs) == VK_SUCCESS &&
              vkCreateShaderModule(c->device, &fmi, NULL, &fs) == VK_SUCCESS;
    if (ok) {
        VkPipelineShaderStageCreateInfo st[2] = {};
        st[0].sType = st[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        st[0].stage = VK_SHADER_STAGE_VERTEX_BIT, st[0].module = vs, st[0].pName = "main";
        st[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT, st[1].module = fs, st[1].pName = "main";
        VkPipelineVertexInputStateCreateInfo vi = {};
        vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
        VkPipelineInputAssemblyStateCreateInfo ia = {};
        ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
        ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        VkPipelineViewportStateCreateInfo vp = {};   // (counts come with the dynamic state)
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        VkPipelineRasterizationStateCreateInfo rs = {};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.polygonMode = VK_POLYGON_MODE_FILL, rs.cullMode = VK_CULL_MODE_NONE, rs.lineWidth = 1.0f;
        VkPipelineMultisampleStateCreateInfo ms = {};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        VkPipelineColorBlendAttachmentState ba = {};
        ba.colorWriteMask = 0xf;
        VkPipelineColorBlendStateCreateInfo cbs = {};
        cbs.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, cbs.attachmentCount = 1;
        cbs.pAttachments = &ba;
        VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT_WITH_COUNT, VK_DYNAMIC_STATE_SCISSOR_WITH_COUNT};
        VkPipelineDynamicStateCreateInfo ds = {};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, ds.dynamicStateCount = 2, ds.pDynamicStates = dyn;
        VkFormat f = VK_FORMAT_R8G8B8A8_SRGB;
        VkPipelineRenderingCreateInfo ri = {};
        ri.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO, ri.colorAttachmentCount = 1;
        ri.pColorAttachmentFormats = &f;
        VkGraphicsPipelineCreateInfo gi = {};
        gi.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, gi.pNext = &ri, gi.stageCount = 2, gi.pStages = st;
        gi.pVertexInputState = &vi, gi.pInputAssemblyState = &ia, gi.pViewportState = &vp, gi.pRasterizationState = &rs;
        gi.pMultisampleState = &ms, gi.pColorBlendState = &cbs, gi.pDynamicState = &ds, gi.layout = hd.layout;
        ok = vkCreateGraphicsPipelines(c->device, VK_NULL_HANDLE, 1, &gi, NULL, &hd.pipe) == VK_SUCCESS;
    }
    if (vs) vkDestroyShaderModule(c->device, vs, NULL);
    if (fs) vkDestroyShaderModule(c->device, fs, NULL);
    if (!ok) {
        rt_log("fg: the HUD-less copy's draw could not be made: a blit copies the picture before the HUD, and the SDK "
               "may take pixels where its encode differs from the game's for HUD");
        hudless_draw_release(c);
        hd.tried = true;
        return false;
    }
    return hd.ok = true;
}

// The picture before the HUD into hl_srgb by a draw: the colour output's sRGB encode is the one the game's last draw
// into the window texture goes through (see step 2 at the top). A view of the picture per frame, destroyed once the
// GPU is past this submission (its image may go between frames).
static bool hudless_draw(VkCommandBuffer cb, VkImage src, VkFormat fmt, uint32_t level, uint32_t layer, uint32_t w,
                         uint32_t h) {
    VkCtx *c = vk_ctx();
    if (!g.hl_srgb_view || !hudless_pipeline(c)) return false;
    VkImageViewCreateInfo vi = {};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, vi.image = src, vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt, vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level, 1, layer, 1};
    VkImageView sv = VK_NULL_HANDLE;
    if (vkCreateImageView(c->device, &vi, NULL, &sv) != VK_SUCCESS) return false;
    VkRenderingAttachmentInfo ca = {};
    ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO, ca.imageView = g.hl_srgb_view;
    ca.imageLayout = VK_IMAGE_LAYOUT_GENERAL, ca.loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
    VkRenderingInfo ri = {};
    ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO, ri.renderArea = {{0, 0}, {w, h}}, ri.layerCount = 1;
    ri.colorAttachmentCount = 1, ri.pColorAttachments = &ca;
    vkCmdBeginRendering(cb, &ri);
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, hd.pipe);
    VkViewport v = {0, 0, (float)w, (float)h, 0, 1};
    VkRect2D sc = {{0, 0}, {w, h}};
    vkCmdSetViewportWithCount(cb, 1, &v);
    vkCmdSetScissorWithCount(cb, 1, &sc);
    VkDescriptorImageInfo ii = {VK_NULL_HANDLE, sv, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet wr = {};
    wr.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, wr.dstBinding = 0, wr.descriptorCount = 1;
    wr.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, wr.pImageInfo = &ii;
    rec_push(hd.push, cb, VK_PIPELINE_BIND_POINT_GRAPHICS, hd.layout, 0, 1, &wr);
    vkCmdDraw(cb, 3, 1, 0, 0);
    vkCmdEndRendering(cb);
    full_barrier(cb);
    vk_defer_view(sv);
    return true;
}

extern "C" int vk_fg_hudless(VkCommandBuffer cb, VkImage src, VkFormat fmt, uint32_t level, uint32_t layer, uint32_t w,
                             uint32_t h, int hdr) {
    if (!g.prepared || g.failed) return 0;
    VkFormat hf = hdr ? hdr_format(fmt) : VK_FORMAT_R8G8B8A8_UNORM;
    if (!images_for(cb, w, h, hf, hdr && hf != fmt)) return 0;
    vk_fg_mark(cb, FG_T_HL0);
    if (!hdr) {
        if (!hudless_draw(cb, src, fmt, level, layer, w, h)) blit_whole(cb, src, level, layer, g.hl_srgb.img, w, h);
        copy_whole(cb, g.hl_srgb.img, 0, 0, g.hl[g.k].img, w, h);
    } else if (hf == fmt) {
        copy_whole(cb, src, level, layer, g.hl[g.k].img, w, h);
    } else {
        blit_whole(cb, src, level, layer, g.hl[g.k].img, w, h);
    }
    vk_fg_mark(cb, FG_T_HL1);
    g.hl_ok = true, g.hl_hdr = hdr != 0, g.pic_fmt = fmt;
    return 1;
}

// ---- shots (TOTK_FG_SHOT=<frame>): the window texture, the generated and the HUD-less picture of three frames from
// there, as PNGs in TOTK_FG_SHOT_DIR (fg_<frame>_real.png, _gen.png, _hudless.png). HDR: the float pictures, clipped
// at the HUD's white and sRGB-encoded; the log line of each names its largest channel value before the clip.
struct Shot {
    VkBuffer buf;
    VmaAllocation mem;
    void *map;
    uint32_t w, h;
    int bgra;
    VkFormat fmt;
    char path[300];
};

// An unsigned float of 5 exponent bits and mbits of mantissa: the fields of B10G11R11, and a half float without its sign
static float ufloat(uint32_t v, int mbits) {
    uint32_t e = v >> mbits, m = v & ((1u << mbits) - 1);
    if (e == 31) return m ? NAN : INFINITY;
    return e ? ldexpf((float)(m | 1u << mbits), (int)e - 15 - mbits) : ldexpf((float)m, -14 - mbits);
}

// The float picture in s->map to sRGB bytes in its place (4 bytes a pixel, the source's are 4 or 8)
static void shot_float(Shot *s) {
    uint8_t *p = (uint8_t *)s->map;
    float top = 0;
    size_t bad = 0, over = 0, n = (size_t)s->w * s->h;
    for (size_t i = 0; i < n; i++) {
        float c[3];
        if (s->fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
            uint32_t v;
            memcpy(&v, p + 4 * i, 4);
            c[0] = ufloat(v & 0x7ff, 6), c[1] = ufloat(v >> 11 & 0x7ff, 6), c[2] = ufloat(v >> 22, 5);
        } else {
            uint16_t v[3];
            memcpy(v, p + 8 * i, 6);
            for (int k = 0; k < 3; k++) c[k] = v[k] & 0x8000 ? -ufloat(v[k] & 0x7fff, 10) : ufloat(v[k], 10);
        }
        bool hi = false;
        for (int k = 0; k < 3; k++) {
            if (!isfinite(c[k])) bad++, c[k] = 0;
            if (c[k] > top) top = c[k];
            hi |= c[k] > 1.0f;
            float l = fminf(fmaxf(c[k], 0.0f), 1.0f);
            p[4 * i + k] = (uint8_t)((l <= 0.0031308f ? 12.92f * l : 1.055f * powf(l, 1.0f / 2.4f) - 0.055f) * 255.0f + 0.5f);
        }
        over += hi;
    }
    rt_log("fg: shot %s: format %d, largest channel value %.4f (1 = the HUD's white), %zu of %zu pixels above 1, %zu "
           "channel values not finite", s->path, (int)s->fmt, top, over, n, bad);
}

static void shot_write(void *arg) {
    Shot *s = (Shot *)arg;
    VkCtx *c = vk_ctx();
    vmaInvalidateAllocation(c->vma, s->mem, 0, VK_WHOLE_SIZE);
    uint8_t *p = (uint8_t *)s->map;
    if (is_float(s->fmt)) shot_float(s);
    if (s->bgra)
        for (size_t i = 0; i < (size_t)s->w * s->h; i++) {
            uint8_t t = p[4 * i];
            p[4 * i] = p[4 * i + 2], p[4 * i + 2] = t;
        }
    for (size_t i = 0; i < (size_t)s->w * s->h; i++) p[4 * i + 3] = 255;
    rt_write_png(s->path, p, s->w, s->h);
    if (!is_float(s->fmt)) rt_log("fg: shot %s", s->path);
    vmaDestroyBuffer(c->vma, s->buf, s->mem);
    free(s);
}

static void shot(VkCommandBuffer cb, uint64_t fence, VkImage img, VkFormat f, uint32_t w, uint32_t h, uint64_t frame,
                 const char *kind) {
    if (is_float(f) && f != VK_FORMAT_R16G16B16A16_SFLOAT && f != VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
        static int said;
        if (!said) said = 1, rt_log("fg: no shot of format %d (shot_float reads RGBA16F and B10G11R11 only)", (int)f);
        return;
    }
    VkCtx *c = vk_ctx();
    Shot *s = (Shot *)calloc(1, sizeof *s);
    if (!s) return;
    VkBufferCreateInfo bi = {};
    bi.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bi.size = (VkDeviceSize)w * h * (f == VK_FORMAT_R16G16B16A16_SFLOAT ? 8 : 4);
    bi.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VmaAllocationCreateInfo ai = {};
    ai.usage = VMA_MEMORY_USAGE_AUTO_PREFER_HOST;
    ai.flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT;
    VmaAllocationInfo info;
    if (vmaCreateBuffer(c->vma, &bi, &ai, &s->buf, &s->mem, &info) != VK_SUCCESS) return free(s);
    s->map = info.pMappedData, s->w = w, s->h = h, s->fmt = f;
    s->bgra = f == VK_FORMAT_B8G8R8A8_UNORM || f == VK_FORMAT_B8G8R8A8_SRGB;
    snprintf(s->path, sizeof s->path, "%s/fg_%llu_%s.png", g.shot_dir, (unsigned long long)frame, kind);
    VkBufferImageCopy r = {};
    r.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    r.imageExtent = {w, h, 1};
    vkCmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_GENERAL, s->buf, 1, &r);
    vk_completion_add(fence, shot_write, s);
}

// Before a generate's dispatches: the submission of the generate FFX_MAX_QUEUED_FRAMES - 1 back must be done, since
// the backend destroys that one's views now. Long done with two or three frames in flight; else waited for (counted).
// False after a 2 s wait: the GPU is stuck or lost, and the dispatch must not run.
static bool fg_wait_ring(uint64_t fence) {
    if (g.ring_n >= FFX_MAX_QUEUED_FRAMES - 1) {
        uint64_t back = g.ring[(g.ring_n + 1) % FFX_MAX_QUEUED_FRAMES];
        if (back && vk_sync_fence_done() < back) {
            if (!g.ring_waits++) rt_log("fg: waiting for the submission of a generated frame %d back (more frames in "
                                        "flight than the SDK's rings hold)", FFX_MAX_QUEUED_FRAMES - 1);
            if (!vk_sync_fence_wait(back, 2000000000ull)) {
                rt_log("fg: the submission %llu of a generated frame %d back is not done after 2 s: frame generation off "
                       "for this run", (unsigned long long)back, FFX_MAX_QUEUED_FRAMES - 1);
                return false;
            }
        }
    }
    g.ring[g.ring_n++ % FFX_MAX_QUEUED_FRAMES] = fence;
    return true;
}

static bool char_mask_pipeline(VkCtx *c) {
    if (cm.tried) return cm.ok;
    cm.tried = true;
    cm.push = vk_pipeline_push_fn();
    VkDescriptorSetLayoutBinding b[3] = {
        {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, NULL}};
    VkDescriptorSetLayoutCreateInfo dci = {};
    dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, dci.bindingCount = 3, dci.pBindings = b;
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 16};
    VkPipelineLayoutCreateInfo lci = {};
    lci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, lci.setLayoutCount = 1, lci.pSetLayouts = &cm.dsl;
    lci.pushConstantRangeCount = 1, lci.pPushConstantRanges = &pr;
    VkSamplerCreateInfo si = {};
    si.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, si.magFilter = VK_FILTER_NEAREST;
    si.minFilter = VK_FILTER_NEAREST, si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    VkShaderModuleCreateInfo mi = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, NULL, 0, sizeof fg_char_mask_spv,
                                   fg_char_mask_spv};
    VkShaderModule m = VK_NULL_HANDLE;
    bool ok = cm.push && vkCreateDescriptorSetLayout(c->device, &dci, NULL, &cm.dsl) == VK_SUCCESS &&
              vkCreatePipelineLayout(c->device, &lci, NULL, &cm.layout) == VK_SUCCESS &&
              vkCreateSampler(c->device, &si, NULL, &cm.samp) == VK_SUCCESS &&
              vkCreateShaderModule(c->device, &mi, NULL, &m) == VK_SUCCESS;
    if (ok) {
        VkComputePipelineCreateInfo ci = {};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT, ci.stage.module = m, ci.stage.pName = "main";
        ci.layout = cm.layout;
        ok = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &cm.pipe) == VK_SUCCESS;
    }
    if (m) vkDestroyShaderModule(c->device, m, NULL);
    if (!ok) {
        rt_log("fg: the character mask composite could not be set up: generated frames go out as the SDK made "
               "them (fg_char_mask does nothing this run)");
        char_mask_release(c);
        cm.tried = true;
        return false;
    }
    return cm.ok = true;
}

// TOTK_FG_CHAR_MASK: this frame's real picture over the generated one where the character mask covers it
// (shaders/fg_char_mask.comp says why and what it costs). Recorded in vk_fg_generate after the interpolation and
// its full barrier, so the mask mv_pass wrote at the scene's end and the window texture are both visible, and the
// present's blit and the fg_shot copies after it read the composited picture. The mask is at the scene's size
// (g.rw x g.rh), the pictures at the output's. Skipped on a reset frame (no history, nothing interpolated to
// ghost), under the SDK's debug view (it would paint over the view being checked) and on the HDR float path
// (frame generation is off there anyway, vk_fg_wanted); a window texture that is not RGBA8 bytes is left alone
// too, as the composite writes the generated RGBA8 image's bytes. Views of the window texture (through its UNORM
// twin, its bytes as the SDK read them) and of the generated picture are made per frame and deferred, as
// hudless_draw's are; the mask's view is vk_dlaa.c's, alive until the next frame's mv_pass.
static void char_mask_composite(VkCommandBuffer cb, VkImage win, VkFormat wf, uint32_t w, uint32_t h, VkImage out) {
    if (!g.char_mask || g.reset || g.debug || g.hl_hdr) return;
    if (wf != VK_FORMAT_R8G8B8A8_UNORM || g.ofmt != VK_FORMAT_R8G8B8A8_UNORM) {
        static int said;
        if (!said)
            said = 1, rt_log("fg: fg_char_mask does nothing with a window texture of format %d (the composite writes "
                             "RGBA8 bytes)", (int)wf);
        return;
    }
    VkCtx *c = vk_ctx();
    if (!char_mask_pipeline(c)) return;
    VkImageViewCreateInfo vi = {};
    vi.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    vi.image = win, vi.format = wf;
    VkImageView wv = VK_NULL_HANDLE, ov = VK_NULL_HANDLE;
    if (vkCreateImageView(c->device, &vi, NULL, &wv) != VK_SUCCESS) return;
    vi.image = out, vi.format = g.ofmt;
    if (vkCreateImageView(c->device, &vi, NULL, &ov) != VK_SUCCESS) return vk_defer_view(wv);
    VkDescriptorImageInfo ii[3] = {{cm.samp, g.char_mask, VK_IMAGE_LAYOUT_GENERAL},
                                   {cm.samp, wv, VK_IMAGE_LAYOUT_GENERAL},
                                   {VK_NULL_HANDLE, ov, VK_IMAGE_LAYOUT_GENERAL}};
    VkWriteDescriptorSet wr[3] = {};
    for (int i = 0; i < 3; i++) {
        wr[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, wr[i].dstBinding = (uint32_t)i;
        wr[i].descriptorCount = 1, wr[i].pImageInfo = &ii[i];
        wr[i].descriptorType = i < 2 ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    }
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, cm.pipe);
    rec_push(cm.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, cm.layout, 0, 3, wr);
    float pc[4] = {(float)w, (float)h, (float)g.rw, (float)g.rh};
    vkCmdPushConstants(cb, cm.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(cb, (w + 7) / 8, (h + 7) / 8, 1);
    full_barrier(cb);   // the present's blit and the shots read the generated picture after this
    vk_defer_view(wv), vk_defer_view(ov);
    if (!g.char_masked++)
        rt_log("fg: fg_char_mask compositing the real picture over the generated one on characters (%ux%u mask "
               "over %ux%u); fg_char_mask = 0 A/Bs it", g.rw, g.rh, w, h);
}

extern "C" int vk_fg_generate(VkCommandBuffer cb, uint64_t fence, uint64_t frame, VkImage win, VkFormat fmt, uint32_t w,
                              uint32_t h) {
    if (!g.prepared || !g.hl_ok || g.failed) return 0;
    VkFormat wf = unorm_of(fmt);
    if (g.hl_hdr) {
        if (fmt != g.pic_fmt) return 0;
        wf = g.ifmt;
    } else if (wf != VK_FORMAT_R8G8B8A8_UNORM && wf != VK_FORMAT_B8G8R8A8_UNORM) {
        static int said;
        if (!said) said = 1, rt_log("fg: the window texture's format %d is not 8-bit RGBA: no frame generated", (int)fmt);
        return 0;
    }
    if (wf != g.cfg.color_format || w != g.cfg.display_w || h != g.cfg.display_h || w != g.iw || h != g.ih) {
        g.win_fmt = wf;   // the next prepare makes the contexts for it
        static int said;
        if (said++ < 4)
            rt_log("fg: window texture %ux%u format %d against contexts for %ux%u format %d, HUD-less picture %ux%u: "
                   "no frame generated this time", w, h, (int)fmt, g.cfg.display_w, g.cfg.display_h,
                   (int)g.cfg.color_format, g.iw, g.ih);
        return 0;
    }
    if (!fg_wait_ring(fence)) {
        g.failed = true;
        return 0;
    }
    VkImage cur = win;
    float lum_max = 1;
    if (g.hl_hdr) {
        lum_max = hdr_range();
        if (lum_max != g.lum_max) {   // the same values now mean another light: nothing of the last frame's compares
            static int said;
            if (said++ < 8)
                rt_log("fg: HDR: the float picture (format %d) is interpolated%s, the generated frame is format %d; scRGB "
                       "with a luminance range of 0 to %.1f nits (the HUD's white, 1.0, at 80)", (int)fmt,
                       g.iconv ? " as RGBA16F copies" : "", (int)g.ofmt, lum_max);
            g.lum_max = lum_max, g.reset = true;
        }
        if (g.iconv) blit_whole(cb, win, 0, 0, cur = g.cur.img, w, h);
    }
    VkImage hl = g.hl[g.k].img, out = g.out[g.k].img;
    vk_fg_mark(cb, FG_T_FI0);
    uint64_t t0 = kern_now_ns();
    rec_drain();   // the SDK records into cb itself
    uint64_t t1 = kern_now_ns();
    FfxCommandList cl = ffxGetCommandListVK(cb);
    FfxBackbufferTransferFunction tf = g.hl_hdr ? FFX_BACKBUFFER_TRANSFER_FUNCTION_SCRGB
                                                : FFX_BACKBUFFER_TRANSFER_FUNCTION_SRGB;
    FfxResource hud_less = res(hl, g.ifmt, w, h, false, L"FG_HudlessColor");
    FfxOpticalflowDispatchDescription od = {};
    od.commandList = cl;
    od.color = hud_less;
    od.reset = g.reset;
    od.backbufferTransferFunction = tf;
    if (g.hl_hdr) od.minMaxLuminance = {0, lum_max};
    od.opticalFlowVector = shared(R_OF_VECTOR);
    od.opticalFlowSCD = shared(R_OF_SCD);
    FfxErrorCode e = ffxOpticalflowContextDispatch(&g.of, &od);
    if (e == FFX_OK) {
        FfxFrameInterpolationDispatchDescription dd = {};
        dd.flags = g.debug ? FFX_FRAMEINTERPOLATION_DISPATCH_DRAW_DEBUG_VIEW : 0;
        dd.commandList = cl;
        dd.displaySize = {w, h};
        dd.renderSize = {g.rw, g.rh};
        dd.currentBackBuffer = res(cur, wf, w, h, false, L"FG_Color");
        dd.currentBackBuffer_HUDLess = hud_less;
        dd.output = res(out, g.ofmt, w, h, true, L"FG_Output");
        dd.interpolationRect = {0, 0, (int)w, (int)h};
        dd.opticalFlowVector = shared(R_OF_VECTOR);
        dd.opticalFlowSceneChangeDetection = shared(R_OF_SCD);
        dd.opticalFlowBufferSize = {w / 8, h / 8};  // (unused by the shaders: the SDK's provider leaves it too)
        dd.opticalFlowScale = {1.0f / w, 1.0f / h};
        dd.opticalFlowBlockSize = 8;
        dd.cameraNear = g.near_m;
        dd.cameraFar = g.far_m;
        dd.cameraFovAngleVertical = g.fov_y;
        dd.viewSpaceToMetersFactor = 1;
        dd.frameTimeDelta = g.dt_ms;
        dd.reset = g.reset;
        dd.backBufferTransferFunction = tf;
        dd.minMaxLuminance[0] = 0;
        dd.minMaxLuminance[1] = lum_max;
        dd.frameID = g.frame_id;
        dd.dilatedDepth = shared(R_DILATED_DEPTH + g.toggle);
        dd.dilatedMotionVectors = shared(R_DILATED_MV + g.toggle);
        dd.reconstructedPrevDepth = shared(R_PREV_DEPTH + g.toggle);
        e = ffxFrameInterpolationDispatch(&g.fi, &dd);
    }
    g.drain_ns += t1 - t0, g.sdk_ns += kern_now_ns() - t1;
    full_barrier(cb);
    if (e == FFX_OK) char_mask_composite(cb, cur, wf, w, h, out);   // inside the FI timestamps, as the SDK's work
    vk_fg_mark(cb, FG_T_FI1);
    if (e != FFX_OK) {
        rt_log("fg: the SDK's optical flow or interpolation failed (%#x): frame generation off for this run", (unsigned)e);
        g.failed = true;
        return 0;
    }
    g.gen_ok = true;
    g.gen_win = win;
    g.gens++, g.resets += g.reset;
    if (g.gens == 1)
        rt_log("fg: first frame generated: %ux%u from a %ux%u scene (near %g m, far %g m, vertical field of view %.1f "
               "degrees), window texture format %d", w, h, g.rw, g.rh, g.near_m, g.far_m,
               g.fov_y * 57.29578f, (int)fmt);
    if (g.shot_w > 0 && !g.shot_at && frame_step_world_us() >= g.shot_w) g.shot_at = frame;
    if (g.shot_at && frame >= g.shot_at && frame < g.shot_at + 3) {
        shot(cb, fence, win, fmt, w, h, frame, "real");
        shot(cb, fence, out, g.ofmt, w, h, frame, g.reset ? "gen-reset" : "gen");
        shot(cb, fence, hl, g.ifmt, w, h, frame, "hudless");
        full_barrier(cb);
    }
    return 1;
}

extern "C" void vk_fg_frame(void) {
    if (g.prepared || g.cpu_frame) {
        if (g.cpu_us) g.cpu_us[g.ncpu % CPU_RING] = (uint32_t)(g.cpu_frame / 1000);
        g.ncpu++;
        if (!g.gen_ok) g.skipped++;
    }
    g.show_out_fmt = g.ofmt, g.show_hl_fmt = g.ifmt;
    g.show_out = g.gen_ok ? g.out[g.k].img : VK_NULL_HANDLE;
    g.show_win = g.gen_ok ? g.gen_win : VK_NULL_HANDLE;
    g.show_hl = g.hl_ok ? g.hl[g.k].img : VK_NULL_HANDLE;
    if (g.hl_ok) g.k ^= 1;
    g.chain = g.gen_ok;   // a frame without a generated picture breaks the chain: the next one starts over
    g.prepared = g.hl_ok = g.gen_ok = g.hl_hdr = false;
    g.char_mask = VK_NULL_HANDLE;   // vk_dlaa.c's view: the next frame's mv_pass may write or free its image
    g.cpu_frame = 0;
    if (g.gens >= g.gens_logged + LOG_EVERY) {
        static uint64_t from;
        rt_log("fg: %llu frames generated (%llu without history, %llu of them at a new scene size), %llu frames prepared "
               "without one, %llu with the character mask composited", (unsigned long long)g.gens,
               (unsigned long long)g.resets, (unsigned long long)g.resized, (unsigned long long)g.skipped,
               (unsigned long long)g.char_masked);
        if (g.timed) times_log("last frames", g.gpu, g.timed);
        cpu_log("last frames", from);
        uint64_t n = g.ncpu - from ? g.ncpu - from : 1;
        rt_log("fg cpu last frames: of it recorder drains %.3f ms, the SDK's recording %.3f ms (prepare %.3f ms) a frame "
               "(means)", g.drain_ns / 1e6 / n, g.sdk_ns / 1e6 / n, g.prep_ns / 1e6 / n);
        g.drain_run += g.drain_ns, g.sdk_run += g.sdk_ns, g.prep_run += g.prep_ns, g.drain_ns = g.sdk_ns = g.prep_ns = 0;
        if (g.times) dt_log("last frames"), memset(&g.dt_win, 0, sizeof g.dt_win);
        fc_log("last frames", g.gens);
        from = g.ncpu;
        memset(g.gpu, 0, sizeof g.gpu), g.timed = 0;
        g.gens_logged = g.gens;
    }
}

extern "C" void vk_fg_exit_log(void) {
    static int done;
    if (done || !g.ncpu) return;
    done = 1;
    rt_log("fg: over the run %llu frames generated (%llu without history, %llu of them at a new scene size), %llu "
           "frames prepared without one", (unsigned long long)g.gens, (unsigned long long)g.resets,
           (unsigned long long)g.resized, (unsigned long long)g.skipped);
    if (g.timed_run) times_log("over the run", g.gpu_run, g.timed_run);
    if (g.times) dt_log("over the run");
    fc_log("over the run", g.gens);
    cpu_log("over the run", 0);
    rt_log("fg cpu over the run: of it recorder drains %.3f ms, the SDK's recording %.3f ms (prepare %.3f ms) a frame "
           "(means)", (g.drain_run + g.drain_ns) / 1e6 / g.ncpu, (g.sdk_run + g.sdk_ns) / 1e6 / g.ncpu,
           (g.prep_run + g.prep_ns) / 1e6 / g.ncpu);
}

extern "C" VkImage vk_fg_present_gen(VkImage presented, VkFormat *fmt) {
    if (g.test || !g.show_out || presented != g.show_win) return VK_NULL_HANDLE;
    *fmt = g.show_out_fmt;
    return g.show_out;
}

extern "C" int vk_fg_present_swap(VkImage *img, VkFormat *fmt) {
    VkImage s = g.test == 1 ? g.show_out : g.test == 2 ? g.show_hl : VK_NULL_HANDLE;
    if (!s) return 0;
    *img = s, *fmt = g.test == 1 ? g.show_out_fmt : g.show_hl_fmt;
    return 1;
}
