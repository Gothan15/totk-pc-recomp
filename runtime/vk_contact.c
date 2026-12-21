// Screen-space contact shadows (TOTK_CONTACT_SHADOWS, percent strength, 0 = off). TotK fills a full-resolution
// G-buffer whose targets include a B10G11R11 scene colour, an R32F linear depth (view distance / far) and a D32F depth
// (is_gbuffer), lights it in half resolution, and then composites the lighting into that scene colour in one pass
// whose only target is the scene colour, with a D16 depth that sorts pixels into material classes (is_composite).
// When the pass after the composite begins, or a dispatch or copy comes first, runtime/shaders/contact_shadow.comp
// marches each pixel of a surface facing the sun (normal from the linear depth) a short way toward the sun through the
// linear depth and darkens the scene colour where the ray passes behind nearby geometry: the small shadows at feet,
// under stones and in grass that the shadow maps are too coarse for. Surfaces turned away from the sun are left alone:
// they get no direct light to take away, and the colour the composite wrote already holds their ambient light and fog.
// The same pass can apply ambient occlusion from nearby geometry in all directions, independent of sunlight.
// It uses the same camera and depth inputs and runs before transparencies and post-processing. XeGTAO first
// builds the reference's prefiltered depth chain (four levels from half size down, in metres, in an image of
// this file's own that only grows) with the same pipeline in its prefilter mode, and its horizons sample that
// chain trilinearly at the level covering each step; reading raw texels, or four corner taps at a quantised
// spread, left blocks of pixels sharing one horizon, which showed as square tiling on smooth surfaces and
// around the feet at a large radius. Its denoise then runs two edge-aware bilateral stages over a two-pixel
// halo, guided by the tile's depths and normals, so the wider blur stops at walls and silhouettes. That reach
// is 5x5, and at a 300% radius the low, medium and high presets (4, 8 and 18 horizon taps a pixel) leave
// plateaus tens of pixels wide standing where ultra's 54 taps average them away in the pixel, so those three
// presets write their occlusion to a buffer and denoise it further with a-trous stages at strides of 2, 4, 8
// and 16 pixels (the widest stride follows the radius), guided by each centre surface's depth plane, before a
// composite dispatch multiplies it into the scene; ultra keeps the in-place main pass and the tile denoise alone. The log line the march
// writes when the settings change ("XeGTAO denoise active") names the chain, the stages and the radius that
// actually ran, so a report can tell a denoise that never ran from one that ran at the wrong scale.
// TOTK_XEGTAO_ATROUS=0 turns the a-trous stages off for a comparison (the tile denoise stays).
//
// The AO composite is natural rather than a plain multiply (contact_shadow.comp): one distance fade (full to
// 45 m, a 20% floor at 160 m held to 240 m, out by the 360 m domain end) so the fog already in the scene
// colour is not darkened with the ground under it, an ambient-only share (occlusion scaled down up to 70%
// where the sun reaches a surface turned toward it, which is why the lighting target is now captured for the
// AO modes too, not only for the contact shadows), a 0.40 visibility floor, a fake multi-bounce lift from the
// scene colour as albedo, and a strength factor by the main light's elevation (march, pc.env). The real fog
// would be the current EnvPalette's FogStart/FogEnd (most MainField and sky palettes 0/300 m, Frost and
// Cloudy -20/400, CavePalette 100-180, shrines 15/80), but that interpolation lives in the guest and no row
// of the composite's uniform block is identified as fog, so the shader's distance
// fade stands in; the log line march writes when the elevation bucket changes says so.
//
// vk_contact_plan decides that in replay order and vk_contact_exec records it: a chunked replay's scan
// plans the march (vk_exec.c scan_contact) and the chunk that holds its op records it.
//
// Inputs from the game, read where the march is planned from the fragment stage's uniform block c4 bound in the
// composite pass (guest memory, so it may be one frame newer than the replay): the projection scales c4[7].x and
// c4[8].y, the far plane c4[14].y, and the first sun cascade's depth row c4[44].xyz, whose negated direction points from
// a view-space position toward
// the sun (the G-buffer shaders compare dot(c4[44].xyz, pos) + c4[44].w with the cascade map). The scene colour images
// get STORAGE usage when contact shadows are on, a Vulkan AO mode is chosen at start, or scene_storage_always
// (default on, the A/B switch in Advanced) keeps it from the start wherever a Vulkan AO mode is supported, so
// switching to XeGTAO/HBAO+ in play is live (vk_texture.c create_tex): storage usage can turn colour compression
// off for those targets on some GPUs, so with the switch off players who keep game SSAO do not pay it, at the
// price of that switch waiting for a restart.
//
// The compute pipelines are built on a background thread the first time a frame needs one, through the shared pipeline
// cache (vk_pipeline_compute_cached), not at device creation. Until it is ready the frame keeps game SSAO.
//
// Only sunlit pixels are darkened. The composite reads a half-resolution lighting pass (eight targets at half the scene
// size, the first RGBA8) whose first target's alpha is the sun's visibility: 1 in the sun, 0 in the shadow maps'
// shadow and everywhere underground (found by comparing frame dumps of a sunny path and a cave). The march's darkening
// is scaled by it, so a contact shadow takes away direct sunlight and leaves the ambient light and textures alone;
// darkening the whole colour turned caves flat, where nearly every ray toward the sun meets the rock overhead. A frame
// without that pass gets no contact shadows, but the AO in the same dispatch does not need the sun and still runs
// (march): skipping the whole pass there made the AO flicker off in the frames where the lighting pass went
// unrecognised. When the visibility returns, the contact strength ramps back over a few frames instead of popping.
// TOTK_CONTACT_DEBUG=2 shows the visibility in grey.
//
// The same planning serves reshade_depth (vk_reshade.c): at the composite the linear depth is final for the frame, and
// vk_contact_exec hands it to vk_reshade_record, also with the contact shadows off (strength 0).
// Some caves get a sun visibility of 1 all the same (the Rauru Settlement Ruins well: every wall took contact shadows).
// Each frame, before the G-buffer, the game renders one face of a cube around the camera into a 64x64 depth and reduces
// it into one layer of a 16x16 R16F cube (is_enclosure): per texel clamp((distance - 5 m) / 5 m), 0 where geometry is
// within 5 m. The march samples the upward face (layer 2) and leaves pixels alone while rock covers most of it.
// TOTK_CONTACT_DEBUG=3 shows that cover in red (magenta: no cube in the frame). TOTK_AO_DEBUG=1 (Graphics:
// AO/GI debug view, live) instead replaces the picture with a white one carrying only the Vulkan AO's
// occlusion and its fake multi-bounce GI lift, MXAO-style, so strength, radius and quality can be judged
// without the scene; the depth chain and the a-trous denoise keep running, so the view is the composite's
// own result, and the reflections, fog and god rays that would tint the white are held off while it is on.
// It forces an AO strength of at least 100% for the view and does nothing in the game's SSAO mode.
// TOTK_GI=1 (Graphics: Glamarye GI, live, TOTK_GI_STRENGTH percent) adds Glamarye Fast Effects' Fake GI
// -- the wide-area light, adaptive contrast and local bounce, none of its FXAA, AO or DOF -- ported
// native into this pass (contact_shadow.comp glamarye_gi), so it needs no ReShade and runs in any AO
// mode, the game's SSAO included, before the AO darkening and the reflections. Its gather and the
// sharpening below read a snapshot of the scene taken before the march, with three blurred mips
// (the original's 192x108 area-light chain, in this pass's terms): reading the image being written
// fed already-darkened neighbours back into the gather and drew thin yellow streaks over Link where
// a fixed ring tap crossed blond hair or lit grass. The snapshot image only grows, as the XeGTAO
// chain does; without it (no memory, or a device that cannot filter/blit B10G11R11) the GI and the
// sharpening sit out rather than read the scene in place.
// TOTK_GLAMARYE_SHARPEN=1 (Graphics: Glamarye sharpening, live, TOTK_GLAMARYE_SHARPEN_STRENGTH percent)
// adds its Intelligent Sharpen the same way (glamarye_sharpen): luma sharpening from the diagonal
// neighbours of that snapshot, capped per pixel and eased off on jagged edges, before the GI and
// the AO darkening.
// The screen-space reflections (vk_ssr.c) run at the same point, right after the march, and need the same inputs plus
// two more G-buffer targets, so this file follows the frame for both: the plan is made when either is on, a job
// carries the march's strength (0: none) and the reflections' targets, and vk_contact_exec calls vk_ssr_exec.
#include "vk.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "contact_shadow_spv.h"
#include "host.h"
#include "input.h"
#include "nvn_api.h"
#include "platform/platform.h"
#include "vk_exec.h"
#include "vk_fx_times.h"

static const char *const ao_names[] = {"SSAO", "HBAO+", "XeGTAO"};
static const char *const ao_qualities[] = {"low", "medium", "high", "ultra"};
#define AO_PIPE_VARIANTS 5

static struct {
    int read, tried, ok, strength, debug, logged, logged_up, gbuf_logged;
    int replacement_supported;
    int storage;                       // fixed at the first read: the scene colour images get storage usage
    int settings_valid;
    unsigned settings_version;
    VkAoSettings settings;
    PFN_vkCmdPushDescriptorSetKHR push;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout layout;
    VkPipeline pipe[AO_PIPE_VARIANTS];      // contact or HBAO+, four XeGTAO presets; read once its ready bit is set
    unsigned pipeline_ready, pipeline_failed, ready_gen;   // atomic: the builder sets them
    unsigned settings_gen;                                  // ready_gen when settings was taken
    PlatMutex build_lock;              // requested, taken, running, worker
    unsigned requested, taken;         // variants asked for, and those the builder has started
    int running;
    PlatThread *worker;
    VkSampler sampler, sampler_mip;    // nearest for the game's targets; linear trilinear for the XeGTAO depth chain
    int mip_filter;                    // the device filters R32F linearly: the chain is built and sampled
    int mip_logged;                    // the chain image could not be made: logged once, the XeGTAO dispatch is skipped
    int atrous;                        // TOTK_XEGTAO_ATROUS: the a-trous denoise stages after the main pass
    int ao_logged;                     // the AO buffer could not be made: logged once, the XeGTAO dispatch is skipped
    int ao_hour_bucket;                // the main-light elevation (tenths) the last "AO natural" log line named
    struct {                           // the XeGTAO occlusion buffers the a-trous stages ping-pong (contact_shadow.comp):
        uint32_t w, h, fresh;          // scene size covered (only grows), layout barrier still due
        VkImage img[2];
        VmaAllocation mem[2];
        VkImageView view[2];
    } ao_buf;
    int denoise_log[8];                // the settings the last "denoise active" line named: quality, chain, buffer,
                                       // stages, widest stride, radius and strength in percent, scene width
    struct {                           // the XeGTAO prefiltered depth chain (contact_shadow.comp xegtao_prefilter):
        uint32_t w, h, levels, fresh;  // scene size covered (only grows, even), chain levels, layout barrier still due
        VkImage img;
        VmaAllocation mem;
        VkImageView view;              // every level, sampled by the main pass
        VkImageView level[4];          // one level each, written by the prefilter
        VkImageView src[4];            // one level each, read by the next prefilter level
    } mip;
    struct {                           // the GI/sharpening scene snapshot and its blurred mips (contact_shadow.comp binding 8):
        uint32_t w, h, mips, fresh;    // scene size covered (only grows), mip levels, layout barrier still due
        VkImage img;
        VmaAllocation mem;
        VkImageView view;              // every level, sampled by the gather and the sharpening
        int logged;                    // the snapshot could not be made: logged once, GI/sharpening sit out
    } gi_snap;
    VkExecTarget scene, depth;         // the last G-buffer's scene colour and linear depth
    VkExecTarget sun;                  // this frame's half-resolution lighting target (is_lighting); no img: none seen
    uint64_t sun_frame;                // gfx_counters.frames when sun was taken: it serves that frame only
    int sun_missing;                   // the last march had no sun visibility
    unsigned sun_frames, sun_lines;    // marches since the visibility was last found or lost; log lines written
    unsigned sun_transitions;          // found/lost changes over the run: the summary line every 1000 of them
    float sun_ramp;                    // contact strength scale after the visibility returns: 0, then +1/4 per march;
                                       // sent negated while missing, so the AO share holds and decays (ambient_share)
    uint64_t light_miss_frame;         // the last lighting-like pass is_lighting turned down, for the loss log line
    unsigned light_miss_ncolor, light_miss_w, light_miss_h, light_miss_level;
    unsigned light_miss_scene_w, light_miss_scene_h;   // C.scene's size when it was turned down
    int light_miss_format, light_miss_tex, light_miss_image, light_miss_img;
    VkTextureRef encl;                 // the last enclosure cube (is_enclosure), without retaining its pin across frames
    uint64_t encl_frame;
    VkExecTarget aux[2];               // its targets 0 (object classes) and 3 (normal, smoothness) where they are
                                       // RGBA8 of the scene's size, for the reflections; no image: absent
    int pending;                       // the composite into scene ran; the march waits for the next pass
    uint64_t c4;
} C;

static int stock_ao_patched;

static int ao_mode(void) {
    const char *mode = cfg_value("TOTK_AO_MODE");
    if (!strcmp(mode, "xegtao")) return AO_XEGTAO;
    if (!strcmp(mode, "hbao_plus")) return AO_HBAO_PLUS;
    return AO_SSAO;
}

static int ao_replacement_supported(void) {
    VkCtx *ctx = vk_ctx();
    if (!ctx) return 0;
    VkPhysicalDeviceFeatures features;
    VkFormatProperties packed;
    vkGetPhysicalDeviceFeatures(ctx->phys, &features);
    vkGetPhysicalDeviceFormatProperties(ctx->phys, VK_FORMAT_B10G11R11_UFLOAT_PACK32, &packed);
    return features.shaderStorageImageExtendedFormats && (packed.optimalTilingFeatures & VK_FORMAT_FEATURE_STORAGE_IMAGE_BIT);
}

static float ao_strength(void) {
    return (float)fmin(300.0, fmax(0.0, cfg_double("TOTK_AO_STRENGTH"))) * 0.01f;
}

static float ao_radius(void) {
    return (float)fmin(300.0, fmax(25.0, cfg_double("TOTK_AO_RADIUS"))) * 0.01f;
}

// The game's shadow pre-pass runs eight SSAO taps, then computes 1 - clamp(sum * 0.25, 0, 1).
// Match that instruction chain and the eight tap biases before redirecting the AO multiplier and the radius loads
// (fp_c1[34].y through fp_c1[36].x) to support_buffer.viewport_size.zw. The other outputs stay with the game shader.
void vk_ao_patch_shader(uint32_t **spirv, uint64_t *words) {
    enum { OP_NAME = 5, OP_EXT_INST = 12, OP_ENTRY_POINT = 15, OP_TYPE_INT = 21, OP_TYPE_FLOAT = 22,
           OP_TYPE_VECTOR = 23, OP_TYPE_STRUCT = 30, OP_TYPE_POINTER = 32, OP_CONSTANT = 43,
           OP_FUNCTION = 54, OP_VARIABLE = 59, OP_LOAD = 61, OP_ACCESS_CHAIN = 65, OP_MEMBER_DECORATE = 72,
           OP_FNEGATE = 127, OP_FADD = 129, OP_FMUL = 133, OP_LABEL = 248, SPV_UNIFORM = 2,
           SPV_OFFSET = 35, SPV_FRAGMENT = 4, GLSL_FCLAMP = 43 };

    const uint32_t *w = *spirv;
    uint64_t count = *words, function = 0, inject = 0, scale = 0, taps[16];
    uint32_t fp_c1 = 0, float_type = 0, int_type = 0, bias = 0, quarter = 0, zero = 0, one = 0;
    uint32_t support = 0, support_ptr = 0, scalar_ptr = 0, entry = 0, current = 0;
    uint32_t idx[37] = {0};
    unsigned n_bias = 0, n_taps = 0;
    for (uint64_t i = 5; i < count;) {
        uint32_t op = w[i] & 0xffff, size = w[i] >> 16;
        if (!size || i + size > count) return;
        if (op == OP_NAME && size == 4 && !memcmp(w + i + 2, "fp_c1", sizeof "fp_c1")) fp_c1 = w[i + 1];
        if (op == OP_NAME && size == 6 && !memcmp(w + i + 2, "support_buffer", sizeof "support_buffer")) support = w[i + 1];
        if (op == OP_ENTRY_POINT && size >= 4 && w[i + 1] == SPV_FRAGMENT) entry = w[i + 2];
        if (op == OP_TYPE_FLOAT && size == 3 && w[i + 2] == 32) float_type = w[i + 1];
        if (op == OP_TYPE_INT && size == 4 && w[i + 2] == 32 && w[i + 3] == 1) int_type = w[i + 1];
        if (op == OP_CONSTANT && size == 4) {
            if (w[i + 1] == float_type) {
                if (w[i + 3] == 0xbcf5c28fu) bias = w[i + 2];   // -0.03
                if (w[i + 3] == 0x3e800000u) quarter = w[i + 2];
                if (w[i + 3] == 0) zero = w[i + 2];
                if (w[i + 3] == 0x3f800000u) one = w[i + 2];
            } else if (w[i + 1] == int_type && w[i + 3] < 37) {
                idx[w[i + 3]] = w[i + 2];
            }
        }
        if (op == OP_FUNCTION && !function) {
            if (!fp_c1 || !bias || !quarter || !zero || !one || !entry || !support_ptr || !idx[2] || !idx[3]) return;
            function = i;
        }
        if (op == OP_VARIABLE && size >= 4 && w[i + 2] == support && w[i + 3] == SPV_UNIFORM) support_ptr = w[i + 1];
        if (op == OP_FUNCTION && size == 5) current = w[i + 2];
        if (current != entry) {
            i += size;
            continue;
        }
        if (!inject && op == OP_LABEL && size == 2) {
            inject = i + size;
            while (inject < count && (w[inject] & 0xffff) == OP_VARIABLE && (w[inject] >> 16) >= 4)
                inject += w[inject] >> 16;
        }
        if (op == OP_FADD && size == 5 && w[i + 4] == bias) n_bias++;
        if (op == OP_FMUL && size == 5 && w[i + 4] == quarter && n_bias == 8 && i + 22 <= count &&
            w[i + 5] == (8u << 16 | OP_EXT_INST) && w[i + 9] == GLSL_FCLAMP && w[i + 10] == w[i + 2] &&
            w[i + 11] == zero && w[i + 12] == one && w[i + 13] == (4u << 16 | OP_FNEGATE) && w[i + 16] == w[i + 7] &&
            w[i + 17] == (5u << 16 | OP_FADD) && w[i + 20] == w[i + 15] && w[i + 21] == one) {
            if (scale) return;
            scale = i + 4;
        }
        if (!scale && op == OP_ACCESS_CHAIN && size == 7 && w[i + 3] == fp_c1 &&
            w[i + 4] == idx[0] && ((w[i + 5] == idx[34] && w[i + 6] != idx[0]) || w[i + 5] == idx[35] ||
                                  (w[i + 5] == idx[36] && w[i + 6] == idx[0]))) {
            if (n_taps == 16 || i + 11 > count || w[i + 7] != (4u << 16 | OP_LOAD) ||
                w[i + 8] != float_type || w[i + 10] != w[i + 2]) return;
            scalar_ptr = w[i + 1];
            taps[n_taps++] = i + 7;
        }
        i += size;
    }
    if (!function || !inject || !scale || (n_taps != 8 && n_taps != 16) || inject >= taps[0]) return;
    uint32_t support_type = 0, float4_type = 0, viewport_type = 0;
    for (uint64_t i = 5; i < function; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff, size = w[i] >> 16;
        if (op == OP_TYPE_POINTER && size == 4 && w[i + 1] == support_ptr && w[i + 2] == SPV_UNIFORM)
            support_type = w[i + 3];
        if (op == OP_TYPE_VECTOR && size == 4 && w[i + 2] == float_type && w[i + 3] == 4) float4_type = w[i + 1];
    }
    int viewport_offset_ok = 0;
    for (uint64_t i = 5; i < function; i += w[i] >> 16) {
        uint32_t op = w[i] & 0xffff, size = w[i] >> 16;
        if (op == OP_TYPE_STRUCT && size >= 6 && w[i + 1] == support_type) viewport_type = w[i + 5];
        if (op == OP_MEMBER_DECORATE && size == 5 && w[i + 1] == support_type && w[i + 2] == 3 &&
            w[i + 3] == SPV_OFFSET && w[i + 4] == 160) viewport_offset_ok = 1;
    }
    if (!float4_type || viewport_type != float4_type || !viewport_offset_ok) return;

    uint32_t next_id = w[3], strength_ptr = next_id++, strength_id = next_id++, radius_ptr = next_id++, radius_id = next_id++;
    uint32_t loads[] = {6u << 16 | OP_ACCESS_CHAIN, scalar_ptr, strength_ptr, support, idx[3], idx[2],
                        4u << 16 | OP_LOAD, float_type, strength_id, strength_ptr,
                        6u << 16 | OP_ACCESS_CHAIN, scalar_ptr, radius_ptr, support, idx[3], idx[3],
                        4u << 16 | OP_LOAD, float_type, radius_id, radius_ptr};
    uint32_t *out = malloc((count + sizeof loads / sizeof *loads + n_taps * 5) * sizeof *out);
    if (!out) return;
    memcpy(out, w, inject * sizeof *out);
    memcpy(out + inject, loads, sizeof loads);
    uint64_t dst = inject + sizeof loads / sizeof *loads;
    for (uint64_t i = inject, tap = 0; i < count;) {
        if (tap < n_taps && i == taps[tap]) {
            uint32_t load_id = next_id++;
            uint32_t ops[] = {w[i], float_type, load_id, w[i + 3],
                              5u << 16 | OP_FMUL, float_type, w[i + 2], load_id, radius_id};
            memcpy(out + dst, ops, sizeof ops);
            dst += 9;
            i += 4;
            tap++;
        } else {
            out[dst++] = i == scale ? strength_id : w[i];
            i++;
        }
    }
    out[3] = next_id;
    free(*spirv);
    *spirv = out;
    *words = dst;
    if (!__atomic_exchange_n(&stock_ao_patched, 1, __ATOMIC_RELAXED)) rt_log("vk: game SSAO shader supports live controls");
}

int vk_contact_enabled(void) {
    if (!C.read) {   // once: the scan asks at every draw
        int s = cfg_int("TOTK_CONTACT_SHADOWS");
        C.strength = s < 0 ? 0 : s > 100 ? 100 : s;
        C.replacement_supported = ao_replacement_supported();
        // Interruptor A/B (Avanzado, scene_storage_always, encendido por defecto = comportamiento de
        // siempre): con él encendido, siempre que un modo AO de Vulkan pueda elegirse las imágenes de
        // escena nacen con uso storage y pasar de SSAO del juego a XeGTAO/HBAO+ en partida es al
        // momento. Apagado, el storage solo nace si algo lo necesita al arrancar (sombras de contacto
        // o un modo AO de reemplazo ya elegido), porque el flag puede desactivar la compresión de
        // color de esos targets en algunas GPU; a cambio, elegir XeGTAO/HBAO+ en partida espera a un
        // reinicio (vk_ao_snapshot mantiene SSAO y lo dice en el log, y la fila del menú lo anuncia).
        C.storage = C.strength || cfg_bool("TOTK_GI") || cfg_bool("TOTK_GLAMARYE_SHARPEN") ||
                    (C.replacement_supported && (cfg_bool("TOTK_SCENE_STORAGE_ALWAYS") || ao_mode() != AO_SSAO));
        C.read = vk_ctx() != NULL;
    }
    return C.storage;
}

// Si las imágenes de color de escena B10G11R11 nacen con uso storage, fijado en la primera llamada: la
// marcha de contacto y los modos AO de Vulkan escriben en ellas en el sitio (con scene_storage_always
// encendido su storage se quiere siempre donde el dispositivo los soporta, para poder elegirlos en
// partida; apagado, solo si ya están elegidos al arrancar), y también los reflejos y los god rays
// cuando uno está encendido al arrancar. Esos dos cambian en partida; uno encendido en juego escribe
// una imagen de trabajo y la copia de vuelta hasta que un reinicio da storage a las de escena.
int vk_scene_storage_wanted(void) {
    static int read, wanted;
    if (!read) {
        wanted = vk_contact_enabled() || cfg_bool("TOTK_GI") || cfg_bool("TOTK_GLAMARYE_SHARPEN") || cfg_bool("TOTK_WATER_REFLECTIONS") ||
                 cfg_bool("TOTK_SURFACE_REFLECTIONS") ||
                 strcmp(cfg_value("TOTK_GOD_RAYS"), "off") ||
                 strcmp(cfg_value("TOTK_VOL_FOG"), "vanilla");
        read = vk_ctx() != NULL;
    }
    return wanted;
}

int vk_ao_needs_restart(void) {
    // La nota de la fila AO del menú: con scene_storage_always encendido (defecto) las imágenes de
    // escena llevan storage desde el arranque donde un modo AO de Vulkan está soportado y la fila se
    // aplica al momento. Apagado y sin nada que pidiera storage al arrancar (contacto, un modo AO de
    // reemplazo o un efecto de escena), elegir XeGTAO/HBAO+ espera a un reinicio.
    vk_contact_enabled();
    return C.replacement_supported && !vk_scene_storage_wanted();
}

static void request_pipeline(unsigned variant);

VkAoSettings vk_ao_snapshot(void) {
    unsigned version = cfg_version();
    // The cached snapshot stands until a setting or a pipeline changes.
    if (C.settings_valid && C.settings_version == version &&
        C.settings_gen == __atomic_load_n(&C.ready_gen, __ATOMIC_ACQUIRE))
        return C.settings;
    vk_contact_enabled();
    VkAoSettings ao = {.mode = ao_mode(), .quality = 2, .strength = ao_strength(), .radius = ao_radius()};
    if (ao.mode == AO_XEGTAO) {
        const char *quality = cfg_value("TOTK_AO_QUALITY");
        for (uint32_t i = 0; i < sizeof ao_qualities / sizeof ao_qualities[0]; i++) {
            if (!strcmp(quality, ao_qualities[i])) {
                ao.quality = i;
                break;
            }
        }
    }
    unsigned variant = ao.mode == AO_XEGTAO ? 1 + ao.quality : 0, bit = 1u << variant;
    unsigned gen = __atomic_load_n(&C.ready_gen, __ATOMIC_ACQUIRE);
    if (C.strength) request_pipeline(0);   // contact shadows
    if (ao.mode != AO_SSAO) {
        static int warned, restart_logged;
        int fallback = 1;
        if (!C.replacement_supported || (C.tried && !C.ok) ||
            (__atomic_load_n(&C.pipeline_failed, __ATOMIC_ACQUIRE) & bit)) {
            if (!warned) rt_log("vk: %s is unavailable on this device; using game SSAO", ao_names[ao.mode]);
            warned = 1;
        } else if (!C.storage) {
            if (!restart_logged) rt_log("vk: %s takes effect after a restart; using game SSAO", ao_names[ao.mode]);
            restart_logged = 1;
        } else if (!(__atomic_load_n(&C.pipeline_ready, __ATOMIC_ACQUIRE) & bit)) {
            request_pipeline(variant);   // game SSAO until the builder publishes it (ready_gen ends this snapshot)
        } else {
            fallback = 0;
        }
        if (fallback) {
            ao.mode = AO_SSAO;
            ao.radius = 1.0f;
            if (ao.strength > 0.0f) ao.strength = 1.0f;
        }
    }
    C.settings_gen = gen;
    if (!C.settings_valid || ao.mode != C.settings.mode || ao.quality != C.settings.quality ||
        ao.strength != C.settings.strength || ao.radius != C.settings.radius) {
        rt_log("vk: AO %s, strength %.0f%%, radius %.0f%%%s%s", ao_names[ao.mode], ao.strength * 100.0f,
               ao.radius * 100.0f, ao.mode == AO_XEGTAO ? ", quality " : "",
               ao.mode == AO_XEGTAO ? ao_qualities[ao.quality] : "");
    }
    C.settings = ao;
    C.settings_version = version;
    C.settings_valid = 1;
    return ao;
}

static int init(VkCtx *c) {
    C.tried = 1;
    if (!vk_contact_enabled()) return 0;
    const char *e = cfg_get("TOTK_CONTACT_DEBUG");   // 1: the contact shadow factor in grey, 2: the sun visibility, 3: the overhead cover
    C.debug = C.strength && e ? atoi(e) : 0;
    const char *at = cfg_get("TOTK_XEGTAO_ATROUS");   // 0: no a-trous stages, for a comparison against the tile denoise alone
    C.atrous = !at || strcmp(at, "0");
    C.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    VkDescriptorSetLayoutBinding b[9] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 4, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 5, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 6, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 7, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 8, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1,
         .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
                                           .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR,
                                           .bindingCount = 9, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 112};   // seven vec4: the march's six plus pc.env (AO hour, ramp, GI, sharpening)
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
                                     .pSetLayouts = &C.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
                              .minFilter = VK_FILTER_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
                              .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .maxLod = 0};
    VkSamplerCreateInfo sm = si;
    sm.magFilter = sm.minFilter = VK_FILTER_LINEAR, sm.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR, sm.maxLod = 3;
    // The depth chain is R32F in metres: storing into it is mandatory format support, filtering it linearly is
    // not. Without linear filtering the XeGTAO horizons keep the shader's footprint summary instead.
    VkFormatProperties r32;
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_R32_SFLOAT, &r32);
    C.mip_filter = (r32.optimalTilingFeatures & VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT) != 0;
    if (!C.push || vkCreateDescriptorSetLayout(c->device, &dci, NULL, &C.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &C.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &C.sampler) != VK_SUCCESS ||
        vkCreateSampler(c->device, &sm, NULL, &C.sampler_mip) != VK_SUCCESS) {
        rt_log("vk: contact shadows and AO unavailable: compute setup failed");
        return 0;
    }
    return C.ok = 1;
}

// On the builder thread: one variant, published through pipeline_ready (and ready_gen, which ends vk_ao_snapshot's
// cached settings so the next frame switches over).
static void build_pipeline(VkCtx *c, unsigned variant) {
    int xegtao = variant >= 1 && variant <= 4;
    uint32_t preset = xegtao ? variant - 1 : 0;
    unsigned bit = 1u << variant;
    uint64_t start = plat_now_ns();
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = xegtao ? sizeof contact_shadow_xegtao_spv : sizeof contact_shadow_spv,
        .pCode = xegtao ? contact_shadow_xegtao_spv : contact_shadow_spv};
    VkSpecializationMapEntry quality = {.constantID = 0, .offset = 0, .size = sizeof preset};
    VkSpecializationInfo spec = {.mapEntryCount = 1, .pMapEntries = &quality,
                                 .dataSize = sizeof preset, .pData = &preset};
    VkShaderModule m = VK_NULL_HANDLE;
    VkPipeline pipe = VK_NULL_HANDLE;
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                                      .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                                                .stage = VK_SHADER_STAGE_COMPUTE_BIT, .pName = "main",
                                                .pSpecializationInfo = xegtao ? &spec : NULL},
                                      .layout = C.layout};
    if (vkCreateShaderModule(c->device, &mi, NULL, &m) == VK_SUCCESS) {
        ci.stage.module = m;
        pipe = vk_pipeline_compute_cached(c->device, &ci);
        vkDestroyShaderModule(c->device, m, NULL);
    }
    const char *format = "R11G11B10F";
    if (!pipe) {
        __atomic_or_fetch(&C.pipeline_failed, bit, __ATOMIC_RELEASE);
        rt_log("vk: contact shadows and AO: the %s pipeline could not be created", format);
    } else {
        C.pipe[variant] = pipe;
        __atomic_or_fetch(&C.pipeline_ready, bit, __ATOMIC_RELEASE);
        double ms = (plat_now_ns() - start) / 1e6;
        if (!xegtao && C.strength)
            rt_log("vk: contact shadows %s, strength %d%%%s (pipeline %.1f ms)", format, C.strength,
                   C.debug == 3 ? " (debug view: overhead cover)" : C.debug == 2 ? " (debug view: sun visibility)" : C.debug ? " (debug view)" : "", ms);
        if (C.replacement_supported && C.storage)
            rt_log("vk: %s %s pipeline ready in %.1f ms%s%s",
                   ao_names[xegtao ? AO_XEGTAO : AO_HBAO_PLUS], format, ms,
                   xegtao ? ", quality " : "", xegtao ? ao_qualities[preset] : "");
    }
    __atomic_add_fetch(&C.ready_gen, 1, __ATOMIC_RELEASE);
}

static void builder(void *arg) {
    (void)arg;
    plat_thread_priority(PLAT_PRIO_BELOW_NORMAL);   // the game's threads win; a build takes tens of milliseconds
    VkCtx *c = vk_ctx();
    for (;;) {
        plat_mutex_lock(&C.build_lock);
        unsigned left = C.requested & ~C.taken;
        if (!left || !c) {
            C.running = 0;
            plat_mutex_unlock(&C.build_lock);
            return;
        }
        unsigned variant = (unsigned)__builtin_ctz(left);
        C.taken |= 1u << variant;
        plat_mutex_unlock(&C.build_lock);
        build_pipeline(c, variant);
    }
}

// Queues a build of variant on the builder thread, once. From the recording thread (vk_ao_snapshot, vk_contact_exec).
static void request_pipeline(unsigned variant) {
    unsigned bit = 1u << variant;
    if (!C.ok || ((__atomic_load_n(&C.pipeline_ready, __ATOMIC_ACQUIRE) |
                   __atomic_load_n(&C.pipeline_failed, __ATOMIC_ACQUIRE)) & bit))
        return;
    plat_mutex_lock(&C.build_lock);
    if (!(C.requested & bit)) {
        C.requested |= bit;
        if (!C.running) {
            if (C.worker) plat_thread_join(C.worker);   // it emptied the queue and returned
            C.worker = plat_thread_new(builder, NULL, "ao-build");
            C.running = C.worker != NULL;
            if (!C.worker) {
                __atomic_or_fetch(&C.pipeline_failed, bit, __ATOMIC_RELEASE);
                __atomic_add_fetch(&C.ready_gen, 1, __ATOMIC_RELEASE);
                rt_log("vk: contact shadows and AO: the pipeline builder thread could not start");
            }
        }
    }
    plat_mutex_unlock(&C.build_lock);
}

// The pipeline of variant, or VK_NULL_HANDLE while it builds (it is queued) or after it failed.
static VkPipeline contact_pipeline(unsigned variant) {
    if (__atomic_load_n(&C.pipeline_ready, __ATOMIC_ACQUIRE) & (1u << variant)) return C.pipe[variant];
    request_pipeline(variant);
    return VK_NULL_HANDLE;
}

// At device creation: only the layouts and the sampler (no pipelines), and only when a pass can run at all.
void vk_contact_prepare(void) {
    VkCtx *c = vk_ctx();
    if (!c || C.tried || !vk_contact_enabled()) return;
    init(c);
}

// A G-buffer pass: a B10G11R11 scene colour, an R32F linear depth and a D32F depth, all one size, at least 640 wide.
// The shadow march needs STORAGE usage on the scene colour.
// The reflections (vk_ssr.c) run at the same point and do not need storage.
static int is_gbuffer(const VkExec *ex, const VkExecTarget **scene, const VkExecTarget **depth) {
    *scene = *depth = NULL;
    if (ex->pass_noatt || ex->pass_w < 640 || ex->depth.format != VK_FORMAT_D32_SFLOAT || ex->depth.level) return 0;
    for (uint32_t i = 0; i < ex->pass_ncolor && i < 8; i++) {
        const VkExecTarget *t = &ex->color[i];
        if (!t->image || t->level || t->width != ex->pass_w || t->height != ex->pass_h) continue;
        if (t->format == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && !*scene) *scene = t;
        if (t->format == VK_FORMAT_R32_SFLOAT && !*depth) *depth = t;
    }
    // the march writes the scene colour (storage usage, only made with the contact shadows on); reshade_depth reads the
    // linear depth only
    return *scene && *depth && (*scene)->img &&
           ((!C.strength && !cfg_bool("TOTK_GI") && !cfg_bool("TOTK_GLAMARYE_SHARPEN")) || ((*scene)->img->usage & VK_IMAGE_USAGE_STORAGE_BIT));
}

// Target i of the G-buffer pass as the reflections read it: RGBA8 of the pass's size, else none.
static VkExecTarget aux_target(const VkExec *ex, uint32_t i) {
    const VkExecTarget *t = &ex->color[i];
    if (i < ex->pass_ncolor && t->image && t->img && !t->level && t->format == VK_FORMAT_R8G8B8A8_UNORM &&
        t->width == ex->pass_w && t->height == ex->pass_h && t->samples <= 1 && !t->is3d)
        return *t;
    return (VkExecTarget){0};
}

static void mem_barrier(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                           .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &d);
}

// Between this file's own dispatches (the depth chain's levels, the a-trous stages, the composite) the only
// work either side is compute reading what compute wrote, so the barrier names just that instead of draining
// every stage ALL_COMMANDS covers. The march's last barrier, before the game's own work resumes, stays the
// full mem_barrier above.
static void mem_barrier_compute(VkCommandBuffer cb) {
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
                           .srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           .srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           .dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           .dstAccessMask = VK_ACCESS_2_SHADER_STORAGE_READ_BIT |
                                            VK_ACCESS_2_SHADER_SAMPLED_READ_BIT |
                                            VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
    VkDependencyInfo d = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(cb, &d);
}

// The XeGTAO depth chain's image, freed when the GPU is done with the submission that replaced it (mip_for).
typedef struct {
    VkImage img;
    VmaAllocation mem;
    VkImageView view, level[4], src[4];
} MipImage;

static void mip_free(void *arg) {
    MipImage *m = arg;
    VkCtx *c = vk_ctx();
    if (c) {
        if (m->view) vkDestroyImageView(c->device, m->view, NULL);
        for (int i = 0; i < 4; i++) {
            if (m->level[i]) vkDestroyImageView(c->device, m->level[i], NULL);
            if (m->src[i]) vkDestroyImageView(c->device, m->src[i], NULL);
        }
        if (m->img) vmaDestroyImage(c->vma, m->img, m->mem);
    }
    free(m);
}

// C.mip large enough for a w x h scene: as it is, or a new image covering both sizes (the scene sits in its top
// left; the shader scales its chain uv by scene over covered size). The image's level 0 is the half-size level
// and it holds four levels, down to a sixteenth, the deepest the reference sampling offset reaches at the
// 128-pixel step cap. A new image still needs its layout barrier recorded, which march does after its own full
// barrier (C.mip.fresh): recording one here could land inside the game's open pass. 0: no memory; the caller
// skips the XeGTAO dispatch, whose shader declares the chain's r32f storage binding.
static int mip_for(VkExec *ex, uint32_t w, uint32_t h) {
    if (C.mip.img && C.mip.w >= w && C.mip.h >= h) return 1;
    uint32_t nw = ((C.mip.w > w ? C.mip.w : w) + 1) & ~1u, nh = ((C.mip.h > h ? C.mip.h : h) + 1) & ~1u;
    uint32_t levels = 4;
    while (levels > 1 && ((nw >> levels) == 0 || (nh >> levels) == 0)) levels--;
    VkCtx *c = vk_ctx();
    MipImage *n = calloc(1, sizeof *n);
    VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                            .format = VK_FORMAT_R32_SFLOAT, .extent = {nw / 2, nh / 2, 1}, .mipLevels = levels,
                            .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT, .tiling = VK_IMAGE_TILING_OPTIMAL,
                            .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
                            .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
    VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
    int ok = n && vmaCreateImage(c->vma, &ii, &ai, &n->img, &n->mem, NULL) == VK_SUCCESS;
    for (uint32_t i = 0; ok && i <= levels; i++) {   // i == levels: the all-levels sampled view
        VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = n->img,
                                    .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R32_SFLOAT,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, i == levels ? 0 : i,
                                                         i == levels ? levels : 1, 0, 1}};
        ok = vkCreateImageView(c->device, &vi, NULL, i == levels ? &n->view : &n->level[i]) == VK_SUCCESS;
        if (ok && i < levels)
            ok = vkCreateImageView(c->device, &vi, NULL, &n->src[i]) == VK_SUCCESS;
    }
    if (!ok) {
        if (n) mip_free(n);
        if (!C.mip_logged) {
            C.mip_logged = 1;
            rt_log("vk: XeGTAO unavailable: its depth chain image could not be made");
        }
        return 0;
    }
    MipImage *old = malloc(sizeof *old);
    if (old) {
        *old = (MipImage){.img = C.mip.img, .mem = C.mip.mem, .view = C.mip.view};
        memcpy(old->level, C.mip.level, sizeof old->level);
        memcpy(old->src, C.mip.src, sizeof old->src);
        if (old->img) vk_completion_add(ex->fence, mip_free, old);
        else free(old);
    }
    C.mip.w = nw, C.mip.h = nh, C.mip.levels = levels, C.mip.fresh = 1;
    C.mip.img = n->img, C.mip.mem = n->mem, C.mip.view = n->view;
    memcpy(C.mip.level, n->level, sizeof C.mip.level);
    memcpy(C.mip.src, n->src, sizeof C.mip.src);
    free(n);
    return 1;
}

// The XeGTAO occlusion buffers, freed when the GPU is done with the submission that replaced them (ao_buf_for).
typedef struct {
    VkImage img[2];
    VmaAllocation mem[2];
    VkImageView view[2];
} AoImage;

static void ao_buf_free(void *arg) {
    AoImage *m = arg;
    VkCtx *c = vk_ctx();
    if (c) {
        for (int i = 0; i < 2; i++) {
            if (m->view[i]) vkDestroyImageView(c->device, m->view[i], NULL);
            if (m->img[i]) vmaDestroyImage(c->vma, m->img[i], m->mem[i]);
        }
    }
    free(m);
}

// C.ao_buf large enough for a w x h scene: as it is, or two new R16F images covering both sizes (the scene
// sits in their top left; the a-trous stages and the composite dispatch over the scene's size). Made whenever
// a XeGTAO pipeline runs, sampled or not, because the shader declares the r16f storage binding; a new pair
// still needs its layout barrier recorded, which march does after its own full barrier (C.ao_buf.fresh). 0: no
// memory; the caller skips the XeGTAO dispatch, as with the depth chain.
static int ao_buf_for(VkExec *ex, uint32_t w, uint32_t h) {
    if (C.ao_buf.img[0] && C.ao_buf.w >= w && C.ao_buf.h >= h) return 1;
    uint32_t nw = C.ao_buf.w > w ? C.ao_buf.w : w, nh = C.ao_buf.h > h ? C.ao_buf.h : h;
    VkCtx *c = vk_ctx();
    AoImage *n = calloc(1, sizeof *n);
    int ok = n != NULL;
    for (int i = 0; ok && i < 2; i++) {
        VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                                .format = VK_FORMAT_R16_SFLOAT, .extent = {nw, nh, 1}, .mipLevels = 1,
                                .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                                .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT,
                                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        ok = vmaCreateImage(c->vma, &ii, &ai, &n->img[i], &n->mem[i], NULL) == VK_SUCCESS;
        if (ok) {
            VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = n->img[i],
                                        .viewType = VK_IMAGE_VIEW_TYPE_2D, .format = VK_FORMAT_R16_SFLOAT,
                                        .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
            ok = vkCreateImageView(c->device, &vi, NULL, &n->view[i]) == VK_SUCCESS;
        }
    }
    if (!ok) {
        if (n) ao_buf_free(n);
        if (!C.ao_logged) {
            C.ao_logged = 1;
            rt_log("vk: XeGTAO unavailable: its occlusion buffer could not be made");
        }
        return 0;
    }
    AoImage *old = malloc(sizeof *old);
    if (old) {
        memcpy(old->img, C.ao_buf.img, sizeof old->img);
        memcpy(old->mem, C.ao_buf.mem, sizeof old->mem);
        memcpy(old->view, C.ao_buf.view, sizeof old->view);
        if (old->img[0]) vk_completion_add(ex->fence, ao_buf_free, old);
        else free(old);
    }
    C.ao_buf.w = nw, C.ao_buf.h = nh, C.ao_buf.fresh = 1;
    memcpy(C.ao_buf.img, n->img, sizeof C.ao_buf.img);
    memcpy(C.ao_buf.mem, n->mem, sizeof C.ao_buf.mem);
    memcpy(C.ao_buf.view, n->view, sizeof C.ao_buf.view);
    free(n);
    return 1;
}

// The GI/sharpening scene snapshot, freed when the GPU is done with the submission that replaced it
// (gi_snap_for).
typedef struct {
    VkImage img;
    VmaAllocation mem;
    VkImageView view;
} GiSnapImage;

static void gi_snap_free(void *arg) {
    GiSnapImage *m = arg;
    VkCtx *c = vk_ctx();
    if (c) {
        if (m->view) vkDestroyImageView(c->device, m->view, NULL);
        if (m->img) vmaDestroyImage(c->vma, m->img, m->mem);
    }
    free(m);
}

// C.gi_snap large enough for a w x h scene: as it is, or a new B10G11R11 image covering both sizes
// (the scene sits in its top left; the shader scales its snapshot uv by scene over covered size in
// pc.mip.yz). Four levels: the scene copy and three blurred ones, the area-light chain the gather
// reads at mip 2 (near bounce) and mip 3 (wide light). A new image still needs its layout barrier
// recorded, which march does after its own full barrier (C.gi_snap.fresh). 0: no memory, or the
// device cannot sample, filter and blit the scene format; the caller turns the GI and the
// sharpening off for the frame rather than let them read the image being written.
static int gi_snap_for(VkExec *ex, uint32_t w, uint32_t h) {
    if (C.gi_snap.img && C.gi_snap.w >= w && C.gi_snap.h >= h) return 1;
    VkCtx *c = vk_ctx();
    VkFormatProperties r11;
    vkGetPhysicalDeviceFormatProperties(c->phys, VK_FORMAT_B10G11R11_UFLOAT_PACK32, &r11);
    VkFormatFeatureFlags need = VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT |
                                VK_FORMAT_FEATURE_SAMPLED_IMAGE_FILTER_LINEAR_BIT |
                                VK_FORMAT_FEATURE_BLIT_SRC_BIT | VK_FORMAT_FEATURE_BLIT_DST_BIT;
    uint32_t nw = C.gi_snap.w > w ? C.gi_snap.w : w, nh = C.gi_snap.h > h ? C.gi_snap.h : h;
    uint32_t mips = 4;
    while (mips > 1 && ((nw >> (mips - 1)) == 0 || (nh >> (mips - 1)) == 0)) mips--;
    GiSnapImage *n = calloc(1, sizeof *n);
    int ok = n && (r11.optimalTilingFeatures & need) == need;
    if (ok) {
        VkImageCreateInfo ii = {.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO, .imageType = VK_IMAGE_TYPE_2D,
                                .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32, .extent = {nw, nh, 1},
                                .mipLevels = mips, .arrayLayers = 1, .samples = VK_SAMPLE_COUNT_1_BIT,
                                .tiling = VK_IMAGE_TILING_OPTIMAL,
                                .usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                                         VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                                .initialLayout = VK_IMAGE_LAYOUT_UNDEFINED};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE};
        ok = vmaCreateImage(c->vma, &ii, &ai, &n->img, &n->mem, NULL) == VK_SUCCESS;
    }
    if (ok) {
        VkImageViewCreateInfo vi = {.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO, .image = n->img,
                                    .viewType = VK_IMAGE_VIEW_TYPE_2D,
                                    .format = VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mips, 0, 1}};
        ok = vkCreateImageView(c->device, &vi, NULL, &n->view) == VK_SUCCESS;
    }
    if (!ok) {
        if (n) gi_snap_free(n);
        if (!C.gi_snap.logged) {
            C.gi_snap.logged = 1;
            rt_log("vk: Glamarye GI and sharpening off: the scene snapshot image could not be made");
        }
        return 0;
    }
    GiSnapImage *old = malloc(sizeof *old);
    if (old) {
        *old = (GiSnapImage){.img = C.gi_snap.img, .mem = C.gi_snap.mem, .view = C.gi_snap.view};
        if (old->img) vk_completion_add(ex->fence, gi_snap_free, old);
        else free(old);
    }
    C.gi_snap.w = nw, C.gi_snap.h = nh, C.gi_snap.mips = mips, C.gi_snap.fresh = 1;
    C.gi_snap.img = n->img, C.gi_snap.mem = n->mem, C.gi_snap.view = n->view;
    free(n);
    return 1;
}

// One blit between snapshot levels (or the scene into level 0), both in GENERAL as the reflections'
// copy blits are, with the full barrier after it so the next level reads what this one wrote.
static void gi_snap_blit(VkCommandBuffer cb, VkImage src, uint32_t sl, uint32_t slayer, uint32_t sw, uint32_t sh,
                         VkImage dst, uint32_t dl, uint32_t dw, uint32_t dh, VkFilter f) {
    VkImageBlit b = {.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, sl, slayer, 1},
                     .srcOffsets = {{0, 0, 0}, {(int32_t)sw, (int32_t)sh, 1}},
                     .dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dl, 0, 1},
                     .dstOffsets = {{0, 0, 0}, {(int32_t)dw, (int32_t)dh, 1}}};
    vkCmdBlitImage(cb, src, VK_IMAGE_LAYOUT_GENERAL, dst, VK_IMAGE_LAYOUT_GENERAL, 1, &b, f);
    mem_barrier(cb);
}

// The half-resolution lighting pass after the G-buffer: eight targets at half the scene's size, the first RGBA8. In a
// chunked replay the scan resolves the targets without creating entries (vk_exec.c resolve_target, peek), and the first
// target's entry may not exist yet when the scan reaches the pass: it then carries its texture record with no image and
// no format, on alternate frames of a ping-pong pair. The shape alone (eight targets at half the scene's size, a
// texture in slot 0) names the pass then too, and the record is kept so the chunk that records the march can resolve
// the image (vk_exec.c run_job, vk_contact_exec); dropping it there lost the visibility every other frame, and with it
// the contact shadows and the god rays that read the same target.
static int is_lighting(const VkExec *ex) {
    const VkExecTarget *t = &ex->color[0];
    return C.scene.image && ex->pass_ncolor == 8 && t->tex && !t->level &&
           ex->pass_w * 2 == C.scene.width && ex->pass_h * 2 == C.scene.height &&
           ((t->image && t->img && t->format == VK_FORMAT_R8G8B8A8_UNORM) ||
            (!t->image && !t->img && t->format == VK_FORMAT_UNDEFINED));
}

// The game's enclosure cube: one 16x16 R16F target, a layer of a six-layer image, the pass's only target.
static int is_enclosure(const VkExec *ex) {
    const VkExecTarget *t = &ex->color[0];
    return ex->pass_ncolor == 1 && t->image && t->img && !t->level && t->format == VK_FORMAT_R16_SFLOAT &&
           t->width == 16 && t->height == 16 && t->img->layers == 6 && t->base_layer < 6;
}

// The lighting composite: the remembered scene colour as the only target, with a D16 depth of its size.
static int is_composite(const VkExec *ex) {
    return C.scene.image && ex->pass_ncolor >= 1 && ex->color[0].image == C.scene.image && !ex->color[0].level &&
           ex->depth.format == VK_FORMAT_D16_UNORM && ex->pass_w == C.scene.width && ex->pass_h == C.scene.height;
}

// The frames presented so far. The replay and the plan run in the order of the game's submissions and presents (the
// replay thread handles a present after the submissions queued before it), so the value names the frame being replayed.
static uint64_t frame_now(void) {
    return __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
}

int vk_contact_plan(const VkExec *ex, int pass, VkExecJob *j) {
    int ssr = vk_ssr_wanted();
    if (!ssr && !vk_godrays_wanted() && !vk_fog_wanted() &&
        !vk_reshade_depth_on() && !C.strength &&
        (ex->ao.mode == AO_SSAO || ex->ao.strength == 0.0f)) {
        C.pending = 0;
        return 0;
    }
    if (pass) {
        const VkExecTarget *scene, *depth;
        // The camera block: c4 of the fragment stage, 0x940 bytes. The composite binds it only after its pass begins, so
        // the newest one seen at any pass start serves.
        const p_bind_buf *b = &ex->ubo[1][1];
        if (b->addr && b->size == 0x940) C.c4 = b->addr;
        if (is_gbuffer(ex, &scene, &depth)) {
            C.pending = 0;
            // A later G-buffer pass into the same scene colour and depth continues this frame's scene after its
            // lighting pass (the cooking scene draws one): keep the sun visibility, or the frame's march finds none.
            // The march takes it (below), so the next frame's first G-buffer pass starts without one. A frame whose
            // march did not run leaves it behind: the frame stamp drops it, because its texture record and pin may be
            // freed once the submissions of that frame are done (vk_texture.c destroy_tex, nvn_pins_sweep).
            int same = C.sun.tex && C.sun_frame == frame_now() && C.scene.image == scene->image &&
                       C.depth.image == depth->image;
            C.scene = *scene, C.depth = *depth;
            // The reflections' classes and normal are this pass's targets 0 and 3, at the scene's size. They were
            // taken from the half-resolution lighting pass below, whose target 3 is not RGBA8, so the reflections
            // never found a normal and stayed off however they were set.
            C.aux[0] = aux_target(ex, 0), C.aux[1] = aux_target(ex, 3);
            if (ssr && !C.gbuf_logged) {   // once: what the reflections found, for a report from another GPU or update
                C.gbuf_logged = 1;
                int f[8] = {0};
                for (uint32_t i = 0; i < ex->pass_ncolor && i < 8; i++) f[i] = (int)ex->color[i].format;
                rt_log("vk: G-buffer %ux%u for the reflections: %u colour targets, formats %d %d %d %d %d %d %d %d; "
                       "object classes (target 0) %s, normal (target 3) %s",
                       ex->pass_w, ex->pass_h, ex->pass_ncolor, f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7],
                       C.aux[0].image ? "found" : "missing", C.aux[1].image ? "found" : "missing");
            }
            if (!same) C.sun = (VkExecTarget){0};
            C.storage = (scene->img->usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0;
            return 0;
        }
        if (is_enclosure(ex)) {
            C.encl = vk_texture_ref(ex->color[0].img);   // a frame may hold more than one G-buffer pass: kept by frame, not reset there
            C.encl_frame = frame_now();
            return 0;
        }
        if ((C.strength || vk_godrays_wanted() || vk_fog_wanted() ||
             (ex->ao.mode != AO_SSAO && ex->ao.strength > 0.0f)) && is_lighting(ex)) {   // the AO ambient share and the fog read the visibility too
            C.sun = ex->color[0], C.sun_frame = frame_now();
            return 0;
        }
        // A pass with several targets that is not the lighting pass is_lighting wants: remembered so the log line
        // for a lost sun visibility can say what the frame offered instead (target count, size, first format, and
        // whether slot 0 carried a texture record, an image and a texture entry: an Ultrahand frame's rejected
        // 8-target half-size pass read format 0, which alone does not say which is_lighting term refused it).
        if (C.scene.image && ex->pass_ncolor >= 4) {
            C.light_miss_frame = frame_now();
            C.light_miss_ncolor = ex->pass_ncolor, C.light_miss_w = ex->pass_w, C.light_miss_h = ex->pass_h;
            C.light_miss_format = (int)ex->color[0].format, C.light_miss_level = ex->color[0].level;
            C.light_miss_scene_w = C.scene.width, C.light_miss_scene_h = C.scene.height;
            C.light_miss_tex = ex->color[0].tex != NULL;
            C.light_miss_image = ex->color[0].image != VK_NULL_HANDLE;
            C.light_miss_img = ex->color[0].img != NULL;
        }
        if (is_composite(ex)) {
            C.pending = C.c4 != 0;
            return 0;
        }
    }
    if (!C.pending) return 0;
    C.pending = 0;
    // The menu gate: no host effect over the title or a game menu (menu_cursor.c menu_fx_blocked). The fade
    // drops to 0 there and ramps back over about a dozen frames in play, so returning from a menu fades the
    // effects in instead of popping them; the reflections, which have no strength to scale, join at half
    // fade, under the menu's own closing animation.
    static float fx_fade;
    if (menu_fx_blocked()) {
        fx_fade = 0.0f;
        C.sun = (VkExecTarget){0};
        return 0;
    }
    fx_fade = fx_fade >= 1.0f ? 1.0f : fx_fade + 1.0f / 12.0f;
    // This frame's lighting target, or none: one from an earlier frame may be freed already
    VkExecTarget sun = C.sun_frame == frame_now() ? C.sun : (VkExecTarget){0};
    C.sun = (VkExecTarget){0};
    const float *u = (const float *)(uintptr_t)C.c4;
    float lx = -u[44 * 4 + 0], ly = -u[44 * 4 + 1], lz = -u[44 * 4 + 2], ll = sqrtf(lx * lx + ly * ly + lz * lz);
    float px = u[7 * 4 + 0], py = u[8 * 4 + 1], zfar = u[14 * 4 + 1];
    if (!isfinite(px) || !isfinite(py) || !isfinite(zfar) || !(px > 0) || !(py > 0) || !(zfar > 1)) return 0;
    // The linear depth target holds (z - near) / (far - near), not z / far: with the near plane at about 1 m, reading
    // it as z / far put every reconstructed position about 1 m too close. Row 14 x is the near plane; it is taken only
    // when the projection (rows 9 and 10) agrees with it, else 0 keeps z / far.
    float znear = u[14 * 4 + 0], p22 = u[9 * 4 + 2], p23 = u[9 * 4 + 3], from_proj = p22 != 1.0f ? p23 / (p22 - 1.0f) : 0.0f;
    if (!(isfinite(znear) && znear > 0.0f && znear < zfar && u[10 * 4 + 2] == -1.0f &&
          fabsf(from_proj - znear) <= 0.01f * znear))
        znear = 0.0f;
    int have_sun = isfinite(ll) && ll > 1e-6f;
    float strength = have_sun && C.storage ? (float)C.strength / 100.0f * fx_fade : 0.0f;   // no storage on the scene colour: no march (the reflections still run)
    float ao_strength = ex->ao.mode != AO_SSAO && __atomic_load_n(&stock_ao_patched, __ATOMIC_RELAXED) ? ex->ao.strength : 0.0f;
    // The AO/GI debug view shows the occlusion even with the strength slider at 0: at least 100% for the view.
    if (ao_strength == 0.0f && ex->ao.mode != AO_SSAO && cfg_bool("TOTK_AO_DEBUG") &&
        __atomic_load_n(&stock_ao_patched, __ATOMIC_RELAXED))
        ao_strength = 1.0f;
    if (strength == 0.0f && ao_strength == 0.0f && !cfg_bool("TOTK_GI") && !cfg_bool("TOTK_GLAMARYE_SHARPEN") && !vk_reshade_depth_on() &&
        !ssr && !vk_godrays_wanted() && !vk_fog_wanted())
        return 0;
    if (have_sun) {
        lx /= ll, ly /= ll, lz /= ll;
    } else {
        lx = ly = lz = 0.0f;
    }
    float w = (float)C.scene.width, h = (float)C.scene.height;
    *j = (VkExecJob){.znear = znear, .scene = C.scene, .depth = C.depth, .sun = sun, .aux = {C.aux[0], C.aux[1]},
                     // The game renders one face per frame but skips some frames (about one in nine in the
                     // Rauru well): a cube from up to 30 frames back serves, or the march flickered on and off.
                     .encl = frame_now() - C.encl_frame <= 30 ? C.encl : (VkTextureRef){0},
                     .pc = {px, py, zfar, strength,
                            lx, ly, lz, 0.6f,
                            w, h, 1.0f / w, 1.0f / h,
                            0, 0, ao_strength * fx_fade, ex->ao.radius}, .fx_fade = fx_fade};
    // The scene camera's view rows 0-2: the fog march and the AO ambient share read them.
    memcpy(j->cam_view, u, sizeof j->cam_view);
    return 1;
}

static void march(VkExec *ex, const VkExecJob *j) {
    if (vk_reshade_depth_on()) vk_reshade_record(ex, &j->depth, j->pc[2]);
    if (!C.tried) init(vk_ctx());
    if (!C.ok) return;
    unsigned variant = j->pc[14] > 0.0f && ex->ao.mode == AO_XEGTAO ? 1 + ex->ao.quality : 0;
    int xegtao = variant >= 1 && variant <= 4;
    VkPipeline pipeline = contact_pipeline(variant);
    if (!pipeline) return;
    VkImageView in = vk_exec_target_view(j->depth.img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D, VK_IMAGE_ASPECT_COLOR_BIT,
                                         0, 0, 1, 0);
    VkImageView out = vk_exec_target_view(j->scene.img, j->scene.format, VK_IMAGE_VIEW_TYPE_2D,
                                          VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0);
    if (!in || !out) return;
    VkImageView sun = j->sun.img ? vk_exec_target_view(j->sun.img, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_VIEW_TYPE_2D,
                                                       VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1, 0)
                                 : VK_NULL_HANDLE;
    // No sun visibility this frame: no contact shadows. Darkening every pixel instead made rooms and caves dark, where
    // every march toward the sun meets the roof or rock, and the march's streaks drew thin dark lines on the walls. The
    // AO sharing this dispatch does not need the sun, so with an AO mode on the pass still runs at contact strength 0
    // (the shader reads the visibility as 0 with none bound): returning here took the AO away too, and where the
    // lighting pass went unrecognised on alternate frames the AO flickered off with it. The log says when the
    // visibility goes missing and when it comes back, and what the frame offered in its place.
    if ((sun != VK_NULL_HANDLE) == C.sun_missing) {
        C.sun_transitions++;
        // The first changes in full, then one summary every 1000: an alternating loss used to spend the whole
        // 200-line allowance in 200 frames and then go silent for the rest of the run, however long it lasted.
        if (C.sun_transitions % 1000 == 0 && (C.strength || vk_godrays_wanted()))
            rt_log("vk: contact shadows: sun visibility found or lost %u times so far (now %s, after %u frames)",
                   C.sun_transitions, sun ? "back" : "missing", C.sun_frames);
        else if (C.sun_lines < 200 && (C.strength || vk_godrays_wanted())) {
            C.sun_lines++;
            if (sun) {
                rt_log("vk: contact shadows: sun visibility back after %u frames", C.sun_frames);
            } else if (j->sun.img) {
                rt_log("vk: contact shadows: no sun visibility after %u frames (the lighting target's view could not "
                       "be created), contact shadows off until it returns", C.sun_frames);
            } else if (C.light_miss_ncolor) {
                rt_log("vk: contact shadows: no sun visibility after %u frames (last lighting-like pass, %lld frames "
                       "ago: %u targets %ux%u, first format %d level %u, slot 0 tex %d image %d img %d, scene then "
                       "%ux%u; the scene is %ux%u and is_lighting wants 8 RGBA8 targets at half size), contact "
                       "shadows off until it returns", C.sun_frames,
                       (long long)frame_now() - (long long)C.light_miss_frame, C.light_miss_ncolor, C.light_miss_w,
                       C.light_miss_h, C.light_miss_format, C.light_miss_level, C.light_miss_tex, C.light_miss_image,
                       C.light_miss_img, C.light_miss_scene_w, C.light_miss_scene_h, j->scene.width, j->scene.height);
            } else {
                rt_log("vk: contact shadows: no sun visibility after %u frames (no lighting-like pass seen before the "
                       "composite), contact shadows off until it returns", C.sun_frames);
            }
        }
        C.sun_missing = !sun, C.sun_frames = 0;
    }
    C.sun_frames++;
    // The contact strength ramps back over four marches when the visibility returns, so a loss fades the shadows
    // instead of popping them. A march with no visibility decays the ramp by a quarter instead of halving it:
    // Ultrahand's extra passes lose the visibility for exactly one march at a time, and the AO ambient share
    // holds on the negated ramp (pc.env.y below, ambient_share in the shader), so a gentler decay keeps an
    // alternating loss from swinging the AO between full weight and a half-ramped share. A lasting loss still
    // reaches 0 in about ten marches, and while it lasts the contact shader reads no visibility anyway.
    C.sun_ramp = sun ? fminf(1.0f, C.sun_ramp + 0.25f) : C.sun_ramp * 0.75f;
    if (!sun && j->pc[14] <= 0.0f && !cfg_bool("TOTK_GI") && !cfg_bool("TOTK_GLAMARYE_SHARPEN")) return;   // no AO, GI or sharpening to serve either
    VkImageView up = VK_NULL_HANDLE;
    if (j->encl.use_seq) {   // the cube may be gone by now: the weak reference says so instead of a stale pin
        vk_texture_lock();
        const VkTexImage *cube = vk_texture_resolve_locked(j->encl);
        if (cube) up = vk_exec_target_view(cube, VK_FORMAT_R16_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                           VK_IMAGE_ASPECT_COLOR_BIT, 0, 2, 1, 0);   // layer 2: +Y, up
        vk_texture_unlock();
    }
    // XeGTAO reads its horizons from a prefiltered depth chain (the reference XeGTAO_PrefilterDepths), built by
    // the same pipeline in its prefilter mode before the main dispatch. The chain image is made here, on the
    // host; its layout barrier is recorded below, after the full barrier. It must exist and be in GENERAL
    // whenever that pipeline runs, sampled or not, because the shader declares its r32f storage binding; if it
    // cannot be made the dispatch is skipped rather than bound a dummy of the wrong format. Without linear R32F
    // filtering the chain is not built or sampled and the horizons keep the shader's footprint summary
    // (pc.mip.w stays 0).
    if (xegtao && !mip_for(ex, j->scene.width, j->scene.height)) return;
    if (variant != 0 && !ao_buf_for(ex, j->scene.width, j->scene.height)) return;
    int ao_debug = cfg_bool("TOTK_AO_DEBUG") && j->pc[14] > 0.0f;
    int debug_view = ao_debug ? 4 : C.debug;   // 4: AO/GI on white; 1..3: the contact debug views
    int chain = xegtao && C.mip_filter && debug_view != 1 && debug_view != 2 && debug_view != 3;
    // The a-trous stages after the main pass (contact_shadow.comp xegtao_atrous): low, medium and high write
    // their occlusion to the AO buffer and denoise it at strides of 2, 4, 8 and 16 pixels, the widest stride
    // following the radius so a small radius keeps its detail, then composite it onto the scene. Ultra's 54
    // horizon taps already average the plateaus away in the pixel, so it keeps the in-place main pass with the
    // tile denoise alone and pays neither a stage nor the composite. The debug views keep it in place too.
    int buffer = xegtao && debug_view != 1 && debug_view != 2 && debug_view != 3 && C.atrous && ex->ao.quality < 3;
    // The GI gather and the sharpening read the pre-pass snapshot (gi_snap_for), never the scene
    // being written. The contact debug views apply neither, so they pay no copy. Without a
    // snapshot both sit out this frame (pc.env.z/w stay 0 below).
    int gi_wanted = (cfg_bool("TOTK_GI") || cfg_bool("TOTK_GLAMARYE_SHARPEN")) &&
                    debug_view != 1 && debug_view != 2 && debug_view != 3;
    int gi_snap = gi_wanted && gi_snap_for(ex, j->scene.width, j->scene.height);
    int max_stride = j->pc[15] >= 2.0f ? 16 : j->pc[15] >= 1.0f ? 8 : j->pc[15] >= 0.5f ? 4 : 2;
    int stages = 0;
    if (buffer)
        for (int stride = 2; stride <= max_stride; stride *= 2) stages++;
    if (xegtao) {
        // One line whenever what actually runs changes, so a log can tell a denoise that never ran (no chain,
        // no stages) from one that ran at the wrong scale: the quality and its horizon taps, the chain, the
        // tile and a-trous stages, the radius and strength, and the scene size.
        static const int slices[4] = {1, 2, 3, 9}, steps[4] = {2, 2, 3, 3};
        int key[8] = {(int)ex->ao.quality, chain, buffer, stages, stages ? max_stride : 0,
                      (int)(j->pc[15] * 100.0f + 0.5f), (int)(ex->ao.strength * 100.0f + 0.5f),
                      (int)j->scene.width};
        if (memcmp(key, C.denoise_log, sizeof key)) {
            memcpy(C.denoise_log, key, sizeof key);
            char strides[32] = "";
            for (int stride = 2, at = 0; stride <= max_stride && stages; stride *= 2)
                at += snprintf(strides + at, sizeof strides - at, "%s%d", at ? "/" : "", stride);
            rt_log("vk: XeGTAO denoise active: quality %s (%d slices x %d steps, %d horizon taps), depth chain %s, "
                   "tile denoise 2 stages%s%s, radius %.0f%%, strength %.0f%%, scene %ux%u",
                   ao_qualities[ex->ao.quality], slices[ex->ao.quality], steps[ex->ao.quality],
                   slices[ex->ao.quality] * steps[ex->ao.quality] * 2,
                   chain ? "4 levels trilinear" : debug_view ? "off (debug view)"
                                                 : "off (R32F linear filtering unsupported, footprint fallback)",
                   stages ? ", a-trous strides " : ex->ao.quality == 3 ? ", a-trous off (ultra)" : ", a-trous off",
                   stages ? strides : "", j->pc[15] * 100.0f, ex->ao.strength * 100.0f,
                   j->scene.width, j->scene.height);
        }
    }
    // Split timers: the AO chain (prefilter, horizons, a-trous) in the ao row; in buffer mode the
    // composite dispatch, which carries the contact march, gets its own contacto span below, so the
    // contact cost is measured instead of hiding inside the AO total. In place (ultra, HBAO+) the two
    // share one dispatch and the span is the ao row when an AO mode runs, contacto when it does not.
    VkFxTime fx = vk_fx_times_begin(ex->cb, variant != 0 || j->pc[14] > 0.0f ? VK_FX_AO : VK_FX_CONTACT);
    VkFxTime fx_contact = {-1, -1, 0};
    // A full barrier that also takes the images in the feedback layout back to GENERAL (vk_exec.c barrier_to): the
    // G-buffer's linear depth and scene colour are such images once a draw sampled them in their own pass, and the march
    // binds them in GENERAL. A memory barrier alone left them in ATTACHMENT_FEEDBACK_LOOP_OPTIMAL_EXT.
    vk_exec_barrier(ex);
    VkCommandBuffer cb = ex->cb;
    if (xegtao && C.mip.fresh) {
        C.mip.fresh = 0;
        VkImageMemoryBarrier2 ib = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                    .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                    .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                    .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = C.mip.img,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1}};
        VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                               .pImageMemoryBarriers = &ib};
        vkCmdPipelineBarrier2(cb, &di);
        ex->recorded++;
    }
    if (variant != 0 && C.ao_buf.fresh) {
        C.ao_buf.fresh = 0;
        VkImageMemoryBarrier2 ib[2];
        for (int i = 0; i < 2; i++)
            ib[i] = (VkImageMemoryBarrier2){.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                            .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                            .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                            .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
                                            .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = C.ao_buf.img[i],
                                            .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
        VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 2,
                               .pImageMemoryBarriers = ib};
        vkCmdPipelineBarrier2(cb, &di);
        ex->recorded++;
    }
    if (gi_snap && C.gi_snap.fresh) {
        C.gi_snap.fresh = 0;
        VkImageMemoryBarrier2 ib = {.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2,
                                    .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                    .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                                    .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                                    .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED, .newLayout = VK_IMAGE_LAYOUT_GENERAL,
                                    .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
                                    .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED, .image = C.gi_snap.img,
                                    .subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, VK_REMAINING_MIP_LEVELS, 0, 1}};
        VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .imageMemoryBarrierCount = 1,
                               .pImageMemoryBarriers = &ib};
        vkCmdPipelineBarrier2(cb, &di);
        ex->recorded++;
    }
    if (gi_snap) {
        // The scene as the composite left it, then its blurred mips, before any dispatch writes it.
        uint32_t w = j->scene.width, h = j->scene.height;
        gi_snap_blit(cb, j->scene.image, 0, j->scene.base_layer, w, h, C.gi_snap.img, 0, w, h, VK_FILTER_NEAREST);
        for (uint32_t l = 1; l < C.gi_snap.mips && (w >> l) && (h >> l); l++)
            gi_snap_blit(cb, C.gi_snap.img, l - 1, 0, w >> (l - 1), h >> (l - 1), C.gi_snap.img, l, w >> l, h >> l,
                         VK_FILTER_LINEAR);
        ex->recorded += 2 * (int)C.gi_snap.mips;
    }
    float pcv[28] = {0};
    memcpy(pcv, j->pc, sizeof j->pc);
    pcv[16] = j->znear;
    pcv[12] = ao_debug ? 4.0f : pcv[3] > 0.0f ? (float)C.debug : 0.0f;
    pcv[3] *= C.sun_ramp;   // with no sun visibility pcv[13] is 0 and the shader darkens nothing: AO alone
    pcv[13] = sun ? 1.0f : 0.0f;
    pcv[17] = up ? 1.0f : 0.0f;   // the enclosure cube's up face bound at binding 3 (pc.depth.y in the shader)
    pcv[18] = xegtao ? (float)j->scene.width / (float)C.mip.w : 1.0f;   // the scene in the chain's top left
    pcv[19] = xegtao ? (float)j->scene.height / (float)C.mip.h : 1.0f;
    pcv[20] = buffer ? 5.0f : 0.0f;   // pc.mip.x: the main pass into the AO buffer, or in place on the scene
    pcv[21] = gi_snap ? (float)j->scene.width / (float)C.gi_snap.w : 1.0f;    // pc.mip.yz: scene in the snapshot's top left
    pcv[22] = gi_snap ? (float)j->scene.height / (float)C.gi_snap.h : 1.0f;
    pcv[23] = chain ? (float)C.mip.levels : 0.0f;   // chain levels the main pass may sample (pc.mip.w)
    // pc.env: the AO environment. x: strength by the hour, from the main light's world elevation -- the view
    // direction (pcv[4..6]) turned back to world by the camera view's transpose (column 1 is world up in view
    // space), only when the view rows look like a basis. Low light (dawn,
    // dusk, night) takes 0.65 so the AO does not crush an already dark ambient; high light takes 1. The game
    // clock itself is not read anywhere in the host, and at night the main light is the moon, so a high moon
    // reads as a high sun: the factor follows the light, not the clock. y: the sun ramp, so the ambient
    // share fades in with the returning visibility. z/w: FogStart/FogEnd, 0/0 while no palette fog is known
    // here (the header comment says why); the shader then uses its distance fade.
    {
        float elev = 0.0f;
        int known = pcv[4] != 0.0f || pcv[5] != 0.0f || pcv[6] != 0.0f;
        for (int r = 0; r < 3 && known; r++) {
            float len2 = 0.0f;
            for (int i = 0; i < 3; i++) {
                float v = j->cam_view[r * 4 + i];
                if (!isfinite(v)) known = 0;
                len2 += v * v;
            }
            if (!(len2 > 0.81f && len2 < 1.21f)) known = 0;
        }
        if (known) {
            elev = j->cam_view[1] * pcv[4] + j->cam_view[5] * pcv[5] + j->cam_view[9] * pcv[6];
            elev = elev < -1.0f ? -1.0f : elev > 1.0f ? 1.0f : elev;
        }
        float t = (elev + 0.02f) / 0.37f;
        t = t < 0.0f ? 0.0f : t > 1.0f ? 1.0f : t;
        pcv[24] = known ? 0.65f + 0.35f * t * t * (3.0f - 2.0f * t) : 1.0f;
        pcv[25] = sun ? C.sun_ramp : -C.sun_ramp;   // negative: no visibility bound, the AO share holds (ambient_share)
        pcv[26] = gi_snap && cfg_bool("TOTK_GI") ? (float)cfg_int("TOTK_GI_STRENGTH") / 100.0f * j->fx_fade : 0.0f;
        pcv[27] = gi_snap && cfg_bool("TOTK_GLAMARYE_SHARPEN")
                      ? (float)cfg_int("TOTK_GLAMARYE_SHARPEN_STRENGTH") / 100.0f * j->fx_fade
                      : 0.0f;
        int bucket = known ? (int)lrintf(elev * 10.0f) + 20 : 998;   // offset so the zeroed bucket logs the first march too
        if (pcv[14] > 0.0f && bucket != C.ao_hour_bucket) {
            C.ao_hour_bucket = bucket;
            rt_log("vk: AO natural: main-light elevation %s%.2f, hour strength %.2f, ambient-only share, "
                   "visibility floor 0.40, distance fade 45-160 m to 20%% (EnvPalette FogStart/FogEnd not "
                   "exposed to this pass, so the fade stands in for the real fog)",
                   known ? "" : "unknown, ", elev, pcv[24]);
        }
    }
    if (!C.logged && j->pc[3] > 0.0f) {
        C.logged = 1;
        rt_log("vk: contact shadows on a %ux%u scene, sun toward %.3f %.3f %.3f (view space), near %g, far %g; %s",
               j->scene.width, j->scene.height, pcv[4], pcv[5], pcv[6], pcv[16], pcv[2],
               sun ? "sunlit pixels only" : "no sun visibility found: AO only, contact shadows held off");
    }
    if (up && !C.logged_up) {
        C.logged_up = 1;
        rt_log("vk: contact shadows: the game's enclosure cube found; none under rock overhead");
    }
    VkDescriptorImageInfo ii = {C.sampler, in, VK_IMAGE_LAYOUT_GENERAL}, oi = {VK_NULL_HANDLE, out, VK_IMAGE_LAYOUT_GENERAL},
                          si = {C.sampler, sun ? sun : in, VK_IMAGE_LAYOUT_GENERAL},   // not read without a sun view
                          ui = {C.sampler, up ? up : in, VK_IMAGE_LAYOUT_GENERAL},     // not read without an up view
                          mi = {VK_NULL_HANDLE, xegtao ? C.mip.level[0] : out, VK_IMAGE_LAYOUT_GENERAL},
                          ci = {C.sampler_mip, xegtao ? C.mip.view : in, VK_IMAGE_LAYOUT_GENERAL},
                          ai_out = {VK_NULL_HANDLE, variant != 0 ? C.ao_buf.view[0] : out, VK_IMAGE_LAYOUT_GENERAL},
                          ai_in = {C.sampler, variant != 0 ? C.ao_buf.view[1] : in, VK_IMAGE_LAYOUT_GENERAL},
                          gi = {C.sampler_mip, gi_snap ? C.gi_snap.view : in, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w[9] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &oi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &si},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ui},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 4, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &mi},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 5, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ci},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 6, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ai_out},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 7, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ai_in},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 8, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &gi}};
    vkCmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
    if (chain) {
        // The chain, level by level: level 1 from the game's raw depth, each next from the level above it, a
        // barrier between levels so the next reads what the last wrote. The prefilter writes only its level
        // (binding 4) and reads only its source (binding 0); the other bindings ride along unread.
        for (uint32_t level = 1; level <= C.mip.levels; level++) {
            uint32_t dw = j->scene.width >> level, dh = j->scene.height >> level;
            if (!dw) dw = 1;
            if (!dh) dh = 1;
            float pre[28];
            memcpy(pre, pcv, sizeof pre);
            pre[8] = (float)dw, pre[9] = (float)dh, pre[10] = 1.0f / (float)dw, pre[11] = 1.0f / (float)dh;
            pre[12] = 0.0f;
            pre[20] = (float)level;                     // pc.mip.x: the level being written
            pre[21] = 0.0f;                             // pc.mip.y: the source view holds one level, at lod 0
            pre[22] = level == 1 ? 1.0f : 0.0f;         // pc.mip.z: the source is the game's raw depth
            ii.imageView = level == 1 ? in : C.mip.src[level - 2];
            mi.imageView = C.mip.level[level - 1];
            rec_push(C.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.layout, 0, 9, w);
            vkCmdPushConstants(cb, C.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pre, pre);
            vkCmdDispatch(cb, (dw + 15) / 16, (dh + 7) / 8, 1);
            mem_barrier_compute(cb);
            ex->recorded += 4;
        }
        ii.imageView = in;
        mi.imageView = C.mip.level[0];
    }
    rec_push(C.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.layout, 0, 9, w);
    vkCmdPushConstants(cb, C.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pcv, pcv);
    vkCmdDispatch(cb, (j->scene.width + 15) / 16, (j->scene.height + 7) / 8, 1);
    if (buffer) {
        // The a-trous stages ping-pong the AO buffers, a barrier between stages so the next reads what the
        // last wrote, and the composite multiplies the result into the scene. All inside the fx_times span
        // above, so the ao row prices the denoise with the horizons it cleans.
        int cur = 0;
        for (int stride = 2; stages && stride <= max_stride; stride *= 2) {
            float den[28];
            memcpy(den, pcv, sizeof den);
            den[12] = 0.0f;
            den[20] = 6.0f;                 // pc.mip.x: an a-trous stage
            den[21] = (float)stride;        // pc.mip.y: its stride in pixels
            ai_out.imageView = C.ao_buf.view[1 - cur];
            ai_in.imageView = C.ao_buf.view[cur];
            mem_barrier_compute(cb);
            rec_push(C.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.layout, 0, 9, w);
            vkCmdPushConstants(cb, C.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof den, den);
            vkCmdDispatch(cb, (j->scene.width + 15) / 16, (j->scene.height + 7) / 8, 1);
            ex->recorded += 4;
            cur = 1 - cur;
        }
        vk_fx_times_end(cb, fx);   // the ao span ends where the contact-carrying composite begins
        fx_contact = vk_fx_times_begin(cb, VK_FX_CONTACT);
        float comp[28];
        memcpy(comp, pcv, sizeof comp);
        comp[12] = ao_debug ? 4.0f : 0.0f;   // the composite writes the AO/GI debug view itself
        comp[20] = 7.0f;                    // pc.mip.x: composite the AO buffer onto the scene
        ai_out.imageView = C.ao_buf.view[1 - cur];   // not written by the composite; bound for the declared binding
        ai_in.imageView = C.ao_buf.view[cur];
        mem_barrier_compute(cb);
        rec_push(C.push, cb, VK_PIPELINE_BIND_POINT_COMPUTE, C.layout, 0, 9, w);
        vkCmdPushConstants(cb, C.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof comp, comp);
        vkCmdDispatch(cb, (j->scene.width + 15) / 16, (j->scene.height + 7) / 8, 1);
        ex->recorded += 4;
    }
    vk_texture_storage_written(j->scene.img);   // the march wrote the scene colour: a fence write-back snapshot made before is stale
    mem_barrier(cb);   // and what follows sees the darkened colour
    vk_fx_times_end(cb, fx);           // already ended in buffer mode: ending again records nothing
    vk_fx_times_end(cb, fx_contact);
    ex->recorded += 6;
    vk_exec_draw_new_cb(ex);   // the game's bound compute pipeline and descriptors were replaced: bind them again
}

void vk_contact_exec(VkExec *ex, const VkExecJob *j) {
    // A lighting target the scan could not resolve (is_lighting) arrives as its texture record alone: resolve the
    // image here, where the march is recorded, and keep it only when it is the RGBA8 target the shape promised.
    VkExecJob job = *j;
    if (!job.sun.img && job.sun.tex) {
        const VkTexImage *img = vk_texture_get(job.sun.tex);
        if (img && img->format == VK_FORMAT_R8G8B8A8_UNORM && img->type == VK_IMAGE_TYPE_2D) {
            job.sun.img = img, job.sun.image = img->image, job.sun.format = img->format;
            job.sun.width = img->width, job.sun.height = img->height;
        } else {
            job.sun = (VkExecTarget){0};
        }
    }
    j = &job;
    // The march also serves the AO modes (pc[14]) and reshade_depth's record, not only the contact strength (pc[3]).
    if (j->pc[3] > 0 || j->pc[14] > 0 || cfg_bool("TOTK_GI") || cfg_bool("TOTK_GLAMARYE_SHARPEN") || vk_reshade_depth_on()) march(ex, j);
    // The AO/GI debug view is a white picture with only the occlusion on it: the reflections, fog and god
    // rays that compose over the scene at this point would tint it, so they sit out while it is on.
    if (cfg_bool("TOTK_AO_DEBUG") && j->pc[14] > 0) return;
    // The menu fade's second half: the reflections, with no strength to scale, join here (see the gate in the plan).
    if (j->fx_fade >= 0.5f)
        vk_ssr_exec(ex, j);   // the reflections see the contact shadows, as they see every other shadow
    if (j->fx_fade >= 0.5f)
        vk_fog_exec(ex, j);   // the fog over the composed scene, replacing the native fog the palette turned off
    vk_godrays_exec(ex, j);   // the shafts add light over everything this point has composed
}

// The sequential replay's hooks; a chunk leaves the marches to the scan.
void vk_contact_pass_begin(VkExec *ex) {
    VkExecJob j;
    if (!ex->chunked && vk_contact_plan(ex, 1, &j)) vk_contact_exec(ex, &j);
}

void vk_contact_flush(VkExec *ex) {
    VkExecJob j;
    if (!ex->chunked && C.pending && vk_contact_plan(ex, 0, &j)) vk_contact_exec(ex, &j);
}

void vk_contact_release(void) {
    VkCtx *c = vk_ctx();
    plat_mutex_lock(&C.build_lock);
    PlatThread *worker = C.worker;
    C.worker = NULL;
    C.requested = C.taken;   // nothing more starts
    plat_mutex_unlock(&C.build_lock);
    if (worker) plat_thread_join(worker);   // a build in flight finishes before its layout goes
    if (c && C.tried) {
        for (int k = 0; k < AO_PIPE_VARIANTS; k++)
            if (C.pipe[k]) vkDestroyPipeline(c->device, C.pipe[k], NULL);
        if (C.sampler) vkDestroySampler(c->device, C.sampler, NULL);
        if (C.sampler_mip) vkDestroySampler(c->device, C.sampler_mip, NULL);
        if (C.ao_buf.img[0]) {
            AoImage *m = malloc(sizeof *m);
            if (m) {
                memcpy(m->img, C.ao_buf.img, sizeof m->img);
                memcpy(m->mem, C.ao_buf.mem, sizeof m->mem);
                memcpy(m->view, C.ao_buf.view, sizeof m->view);
                ao_buf_free(m);
            }
        }
        if (C.gi_snap.img) {
            GiSnapImage *m = malloc(sizeof *m);
            if (m) {
                *m = (GiSnapImage){.img = C.gi_snap.img, .mem = C.gi_snap.mem, .view = C.gi_snap.view};
                gi_snap_free(m);
            }
        }
        if (C.mip.img) {
            MipImage *m = malloc(sizeof *m);
            if (m) {
                *m = (MipImage){.img = C.mip.img, .mem = C.mip.mem, .view = C.mip.view};
                memcpy(m->level, C.mip.level, sizeof m->level);
                memcpy(m->src, C.mip.src, sizeof m->src);
                mip_free(m);
            }
        }
        if (C.layout) vkDestroyPipelineLayout(c->device, C.layout, NULL);
        if (C.dsl) vkDestroyDescriptorSetLayout(c->device, C.dsl, NULL);
    }
    memset(&C, 0, sizeof C);
}
