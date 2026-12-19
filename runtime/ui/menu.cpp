// The in-game menu core: Dear ImGui state, the event queue the window adapter fills, gamepad navigation, the Vulkan back
// end on our device and the menu's pages. Free of any window system (menu.h). ImGui runs on the present path only,
// under gfx_present.c's present lock; the event functions only queue.
//
// The Vulkan set-up follows LAS Recomp's runtime/nvn/vulkan/imgui_glue.cpp (https://github.com/peiikai/LASRecomp @
// da35b83a9611d046a9a681aae668d7085954d37f, MIT, Copyright (c) 2026 Peiikai): dynamic rendering into the swapchain
// image, an internal descriptor pool, vertex buffers rotated over more frames than are in flight.
//
// The pages are rows of option_rows.cpp. The look is the Herencia system of the fork owner's usb_monitor panel
// (Control-style borderless top tabs switched with L / R and Q / E, a search box, the description in a bottom bar,
// Inter / Playfair Display / JetBrains Mono), approved from a mock of that panel; the window over a dimmed game
// and the navigation follow SavageWindRecomp's runtime/ui/menu.mm (https://github.com/Revivedx/SavageWindRecomp @
// 575ad88e02f9a89a9a885d90039d48af33c982f4, MIT, Copyright (c) 2026 Revivedx and the Savage Wind Recomp
// contributors, Copyright (c) 2026 Peiikai).
#include <atomic>
#include <limits.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "imgui.h"
#include "imgui_internal.h"   // SetFocusID, NavCursorVisible
#include "backends/imgui_impl_vulkan.h"
// A private copy of stb_truetype, the parser Dear ImGui builds its font atlas with, to check a system font before the
// atlas gets it (font_usable). Its asserts only mark the font bad here.
static int g_font_bad;
#define STBTT_STATIC
#define STB_TRUETYPE_IMPLEMENTATION
#define STBTT_assert(x) ((x) ? (void)0 : (void)(g_font_bad = 1))
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wunused-function"
#include "imstb_truetype.h"
#pragma clang diagnostic pop
#include "ui/fonts_herencia.h"
#include "ui/amiibo_page.h"
#include "ui/binds_page.h"
#include "ui/menu_theme.h"
#include "ui/option_rows.h"
#include "ui/updates.h"

extern "C" {
#include "amiibo.h"
#include "cheats.h"
#include "cfg.h"
#include "fs.h"
#include "input.h"
#include "input_map.h"
#include "input_wsys.h"
#include "mods.h"
#include "perfmon.h"
#include "platform/platform.h"
#include "sysinfo.h"
#include "ui/menu.h"
#include "ui_text.h"
// host.h and vk.h pull in cpu.h, which is C only: the functions the menu needs from them, as declared there.
void rt_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
void vk_queue_lock(void);
void vk_queue_unlock(void);
int vk_exec_replay_workers(void);
void res_sizes(unsigned out[2], unsigned scene[2]);
double frame_step_limit_hz(void);
uint64_t gfx_presents_shown(void);   // gfx_present.c
int gfx_frame_gen_live(void);        // vk_backend.c
int gfx_video_elapsed_ms(void);      // video_record.cpp: -1 si no graba o ya se pidió parar
int gfx_video_limit_ms(void);        // límite capturado de la grabación en curso
int vk_ao_needs_restart(void);       // vk_contact.c: 1 sin storage de escena al arrancar (scene_storage_always apagado)
extern const int rt_game_version;
extern const char rt_port_version[];
void cheats_frame(uint64_t frame);   // cheats.c
bool tab_cheats(float scale);        // ui/cheats_tab.cpp; true: restart into the rebuild
// audren.h pulls in cpu.h through host.h: the one call the Sound tab needs from it, as declared there.
enum { AUDIO_DEVICE_NAME_MAX = 256 };
int audio_output_devices(char (*names)[AUDIO_DEVICE_NAME_MAX], int max);
int playtime_get(uint64_t *total_s, uint64_t *session_s);   // playtime.c
bool amiibo_check_font_rebuild(void);  // ui/amiibo_page.cpp; check and clear font rebuild request
}

// Roboto Medium (Apache-2.0, ui/fonts/LICENSE-Roboto.txt) with Latin, Vietnamese and Cyrillic glyphs.
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wc23-extensions"   // #embed in C++
static const unsigned char roboto_ttf[] = {
#embed "fonts/Roboto-Medium.ttf"
};
#pragma clang diagnostic pop

// ---- open state, any thread
static std::atomic<int> g_open;     // the menu is open
static std::atomic<int> g_reset;    // opened or closed since the last laid-out frame: drop stale input
static std::atomic<bool> g_installing;   // keep the game paused until Setup takes over

// g_open, the input block and the log line change together under open_lock, so they cannot disagree when the window thread
// (F1, Esc), the polling thread (combo) and the present path (Continue, B) race.
static PlatMutex open_lock = PLAT_MUTEX_INIT;

// want 0 or 1 sets the state; -1 flips it. Returns the new state.
static int change_open(int want) {
    plat_mutex_lock(&open_lock);
    int open = want < 0 ? !g_open.load() : want;
    if (g_open.load() != open) {
        g_open.store(open);
        g_reset.store(1);
        input_menu(open);
        rt_log("menu: %s", open ? "open" : "closed");
    }
    plat_mutex_unlock(&open_lock);
    return open;
}

static void set_open(int open) { change_open(open); }

static int g_failed_flag();
extern "C" int menu_is_open(void) { return g_open.load(std::memory_order_relaxed); }
extern "C" void menu_toggle(void) {
    if (!g_failed_flag() && !g_installing.load()) change_open(-1);
}

// ---- events from the window adapter, queued while the menu is open; the present path hands them to ImGui
enum { EV_KEY, EV_CHAR, EV_POS, EV_BUTTON, EV_WHEEL, EV_FOCUS, EV_MAX = 256 };
struct Ev { int type, a, b; float x, y; };
static PlatMutex ev_lock = PLAT_MUTEX_INIT;
static Ev ev_q[EV_MAX];
static int ev_n;

static void push(Ev e) {
    if (!menu_is_open()) return;
    plat_mutex_lock(&ev_lock);
    if (e.type == EV_POS && ev_n && ev_q[ev_n - 1].type == EV_POS) ev_q[ev_n - 1] = e;   // only the newest position
    else if (ev_n < EV_MAX) ev_q[ev_n++] = e;
    plat_mutex_unlock(&ev_lock);
}

extern "C" void menu_event_key(int key, int down) { push({EV_KEY, key, down, 0, 0}); }
extern "C" void menu_event_char(unsigned int codepoint) { push({EV_CHAR, (int)codepoint, 0, 0, 0}); }
extern "C" void menu_event_mouse_pos(float x, float y) { push({EV_POS, 0, 0, x, y}); }
extern "C" void menu_event_mouse_button(int button, int down) { push({EV_BUTTON, button, down, 0, 0}); }
extern "C" void menu_event_wheel(float dx, float dy) { push({EV_WHEEL, 0, 0, dx, dy}); }
extern "C" void menu_event_focus(int focused) { push({EV_FOCUS, focused, 0, 0, 0}); }

static void drain_events(ImGuiIO &io) {
    Ev q[EV_MAX];
    plat_mutex_lock(&ev_lock);
    int n = ev_n;
    for (int i = 0; i < n; i++) q[i] = ev_q[i];
    ev_n = 0;
    plat_mutex_unlock(&ev_lock);
    for (int i = 0; i < n; i++) {
        const Ev &e = q[i];
        switch (e.type) {
        case EV_KEY: io.AddKeyEvent((ImGuiKey)e.a, e.b != 0); break;
        case EV_CHAR: io.AddInputCharacter((unsigned int)e.a); break;
        case EV_POS: io.AddMousePosEvent(e.x, e.y); break;
        case EV_BUTTON: io.AddMouseButtonEvent(e.a, e.b != 0); break;
        case EV_WHEEL: io.AddMouseWheelEvent(e.x, e.y); break;
        case EV_FOCUS: io.AddFocusEvent(e.a != 0); break;
        }
    }
}

// ---- gamepad navigation: the Switch buttons of our SDL3 gamepad to ImGui's gamepad keys. Nintendo layout: A (east)
// activates, B (south) cancels.
static const struct { int bit; ImGuiKey key; } pad_keys[] = {
    {B_A, ImGuiKey_GamepadFaceDown}, {B_B, ImGuiKey_GamepadFaceRight}, {B_X, ImGuiKey_GamepadFaceUp},
    {B_Y, ImGuiKey_GamepadFaceLeft}, {B_L, ImGuiKey_GamepadL1}, {B_R, ImGuiKey_GamepadR1},
    {B_ZL, ImGuiKey_GamepadL2}, {B_ZR, ImGuiKey_GamepadR2}, {B_LEFT, ImGuiKey_GamepadDpadLeft},
    {B_UP, ImGuiKey_GamepadDpadUp}, {B_RIGHT, ImGuiKey_GamepadDpadRight}, {B_DOWN, ImGuiKey_GamepadDpadDown},
};
static uint64_t pad_prev;   // buttons at the last frame; a button held when the menu opened counts once released
static int stick_dir = -1;  // the D-pad button the left stick holds, -1 none

// The left stick moves the cursor as the D-pad does (ImGui's own stick handling only scrolls the page): past half way
// it holds the D-pad direction of its larger axis, kept until that axis falls under 0.35; ImGui repeats a held one.
static int stick_to_dpad(int32_t lx, int32_t ly) {
    float x = lx / 32767.0f, y = ly / 32767.0f;   // y up
    float along = stick_dir == B_LEFT ? -x : stick_dir == B_RIGHT ? x : stick_dir == B_UP ? y : stick_dir == B_DOWN ? -y : 0;
    if (stick_dir >= 0 && along > 0.35f) return stick_dir;
    if (fmaxf(fabsf(x), fabsf(y)) < 0.5f) return -1;
    return fabsf(x) > fabsf(y) ? (x < 0 ? B_LEFT : B_RIGHT) : (y > 0 ? B_UP : B_DOWN);
}

static void pad_events(ImGuiIO &io, int reset) {
    uint64_t b;
    int32_t lx, ly;
    int have = input_pad_read(&b, &lx, &ly);
    if (have) io.BackendFlags |= ImGuiBackendFlags_HasGamepad;
    else io.BackendFlags &= ~ImGuiBackendFlags_HasGamepad;
    stick_dir = stick_to_dpad(lx, ly);
    if (stick_dir >= 0) b |= 1ull << stick_dir;
    if (reset) {
        pad_prev = b;
        return;
    }
    for (const auto &k : pad_keys) {
        uint64_t m = 1ull << k.bit;
        if ((b ^ pad_prev) & m) io.AddKeyEvent(k.key, (b & m) != 0);
    }
    pad_prev = b;
}

// ---- ImGui and its Vulkan back end (present path)
static int g_ctx_ok;              // context made
static std::atomic<int> g_failed; // set-up failed for good (the menu stays closed)
static int g_failed_flag() { return g_failed.load(std::memory_order_relaxed); }
static int g_vk_ok;               // back end initialised for g_vk_fmt
static VkFormat g_vk_fmt;
static float g_font_scale;        // the scale of the uploaded font atlas; 0 when none is uploaded
static char g_font_lang[16];      // the menu language whose system font the atlas merged first (menu_text_lang)
static float g_style_scale;       // the scale the style was last sized for
static ImGuiStyle g_base_style;   // the menu's style at 1080 lines
static uint64_t g_last_ns;
static uint64_t g_cost_ns, g_cost_frames;   // CPU time of layout and recording while open, logged per 600 frames

// Sizes are tuned for 1080 lines and follow the window's height. Under 720 lines at 100% display scale they stay at the
// 720 size; that floor grows with the window's DPI, so a small window on a 150% or 200% display (sizes are physical
// pixels) still gets text as large as the display scale asks for.
static float menu_scale(uint32_t h) {
    float least = 720.0f * (float)gfx_window_dpi() / 96.0f;
    return ((float)h >= least ? (float)h : least) / 1080.0f;
}

// The Herencia dark tokens of the usb_monitor panel (globals.css), oklch converted to sRGB. No blur in ImGui:
// the window background is the panel's background nearly opaque over the dimmed game. The light theme of the
// panel has no setting to follow here, so the overlay keeps the mock's dark default.
static void style_init(ImGuiStyle &s) {
    bool light = menu_theme_light();
    bool herencia = menu_style_herencia();
    if (light) ImGui::StyleColorsLight(&s); else ImGui::StyleColorsDark(&s);
    // Phase 1 (Control + Herencia): rounder corners in the Herencia presentation only. The sidebar and
    // NVIDIA presentations keep their previous geometry until their own pass.
    s.WindowRounding = herencia ? 18 : 8;
    s.FrameRounding = herencia ? 10 : 5;
    s.GrabRounding = herencia ? 10 : 5;
    s.TabRounding = herencia ? 10 : 5;
    s.ChildRounding = herencia ? 14 : 6;
    s.WindowPadding = ImVec2(32, 26); s.FramePadding = ImVec2(16, 10); s.ItemSpacing = ImVec2(16, 14);
    s.WindowBorderSize = 1; s.ChildBorderSize = herencia ? 0 : 1; s.FrameBorderSize = herencia ? 0 : 1;
    s.ScrollbarSize = 14;
    ImVec4 *c = s.Colors;
    // Both themes are the usb_monitor panel tokens (globals.css, oklch to sRGB; ui/menu_theme.h carries
    // the hand-drawn side of both).
    ImVec4 bg = herencia ? (light ? ImVec4(0.941f, 0.953f, 0.965f, 0.98f) : ImVec4(0.055f, 0.043f, 0.027f, 0.97f))
                         : light ? ImVec4(0.941f, 0.953f, 0.965f, 0.98f) : ImVec4(0.029f, 0.042f, 0.069f, 0.97f);
    ImVec4 card = herencia ? (light ? ImVec4(0.984f, 0.992f, 0.996f, 1) : ImVec4(0.086f, 0.071f, 0.055f, 1))
                           : light ? ImVec4(0.984f, 0.992f, 0.996f, 1) : ImVec4(0.053f, 0.072f, 0.103f, 1);
    ImVec4 surface2 = herencia ? (light ? ImVec4(0.914f, 0.933f, 0.953f, 1) : ImVec4(0.149f, 0.129f, 0.106f, 1))
                               : light ? ImVec4(0.914f, 0.929f, 0.949f, 1) : ImVec4(0.085f, 0.101f, 0.130f, 1);
    ImVec4 surface3 = herencia ? (light ? ImVec4(0.847f, 0.871f, 0.902f, 1) : ImVec4(0.200f, 0.176f, 0.141f, 1))
                               : light ? ImVec4(0.859f, 0.878f, 0.906f, 1) : ImVec4(0.119f, 0.136f, 0.167f, 1);
    ImVec4 primary = herencia ? (light ? ImVec4(0.145f, 0.149f, 0.161f, 1) : ImVec4(0.788f, 0.643f, 0.290f, 1))
                              : light ? ImVec4(0.145f, 0.149f, 0.161f, 1) : ImVec4(0.52f, 0.64f, 0.818f, 1);
    ImVec4 steel = herencia ? (light ? ImVec4(0.737f, 0.573f, 0.247f, 1) : ImVec4(0.773f, 0.627f, 0.314f, 1))
                            : light ? ImVec4(0.361f, 0.416f, 0.482f, 1) : ImVec4(0.608f, 0.678f, 0.753f, 1);
    ImVec4 fg = light ? ImVec4(0.071f, 0.090f, 0.129f, 1) : ImVec4(0.859f, 0.879f, 0.903f, 1);
    ImVec4 muted = light ? ImVec4(0.322f, 0.349f, 0.384f, 1) : ImVec4(0.536f, 0.564f, 0.60f, 1);
    ImVec4 border = light ? ImVec4(0.812f, 0.831f, 0.855f, 1) : ImVec4(0.143f, 0.17f, 0.207f, 1);
    c[ImGuiCol_WindowBg] = bg;
    c[ImGuiCol_ChildBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_PopupBg] = card;
    c[ImGuiCol_Border] = border;
    c[ImGuiCol_Text] = fg;
    c[ImGuiCol_TextDisabled] = muted;
    c[ImGuiCol_Button] = surface2;
    c[ImGuiCol_ButtonHovered] = surface3;
    c[ImGuiCol_ButtonActive] = primary;
    c[ImGuiCol_FrameBg] = card;
    c[ImGuiCol_FrameBgHovered] = surface2;
    c[ImGuiCol_FrameBgActive] = surface3;
    c[ImGuiCol_CheckMark] = primary;
    c[ImGuiCol_SliderGrab] = steel;
    c[ImGuiCol_SliderGrabActive] = primary;
    c[ImGuiCol_Header] = surface2;
    c[ImGuiCol_HeaderHovered] = surface3;
    c[ImGuiCol_HeaderActive] = surface3;
    c[ImGuiCol_Tab] = card;
    c[ImGuiCol_TabHovered] = surface3;
    c[ImGuiCol_TabSelected] = surface2;
    c[ImGuiCol_TabSelectedOverline] = steel;
    c[ImGuiCol_NavCursor] = steel;
    c[ImGuiCol_Separator] = border;
    c[ImGuiCol_ScrollbarBg] = ImVec4(0, 0, 0, 0);
    c[ImGuiCol_ScrollbarGrab] = surface3;
    c[ImGuiCol_ScrollbarGrabHovered] = steel;
    c[ImGuiCol_ScrollbarGrabActive] = primary;
}

static void make_context(void) {
    ImGui::CreateContext();
    ImGuiIO &io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    io.BackendPlatformName = "totk_menu";
    style_init(g_base_style);
    ImGui::GetStyle() = g_base_style;
    g_ctx_ok = 1;
}

static void vk_down(void) {
    if (!g_vk_ok) return;
    ImGui_ImplVulkan_Shutdown();
    g_vk_ok = 0;
    g_font_scale = 0;
}

static int vk_up(const MenuTarget *t) {
    if (g_vk_ok && g_vk_fmt == t->format) return 1;
    if (g_vk_ok) {   // the swapchain changed format: pipelines for the new one
        vk_queue_lock();
        vkQueueWaitIdle(t->queue);
        vk_queue_unlock();
        vk_down();
    }
    ImGui_ImplVulkan_InitInfo ii = {};
    ii.ApiVersion = VK_API_VERSION_1_3;
    ii.Instance = t->instance;
    ii.PhysicalDevice = t->phys;
    ii.Device = t->device;
    ii.QueueFamily = t->queue_family;
    ii.Queue = t->queue;
    ii.DescriptorPoolSize = 16;
    ii.MinImageCount = 2;
    ii.ImageCount = 4;   // vertex buffers rotate per recorded frame: more than gfx_present.c's 2 frames in flight
    ii.MSAASamples = VK_SAMPLE_COUNT_1_BIT;
    ii.UseDynamicRendering = true;
    g_vk_fmt = t->format;
    ii.PipelineRenderingCreateInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    ii.PipelineRenderingCreateInfo.colorAttachmentCount = 1;
    ii.PipelineRenderingCreateInfo.pColorAttachmentFormats = &g_vk_fmt;
    if (!ImGui_ImplVulkan_Init(&ii)) return 0;
    g_vk_ok = 1;
    return 1;
}

// Roboto Medium (Latin with Latin Extended-A for the French oe and the Vietnamese letters Latin-1 lacks:
// 0x0100-0x01B0, the combining marks 0x0300-0x0323 and 0x1EA0-0x1EF9; Cyrillic, dashes and quotes) at 26 px per
// 1080 lines, with the glyphs of the Japanese, Korean and Chinese language names merged in from a system font when
// there is one (each language is named in its own script). A catalog row also holds menu text (Japanese, Korean,
// Simplified Chinese), so every string of the row goes into the builder: the merged font must cover the whole menu
// of that language, not only its name. Made again when the window height changes; the old texture goes after the
// queue is idle (CreateFontsTexture).
static const ImWchar kRanges[] = {0x0020, 0x01B0, 0x0300, 0x0323, 0x0400, 0x052F, 0x1EA0, 0x1EF9, 0x2010, 0x2027, 0};
static const struct { const char *lang; UiTextId name; } kCjk[] = {
    {"ja", UI_MENU_LANGNAME_JA}, {"ko", UI_MENU_LANGNAME_KO}, {"zh-Hans", UI_MENU_LANGNAME_ZH_HANS},
    {"zh-Hant", UI_MENU_LANGNAME_ZH_HANT},
};

static uint32_t be32(const uint8_t *p) { return (uint32_t)p[0] << 24 | (uint32_t)p[1] << 16 | (uint32_t)p[2] << 8 | p[3]; }

// 1 when Dear ImGui can take this font file: more than the 100 bytes AddFontFromMemoryTTF asserts on, every table of its
// directory inside the file (stb_truetype reads tables without bounds checks, so a cut-off file faults when the glyphs
// are made), and stb_truetype parses it. ImGui asserts on a font it cannot parse, and an assert ends the process with
// 0xc0000409 and no line in the log.
static int font_usable(const uint8_t *d, uint64_t n) {
    if (!d || n <= 100 || n > INT_MAX) return 0;
    int off = stbtt_GetFontOffsetForIndex(d, 0);
    if (off < 0 || (uint64_t)off + 12 > n) return 0;
    uint32_t tables = (uint32_t)d[off + 4] << 8 | d[off + 5];
    if ((uint64_t)off + 12 + 16ull * tables > n) return 0;
    for (uint32_t i = 0; i < tables; i++) {
        const uint8_t *r = d + off + 12 + 16 * i;
        if ((uint64_t)be32(r + 8) + be32(r + 12) > n) return 0;
    }
    stbtt_fontinfo fi;
    g_font_bad = 0;
    return stbtt_InitFont(&fi, d, off) && !g_font_bad;
}

extern "C" int menu_font_check(void) {
    uint64_t n = sizeof roboto_ttf;
    uint8_t *bad = (uint8_t *)malloc(n);
    if (!bad) return 0;
    memcpy(bad, roboto_ttf, n);
    uint32_t tables = (uint32_t)bad[4] << 8 | bad[5];
    for (uint32_t i = 0; i < tables; i++)
        if (!memcmp(bad + 12 + 16 * i, "cmap", 4)) memset(bad + 12 + 16 * i, 0, 4);   // no character map
    int ok = font_usable(roboto_ttf, n) && !font_usable(roboto_ttf, 4096) && !font_usable(roboto_ttf, 100) &&
             !font_usable(bad, n);
    memset(bad, 0, 4);             // an unknown font tag
    ok = ok && !font_usable(bad, n);
    free(bad);
    return ok;
}

// The glyphs of every string of a catalog row (ui_text_visit), for the font that draws that language.
static void add_row_glyphs(void *ctx, const char *text) {
    static_cast<ImFontGlyphRangesBuilder *>(ctx)->AddText(text);
}

// The Herencia fonts (ui/fonts_herencia.h) travel as base64 source; decoded once, kept for the process, and
// handed to the atlas like the embedded Roboto. A decode that fails font_usable falls back to Roboto.
static ImFont *g_font_title, *g_font_mono;
ImFont *menu_font_title(void) { return g_font_title; }
ImFont *menu_font_mono(void) { return g_font_mono; }

static const uint8_t *font_decode(const char *b64, uint64_t *size) {
    static const signed char tab[256] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-1,-1,-1,
        -1,0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1};
    size_t n = strlen(b64);
    uint8_t *out = (uint8_t *)malloc(n * 3 / 4 + 3);
    if (!out) return NULL;
    uint64_t o = 0;
    int acc = 0, bits = 0;
    for (size_t i = 0; i < n && b64[i] != '='; i++) {
        int v = tab[(unsigned char)b64[i]];
        if (v < 0) { free(out); return NULL; }
        acc = acc << 6 | v;
        bits += 6;
        if (bits >= 8) { bits -= 8; out[o++] = (uint8_t)(acc >> bits); }
    }
    if (!font_usable(out, o)) { free(out); return NULL; }
    *size = o;
    return out;
}

static int fonts_up(float scale) {
    enum { N = sizeof kCjk / sizeof *kCjk };
    ImFontAtlas *fa = ImGui::GetIO().Fonts;
    fa->Clear();
    // A whole pixel size. stb_truetype lays a glyph out at the size it is handed, and 26 * (1440 / 1080) = 34.67 puts
    // every horizontal stem on a 0.67 pixel edge, which draws as a thin, washed-out line: on a 1440-line window with a
    // 125% display (the usual 2K desktop) the whole menu reads light and fuzzy. Rounded, the stems keep their weight
    // and every row gets the same line height. Oversampling stays on automatic (2 across under 36 px, 1 above), as it
    // was.
    const float px = floorf(26.0f * scale + 0.5f);
    ImFontConfig fc;
    fc.FontDataOwnedByAtlas = false;
    // Inter Medium is the menu text now; Roboto stays embedded as the fallback if the decode ever fails. The
    // title and mono fonts join after the CJK merge below, so the merge lands in Inter and in nothing else.
    static const uint8_t *inter, *playfair, *mono;
    static uint64_t inter_n, playfair_n, mono_n;
    if (!inter) inter = font_decode(kFontInterB64, &inter_n);
    if (!playfair) playfair = font_decode(kFontPlayfairB64, &playfair_n);
    if (!mono) mono = font_decode(kFontJetBrainsMonoB64, &mono_n);
    if (inter) fa->AddFontFromMemoryTTF((void *)inter, (int)inter_n, px, &fc, kRanges);
    else fa->AddFontFromMemoryTTF((void *)roboto_ttf, (int)sizeof roboto_ttf, px, &fc, kRanges);
    g_font_title = g_font_mono = NULL;
    uint8_t *data[N] = {};
    ImVector<ImWchar> ranges[N];
    // The menu's own language first: Dear ImGui keeps the glyph that reached the atlas first ("Don't overwrite existing
    // glyphs", imgui_draw.cpp). Japanese merged first drew every code point the Japanese and the Simplified Chinese
    // fonts share (直, 者, 每, 骨 ...) in its Japanese shape in a Simplified Chinese menu.
    const char *lang = menu_text_lang();
    int order[N];
    int n = 0;
    for (int i = 0; i < N; i++)
        if (!strcmp(kCjk[i].lang, lang)) order[n++] = i;
    for (int i = 0; i < N; i++)
        if (strcmp(kCjk[i].lang, lang)) order[n++] = i;
    int merged = 0;
    for (int pos = 0; pos < N; pos++) {
        const int i = order[pos];
        char path[512];
        uint64_t size = 0;
        if (!plat_font_path(kCjk[i].lang, path, sizeof path) || !(data[i] = plat_file_read(path, &size))) continue;
        if (!font_usable(data[i], size)) {
            rt_log("menu: system font %s left out: the font parser cannot read it (%llu bytes)", path,
                   (unsigned long long)size);
            free(data[i]);
            data[i] = NULL;
            continue;
        }
        merged++;
        ImFontGlyphRangesBuilder b;
        b.AddText(ui_text_in("en", kCjk[i].name));
        ui_text_visit(kCjk[i].lang, add_row_glyphs, &b);
        // Text the menu shows that no catalog row holds: a mod's cheat names and its folder name,
        // both read from disk at runtime. Their glyphs would otherwise fall back to the missing-glyph box.
        for (int k = 0; k < cheats_count(); k++)
            if (const CheatInfo *ci = cheats_info(k); ci && ci->name) b.AddText(ci->name);
        for (int k = 0; k < mods_count(); k++)
            if (const ModInfo *mi = mods_at(k); mi) b.AddText(mi->name);
        // Add amiibo filenames so they display correctly in the menu
        amiibo_collect_filenames(add_row_glyphs, &b);
        
        b.BuildRanges(&ranges[i]);
        ImFontConfig mc;
        mc.MergeMode = true;
        mc.FontDataOwnedByAtlas = false;
        fa->AddFontFromMemoryTTF(data[i], (int)size, px, &mc, ranges[i].Data);
    }
    static const ImWchar kRangesLatin[] = {0x0020, 0x01B0, 0x2010, 0x2027, 0};   // the subsets' coverage
    if (playfair)   // titles, a step larger than the text
        g_font_title = fa->AddFontFromMemoryTTF((void *)playfair, (int)playfair_n, floorf(px * 1.35f + 0.5f), &fc,
                                                kRangesLatin);
    if (mono)   // values and counters, a step smaller
        g_font_mono = fa->AddFontFromMemoryTTF((void *)mono, (int)mono_n, floorf(px * 0.92f + 0.5f), &fc,
                                               kRangesLatin);
    vk_queue_lock();   // the upload submits on the queue and waits for it
    int ok = ImGui_ImplVulkan_CreateFontsTexture();
    vk_queue_unlock();
    const int tex_w = fa->TexWidth, tex_h = fa->TexHeight;
    fa->ClearInputData();   // the glyphs are in the texture: the font files and the pixels are not needed again
    fa->ClearTexData();
    for (uint8_t *d : data) free(d);
    rt_log("menu: font atlas at %.1f px (26 x %.3f), texture %dx%d, menu language %s first, language names from %d of "
           "%d system fonts", px, scale, tex_w, tex_h, lang, merged, (int)N);
    g_font_scale = ok ? scale : 0;
    snprintf(g_font_lang, sizeof g_font_lang, "%s", lang);   // a catalog code, "zh-Hans" the longest
    return ok;
}

extern "C" void menu_vk_release(void) {
    if (g_ctx_ok) vk_down();
}

// ---- test hooks
// TOTK_MENU_TEST=<frame>[:<frames per page>]: at that presented frame the menu opens on its first tab; each tab stays
// <frames per page> frames (default 30) and its last frame's swapchain image goes to TOTK_MENU_TEST_DIR (default: the
// working directory) as menu-test-<frame>-<page>.png; after the last tab the menu closes.
// TOTK_MENU_TEST_SET=<frame>:<key>=<value>[,<key>=<value>...][;<frame>:...]: cfg_set of each key (TOTK_ prefix
// optional) at that presented frame; changes live settings with no input, menu open or not. totk.ini is written only by
// the pseudo-key SAVE=1 (cfg_save, as a row change does; a failed write shows the menu's save note).
enum { TAB_SCREEN, TAB_GRAPHICS, TAB_GAME, TAB_SOUND, TAB_CONTROLS, TAB_AMIIBO, TAB_MENU, TAB_ADVANCED, TAB_MODS, TAB_CHEATS, TAB_COUNT };
enum { TEST_PAGE_FRAMES = 30, TEST_SETS = 16 };
struct TestSet { uint64_t frame; char key[64], value[64]; };
static struct {
    int parsed;
    uint64_t at;          // TOTK_MENU_TEST frame; 0 none
    uint64_t per_page;
    uint64_t opened;      // the frame the hook opened the menu; 0 not yet
    int page;             // the tab being shot; -1 none
    TestSet sets[TEST_SETS];
    int n_sets, next_set; // TOTK_MENU_TEST_SET, in frame order
} g_test = {0, 0, 0, 0, -1, {}, 0, 0};

static void test_parse(void) {
    g_test.parsed = 1;
    if (const char *e = cfg_get("TOTK_MENU_TEST")) {
        long long at = atoll(e), per = 0;
        if (const char *c = strchr(e, ':')) per = atoll(c + 1);
        g_test.at = at > 0 ? (uint64_t)at : 0;
        g_test.per_page = per > 0 ? (uint64_t)per : TEST_PAGE_FRAMES;
    }
    const char *s = cfg_get("TOTK_MENU_TEST_SET");
    while (s && *s) {   // groups "<frame>:<key>=<value>,..." separated by ';'
        char *end;
        unsigned long long f = strtoull(s, &end, 10);
        if (*end != ':') break;
        s = end + 1;
        while (*s && *s != ';' && g_test.n_sets < TEST_SETS) {
            size_t n = strcspn(s, ",;");
            const char *eq = (const char *)memchr(s, '=', n);
            if (eq) {
                TestSet &t = g_test.sets[g_test.n_sets++];
                t.frame = f;
                int kn = (int)(eq - s), vn = (int)(s + n - eq - 1);
                snprintf(t.key, sizeof t.key, "%s%.*s", strncmp(s, "TOTK_", 5) ? "TOTK_" : "", kn, s);
                snprintf(t.value, sizeof t.value, "%.*s", vn, eq + 1);
            }
            s += n;
            if (*s == ',') s++;
        }
        while (*s && *s != ';') s++;
        if (*s == ';') s++;
    }
    if (g_test.at || g_test.n_sets)
        rt_log("menu: test hook: open at frame %llu, %llu frames per page, %d settings changes",
               (unsigned long long)g_test.at, (unsigned long long)g_test.per_page, g_test.n_sets);
}

static void test_apply_sets(uint64_t frame) {
    for (; g_test.next_set < g_test.n_sets && g_test.sets[g_test.next_set].frame <= frame; g_test.next_set++) {
        const TestSet &t = g_test.sets[g_test.next_set];
        rt_log("menu: test hook: frame %llu: %s=%s", (unsigned long long)frame, t.key, t.value);
        if (!strcmp(t.key, "TOTK_SAVE")) rt_log("menu: test hook: cfg_save %s", cfg_save() ? "wrote" : "failed");
        else cfg_set(t.key, t.value);
    }
}

// ---- the lists the Screen and Game tabs build
enum { MAX_GPUS = 8 };
static char g_gpu_names[MAX_GPUS][VK_MAX_PHYSICAL_DEVICE_NAME_SIZE];
static int g_gpu_n = -1;   // -1: not listed yet

// The Vulkan devices in vkEnumeratePhysicalDevices order, which TOTK_GPU_INDEX counts in (vk_device.c pick_device).
static void list_gpus(VkInstance inst) {
    if (g_gpu_n >= 0) return;
    VkPhysicalDevice pd[MAX_GPUS];
    uint32_t n = MAX_GPUS;
    if (vkEnumeratePhysicalDevices(inst, &n, pd) < 0) n = 0;   // VK_INCOMPLETE keeps the first MAX_GPUS
    for (uint32_t i = 0; i < n; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(pd[i], &p);
        snprintf(g_gpu_names[i], sizeof g_gpu_names[i], "%s", p.deviceName);
    }
    g_gpu_n = (int)n;
}

// Window sizes: the common 16:9 sizes that fit the monitor, the 1920x1080 default and the current size.
static const int kSizes[][2] = {{1280, 720}, {1366, 768}, {1600, 900}, {1920, 1080}, {2560, 1440}, {3200, 1800},
                                {3840, 2160}};
enum { MAX_SIZES = sizeof kSizes / sizeof *kSizes + 1 };

static void row_window_size(void) {
    int sz[MAX_SIZES][2], n = 0, mw = 0, mh = 0, cw = 0, ch = 0;
    int have = gfx_window_monitor_size(&mw, &mh);
    int cur_ok = sscanf(cfg_value("TOTK_WINDOW_SIZE"), "%dx%d", &cw, &ch) == 2;
    bool listed = false;
    for (size_t i = 0; i < sizeof kSizes / sizeof *kSizes; i++) {
        int w = kSizes[i][0], h = kSizes[i][1];
        bool cur = cur_ok && w == cw && h == ch;
        if (have && (w > mw || h > mh) && !cur && !(w == 1920 && h == 1080)) continue;
        listed |= cur;
        sz[n][0] = w, sz[n][1] = h, n++;
    }
    if (cur_ok && !listed) {   // the current size where its area puts it
        int at = n;
        while (at > 0 && (long)sz[at - 1][0] * sz[at - 1][1] > (long)cw * ch) at--;
        memmove(sz[at + 1], sz[at], sizeof sz[0] * (n - at));
        sz[at][0] = cw, sz[at][1] = ch, n++;
    }
    char vals[MAX_SIZES][24], shown[MAX_SIZES][32];
    const char *pv[MAX_SIZES], *pn[MAX_SIZES];
    for (int i = 0; i < n; i++) {
        snprintf(vals[i], sizeof vals[i], "%dx%d", sz[i][0], sz[i][1]);
        snprintf(shown[i], sizeof shown[i], "%d × %d", sz[i][0], sz[i][1]);   // U+00D7, the multiplication sign
        pv[i] = vals[i];
        pn[i] = shown[i];
    }
    opt_choice_list("TOTK_WINDOW_SIZE", UI_MENU_WINDOW_SIZE, pv, pn, n, UI_MENU_WINDOW_SIZE_DESC);
}

// ---- the folders the next start needs (romfs.c romfs_folders_missing): a game resolution of another shape needs its
// layout's folder, and Xbox, PlayStation or PC prompts their folder, at that shape too. The setup writes them for the
// displays it saw and the prompts totk.ini had then (installer/steps.py Prepare, PcPrompts, Shapes). When the
// resolution, the HUD width, the prompts or the pad layout ask for one it lacks, the generator starts for the next
// start (romfs_folders_prepare: child processes, the menu does not wait), once per request: a request stays the same
// for SETTLE_NS first, so stepping through the sizes starts none for the ones passed. The notes under the resolution
// and the prompts say so (row_output_res, prompts_note); when it could not start they say that and offer a retry. The
// file checks run only when the request changes, after a settings change (cfg_version).
enum { SETTLE_NS = 1500000000 };
static struct {
    unsigned seen;            // cfg_version of the last look at the settings
    char request[160];        // output_res|hud_width|prompts folder in the settings
    unsigned w, h;
    const char *want;         // input_prompts_folder of the settings (a string literal), NULL for the game's own
    int missing;              // ROMFS_NEED_* for request
    uint64_t at;              // plat_now_ns from which request starts; 0 none waiting
    char asked[160];          // the request started last
    int started;              // for asked: 1 running, -1 failed to start
} g_folders = {~0u, "", 0, 0, nullptr, 0, 0, "", 0};

static void folders_start(void) {
    g_folders.at = 0;
    snprintf(g_folders.asked, sizeof g_folders.asked, "%s", g_folders.request);
    g_folders.started = romfs_folders_prepare(g_folders.w, g_folders.h, g_folders.want) ? 1 : -1;
}

// On every frame the menu lays out (now: start a waiting request at once, as the menu closes). 1 while a request
// waits.
static int folders_tick(bool now) {
    unsigned v = cfg_version();
    if (v != g_folders.seen) {
        g_folders.seen = v;
        const char *layout = cfg_value("TOTK_PAD_LAYOUT");
        const char *want = input_prompts_folder(input_prompts_pick(cfg_get("TOTK_PROMPTS"), layout), layout);
        // Without an output_res the display's shape: the default falls back to 1920x1080 while that shape lacks the
        // prompts' folder, and the folders made for it bring the shape back at the next start (cfg_screen_size).
        unsigned s[2] = {0, 0};
        if (!cfg_screen_size(s) && sscanf(cfg_value("TOTK_OUTPUT_RES"), "%ux%u", &s[0], &s[1]) != 2) s[0] = s[1] = 0;
        char request[sizeof g_folders.request];
        snprintf(request, sizeof request, "%ux%u|%s|%s", s[0], s[1], cfg_value("TOTK_HUD_WIDTH"), want ? want : "");
        if (strcmp(request, g_folders.request)) {
            snprintf(g_folders.request, sizeof g_folders.request, "%s", request);
            unsigned w = s[0], h = s[1];
            g_folders.w = w, g_folders.h = h, g_folders.want = want;
            g_folders.missing = w && h ? romfs_folders_missing(w, h, want) : 0;
            g_folders.at = g_folders.missing && strcmp(request, g_folders.asked) && romfs_folders_can_prepare()
                               ? plat_now_ns() + SETTLE_NS : 0;
        }
    }
    if (!g_folders.at || (!now && plat_now_ns() < g_folders.at)) return g_folders.at != 0;
    folders_start();
    return 0;
}

// What happens to the folders of the request in the settings that need (a mask of ROMFS_NEED_*): 0 none missing or
// no tools to make them, 1 being made (or about to start), -1 the generator did not start.
static int folders_state(int need) {
    if (!(g_folders.missing & need)) return 0;
    if (g_folders.at) return 1;
    return g_folders.started && !strcmp(g_folders.asked, g_folders.request) ? g_folders.started : 0;
}

// The retry under a row whose folders did not start.
static void folders_retry(const char *id, int need) {
    if (folders_state(need) < 0 && opt_button(id, UI_MENU_PREPARE_RETRY, UI_MENU_PREPARE_RETRY_DESC)) folders_start();
}

// The game resolution (resolution.c): 16:9 sizes from its smallest, 1280x720 (for weak GPUs), up, the common 21:9 and
// 32:9 monitor sizes (7680x2160: the 57-inch dual-4K ones), the 16:10 screens of the Steam Deck, handhelds and laptops, the 3:2 screens of laptops and
// tablets (Surface, Framework), the 4:3 screens of CRT monitors and iPads and the 19.5:9 and 20:9 screens of phones a
// game is streamed to (the camera and the HUD follow another shape, resolution.c res_init; the installer lays the HUD
// out for each, cfg.h CFG_SHAPED_SIZES), and the current value when it is another size: any shape from 4:3
// to 32:9 gets a layout of its own (cfg.c cfg_shape_size).
static void row_output_res(void) {
#define SHAPED_VAL(w, h) #w "x" #h,
    static const char *const vals[] = {"1280x720", "1600x900", "1920x1080", "2560x1440", "3200x1800", "3840x2160",
                                       CFG_SHAPED_SIZES(SHAPED_VAL)};   // cfg.h: the one shapes table
#undef SHAPED_VAL
    enum { N = sizeof vals / sizeof *vals };
    char shown[N][32];
    const char *names[N];
    for (int i = 0; i < N; i++) {
        int w = 0, h = 0;
        sscanf(vals[i], "%dx%d", &w, &h);
        snprintf(shown[i], sizeof shown[i], "%d × %d", w, h);   // U+00D7, the multiplication sign
        names[i] = shown[i];
    }
    // A size of another shape needs that shape's folders (romfs.c overlay_init): the layout, and with Xbox,
    // PlayStation or PC prompts the prompts' one too. Without them the game draws 16:9 with bars or keeps the Switch
    // prompts; folders_tick starts their generator, and the row says they are being made, or that the setup's tools
    // are missing or did not start.
    const int need = ROMFS_NEED_LAYOUT | ROMFS_NEED_SHAPED_PROMPTS;
    int state = folders_state(need);
    const char *note = !(g_folders.missing & need) ? nullptr
                       : state > 0                 ? menu_text(UI_MENU_OUTPUT_RES_PREPARING)
                       : state < 0                 ? menu_text(UI_MENU_SHAPE_PREPARE_FAILED)
                                                   : menu_text(UI_MENU_OUTPUT_RES_NO_LAYOUT);
    opt_choice_list("TOTK_OUTPUT_RES", UI_MENU_OUTPUT_RES, vals, names, N, UI_MENU_OUTPUT_RES_DESC, -1, note);
    folders_retry("##shape_prepare", need);
}

// Offer only caps narrower than the canonical layout, using the same tolerance as romfs.c hud_suffix and Shapes.
// This also keeps a selected 21:9 cap visible after changing to a slightly wider-than-21:9 game resolution.
static void row_hud_width(void) {
    unsigned w = 0, h = 0, shape[2];
    if (sscanf(cfg_value("TOTK_OUTPUT_RES"), "%ux%u", &w, &h) != 2 || !h) return;
    shape[0] = w, shape[1] = h;
    cfg_shape_size(w, h, shape);
    double aspect = (double)shape[0] / shape[1];
    if (16.0 / 9 >= aspect * 0.99) return;
    const char *vals[3] = {"full", "21:9", "16:9"}, *names[3] = {menu_text(UI_MENU_HUD_WIDTH_FULL), "21:9", "16:9"};
    int n = 21.0 / 9 < aspect * 0.99 ? 3 : 2;
    if (n == 2) vals[1] = vals[2], names[1] = names[2];
    opt_choice_list("TOTK_HUD_WIDTH", UI_MENU_HUD_WIDTH, vals, names, n, UI_MENU_HUD_WIDTH_DESC);
}

// The 3D scene upscaler (vk_dlaa.c): off, NVIDIA DLSS, AMD FSR 3.1 or AMD FSR 4. An engine that cannot run here is
// left out of the steps, and the note under the value says why; a totk.ini that names it anyway shows it, with the
// same note. FSR 4 is Windows only (AMD ships no Linux libraries): elsewhere it is left out without a note.
// Returns the value the settings name ("off", "dlss", "fsr3", "fsr4"; without scene_upscaler, dlaa = 1 is "dlss").
static const char *row_scene_upscaler(void) {
    enum { N = 4 };
    static const char *const all[N] = {"off", "dlss", "fsr3", "fsr4"};
    static const int engines[N] = {UPSCALER_OFF, UPSCALER_DLSS, UPSCALER_FSR3, UPSCALER_FSR4};
    static const UiTextId ids[N] = {UI_MENU_SCENE_UPSCALER_OFF, UI_MENU_SCENE_UPSCALER_DLSS, UI_MENU_SCENE_UPSCALER_FSR3,
                                    UI_MENU_SCENE_UPSCALER_FSR4};
    const char *now = cfg_scene_upscaler();
    const char *vals[N], *names[N];
    static char note[256];
    note[0] = 0;
    int n = 0, cur = -1;
    for (int i = 0; i < N; i++) {
        int why = vk_upscaler_missing(engines[i]);
        if (why && (why != UPSCALER_MISSING_OS || !strcmp(now, all[i]))) {
            UiTextId t = engines[i] == UPSCALER_FSR4
                             ? (why == UPSCALER_MISSING_DLL  ? UI_MENU_SCENE_UPSCALER_NO_FSR4_DLL
                                : why == UPSCALER_MISSING_OS ? UI_MENU_SCENE_UPSCALER_NO_FSR4_OS
                                                             : UI_MENU_SCENE_UPSCALER_NO_FSR4_GPU)
                         : why == UPSCALER_MISSING_DLL ? UI_MENU_SCENE_UPSCALER_NO_DLSS_DLL
                                                       : UI_MENU_SCENE_UPSCALER_NO_DLSS_GPU;
            size_t k = strlen(note);
            snprintf(note + k, sizeof note - k, "%s%s", k ? "; " : "", menu_text(t));
        }
        if (why && strcmp(now, all[i])) continue;
        if (!strcmp(now, all[i])) cur = n;
        vals[n] = all[i], names[n] = menu_text(ids[i]), n++;
    }
    opt_choice_list("TOTK_SCENE_UPSCALER", UI_MENU_SCENE_UPSCALER, vals, names, n, UI_MENU_SCENE_UPSCALER_DESC, cur,
                    note[0] ? note : nullptr);
    return cfg_scene_upscaler();
}

static void row_render_scale(void) {
    static const char *const vals[] = {"game", "50", "67", "75", "100", "125", "150", "200"};
    enum { N = sizeof vals / sizeof *vals };
    char shown[N][32];
    const char *names[N];
    names[0] = menu_text(UI_MENU_RENDER_SCALE_GAME);
    for (int i = 1; i < N; i++) {
        snprintf(shown[i], sizeof shown[i], "%s %%", vals[i]);
        names[i] = shown[i];
    }
    opt_choice_list("TOTK_RENDER_SCALE", UI_MENU_RENDER_SCALE, vals, names, N, UI_MENU_RENDER_SCALE_DESC);
}

// The effective sun cascade size is shadow_res x shadow_scale: past 2048 the rows below carry the product and the
// recommended budget as their note (and after the description, option_rows.cpp). A recommendation only: the values
// are never capped or changed here, and the same warning goes to the log at start (vk_texture.c shadow_scale).
// The note is numbers, so it needs no catalog entry of its own.
static const char *shadow_budget_note(void) {
    int res = atoi(cfg_value("TOTK_SHADOW_RES"));
    int scale = cfg_int("TOTK_SHADOW_SCALE");
    scale = scale < 1 ? 1 : scale > 4 ? 4 : scale;
    if (res <= 0 || res * scale <= 2048) return nullptr;
    static char note[64];
    snprintf(note, sizeof note, "%d x %d = %d > 2048: 1024 x 2", res, scale, res * scale);
    return note;
}

static void row_shadow_res(void) {
    static const char *const vals[] = {"game", "256", "512", "768", "1024", "1536", "2048"};
    enum { N = sizeof vals / sizeof *vals };
    const char *names[N];
    names[0] = menu_text(UI_MENU_SHADOW_RES_GAME);
    for (int i = 1; i < N; i++) names[i] = vals[i];
    opt_choice_list("TOTK_SHADOW_RES", UI_MENU_SHADOW_RES, vals, names, N, UI_MENU_SHADOW_RES_DESC, -1,
                    shadow_budget_note());
}

static void row_shadow_scale(void) {
    static const char *const vals[] = {"1", "2", "3", "4"};
    static const char *const names[] = {"960 (1x)", "1920 (2x)", "2880 (3x)", "3840 (4x)"};
    opt_choice_list("TOTK_SHADOW_SCALE", UI_MENU_SHADOW_SCALE, vals, names, 4, UI_MENU_SHADOW_SCALE_DESC, -1,
                    shadow_budget_note());
}

static void row_shadow_range(void) {
    // 250 is a row step too, so that range shows as metres like the rest instead of as a bare percent no
    // step lands on.
    static const char *const vals[] = {"100", "150", "200", "250", "300"};
    static const char *const names[] = {"160 m (1x)", "240 m (1.5x)", "320 m (2x)", "400 m (2.5x)", "480 m (3x)"};
    opt_choice_list("TOTK_SHADOW_RANGE", UI_MENU_SHADOW_RANGE, vals, names, 5, UI_MENU_SHADOW_RANGE_DESC);
}

static void row_grass_range(void) {
    // 240 % is the recommended point at 16:9: blades ask x1.55 (sqrt(2.4)), which is exactly the reach
    // the game's LOD clamp allows (view factor about 0.381 over its 0.2454 floor), so the map's area --
    // textures and heap -- is 36 % of the 400 % setting's for the same blade reach. Past it the extra
    // area buys map detail and the far ring, not blades (runtime/resolution.c logs the same warning).
    static const char *const vals[] = {"50", "100", "150", "200", "240", "300", "400"};
    static const char *const names[] = {"31 m (0.5x)",  "62 m (1x)",   "94 m (1.5x)", "125 m (2x)",
                                        "150 m (2.4x)", "188 m (3x)",  "250 m (4x)"};
    opt_choice_list("TOTK_GRASS_RANGE", UI_MENU_GRASS_RANGE, vals, names, 7, UI_MENU_GRASS_RANGE_DESC);
}

static void row_draw_distance(void) {
    static const char *const vals[] = {"off", "subtle", "balanced", "extended", "double"};
    const char *names[5] = {menu_text(UI_MENU_OFF), menu_text(UI_MENU_DRAW_DISTANCE_SUBTLE),
                            menu_text(UI_MENU_DRAW_DISTANCE_BALANCED), menu_text(UI_MENU_DRAW_DISTANCE_EXTENDED),
                            menu_text(UI_MENU_DRAW_DISTANCE_DOUBLE)};
    opt_choice_list("TOTK_DRAW_DISTANCE", UI_MENU_DRAW_DISTANCE, vals, names, 5, UI_MENU_DRAW_DISTANCE_DESC);
}

static void row_gpu(void) {
    const char *vals[MAX_GPUS + 1], *names[MAX_GPUS + 1];
    char idx[MAX_GPUS][4];
    vals[0] = "";
    names[0] = menu_text(UI_MENU_GPU_AUTO);
    for (int i = 0; i < g_gpu_n; i++) {
        snprintf(idx[i], sizeof idx[i], "%d", i);
        vals[i + 1] = idx[i];
        names[i + 1] = g_gpu_names[i];
    }
    opt_choice_list("TOTK_GPU_INDEX", UI_MENU_GPU, vals, names, g_gpu_n + 1, UI_MENU_GPU_DESC);
}

// The game language: one entry per Mals language file the running game build ships (ui_text_game_langs), each under
// its own name. A code that names no entry exactly (older "en", "fr-CA" on a build without it) selects the first entry
// of the same catalog language.
static void row_game_lang(void) {
    UiGameLang langs[16];
    int n = ui_text_game_langs(rt_game_version, langs, 16);
    const char *vals[17], *names[17];
    vals[0] = "";
    names[0] = menu_text(UI_MENU_GAME_LANG_AUTO);
    const char *now = cfg_value("TOTK_LANG");
    int cur = *now ? -1 : 0;
    for (int i = 1; i <= n; i++) {
        vals[i] = langs[i - 1].code;
        names[i] = menu_text(langs[i - 1].name);
        if (*now && !strcmp(now, vals[i])) cur = i;
    }
    for (int i = 1; i <= n && *now && cur < 0; i++)
        if (!strcmp(ui_text_lang(now), ui_text_lang(vals[i]))) cur = i;
    opt_choice_list("TOTK_LANG", UI_MENU_GAME_LANG, vals, names, n + 1, UI_MENU_GAME_LANG_DESC, cur);
}

// The frame limit (frame_rate.c): unset, the older fps60 = 0 still means 30. The monitor choice shows the rate it gives.
static void row_fps_limit() {
    // 40 and 45: the Steam Deck's screen runs at 40 to 60 Hz (the OLED to 90); 40 divides 40 and 120 Hz evenly
    // 72 divides 144 Hz evenly, 80 divides 240 Hz evenly.
    static const char *const vals[] = {"30", "40", "45", "60", "72", "80", "90", "120", "144", "display"};
    static const UiTextId ids[] = {UI_MENU_FPS_30, UI_MENU_FPS_40, UI_MENU_FPS_45,  UI_MENU_FPS_60,  UI_MENU_FPS_72,
                                   UI_MENU_FPS_80, UI_MENU_FPS_90, UI_MENU_FPS_120, UI_MENU_FPS_144, UI_MENU_FPS_DISPLAY};
    static_assert(sizeof vals / sizeof *vals == sizeof ids / sizeof *ids);
    enum { N = sizeof vals / sizeof *vals };
    const char *names[N];
    for (int i = 0; i < N; i++) names[i] = menu_text(ids[i]);
    static char display[64];
    double hz = gfx_window_refresh_hz();
    if (hz > 0) {
        snprintf(display, sizeof display, menu_text(UI_MENU_FPS_DISPLAY_HZ), hz);
        names[N - 1] = display;
    }
    const char *set = cfg_get("TOTK_FPS_LIMIT"), *old = cfg_get("TOTK_FPS60");
    int cur = (!set || !*set) && old && !strcmp(old, "0") ? 0 : -1;
    opt_choice_list("TOTK_FPS_LIMIT", UI_MENU_FPS_LIMIT, vals, names, N, UI_MENU_FPS_LIMIT_DESC, cur);
}

// The menu's name of a TOTK_VK_PRESENT mode (gfx_window_present_mode); NULL for another.
static const char *present_name(const char *mode) {
    static const struct { const char *mode; UiTextId name; } names[] = {
        {"mailbox", UI_MENU_PRESENT_MAILBOX}, {"fifo", UI_MENU_PRESENT_VSYNC}, {"immediate", UI_MENU_PRESENT_IMMEDIATE},
    };
    for (const auto &n : names)
        if (!strcmp(n.mode, mode)) return menu_text(n.name);
    return nullptr;
}

// "in use: VSync" under the Presentation value when the swapchain got another mode than the setting (a driver without
// mailbox gets fifo); NULL when they agree or before the first swapchain.
static const char *present_note(void) {
    const char *got = gfx_window_present_mode(), *name = present_name(got);
    if (!*got || !strcmp(got, cfg_value("TOTK_VK_PRESENT")) || !name) return nullptr;
    static char note[96];
    snprintf(note, sizeof note, menu_text(UI_MENU_PRESENT_IN_USE), name);
    return note;
}

// ---- the tabs
// Colour adjustment (vk_color.c): a profile writes the four values (STS78721's presets, issue #136); moving one of them
// makes the profile Custom.
static void rows_color(void) {
    static const struct { const char *name, *b, *c, *s, *g; } presets[] = {
        {"default", "0", "100", "100", "1"}, {"vivid", "0", "115", "135", "0.95"}, {"clarity", "2", "110", "115", "1"},
        {"naturalfrio", "0", "100", "100", "1"}, {"natural", "0", "100", "100", "1"},
        {"awakened", "0", "100", "100", "1"}};
    static const UiTextId names[] = {UI_MENU_COLOR_DEFAULT, UI_MENU_COLOR_VIVID, UI_MENU_COLOR_CLARITY,
                                     UI_MENU_COLOR_CUSTOM, UI_MENU_COLOR_NATURALFRIO, UI_MENU_COLOR_NATURAL, UI_MENU_COLOR_AWAKENED};
    opt_group(UI_MENU_COLOR);
    if (opt_choice("TOTK_COLOR_PRESET", UI_MENU_COLOR_PRESET, names, 7, UI_MENU_COLOR_PRESET_DESC)) {
        const char *p = cfg_value("TOTK_COLOR_PRESET");
        for (const auto &e : presets)
            if (!strcmp(p, e.name)) {
                cfg_set("TOTK_COLOR_BRIGHTNESS", e.b), cfg_set("TOTK_COLOR_CONTRAST", e.c);
                cfg_set("TOTK_COLOR_SATURATION", e.s), cfg_set("TOTK_COLOR_GAMMA", e.g);
                cfg_save();
            }
    }
    bool moved = opt_slider("TOTK_COLOR_BRIGHTNESS", UI_MENU_COLOR_BRIGHTNESS, -30, 30, UI_MENU_COLOR_BRIGHTNESS_DESC, 1,
                            "%+.0f %%");
    moved |= opt_slider("TOTK_COLOR_CONTRAST", UI_MENU_COLOR_CONTRAST, 70, 150, UI_MENU_COLOR_CONTRAST_DESC, 5, "%.0f %%");
    moved |= opt_slider("TOTK_COLOR_SATURATION", UI_MENU_COLOR_SATURATION, 50, 200, UI_MENU_COLOR_SATURATION_DESC, 5,
                        "%.0f %%");
    moved |= opt_slider("TOTK_COLOR_GAMMA", UI_MENU_COLOR_GAMMA, 0.8f, 1.2f, UI_MENU_COLOR_GAMMA_DESC, 0.02f, "%.2f");
    if (moved && strcmp(cfg_value("TOTK_COLOR_PRESET"), "custom")) {
        cfg_set("TOTK_COLOR_PRESET", "custom");
        cfg_save();
    }
}


// Screen (output and the monitor, Crimson Desert's "Video" split): window, presentation, the game resolution and
// how the picture reaches the window, capture, frame rate with frame generation and Reflex, and HDR output.
// Graphics (the rendered world) is tab_graphics below. No ini key changed in the split; rows only moved.
static void tab_screen(float scale) {
    opt_begin("##screen", scale);
    {
        // The effective mode (TOTK_WINDOW_MODE, else the legacy TOTK_FULLSCREEN) as the row's current value
        static const char *const vals[] = {"window", "borderless", "exclusive"};
        const char *names[] = {menu_text(UI_MENU_WINDOW_MODE_WINDOW), menu_text(UI_MENU_WINDOW_MODE_BORDERLESS),
                               menu_text(UI_MENU_WINDOW_MODE_EXCLUSIVE)};
        const char *m = cfg_get("TOTK_WINDOW_MODE");
        int cur = m && !strcmp(m, "exclusive") ? 2 : m && !strcmp(m, "borderless") ? 1
                  : m && !strcmp(m, "window") ? 0 : cfg_bool("TOTK_FULLSCREEN") ? 1 : 0;
        if (opt_choice_list("TOTK_WINDOW_MODE", UI_MENU_WINDOW_MODE, vals, names, 3, UI_MENU_WINDOW_MODE_DESC, cur))
            cfg_set("TOTK_FULLSCREEN", strcmp(cfg_value("TOTK_WINDOW_MODE"), "window") ? "1" : "0");
    }
    row_window_size();
    static const UiTextId present[] = {UI_MENU_PRESENT_MAILBOX, UI_MENU_PRESENT_VSYNC, UI_MENU_PRESENT_IMMEDIATE};
    opt_choice("TOTK_VK_PRESENT", UI_MENU_PRESENT, present, 3, UI_MENU_PRESENT_DESC, present_note());
    row_gpu();
    row_output_res();
    row_hud_width();
    static const UiTextId up[] = {UI_MENU_UPSCALER_FSR, UI_MENU_UPSCALER_BILINEAR};
    opt_choice("TOTK_UPSCALER", UI_MENU_UPSCALER, up, 2, UI_MENU_UPSCALER_DESC);
    opt_slider("TOTK_SHARPNESS", UI_MENU_SHARPNESS, 0, 100, UI_MENU_SHARPNESS_DESC, 5, "%.0f %%");
    static const UiTextId aspect[] = {UI_MENU_ASPECT_FIT, UI_MENU_ASPECT_STRETCH};
    opt_choice("TOTK_ASPECT", UI_MENU_ASPECT, aspect, 2, UI_MENU_ASPECT_DESC);
    static const UiTextId movie_aspect[] = {UI_MENU_MOVIE_ASPECT_KEEP, UI_MENU_MOVIE_ASPECT_STRETCH};
    opt_choice("TOTK_MOVIE_ASPECT", UI_MENU_MOVIE_ASPECT, movie_aspect, 2, UI_MENU_MOVIE_ASPECT_DESC);
    opt_toggle("TOTK_SCREENSHOT", UI_MENU_SCREENSHOT, UI_MENU_SCREENSHOT_DESC);
    opt_toggle("TOTK_VIDEO_RECORD", UI_MENU_VIDEO_RECORD, UI_MENU_VIDEO_RECORD_DESC);
    static const char *const rec_res[] = {"480", "540", "720"};
    static const char *const rec_res_names[] = {"480p", "540p", "720p"};
    opt_choice_list("TOTK_VIDEO_RECORD_RES", UI_MENU_VIDEO_RECORD_RES, rec_res, rec_res_names, 3,
                    UI_MENU_VIDEO_RECORD_RES_DESC);
    static const char *const rec_seconds[] = {"5", "10", "20", "30", "60", "120"};
    static const char *const rec_seconds_names[] = {"5 s", "10 s", "20 s", "30 s", "60 s", "120 s"};
    opt_choice_list("TOTK_VIDEO_RECORD_SECONDS", UI_MENU_VIDEO_RECORD_SECONDS, rec_seconds, rec_seconds_names, 6,
                    UI_MENU_VIDEO_RECORD_SECONDS_DESC);
    static const UiTextId perf[] = {UI_MENU_PERF_OFF, UI_MENU_PERF_FPS, UI_MENU_PERF_FULL};
    opt_choice("TOTK_PERF_OVERLAY", UI_MENU_PERF_OVERLAY, perf, 3, UI_MENU_PERF_OVERLAY_DESC);
    static const UiTextId hud[] = {UI_MENU_HUD_STYLE_CONTROL, UI_MENU_HUD_STYLE_CAMERA,
                                   UI_MENU_HUD_STYLE_COMBINED};
    opt_choice("TOTK_HUD_STYLE", UI_MENU_HUD_STYLE, hud, 3, UI_MENU_HUD_STYLE_DESC);
    opt_group(UI_MENU_GROUP_FRAME);
    row_fps_limit();
    static const UiTextId frame_gen[] = {UI_MENU_FRAME_GEN_OFF, UI_MENU_FRAME_GEN_FSR3};
    opt_choice("TOTK_FRAME_GEN", UI_MENU_FRAME_GEN, frame_gen, 2, UI_MENU_FRAME_GEN_DESC);
    static const UiTextId fg_mvprev[] = {UI_MENU_FG_MVPREV_STRICT, UI_MENU_FG_MVPREV_RELAXED, UI_MENU_FG_MVPREV_TRUST};
    opt_choice("TOTK_FG_MVPREV", UI_MENU_FG_MVPREV, fg_mvprev, 3, UI_MENU_FG_MVPREV_DESC);
    opt_toggle("TOTK_FRAME_QUEUE", UI_MENU_FRAME_QUEUE, UI_MENU_FRAME_QUEUE_DESC);
    static const UiTextId reflex[] = {UI_MENU_REFLEX_OFF, UI_MENU_REFLEX_AUTO, UI_MENU_REFLEX_ON, UI_MENU_REFLEX_BOOST};
    opt_choice("TOTK_REFLEX", UI_MENU_REFLEX, reflex, 4, UI_MENU_REFLEX_DESC);
    opt_group(UI_MENU_HDR_GROUP);
    opt_toggle("TOTK_HDR", UI_MENU_HDR, UI_MENU_HDR_DESC);
    // Phase 0/1 conditional rows: with HDR off its four sliders are noise (the Legion panel has no HDR), so
    // the Herencia presentation hides them until the toggle is on. Values and keys are untouched.
    if (!menu_style_herencia() || cfg_bool("TOTK_HDR")) {
        opt_slider("TOTK_HDR_PEAK_NITS", UI_MENU_HDR_PEAK, 400, 10000, UI_MENU_HDR_PEAK_DESC, 50, "%.0f");
        opt_slider("TOTK_HDR_GAME_NITS", UI_MENU_HDR_GAME, 80, 500, UI_MENU_HDR_GAME_DESC, 5, "%.0f");
        opt_slider("TOTK_HDR_UI_NITS", UI_MENU_HDR_UI, 80, 500, UI_MENU_HDR_UI_DESC, 5, "%.0f");
        opt_slider("TOTK_HDR_HUE", UI_MENU_HDR_HUE, 0, 100, UI_MENU_HDR_HUE_DESC, 5, "%.0f %%");
    }
    opt_end();
}

// Graphics: the rendered world (scene scale and upscaler, distance, shadows, effects, colour).
static void tab_graphics(float scale) {
    opt_begin("##graphics", scale);
    opt_group(UI_MENU_GRAPHICS);
    row_render_scale();
    opt_toggle("TOTK_DYNAMIC_RES", UI_MENU_DYNAMIC_RES, UI_MENU_DYNAMIC_RES_DESC);
    const char *engine = row_scene_upscaler();
    if (strcmp(engine, "off")) {   // the mode serves both engines
        static const UiTextId dlss[] = {UI_MENU_DLSS_DLAA, UI_MENU_DLSS_QUALITY, UI_MENU_DLSS_BALANCED,
                                        UI_MENU_DLSS_PERFORMANCE, UI_MENU_DLSS_ULTRA};
        opt_choice("TOTK_DLSS", UI_MENU_DLSS, dlss, 5, UI_MENU_DLSS_DESC);
    }
    if (!strcmp(engine, "fsr3") || !strcmp(engine, "fsr4"))   // FSR's own sharpening (vk_dlaa.c fsr_evaluate)
        opt_slider("TOTK_FSR_SHARPNESS", UI_MENU_FSR_SHARPNESS, 0, 100, UI_MENU_FSR_SHARPNESS_DESC, 5, "%.0f %%");
    if (!strcmp(engine, "dlss")) {   // DLSS's model, its characters' mask and its other switches (FSR has none)
        static const UiTextId preset[] = {UI_MENU_DLSS_PRESET_DEFAULT, UI_MENU_DLSS_PRESET_K, UI_MENU_DLSS_PRESET_J};
        opt_choice("TOTK_DLSS_PRESET", UI_MENU_DLSS_PRESET, preset, 3, UI_MENU_DLSS_PRESET_DESC);
        static const UiTextId chars[] = {UI_MENU_DLSS_CHARS_OFF, UI_MENU_DLSS_CHARS_LIGHT, UI_MENU_DLSS_CHARS_MEDIUM,
                                         UI_MENU_DLSS_CHARS_FULL};
        opt_choice("TOTK_DLSS_CHAR_MASK", UI_MENU_DLSS_CHARS, chars, 4, UI_MENU_DLSS_CHARS_DESC);
        opt_toggle("TOTK_DLSS_FIXED_EXPOSURE", UI_MENU_DLSS_FIXED_EXPOSURE, UI_MENU_DLSS_FIXED_EXPOSURE_DESC);
        opt_toggle("TOTK_DLAA_EFFECTS_AFTER", UI_MENU_DLAA_EFFECTS_AFTER, UI_MENU_DLAA_EFFECTS_AFTER_DESC);
    }
    opt_slider("TOTK_FOV", UI_MENU_FOV, 70, 140, UI_MENU_FOV_DESC, 5, "%.0f %%");
    opt_toggle("TOTK_VERT_PLUS", UI_MENU_VERT_PLUS, UI_MENU_VERT_PLUS_DESC);
    static const char *const aniso[] = {"game", "2", "4", "8", "16"};
    const char *aniso_names[] = {menu_text(UI_MENU_ANISO_GAME), "2x", "4x", "8x", "16x"};
    opt_choice_list("TOTK_ANISO", UI_MENU_ANISO, aniso, aniso_names, 5, UI_MENU_ANISO_DESC);
    row_grass_range();
    opt_toggle("TOTK_GRASS_CLAMP_BYPASS", UI_MENU_GRASS_CLAMP_BYPASS, UI_MENU_GRASS_CLAMP_BYPASS_DESC);
    {
        static const char *const boost_vals[] = {"off", "125", "150", "200"};
        const char *boost_names[] = {menu_text(UI_MENU_OFF), "x1.25", "x1.50", "x2.00"};
        const char *boost_cur = cfg_value("TOTK_GRASS_BLADE_BOOST");
        int boost_idx = !strcmp(boost_cur, "125") || !strcmp(boost_cur, "1") ? 1
                        : !strcmp(boost_cur, "150") ? 2 : !strcmp(boost_cur, "200") ? 3 : 0;
        opt_choice_list("TOTK_GRASS_BLADE_BOOST", UI_MENU_GRASS_BLADE_BOOST, boost_vals, boost_names, 4,
                        UI_MENU_GRASS_BLADE_BOOST_DESC, boost_idx);
    }
    opt_toggle("TOTK_GRASS_CLAMP_PROBE", UI_MENU_GRASS_CLAMP_PROBE, UI_MENU_GRASS_CLAMP_PROBE_DESC);
    opt_toggle("TOTK_GRASS_FAR_RING", UI_MENU_GRASS_FAR_RING, UI_MENU_GRASS_FAR_RING_DESC);
    opt_toggle("TOTK_GRASS_GUEST_PROBE", UI_MENU_GRASS_GUEST_PROBE, UI_MENU_GRASS_GUEST_PROBE_DESC);
    row_draw_distance();
    opt_toggle("TOTK_LOD_STEADY", UI_MENU_LOD_STEADY, UI_MENU_LOD_STEADY_DESC);
    row_shadow_res();
    row_shadow_scale();
    row_shadow_range();
    opt_slider("TOTK_PCSS", UI_MENU_PCSS, 0, 200, UI_MENU_PCSS_DESC, 10, "%.0f %%");
    opt_slider("TOTK_CONTACT_SHADOWS", UI_MENU_CONTACT_SHADOWS, 0, 100, UI_MENU_CONTACT_SHADOWS_DESC, 10, "%.0f %%");
    static const UiTextId ao[] = {UI_MENU_AO_SSAO, UI_MENU_AO_HBAO_PLUS, UI_MENU_AO_XEGTAO};
    opt_choice("TOTK_AO_MODE", UI_MENU_AO, ao, 3, UI_MENU_AO_DESC,
               vk_ao_needs_restart() ? menu_text(UI_MENU_AFTER_RESTART) : nullptr);
    if (!strcmp(cfg_value("TOTK_AO_MODE"), "xegtao")) {
        static const UiTextId quality[] = {UI_MENU_AO_LOW, UI_MENU_AO_MEDIUM, UI_MENU_AO_HIGH, UI_MENU_AO_ULTRA};
        opt_choice("TOTK_AO_QUALITY", UI_MENU_AO_QUALITY, quality, 4, UI_MENU_AO_QUALITY_DESC);
    }
    opt_slider("TOTK_AO_STRENGTH", UI_MENU_AO_STRENGTH, 0, 300, UI_MENU_AO_STRENGTH_DESC, 5, "%.0f %%");
    opt_slider("TOTK_AO_RADIUS", UI_MENU_AO_RADIUS, 25, 300, UI_MENU_AO_RADIUS_DESC, 5, "%.0f %%");
    opt_toggle("TOTK_AO_DEBUG", UI_MENU_AO_DEBUG, UI_MENU_AO_DEBUG_DESC);
    opt_toggle("TOTK_GI", UI_MENU_GI, UI_MENU_GI_DESC);
    if (cfg_bool("TOTK_GI"))
        opt_slider("TOTK_GI_STRENGTH", UI_MENU_GI_STRENGTH, 0, 200, UI_MENU_GI_STRENGTH_DESC, 5, "%.0f %%");
    opt_toggle("TOTK_GLAMARYE_SHARPEN", UI_MENU_GLAMARYE_SHARPEN, UI_MENU_GLAMARYE_SHARPEN_DESC);
    if (cfg_bool("TOTK_GLAMARYE_SHARPEN"))
        opt_slider("TOTK_GLAMARYE_SHARPEN_STRENGTH", UI_MENU_GLAMARYE_SHARPEN_STRENGTH, 0, 200,
                   UI_MENU_GLAMARYE_SHARPEN_STRENGTH_DESC, 5, "%.0f %%");
    static const UiTextId god_rays[] = {UI_MENU_OFF, UI_MENU_GOD_RAYS_LIGHT, UI_MENU_GOD_RAYS_STRONG};
    opt_choice("TOTK_GOD_RAYS", UI_MENU_GOD_RAYS, god_rays, 3, UI_MENU_GOD_RAYS_DESC);
    static const UiTextId vol_fog[] = {UI_MENU_VOL_FOG_VANILLA, UI_MENU_VOL_FOG_LIGHT, UI_MENU_VOL_FOG_STRONG};
    opt_choice("TOTK_VOL_FOG", UI_MENU_VOL_FOG, vol_fog, 3, UI_MENU_VOL_FOG_DESC);
    opt_toggle("TOTK_WATER_REFLECTIONS", UI_MENU_WATER_REFLECTIONS, UI_MENU_WATER_REFLECTIONS_DESC);
    opt_toggle("TOTK_SURFACE_REFLECTIONS", UI_MENU_SURFACE_REFLECTIONS, UI_MENU_SURFACE_REFLECTIONS_DESC);
    if (cfg_bool("TOTK_WATER_REFLECTIONS") || cfg_bool("TOTK_SURFACE_REFLECTIONS")) {
        static const UiTextId ssr_quality[] = {UI_MENU_SURFACE_REFLECTIONS_SOFT, UI_MENU_SURFACE_REFLECTIONS_SHARP};
        opt_choice("TOTK_SSR_QUALITY", UI_MENU_SSR_QUALITY, ssr_quality, 2, UI_MENU_SSR_QUALITY_DESC);
    }
    static const UiTextId aa[] = {UI_MENU_OFF, UI_MENU_FXAA, UI_MENU_SMAA, UI_MENU_SMAA_T2X};
    opt_choice("TOTK_FXAA", UI_MENU_AA, aa, 4, UI_MENU_AA_DESC);
    if (!strcmp(cfg_value("TOTK_FXAA"), "smaa") || !strcmp(cfg_value("TOTK_FXAA"), "smaa_t2x"))
        opt_toggle("TOTK_AA_DEBUG", UI_MENU_AA_DEBUG, UI_MENU_AA_DEBUG_DESC);
    opt_toggle("TOTK_RESHADE_DEPTH", UI_MENU_RESHADE_DEPTH, UI_MENU_RESHADE_DEPTH_DESC);
    rows_color();
    opt_end();
}

// Play time across runs (playtime.c), read only. Hidden while it is not counted (no profile directory).
static void row_play_time(void) {
    uint64_t total, session;
    if (!playtime_get(&total, &session)) return;
    char value[64], run[64], note[96];
    snprintf(value, sizeof value, menu_text(UI_MENU_PLAY_TIME_HM), (unsigned long long)(total / 3600),
             (unsigned)(total / 60 % 60));
    snprintf(run, sizeof run, menu_text(UI_MENU_PLAY_TIME_HM), (unsigned long long)(session / 3600),
             (unsigned)(session / 60 % 60));
    snprintf(note, sizeof note, menu_text(UI_MENU_PLAY_TIME_SESSION), run);
    opt_text_row("##play_time", menu_text(UI_MENU_PLAY_TIME), value, note, menu_text(UI_MENU_PLAY_TIME_DESC), false);
}

static void update_card(const updates::State &u, float scale) {
    if (u.phase == updates::Idle) return;
    bool available = u.phase == updates::Available;
    bool busy = u.phase == updates::Downloading || u.phase == updates::Ready;
    bool saving = available && fs_save_busy();
    char details[5120];
    if (available)
        snprintf(details, sizeof details, "%s\n\n%s%s%s", menu_text(UI_MENU_UPDATE_WARNING),
                 *u.notes ? menu_text(UI_MENU_UPDATE_NOTES) : "", *u.notes ? "\n\n" : "", u.notes);
    else
        snprintf(details, sizeof details, "%s", menu_text(u.phase == updates::Failed ? UI_MENU_UPDATE_FAILED :
                 u.phase == updates::Current ? UI_MENU_UPDATE_CURRENT : UI_MENU_UPDATE_DESC));

    const ImGuiStyle &style = ImGui::GetStyle();
    const float pad = 14 * scale, gap = style.ItemSpacing.x, fs = ImGui::GetFontSize();
    const float width = ImGui::GetContentRegionAvail().x, inner = width - 2 * pad;
    const ImVec2 p = ImGui::GetCursorScreenPos();
    char status[256];
    if (available) snprintf(status, sizeof status, menu_text(UI_MENU_UPDATE_AVAILABLE), u.version);
    else snprintf(status, sizeof status, "%s", menu_text(busy ? UI_MENU_UPDATE_DOWNLOAD :
        u.phase == updates::Checking ? UI_MENU_UPDATE_CHECKING :
        u.phase == updates::Current ? UI_MENU_UPDATE_CURRENT : UI_MENU_UPDATES));
    const float title_h = ImGui::CalcTextSize(status, nullptr, false, inner).y;
    const float height = title_h + ImGui::GetFrameHeight() + 2 * pad;
    const ImVec2 q(p.x + width, p.y + height);
    ImDrawList *dl = ImGui::GetWindowDrawList();
    const ImU32 gold = menu_faded(IM_COL32(236, 194, 84, 255));
    dl->AddRectFilled(p, q, menu_faded(available ? IM_COL32(236, 194, 84, 15) : IM_COL32(0, 0, 0, 40)), 9 * scale);
    dl->AddRect(p, q, menu_faded(available ? IM_COL32(236, 194, 84, 150) : IM_COL32(255, 255, 255, 40)), 9 * scale);
    dl->AddText(ImGui::GetFont(), fs, ImVec2(p.x + pad, p.y + pad * 0.7f),
                available ? gold : ImGui::GetColorU32(ImGuiCol_Text), status, nullptr, inner);
    ImGui::BeginGroup();
    ImGui::SetCursorScreenPos(ImVec2(p.x + pad, p.y + title_h + 1.3f * pad));
    if (busy) {
        ImGui::ProgressBar(u.percent / 100.f, ImVec2(inner, 0));
    } else {
        const char *action = menu_text(available ? UI_MENU_UPDATE_INSTALL : UI_MENU_UPDATE_CHECK);
        const float button = fminf(inner * 0.55f, fmaxf(fs * 6, ImGui::CalcTextSize(action).x + 2 * pad));
        const char *channels[] = {menu_text(UI_MENU_UPDATE_STABLE), menu_text(UI_MENU_UPDATE_PREVIEW)};
        int channel = u.preview;
        ImGui::BeginDisabled(u.phase == updates::Checking);
        ImGui::SetNextItemWidth(inner - button - gap);
        bool changed = ImGui::Combo("##channel", &channel, channels, 2);
        opt_custom_item("##channel", details);
        ImGui::SameLine();
        ImGui::BeginDisabled(saving);
        if (available) ImGui::PushStyleColor(ImGuiCol_Button, ImVec4(0.16f, 0.43f, 0.28f, 1));
        bool clicked = ImGui::Button(action, ImVec2(button, 0));
        if (available) ImGui::PopStyleColor();
        opt_custom_item("##install", saving ? menu_text(UI_MENU_RESTART_SAVING) : details);
        ImGui::EndDisabled();
        ImGui::EndDisabled();
        if (changed) updates::check(channel != 0);
        else if (clicked && !available) updates::check(u.preview);
        else if (clicked && cfg_save()) {
            g_installing.store(true);
            updates::install();
        }
    }
    ImGui::SetCursorScreenPos(ImVec2(p.x, q.y));
    ImGui::Dummy(ImVec2(width, 0));
    ImGui::EndGroup();
    opt_custom_item("##updates", details);
}

static void tab_game(float scale, const updates::State &u) {
    opt_begin("##game", scale);
    row_game_lang();
    static const UiTextId mode[] = {UI_MENU_MODE_DOCKED, UI_MENU_MODE_HANDHELD};
    opt_choice("TOTK_OPERATION_MODE", UI_MENU_OPERATION_MODE, mode, 2, UI_MENU_OPERATION_MODE_DESC);
    opt_toggle("TOTK_ASSUME_FOCUS", UI_MENU_ASSUME_FOCUS, UI_MENU_ASSUME_FOCUS_DESC);
    if (rt_game_version == 143) opt_toggle("TOTK_FREE_SPRINT", UI_MENU_FREE_SPRINT, UI_MENU_FREE_SPRINT_DESC);
    row_play_time();
    update_card(u, scale);
    opt_end();
}

// The output device row: System default (TOTK_AUDIO_DEVICE unset) and the playback devices SDL lists, by name. The list
// is read again when the tab comes into view and once a second while it shows, so a device plugged in or out appears
// without reopening the menu. A chosen device that is unplugged keeps its name as the value; the mixer plays on the
// system default meanwhile (audio_mixer.c output_worker).
enum { MAX_AUDIO_DEVICES = 16 };
static char g_audio_names[MAX_AUDIO_DEVICES][AUDIO_DEVICE_NAME_MAX];
static int g_audio_n;

static void row_audio_device(void) {
    static int last_frame = -2;
    static double next_list;
    int frame = ImGui::GetFrameCount();
    double now = ImGui::GetTime();
    if (frame != last_frame + 1 || now >= next_list) {
        g_audio_n = audio_output_devices(g_audio_names, MAX_AUDIO_DEVICES);
        next_list = now + 1.0;
    }
    last_frame = frame;
    const char *vals[MAX_AUDIO_DEVICES + 1], *names[MAX_AUDIO_DEVICES + 1];
    vals[0] = "";
    names[0] = menu_text(UI_MENU_AUDIO_DEVICE_DEFAULT);
    for (int i = 0; i < g_audio_n; i++) vals[i + 1] = names[i + 1] = g_audio_names[i];
    int cur = strcmp(cfg_value("TOTK_AUDIO_DEVICE"), "default") ? -1 : 0;   // "default" in totk.ini is the first row
    opt_choice_list("TOTK_AUDIO_DEVICE", UI_MENU_AUDIO_DEVICE, vals, names, g_audio_n + 1, UI_MENU_AUDIO_DEVICE_DESC,
                    cur);
}

static void tab_sound(float scale) {
    opt_begin("##sound", scale);
    opt_slider("TOTK_VOLUME", UI_MENU_VOLUME, 0, 100, UI_MENU_VOLUME_DESC, 5, "%.0f %%");
    opt_slider("TOTK_VOLUME_MUSIC", UI_MENU_VOLUME_MUSIC, 0, 100, UI_MENU_VOLUME_MUSIC_DESC, 5, "%.0f %%");
    opt_slider("TOTK_VOLUME_SFX", UI_MENU_VOLUME_SFX, 0, 100, UI_MENU_VOLUME_SFX_DESC, 5, "%.0f %%");
    opt_slider("TOTK_VOLUME_VOICE", UI_MENU_VOLUME_VOICE, 0, 100, UI_MENU_VOLUME_VOICE_DESC, 5, "%.0f %%");
    static const UiTextId channels[] = {UI_MENU_CHANNELS_AUTO, UI_MENU_CHANNELS_STEREO, UI_MENU_CHANNELS_51};
    opt_choice("TOTK_AUDIO_CHANNELS", UI_MENU_AUDIO_CHANNELS, channels, 3, UI_MENU_AUDIO_CHANNELS_DESC);
    row_audio_device();
    opt_end();
}

// A confirmation is open (Controls: restart, Advanced: reset): B and Esc close it, not the menu; L / R stay on the page.
static bool g_modal;

// The note under the layout: Automatic with a gamepad connected, the layout it picked ("in use: Xbox"). NULL otherwise.
static const char *pad_layout_note(void) {
    int got = input_pad_layout();
    if (got < 0 || strcmp(cfg_value("TOTK_PAD_LAYOUT"), "auto")) return nullptr;
    static char note[96];
    snprintf(note, sizeof note, menu_text(UI_MENU_PAD_LAYOUT_IN_USE),
             menu_text(got == PAD_LAYOUT_XBOX ? UI_MENU_PAD_LAYOUT_XBOX : UI_MENU_PAD_LAYOUT_NINTENDO));
    return note;
}

// The action a key presses, or -1: the walk key is a key of its own, but Shift is B in the default bindings, and a
// walk key that also presses something walks and does that something at the same time. The bindings come from a
// snapshot, and every key of an action is looked at: binds_refresh rebuilds the live table on the polling thread while
// the menu draws, and an action may hold more than the two keys its cells show.
static int key_action(const InputMap *m, int key) {
    for (int a = 0; a < ACTION_COUNT; a++) {
        uint8_t keys[INPUT_BINDING_MAX];
        int n = input_map_keys_of(m, a, keys, INPUT_BINDING_MAX);
        for (int i = 0; i < n; i++)
            if (keys[i] == key) return a;
    }
    return -1;
}

// "also <action>" when the bindings also use the key the setting names, else NULL; note holds the text
static const char *key_taken(const char *setting, char *note, size_t size) {
    const char *cur = cfg_value(setting);
    InputMap m;
    input_map_snapshot(&m);
    for (int k = KEY_A; k < KEY_COUNT; k++) {
        if (!input_key_name(k) || strcasecmp(input_key_name(k), cur)) continue;
        int a = key_action(&m, k);
        if (a < 0 || !input_action_name(a)) return nullptr;
        snprintf(note, size, menu_text(UI_MENU_WALK_KEY_TAKEN), input_action_name(a));
        return note;
    }
    return nullptr;
}

// The walk key as the handful of keys a player is likely to pick. "none" rather than an empty value closes it: an
// unset key falls back to the default in the settings table, the same as a fresh installation. totk.ini takes any name
// input_map.c knows (walks of the keyboard sticks, not of the gamepad). A key the current bindings also use says which
// action it presses.
static void row_walk_key(void) {
    static const char *const keys[] = {"none", "lshift", "lalt", "lctrl", "tab", "capslock"};
    const char *names[sizeof keys / sizeof *keys] = {menu_text(UI_MENU_OFF), "Shift", "Alt", "Ctrl", "Tab", "Caps Lock"};
    static char note[64];
    opt_choice_list("TOTK_WALK_KEY", UI_MENU_WALK_KEY, keys, names, sizeof keys / sizeof *keys, UI_MENU_WALK_KEY_DESC,
                    -1, key_taken("TOTK_WALK_KEY", note, sizeof note));
}

// Quick save's two keys (quicksave.c), F6 and F7 by default as Half-Life has them: any key or mouse button, taken by
// the bindings' capture window (binds_key_row); Delete leaves that one without a key. A key the bindings also use says
// which action it presses: while quick save is on it no longer does.
static void row_quicksave_keys(void) {
    static char note[2][64];
    binds_key_row("TOTK_QUICKSAVE_KEY", UI_MENU_QUICKSAVE_KEY, UI_MENU_QUICKSAVE_KEY_DESC,
                  key_taken("TOTK_QUICKSAVE_KEY", note[0], sizeof note[0]));
    binds_key_row("TOTK_QUICKLOAD_KEY", UI_MENU_QUICKLOAD_KEY, UI_MENU_QUICKLOAD_KEY_DESC,
                  key_taken("TOTK_QUICKLOAD_KEY", note[1], sizeof note[1]));
}

// The free camera (freecam.c). Its switch is the patch set of the hook, read at start, so it is off by default and the
// row says "after restart". Then the combo: the trigger and shoulder pairs with a stick click, named as the open pad
// labels its buttons, or none; totk.ini takes any combo of button positions, shown as written. The key is any key or
// mouse button, taken by the bindings' capture window (binds_key_row) as quick save's are; Delete leaves it without
// one. A key the bindings also use says which action it presses. On other game versions the switch and the combo are
// greyed, and while the hook does not run (the switch off, or on but not yet restarted) the combo is greyed; the key
// row, which opt_disable_next does not grey, says why in its note.
static void rows_freecam(void) {
    UiTextId why = rt_game_version != 143 ? UI_MENU_FREECAM_PAD_V143 : UI_MENU_FREECAM_OFF_NOTE;
    if (rt_game_version != 143) opt_disable_next(UI_MENU_FREECAM_PAD_V143);
    opt_toggle("TOTK_FREECAM_PATCH", UI_MENU_FREECAM, UI_MENU_FREECAM_DESC);
    static const char *const combos[] = {"zl+zr+lstick", "zl+zr+rstick", "l+r+lstick", "l+r+rstick", "none"};
    static const int pads[][3] = {{PAD_ZL, PAD_ZR, PAD_LSTICK}, {PAD_ZL, PAD_ZR, PAD_RSTICK},
                                  {PAD_L, PAD_R, PAD_LSTICK}, {PAD_L, PAD_R, PAD_RSTICK}};
    enum { N = sizeof combos / sizeof *combos };
    static char shown[N - 1][128];
    const char *names[N];
    for (int i = 0; i < N - 1; i++) {
        snprintf(shown[i], sizeof shown[i], "%s + %s + %s", binds_pad_label(pads[i][0]), binds_pad_label(pads[i][1]),
                 binds_pad_label(pads[i][2]));
        names[i] = shown[i];
    }
    names[N - 1] = menu_text(UI_MENU_OFF);
    if (!freecam_available()) opt_disable_next(why);
    opt_choice_list("TOTK_FREECAM_PAD", UI_MENU_FREECAM_PAD, combos, names, N, UI_MENU_FREECAM_PAD_DESC);
    static char note[64];
    binds_key_row("TOTK_FREECAM_KEY", UI_MENU_FREECAM_KEY, UI_MENU_FREECAM_KEY_DESC,
                  freecam_available() ? key_taken("TOTK_FREECAM_KEY", note, sizeof note)
                                      : menu_text(why));
}

// The note under the prompts. The settings name a folder of prompts (input_prompts_folder: the prompts and the pad
// layout, as a layout that puts A on the right button needs the face buttons named the other way round), but the game
// reads its fonts and UI archive once at start (romfs.c overlay_init). While the folder in use differs: when the
// install lacks the one asked for (folders_tick looked), that it is being made in the background, or that it is
// missing (no setup's tools) or could not be made; else why it was left out at start (damaged, a RomFS mod with the
// same files, TOTK_ROMFS_PATCHES), else "prompts change after restart", and only then *restart is set: a restart would
// bring the prompts asked for. NULL when they match.
static const char *prompts_note(bool *restart) {
    *restart = false;
    const char *layout = cfg_value("TOTK_PAD_LAYOUT"), *used = romfs_prompts();
    const char *want = input_prompts_folder(input_prompts_pick(cfg_get("TOTK_PROMPTS"), layout), layout);
    if (want == used || (want && used && !strcmp(want, used))) return nullptr;
    // A game resolution of another shape needs a folder of its own for the prompts (<folder>-<w>x<h>, one per shape).
    // The setup writes it for the shapes of the displays it saw and the prompts totk.ini had then; at another shape
    // the shape is the reason, not a damaged install.
    int need = g_folders.missing & (ROMFS_NEED_PROMPTS | ROMFS_NEED_SHAPED_PROMPTS), state = folders_state(need);
    if (state > 0) return menu_text(UI_MENU_PROMPTS_PREPARING);
    if (state < 0) return menu_text(UI_MENU_SHAPE_PREPARE_FAILED);
    if (need & ROMFS_NEED_PROMPTS) return menu_text(UI_MENU_PROMPTS_MISSING);
    if (need) return menu_text(UI_MENU_PROMPTS_OFF_SHAPE);
    // ROMFS_PROMPTS_MISSING and _SHAPE: the folder the start lacked is there now, or the resolution needs another one
    switch (romfs_prompts_off(want)) {
    case ROMFS_PROMPTS_FAILED: return menu_text(UI_MENU_PROMPTS_FAILED);
    case ROMFS_PROMPTS_MODS: return menu_text(UI_MENU_PROMPTS_OFF_MODS);
    case ROMFS_PROMPTS_PATCHES: return menu_text(UI_MENU_PROMPTS_OFF_PATCHES);
    default: *restart = true; return menu_text(UI_MENU_PROMPTS_RESTART);
    }
}

// The confirmation of "Restart now", over the menu; Cancel has the cursor first. Restart writes totk.ini, then closes
// the game as Quit does and starts it again (gfx_window_request_restart). It waits while the game writes a save, and
// the game stays when totk.ini cannot be written, as the new prompts would not come back. From the Cheats tab
// (restart_rebuild) Restart also lets the next start rebuild for cheats whose last rebuild failed (cheats_rebuild_allow).
static bool restart_rebuild;
static void restart_confirm(bool footer = false) {
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    if (!ImGui::BeginPopupModal(footer ? "##footer_restart" : "##restart_confirm", nullptr,
                                ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize))
        return;
    g_modal = true;
    ImGui::TextUnformatted(menu_text(UI_MENU_RESTART_CONFIRM));
    bool saving = fs_save_busy() != 0;
    if (saving || !cfg_last_save_ok())
        ImGui::TextColored(ImVec4(0.95f, 0.45f, 0.35f, 1), "%s",
                           menu_text(saving ? UI_MENU_RESTART_SAVING : UI_MENU_SAVE_FAILED));
    ImGui::Spacing();
    const char *yes = menu_text(UI_MENU_RESTART_YES), *no = menu_text(UI_MENU_RESET_NO);
    const ImGuiStyle &st = ImGui::GetStyle();
    float bw = fmaxf(ImGui::CalcTextSize(yes).x, ImGui::CalcTextSize(no).x) + st.FramePadding.x * 4;
    bool close = ImGui::Button(no, ImVec2(bw, 0));
    if (ImGui::IsWindowAppearing()) ImGui::SetItemDefaultFocus();
    ImGui::SameLine();
    ImGui::BeginDisabled(saving);
    if (ImGui::Button(yes, ImVec2(bw, 0)) && cfg_save()) {
        if (restart_rebuild) cheats_rebuild_allow();
        gfx_window_request_restart();
    }
    ImGui::EndDisabled();
    if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) || ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false))
        close = true;
    if (close) {
        ImGui::CloseCurrentPopup();
        restart_rebuild = false;
        if (!footer) opt_focus_key("##restart");   // back on the row it came from
    }
    ImGui::EndPopup();
}

static void rows_gameplay_tweaks(void) {
    opt_group(UI_MENU_GROUP_GAMEPLAY_TWEAKS);
    opt_toggle("TOTK_GAMEPLAY_TWEAKS_ENABLED", UI_MENU_GAMEPLAY_TWEAKS_ENABLED, UI_MENU_GAMEPLAY_TWEAKS_ENABLED_DESC);
    if (!cfg_bool("TOTK_GAMEPLAY_TWEAKS_ENABLED")) return;

    opt_toggle("TOTK_GAMEPLAY_ULTRAHAND_ROTATE", UI_MENU_GAMEPLAY_ULTRAHAND_ROTATE, UI_MENU_GAMEPLAY_ULTRAHAND_ROTATE_DESC);
    opt_toggle("TOTK_GAMEPLAY_ULTRAHAND_C_AXIS", UI_MENU_GAMEPLAY_ULTRAHAND_C_AXIS, UI_MENU_GAMEPLAY_ULTRAHAND_C_AXIS_DESC);
    opt_slider("TOTK_GAMEPLAY_ROTATION_SENSITIVITY", UI_MENU_GAMEPLAY_ROTATION_SENSITIVITY, 0.25f, 4.0f,
               UI_MENU_GAMEPLAY_ROTATION_SENSITIVITY_DESC, 0.05f, "%.2fx");
    opt_toggle("TOTK_GAMEPLAY_ULTRAHAND_DISTANCE", UI_MENU_GAMEPLAY_ULTRAHAND_DISTANCE, UI_MENU_GAMEPLAY_ULTRAHAND_DISTANCE_DESC);
    opt_slider("TOTK_GAMEPLAY_DISTANCE_SENSITIVITY", UI_MENU_GAMEPLAY_DISTANCE_SENSITIVITY, 0.25f, 4.0f,
               UI_MENU_GAMEPLAY_DISTANCE_SENSITIVITY_DESC, 0.05f, "%.2fx");

    opt_toggle("TOTK_GAMEPLAY_WEAPON_WHEEL", UI_MENU_GAMEPLAY_WEAPON_WHEEL, UI_MENU_GAMEPLAY_WEAPON_WHEEL_DESC);
    opt_slider("TOTK_GAMEPLAY_WEAPON_SENSITIVITY", UI_MENU_GAMEPLAY_WEAPON_SENSITIVITY, 0.25f, 4.0f,
               UI_MENU_GAMEPLAY_WEAPON_SENSITIVITY_DESC, 0.05f, "%.2fx");
    opt_toggle("TOTK_GAMEPLAY_ITEM_WHEEL", UI_MENU_GAMEPLAY_ITEM_WHEEL, UI_MENU_GAMEPLAY_ITEM_WHEEL_DESC);
    opt_slider("TOTK_GAMEPLAY_ITEM_SENSITIVITY", UI_MENU_GAMEPLAY_ITEM_SENSITIVITY, 0.25f, 4.0f,
               UI_MENU_GAMEPLAY_ITEM_SENSITIVITY_DESC, 0.05f, "%.2fx");
    opt_toggle("TOTK_GAMEPLAY_ITEM_AD", UI_MENU_GAMEPLAY_ITEM_AD, UI_MENU_GAMEPLAY_ITEM_AD_DESC);

    opt_toggle("TOTK_GAMEPLAY_MAP_ZOOM", UI_MENU_GAMEPLAY_MAP_ZOOM, UI_MENU_GAMEPLAY_MAP_ZOOM_DESC);
    opt_slider("TOTK_GAMEPLAY_MAP_ZOOM_SENSITIVITY", UI_MENU_GAMEPLAY_MAP_ZOOM_SENSITIVITY, 0.25f, 4.0f,
               UI_MENU_GAMEPLAY_MAP_ZOOM_SENSITIVITY_DESC, 0.05f, "%.2fx");
}

static void tab_controls(float scale) {
    opt_begin("##controls", scale);
    static const UiTextId layout[] = {UI_MENU_PAD_LAYOUT_AUTO, UI_MENU_PAD_LAYOUT_NINTENDO, UI_MENU_PAD_LAYOUT_XBOX};
    opt_choice("TOTK_PAD_LAYOUT", UI_MENU_PAD_LAYOUT, layout, 3, UI_MENU_PAD_LAYOUT_DESC, pad_layout_note());
    static const UiTextId prompts[] = {UI_MENU_PROMPTS_NINTENDO, UI_MENU_PROMPTS_XBOX, UI_MENU_PROMPTS_PLAYSTATION,
                                       UI_MENU_PROMPTS_PC};
    bool restart;
    const char *note = prompts_note(&restart);
    opt_choice("TOTK_PROMPTS", UI_MENU_PROMPTS, prompts, 4, UI_MENU_PROMPTS_DESC, note);
    folders_retry("##prompts_prepare", ROMFS_NEED_PROMPTS | ROMFS_NEED_SHAPED_PROMPTS);
    bool ask = restart && opt_button("##restart", UI_MENU_RESTART, UI_MENU_RESTART_DESC);
    opt_toggle("TOTK_MOTION", UI_MENU_MOTION, UI_MENU_MOTION_DESC);
    opt_toggle("TOTK_GYRO_CALIBRATION", UI_MENU_GYRO_CALIBRATION, UI_MENU_GYRO_CALIBRATION_DESC);
    if (input_gyro_calibration_enabled()) {
        // The row exists only while the switch is on: with the bias not applied there is nothing to calibrate and no
        // state to show.
        char pad[128] = "";
        int st = input_motion_calib_state(pad, sizeof pad);
        char status[192] = "";
        if (st == MOTION_CALIB_COLLECTING)
            snprintf(status, sizeof status, "%s", menu_text(UI_MENU_GYRO_CALIBRATE_WAIT));
        else if (st == MOTION_CALIB_DONE)
            snprintf(status, sizeof status, menu_text(UI_MENU_GYRO_CALIBRATED), pad);
        else if (st == MOTION_CALIB_FAILED)
            snprintf(status, sizeof status, "%s", menu_text(UI_MENU_GYRO_CALIBRATE_FAILED));
        else if (st == MOTION_CALIB_MOVED)
            snprintf(status, sizeof status, "%s", menu_text(UI_MENU_GYRO_CALIBRATE_MOVED));
        if (opt_button("##gyro_calib", UI_MENU_GYRO_CALIBRATE, UI_MENU_GYRO_CALIBRATE_DESC, status))
            input_motion_calibrate();
    }
    opt_toggle("TOTK_GYRO_AUTO_BIAS", UI_MENU_GYRO_AUTO_BIAS, UI_MENU_GYRO_AUTO_BIAS_DESC);
    opt_slider("TOTK_RUMBLE_STRENGTH", UI_MENU_RUMBLE_STRENGTH, 0, 300, UI_MENU_RUMBLE_STRENGTH_DESC, 10, "%.0f %%");
    opt_slider("TOTK_RUMBLE_CURVE", UI_MENU_RUMBLE_CURVE, 0.2f, 1.5f, UI_MENU_RUMBLE_CURVE_DESC, 0.05f, "%.2f");
    opt_toggle("TOTK_RUMBLE_TRIGGERS", UI_MENU_RUMBLE_TRIGGERS, UI_MENU_RUMBLE_TRIGGERS_DESC);
    static const UiTextId pad_bg[] = {UI_MENU_AUTO, UI_MENU_OFF, UI_MENU_ON};   // auto|0|1
    opt_choice("TOTK_PAD_BACKGROUND", UI_MENU_PAD_BACKGROUND, pad_bg, 3, UI_MENU_PAD_BACKGROUND_DESC);
    static const UiTextId mouse_modes[] = {UI_MENU_MOUSE_STICK, UI_MENU_MOUSE_DIRECT};
    opt_choice("TOTK_MOUSE_MODE", UI_MENU_MOUSE_MODE, mouse_modes, 2, UI_MENU_MOUSE_MODE_DESC);
    opt_slider("TOTK_MOUSE_SENS", UI_MENU_MOUSE_SENS, 0, 10, UI_MENU_MOUSE_SENS_DESC, 0.1f, "%.1f");
    opt_slider("TOTK_MOUSE_AIM_SCALE", UI_MENU_MOUSE_AIM_SCALE, 0.1f, 3, UI_MENU_MOUSE_AIM_SCALE_DESC, 0.05f,
               "%.2f");
    opt_toggle("TOTK_MENU_CURSOR", UI_MENU_MENU_CURSOR, UI_MENU_MENU_CURSOR_DESC);
    opt_toggle("TOTK_MAP_CLICK", UI_MENU_MAP_CLICK, UI_MENU_MAP_CLICK_DESC);
    opt_toggle("TOTK_DIALOGUE_CLICK", UI_MENU_DIALOGUE_CLICK, UI_MENU_DIALOGUE_CLICK_DESC);
    opt_toggle("TOTK_POINTER_IMAGE", UI_MENU_POINTER_IMAGE, UI_MENU_POINTER_IMAGE_DESC);
    opt_toggle("TOTK_QUICKSAVE", UI_MENU_QUICKSAVE, UI_MENU_QUICKSAVE_DESC);
    opt_toggle("TOTK_QUICKSAVE_IN_LIST", UI_MENU_QUICKSAVE_IN_LIST, UI_MENU_QUICKSAVE_IN_LIST_DESC);
    row_quicksave_keys();
    row_walk_key();
    opt_slider("TOTK_WALK_SCALE", UI_MENU_WALK_SCALE, 0.2f, 0.9f, UI_MENU_WALK_SCALE_DESC, 0.01f, "%.2f");
    rows_freecam();
    rows_gameplay_tweaks();
    // Analog sticks: one dead zone row per stick, falling back to TOTK_STICK_DEADZONE (both sticks) while unset. With
    // a gamepad connected each row shows its stick's deflection now, before the dead zone: a drifting stick's resting
    // value, to set it above.
    opt_group(UI_MENU_GROUP_STICKS);
    double now[2];
    bool pad = input_pad_stick_percent(now) != 0;
    char stick_note[2][64];
    for (int s = 0; s < 2; s++)
        snprintf(stick_note[s], sizeof stick_note[s], menu_text(UI_MENU_STICK_DEADZONE_NOW), now[s]);
    opt_slider("TOTK_LSTICK_DEADZONE", UI_MENU_LSTICK_DEADZONE, 0, 50, UI_MENU_STICK_DEADZONE_DESC, 1, "%.0f %%",
               pad ? stick_note[0] : nullptr, "TOTK_STICK_DEADZONE");
    opt_slider("TOTK_RSTICK_DEADZONE", UI_MENU_RSTICK_DEADZONE, 0, 50, UI_MENU_RSTICK_DEADZONE_DESC, 1, "%.0f %%",
               pad ? stick_note[1] : nullptr, "TOTK_STICK_DEADZONE");
    opt_slider("TOTK_STICK_SENS", UI_MENU_STICK_SENS, 0.1f, 3, UI_MENU_STICK_SENS_DESC, 0.05f, "%.2f");
    binds_rows(scale);
    opt_end();
    binds_after_page();
    if (ask) ImGui::OpenPopup("##restart_confirm");   // at the level BeginPopupModal looks it up
    restart_confirm();
}

static void tab_menu(float scale) {
    opt_begin("##menu", scale);
    static const UiTextId langs[] = {UI_MENU_MENU_LANG_AUTO, UI_MENU_LANGNAME_EN, UI_MENU_LANGNAME_RU,
                                     UI_MENU_LANGNAME_PT_BR, UI_MENU_LANGNAME_ZH_HANS, UI_MENU_LANGNAME_DE,
                                     UI_MENU_LANGNAME_FR, UI_MENU_LANGNAME_ES, UI_MENU_LANGNAME_IT,
                                     UI_MENU_LANGNAME_NL, UI_MENU_LANGNAME_JA, UI_MENU_LANGNAME_KO,
                                     UI_MENU_LANGNAME_VI};
    opt_choice("TOTK_MENU_LANG", UI_MENU_MENU_LANG, langs, sizeof langs / sizeof *langs, UI_MENU_MENU_LANG_DESC);
    static const UiTextId themes[] = {UI_MENU_MENU_THEME_LIGHT, UI_MENU_MENU_THEME_DARK};   // light|dark
    opt_choice("TOTK_MENU_THEME", UI_MENU_MENU_THEME, themes, 2, UI_MENU_MENU_THEME_DESC);
    static const UiTextId styles[] = {UI_MENU_MENU_STYLE_HERENCIA, UI_MENU_MENU_STYLE_SIDEBAR,
                                      UI_MENU_MENU_STYLE_NVIDIA};   // herencia|sidebar|nvidia
    opt_choice("TOTK_MENU_STYLE", UI_MENU_MENU_STYLE, styles, 3, UI_MENU_MENU_STYLE_DESC);
    opt_toggle("TOTK_MENU_ANIM", UI_MENU_MENU_ANIM, UI_MENU_MENU_ANIM_DESC);
    opt_toggle("TOTK_MENU_PAUSE", UI_MENU_MENU_PAUSE, UI_MENU_MENU_PAUSE_DESC);
    if (rt_game_version != 143) opt_disable_next(UI_MENU_FREECAM_PAD_V143);   // the patch set is 1.4.3's only
    opt_toggle("TOTK_EXIT_BUTTONS", UI_MENU_EXIT_BUTTONS, UI_MENU_EXIT_BUTTONS_DESC);
    opt_toggle("TOTK_DISCORD_RPC", UI_MENU_DISCORD_RPC, UI_MENU_DISCORD_RPC_DESC);
    opt_end();
}

// ---- Advanced: the testing and troubleshooting keys, the bug report helpers and the reset of every setting

// A thread count with no fixed default: Automatic (unset), then the common counts.
static void row_threads(const char *key, UiTextId label, UiTextId desc) {
    static const char *const vals[] = {"", "1", "2", "4", "6", "8", "12", "16", "24", "32", "48", "64"};
    enum { N = sizeof vals / sizeof *vals };
    const char *names[N];
    names[0] = menu_text(UI_MENU_AUTO);
    for (int i = 1; i < N; i++) names[i] = vals[i];
    opt_choice_list(key, label, vals, names, N, desc);
}

// The chunked replay's recording threads: Off, then the counts; the note under the value is what this run uses, which
// a change replaces only after a restart.
static void row_replay_workers(void) {
    static const char *const vals[] = {"0", "2", "3", "4", "6", "8", "12", "16"};
    enum { N = sizeof vals / sizeof *vals };
    const char *names[N];
    names[0] = menu_text(UI_MENU_OFF);
    for (int i = 1; i < N; i++) names[i] = vals[i];
    static char now[64];
    char n[16];
    int w = vk_exec_replay_workers();
    snprintf(n, sizeof n, "%d", w);
    if (w >= 0) snprintf(now, sizeof now, menu_text(UI_MENU_REPLAY_WORKERS_NOW), w ? n : menu_text(UI_MENU_OFF));
    opt_choice_list("TOTK_REPLAY_WORKERS", UI_MENU_REPLAY_WORKERS, vals, names, N, UI_MENU_REPLAY_WORKERS_DESC, -1,
                    w >= 0 ? now : nullptr);
}

// A free-text key shown as Off (unset) / On (value set): On writes on_value, any set value reads as On.
static void row_set_or_not(const char *key, UiTextId label, UiTextId desc, const char *on_value) {
    const char *vals[] = {"", on_value}, *names[] = {menu_text(UI_MENU_OFF), menu_text(UI_MENU_ON)};
    opt_choice_list(key, label, vals, names, 2, desc, *cfg_value(key) ? 1 : 0);
}

static bool validation_layer_present(void) {
    static int have = -1;
    if (have < 0) {
        uint32_t n = 0;
        vkEnumerateInstanceLayerProperties(&n, nullptr);
        VkLayerProperties *l = (VkLayerProperties *)calloc(n ? n : 1, sizeof *l);
        if (l && vkEnumerateInstanceLayerProperties(&n, l) >= 0)
            for (uint32_t i = 0; i < n && have <= 0; i++) have = !strcmp(l[i].layerName, "VK_LAYER_KHRONOS_validation");
        free(l);
        if (have < 0) have = 0;
    }
    return have != 0;
}

// Every setting the menu shows back to its default (the environment's keys stay), written to totk.ini.
static void reset_all(void) {
    const char *keys[256 + ACTION_COUNT];   // room for cfg.c metas and the Controls tab's bindings
    char bindings[ACTION_COUNT][BINDS_KEY_LEN];
    const char *bind_keys[ACTION_COUNT];
    int n = 0;
    for (const CfgMeta *m; n < 256 && (m = cfg_meta_at(n)); n++) keys[n] = m->key;
    if (cfg_meta_at(n)) rt_log("menu: reset covers the first %d settings only; raise keys[] in reset_all", n);
    binds_setting_keys(bindings, bind_keys);
    for (int a = 0; a < ACTION_COUNT; a++) keys[n++] = bind_keys[a];
    int done = cfg_reset(keys, n);
    opt_save_soon();
    rt_log("menu: reset %d settings to their defaults", done);
}

// A button's result shown in its value for a few seconds: 1 done (done_text), -1 failed.
struct ActionNote { uint64_t until; int result; };

static const char *action_value(const ActionNote &a, UiTextId done_text) {
    if (!a.result || plat_now_ns() > a.until) return "";
    return menu_text(a.result > 0 ? done_text : UI_MENU_ACTION_FAILED);
}

static void action_done(ActionNote &a, bool ok) { a = {plat_now_ns() + 3000000000ull, ok ? 1 : -1}; }

static void tab_advanced(float scale) {
    static ActionNote copy_note, log_note;
    opt_begin("##advanced", scale);
    opt_text(UI_MENU_ADV_WARNING, true);

    opt_group(UI_MENU_GROUP_SCHED);
    static const UiTextId preempt[] = {UI_MENU_PREEMPT_OFF, UI_MENU_PREEMPT_ON, UI_MENU_PREEMPT_INHERIT};   // 0|1|2
    opt_choice("TOTK_ASYNC_PREEMPT", UI_MENU_ASYNC_PREEMPT, preempt, 3, UI_MENU_ASYNC_PREEMPT_DESC);
    opt_toggle("TOTK_HOST_CHECKPOINT", UI_MENU_HOST_CHECKPOINT, UI_MENU_HOST_CHECKPOINT_DESC);
    opt_toggle("TOTK_SYNC_AHEAD", UI_MENU_SYNC_AHEAD, UI_MENU_SYNC_AHEAD_DESC);
    opt_toggle("TOTK_REPLAY_ASYNC", UI_MENU_REPLAY_ASYNC, UI_MENU_REPLAY_ASYNC_DESC);
    row_replay_workers();
    static const char *const chunk_vals[] = {"0", "4", "6", "8", "12", "16", "24", "32"};
    const char *chunk_names[] = {menu_text(UI_MENU_AUTO), "4", "6", "8", "12", "16", "24", "32"};
    opt_choice_list("TOTK_REPLAY_CHUNKS", UI_MENU_REPLAY_CHUNKS, chunk_vals, chunk_names, 8,
                    UI_MENU_REPLAY_CHUNKS_DESC);
    static const char *const draw_vals[] = {"32", "64", "128", "256", "512"};
    const char *draw_names[] = {"32", "64", "128", "256", "512"};
    opt_choice_list("TOTK_REPLAY_CHUNK_DRAWS", UI_MENU_REPLAY_CHUNK_DRAWS, draw_vals, draw_names, 5,
                    UI_MENU_REPLAY_CHUNK_DRAWS_DESC);
    static const UiTextId ab[] = {UI_MENU_OFF, UI_MENU_ON, UI_MENU_AB};   // 0|1|ab
    opt_choice("TOTK_ONE_PER_CORE", UI_MENU_ONE_PER_CORE, ab, 3, UI_MENU_ONE_PER_CORE_DESC);
    opt_choice("TOTK_KWORK", UI_MENU_KWORK, ab, 3, UI_MENU_KWORK_DESC);
    opt_toggle("TOTK_TIMER_1MS", UI_MENU_TIMER_1MS, UI_MENU_TIMER_1MS_DESC);
    opt_group(UI_MENU_GROUP_SHADERS);
    static const UiTextId wait[] = {UI_MENU_PIPE_WAIT_DEFAULT, UI_MENU_PIPE_WAIT_DRAW};
    opt_choice("TOTK_PIPE_WAIT", UI_MENU_PIPE_WAIT, wait, 2, UI_MENU_PIPE_WAIT_DESC);
    static const UiTextId skip[] = {UI_MENU_PIPE_SKIP_STRICT, UI_MENU_PIPE_SKIP_ANY, UI_MENU_PIPE_SKIP_FULLSCREEN};
    opt_choice("TOTK_PIPE_SKIP", UI_MENU_PIPE_SKIP, skip, 3, UI_MENU_PIPE_SKIP_DESC);
    opt_toggle("TOTK_LIB_PREBUILD", UI_MENU_LIB_PREBUILD, UI_MENU_LIB_PREBUILD_DESC);
    row_threads("TOTK_LIB_PREBUILD_THREADS", UI_MENU_LIB_PREBUILD_THREADS, UI_MENU_LIB_PREBUILD_THREADS_DESC);
    opt_toggle("TOTK_PIPE_PREBUILD", UI_MENU_PIPE_PREBUILD, UI_MENU_PIPE_PREBUILD_DESC);
    row_threads("TOTK_PREWARM_XLATE", UI_MENU_PREWARM_XLATE, UI_MENU_PREWARM_XLATE_DESC);
    opt_toggle("TOTK_GPL", UI_MENU_GPL, UI_MENU_GPL_DESC);
    static const char *const opt_worker_vals[] = {"1", "2", "3"};
    const char *opt_worker_names[] = {"1", "2", "3"};
    opt_choice_list("TOTK_PIPE_OPT_WORKERS", UI_MENU_PIPE_OPT_WORKERS, opt_worker_vals, opt_worker_names, 3,
                    UI_MENU_PIPE_OPT_WORKERS_DESC);
    opt_slider("TOTK_PIPE_OPT_USES", UI_MENU_PIPE_OPT_USES, 0, 64, UI_MENU_PIPE_OPT_USES_DESC, 1, "%.0f");
    opt_toggle("TOTK_PIPE_FAST_ONLY", UI_MENU_PIPE_FAST_ONLY, UI_MENU_PIPE_FAST_ONLY_DESC);
    opt_toggle("TOTK_CACHE_GC", UI_MENU_CACHE_GC, UI_MENU_CACHE_GC_DESC);
    static const char *const gc_sess_vals[] = {"0", "4", "8", "16", "32"};
    const char *gc_sess_names[] = {menu_text(UI_MENU_OFF), "4", "8", "16", "32"};
    opt_choice_list("TOTK_CACHE_GC_SESSIONS", UI_MENU_CACHE_GC_SESSIONS, gc_sess_vals, gc_sess_names, 5,
                    UI_MENU_CACHE_GC_SESSIONS_DESC);
    static const char *const pipe_cap_vals[] = {"0", "128", "256", "512", "1024"};
    const char *pipe_cap_names[] = {menu_text(UI_MENU_OFF), "128", "256", "512", "1024"};
    opt_choice_list("TOTK_PIPE_CACHE_MAX_MIB", UI_MENU_PIPE_CACHE_MAX_MIB, pipe_cap_vals, pipe_cap_names, 5,
                    UI_MENU_PIPE_CACHE_MAX_MIB_DESC);
    static const char *const shader_cap_vals[] = {"0", "1024", "2048", "3072", "4096"};
    const char *shader_cap_names[] = {menu_text(UI_MENU_OFF), "1024", "2048", "3072", "4096"};
    opt_choice_list("TOTK_SHADER_CACHE_MAX_MIB", UI_MENU_SHADER_CACHE_MAX_MIB, shader_cap_vals, shader_cap_names,
                    5, UI_MENU_SHADER_CACHE_MAX_MIB_DESC);

    opt_group(UI_MENU_GROUP_TEXMEM);
    static const UiTextId astc[] = {UI_MENU_ASTC_AUTO, UI_MENU_ASTC_GPU, UI_MENU_ASTC_NATIVE, UI_MENU_ASTC_CPU};
    opt_choice("TOTK_ASTC", UI_MENU_ASTC, astc, 4, UI_MENU_ASTC_DESC);
    static const UiTextId mem[] = {UI_MENU_MEMORY_AUTO, UI_MENU_MEMORY_IMPORT, UI_MENU_MEMORY_MIRROR,
                                   UI_MENU_MEMORY_VERIFY};
    opt_choice("TOTK_MEMORY", UI_MENU_MEMORY, mem, 4, UI_MENU_MEMORY_DESC);
    opt_toggle("TOTK_TEX_ALIAS", UI_MENU_TEX_ALIAS, UI_MENU_TEX_ALIAS_DESC);
    opt_toggle("TOTK_SCENE_STORAGE_ALWAYS", UI_MENU_SCENE_STORAGE_ALWAYS, UI_MENU_SCENE_STORAGE_ALWAYS_DESC);
    opt_slider("TOTK_TEX_VRAM_PRESSURE", UI_MENU_TEX_VRAM_PRESSURE, 0, 100, UI_MENU_TEX_VRAM_PRESSURE_DESC, 1, "%.0f%%");
    static const UiTextId astc_bc[] = {UI_MENU_AUTO, UI_MENU_OFF, UI_MENU_ON};   // unset, 0, 1
    opt_choice("TOTK_ASTC_BC", UI_MENU_ASTC_BC, astc_bc, 3, UI_MENU_ASTC_BC_DESC);
    static const char *const mirror_vals[] = {"0", "1", "count"};   // poison stays ini-only: it breaks pictures
    const char *mirror_names[] = {menu_text(UI_MENU_OFF), menu_text(UI_MENU_ON),
                                  menu_text(UI_MENU_MIRROR_LAZY_COUNT)};
    opt_choice_list("TOTK_MIRROR_LAZY", UI_MENU_MIRROR_LAZY, mirror_vals, mirror_names, 3,
                    UI_MENU_MIRROR_LAZY_DESC);
    opt_choice("TOTK_FREEZE_ASYNC", UI_MENU_FREEZE_ASYNC, ab, 3, UI_MENU_FREEZE_ASYNC_DESC);
    opt_slider("TOTK_FREEZE_PACE_MS", UI_MENU_FREEZE_PACE_MS, 0, 250, UI_MENU_FREEZE_PACE_MS_DESC, 1, "%.0f ms");

    opt_group(UI_MENU_GROUP_FIXES);
    opt_toggle("TOTK_LOD_GUARD", UI_MENU_LOD_GUARD, UI_MENU_LOD_GUARD_DESC);
    opt_toggle("TOTK_FIX_C0", UI_MENU_FIX_C0, UI_MENU_FIX_C0_DESC);
    opt_toggle("TOTK_FIX_ZERO", UI_MENU_FIX_ZERO, UI_MENU_FIX_ZERO_DESC);
    opt_toggle("TOTK_BIND_SKIP", UI_MENU_BIND_SKIP, UI_MENU_BIND_SKIP_DESC);
    opt_toggle("TOTK_SHADER_MEMO", UI_MENU_SHADER_MEMO, UI_MENU_SHADER_MEMO_DESC);
    opt_toggle("TOTK_PIPE_MEMO", UI_MENU_PIPE_MEMO, UI_MENU_PIPE_MEMO_DESC);
    opt_toggle("TOTK_TEX_MEMO", UI_MENU_TEX_MEMO, UI_MENU_TEX_MEMO_DESC);
    opt_toggle("TOTK_DESC_TEMPLATE", UI_MENU_DESC_TEMPLATE, UI_MENU_DESC_TEMPLATE_DESC);
    opt_toggle("TOTK_PUSH_SKIP", UI_MENU_PUSH_SKIP, UI_MENU_PUSH_SKIP_DESC);
    opt_slider("TOTK_SPLIT_DRAWS", UI_MENU_SPLIT_DRAWS, 0, 1000, UI_MENU_SPLIT_DRAWS_DESC, 8, "%.0f");

    opt_group(UI_MENU_GROUP_VULKAN);
    if (!validation_layer_present() && !cfg_bool("TOTK_VK_VALIDATION")) opt_disable_next(UI_MENU_VK_VALIDATION_MISSING);
    opt_toggle("TOTK_VK_VALIDATION", UI_MENU_VK_VALIDATION, UI_MENU_VK_VALIDATION_DESC);
    static const UiTextId dyn[] = {UI_MENU_AUTO, UI_MENU_OFF, UI_MENU_ON};   // unset, 0, 1
    opt_choice("TOTK_VK_DYN_VERTEX", UI_MENU_VK_DYN_VERTEX, dyn, 3, UI_MENU_VK_DYN_VERTEX_DESC);
    opt_choice("TOTK_VK_DYN_A2C", UI_MENU_VK_DYN_A2C, dyn, 3, UI_MENU_VK_DYN_A2C_DESC);
    opt_toggle("TOTK_VK_SUBGROUP_PIN", UI_MENU_VK_SUBGROUP_PIN, UI_MENU_VK_SUBGROUP_PIN_DESC);

    opt_group(UI_MENU_GROUP_DIAG);
    static const char *const dbg_vals[] = {"auto", "on", "off"};
    const char *dbg_names[] = {menu_text(UI_MENU_AUTO), menu_text(UI_MENU_ON), menu_text(UI_MENU_OFF)};
    opt_choice_list("TOTK_DEBUG_ALL", UI_MENU_DEBUG_ALL, dbg_vals, dbg_names, 3, UI_MENU_DEBUG_ALL_DESC);
    row_set_or_not("TOTK_TRACE", UI_MENU_TRACE, UI_MENU_TRACE_DESC, "perf");
    opt_toggle("TOTK_FLIGHT", UI_MENU_FLIGHT, UI_MENU_FLIGHT_DESC);
    opt_slider("TOTK_FLIGHT_SPIKE_MS", UI_MENU_FLIGHT_SPIKE_MS, 20, 1000, UI_MENU_FLIGHT_SPIKE_MS_DESC, 10, "%.0f");
    opt_choice("TOTK_PASS_CRUMBS", UI_MENU_PASS_CRUMBS, dyn, 3, UI_MENU_PASS_CRUMBS_DESC);   // vk_crumbs.c pass marks
    opt_toggle("TOTK_FX_TIMES", UI_MENU_FX_TIMES, UI_MENU_FX_TIMES_DESC);
    opt_toggle("TOTK_MOD_SCAN_FAST", UI_MENU_MOD_SCAN_FAST, UI_MENU_MOD_SCAN_FAST_DESC);
    opt_toggle("TOTK_RESTBL_CACHE", UI_MENU_RESTBL_CACHE, UI_MENU_RESTBL_CACHE_DESC);
    opt_toggle("TOTK_CORE_DIAG", UI_MENU_CORE_DIAG, UI_MENU_CORE_DIAG_DESC);
    opt_toggle("TOTK_PLUGIN_TRACE", UI_MENU_PLUGIN_TRACE, UI_MENU_PLUGIN_TRACE_DESC);
    opt_toggle("TOTK_ADDR_REPORT", UI_MENU_ADDR_REPORT, UI_MENU_ADDR_REPORT_DESC);
    opt_toggle("TOTK_CONSOLE", UI_MENU_CONSOLE, UI_MENU_CONSOLE_DESC);
    static char rec_path[600];   // the recording goes beside the log
    if (!rec_path[0]) {
        char dir[512];
        snprintf(rec_path, sizeof rec_path, "%s/input-record.txt", sysinfo_log_folder(dir, sizeof dir) ? dir : ".");
    }
    row_set_or_not("TOTK_INPUT_RECORD", UI_MENU_INPUT_RECORD, UI_MENU_INPUT_RECORD_DESC, rec_path);
    if (opt_button("##open_log", UI_MENU_OPEN_LOG, UI_MENU_OPEN_LOG_DESC, action_value(log_note, UI_MENU_OPEN_LOG))) {
        char dir[512];
        bool ok = sysinfo_log_folder(dir, sizeof dir) && plat_open_folder(dir);
        if (!ok) action_done(log_note, false);   // success shows as the opened folder
    }
    if (opt_button("##copy_info", UI_MENU_COPY_INFO, UI_MENU_COPY_INFO_DESC,
                   action_value(copy_note, UI_MENU_COPY_INFO_DONE))) {
        static char text[16384];
        action_done(copy_note, sysinfo_text(text, sizeof text) > 0 && plat_clipboard_set(text));
    }
    bool ask = opt_button("##reset", UI_MENU_RESET, UI_MENU_RESET_DESC);
    opt_end();
    if (ask) ImGui::OpenPopup("##reset_confirm");   // at the level BeginPopupModal looks it up

    // the confirmation, over the menu; Cancel has the cursor first
    ImGui::SetNextWindowPos(ImGui::GetMainViewport()->GetCenter(), ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    if (ImGui::BeginPopupModal("##reset_confirm", nullptr,
                               ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize)) {
        g_modal = true;
        ImGui::TextUnformatted(menu_text(UI_MENU_RESET_CONFIRM));
        ImGui::Spacing();
        const char *yes = menu_text(UI_MENU_RESET_YES), *no = menu_text(UI_MENU_RESET_NO);
        const ImGuiStyle &st = ImGui::GetStyle();
        float bw = fmaxf(ImGui::CalcTextSize(yes).x, ImGui::CalcTextSize(no).x) + st.FramePadding.x * 4;
        bool close = false;
        if (ImGui::Button(no, ImVec2(bw, 0))) close = true;
        if (ImGui::IsWindowAppearing()) ImGui::SetItemDefaultFocus();
        ImGui::SameLine();
        if (ImGui::Button(yes, ImVec2(bw, 0))) {
            reset_all();
            close = true;
        }
        if (ImGui::IsKeyPressed(ImGuiKey_Escape, false) || ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false))
            close = true;
        if (close) {
            ImGui::CloseCurrentPopup();
            opt_focus_key("##reset");   // back on the row it came from
        }
        ImGui::EndPopup();
    }
}

static const UiTextId kTabNames[TAB_COUNT] = {UI_MENU_TAB_SCREEN,   UI_MENU_TAB_GRAPHICS, UI_MENU_TAB_GAME,
                                              UI_MENU_TAB_SOUND,    UI_MENU_TAB_CONTROLS, UI_MENU_TAB_AMIIBO,
                                              UI_MENU_TAB_MENU,     UI_MENU_TAB_ADVANCED, UI_MENU_TAB_MODS,
                                              UI_MENU_TAB_CHEATS};
static int g_tab;               // the tab shown
static int g_tab_request = -1;  // select this tab at the next layout; -1 none
static int g_focus_page = -1;   // this tab takes the cursor back to its last row once shown; -1 none

// A row of another tab: that tab opens with the row under the cursor.
static void go_to(int tab, const char *key) {
    g_tab_request = tab;
    opt_focus_key(key);
}

// ---- Mods: the mods folder (mods.c) with switches and the load order, then the port's own patches. The folder was
// read at start; the rows change the order and switches for the next start.
static void mods_builtin_rows(void) {
    opt_group(UI_MENU_MODS_BUILTIN);
    char fps[64], res[64];
    const char *lim = cfg_value("TOTK_FPS_LIMIT");
    if (!strcmp(lim, "display")) snprintf(fps, sizeof fps, "%s", menu_text(UI_MENU_FPS_DISPLAY));
    else snprintf(fps, sizeof fps, "%s FPS", lim);
    if (opt_button("##mods_fps60", UI_MENU_MODS_FPS60, UI_MENU_MODS_FPS60_DESC, fps)) go_to(TAB_SCREEN, "TOTK_FPS_LIMIT");
    int w = 0, h = 0;
    sscanf(cfg_value("TOTK_OUTPUT_RES"), "%dx%d", &w, &h);
    snprintf(res, sizeof res, "%d × %d", w, h);   // U+00D7, as row_output_res shows it
    if (opt_button("##mods_res", UI_MENU_MODS_RES, UI_MENU_MODS_RES_DESC, res)) go_to(TAB_SCREEN, "TOTK_OUTPUT_RES");
    opt_toggle("TOTK_REALTIME", UI_MENU_REALTIME, UI_MENU_REALTIME_DESC);
    opt_toggle("TOTK_CLOTH_REALTIME", UI_MENU_CLOTH_REALTIME, UI_MENU_CLOTH_REALTIME_DESC);
    opt_toggle("TOTK_HIGHFPS_FIX", UI_MENU_HIGHFPS_FIX, UI_MENU_HIGHFPS_FIX_DESC);
    opt_toggle("TOTK_CLIMB_FIX", UI_MENU_CLIMB_FIX, UI_MENU_CLIMB_FIX_DESC);
    static const UiTextId rebuild[] = {UI_MENU_AUTO, UI_MENU_OFF};   // auto|off
    opt_choice("TOTK_MODS_REBUILD", UI_MENU_MODS_REBUILD, rebuild, 2, UI_MENU_MODS_REBUILD_DESC);
    opt_button("##mods_quickmenu", UI_MENU_MODS_QUICKMENU, UI_MENU_MODS_QUICKMENU_DESC,
               menu_text(romfs_patches_loaded() ? UI_MENU_ON : UI_MENU_OFF));
}

static void tab_mods(float scale) {
    opt_begin("##mods", scale);
    opt_group(UI_MENU_MODS_INSTALLED);
    int n = mods_count();
    if (!n) opt_text(UI_MENU_MODS_NONE);
    const char *after = mods_changed() ? menu_text(UI_MENU_AFTER_RESTART) : nullptr;
    for (int i = 0; i < n; i++) {
        const ModInfo *m = mods_at(i);
        char id[32], desc[4096];
        snprintf(id, sizeof id, "##mod%d", i);
        char over[2048] = "", other[512] = "";
        // what it won or lost to another mod, files, data and code alike (the conflict table, as at start)
        static const UiTextId lost[MOD_PARTS] = {UI_MENU_MODS_OVERRIDDEN, UI_MENU_MODS_DATA_OVERRIDDEN,
                                                 UI_MENU_MODS_CODE_OVERRIDDEN},
                              won[MOD_PARTS] = {UI_MENU_MODS_OVERRIDES_FILES, UI_MENU_MODS_OVERRIDES_DATA,
                                                UI_MENU_MODS_OVERRIDES_CODE};
        for (int c = 0; c < mods_conflict_count(); c++) {
            const ModConflict *e = mods_conflict_at(c);
            bool lose = e->loser == m->id;
            if (!lose && e->winner != m->id) continue;
            const ModInfo *them = mods_by_id(lose ? e->winner : e->loser);
            if (!them) continue;
            size_t at = strlen(over);
            if (at) at += (size_t)snprintf(over + at, sizeof over - at, "\n\n");
            if (at < sizeof over)
                snprintf(over + at, sizeof over - at, menu_text(lose ? lost[e->part] : won[e->part]), e->count,
                         them->name);
        }
        if (m->other_version) snprintf(other, sizeof other, menu_text(UI_MENU_MODS_OTHER_VERSION), m->other_version);
        char cheat[256] = "";
        if (m->kind & MOD_CHEATS) {   // its cheats as read at start, or the file they come from
            int count = 0;
            for (int j = 0; j < cheats_count(); j++)
                count += !strcmp(cheats_info(j)->mod, m->name) && cheats_info(j)->kind != CHEAT_HEADING;
            if (count) snprintf(cheat, sizeof cheat, menu_text(UI_MENU_MODS_CHEATS), count);
            else snprintf(cheat, sizeof cheat, menu_text(UI_MENU_MODS_CHEATS_FILE), cheats_file());
        }
        char code[512] = "", problem[768] = "", skipped[512] = "", left[512] = "", plugin[512] = "";
        if (m->plugin_off[0])   // its plugin's start differed from the build (plugin_init.c)
            snprintf(plugin, sizeof plugin, menu_text(UI_MENU_MODS_PLUGIN_OFF), m->plugin_off);
        else if (m->plugin_hooks && m->problem == MOD_OK)
            snprintf(plugin, sizeof plugin, menu_text(UI_MENU_MODS_PLUGIN_ON), m->plugin_hooks);
        else if (m->plugin_note[0] && m->problem != MOD_PLUGIN)   // used without its code: the refusal stays visible
            snprintf(plugin, sizeof plugin, menu_text(UI_MENU_MODS_PLUGIN_REFUSED), m->plugin_file, m->plugin_note);
        if (m->code[0] && m->problem != MOD_PLUGIN)   // used without its code
            snprintf(skipped, sizeof skipped, menu_text(UI_MENU_MODS_CODE_SKIPPED), m->code);
        if (m->unsupported && m->problem != MOD_EXEFS_UNSUPPORTED)
            snprintf(left, sizeof left, menu_text(UI_MENU_MODS_EXEFS_SKIPPED), m->unsupported, m->note);
        if (m->nsets && m->overrides[0])
            snprintf(code, sizeof code, menu_text(UI_MENU_MODS_REPLACES_BUILTIN), m->nsets, m->overrides);
        else if (m->nsets || m->ndata)
            snprintf(code, sizeof code, menu_text(UI_MENU_MODS_EXEFS_ON), m->nsets + m->ndata);
        switch (m->problem) {
        case MOD_EMPTY: snprintf(problem, sizeof problem, "%s", menu_text(UI_MENU_MODS_EMPTY)); break;
        case MOD_PLUGIN:
            if (m->plugin_note[0]) {   // the build refused its plugin, and says why
                int n = snprintf(problem, sizeof problem, menu_text(UI_MENU_MODS_PLUGIN_REFUSED), m->plugin_file,
                                 m->plugin_note);
                if (n >= 0 && n < (int)sizeof problem)
                    snprintf(problem + n, sizeof problem - n, " %s", menu_text(UI_MENU_MODS_PLUGIN_STAYS_OFF));
            } else {
                snprintf(problem, sizeof problem, "%s", menu_text(UI_MENU_MODS_SUBSDK));
            }
            break;
        case MOD_EXEFS_LATER: snprintf(problem, sizeof problem, "%s", menu_text(UI_MENU_MODS_EXEFS_LATER)); break;
        case MOD_EXEFS_UNSUPPORTED:
            snprintf(problem, sizeof problem, menu_text(UI_MENU_MODS_EXEFS_UNSUPPORTED), m->note);
            break;
        case MOD_EXEFS_OTHER: snprintf(problem, sizeof problem, "%s", menu_text(UI_MENU_MODS_EXEFS_OTHER)); break;
        case MOD_BAD_NAME: snprintf(problem, sizeof problem, "%s", menu_text(UI_MENU_MODS_BAD_NAME)); break;
        default: break;
        }
        int k = snprintf(desc, sizeof desc, menu_text(UI_MENU_MODS_ROW_DESC), m->replaced, m->added);
        const char *parts[] = {over, other, cheat, code, plugin, skipped, left, problem,
                               menu_text(UI_MENU_MODS_MOVE_HINT)};
        for (const char *part : parts)
            if (*part && k >= 0 && k < (int)sizeof desc) k += snprintf(desc + k, sizeof desc - k, "\n\n%s", part);
        // the impact note every description ends with; a mod's is appended here, after its dynamic parts
        if (k >= 0 && k < (int)sizeof desc)
            snprintf(desc + k, sizeof desc - k, "\n%s",
                     !strcmp(menu_text_lang(), "es")
                         ? "Estabilidad: un mod puede bajar el rendimiento o colgar el juego; si algo falla, apaga "
                           "los últimos que activaste."
                         : "Stability: a mod can lower performance or hang the game; if something breaks, turn off "
                           "the ones you enabled last.");
        const char *note = m->enabled && m->problem != MOD_OK ? menu_text(UI_MENU_MODS_UNUSED) : after;
        int s = opt_text_row(id, m->name, menu_text(m->enabled ? UI_MENU_ON : UI_MENU_OFF), note, desc, true);
        if (s == 2 || s == -1 || s == 1) {
            mods_set_enabled(i, !m->enabled);
            opt_save_soon();
        } else if ((s == 3 && i > 0) || (s == 4 && i + 1 < n)) {
            int to = s == 3 ? i - 1 : i + 1;
            mods_move(i, to - i);
            snprintf(id, sizeof id, "##mod%d", to);
            opt_focus_key(id);   // the cursor follows the mod
            opt_save_soon();
            continue;   // m is the moved mod's neighbour now; its switch row comes next frame
        }
        // under a mod with code the port cannot run (a code module, an ExeFS patch file it cannot apply): its switch
        // "use without its code"; mods_without_code = 1 holds it on for every mod
        if (m->code[0] || m->unsupported) {
            char nid[32], label[320];
            snprintf(nid, sizeof nid, "##modnc%d", i);
            snprintf(label, sizeof label, menu_text(UI_MENU_MODS_WITHOUT_CODE), m->name);
            bool all = cfg_bool("TOTK_MODS_WITHOUT_CODE") != 0;
            if (all) opt_disable_next(UI_MENU_MODS_WITHOUT_CODE_ALL);
            if (opt_toggle_text(nid, label, menu_text(UI_MENU_MODS_WITHOUT_CODE_DESC), all || m->no_code) && !all) {
                mods_set_no_code(i, !m->no_code);
                opt_save_soon();
            }
        }
    }
    bool rebuild =
        cheats_rebuild_pending() && opt_button("##restart", UI_MENU_CHEATS_REBUILD, UI_MENU_CHEATS_REBUILD_DESC);
    static uint64_t open_failed;   // plat_now_ns until which the button says it failed
    if (opt_button("##mods_open", UI_MENU_MODS_OPEN, UI_MENU_MODS_OPEN_DESC,
                   plat_now_ns() < open_failed ? menu_text(UI_MENU_ACTION_FAILED) : "")) {
        bool ok = mods_dir()[0] != 0;
        if (ok) plat_file_mkdir_p(mods_dir());
        if (!ok || !plat_open_folder(mods_dir())) open_failed = plat_now_ns() + 3000000000ull;
    }
    mods_builtin_rows();
    opt_end();
    if (rebuild) {
        restart_rebuild = true;
        ImGui::OpenPopup("##restart_confirm");
    }
    restart_confirm();
}

// ---- the window: title, the section sidebar (L / R or Q / E switch, click selects), the search box, the page,
// the description bar and the bottom row with the shortcuts, "Continue", "Restart" and "Quit game". B and Esc
// close it; while the search box has the keyboard they clear it first.
static char g_search[128];
static const char *const kPageIds[TAB_COUNT] = {"##screen", "##graphics", "##game",     "##sound",   "##controls",
                                                "##amiibo", "##menu",     "##advanced", "##mods",    "##cheats"};

// Presentation (TOTK_MENU_STYLE): herencia = the centred Control + Herencia window with borderless top
// tabs and a sliding gold/steel underline; sidebar = a
// full-height panel docked left with the sections as chips on top, like ReShade's overlay; nvidia = a centred
// overlay with a narrow navigation rail and a green accent, like the NVIDIA overlay. TOTK_MENU_ANIM fades and
// slides the window in and out (closing keeps laying out, disabled, until the fade ends) and cross-fades tabs.
enum { STYLE_HERENCIA, STYLE_SIDEBAR, STYLE_NVIDIA };
static float g_menu_anim;        // 0 closed, 1 open; eased in layout_menu
extern "C" int menu_closing(void) {
    return !g_open.load(std::memory_order_relaxed) && g_menu_anim > 0.001f &&
           cfg_bool("TOTK_MENU_ANIM") != 0;
}
static float g_tab_anim = 1;     // 0 at a tab switch, 1 settled
static float g_nav_pos;          // the active section's indicator, eased toward g_tab (vertical styles)
static float g_tab_line_x = -1, g_tab_line_w;   // Herencia top-tab underline, eased toward the active label
static int menu_style(void) {
    const char *v = cfg_value("TOTK_MENU_STYLE");
    return !strcmp(v, "sidebar") ? STYLE_SIDEBAR : !strcmp(v, "nvidia") ? STYLE_NVIDIA : STYLE_HERENCIA;
}
static float ease01(float t) { t = t < 0 ? 0 : t > 1 ? 1 : t; return t * t * (3 - 2 * t); }

static void layout_menu(uint32_t w, uint32_t h, float scale, const updates::State &u, bool closing) {
    const int style = menu_style();
    const bool anim = cfg_bool("TOTK_MENU_ANIM") != 0;
    // Real elapsed time, not ImGui's DeltaTime: DeltaTime is capped and only advances on presents,
    // so after closing, a guest that takes a second to present again left menu pieces on screen.
    // A linear rate over ~180 ms also always finishes, where the old exponential crawl lingered.
    static uint64_t last_anim_ns;
    static int last_closing = -1;
    uint64_t now_ns = plat_now_ns();
    // a direction change starts a fresh animation: the idle time before it is not animation time
    float dt = last_anim_ns && (int)closing == last_closing ? (float)((now_ns - last_anim_ns) / 1e9)
                                                             : 1.0f / 60;
    last_anim_ns = now_ns;
    last_closing = closing;
    dt = dt < 0 ? 0 : dt > 0.25f ? 0.25f : dt;
    if (!anim) g_menu_anim = closing ? 0 : 1, g_tab_anim = 1;
    else {
        float step = dt / 0.20f;
        g_menu_anim = closing ? fmaxf(0.0f, g_menu_anim - step) : fminf(1.0f, g_menu_anim + step);
        g_tab_anim = fminf(1.0f, g_tab_anim + dt / 0.22f);
    }
    const float e = ease01(g_menu_anim);
    menu_fade() = e;   // hand-drawn colours fade with the window (menu_theme.h)
    const int dim = (int)((style == STYLE_SIDEBAR ? 90 : style == STYLE_NVIDIA ? 165 : 140) * e);
    ImGui::GetBackgroundDrawList()->AddRectFilled(ImVec2(0, 0), ImVec2((float)w, (float)h), IM_COL32(0, 0, 0, dim));
    float ww, wh;
    ImVec2 pos;
    if (style == STYLE_SIDEBAR) {
        ww = fminf(w * 0.96f, fmaxf(620 * scale, fminf(w * 0.46f, 980 * scale))), wh = (float)h;
        pos = ImVec2(ww * 0.5f - (1 - e) * ww * 0.45f, h * 0.5f);   // slides in from the left edge
    } else if (style == STYLE_NVIDIA) {
        ww = fminf(w * 0.80f, 1280 * scale), wh = fminf(h * 0.84f, 820 * scale);
        pos = ImVec2(w * 0.5f, h * 0.5f + (1 - e) * 20 * scale);
    } else {
        ww = fminf(w * 0.92f, 1480 * scale), wh = fminf(h * 0.88f, 860 * scale);
        pos = ImVec2(w * 0.5f, h * 0.5f + (1 - e) * 28 * scale);   // rises a hair as it fades in
    }
    ImGui::PushStyleVar(ImGuiStyleVar_Alpha, e);
    ImGui::SetNextWindowPos(pos, ImGuiCond_Always, ImVec2(0.5f, 0.5f));
    ImGui::SetNextWindowSize(ImVec2(ww, wh), ImGuiCond_Always);
    ImGui::Begin("##menu", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_NoMove |
                                        ImGuiWindowFlags_NoSavedSettings);
    const ImGuiStyle &st = ImGui::GetStyle();
    ImDrawList *dl = ImGui::GetWindowDrawList();
    float fs = ImGui::GetFontSize();

    // header: the title in Playfair, the port version and the game update in mono at the right
    if (menu_font_title()) ImGui::PushFont(menu_font_title());
    ImGui::TextUnformatted(menu_text(UI_MENU_TITLE));
    if (menu_font_title()) ImGui::PopFont();
    char game[16], version[96];
    snprintf(game, sizeof game, "%d.%d.%d", rt_game_version / 100, rt_game_version / 10 % 10, rt_game_version % 10);
    snprintf(version, sizeof version, menu_text(UI_MENU_VERSION), rt_port_version, game);
    if (menu_font_mono()) ImGui::PushFont(menu_font_mono());
    ImGui::SameLine(ImGui::GetWindowWidth() - st.WindowPadding.x - ImGui::CalcTextSize(version).x);
    ImGui::TextDisabled("%s", version);
    if (menu_font_mono()) ImGui::PopFont();
    ImGui::Separator();
    if (style == STYLE_NVIDIA) {   // the overlay's green rule under the header
        ImVec2 wp = ImGui::GetWindowPos();
        float ly = wp.y + ImGui::GetCursorPosY() - st.ItemSpacing.y * 0.5f;
        dl->AddRectFilled(ImVec2(wp.x, ly), ImVec2(wp.x + ImGui::GetWindowWidth(), ly + 2 * scale),
                          menu_faded(IM_COL32(118, 185, 0, 255)));
    }

    bool typing = !closing && ImGui::GetIO().WantTextInput;
    bool installing = g_installing.load();
    ImGui::BeginDisabled(installing || closing);   // the closing fade takes no input
    int step = closing || installing || g_modal || binds_modal() || typing ? 0
             : ImGui::IsKeyPressed(ImGuiKey_GamepadR1, false) || ImGui::IsKeyPressed(ImGuiKey_E, false) ? 1
             : ImGui::IsKeyPressed(ImGuiKey_GamepadL1, false) || ImGui::IsKeyPressed(ImGuiKey_Q, false) ? -1
                                                                                                         : 0;
    g_modal = false;   // each open confirmation sets it again, including the footer on any tab
    if (step) g_tab_request = (g_tab + step + TAB_COUNT) % TAB_COUNT;
    if (g_tab_request >= 0) {
        if (g_tab_request != g_tab) g_tab_anim = 0;
        g_tab = g_tab_request;
        g_focus_page = g_tab_request;   // the new page takes the cursor back to its last row
        g_tab_request = -1;
    }

    // the heights the page leaves free: the description bar and the bottom row
    float desc_h = fs * (style == STYLE_HERENCIA ? 3.25f : 5.6f),
          foot_h = ImGui::GetFrameHeight() + st.ItemSpacing.y * 2;
    opt_reserve_bottom(desc_h + foot_h + st.ItemSpacing.y);

    float body_y = ImGui::GetCursorPosY();
    float body_h = ImGui::GetContentRegionAvail().y - desc_h - foot_h - st.ItemSpacing.y;
    float content_x, content_y = body_y;
    ImVec2 win = ImGui::GetWindowPos();
    if (style == STYLE_HERENCIA) {
        // Control-style top tabs: text only, no chip borders, one gold/steel underline that slides to the
        // active label. Focus changes first; the underline only chases it (180-260 ms, never blocking
        // input). The ten current sections stay until the six-section phase; L/R and Q/E still switch.
        float avail_w = ImGui::GetWindowWidth() - st.WindowPadding.x * 2;
        float widths[TAB_COUNT], total_w = 0;
        for (int k = 0; k < TAB_COUNT; k++) {
            widths[k] = ImGui::CalcTextSize(menu_text(kTabNames[k])).x;
            total_w += widths[k];
        }
        float gap = TAB_COUNT > 1 ? (avail_w - total_w) / (float)(TAB_COUNT - 1) : 0;
        gap = fminf(30 * scale, fmaxf(10 * scale, gap));
        float tab_h = fs * 1.75f;
        float x = st.WindowPadding.x;
        float active_x = x, active_w = widths[g_tab];
        for (int k = 0; k < TAB_COUNT; k++) {
            ImGui::SetCursorPos(ImVec2(x, body_y));
            ImVec2 p = ImGui::GetCursorScreenPos();
            ImGui::PushID(k);
            ImGui::PushStyleColor(ImGuiCol_NavCursor, ImVec4(0, 0, 0, 0));
            bool clicked = ImGui::InvisibleButton("##section", ImVec2(widths[k], tab_h),
                                                  ImGuiButtonFlags_EnableNav);
            ImGui::PopStyleColor();
            bool hov = ImGui::IsItemHovered(), foc = ImGui::IsItemFocused();
            if (clicked && k != g_tab) {
                g_tab = k;
                g_focus_page = k;
                g_tab_anim = 0;
            }
            if (k == g_tab) active_x = x, active_w = widths[k];
            dl->AddText(ImVec2(p.x, p.y + (tab_h - fs) * 0.38f),
                        k == g_tab ? menu_pal().fg : hov || foc ? menu_pal().accent : menu_pal().dim,
                        menu_text(kTabNames[k]));
            if (k == TAB_GAME && u.phase == updates::Available)
                dl->AddCircleFilled(ImVec2(p.x + widths[k] + 7 * scale, p.y + tab_h * 0.34f), 0.20f * fs,
                                    menu_pal().accent);
            int modified = opt_page_modified(kPageIds[k]);
            if (modified > 0) {
                char count[16];
                snprintf(count, sizeof count, "%d", modified);
                ImFont *mono = menu_font_mono() ? menu_font_mono() : ImGui::GetFont();
                dl->AddText(mono, fs * 0.72f, ImVec2(p.x + widths[k] + 5 * scale, p.y + 2 * scale),
                            menu_pal().accent, count);
            }
            ImGui::PopID();
            x += widths[k] + gap;
        }
        if (g_tab_line_x < 0 || !anim) g_tab_line_x = active_x, g_tab_line_w = active_w;
        else {
            float k = fminf(1.0f, dt * 14.0f);   // settles in roughly 200 ms at any refresh rate
            g_tab_line_x += (active_x - g_tab_line_x) * k;
            g_tab_line_w += (active_w - g_tab_line_w) * k;
            if (fabsf(g_tab_line_x - active_x) < 0.5f * scale) g_tab_line_x = active_x;
            if (fabsf(g_tab_line_w - active_w) < 0.5f * scale) g_tab_line_w = active_w;
        }
        dl->AddRectFilled(ImVec2(win.x + g_tab_line_x, win.y + body_y + tab_h - 3 * scale),
                          ImVec2(win.x + g_tab_line_x + g_tab_line_w, win.y + body_y + tab_h),
                          menu_pal().accent, 1.5f * scale);
        dl->AddLine(ImVec2(win.x + st.WindowPadding.x, win.y + body_y + tab_h),
                    ImVec2(win.x + ImGui::GetWindowWidth() - st.WindowPadding.x, win.y + body_y + tab_h),
                    menu_pal().border, 1.0f);
        content_x = st.WindowPadding.x;
        content_y = body_y + tab_h + st.ItemSpacing.y;
        body_h -= tab_h + st.ItemSpacing.y;
        g_nav_pos = (float)g_tab;
    } else if (style == STYLE_SIDEBAR) {
        // ReShade-like: the sections as chips across the top of the side panel, five to a row; the page takes
        // the panel's whole width under them. A click or A on a chip selects it; the modified counter rides
        // after the label.
        const int per_row = 5;
        float chip_gap = 6 * scale;
        float chip_w = (ImGui::GetWindowWidth() - st.WindowPadding.x * 2 - chip_gap * (per_row - 1)) / per_row;
        float chip_h = fs * 1.9f;
        int rows = (TAB_COUNT + per_row - 1) / per_row;
        for (int k = 0; k < TAB_COUNT; k++) {
            float cx = st.WindowPadding.x + (k % per_row) * (chip_w + chip_gap);
            float cy = body_y + (k / per_row) * (chip_h + chip_gap);
            ImGui::SetCursorPos(ImVec2(cx, cy));
            ImVec2 p = ImGui::GetCursorScreenPos();
            ImGui::PushID(k);
            ImGui::PushStyleColor(ImGuiCol_NavCursor, ImVec4(0, 0, 0, 0));
            bool clicked = ImGui::InvisibleButton("##section", ImVec2(chip_w, chip_h), ImGuiButtonFlags_EnableNav);
            ImGui::PopStyleColor();
            bool hov = ImGui::IsItemHovered(), foc = ImGui::IsItemFocused();
            if (clicked && k != g_tab) {
                g_tab = k;
                g_focus_page = k;
                g_tab_anim = 0;
            }
            if (k == g_tab) dl->AddRectFilled(p, ImVec2(p.x + chip_w, p.y + chip_h), menu_pal().surface2, 5 * scale);
            else if (hov || foc) dl->AddRectFilled(p, ImVec2(p.x + chip_w, p.y + chip_h), menu_pal().card, 5 * scale);
            if (k == g_tab)
                dl->AddRectFilled(ImVec2(p.x + 6 * scale, p.y + chip_h - 3 * scale),
                                  ImVec2(p.x + chip_w - 6 * scale, p.y + chip_h - 1 * scale), menu_pal().accent, 1.0f);
            const char *label = menu_text(kTabNames[k]);
            float tw = ImGui::CalcTextSize(label).x;
            dl->AddText(ImVec2(p.x + fmaxf(6 * scale, (chip_w - tw) * 0.5f), p.y + (chip_h - fs) * 0.5f),
                        k == g_tab ? menu_pal().fg : menu_pal().dim, label);
            if (k == TAB_GAME && u.phase == updates::Available)
                dl->AddCircleFilled(ImVec2(p.x + chip_w - 10 * scale, p.y + 10 * scale), 0.22f * fs,
                                    menu_faded(IM_COL32(236, 194, 84, 255)));
            int modified = opt_page_modified(kPageIds[k]);
            if (modified > 0) {
                char count[16];
                snprintf(count, sizeof count, "%d", modified);
                ImFont *mono = menu_font_mono() ? menu_font_mono() : ImGui::GetFont();
                dl->AddText(mono, fs * 0.8f, ImVec2(p.x + 6 * scale, p.y + 4 * scale), menu_pal().accent, count);
            }
            ImGui::PopID();
        }
        float chips_h = rows * chip_h + (rows - 1) * chip_gap;
        content_x = st.WindowPadding.x;
        content_y = body_y + chips_h + st.ItemSpacing.y * 2;
        body_h -= chips_h + st.ItemSpacing.y * 2;
        g_nav_pos = (float)g_tab;
    } else {
        // sidebar: drawn in this window, not a child, so the page rows stay a direct NavFlattened child and the
        // D-pad keeps its moves (the old tab bar's reason, kept). The active item carries the accent bar (green
        // in the NVIDIA style) and its modified counter in mono; a click or A on an item selects it. The items
        // share the body's height: at their full height the sections ran past it and the last one (Cheats)
        // stood cut by the description bar, so the step shrinks to fit and every section stays whole above it.
        float side_w = (style == STYLE_NVIDIA ? 208 : 248) * scale;
        float side_step = fminf(fs * 2.1f + 8 * scale, body_h / (float)TAB_COUNT);
        // the active indicator glides between sections instead of jumping
        g_nav_pos += ((float)g_tab - g_nav_pos) * (anim ? fminf(1.0f, dt * 14.0f) : 1.0f);
        if (fabsf(g_nav_pos - (float)g_tab) < 0.01f) g_nav_pos = (float)g_tab;
        {
            ImVec2 p(win.x + st.WindowPadding.x, win.y + body_y + g_nav_pos * side_step);
            float iw = side_w - 16 * scale, ih = side_step - 8 * scale;
            dl->AddRectFilled(p, ImVec2(p.x + iw, p.y + ih), menu_pal().surface2, 5 * scale);
            dl->AddRectFilled(ImVec2(p.x, p.y + 6 * scale), ImVec2(p.x + 3 * scale, p.y + ih - 6 * scale),
                              style == STYLE_NVIDIA ? menu_faded(IM_COL32(118, 185, 0, 255)) : menu_pal().accent,
                              1.5f * scale);
        }
        for (int k = 0; k < TAB_COUNT; k++) {
            ImGui::SetCursorPos(ImVec2(st.WindowPadding.x, body_y + k * side_step));
            ImVec2 p = ImGui::GetCursorScreenPos();
            float iw = side_w - 16 * scale, ih = side_step - 8 * scale;
            ImGui::PushID(k);
            ImGui::PushStyleColor(ImGuiCol_NavCursor, ImVec4(0, 0, 0, 0));
            bool clicked = ImGui::InvisibleButton("##section", ImVec2(iw, ih), ImGuiButtonFlags_EnableNav);
            ImGui::PopStyleColor();
            bool hov = ImGui::IsItemHovered(), foc = ImGui::IsItemFocused();
            if (clicked && k != g_tab) {
                g_tab = k;
                g_focus_page = k;
                g_tab_anim = 0;
            }
            if (k != g_tab && (hov || foc))
                dl->AddRectFilled(p, ImVec2(p.x + iw, p.y + ih), menu_pal().card, 5 * scale);
            dl->AddText(ImVec2(p.x + 18 * scale, p.y + (ih - fs) * 0.5f),
                        k == g_tab ? menu_pal().fg : menu_pal().dim,
                        menu_text(kTabNames[k]));
            if (k == TAB_GAME && u.phase == updates::Available)   // the update badge, gold as upstream's tab dot
                dl->AddCircleFilled(ImVec2(p.x + iw - 14 * scale, p.y + ih * 0.5f), 0.22f * fs,
                                    menu_faded(IM_COL32(236, 194, 84, 255)));
            int modified = opt_page_modified(kPageIds[k]);
            if (modified > 0) {
                char count[16];
                snprintf(count, sizeof count, "%d", modified);
                ImFont *mono = menu_font_mono() ? menu_font_mono() : ImGui::GetFont();
                float cw = mono->CalcTextSizeA(fs * 0.85f, FLT_MAX, 0, count).x;
                dl->AddText(mono, fs * 0.85f, ImVec2(p.x + iw - 12 * scale - cw, p.y + (ih - fs * 0.85f) * 0.5f),
                            menu_pal().accent, count);
            }
            ImGui::PopID();
        }
        // the sidebar's rule
        dl->AddLine(ImVec2(win.x + st.WindowPadding.x + side_w, win.y + body_y),
                    ImVec2(win.x + st.WindowPadding.x + side_w, win.y + body_y + body_h), menu_pal().border, 1.0f);
        content_x = st.WindowPadding.x + side_w + 24 * scale;
    }

    // content: the search box over the page. "/" focuses it; typing filters the page's rows by label.
    ImGui::SetCursorPos(ImVec2(content_x, content_y));
    ImGui::SetNextItemWidth(ImGui::GetWindowWidth() - content_x - st.WindowPadding.x);
    if (!typing && !closing && !g_modal && ImGui::IsKeyPressed(ImGuiKey_Slash, false)) ImGui::SetKeyboardFocusHere();
    ImGui::InputTextWithHint("##search", menu_text(UI_MENU_SEARCH), g_search, sizeof g_search);
    opt_set_filter(g_search);
    // the page cross-fades and settles from the right on a tab switch (TOTK_MENU_ANIM)
    const float tab_e = ease01(g_tab_anim);
    ImGui::SetCursorPos(ImVec2(content_x + (1 - tab_e) * 14 * scale,
                               content_y + ImGui::GetFrameHeight() + st.ItemSpacing.y));
    // PushStyleVar sustituye el alfa, no lo multiplica: hay que anidarlo a mano sobre el alfa vigente
    // (e al abrir/cerrar, e*DisabledAlpha si BeginDisabled está activo), o el contenido de la pestaña
    // —barra de scroll incluida— queda más opaco que el resto de la ventana durante el fundido.
    ImGui::PushStyleVar(ImGuiStyleVar_Alpha, ImGui::GetStyle().Alpha * tab_e);
    menu_fade() = e * tab_e;
    if (g_focus_page == g_tab) {
        opt_focus_first();
        g_focus_page = -1;
    }
    switch (g_tab) {
    case TAB_SCREEN: tab_screen(scale); break;
    case TAB_GRAPHICS: tab_graphics(scale); break;
    case TAB_GAME: tab_game(scale, u); break;
    case TAB_MODS: tab_mods(scale); break;
    case TAB_SOUND: tab_sound(scale); break;
    case TAB_CONTROLS: tab_controls(scale); break;
    case TAB_AMIIBO: tab_amiibo(scale); break;
    case TAB_MENU: tab_menu(scale); break;
    case TAB_CHEATS:
        if (tab_cheats(scale)) {
            restart_rebuild = true;
            ImGui::OpenPopup("##restart_confirm");
        }
        restart_confirm();
        break;
    case TAB_ADVANCED: tab_advanced(scale); break;
    }
    ImGui::PopStyleVar();
    menu_fade() = e;

    // the description bar: the focused or hovered row's description, always visible, over a rule
    float desc_y = ImGui::GetWindowHeight() - st.WindowPadding.y - foot_h - desc_h;
    dl->AddLine(ImVec2(win.x + st.WindowPadding.x, win.y + desc_y - st.ItemSpacing.y * 0.5f),
                ImVec2(win.x + ImGui::GetWindowWidth() - st.WindowPadding.x, win.y + desc_y - st.ItemSpacing.y * 0.5f),
                menu_pal().border, 1.0f);
    // the description drawn line by line: airier leading than ImGui's text, a gap between paragraphs, and the
    // impact note each description ends with ("Performance: ..." / "Rendimiento: ...") in steel. A description
    // taller than the bar scrolls with the mouse wheel over the bar (a thumb at the right says there is more),
    // so its end and the impact note are always reachable; a new description starts back at the top.
    {
        ImFont *font = ImGui::GetFont();
        float wrap_w = ImGui::GetWindowWidth() - st.WindowPadding.x * 2 - 14 * scale, lead = fs * 1.38f;
        float x = win.x + st.WindowPadding.x, top = win.y + desc_y;
        const char *desc = opt_desc_shown();
        static float scroll;
        static unsigned desc_hash;
        unsigned hash = 2166136261u;
        for (const char *s = desc; *s; s++) hash = (hash ^ (unsigned char)*s) * 16777619u;
        if (hash != desc_hash) {
            desc_hash = hash;
            scroll = 0;
        }
        // one walk of the wrapped lines, measuring when draw is false
        auto walk = [&](float y0, bool draw) {
            float y = y0;
            ImVec4 clip(x, top, x + wrap_w, top + desc_h);
            const char *t = desc;
            while (*t) {
                const char *para_end = strchr(t, '\n');
                if (!para_end) para_end = t + strlen(t);
                bool note = !strncmp(t, "Performance:", 12) || !strncmp(t, "Rendimiento:", 12) ||
                            !strncmp(t, "Stability:", 10) || !strncmp(t, "Estabilidad:", 12) ||
                            !strncmp(t, "Performance and stability:", 26) ||
                            !strncmp(t, "Rendimiento y estabilidad:", 26);
                ImU32 col = note ? menu_pal().desc_note : menu_pal().desc;
                const char *line = t;
                while (line < para_end) {
                    const char *next = font->CalcWordWrapPositionA(1.0f, line, para_end, wrap_w);
                    if (next <= line) next = para_end;
                    if (draw && y + lead > top && y < top + desc_h)
                        dl->AddText(font, fs, ImVec2(x, y), col, line, next, 0, &clip);
                    y += lead;
                    line = next;
                    while (line < para_end && *line == ' ') line++;
                }
                t = *para_end ? para_end + 1 : para_end;
                if (*t == '\n') {   // a blank line in the text: half a line of air
                    y += lead * 0.5f;
                    t++;
                }
            }
            return y - y0;
        };
        float total = walk(top, false);
        float max_scroll = fmaxf(0, total - desc_h);
        ImVec2 mp = ImGui::GetIO().MousePos;
        if (max_scroll > 0 && mp.x >= x && mp.x <= x + wrap_w + 14 * scale && mp.y >= top &&
            mp.y <= top + desc_h)
            scroll -= ImGui::GetIO().MouseWheel * lead;
        scroll = fminf(fmaxf(scroll, 0), max_scroll);
        walk(top - scroll, true);
        if (max_scroll > 0) {   // the thumb: how much of the text the bar shows, and where in it we are
            float tx = x + wrap_w + 8 * scale, th = fmaxf(18 * scale, desc_h * desc_h / total);
            float ty = top + (desc_h - th) * (scroll / max_scroll);
            dl->AddRectFilled(ImVec2(tx, top), ImVec2(tx + 4 * scale, top + desc_h), menu_pal().border,
                              2 * scale);
            dl->AddRectFilled(ImVec2(tx, ty), ImVec2(tx + 4 * scale, ty + th), menu_pal().accent,
                              2 * scale);
        }
    }

    // bottom row: the shortcuts (or the save status) on the left, the three buttons on the right
    float y = ImGui::GetWindowHeight() - st.WindowPadding.y - ImGui::GetFrameHeight();
    ImGui::SetCursorPos(ImVec2(st.WindowPadding.x, y + st.FramePadding.y));
    if (!cfg_last_save_ok())   // stays until a save succeeds; the settings hold for the session
        ImGui::TextColored(ImVec4(0.90f, 0.45f, 0.38f, 1), "%s", menu_text(UI_MENU_SAVE_FAILED));
    else
        ImGui::TextDisabled("%s", menu_text(UI_MENU_SHORTCUTS));
    const char *cont = menu_text(UI_MENU_CONTINUE), *restart = menu_text(UI_MENU_RESTART_YES),
               *quit = menu_text(UI_MENU_QUIT);
    // each button as wide as its label needs (long translations keep the three inside the window)
    float cw = ImGui::CalcTextSize(cont).x + st.FramePadding.x * 4,
          rw = ImGui::CalcTextSize(restart).x + st.FramePadding.x * 4,
          qw = ImGui::CalcTextSize(quit).x + st.FramePadding.x * 4;
    // the footer buttons sink a hair while held and ease back, like the rows (option_rows.cpp)
    static float cont_press, restart_press, quit_press;
    float bdt = ImGui::GetIO().DeltaTime > 0.05f ? 0.05f : ImGui::GetIO().DeltaTime;
    float bk = 1.0f - expf(-14.0f * bdt);
    ImGui::SetCursorPos(ImVec2(ImGui::GetWindowWidth() - st.WindowPadding.x - cw - rw - qw - st.ItemSpacing.x * 2,
                               y + cont_press * 2.0f * scale));
    ImGui::PushStyleColor(ImGuiCol_Button, menu_theme_light() ? ImVec4(0.145f, 0.149f, 0.161f, 1) : ImVec4(0.36f, 0.47f, 0.68f, 1));   // primary, darkened for white text
    ImGui::PushStyleColor(ImGuiCol_ButtonHovered, menu_theme_light() ? ImVec4(0.361f, 0.416f, 0.482f, 1) : ImVec4(0.42f, 0.54f, 0.76f, 1));
    ImGui::PushStyleColor(ImGuiCol_Text, ImVec4(0.97f, 0.98f, 1, 1));
    if (ImGui::Button(cont, ImVec2(cw, 0))) set_open(0);
    cont_press += ((ImGui::IsItemActive() ? 1.0f : 0.0f) - cont_press) * bk;
    ImGui::PopStyleColor(3);
    ImGui::SameLine();
    ImGui::SetCursorPosY(y + restart_press * 2.0f * scale);
    if (ImGui::Button(restart, ImVec2(rw, 0))) {
        restart_rebuild = false;
        ImGui::OpenPopup("##footer_restart");
    }
    restart_press += ((ImGui::IsItemActive() ? 1.0f : 0.0f) - restart_press) * bk;
    ImGui::SameLine();
    ImGui::SetCursorPosY(y + quit_press * 2.0f * scale);
    if (ImGui::Button(quit, ImVec2(qw, 0))) gfx_window_request_close();
    quit_press += ((ImGui::IsItemActive() ? 1.0f : 0.0f) - quit_press) * bk;
    restart_confirm(true);   // the footer Restart confirmation, on any tab
    ImGui::EndDisabled();
    // g_modal was cleared at the top of the frame and each open confirmation set it again (the footer
    // Restart included, on any tab), so Esc/B here only closes the menu when no confirmation is open;
    // while the search box has the keyboard they clear it first instead.
    bool was_modal = closing || g_modal || binds_modal() || installing;
    if (!was_modal && !typing &&
        (ImGui::IsKeyPressed(ImGuiKey_Escape, false) || ImGui::IsKeyPressed(ImGuiKey_GamepadFaceRight, false)))
        set_open(0);
    ImGui::End();
    ImGui::PopStyleVar();   // the open/close fade
    menu_fade() = 1.0f;
}

// a changed setting still waits for its write to totk.ini (opt_save_tick) or for its folders to start (folders_tick)
static int g_save_pending;

// ---- the performance overlay (TOTK_PERF_OVERLAY), in the top right corner. "fps": the frame rate over the presents of
// the last half second. "full": a panel of perfmon.c's numbers, in the style of SavageWindRecomp's perf_overlay_draw
// (menu.mm): the machine's load and temperatures, the frame rate and frame times with a graph, the render thread's waits.
// Off, it costs a cfg_version load per present.
static unsigned g_perf_ver = ~0u;
static int g_perf_mode;                  // 0 off, 1 fps, 2 full
static std::atomic<int> g_perf_save;     // F10 changed the mode: totk.ini is written on the present thread
static uint64_t g_perf_last_ns, g_perf_win_ns, g_perf_max_ns;
static int g_perf_frames;
static char g_perf_text[96];
static double g_perf_drawn, g_perf_shown, g_perf_ms;   // cifras del HUD simple (dibujados/mostrados/ms)
// Pausa del menú: los repeats que re-presentan el último frame no cuentan como frames del juego; mientras
// llegan, la cifra queda congelada tal como estaba y al reanudar se resetea la ventana de medición.
static int g_perf_frozen;
static PerfStats g_perf_frozen_stats;    // cifras de frames del panel completo, congeladas en pausa
static int g_perf_frozen_stats_ok;

// Frame generation shows more pictures than the game draws (vk_backend.c present_pair): the presents a second over the
// last half second while it runs, else 0. The overlay's frame counts stay the frames the game drew. (PR #1089's
// shown_tick, by xellow78-lgtm.)
static double g_shown_fps;
static uint64_t g_shown_t0, g_shown_n0;   // base de la ventana; se resetea al reanudar tras la pausa

static void shown_tick(uint64_t now) {
    uint64_t n = gfx_presents_shown();
    int live = gfx_frame_gen_live();
    if (!live || !g_shown_t0 || now - g_shown_t0 > 2000000000ull) {
        g_shown_t0 = now, g_shown_n0 = n;
        if (!live) g_shown_fps = 0;
    } else if (now - g_shown_t0 >= 500000000ull) {
        g_shown_fps = (double)(n - g_shown_n0) * 1e9 / (double)(now - g_shown_t0);
        g_shown_t0 = now, g_shown_n0 = n;
    }
}

static int perf_mode_of(const char *s) { return !strcmp(s, "full") ? 2 : !strcmp(s, "fps") ? 1 : 0; }

extern "C" void menu_perf_cycle(void) {
    static const char *const modes[] = {"off", "fps", "full"};
    cfg_set("TOTK_PERF_OVERLAY", modes[(perf_mode_of(cfg_value("TOTK_PERF_OVERLAY")) + 1) % 3]);
    g_perf_save.store(1);
}

// The device the game renders on, for perfmon's GPU counters (by LUID), NVML (by name) and ADL (by PCI bus, else
// name); once, before full mode.
static void perf_gpu_once(const MenuTarget *t) {
    static bool done;
    if (done) return;
    done = true;
    uint32_t ne = 0;
    vkEnumerateDeviceExtensionProperties(t->phys, NULL, &ne, NULL);
    VkExtensionProperties *ep = (VkExtensionProperties *)calloc(ne ? ne : 1, sizeof *ep);
    bool has_bus = false;
    if (ep && vkEnumerateDeviceExtensionProperties(t->phys, NULL, &ne, ep) >= 0)
        for (uint32_t i = 0; i < ne && !has_bus; i++) has_bus = !strcmp(ep[i].extensionName, VK_EXT_PCI_BUS_INFO_EXTENSION_NAME);
    free(ep);
    VkPhysicalDevicePCIBusInfoPropertiesEXT bus = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PCI_BUS_INFO_PROPERTIES_EXT};
    VkPhysicalDeviceIDProperties id = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ID_PROPERTIES, has_bus ? &bus : nullptr};
    VkPhysicalDeviceProperties2 p2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &id};
    vkGetPhysicalDeviceProperties2(t->phys, &p2);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(t->phys, &mp);
    uint64_t vram = 0;
    for (uint32_t h = 0; h < mp.memoryHeapCount; h++)
        if (mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) vram += mp.memoryHeaps[h].size;
    perfmon_set_gpu(p2.properties.deviceName, id.deviceLUIDValid ? id.deviceLUID : NULL, has_bus ? (int)bus.pciBus : -1,
                    (float)(vram >> 20));
}

// Solo el modo: corre en cada layout del overlay (también en los repeats de pausa y en la imagen
// generada), para que cambiar TOTK_PERF_OVERLAY o pulsar F10 con el menú abierto surta efecto al momento
// aunque la cifra esté congelada. No cuenta frames.
static void perf_mode_tick(const MenuTarget *t) {
    if (cfg_version() != g_perf_ver) {
        g_perf_ver = cfg_version();
        int m = perf_mode_of(cfg_value("TOTK_PERF_OVERLAY"));
        if (m != g_perf_mode) {
            g_perf_last_ns = 0, g_perf_text[0] = 0, g_perf_drawn = g_perf_shown = g_perf_ms = 0;
            g_perf_frozen_stats_ok = 0;   // la cifra congelada era del modo anterior
            if (m == 2) perf_gpu_once(t);
            perfmon_mode(m);
        }
        g_perf_mode = m;
    }
}

// Cuenta un present. kind es MENU_PERF_GAME (frame del juego) o MENU_PERF_PAUSE_REPEAT (repeat de la pausa
// del menú, gfx_present.c menu_pause_main): el repeat solo congela la cifra —ni suma a la ventana ni toca
// la base de shown, cuyo contador sí incluye los flips de los repeats— y el primer frame del juego tras
// la pausa resetea las ventanas para que el tiempo pausado no entre en ninguna media. La imagen generada
// de frame generation no pasa por aquí: cuenta el frame del juego que la sigue, uno por frame dibujado.
static void perf_tick(uint64_t now, int kind) {
    if (kind == MENU_PERF_PAUSE_REPEAT) {
        g_perf_frozen = 1;
        return;
    }
    if (g_perf_frozen) {
        // Reanudar: ventana nueva desde este frame; el texto y shown quedan como estaban hasta que la
        // ventana nueva se complete, sin caer a cero ni arrastrar el intervalo de la pausa.
        g_perf_frozen = 0;
        g_perf_last_ns = 0;
        g_perf_win_ns = g_perf_max_ns = 0;
        g_perf_frames = 0;
        g_shown_t0 = 0;
        perfmon_reset_frames();
    }
    if (g_perf_mode) shown_tick(now);
    if (g_perf_mode != 1) return;
    uint64_t d = now - g_perf_last_ns;
    if (!g_perf_last_ns || d > 2000000000ull) {   // first frame, or a stall the window should not average in
        g_perf_win_ns = g_perf_max_ns = 0;
        g_perf_frames = 0;
    } else {
        g_perf_win_ns += d;
        g_perf_frames++;
        if (d > g_perf_max_ns) g_perf_max_ns = d;
        if (g_perf_win_ns >= 500000000ull) {
            double drawn = g_perf_frames * 1e9 / g_perf_win_ns;
            g_perf_drawn = drawn, g_perf_shown = g_shown_fps, g_perf_ms = drawn > 0 ? 1000.0 / drawn : 0;
            if (g_shown_fps > 0) snprintf(g_perf_text, sizeof g_perf_text, menu_text(UI_PERF_LINE_FPS_GEN), drawn, g_shown_fps);
            else snprintf(g_perf_text, sizeof g_perf_text, menu_text(UI_PERF_LINE_FPS), drawn);
            g_perf_win_ns = g_perf_max_ns = 0;
            g_perf_frames = 0;
        }
    }
    g_perf_last_ns = now;
}

// Gancho de gfx_present.c present_image, con el lock de present tomado como el resto del overlay.
extern "C" void menu_perf_present(const MenuTarget *t, int kind) {
    perf_mode_tick(t);
    perf_tick(plat_now_ns(), kind);
}

// The panel keeps its width while the numbers change: every column is as wide as the widest text it can show, measured
// on samples of 8s (Roboto's digits share one width), and the numbers are right-aligned in it.
struct PerfCol { UiTextId fmt; float sample; };

static float perf_text_w(UiTextId fmt, float v) {
    char b[64];
    snprintf(b, sizeof b, menu_text(fmt), v);
    return ImGui::CalcTextSize(b).x;
}

// A fixed column as wide as the widest of the formats (with their samples) and labels given.
static void perf_column(const char *id, const PerfCol *cols, int n, const UiTextId *labels = nullptr, int nl = 0) {
    float w = ImGui::CalcTextSize(menu_text(UI_MENU_OV_NONE)).x;
    for (int i = 0; i < n; i++) w = fmaxf(w, perf_text_w(cols[i].fmt, cols[i].sample));
    for (int i = 0; i < nl; i++) w = fmaxf(w, ImGui::CalcTextSize(menu_text(labels[i])).x);
    ImGui::TableSetupColumn(id, ImGuiTableColumnFlags_WidthFixed, w);
}

static void perf_right(const char *s, bool dim) {
    float pad = ImGui::GetContentRegionAvail().x - ImGui::CalcTextSize(s).x;
    if (pad > 0) ImGui::SetCursorPosX(ImGui::GetCursorPosX() + pad);
    if (dim) ImGui::TextDisabled("%s", s);
    else ImGui::TextUnformatted(s);
}

// One cell of the full panel's table: fmt (a catalog format, one number) with v, or "-" when the machine gives none.
static void perf_cell(UiTextId fmt, float v) {
    ImGui::TableNextColumn();
    if (v < 0) return perf_right(menu_text(UI_MENU_OV_NONE), true);
    char b[64];
    snprintf(b, sizeof b, menu_text(fmt), v);
    perf_right(b, false);
}

static void perf_label(UiTextId label, const ImVec4 &c) {
    ImGui::TableNextColumn();
    ImGui::TextColored(c, "%s", menu_text(label));
}

static float perf_gb(float mb) { return mb < 0 ? -1 : mb / 1024; }

// The picture lines: the window, the game image the present shows and the 3D scene it holds (resolution.c), the
// temporal upscaler that scales the scene (vk_dlaa.c) with its mode, how the present scales the image to the window
// (gfx_present.c, the last present), the frame limit, the presentation mode in use and, with frame generation, the
// pictures shown a second.
static void perf_picture(const MenuTarget *t, const ImVec4 &c) {
    unsigned out[2], scene[2];
    res_sizes(out, scene);
    char v[8][64];
    snprintf(v[0], sizeof v[0], menu_text(UI_MENU_OV_FMT_SIZE), t->width, t->height);
    snprintf(v[1], sizeof v[1], menu_text(UI_MENU_OV_FMT_SIZE), (unsigned)t->image_w, (unsigned)t->image_h);
    snprintf(v[2], sizeof v[2], menu_text(UI_MENU_OV_FMT_SCENE), scene[0], scene[1], scene[0] * 100.0 / out[0]);
    if (t->scaler == 2) {
        int s = cfg_int("TOTK_SHARPNESS");
        snprintf(v[3], sizeof v[3], menu_text(UI_MENU_OV_FMT_FSR), s < 0 ? 0 : s > 100 ? 100 : s);
    } else {
        // FSR enlarges only (vk_fsr_record): an image larger than the window is shrunk by the blit even with FSR selected
        int down = t->scaler == 1 && !strcmp(cfg_value("TOTK_UPSCALER"), "fsr") &&
                   (t->image_w > (int)t->width || t->image_h > (int)t->height);
        snprintf(v[3], sizeof v[3], "%s",
                 menu_text(down ? UI_MENU_OV_SCALE_DOWN : t->scaler ? UI_MENU_OV_SCALE_BILINEAR : UI_MENU_OV_SCALE_NONE));
    }
    double hz = frame_step_limit_hz();
    snprintf(v[4], sizeof v[4], "%s", menu_text(UI_MENU_OV_NONE));
    if (hz > 0) snprintf(v[4], sizeof v[4], menu_text(UI_MENU_OV_FPS), hz);
    const char *pm = present_name(gfx_window_present_mode());
    snprintf(v[5], sizeof v[5], "%s", pm ? pm : menu_text(UI_MENU_OV_NONE));
    // the temporal upscaler that ran (vk_dlaa.c: it ran and has not failed) and its mode, after the scene it scales; the
    // line is left out while none runs, so the overlay without one has the same lines as before the setting existed
    int up = vk_upscaler_running();
    if (up) {
        const char *m = cfg_value("TOTK_DLSS");
        UiTextId mt = !strcmp(m, "quality")             ? UI_MENU_DLSS_QUALITY
                    : !strcmp(m, "balanced")            ? UI_MENU_DLSS_BALANCED
                    : !strcmp(m, "performance")         ? UI_MENU_DLSS_PERFORMANCE
                    : !strcmp(m, "ultra_performance") ? UI_MENU_DLSS_ULTRA
                                                        : UI_MENU_DLSS_DLAA;
        snprintf(v[6], sizeof v[6], "%s, %s",
                 menu_text(up == UPSCALER_FSR4   ? UI_MENU_SCENE_UPSCALER_FSR4
                           : up == UPSCALER_FSR3 ? UI_MENU_SCENE_UPSCALER_FSR3
                                                 : UI_MENU_SCENE_UPSCALER_DLSS),
                 menu_text(mt));
    }
    // with frame generation: the pictures shown a second, of which the FPS row above counts the ones the game drew
    if (g_shown_fps > 0) snprintf(v[7], sizeof v[7], menu_text(UI_MENU_OV_FPS), g_shown_fps);
    static const UiTextId labels[8] = {UI_MENU_OV_WINDOW, UI_MENU_OV_OUTPUT,  UI_MENU_OV_SCENE,    UI_MENU_OV_SCALING,
                                       UI_MENU_OV_LIMIT,  UI_MENU_OV_PRESENT, UI_MENU_OV_UPSCALER, UI_MENU_OV_SHOWN};
    int order[8], n = 0;
    order[n++] = 0, order[n++] = 1, order[n++] = 2;
    if (up) order[n++] = 6;
    order[n++] = 3, order[n++] = 4, order[n++] = 5;
    if (g_shown_fps > 0) order[n++] = 7;
    if (!ImGui::BeginTable("##perfp", 2, ImGuiTableFlags_SizingFixedFit)) return;
    float vw = 0;
    for (int i = 0; i < n; i++) vw = fmaxf(vw, ImGui::CalcTextSize(v[order[i]]).x);
    ImGui::TableSetupColumn("##p0", ImGuiTableColumnFlags_WidthStretch);
    ImGui::TableSetupColumn("##p1", ImGuiTableColumnFlags_WidthFixed, vw);
    for (int i = 0; i < n; i++) {
        perf_label(labels[order[i]], c);
        ImGui::TableNextColumn();
        perf_right(v[order[i]], false);
    }
    ImGui::EndTable();
}

static void perf_full_draw(const MenuTarget *t, float scale) {
    float w = (float)t->width;
    PerfStats s;
    perfmon_snapshot(&s);
    // En pausa del menú las cifras de frames quedan congeladas en el último frame del juego (sin esto el
    // fps del panel caería a cero al segundo de abrir el menú); la máquina sigue en vivo.
    if (g_perf_frozen && g_perf_frozen_stats_ok) {
        s.fps = g_perf_frozen_stats.fps;
        s.frame_ms_avg = g_perf_frozen_stats.frame_ms_avg;
        s.frame_ms_max = g_perf_frozen_stats.frame_ms_max;
        s.low1_fps = g_perf_frozen_stats.low1_fps;
        s.low01_fps = g_perf_frozen_stats.low01_fps;
        memcpy(s.frame_ms, g_perf_frozen_stats.frame_ms, sizeof s.frame_ms);
        s.replay_ms = g_perf_frozen_stats.replay_ms;
        s.gpu_ms = g_perf_frozen_stats.gpu_ms;
        s.pipe_wait_ms = g_perf_frozen_stats.pipe_wait_ms;
        s.xlate_ms = g_perf_frozen_stats.xlate_ms;
        s.tex_ms = g_perf_frozen_stats.tex_ms;
        s.tex_uploads = g_perf_frozen_stats.tex_uploads;
    } else if (!g_perf_frozen) {
        g_perf_frozen_stats = s;
        g_perf_frozen_stats_ok = 1;
    }
    ImGui::SetNextWindowPos(ImVec2(w - 12 * scale, 12 * scale), ImGuiCond_Always, ImVec2(1, 0));
    ImGui::SetNextWindowBgAlpha(0.6f);
    ImGui::Begin("##perf", nullptr, ImGuiWindowFlags_NoDecoration | ImGuiWindowFlags_AlwaysAutoResize |
                                        ImGuiWindowFlags_NoInputs | ImGuiWindowFlags_NoNav |
                                        ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoSavedSettings);
    // under the menu while it is open (the settings stay readable), else over everything
    if (g_open.load(std::memory_order_relaxed)) ImGui::BringWindowToDisplayBack(ImGui::GetCurrentWindow());
    else ImGui::BringWindowToDisplayFront(ImGui::GetCurrentWindow());
    ImGui::SetWindowFontScale(0.72f);
    const ImVec4 gpu_c(0.55f, 0.83f, 0.31f, 1), cpu_c(0.18f, 0.59f, 0.80f, 1), ram_c(0.80f, 0.45f, 0.70f, 1),
        fps_c(0.95f, 0.95f, 0.95f, 1), wait_c(0.93f, 0.76f, 0.33f, 1), pic_c(0.62f, 0.70f, 0.95f, 1);
    // the port version and the game update first, so a screenshot in a bug report carries both; formatted once per
    // menu language
    static char ver[96];
    static const char *ver_fmt;
    if (ver_fmt != menu_text(UI_MENU_VERSION)) {
        ver_fmt = menu_text(UI_MENU_VERSION);
        char game[16];
        snprintf(game, sizeof game, "%d.%d.%d", rt_game_version / 100, rt_game_version / 10 % 10, rt_game_version % 10);
        snprintf(ver, sizeof ver, ver_fmt, rt_port_version, game);
    }
    ImGui::TextDisabled("%s", ver);
    if (ImGui::BeginTable("##perft", 4, ImGuiTableFlags_SizingFixedFit)) {
        static const UiTextId labels[] = {UI_MENU_OV_GPU, UI_MENU_OV_VRAM, UI_MENU_OV_CPU, UI_MENU_OV_RAM,
                                          UI_MENU_OV_FPS_LABEL, UI_MENU_OV_FRAME_LABEL};
        static const PerfCol c1[] = {{UI_MENU_OV_FMT_PCT, 100}, {UI_MENU_OV_FMT_GB, 888.8f}, {UI_MENU_OV_FMT_FPS, 888},
                                     {UI_MENU_OV_FRAME_MS, 888.8f}};
        static const PerfCol c2[] = {{UI_MENU_OV_FMT_TEMP, 188}, {UI_MENU_OV_FMT_GB_OF, 888.8f}, {UI_MENU_OV_LOW1, 888},
                                     {UI_MENU_OV_MAX_MS, 8888.8f}};
        static const PerfCol c3[] = {{UI_MENU_OV_FMT_POWER, 888}, {UI_MENU_OV_FMT_MHZ, 8888}, {UI_MENU_OV_GAME_PCT, 100},
                                     {UI_MENU_OV_GAME_GB, 888.8f}, {UI_MENU_OV_LOW01, 888}};
        perf_column("##c0", nullptr, 0, labels, 6);
        perf_column("##c1", c1, 4);
        perf_column("##c2", c2, 4);
        perf_column("##c3", c3, 5);
        perf_label(UI_MENU_OV_GPU, gpu_c);
        perf_cell(UI_MENU_OV_FMT_PCT, s.gpu_pct);
        perf_cell(UI_MENU_OV_FMT_TEMP, s.gpu_temp_c);
        perf_cell(UI_MENU_OV_FMT_POWER, s.gpu_power_w);
        perf_label(UI_MENU_OV_VRAM, gpu_c);
        perf_cell(UI_MENU_OV_FMT_GB, perf_gb(s.vram_used_mb));
        perf_cell(UI_MENU_OV_FMT_GB_OF, perf_gb(s.vram_total_mb));
        perf_cell(UI_MENU_OV_FMT_MHZ, s.gpu_clock_mhz);
        perf_label(UI_MENU_OV_CPU, cpu_c);
        perf_cell(UI_MENU_OV_FMT_PCT, s.cpu_total_pct);
        perf_cell(UI_MENU_OV_FMT_TEMP, s.cpu_temp_c);
        perf_cell(UI_MENU_OV_GAME_PCT, s.cpu_game_pct);
        perf_label(UI_MENU_OV_RAM, ram_c);
        perf_cell(UI_MENU_OV_FMT_GB, perf_gb(s.ram_used_mb));
        perf_cell(UI_MENU_OV_FMT_GB_OF, perf_gb(s.ram_total_mb));
        perf_cell(UI_MENU_OV_GAME_GB, perf_gb(s.ram_game_mb));
        ImGui::TableNextRow(ImGuiTableRowFlags_None, 6 * scale);   // a gap between the machine and the frames
        // the frames: the rate over the last second with the lows over the last ten seconds, then the frame times
        perf_label(UI_MENU_OV_FPS_LABEL, fps_c);
        perf_cell(UI_MENU_OV_FMT_FPS, s.fps);
        perf_cell(UI_MENU_OV_LOW1, s.low1_fps);
        perf_cell(UI_MENU_OV_LOW01, s.low01_fps);
        perf_label(UI_MENU_OV_FRAME_LABEL, fps_c);
        perf_cell(UI_MENU_OV_FRAME_MS, s.frame_ms_avg);
        perf_cell(UI_MENU_OV_MAX_MS, s.frame_ms_max);
        ImGui::TableNextColumn();
        ImGui::EndTable();
    }
    float top = s.frame_ms_max > 50 ? s.frame_ms_max : 50;
    // as wide as the panel the tables size; the plot does not count toward that width, so the panel can still shrink
    ImGuiWindow *win = ImGui::GetCurrentWindow();
    float max_x = win->DC.CursorMaxPos.x;
    ImGui::PlotLines("##ft", s.frame_ms, PERF_HISTORY, 0, nullptr, 0, top, ImVec2(-FLT_MIN, 48 * scale));
    win->DC.CursorMaxPos.x = max_x;
    // per frame, averaged over the last half second; the labels' column stretches, so the numbers end at the panel's
    // right edge, and the table still asks for no more than its widest label and number
    if (ImGui::BeginTable("##perfw", 2, ImGuiTableFlags_SizingFixedFit)) {
        static const PerfCol c1[] = {{UI_MENU_OV_FMT_MS, 888.88f}, {UI_MENU_OV_PER_FRAME, 888.8f}};
        ImGui::TableSetupColumn("##w0", ImGuiTableColumnFlags_WidthStretch);
        perf_column("##w1", c1, 2);
        perf_label(UI_MENU_OV_REPLAY, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.replay_ms);
        perf_label(UI_MENU_OV_GPU_TIME, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.gpu_ms);
        perf_label(UI_MENU_OV_PIPE_WAIT, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.pipe_wait_ms);
        perf_label(UI_MENU_OV_SHADER_WAIT, wait_c);
        perf_cell(UI_MENU_OV_FMT_MS, s.xlate_ms);
        perf_label(UI_MENU_OV_TEX_UPLOADS, wait_c);
        perf_cell(UI_MENU_OV_PER_FRAME, s.tex_uploads);
        ImGui::EndTable();
    }
    perf_picture(t, pic_c);
    if (s.gpu_name[0]) ImGui::TextDisabled("%s", s.gpu_name);
    if (s.cpu_name[0]) ImGui::TextDisabled("%s", s.cpu_name);
    ImGui::End();
}

// ---- HUD de FPS/captura/grabación (TOTK_HUD_STYLE): tres presentaciones aprobadas en mock.
// «control»: texto con sombra y línea dorada, sin cajas. «camera»: esquinas de encuadre, REC con
// tiempo/límite y tarjeta de captura inferior. «combined»: base Control, esquinas y progreso solo
// mientras graba, y la tarjeta de captura. El panel completo (modo 2) conserva su aspecto; la
// grabación y la captura se dibujan aunque el indicador de rendimiento esté apagado. Con el menú
// abierto todo va en la lista de fondo para no taparlo.
static bool hud_camera(void) { return !strcmp(cfg_value("TOTK_HUD_STYLE"), "camera"); }
static bool hud_combined(void) { return !strcmp(cfg_value("TOTK_HUD_STYLE"), "combined"); }
static bool hud_framed(void) {
    return hud_camera() || (hud_combined() && gfx_video_elapsed_ms() >= 0);
}
static ImDrawList *hud_dl(void) {
    return g_open.load(std::memory_order_relaxed) ? ImGui::GetBackgroundDrawList() : ImGui::GetForegroundDrawList();
}
static ImFont *hud_font(void) { return g_font_mono ? g_font_mono : ImGui::GetFont(); }
static ImVec2 hud_text_size(float size, const char *text) {
    return hud_font()->CalcTextSizeA(size, FLT_MAX, 0, text);
}
// Texto con sombra suave; right=true alinea el borde derecho en p.x.
static void hud_text(ImDrawList *dl, ImVec2 p, float size, ImU32 col, const char *text, bool right = false) {
    if (right) p.x -= hud_text_size(size, text).x;
    float sh = fmaxf(1.0f, size * 0.06f);
    int a = (int)(col >> 24);
    dl->AddText(hud_font(), size, ImVec2(p.x + sh, p.y + sh), IM_COL32(0, 0, 0, a * 3 / 4), text);
    dl->AddText(hud_font(), size, p, col, text);
}
static void hud_fps_text(char *out, size_t cap) {
    if (g_perf_shown > 0)
        snprintf(out, cap, menu_text(UI_HUD_FPS_DRAWN_SHOWN), g_perf_drawn, g_perf_shown, g_perf_ms);
    else
        snprintf(out, cap, menu_text(UI_HUD_FPS_ONE), g_perf_drawn, g_perf_ms);
}
static void hud_fps_draw(const MenuTarget *t, float scale) {
    if (g_perf_mode != 1 || !g_perf_text[0]) return;
    ImDrawList *dl = hud_dl();
    char line[128];
    hud_fps_text(line, sizeof line);
    float main_size = 19 * scale, label_size = 11 * scale;
    float right = t->width - (hud_framed() ? 52 : 22) * scale;
    float top = (hud_framed() ? 30 : 18) * scale;
    hud_text(dl, ImVec2(right, top), label_size, IM_COL32(232, 228, 220, 205), menu_text(UI_HUD_FPS_LABEL), true);
    hud_text(dl, ImVec2(right, top + 15 * scale), main_size, IM_COL32(245, 243, 239, 245), line, true);
    if (!hud_camera()) {   // línea dorada bajo la cifra, como el mock Control (también en Combinado)
        float w = hud_text_size(main_size, line).x;
        float y = top + 15 * scale + main_size + 5 * scale;
        dl->AddLine(ImVec2(right - w, y), ImVec2(right, y), IM_COL32(201, 164, 74, 235), fmaxf(1.5f, 2 * scale));
    }
}
static void hud_corners_draw(const MenuTarget *t, float scale) {
    if (hud_camera()) {
        if (g_perf_mode != 1 && gfx_video_elapsed_ms() < 0) return;
    } else if (!hud_combined() || gfx_video_elapsed_ms() < 0) {
        return;   // Combinado: el encuadre solo existe mientras graba
    }
    ImDrawList *dl = hud_dl();
    float m = 18 * scale, len = 34 * scale, th = fmaxf(2.0f, 3 * scale);
    ImU32 col = IM_COL32(245, 243, 239, 205), shadow = IM_COL32(0, 0, 0, 130);
    const float xs[2] = {m, t->width - m}, ys[2] = {m, t->height - m};
    for (int i = 0; i < 2; i++)
        for (int j = 0; j < 2; j++) {
            float sx = i ? -1 : 1, sy = j ? -1 : 1;
            dl->AddLine(ImVec2(xs[i] + 2 * scale, ys[j] + 2 * scale),
                        ImVec2(xs[i] + sx * len + 2 * scale, ys[j] + 2 * scale), shadow, th);
            dl->AddLine(ImVec2(xs[i] + 2 * scale, ys[j] + 2 * scale),
                        ImVec2(xs[i] + 2 * scale, ys[j] + sy * len + 2 * scale), shadow, th);
            dl->AddLine(ImVec2(xs[i], ys[j]), ImVec2(xs[i] + sx * len, ys[j]), col, th);
            dl->AddLine(ImVec2(xs[i], ys[j]), ImVec2(xs[i], ys[j] + sy * len), col, th);
        }
}
static void hud_rec_draw(const MenuTarget *t, float scale) {
    int elapsed = gfx_video_elapsed_ms();
    if (elapsed < 0) return;
    ImDrawList *dl = hud_dl();
    uint64_t now = plat_now_ns();
    float pulse = 0.55f + 0.45f * (0.5f + 0.5f * sinf((float)(now % 1200000000ull) / 1200000000.0f * 6.2831853f));
    float x = (hud_framed() ? 64 : 22) * scale, y = (hud_framed() ? 30 : 18) * scale;
    float r = 6 * scale;
    dl->AddCircleFilled(ImVec2(x + r, y + 10 * scale), r + 4 * scale,
                        IM_COL32(229, 72, 63, (int)(52 * pulse)));
    dl->AddCircleFilled(ImVec2(x + r, y + 10 * scale), r, IM_COL32(229, 72, 63, (int)(255 * pulse)));
    char line[64];
    int limit = gfx_video_limit_ms();
    if (hud_camera() || hud_combined())
        snprintf(line, sizeof line, "REC %02d:%02d / %02d:%02d", elapsed / 60000, elapsed / 1000 % 60,
                 limit / 60000, limit / 1000 % 60);
    else
        snprintf(line, sizeof line, "REC %02d:%02d", elapsed / 60000, elapsed / 1000 % 60);
    hud_text(dl, ImVec2(x + 22 * scale, y), 19 * scale, IM_COL32(245, 243, 239, 245), line);
    if (!hud_camera())
        hud_text(dl, ImVec2(x + 22 * scale, y + 24 * scale), 11 * scale, IM_COL32(232, 228, 220, 205),
                 menu_text(UI_HUD_REC_STOP));
    if (hud_combined()) {   // progreso hacia el límite capturado, bajo el REC de base Control
        float w = 132 * scale, h = fmaxf(2.0f, 3 * scale);
        float px = x + 22 * scale, py = y + 44 * scale;
        float frac = limit > 0 ? fminf(1.0f, (float)elapsed / (float)limit) : 0;
        dl->AddRectFilled(ImVec2(px, py), ImVec2(px + w, py + h), IM_COL32(255, 255, 255, 70), h * 0.5f);
        if (frac > 0)
            dl->AddRectFilled(ImVec2(px, py), ImVec2(px + w * frac, py + h),
                              IM_COL32(229, 72, 63, 235), h * 0.5f);
    }
    (void)t;
}

// ---- aviso breve (hoy solo la captura F12): entra y sale suave según el estilo elegido. El guardado
// rápido ya no muestra aviso en pantalla; su resultado queda en el registro.
static std::atomic<int> g_toast_text{-1};
static std::atomic<uint64_t> g_toast_start{0}, g_toast_until{0};
extern "C" void menu_toast(int text, int ms) {
    uint64_t now = plat_now_ns();
    g_toast_start.store(now, std::memory_order_relaxed);
    g_toast_until.store(now + (uint64_t)(ms > 0 ? ms : 1) * 1000000ull, std::memory_order_relaxed);
    g_toast_text.store(text, std::memory_order_release);
}
static bool toast_live(void) {
    return g_toast_text.load(std::memory_order_acquire) >= 0 &&
           plat_now_ns() < g_toast_until.load(std::memory_order_relaxed);
}
static void toast_draw(const MenuTarget *t, float scale) {
    int id = g_toast_text.load(std::memory_order_acquire);
    uint64_t now = plat_now_ns(), start = g_toast_start.load(std::memory_order_relaxed),
             until = g_toast_until.load(std::memory_order_relaxed);
    if (id < 0 || id >= UI_TEXT_COUNT || now >= until) return;
    double in_ms = (now - start) / 1e6, left_ms = (until - now) / 1e6;
    float a = (float)fmin(1.0, fmin(in_ms / 220.0, left_ms / 450.0));
    a = a * a * (3 - 2 * a);   // smoothstep: entrada/salida sin tirón
    const char *text = ui_text((UiTextId)id);
    ImDrawList *dl = hud_dl();
    if (!hud_camera()) {
        // Control mínimo: una línea a la derecha, bajo el FPS si está, que se desvanece.
        float size = 17 * scale, label_size = 11 * scale;
        float right = t->width - 22 * scale;
        float y = (g_perf_mode == 1 && g_perf_text[0] ? 78 : 18) * scale + (1 - a) * 8 * scale;
        hud_text(dl, ImVec2(right, y), size, IM_COL32(245, 243, 239, (int)(245 * a)), text, true);
        hud_text(dl, ImVec2(right, y + 23 * scale), label_size, IM_COL32(232, 228, 220, (int)(205 * a)),
                 menu_text(UI_HUD_SCREENSHOT_SUB), true);
        return;
    }
    // Cámara/Combinado: tarjeta inferior centrada con miniatura decorativa dibujada, sin leer píxeles.
    float title_size = 17 * scale, sub_size = 12 * scale, pad = 12 * scale;
    ImVec2 title_sz = hud_text_size(title_size, text);
    ImVec2 sub_sz = hud_text_size(sub_size, menu_text(UI_HUD_SCREENSHOT_SUB));
    float thumb_w = 54 * scale, thumb_h = 36 * scale, gap = 11 * scale;
    float w = pad * 2 + thumb_w + gap + fmaxf(title_sz.x, sub_sz.x);
    float h = pad * 2 + thumb_h;
    float x = (t->width - w) / 2, y = t->height - 34 * scale - h + (1 - a) * 14 * scale;
    dl->AddRectFilled(ImVec2(x, y + 4 * scale), ImVec2(x + w, y + h + 4 * scale),
                      IM_COL32(0, 0, 0, (int)(90 * a)), 14 * scale);
    dl->AddRectFilled(ImVec2(x, y), ImVec2(x + w, y + h), IM_COL32(251, 253, 254, (int)(242 * a)), 14 * scale);
    dl->AddRect(ImVec2(x, y), ImVec2(x + w, y + h), IM_COL32(201, 164, 74, (int)(180 * a)), 14 * scale, 0,
                fmaxf(1.0f, 1.5f * scale));
    ImVec2 tp(x + pad, y + pad);
    dl->AddRectFilled(tp, ImVec2(tp.x + thumb_w, tp.y + thumb_h * 0.55f),
                      IM_COL32(143, 183, 201, (int)(255 * a)), 6 * scale);
    dl->AddRectFilled(ImVec2(tp.x, tp.y + thumb_h * 0.55f), ImVec2(tp.x + thumb_w, tp.y + thumb_h),
                      IM_COL32(85, 112, 75, (int)(255 * a)), 6 * scale);
    dl->AddCircleFilled(ImVec2(tp.x + thumb_w * 0.78f, tp.y + thumb_h * 0.28f), 5 * scale,
                        IM_COL32(226, 189, 103, (int)(255 * a)));
    float tx = tp.x + thumb_w + gap;
    hud_text(dl, ImVec2(tx, y + pad + 1 * scale), title_size, IM_COL32(18, 23, 33, (int)(255 * a)), text);
    hud_text(dl, ImVec2(tx, y + pad + 24 * scale), sub_size, IM_COL32(92, 106, 123, (int)(255 * a)),
             menu_text(UI_HUD_SCREENSHOT_SUB));
}
static void hud_draw(const MenuTarget *t, float scale) {
    if (g_perf_mode == 2) perf_full_draw(t, scale);
    hud_corners_draw(t, scale);
    hud_rec_draw(t, scale);
    hud_fps_draw(t, scale);
    toast_draw(t, scale);
}

// Only the first check can raise a notification. Read the free pointer without taking focus from the game.
static float notice_left;

// Contenido no-menú del último layout (contador/panel de rendimiento, HUD de grabación, aviso de
// captura, aviso de actualización): con frame generation el layout se hace en la imagen generada y el
// frame real del par reutiliza ese draw data, así que tiene que saber si llevaba algo de esto o el
// contenido parpadea a ritmo dibujado (solo en las generadas). Es una foto del layout, no una consulta
// en vivo: un toast que empieza o expira entre las dos imágenes del par no debe partir el par.
static int g_overlay_sticky;
extern "C" int menu_overlay_sticky(void) { return g_overlay_sticky; }
static void update_notice(const MenuTarget *t, float scale, const char *version) {
    char text[256];
    snprintf(text, sizeof text, menu_text(UI_MENU_UPDATE_AVAILABLE), version);
    float pad = 14 * scale;
    ImVec2 size = ImGui::CalcTextSize(text);
    ImVec2 p(t->width - size.x - 3 * pad, pad);
    ImVec2 q(t->width - pad, p.y + size.y + 2 * pad);
    float x, y;
    bool hover = !ikb_captured() && ikb_pointer(&x, &y) && ImRect(p, q).Contains(ImVec2(x * t->width, y * t->height));
    float alpha = fminf(1, fminf((7 - notice_left) / 0.25f, notice_left / 0.5f));
    ImDrawList *dl = ImGui::GetForegroundDrawList();
    dl->AddRectFilled(p, q, IM_COL32(18, 24, 28, (int)(225 * alpha)), 6 * scale);
    dl->AddRect(p, q, IM_COL32(237, 194, 84, (int)((hover ? 255 : 140) * alpha)), 6 * scale);
    dl->AddText(ImVec2(p.x + pad, p.y + pad), IM_COL32(255, 255, 255, (int)(255 * alpha)), text);
    static bool held;
    bool down = ikb_down(KEY_MOUSE_L);
    if (hover && down && !held) {
        go_to(TAB_GAME, "##channel");
        set_open(1);
        notice_left = 0;
    }
    held = down;
    if (!hover || notice_left > 6.75f) notice_left -= ImGui::GetIO().DeltaTime;
}

extern "C" int menu_overlay_frame(uint64_t frame, const MenuTarget *t, const char **shot) {
    *shot = NULL;
    g_overlay_sticky = 0;   // hasta que este layout demuestre llevar contenido no-menú (abajo, antes de Render)
    cheats_frame(frame);   // the data cheats and the buttons of the cheats that need them held
    if (!g_test.parsed) test_parse();
    if (g_test.next_set < g_test.n_sets && frame >= g_test.sets[g_test.next_set].frame) test_apply_sets(frame);
    if (g_perf_save.exchange(0)) cfg_save();
    perf_mode_tick(t);   // contar frames es de menu_perf_present: aquí llegan también repeats e imagen generada
    amiibo_tick();
    bool open = g_open.load(std::memory_order_relaxed);
    const updates::State &u = updates::poll(open);
    static bool first_check = true;
    if (first_check && u.phase != updates::Checking && u.phase != updates::Idle) {
        first_check = false;
        if (u.phase == updates::Available) notice_left = 7;
    }
    if (open || u.phase != updates::Available) notice_left = 0;
    if (g_installing.load()) {
        if (u.phase == updates::Failed) g_installing.store(false);
        if (u.phase == updates::Ready && !fs_save_busy()) gfx_window_request_close();
    }
    if (!open) {
        // closed: the last change goes to totk.ini now, and the folders it needs start being made
        if (g_save_pending) g_save_pending = opt_save_tick(1) | folders_tick(true);
        if (g_test.at && !g_test.opened && frame >= g_test.at) {
            g_test.opened = frame;
            g_test.page = 0;
            g_tab_request = 0;
            set_open(1);
            open = true;
        } else if (!g_perf_mode && gfx_video_elapsed_ms() < 0 && !toast_live() && notice_left <= 0 &&
                   g_menu_anim <= 0.001f) {
            return 0;
        }
    }
    if (g_failed_flag()) {
        set_open(0);
        return 0;
    }
    uint64_t t0 = plat_now_ns();
    if (!g_ctx_ok) make_context();
    float scale = menu_scale(t->height);
    // Check if amiibo page requested font rebuild (e.g., after refreshing directory with new files)
    bool amiibo_rebuild = amiibo_check_font_rebuild();
    // The atlas also follows the menu language: fonts_up merges that language's system font first, so its glyphs win
    // on the code points two fonts share. A string compare per menu frame; the game's frame path never gets here.
    bool font_stale = g_font_scale != scale || strcmp(g_font_lang, menu_text_lang()) != 0;
    if (!vk_up(t) || ((font_stale || amiibo_rebuild) && !fonts_up(scale))) {
        rt_log("menu: Dear ImGui Vulkan back end set-up failed; the menu stays closed");
        g_failed.store(1);
        set_open(0);
        return 0;
    }
    static int g_style_light = -1, g_style_herencia = -1;
    if (g_style_light != (int)menu_theme_light() ||
        g_style_herencia != (int)menu_style_herencia()) {   // theme/presentation switched: repaint
        g_style_light = (int)menu_theme_light();
        g_style_herencia = (int)menu_style_herencia();
        style_init(g_base_style);
        g_style_scale = 0;
    }
    if (g_style_scale != scale) {
        ImGui::GetStyle() = g_base_style;
        ImGui::GetStyle().ScaleAllSizes(scale);
        g_style_scale = scale;
    }
    list_gpus(t->instance);
    ImGuiIO &io = ImGui::GetIO();
    int reset = g_reset.exchange(0);
    if (reset) {
        io.ClearInputKeys();
        io.ClearInputMouse();
        g_last_ns = 0;
        // opening: back on the row it was left on (amiibo has its own panes, no page memory to restore)
        if (g_tab_request >= 0 || g_tab != TAB_AMIIBO) g_focus_page = g_tab_request >= 0 ? g_tab_request : g_tab;
        if (GImGui->OpenPopupStack.Size) ImGui::ClosePopupToLevel(0, false);   // a confirmation left open on closing
        g_modal = false;
        g_search[0] = 0;   // opening: the search starts empty
    }
    io.DisplaySize = ImVec2((float)t->width, (float)t->height);
    double dt = g_last_ns ? (t0 - g_last_ns) / 1e9 : 1 / 60.0;
    io.DeltaTime = (float)(dt < 1e-4 ? 1e-4 : dt > 0.1 ? 0.1 : dt);
    g_last_ns = t0;
    if (!open) {   // the overlay alone: no input reaches ImGui
    } else if (g_test.page < 0) {
        drain_events(io);
        pad_events(io, reset);
    } else {   // the test hook's pages: the user's input in a background test window must not change settings
        plat_mutex_lock(&ev_lock);
        ev_n = 0;
        plat_mutex_unlock(&ev_lock);
    }
    ImGui_ImplVulkan_NewFrame();
    ImGui::NewFrame();
    int folders_wait = open ? folders_tick(false) : 0;   // before the rows, whose notes it sets
    if (open || g_menu_anim > 0.001f) layout_menu(t->width, t->height, scale, u, !open);
    // Foto para el frame real del par de frame generation (menu_overlay_sticky): lo que este layout
    // dibuja fuera del menú tiene que salir también en la imagen real, o parpadea. El panel completo
    // (modo 2) dibuja siempre; el contador (modo 1) solo con texto ya calculado.
    g_overlay_sticky = g_perf_mode == 2 || (g_perf_mode == 1 && g_perf_text[0]) ||
                       gfx_video_elapsed_ms() >= 0 || toast_live() || notice_left > 0;
    if (notice_left > 0) update_notice(t, scale, u.version);
    hud_draw(t, scale);
    ImGui::Render();
    if (open) g_save_pending = opt_save_tick(0) | folders_wait;
    g_cost_ns += plat_now_ns() - t0;
    if (g_test.page >= 0 && frame >= g_test.opened + g_test.per_page * (uint64_t)(g_test.page + 1)) {
        static char path[512];   // this frame's image goes to a file; then the next tab, or the menu closes
        const char *dir = cfg_get("TOTK_MENU_TEST_DIR");
        snprintf(path, sizeof path, "%s/menu-test-%llu-%d.png", dir ? dir : ".", (unsigned long long)frame, g_test.page);
        *shot = path;
        if (++g_test.page == TAB_COUNT) {
            g_test.page = -1;
            set_open(0);   // the next frame lays out nothing
        } else {
            g_tab_request = g_test.page;
        }
    }
    return ImGui::GetDrawData()->TotalVtxCount > 0;
}

extern "C" void menu_overlay_draw(VkCommandBuffer cb) {
    uint64_t t0 = plat_now_ns();
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cb);
    g_cost_ns += plat_now_ns() - t0;
    if (++g_cost_frames == 600) {
        rt_log("menu: %.3f ms CPU per open frame (layout and recording, mean of 600)", g_cost_ns / 600 / 1e6);
        g_cost_ns = g_cost_frames = 0;
    }
}
