// The mouse pointer in TotK 1.4.3's own menus (the title, the inventory, the System tab, Options, shops, dialogue
// choices): while a menu screen has the game's focus box (eui's BoxCursor, the frame the d-pad moves), the Windows
// pointer is released from the mouse camera and shown, the item under it takes the focus as if the d-pad had moved
// there (highlight, sound and description included), a left click on an item is A on it and a right click is B.
// Nothing is drawn and no game code is called: at each pad read (ov_input.c GetNpadStates, the game thread) the open
// screens are read and the focus is moved with the three writes eui::BoxCursorMgr::moveBoxCursor makes, so the game's
// own BoxCursorControl moves the box at its next update.
//
// Adapted from Weeping of the Empire's engine/runtime/totk_menu_cursor.cpp @ df0586cdc5702ca19bbebfa59697e0b6980f6237
// (https://github.com/daniel-madrid-07/weeping-of-the-empire), Copyright (c) 2026 daniel-madrid-07, MIT License: the
// focus read, the hit test, the stale-hit-pane fallback and the focus writes, which it does for 1.0.0.
// Placed in 1.4.3 by hand:
//  - eui::ScreenMgr::sInstance: 1.0.0 main+0x4640010, 1.4.3 main+0x3acf960 (its createInstance main+0xc613d4 and
//    constructor main+0xc61450 match 1.0.0's main+0x119c5cc / +0x119c648 instruction for instruction, the object
//    0x450 bytes with the same field stores, so its layout is 1.0.0's);
//  - the screen's reserved node (+0x150) and request bits (+0x175, bit 2) and its draw target byte (+0x16c): the same
//    stores at 1.4.3 main+0x87903c.
// The other fields are 1.0.0's; menu_cursor logs what it reads the first time a menu opens (TOTK_MENU_CURSOR_LOG=1:
// every screen change), so a field that moved shows as a menu with no nodes or boxes off the layout.
//
// Only while keyboard and mouse are the device used last (input_kbm_last): a gamepad player sees the menus unchanged.
// TOTK_MENU_CURSOR (live, default 1): 0 leaves the menus to the keys and the pad.
//
// With TOTK_MAP_CLICK=1 (live, default 0: one key per controller button) input.c makes the left mouse button A on the
// map (menu_cursor_map), so a click acts at the map's cursor. The map is found while TOTK_MENU_CURSOR is on, and with
// it off while the gameplay tweaks' map zoom is on (TOTK_GAMEPLAY_MAP_ZOOM), which acts only on the map found here.
//
// The same read of the open screens tells input.c when a dialogue box is on screen (menu_cursor_dialogue), where the
// left mouse button presses B (it advances the text and skips its scroll) and the right one A, instead of their
// bindings (Y by default, which opens the dialogue log, and ZL). TOTK_DIALOGUE_CLICK (live, default 0: one key per
// controller button) switches that on its own: it does not need the pointer.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "cfg.h"
#include "gameplay_tweaks.h"
#include "gfx.h"
#include "host.h"
#include "input.h"
#include "input_map.h"
#include "input_wsys.h"
#include "layout.h"
#include "platform/platform.h"

#define SCREEN_MGR_V143 0x3acf960ull   // eui::ScreenMgr::sInstance
#define MAIN_SIZE 0x3adf000ull         // main's image (code, data, bss) in 1.4.3

// eui::ScreenMgr, BoxCursorMgr, BoxCursorControl
enum { SM_BOX_MGR = 0x3f8, BM_CONTROLS = 0x28, CTL_ACTIVE = 0x58, CTL_RESERVED = 0x60 };
// eui::Screen
enum { SCR_LAYOUT = 0x28, SCR_DRAW_INFO = 0x60, SCR_NODES = 0x80, SCR_RESERVED = 0x150, SCR_STATE = 0x16e,
       SCR_REQUEST = 0x175, SCR_OPENED = 2 };
// eui::BoxCursorNode, AnimButton
enum { NODE_BUTTON = 0x18, NODE_SCREEN = 0x20, BTN_LAYOUT = 0x20, BTN_FLAGS = 0x40, BTN_HIT_PANE = 0x58 };
#define BTN_USABLE 0x20010u            // both set: active and enabled (ButtonGroup::Update's test)
// nn::ui2d::DrawInfo: projection (4 x 4) and view (3 x 4); nn::ui2d::Layout: root pane, size, name
enum { DI_PROJ = 0x10, DI_VIEW = 0x50, LYT_ROOT = 0x18, LYT_SIZE = 0x28, LYT_NAME = 0x30 };
// nn::ui2d::Pane
enum { PANE_PARENT = 0x18, PANE_SIZE = 0x50, PANE_FLAG = 0x58, PANE_ALPHA = 0x59, PANE_BASE = 0x5b, PANE_MTX = 0x70 };

// How far the pointer moves, in layout units (1280 x 720 across the picture: 1.5 window pixels at 1080p, 3 at 4K),
// before it takes back a focus that the wheel, the keys or the pad moved away from it (menu_cursor_poll)
#define DEAD_ZONE 6.0f

static uint64_t main_lo, main_hi;

static int ok_at(uint64_t p, uint64_t n) {
    return p >= 0x10000 && p < (1ull << 47) && (p & 7) == 0 && mem_guest_readable(p, n);
}
static uint64_t rd64(uint64_t a) { uint64_t v; memcpy(&v, (const void *)(uintptr_t)a, 8); return v; }
static uint32_t rd32(uint64_t a) { uint32_t v; memcpy(&v, (const void *)(uintptr_t)a, 4); return v; }
static uint8_t rd8(uint64_t a) { return *(const volatile uint8_t *)(uintptr_t)a; }
static float rdf(uint64_t a) { float v; memcpy(&v, (const void *)(uintptr_t)a, 4); return v; }
// An object of the game: readable, its vtable in main's image
static int game_object(uint64_t p, uint64_t n) {
    if (!ok_at(p, n)) return 0;
    uint64_t vt = rd64(p);
    return vt >= main_lo && vt < main_hi;
}

// ---- panes (AnimButton::HitTest's rules: 1.0.0 main+0x222ea40, +0x223b090)
static int pane_shown(uint64_t pane) {
    if (!ok_at(pane, PANE_MTX + 0x20)) return 0;
    if (!(rd8(pane + PANE_FLAG) & 1) || !rd8(pane + PANE_ALPHA)) return 0;
    int depth = 0;
    for (uint64_t p = rd64(pane + PANE_PARENT); p; p = rd64(p + PANE_PARENT)) {
        if (!ok_at(p, PANE_MTX) || ++depth > 64) return 0;
        uint8_t f = rd8(p + PANE_FLAG);
        if (!(f & 1) || (!rd8(p + PANE_ALPHA) && (f & 2))) return 0;
    }
    return 1;
}
// The pane's box in layout coordinates (origin at the centre, y up): centre and half size
static void pane_box(uint64_t pane, float *cx, float *cy, float *hw, float *hh) {
    float w = rdf(pane + PANE_SIZE), h = rdf(pane + PANE_SIZE + 4);
    float m00 = rdf(pane + PANE_MTX), m11 = rdf(pane + PANE_MTX + 0x14);
    uint8_t base = rd8(pane + PANE_BASE), bh = base & 3, bv = base >> 2 & 3;
    *hw = fabsf(w * m00) * 0.5f, *hh = fabsf(h * m11) * 0.5f;
    *cx = rdf(pane + PANE_MTX + 0xc), *cy = rdf(pane + PANE_MTX + 0x1c);
    if (bh == 1) *cx += *hw; else if (bh == 2) *cx -= *hw;   // the translation is the left / right edge
    if (bv == 1) *cy -= *hh; else if (bv == 2) *cy += *hh;   // ... the top / bottom edge
}

// The screen's draw transform, for a screen drawn away from its centred layout space (scale and translation only)
typedef struct { int ok; float v[12], p[16]; } Xf;
static Xf screen_xf(uint64_t scr) {
    Xf x = {0};
    uint64_t di = rd64(scr + SCR_DRAW_INFO);
    if (!ok_at(di, DI_VIEW + sizeof x.v)) return x;
    memcpy(x.p, (const void *)(uintptr_t)(di + DI_PROJ), sizeof x.p);
    memcpy(x.v, (const void *)(uintptr_t)(di + DI_VIEW), sizeof x.v);
    for (int i = 0; i < 16; i++) if (!isfinite(x.p[i])) return x;
    for (int i = 0; i < 12; i++) if (!isfinite(x.v[i])) return x;
    x.ok = x.p[0] != 0 && x.p[5] != 0 && fabsf(x.p[1]) < 1e-5f && fabsf(x.p[4]) < 1e-5f && fabsf(x.v[1]) < 1e-4f &&
           fabsf(x.v[4]) < 1e-4f;
    return x;
}
static int to_ndc(const Xf *t, float x, float y, float *nx, float *ny) {
    float vx = t->v[0] * x + t->v[1] * y + t->v[3], vy = t->v[4] * x + t->v[5] * y + t->v[7],
          vz = t->v[8] * x + t->v[9] * y + t->v[11];
    float cx = t->p[0] * vx + t->p[1] * vy + t->p[2] * vz + t->p[3];
    float cy = t->p[4] * vx + t->p[5] * vy + t->p[6] * vz + t->p[7];
    float cw = t->p[12] * vx + t->p[13] * vy + t->p[14] * vz + t->p[15];
    if (!(fabsf(cw) > 1e-6f)) return 0;
    *nx = cx / cw, *ny = cy / cw;
    return 1;
}
// The transform maps the layout as the plain layout test does (centre to 0,0, corner to 1,1): it adds nothing
static int xf_plain(const Xf *t, float lw, float lh) {
    float ax, ay, bx, by;
    if (!to_ndc(t, 0, 0, &ax, &ay) || !to_ndc(t, lw / 2, lh / 2, &bx, &by)) return 1;
    return fabsf(ax) < 0.01f && fabsf(ay) < 0.01f && fabsf(bx - 1) < 0.01f && fabsf(by - 1) < 0.01f;
}

// The pointer: layout coordinates (x, y) and device coordinates (nx, ny), and the transform when it is not plain
typedef struct { float x, y, nx, ny; const Xf *t; } Pt;
static int pane_hit(uint64_t pane, const Pt *p) {
    if (!pane_shown(pane)) return 0;
    float cx, cy, hw, hh;
    pane_box(pane, &cx, &cy, &hw, &hh);
    if (!p->t) return p->x >= cx - hw && p->x <= cx + hw && p->y >= cy - hh && p->y <= cy + hh;
    float ax, ay, bx, by;
    if (!to_ndc(p->t, cx - hw, cy - hh, &ax, &ay) || !to_ndc(p->t, cx + hw, cy + hh, &bx, &by)) return 0;
    return p->nx >= fminf(ax, bx) && p->nx <= fmaxf(ax, bx) && p->ny >= fminf(ay, by) && p->ny <= fmaxf(ay, by);
}

// ---- screens and nodes
typedef struct { uint64_t control, node, screen; } Focus;
static void main_range(void) {
    if (!main_lo) main_lo = MOD_MAIN_BASE, main_hi = MOD_MAIN_BASE + MAIN_SIZE;
}
static uint64_t screen_mgr(void) {
    main_range();
    uint64_t slot = MOD_MAIN_BASE + SCREEN_MGR_V143;
    // Guard against probes running with frame_gen enabled before main's image is mapped.
    if (!ok_at(slot, 8)) return 0;
    uint64_t sm = rd64(slot);
    return game_object(sm, SM_BOX_MGR + 8) ? sm : 0;
}
// The focused node of an open screen, from the draw targets' box cursors (all 0: none, as in gameplay)
static Focus focus_now(void) {
    Focus none = {0};
    uint64_t sm = screen_mgr(), bm = sm ? rd64(sm + SM_BOX_MGR) : 0;
    if (!ok_at(bm, BM_CONTROLS + 16)) return none;
    for (int i = 0; i < 2; i++) {
        uint64_t ctl = rd64(bm + BM_CONTROLS + 8ull * i);
        if (!ok_at(ctl, CTL_RESERVED + 8)) continue;
        uint64_t node = rd64(ctl + CTL_ACTIVE);
        if (!ok_at(node, NODE_SCREEN + 8)) continue;
        uint64_t scr = rd64(node + NODE_SCREEN);
        if (!game_object(scr, SCR_REQUEST + 1) || rd8(scr + SCR_STATE) != SCR_OPENED) continue;
        return (Focus){ctl, node, scr};
    }
    return none;
}
static void layout_name(uint64_t scr, char *out, size_t n) {
    snprintf(out, n, "?");
    uint64_t lyt = rd64(scr + SCR_LAYOUT), name = ok_at(lyt, LYT_NAME + 8) ? rd64(lyt + LYT_NAME) : 0;
    if (name < 0x10000 || name >= (1ull << 47) || !mem_guest_readable(name, n)) return;
    memcpy(out, (const void *)(uintptr_t)name, n - 1);
    out[n - 1] = 0;
    for (char *q = out; *q; q++) if (*q < 0x20 || *q > 0x7e) { *q = 0; break; }
}
// The open screens: eui::ScreenMgr's screen array, count at +0x8 and its pointers at +0x10 (1.0.0's layout, which the
// 1.4.3 constructor keeps). The map has no focus box, so it is found here: the Purah Pad's frame (AppMenuOverlay_00)
// with AppMap_00 and the menu's background AppMenuBG_00 open. The Scope opens the frame over AppMap_00 without that
// background (Weeping of the Empire's engine/runtime/totk_menu_cursor.cpp census tells them apart the same way).
// The dialogue window (DIALOGUE_SCREEN) has no focus box either: the scan remembers its screen for dialogue_shown, and
// the ability wheel's and the D-pad strips' screens for menu_cursor_shortcut.
// A D-pad strip has no focus box either while it is held open: *strip is ShortCut_00 being open, or the chest's
// full-pouch strip (TreasureFullShortCut_00: the same slide list, opened by the chest's event instead of held,
// its guide reading "Select [RS]"), which the wheel steps the same way. *camera is the Purah Pad's camera (the
// ability wheel's camera): the frame and its pointer CameraPointer_00 open without AppMap_00, which the Scope
// has with them.
// TOTK_MENU_CURSOR_LOG=1 logs the open screens whenever the set changes.
enum { SM_COUNT = 0x8, SM_SCREENS = 0x10 };
#define DIALOGUE_SCREEN "MessageDialog_00"   // the box a character's lines and the game's messages are shown in

// The settings read at every pad read, looked up again only after a setting changed (cfg_version): MS_CURSOR
// TOTK_MENU_CURSOR, MS_DIALOGUE TOTK_DIALOGUE_CLICK (both off with TOTK_INPUT=none), MS_LOG TOTK_MENU_CURSOR_LOG=1.
// The bits sit under the cfg_version read + 1, so one load gives both.
enum { MS_CURSOR = 1, MS_DIALOGUE = 2, MS_LOG = 4 };
static int settings(void) {
    static uint64_t packed;   // (cfg_version + 1) << 8 | MS_* bits; 0: never read
    unsigned v = cfg_version();
    uint64_t p = __atomic_load_n(&packed, __ATOMIC_ACQUIRE);
    if (p >> 8 == (uint64_t)v + 1) return (int)(p & 0xff);
    const char *mc = cfg_get("TOTK_MENU_CURSOR"), *in = cfg_get("TOTK_INPUT"), *lg = cfg_get("TOTK_MENU_CURSOR_LOG");
    int none = in && !strcmp(in, "none");
    int b = (!(mc && !strcmp(mc, "0")) && !none ? MS_CURSOR : 0) |
            (cfg_bool("TOTK_DIALOGUE_CLICK") && !none ? MS_DIALOGUE : 0) | (lg && !strcmp(lg, "1") ? MS_LOG : 0);
    __atomic_store_n(&packed, ((uint64_t)v + 1) << 8 | (unsigned)b, __ATOMIC_RELEASE);
    return b;
}

#define DIALOGUE_GAP_MS 500                  // how long after the box closed a click is still the dialogue's
static volatile uint64_t dialogue_scr, wheel_scr, strip_scr, treasure_scr;
static int map_open(int *strip, int *camera) {
    uint64_t sm = screen_mgr();
    if (!sm) return 0;
    int32_t n = (int32_t)rd32(sm + SM_COUNT);
    uint64_t arr = rd64(sm + SM_SCREENS);
    *strip = *camera = 0;
    if (n <= 0 || n > 1024 || !ok_at(arr, 8ull * (uint64_t)n)) return 0;
    int verbose = (settings() & MS_LOG) != 0, pad = 0, map = 0, bg = 0, pointer = 0;
    char list[1024];
    size_t len = 0;
    uint64_t h = 1469598103934665603ull;
    for (int32_t i = 0; i < n; i++) {
        uint64_t scr = rd64(arr + 8ull * (uint64_t)i);
        if (!game_object(scr, SCR_REQUEST + 1) || rd8(scr + SCR_STATE) != SCR_OPENED) continue;
        char nm[48];
        layout_name(scr, nm, sizeof nm);
        pad |= !strcmp(nm, "AppMenuOverlay_00");
        map |= !strcmp(nm, "AppMap_00");
        bg |= !strcmp(nm, "AppMenuBG_00");
        if (!strcmp(nm, DIALOGUE_SCREEN)) __atomic_store_n(&dialogue_scr, scr, __ATOMIC_RELAXED);
        pointer |= !strcmp(nm, "CameraPointer_00");
        if (!strcmp(nm, "ShortCutMainItem_00")) __atomic_store_n(&wheel_scr, scr, __ATOMIC_RELAXED);
        if (!strcmp(nm, "ShortCut_00")) { *strip = 1; __atomic_store_n(&strip_scr, scr, __ATOMIC_RELAXED); }
        if (!strcmp(nm, "TreasureFullShortCut_00")) { *strip = 1; __atomic_store_n(&treasure_scr, scr, __ATOMIC_RELAXED); }
        if (!verbose) continue;
        for (const char *c = nm; *c; c++) h = (h ^ (uint8_t)*c) * 1099511628211ull;
        if (len < sizeof list - 64) len += (size_t)snprintf(list + len, sizeof list - len, "%s%s", len ? " " : "", nm);
    }
    static uint64_t last;
    static int lines;
    if (verbose && h != last && lines < 200) last = h, lines++, rt_log("menu_cursor: open screens: %s", list);
    *camera = pad && pointer && !map && !bg;
    return pad && map && bg;
}
// The screen is still in the screen manager's array. A screen the game destroyed (a load builds the screens again)
// leaves the array, but its freed memory in the heap stays readable and can still read as an open screen of its
// layout, so a pointer kept from an earlier scan is trusted only while the array holds it. n pointer compares.
static int screen_listed(uint64_t scr) {
    uint64_t sm = screen_mgr();
    if (!sm) return 0;
    int32_t n = (int32_t)rd32(sm + SM_COUNT);
    uint64_t arr = rd64(sm + SM_SCREENS);
    if (n <= 0 || n > 1024 || !ok_at(arr, 8ull * (uint64_t)n)) return 0;
    for (int32_t i = 0; i < n; i++)
        if (rd64(arr + 8ull * (uint64_t)i) == scr) return 1;
    return 0;
}
// A cached screen is currently open. Read at every pad read from the screen the last scan found open, so a click or
// shortcut check follows the screen without waiting for the 100 ms scan: the game keeps its screens, so the one found
// once is the one that opens the next time. A screen that left the screen manager or is no longer that layout (a load
// rebuilt the screens) is forgotten until a scan finds it again.
static int screen_cached_open(const char *layout, volatile uint64_t *cache) {
    uint64_t scr = __atomic_load_n(cache, __ATOMIC_RELAXED);
    if (!scr) return 0;
    if (!game_object(scr, SCR_REQUEST + 1) || !screen_listed(scr)) {
        __atomic_store_n(cache, 0, __ATOMIC_RELAXED);
        return 0;
    }
    if (rd8(scr + SCR_STATE) != SCR_OPENED) return 0;
    char nm[48];
    layout_name(scr, nm, sizeof nm);
    if (strcmp(nm, layout)) { __atomic_store_n(cache, 0, __ATOMIC_RELAXED); return 0; }
    return 1;
}
static int dialogue_shown(void) {
    return screen_cached_open(DIALOGUE_SCREEN, &dialogue_scr);
}
static void layout_size(uint64_t scr, float *lw, float *lh) {
    *lw = 1920, *lh = 1080;
    uint64_t lyt = rd64(scr + SCR_LAYOUT);
    if (!ok_at(lyt, LYT_SIZE + 8)) return;
    float w = rdf(lyt + LYT_SIZE), h = rdf(lyt + LYT_SIZE + 4);
    if (w >= 64 && w <= 8192 && h >= 64 && h <= 8192) *lw = w, *lh = h;
}
// The screen's focusable nodes: an sead OffsetList, head {prev, next} at +0x80, node-to-link offset at +0x94
#define MAX_NODES 512
static int nodes_of(uint64_t scr, uint64_t *node, uint64_t *btn) {
    uint64_t head = scr + SCR_NODES;
    int32_t off = (int32_t)rd32(head + 0x14), n = 0;
    if (off < 0 || off > 0x40) return 0;
    for (uint64_t link = rd64(head + 8); link != head && n < MAX_NODES; link = rd64(link + 8)) {
        if (!ok_at(link, 16)) break;
        uint64_t nd = link - (uint64_t)off;
        if (!ok_at(nd, NODE_SCREEN + 8)) continue;
        uint64_t b = rd64(nd + NODE_BUTTON);
        if (!ok_at(b, BTN_HIT_PANE + 8)) continue;
        node[n] = nd, btn[n] = b, n++;
    }
    return n;
}
static int usable(uint64_t btn) { return !(~rd32(btn + BTN_FLAGS) & BTN_USABLE); }
static uint64_t root_pane(uint64_t btn) {
    uint64_t blyt = rd64(btn + BTN_LAYOUT);
    return ok_at(blyt, LYT_ROOT + 8) ? rd64(blyt + LYT_ROOT) : 0;
}
// Every usable node's shown hit pane lies off the visible layout: the hit panes are stale (TotK never uses touch;
// the dialogue choices' sit far from where the choices are drawn), so the buttons' own parts panes stand for them
static int stale_hit_panes(int n, const uint64_t *btn, float lw, float lh, const Xf *t) {
    int seen = 0;
    for (int i = 0; i < n; i++) {
        if (!usable(btn[i])) continue;
        uint64_t pane = rd64(btn[i] + BTN_HIT_PANE);
        if (!ok_at(pane, PANE_MTX + 0x20) || !pane_shown(pane)) continue;
        float cx, cy, hw, hh, vx, vy;
        pane_box(pane, &cx, &cy, &hw, &hh);
        int in = t ? to_ndc(t, cx, cy, &vx, &vy) && fabsf(vx) <= 1 && fabsf(vy) <= 1
                   : fabsf(cx) <= lw / 2 && fabsf(cy) <= lh / 2;
        seen++;
        if (in) return 0;
    }
    return seen > 0;
}
// The usable node under the pointer, 0: none
static uint64_t node_at(int n, const uint64_t *node, const uint64_t *btn, const Pt *p, float lw, float lh) {
    if (!stale_hit_panes(n, btn, lw, lh, p->t)) {
        for (int i = 0; i < n; i++)
            if (usable(btn[i]) && pane_hit(rd64(btn[i] + BTN_HIT_PANE), p)) return node[i];
        return 0;
    }
    uint64_t found = 0;
    float best = 1e30f;
    for (int i = 0; i < n; i++) {   // parts panes can be several items wide: the nearest centre
        uint64_t pane = root_pane(btn[i]);
        if (!usable(btn[i]) || !pane_hit(pane, p)) continue;
        float cx, cy, hw, hh, d;
        pane_box(pane, &cx, &cy, &hw, &hh);
        d = (cx - p->x) * (cx - p->x) + (cy - p->y) * (cy - p->y);
        if (d < best) best = d, found = node[i];
    }
    return found;
}
// The focus to node: the writes moveBoxCursor makes. The request bit is a byte eui also writes, so it is raised
// again until the focus is there.
static void move_focus(const Focus *f, uint64_t node) {
    memcpy((void *)(uintptr_t)(f->control + CTL_RESERVED), &node, 8);
    memcpy((void *)(uintptr_t)(f->screen + SCR_RESERVED), &node, 8);
    __atomic_fetch_or((uint8_t *)(uintptr_t)(f->screen + SCR_REQUEST), (uint8_t)4, __ATOMIC_SEQ_CST);
}

// Screens with a focus box that are gameplay, not menus: the L ability wheel, the D-pad strips, Autobuild's list, the
// Purah Pad's camera and the map (the stick moves its own cursor there). Dialogue choices are not listed here: they
// are gameplay for the effects gate (menu_fx_blocked exempts them there), but the pointer and the scroll wheel
// still treat them as a menu, so a click picks the choice under the pointer.
static int gameplay_screen(const char *nm) {
    static const char *const names[] = {"ShortCutMainItem_00", "ShortCut_00", "TreasureFullShortCut_00",
                                        "AutoBuilder_00", "CameraPointer_00", "AppMap_00"};
    for (size_t i = 0; i < sizeof names / sizeof *names; i++)
        if (!strcmp(nm, names[i])) return 1;
    return 0;
}

static volatile int32_t g_pointer;   // a menu has the pointer: input_cursor_allowed releases the capture
static volatile int32_t g_map;       // the Purah Pad's map is open (not the Scope): the mouse moves its cursor
static volatile int32_t g_dialogue;  // a dialogue box is on screen and TOTK_DIALOGUE_CLICK is on: left B, right A
static volatile int32_t g_menu;      // a menu screen has the focus box, from either device (the scroll wheel's steps)
static volatile int32_t g_strip;     // a D-pad strip's screen is open (the scroll wheel's steps along it)
static volatile int32_t g_camera;    // the Purah Pad's camera is open (the scroll wheel zooms it)

int menu_cursor_pointer(void) { return __atomic_load_n(&g_pointer, __ATOMIC_RELAXED); }
int menu_cursor_map(void) { return __atomic_load_n(&g_map, __ATOMIC_RELAXED); }
int menu_cursor_dialogue(void) { return __atomic_load_n(&g_dialogue, __ATOMIC_RELAXED); }
int menu_cursor_menu(void) { return __atomic_load_n(&g_menu, __ATOMIC_RELAXED); }
int menu_cursor_strip(void) { return __atomic_load_n(&g_strip, __ATOMIC_RELAXED); }
int menu_cursor_camera(void) { return __atomic_load_n(&g_camera, __ATOMIC_RELAXED); }

static int enabled(void) { return RT_V143 && (settings() & MS_CURSOR); }
// The left click in dialogue: its own setting, on with the menu cursor off too
static int dialogue_enabled(void) { return RT_V143 && (settings() & MS_DIALOGUE); }

static void set_pointer(int on) {
    if (plat_xchg32(&g_pointer, on) == on) return;
    ikb_cursor_update();
    if (on) ikb_pointer_set(0.5f, 0.5f);   // the pointer appears in the middle, not where the capture left it
}

// The pointer on the game's picture, 0..1 from its top left (the present's fit, letterbox or pillarbox)
static int picture_pos(float *px, float *py) {
    float nx, ny, r[4];
    if (!ikb_pointer(&nx, &ny) || !gfx_picture_rect(r) || r[2] <= 0 || r[3] <= 0) return 0;
    *px = (nx - r[0]) / r[2], *py = (ny - r[1]) / r[3];
    return *px >= 0 && *px <= 1 && *py >= 0 && *py <= 1;
}

static void log_screen(const Focus *f, const char *nm, int n, float lw, float lh, const Xf *t, int stale) {
    static uint64_t last;
    static int lines;
    int verbose = (settings() & MS_LOG) != 0;
    if (f->screen == last || (!verbose && lines >= 6)) return;
    last = f->screen, lines++;
    rt_log("menu_cursor: screen %s (layout %gx%g, %d nodes, %s hit panes, draw transform %s)", nm, lw, lh, n,
           stale ? "stale" : "own", t ? "scaled" : "plain");
}

// Once per pad read on the game thread: the pointer's hover and clicks, as pad buttons (A, B) for this read
// Exit to Desktop below To Title Screen (exit_buttons.c): the hidden Switch 2 button (Pa_Button_05) is drawn
// above To Title Screen (Pa_Button_04) in the System tab's slide list, so with TOTK_EXIT_BUTTONS on the two
// buttons' places are swapped: the local translate Y (nn::ui2d::Pane +0x34, of the button root panes' parents
// when they are siblings in the slide list, else of the roots themselves) and the global matrices, so the
// swap shows at once and the next layout calculation keeps it. Checked while the pouch is the focus screen;
// once swapped the order reads right and nothing is written again, unless the game lays the list out afresh.
//
// The local write alone does not move a button: Pane::Calculate recomputes a global matrix only for a pane
// whose IsGlobalMatrixDirty flag (mFlags +0x58, bit 0x10) is set, or below a dirty parent, and
// Pane::SetPositionY is what sets it. Writing +0x34 directly left both subtrees' matrices (the drawn
// button, its hit pane and the focus frame) at the old slots until something else dirtied one of them: in
// play the exit button's subtree was dirtied and moved onto To Title Screen, whose subtree was not, so the
// two overlapped in To Title Screen's slot and a click there could land on To Title Screen.
//
// Marking both subtrees dirty (the first repair) still left the overlap in play, and its repair branch was
// a dead loop: with the locals swapped and the buttons drawn overlapped it only marked them dirty again
// every 100 ms and returned, never writing a drawn matrix. If that recalculation does not reach the pair
// before the list lays itself out afresh from its index order (rewriting the locals), the dirty marks are
// spent on the unswapped places and the overlap is permanent. The drawn places are therefore also written
// directly: every pane of both subtrees (and each hit pane, when it is not already in the subtree) has its
// global matrix Y shifted to its slot, which needs no calculation to show or to be clicked, and the cached
// pair is re-checked at every pad read, so a layout that undoes the swap is undone again at once instead
// of up to 100 ms later. The locals are still swapped and marked dirty, so a calculation that does run
// lands on the same slots and the direct shift becomes a no-op.
//
// Returning from the save or load list broke that repair in a second way: the re-check ran while the
// pouch was covered and animating back, centred an overlapped pair on its own midpoint (moving the
// button that was already in its slot half a step), and then accepted any separation with the right
// order, so To Title Screen stayed a full step too high, drawn over Actions, with Exit to Desktop in
// its slot below an empty one. The re-check therefore runs only while both buttons are shown, keeps
// the locals swapped itself (a fresh layout rewrites them while another screen has the focus), and
// anchors each drawn place to its slot: the parent pane's global Y plus the swapped local and the
// locals below it, animation panes included. A pair displaced but in the right order is put back,
// not just an unswapped or overlapped one.
//
// That still trusted whatever locals it found as the two slots, and the return rewrites one of them
// to another button's slot: in play To Title Screen's local came back as -133 (Actions' slot) instead
// of -194, with Exit to Desktop still at -286, so the pair read as a 153 step, the anchor put To
// Title Screen at drawn -145 over Actions, and the log called that right. The slots are therefore
// remembered from the scan that chose the pair and restored, never re-derived from locals the game
// has since rewritten. A scan that first meets the pair already rewritten checks the slide list's
// other slots: the pair are consecutive entries with Exit to Desktop last, so To Title Screen's slot
// is the one immediately above Exit's, not a higher slot with another button's slot in between.
//
// The pair is chosen by the slide list both buttons hang from, not by name alone: the pouch holds every
// tab's buttons and another tab's list can reuse Pa_Button_04/05, so candidates are paired by their common
// Pa_SlideList_00 ancestor. A button need not be usable (active and enabled) to be moved: during a tab
// switch it may not be, and refusing then left the list as drawn with nothing in the log. Every refusal and
// every state change is logged with the counts and places read, capped, so a session that still overlaps
// says which guard or which overwrite did it.
#define PANE_MTX_DIRTY 0x10   // nn::ui2d::Pane::PaneFlag_IsGlobalMatrixDirty, in mFlags (PANE_FLAG)
enum { EXIT_PANE_CHILDREN = 0x20, EXIT_PANE_LINK = 0x8 };   // pane children, as pane_find below reads them
static void pane_mtx_dirty(uint64_t pane) {
    if (ok_at(pane, PANE_FLAG + 1)) *(volatile uint8_t *)(uintptr_t)(pane + PANE_FLAG) |= PANE_MTX_DIRTY;
}
static int pane_is_named(uint64_t pane, const char *name) {
    if (!ok_at(pane, 0xb0 + 24)) return 0;
    char nm[25];
    memcpy(nm, (const void *)(uintptr_t)(pane + 0xb0), 24);
    nm[24] = 0;
    return !strcmp(nm, name);
}
// The Pa_SlideList_00 the button hangs from, 0 when it is not the System tab's: a PaCommonBtnThin_00 part
// named Pa_Button_04/05 under a slide list. The pouch holds every tab's buttons, and another tab's list can
// reuse the names, so the name alone is not enough to write to a pane; the list itself tells pairs apart.
static uint64_t exit_button_list(uint64_t btn, uint64_t pane, const char *name) {
    char parts[48];
    layout_name(btn - SCR_LAYOUT + BTN_LAYOUT, parts, sizeof parts);   // the button's parts layout
    if (strcmp(parts, "PaCommonBtnThin_00") || !pane_is_named(pane, name)) return 0;
    uint64_t p = pane;
    for (int depth = 0; depth < 8; depth++) {
        p = ok_at(p, PANE_PARENT + 8) ? rd64(p + PANE_PARENT) : 0;
        if (!p) return 0;
        if (pane_is_named(p, "Pa_SlideList_00")) return p;
    }
    return 0;
}
static int pane_under(uint64_t pane, uint64_t ancestor) {
    for (int depth = 0; pane && depth < 16; depth++) {
        if (pane == ancestor) return 1;
        pane = ok_at(pane, PANE_PARENT + 8) ? rd64(pane + PANE_PARENT) : 0;
    }
    return 0;
}
// Shift the global matrix Y of a pane and every pane below it: the drawn button, its text and background,
// and the focus frame that follows the hit pane all move together, with no layout calculation in between.
static void pane_shift_subtree(uint64_t pane, float dy, int depth, int *budget) {
    if (!pane || depth > 12 || *budget <= 0 || !ok_at(pane, PANE_MTX + 0x20)) return;
    (*budget)--;
    float g = rdf(pane + PANE_MTX + 0x1c) + dy;
    if (isfinite(g)) memcpy((void *)(uintptr_t)(pane + PANE_MTX + 0x1c), &g, 4);
    pane_mtx_dirty(pane);
    uint64_t head = pane + EXIT_PANE_CHILDREN;
    for (uint64_t link = rd64(head); link != head && *budget > 0; link = rd64(link)) {
        if (!ok_at(link, 16)) return;
        uint64_t child = link - EXIT_PANE_LINK;
        if (!ok_at(child, PANE_MTX + 0x20) || rd64(child + PANE_PARENT) != pane) return;
        pane_shift_subtree(child, dy, depth + 1, budget);
    }
}
// The pair the last full scan chose, re-checked at every pad read (exit_button_enforce): the scan itself
// reads every node of the pouch, which is too much per read, but the pair's own places are four reads.
static uint64_t exit_root[2], exit_btn[2], exit_at[2];
static float exit_step;
static float exit_slot_y[2];   // the remembered local slots: To Title above, Exit below
static int exit_cached, exit_slots_known;
static int exit_log_lines;
static void exit_log_state(int state, const char *what, float cy0, float cy1, float y0, float y1) {
    static int last = -1;
    if (state == last || exit_log_lines >= 24) return;
    last = state, exit_log_lines++;
    rt_log("menu_cursor: Exit to Desktop order %s: drawn y %.1f (To Title) / %.1f (Exit), local y %.1f / %.1f, "
           "step %.1f (TOTK_EXIT_BUTTONS)",
           what, cy0, cy1, y0, y1, exit_step);
}
// Where a cached button belongs, from its slot rather than from where it is drawn now: its parent
// pane's global Y, the swapped local at the level the scan chose, and every local below that level
// down to the root (an animation pane between wrapper and root keeps its offset). The root's base
// adjustment, the gap between its box centre and its matrix translation, is added back. 0 when the
// chain cannot be read or is scaled, and the caller falls back to the other button's anchor.
static int exit_want_cy(int k, float cy, float *want) {
    uint64_t at = exit_at[k], root = exit_root[k];
    if (!ok_at(at, 0x38) || !ok_at(root, PANE_MTX + 0x20)) return 0;
    uint64_t parent = rd64(at + PANE_PARENT);
    if (!parent || !ok_at(parent, PANE_MTX + 0x20)) return 0;
    if (fabsf(rdf(parent + PANE_MTX + 0x14) - 1) > 0.01f) return 0;   // scaled: locals are not layout units
    float y = rdf(parent + PANE_MTX + 0x1c) + rdf(at + 0x34);
    int depth = 0;
    for (uint64_t p = root; p != at;) {
        if (!p || !ok_at(p, 0x38) || ++depth > 16) return 0;
        y += rdf(p + 0x34);
        p = rd64(p + PANE_PARENT);
        if (!p) return 0;
    }
    y += cy - rdf(root + PANE_MTX + 0x1c);
    if (!isfinite(y) || fabsf(y) > 2000) return 0;
    *want = y;
    return 1;
}
// Put the cached pair in its slots: the locals kept swapped (a fresh layout rewrites them while the
// save or load list has the focus, and the scan that swaps them runs only in the pouch), then each
// drawn place shifted to its anchored slot. Already right: nothing is written. While either button
// is not shown (the pouch covered by the save or load list, or animating back from it) nothing is
// touched: those places are stale or mid-animation, and shifting matrices there is what left the
// pair displaced on return.
static void exit_button_enforce(void) {
    if (!exit_cached) return;
    if (!pane_is_named(exit_root[0], "Pa_Button_04") || !pane_is_named(exit_root[1], "Pa_Button_05")) {
        exit_cached = 0, exit_slots_known = 0;   // screens rebuilt: the next scan chooses the pair again
        return;
    }
    if (!pane_shown(exit_root[0]) || !pane_shown(exit_root[1])) return;
    float cx[2], cy[2], hw[2], hh[2];
    for (int k = 0; k < 2; k++) pane_box(exit_root[k], &cx[k], &cy[k], &hw[k], &hh[k]);
    if (!isfinite(cy[0]) || !isfinite(cy[1]) || fabsf(cx[1] - cx[0]) > fmaxf(hw[0], hw[1]) * 2) return;
    if (!ok_at(exit_at[0], 0x38) || !ok_at(exit_at[1], 0x38)) return;
    float y[2] = {rdf(exit_at[0] + 0x34), rdf(exit_at[1] + 0x34)};
    if (!isfinite(y[0]) || !isfinite(y[1]) || fabsf(y[0]) > 2000 || fabsf(y[1]) > 2000) return;
    if (!exit_slots_known) return;   // no remembered slots: the scan sets them, enforce never invents them
    exit_step = exit_slot_y[0] - exit_slot_y[1];
    int locals_rewritten = 0;
    for (int k = 0; k < 2; k++) {
        if (fabsf(y[k] - exit_slot_y[k]) >= 0.5f) {
            locals_rewritten = 1;
            memcpy((void *)(uintptr_t)(exit_at[k] + 0x34), &exit_slot_y[k], 4);
        }
        pane_mtx_dirty(exit_at[k]);
        pane_mtx_dirty(exit_root[k]);
        if (ok_at(exit_btn[k], BTN_HIT_PANE + 8)) pane_mtx_dirty(rd64(exit_btn[k] + BTN_HIT_PANE));
    }
    float want[2];
    int anchored[2] = {exit_want_cy(0, cy[0], &want[0]), exit_want_cy(1, cy[1], &want[1])};
    if (anchored[0] && !anchored[1]) want[1] = want[0] - exit_step;
    if (anchored[1] && !anchored[0]) want[0] = want[1] + exit_step;
    if (!anchored[0] && !anchored[1]) {
        if (cy[1] < cy[0] - 4) return;   // ordered but displaced, with no anchor to say where the slots are
        float mid = (cy[0] + cy[1]) * 0.5f;
        want[0] = mid + exit_step * 0.5f, want[1] = mid - exit_step * 0.5f;
    }
    int shifted = 0;
    for (int k = 0; k < 2; k++) {
        float dy = want[k] - cy[k];
        if (fabsf(dy) < 0.5f) continue;
        shifted = 1;
        int budget = 256;
        pane_shift_subtree(exit_at[k], dy, 0, &budget);
        uint64_t hit = ok_at(exit_btn[k], BTN_HIT_PANE + 8) ? rd64(exit_btn[k] + BTN_HIT_PANE) : 0;
        if (hit && !pane_under(hit, exit_at[k])) {
            budget = 256;
            pane_shift_subtree(hit, dy, 0, &budget);
        }
    }
    if (!shifted && !locals_rewritten) {
        exit_log_state(0, "right, Exit below To Title", cy[0], cy[1], y[0], y[1]);
        return;
    }
    if (locals_rewritten)
        exit_log_state(4, "locals rewritten by the game, remembered slots restored", cy[0], cy[1], y[0], y[1]);
    else
        exit_log_state(1,
                       cy[1] > cy[0] + 4 ? "was unswapped, matrices shifted"
                       : fabsf(cy[0] - cy[1]) <= 4 ? "was overlapped, matrices shifted"
                                                    : "was displaced, matrices shifted",
                       cy[0], cy[1], y[0], y[1]);
}
static void exit_button_order(const Focus *f) {
    static uint64_t node[MAX_NODES], btn[MAX_NODES];
    int n = nodes_of(f->screen, node, btn);
    // Candidates per button: shown, of the right part, under a slide list. Named counts every button of the
    // name, shown or not, so the log tells a hidden pair from a missing one.
    enum { MAX_CAND = 8 };
    uint64_t cand_root[2][MAX_CAND], cand_btn[2][MAX_CAND], cand_list[2][MAX_CAND];
    int cand_usable[2][MAX_CAND], cand_n[2] = {0, 0}, named[2] = {0, 0}, shown[2] = {0, 0};
    char parts_seen[48] = "";
    for (int i = 0; i < n; i++) {
        uint64_t pane = root_pane(btn[i]);
        int k = pane_is_named(pane, "Pa_Button_04") ? 0 : pane_is_named(pane, "Pa_Button_05") ? 1 : -1;
        if (k < 0) continue;
        named[k]++;
        if (!pane_shown(pane)) continue;
        shown[k]++;
        if (!parts_seen[0]) layout_name(btn[i] - SCR_LAYOUT + BTN_LAYOUT, parts_seen, sizeof parts_seen);
        uint64_t list = exit_button_list(btn[i], pane, k ? "Pa_Button_05" : "Pa_Button_04");
        if (!list || cand_n[k] >= MAX_CAND) continue;
        int c = cand_n[k]++;
        cand_root[k][c] = pane, cand_btn[k][c] = btn[i], cand_list[k][c] = list;
        cand_usable[k][c] = usable(btn[i]);
    }
    // The pair: one of each under the same slide list, usable ones first. Exactly one of each overall is
    // accepted even if their lists read apart, and said so in the log.
    int pick[2] = {-1, -1}, pick_score = -1;
    for (int a = 0; a < cand_n[0]; a++)
        for (int b = 0; b < cand_n[1]; b++) {
            if (cand_list[0][a] != cand_list[1][b]) continue;
            int score = cand_usable[0][a] + cand_usable[1][b];
            if (score > pick_score) pick_score = score, pick[0] = a, pick[1] = b;
        }
    if (pick[0] < 0 && cand_n[0] == 1 && cand_n[1] == 1) pick[0] = pick[1] = 0, pick_score = -2;
    if (pick[0] < 0) {
        static int refused;
        if (!refused && (named[0] || named[1]))
            refused = 1, exit_log_lines++,
            rt_log("menu_cursor: Exit to Desktop order left alone: named %d/%d, shown %d/%d, slide-list "
                   "candidates %d/%d, first parts %s (TOTK_EXIT_BUTTONS)",
                   named[0], named[1], shown[0], shown[1], cand_n[0], cand_n[1], parts_seen);
        return;
    }
    uint64_t root[2], button[2];
    for (int k = 0; k < 2; k++) root[k] = cand_root[k][pick[k]], button[k] = cand_btn[k][pick[k]];
    float cx[2], cy[2], hw[2], hh[2];
    for (int k = 0; k < 2; k++) pane_box(root[k], &cx[k], &cy[k], &hw[k], &hh[k]);
    if (!isfinite(cx[0]) || !isfinite(cx[1]) || !isfinite(cy[0]) || !isfinite(cy[1])) return;
    if (fabsf(cx[1] - cx[0]) > fmaxf(hw[0], hw[1]) * 2) {   // not the same column: not the pair meant
        exit_log_state(2, "refused, not one column", cy[0], cy[1], cx[0], cx[1]);
        return;
    }
    // The panes whose local Y holds the places: the roots, or their sibling wrappers in the slide list,
    // whichever level actually differs. A level that reads equal cannot be swapped into place.
    uint64_t at[2] = {root[0], root[1]};
    uint64_t parent[2] = {rd64(root[0] + PANE_PARENT), rd64(root[1] + PANE_PARENT)};
    if (parent[0] && parent[1] && parent[0] != parent[1] && ok_at(parent[0], 0x38) && ok_at(parent[1], 0x38) &&
        rd64(parent[0] + PANE_PARENT) == rd64(parent[1] + PANE_PARENT) &&
        fabsf(rdf(parent[1] + 0x34) - rdf(parent[0] + 0x34)) > fabsf(rdf(root[1] + 0x34) - rdf(root[0] + 0x34)))
        at[0] = parent[0], at[1] = parent[1];
    if (at[0] == at[1]) return;
    float y[2] = {rdf(at[0] + 0x34), rdf(at[1] + 0x34)};
    if (!isfinite(y[0]) || !isfinite(y[1]) || fabsf(y[0]) > 2000 || fabsf(y[1]) > 2000) return;
    float hi = fmaxf(y[0], y[1]), lo = fminf(y[0], y[1]);
    int same_pair = exit_cached && exit_slots_known && exit_root[0] == root[0] && exit_root[1] == root[1] &&
                    exit_at[0] == at[0] && exit_at[1] == at[1];
    if (same_pair) {
        hi = exit_slot_y[0], lo = exit_slot_y[1];   // remembered slots win over locals rewritten since
    } else if (hi - lo >= 10 && cand_list[0][pick[0]] == cand_list[1][pick[1]]) {
        // First sight of this pair, possibly already rewritten by a return from save/load: the pair are
        // consecutive slide-list entries with Exit last, so To Title's slot is the list slot immediately
        // above Exit's. A higher local with another button's slot between it and Exit's is that other
        // button's slot (Actions' -133 over the pair's -194/-286 in play), not To Title's.
        uint64_t list = cand_list[0][pick[0]];
        float slots[MAX_NODES];
        int slot_n = 0, hi_shared = 0;
        for (int i = 0; i < n; i++) {
            uint64_t pane = root_pane(btn[i]);
            if (!pane || !pane_shown(pane) || !pane_under(pane, list)) continue;
            char nm[25];
            if (!ok_at(pane, 0xb0 + 24)) continue;
            memcpy(nm, (const void *)(uintptr_t)(pane + 0xb0), 24);
            nm[24] = 0;
            if (strncmp(nm, "Pa_Button_", 10)) continue;
            uint64_t slot_at = at[0] == root[0] ? pane : rd64(pane + PANE_PARENT);
            if (!slot_at || !ok_at(slot_at, 0x38)) continue;
            float slot_y = rdf(slot_at + 0x34);
            if (!isfinite(slot_y) || fabsf(slot_y) > 2000) continue;
            if (slot_n < MAX_NODES) slots[slot_n++] = slot_y;
            if (pane != root[0] && pane != root[1] && fabsf(slot_y - hi) <= 0.5f) hi_shared = 1;
        }
        float above_lo = 0;
        int have_above = 0;
        for (int i = 0; i < slot_n; i++)
            if (slots[i] > lo + 0.5f && (!have_above || slots[i] < above_lo)) above_lo = slots[i], have_above = 1;
        if (have_above && above_lo < hi - 0.5f) {
            hi = above_lo;   // a list slot sits between the found local and Exit's: that slot is To Title's
        } else if (hi_shared) {
            // No pane sits in To Title's slot because its local was rewritten onto the button above
            // (Actions at -133, the -194 slot empty): one list pitch below the shared slot is its own.
            float pitch = 0;
            for (int i = 0; i < slot_n; i++)
                for (int j = 0; j < slot_n; j++) {
                    float d = slots[i] - slots[j];
                    if (d >= 10 && d < hi - lo && (!pitch || d < pitch)) pitch = d;
                }
            if (pitch && hi - pitch > lo + 10) hi -= pitch;
        }
    }
    float step = hi - lo;
    if (step < 10) step = hh[0] + hh[1];   // authored at one place: a button's height apart is the slot step
    if (step < 10 || step > 400) {
        exit_log_state(3, "refused, no list step", cy[0], cy[1], y[0], y[1]);
        return;
    }
    if (hi - lo < 10) hi = lo + step;   // one authored place: To Title takes the slot above it
    for (int k = 0; k < 2; k++) exit_root[k] = root[k], exit_btn[k] = button[k], exit_at[k] = at[k];
    exit_slot_y[0] = hi, exit_slot_y[1] = lo;
    exit_step = step, exit_cached = 1, exit_slots_known = 1;
    // The locals into their remembered slots (To Title above, Exit below), marked dirty as
    // SetPositionY would, so a layout calculation that runs keeps the swap; the drawn matrices
    // follow at once in exit_button_enforce, whether or not that calculation reaches the pair
    // before the list is laid out afresh.
    float want_y[2] = {hi, lo};
    for (int k = 0; k < 2; k++) {
        if (fabsf(y[k] - want_y[k]) >= 0.5f) memcpy((void *)(uintptr_t)(at[k] + 0x34), &want_y[k], 4);
        pane_mtx_dirty(at[k]);
        pane_mtx_dirty(root[k]);
        pane_mtx_dirty(rd64(button[k] + BTN_HIT_PANE));
    }
    static int scanned;
    if (!scanned)
        scanned = 1, exit_log_lines++,
        rt_log("menu_cursor: Exit to Desktop pair found: named %d/%d, candidates %d/%d, usable %d/%d, "
               "drawn y %.1f / %.1f, local y %.1f / %.1f, step %.1f%s (TOTK_EXIT_BUTTONS)",
               named[0], named[1], cand_n[0], cand_n[1], cand_usable[0][pick[0]], cand_usable[1][pick[1]],
               cy[0], cy[1], y[0], y[1], step, pick_score == -2 ? ", lists read apart" : "");
    exit_button_enforce();
}

void menu_cursor_poll(uint64_t *buttons) {
    static int inited, pending_a, held_l, held_r, anchored;
    static uint64_t pending_node, pending_until, hold_until, hold_bit, menu_seen;
    static uint64_t ptr_node, last_focus;   // the item the pointer last pointed at, the focus at the last read
    static float last_px = -1, last_py = -1, anchor_px, anchor_py;
    if (!inited) {
        inited = 1;
        main_lo = MOD_MAIN_BASE, main_hi = MOD_MAIN_BASE + MAIN_SIZE;
        if (RT_V143) rt_log("menu_cursor: on for 1.4.3 (TOTK_MENU_CURSOR=0 turns it off)");
    }
    // The map zoom of the gameplay tweaks (gameplay_tweaks.c map_zoom_allowed) acts only on the map found here, so with
    // the menu cursor off and that zoom on, the map is still looked for, as the dialogue is for dialogue_click; the
    // pointer and the menus stay off (#1376).
    // Exit to Desktop's place in the pouch (exit_button_order) is kept whichever device is in use and with the
    // menu cursor off: the pair is chosen by a full scan at most every 100 ms while the setting is on, and
    // its drawn places are re-checked at every pad read, so a layout that undoes the swap between scans is
    // undone again before the next frame is drawn from it.
    if (RT_V143 && cfg_bool("TOTK_EXIT_BUTTONS")) {
        exit_button_enforce();
        static uint64_t exit_at;
        uint64_t t = plat_now_ms();
        if (!exit_at || t - exit_at >= 100) {
            exit_at = t;
            Focus pf = focus_now();
            char pnm[48] = "";
            if (pf.screen) layout_name(pf.screen, pnm, sizeof pnm);
            if (pf.screen && !strcmp(pnm, "Pouch_00")) exit_button_order(&pf);
        }
    }
    int cursor = enabled(), talk = dialogue_enabled(), zoom = !cursor && RT_V143 && gameplay_tweaks_map_zoom();
    if (!cursor && !talk && !zoom) {
        set_pointer(0);
        __atomic_store_n(&g_map, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_dialogue, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_menu, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_strip, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_camera, 0, __ATOMIC_RELAXED);
        return;
    }
    // The open screens are scanned every 100 ms, not at every pad read: each screen costs memory queries
    uint64_t now = plat_now_ms();
    static uint64_t map_at;
    static int map, map_logged, dialogue_logged, strip, camera;
    if (!map_at || now - map_at >= 100) map_at = now, map = map_open(&strip, &camera);
    // Between two lines of a conversation the game closes the box and opens it again, so a click made in that gap still
    // counts as dialogue for DIALOGUE_GAP_MS after the box was last open. The first clicks after a conversation fall
    // in it too and are B or A, as they are for a player who taps the button through the last line.
    // TOTK_MENU_CURSOR_LOG=1 logs how long each gap was.
    static uint64_t dialogue_seen;
    int box = talk && dialogue_shown();
    if (!talk) dialogue_seen = 0;
    if (box) {
        static int gap_lines;
        uint64_t gap = dialogue_seen ? now - dialogue_seen : 0;
        if (gap > 30 && gap < 5000 && gap_lines < 100 && (settings() & MS_LOG))
            gap_lines++, rt_log("menu_cursor: the dialogue box was closed for %llu ms", (unsigned long long)gap);
        dialogue_seen = now;
    }
    int dialogue = box || (dialogue_seen && now - dialogue_seen < DIALOGUE_GAP_MS);
    if (dialogue && !dialogue_logged)
        dialogue_logged = 1, rt_log("menu_cursor: a dialogue box is open (" DIALOGUE_SCREEN "): left click is B, "
                                    "right click A (TOTK_DIALOGUE_CLICK=1)");
    __atomic_store_n(&g_dialogue, dialogue, __ATOMIC_RELAXED);
    if (!cursor) {
        set_pointer(0);
        if (zoom && map && !map_logged) {
            map_logged = 1;
            rt_log("menu_cursor: the map is open: the mouse moves its cursor and the scroll wheel zooms "
                   "(gameplay_map_zoom; menu_cursor = 0 leaves the menus alone)");
        }
        __atomic_store_n(&g_map, zoom ? map : 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_menu, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_strip, 0, __ATOMIC_RELAXED);
        __atomic_store_n(&g_camera, 0, __ATOMIC_RELAXED);
        return;
    }
    __atomic_store_n(&g_strip, strip, __ATOMIC_RELAXED);
    __atomic_store_n(&g_camera, camera, __ATOMIC_RELAXED);
    Focus f = focus_now();
    char nm[48] = "";
    if (f.screen) layout_name(f.screen, nm, sizeof nm);
    if (map && !map_logged) map_logged = 1, rt_log("menu_cursor: the map is open: the mouse moves its cursor");
    __atomic_store_n(&g_map, map, __ATOMIC_RELAXED);
    // With the gamepad as the last device the menus stay as they are on the console: no pointer, the capture kept.
    // Moving the mouse (or a key) makes keyboard and mouse the last device and the pointer comes.
    __atomic_store_n(&g_menu, f.screen && !gameplay_screen(nm) && !map, __ATOMIC_RELAXED);
    int menu = f.screen && !gameplay_screen(nm) && ikb_foreground() && input_kbm_last();
    if (menu) menu_seen = now;
    // A menu's focus gap (a tab switch, a popup opening: no focus box for a frame or two) keeps the pointer where it
    // is, for up to 300 ms: releasing it there captured it again and centred it when the next tab took the focus
    int gap = !menu && !f.screen && menu_seen && now - menu_seen < 300 && ikb_foreground() && input_kbm_last();
    set_pointer(menu || gap);
    int l = ikb_down(KEY_MOUSE_L), r = ikb_down(KEY_MOUSE_R);
    int click_l = l && !held_l, click_r = r && !held_r;
    held_l = l, held_r = r;
    if (now < hold_until) {   // a click's button, held for 60 ms so the game sees one press whatever its read rate
        *buttons |= hold_bit;
        return;
    }
    if (gap) return;   // a click's focus request waits for the next screen
    if (!menu) { pending_a = 0, anchored = 0, ptr_node = last_focus = 0; last_px = last_py = -1; return; }
    if (pending_a) {   // the focus asked for by a click: A once it is there
        if (rd64(f.control + CTL_ACTIVE) == pending_node) {
            pending_a = 0, hold_until = now + 60, hold_bit = 1ull << B_A;
            *buttons |= hold_bit;
            return;
        }
        if (now > pending_until) pending_a = 0;
        else move_focus(&f, pending_node);
        return;
    }
    if (click_r) { hold_until = now + 60, hold_bit = 1ull << B_B; *buttons |= hold_bit; return; }
    float px, py;
    if (!picture_pos(&px, &py)) return;
    // The focus moved to another item than the pointer's (the scroll wheel, the keys, the pad): the pointer takes it
    // back only after it has left a dead zone of DEAD_ZONE layout units around where it was then, so a hand resting on
    // the mouse does not undo a scroll. A click still acts at once.
    if (f.node != last_focus) {
        if (f.node != ptr_node) anchored = 1, anchor_px = px, anchor_py = py;
        last_focus = f.node;
    }
    int moved = fabsf(px - last_px) > 0.001f || fabsf(py - last_py) > 0.001f;
    if (!moved && !click_l) return;
    last_px = px, last_py = py;
    float lw, lh;
    layout_size(f.screen, &lw, &lh);
    if (anchored && !click_l && fabsf(px - anchor_px) * lw < DEAD_ZONE && fabsf(py - anchor_py) * lh < DEAD_ZONE)
        return;
    anchored = 0;
    Xf xf = screen_xf(f.screen);
    Pt p = {(px - 0.5f) * lw, (0.5f - py) * lh, px * 2 - 1, 1 - py * 2, NULL};
    if (xf.ok && !xf_plain(&xf, lw, lh)) p.t = &xf;
    static uint64_t node[MAX_NODES], btn[MAX_NODES];
    int n = nodes_of(f.screen, node, btn);
    log_screen(&f, nm, n, lw, lh, p.t, n && stale_hit_panes(n, btn, lw, lh, p.t));
    uint64_t at = n ? node_at(n, node, btn, &p, lw, lh) : 0;
    if (!at) return;
    ptr_node = at;
    if (at != f.node) move_focus(&f, at);
    if (click_l) {
        if (at == f.node) { hold_until = now + 60, hold_bit = 1ull << B_A; *buttons |= hold_bit; }
        else pending_a = 1, pending_node = at, pending_until = now + 300;
    }
}

// The open screens once, for an open ability wheel, D-pad strip or the chest's strip: each one found is cached
// for screen_cached_open. 1: one of them is open.
static int scan_shortcut_screens(void) {
    uint64_t sm = screen_mgr();
    if (!sm) return 0;
    int32_t n = (int32_t)rd32(sm + SM_COUNT);
    uint64_t arr = rd64(sm + SM_SCREENS);
    if (n <= 0 || n > 1024 || !ok_at(arr, 8ull * (uint64_t)n)) return 0;
    int found = 0;
    for (int32_t i = 0; i < n; i++) {
        uint64_t scr = rd64(arr + 8ull * (uint64_t)i);
        if (!game_object(scr, SCR_REQUEST + 1) || rd8(scr + SCR_STATE) != SCR_OPENED) continue;
        char nm[48];
        layout_name(scr, nm, sizeof nm);
        if (!strcmp(nm, "ShortCutMainItem_00")) { __atomic_store_n(&wheel_scr, scr, __ATOMIC_RELAXED); found = 1; }
        else if (!strcmp(nm, "ShortCut_00")) { __atomic_store_n(&strip_scr, scr, __ATOMIC_RELAXED); found = 1; }
        else if (!strcmp(nm, "TreasureFullShortCut_00")) { __atomic_store_n(&treasure_scr, scr, __ATOMIC_RELAXED); found = 1; }
    }
    return found;
}
// The L ability wheel, a D-pad strip (materials, weapons, shields, bows) or the chest's full-pouch strip is open:
// 1 / 0, -1 with the menu cursor off (the screens are not read). input.c asks while L or the D-pad is held,
// before it gives the mouse to their selectors:
// L also soothes the horse and turns menu tabs, the D-pad does other things too.
int menu_cursor_shortcut(void) {
    if (!enabled()) return -1;
    Focus f = focus_now();
    char nm[48] = "";
    if (f.screen) layout_name(f.screen, nm, sizeof nm);
    if (f.screen && (!strcmp(nm, "ShortCutMainItem_00") || !strcmp(nm, "ShortCut_00") ||
                     !strcmp(nm, "TreasureFullShortCut_00")))
        return 1;
    // On 1.4.3 the wheel (ShortCutMainItem_00), the strips (ShortCut_00) and the chest's strip
    // (TreasureFullShortCut_00) open without the focus box, so their screens are read directly: the cached ones
    // first, and while one of them was never found (or was forgotten), a scan of the open screens at most every
    // 20 ms, so the first open after a load is seen without waiting for menu_cursor_poll's 100 ms scan.
    if (screen_cached_open("ShortCutMainItem_00", &wheel_scr) || screen_cached_open("ShortCut_00", &strip_scr) ||
        screen_cached_open("TreasureFullShortCut_00", &treasure_scr))
        return 1;
    if (!__atomic_load_n(&wheel_scr, __ATOMIC_RELAXED) || !__atomic_load_n(&strip_scr, __ATOMIC_RELAXED) ||
        !__atomic_load_n(&treasure_scr, __ATOMIC_RELAXED)) {
        static volatile uint64_t scan_at;
        uint64_t now = plat_now_ms(), prev = __atomic_load_n(&scan_at, __ATOMIC_RELAXED);
        if (!prev || now - prev >= 20) {
            __atomic_store_n(&scan_at, now, __ATOMIC_RELAXED);
            if (scan_shortcut_screens()) return 1;
        }
    }
    return 0;
}

// ---- The game's menus for quicksave.c, on the game thread: the same reads and focus writes as above, by name
// nn::ui2d::Pane: its name (+0xb0, 24 characters) and its children, an intrusive list whose links (+0x8 in each
// child) start at +0x20
enum { PANE_CHILDREN = 0x20, PANE_LINK = 0x8, PANE_NAME = 0xb0, PANE_NAME_MAX = 24 };
static int pane_named(uint64_t pane, const char *name) {
    if (!ok_at(pane, PANE_NAME + PANE_NAME_MAX)) return 0;
    char nm[PANE_NAME_MAX + 1];
    memcpy(nm, (const void *)(uintptr_t)(pane + PANE_NAME), PANE_NAME_MAX);
    nm[PANE_NAME_MAX] = 0;
    return !strcmp(nm, name);
}
// The pane called name in the tree under pane, depth first, 0: none
static uint64_t pane_find(uint64_t pane, const char *name, int depth) {
    if (pane_named(pane, name)) return pane;
    if (depth >= 6 || !ok_at(pane, PANE_NAME + PANE_NAME_MAX)) return 0;
    uint64_t head = pane + PANE_CHILDREN;
    int n = 0;
    for (uint64_t link = rd64(head); link != head && n < 64; link = rd64(link), n++) {
        if (!ok_at(link, 16)) return 0;
        uint64_t child = link - PANE_LINK;
        if (!ok_at(child, PANE_NAME + PANE_NAME_MAX) || rd64(child + PANE_PARENT) != pane) return 0;
        uint64_t hit = pane_find(child, name, depth + 1);
        if (hit) return hit;
    }
    return 0;
}

int menu_ui_open(const char *layout) {
    return menu_ui_open_mask(&layout, 1) != 0;
}

// Single-pass screen scan for multiple layout names (vk_dlaa_game_present checks 6 screens every frame in rerun2:
// upstream #1906 scanned 3, rerun2 adds the title and its save lists).
unsigned menu_ui_open_mask(const char *const *layouts, int count) {
    if (count <= 0) return 0;
    main_range();
    uint64_t sm = screen_mgr();
    if (!sm) return 0;
    int32_t n = (int32_t)rd32(sm + SM_COUNT);
    uint64_t arr = rd64(sm + SM_SCREENS);
    if (n <= 0 || n > 1024 || !ok_at(arr, 8ull * (uint64_t)n)) return 0;
    unsigned mask = 0, full = count >= 32 ? ~0u : (1u << count) - 1u;
    for (int32_t i = 0; i < n && mask != full; i++) {
        uint64_t scr = rd64(arr + 8ull * (uint64_t)i);
        if (!game_object(scr, SCR_REQUEST + 1) || rd8(scr + SCR_STATE) != SCR_OPENED) continue;
        char nm[48];
        layout_name(scr, nm, sizeof nm);
        for (int k = 0; k < count; k++)
            if (!(mask & (1u << k)) && !strcmp(nm, layouts[k])) mask |= 1u << k;
    }
    return mask;
}

// The title or a game menu is up, for the host effects' gate (vk_contact.c, vk_color.c): no reflections,
// god rays, contact shadows/AO or colour grade over the title or a
// menu, and a clean fade back in when play resumes. Read from the open screens directly, whichever device is
// in use and with the menu cursor off too: the title (Title_00 and the save lists it opens), any screen with
// the focus box that is not gameplay (inventory, options, shops), and the Purah Pad's menu background (the
// map and the pad's tabs). Dialogue, the ability wheel, the D-pad strips and the Purah camera are play and
// stay unblocked, so effects keep working there. A plain dialogue line has no focus box, but its choices do:
// the same MessageDialog_00 screen takes the focus while the options are up, so without its exemption below the
// gate read a conversation as a menu and dropped every effect (and the colour grade) for as long as the player
// was choosing, then faded them back in on the next line. The title, save-list and pad-background screens above
// still block first, so a dialogue opened over one of those (a save confirmation) keeps the effects off; a
// cutscene or a loading screen has no screen of these kinds
// and cannot be told from play, so effects may run there if the game draws a G-buffer for them. Scanned at
// most every 50 ms and cached, from whichever thread asks first.
int menu_fx_blocked(void) {
    if (!RT_V143) return 0;
    static volatile int32_t cached;
    static volatile uint64_t scanned_at;
    uint64_t now = plat_now_ms(), prev = __atomic_load_n(&scanned_at, __ATOMIC_RELAXED);
    if (prev && now - prev < 50) return __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (!__atomic_compare_exchange_n(&scanned_at, &prev, now, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
        return __atomic_load_n(&cached, __ATOMIC_RELAXED);
    main_range();
    int blocked = 0;
    uint64_t sm = screen_mgr();
    if (sm) {
        int32_t n = (int32_t)rd32(sm + SM_COUNT);
        uint64_t arr = rd64(sm + SM_SCREENS);
        if (n > 0 && n <= 1024 && ok_at(arr, 8ull * (uint64_t)n))
            for (int32_t i = 0; i < n && !blocked; i++) {
                uint64_t scr = rd64(arr + 8ull * (uint64_t)i);
                if (!game_object(scr, SCR_REQUEST + 1) || rd8(scr + SCR_STATE) != SCR_OPENED) continue;
                char nm[48];
                layout_name(scr, nm, sizeof nm);
                blocked = !strcmp(nm, "Title_00") || !strcmp(nm, "SystemLoadList_00") ||
                          !strcmp(nm, "SystemSaveLoad_00") || !strcmp(nm, "AppMenuBG_00");
            }
    }
    if (!blocked) {
        Focus f = focus_now();
        char nm[48] = "";
        if (f.screen) layout_name(f.screen, nm, sizeof nm);
        blocked = f.screen && !gameplay_screen(nm) && strcmp(nm, DIALOGUE_SCREEN);
    }
    __atomic_store_n(&cached, blocked, __ATOMIC_RELAXED);
    return blocked;
}

// The title menu or one of its save lists is up, for the title's own gate (vk_color.c, vk_dlaa.c, vk_fsr.c):
// menu_fx_blocked already keeps the scene effects and the colour grade off the title, but a game menu keeps
// SMAA in the FXAA's place and the FSR 1 window scale, and frame generation ran there because its
// screen list (vk_dlaa.c vk_dlaa_game_present) never named the title. The title is the game's own menu with only
// the exit-to-desktop button added (exit_buttons.c), so its picture stays the game's: no host shader over it.
// Scanned at most every 50 ms and cached, like menu_fx_blocked.
int menu_title_open(void) {
    if (!RT_V143) return 0;
    static volatile int32_t cached;
    static volatile uint64_t scanned_at;
    uint64_t now = plat_now_ms(), prev = __atomic_load_n(&scanned_at, __ATOMIC_RELAXED);
    if (prev && now - prev < 50) return __atomic_load_n(&cached, __ATOMIC_RELAXED);
    if (!__atomic_compare_exchange_n(&scanned_at, &prev, now, 0, __ATOMIC_RELAXED, __ATOMIC_RELAXED))
        return __atomic_load_n(&cached, __ATOMIC_RELAXED);
    main_range();
    int title = 0;
    uint64_t sm = screen_mgr();
    if (sm) {
        int32_t n = (int32_t)rd32(sm + SM_COUNT);
        uint64_t arr = rd64(sm + SM_SCREENS);
        if (n > 0 && n <= 1024 && ok_at(arr, 8ull * (uint64_t)n))
            for (int32_t i = 0; i < n && !title; i++) {
                uint64_t scr = rd64(arr + 8ull * (uint64_t)i);
                if (!game_object(scr, SCR_REQUEST + 1) || rd8(scr + SCR_STATE) != SCR_OPENED) continue;
                char nm[48];
                layout_name(scr, nm, sizeof nm);
                title = !strcmp(nm, "Title_00") || !strcmp(nm, "SystemLoadList_00") ||
                        !strcmp(nm, "SystemSaveLoad_00");
            }
    }
    __atomic_store_n(&cached, title, __ATOMIC_RELAXED);
    return title;
}
int menu_ui_focus(char *screen, size_t n, uint64_t *node) {
    main_range();
    Focus f = focus_now();
    screen[0] = 0, *node = f.node;
    if (f.screen) layout_name(f.screen, screen, n);
    return f.screen != 0;
}

uint64_t menu_ui_button(const char *parts, const char *root, int *usable_out) {
    main_range();
    Focus f = focus_now();
    if (!f.screen) return 0;
    static uint64_t node[MAX_NODES], btn[MAX_NODES];
    int n = nodes_of(f.screen, node, btn);
    for (int i = 0; i < n; i++) {
        uint64_t pane = root_pane(btn[i]);
        char nm[48];
        layout_name(btn[i] - SCR_LAYOUT + BTN_LAYOUT, nm, sizeof nm);   // the button's parts layout
        if (strcmp(nm, parts) || !pane_named(pane, root) || !pane_shown(pane)) continue;
        if (usable_out) *usable_out = usable(btn[i]);
        return node[i];
    }
    return 0;
}

// SystemLoadList_00 lists the saves as PaDataFileBtn_00 entries, newest first; an entry without a save fades
// N_Disable_00 out (and is not shown when the list is shorter). The first entry that holds a save, 0 none.
uint64_t menu_ui_first_save(void) {
    main_range();
    Focus f = focus_now();
    if (!f.screen) return 0;
    static uint64_t node[MAX_NODES], btn[MAX_NODES];
    int n = nodes_of(f.screen, node, btn);
    for (int i = 0; i < n; i++) {
        uint64_t pane = root_pane(btn[i]);
        char nm[48];
        layout_name(btn[i] - SCR_LAYOUT + BTN_LAYOUT, nm, sizeof nm);
        if (strcmp(nm, "PaDataFileBtn_00") || !usable(btn[i]) || !pane_shown(pane)) continue;
        uint64_t filled = pane_find(pane, "N_Disable_00", 0);
        if (filled && rd8(filled + PANE_ALPHA) >= 128) return node[i];
    }
    return 0;
}

// ---- the quick save's label in the load list (quicksave.c)
// The game labels each entry by slot kind (manual / autosave) with its own text, so the borrowed slot_05
// entry reads as an autosave. There is no quick-save kind to ask for; instead the entry's own label buffer
// is rewritten in place, once the entry is identified and only under guards that keep every other entry
// untouched: the buffer must hold a known autosave label exactly, must not be shared with another entry,
// must still hold it when written, and the new label must fit the old one's length (padded with spaces, so
// a cached text length draws blanks, not garbage). The entry is the one at rank among the filled entries,
// newest first (quicksave.c ranks the quick save by caption time among the other slots).
//
// Where the label lives is not known yet, and the first dump proved the old scan wrong: it read every
// 4-byte step as a pointer and decoded every string as UTF-16, so the panes' ASCII names came out as
// packed pairs ("AutoSave", "W_BaseLine_02", "Window_00" as CJK) and no display text appeared at all. This
// scan reads aligned pointer fields only, decodes ASCII/UTF-8 and UTF-16 as what they are, and also looks
// for a known autosave label stored inline in a pane (a small-string buffer), with a NUL boundary on both
// sides. The dump logs each candidate's pane, offset and encoding once per list opening: if the guards
// refuse, the log shows exactly what the game put there and where, and the entry keeps the game's label.
#define LABEL_TEXTS 32
#define LABEL_SCAN_END 0x400   // past the Pane base: a TextBox's fields, and room for an inline text buffer
typedef struct {
    uint64_t buf;
    int len;        // the old label's length in units (UTF-16) or bytes (UTF-8), without the NUL
    int wide;       // 1: UTF-16, 0: UTF-8/ASCII
    unsigned off;   // the field or inline offset in its pane, for the dump
    char pane[25];
    char text[160];
} LabelText;

static const char *const autosave_labels[] = {
    "Autoguardado", "Guardado automático", "Guardado automatico", "Auto-save", "Autosave", "Auto Save",
    "Salvamento automático", "Sauvegarde automatique", "Automatisches Speichern", "Salvataggio automatico",
    "Automatisch opslaan", "Автосохранение", "自动保存", "自動保存", "자동 저장",
};
static int autosave_label(const char *text) {
    for (size_t i = 0; i < sizeof autosave_labels / sizeof *autosave_labels; i++)
        if (!strcmp(text, autosave_labels[i])) return 1;
    return 0;
}

// A UTF-8/ASCII string at p as itself in out; its length in bytes, 0 when p does not hold a short printable
// one. A UTF-16 string fails here at its second byte (a NUL), so the two decoders cannot claim each other's.
static int utf8_text(uint64_t p, char *out, size_t cap) {
    if (p < 0x10000 || p >= (1ull << 47) || !mem_guest_readable(p, 4)) return 0;
    size_t o = 0;
    for (int i = 0; i < 64; i++) {
        if (!mem_guest_readable(p + i, 1)) return 0;
        uint8_t c = *(const uint8_t *)(uintptr_t)(p + i);
        if (!c) {
            if (i < 3) return 0;
            out[o] = 0;
            return i;
        }
        int more = c >= 0xf0 ? 3 : c >= 0xe0 ? 2 : c >= 0xc0 ? 1 : 0;
        if (c < 0x20 || c == 0x7f || (c >= 0x80 && !more)) return 0;
        if (o + 1 + (size_t)more >= cap) return 0;
        out[o++] = (char)c;
        for (int k = 0; k < more; k++) {
            if (!mem_guest_readable(p + i + 1, 1)) return 0;
            uint8_t cc = *(const uint8_t *)(uintptr_t)(p + ++i);
            if ((cc & 0xc0) != 0x80) return 0;
            out[o++] = (char)cc;
        }
    }
    return 0;
}

// A UTF-16 string at p as UTF-8 in out; its length in UTF-16 units, 0 when p does not hold a short printable
// one. ASCII text read as UTF-16 packs two printable bytes per unit; that is refused here (utf8_text is the
// decoder for it), so a pane name can never pose as display text.
static int utf16_text(uint64_t p, char *out, size_t cap) {
    if (p < 0x10000 || p >= (1ull << 47) || (p & 1) || !mem_guest_readable(p, 4)) return 0;
    size_t o = 0;
    int packed = 1;
    for (int i = 0; i < 48; i++) {
        if (!mem_guest_readable(p + 2ull * i, 2)) return 0;
        uint32_t c = *(const uint16_t *)(uintptr_t)(p + 2ull * i);
        if (!c) {
            if (i < 2 || packed) return 0;
            out[o] = 0;
            return i;
        }
        if (c < 0x20 || (c >= 0xd800 && c <= 0xdfff)) return 0;
        if (!((c & 0xff) >= 0x20 && (c & 0xff) < 0x7f && (c >> 8) >= 0x20 && (c >> 8) < 0x7f)) packed = 0;
        if (c < 0x80) {
            if (o + 1 >= cap) return 0;
            out[o++] = (char)c;
        } else if (c < 0x800) {
            if (o + 2 >= cap) return 0;
            out[o++] = (char)(0xc0 | c >> 6), out[o++] = (char)(0x80 | (c & 0x3f));
        } else {
            if (o + 3 >= cap) return 0;
            out[o++] = (char)(0xe0 | c >> 12), out[o++] = (char)(0x80 | (c >> 6 & 0x3f)),
                out[o++] = (char)(0x80 | (c & 0x3f));
        }
    }
    return 0;
}

static void label_add(LabelText *t, int *n, uint64_t buf, int len, int wide, unsigned off, const char *pane,
                      const char *text) {
    if (*n >= LABEL_TEXTS) return;
    for (int i = 0; i < *n; i++)
        if (t[i].buf == buf) return;
    LabelText *lt = &t[(*n)++];
    lt->buf = buf, lt->len = len, lt->wide = wide, lt->off = off;
    snprintf(lt->pane, sizeof lt->pane, "%s", pane);
    snprintf(lt->text, sizeof lt->text, "%s", text);
}

// A known autosave label stored inline in the pane's own bytes (either encoding, NUL-bounded on both
// sides): a candidate like a pointed-to buffer, under the same guards before anything is written.
static void pane_inline_labels(uint64_t pane, const uint8_t *bytes, size_t scan_end, const char *nm,
                               LabelText *t, int *n) {
    for (size_t li = 0; li < sizeof autosave_labels / sizeof *autosave_labels; li++) {
        const char *label = autosave_labels[li];
        size_t bl = strlen(label);
        for (int wide = 0; wide < 2; wide++) {
            // the label's bytes in this encoding, decoded from its UTF-8 once
            uint8_t pat[128];
            size_t pl = 0;
            if (!wide) {
                if (bl + 1 > sizeof pat) continue;
                memcpy(pat, label, bl), pl = bl;
            } else {
                for (const uint8_t *q = (const uint8_t *)label; *q && pl + 2 <= sizeof pat;) {
                    uint32_t c = *q;
                    if (c >= 0xf0) c = (c & 7) << 18 | (q[1] & 0x3f) << 12 | (q[2] & 0x3f) << 6 | (q[3] & 0x3f), q += 4;
                    else if (c >= 0xe0) c = (c & 0xf) << 12 | (q[1] & 0x3f) << 6 | (q[2] & 0x3f), q += 3;
                    else if (c >= 0xc0) c = (c & 0x1f) << 6 | (q[1] & 0x3f), q += 2;
                    else q++;
                    if (c > 0xffff) { pl = 0; break; }
                    pat[pl++] = (uint8_t)c, pat[pl++] = (uint8_t)(c >> 8);
                }
                if (!pl) continue;
            }
            size_t step = wide ? 2 : 1, nul = wide ? 2 : 1;
            for (size_t off = 0xc0; off + pl + nul <= scan_end; off += step) {
                if (memcmp(bytes + off, pat, pl)) continue;
                int before = off == 0xc0 || (wide ? !bytes[off - 2] && !bytes[off - 1] : !bytes[off - 1]);
                int after = !bytes[off + pl] && (!wide || !bytes[off + pl + 1]);
                if (!before || !after) continue;
                label_add(t, n, pane + off, (int)(pl / step), wide, (unsigned)off, nm, label);
            }
        }
    }
}

// The texts a pane tree holds: every aligned pointer field past the Pane base that points at a short
// printable string (a TextBox's text buffer is one of them; the scan does not need to know which field),
// plus any known autosave label stored inline in a pane.
static void pane_texts(uint64_t pane, int depth, LabelText *t, int *n) {
    if (depth > 6 || *n >= LABEL_TEXTS || !ok_at(pane, PANE_NAME + PANE_NAME_MAX)) return;
    char nm[PANE_NAME_MAX + 1];
    memcpy(nm, (const void *)(uintptr_t)(pane + PANE_NAME), PANE_NAME_MAX);
    nm[PANE_NAME_MAX] = 0;
    for (char *q = nm; *q; q++)
        if (*q < 0x20 || *q > 0x7e) { *q = 0; break; }
    size_t scan_end = mem_guest_readable(pane, LABEL_SCAN_END) ? LABEL_SCAN_END
                      : mem_guest_readable(pane, 0x300)       ? 0x300
                                                              : 0x220;
    for (uint64_t off = 0xc0; off + 8 <= scan_end && *n < LABEL_TEXTS; off += 8) {
        uint64_t buf = rd64(pane + off);
        char text[160];
        int len = utf8_text(buf, text, sizeof text);
        if (len) {
            label_add(t, n, buf, len, 0, (unsigned)off, nm, text);
            continue;
        }
        len = utf16_text(buf, text, sizeof text);
        if (len) label_add(t, n, buf, len, 1, (unsigned)off, nm, text);
    }
    if (*n < LABEL_TEXTS && mem_guest_readable(pane, scan_end)) {
        uint8_t bytes[LABEL_SCAN_END];
        memcpy(bytes, (const void *)(uintptr_t)pane, scan_end);
        pane_inline_labels(pane, bytes, scan_end, nm, t, n);
    }
    uint64_t head = pane + PANE_CHILDREN;
    int kids = 0;
    for (uint64_t link = rd64(head); link != head && kids < 64; link = rd64(link), kids++) {
        if (!ok_at(link, 16)) return;
        uint64_t child = link - PANE_LINK;
        if (!ok_at(child, PANE_NAME + PANE_NAME_MAX) || rd64(child + PANE_PARENT) != pane) return;
        pane_texts(child, depth + 1, t, n);
    }
}

int menu_ui_quicksave_label(int rank, const char *label) {
    main_range();
    Focus f = focus_now();
    if (!f.screen) return 0;
    char scr[48];
    layout_name(f.screen, scr, sizeof scr);
    if (strcmp(scr, "SystemLoadList_00")) return 0;
    // A refused label is retried as the list settles, but not on every pad read: the scan walks every pane
    static uint64_t tried_screen, tried_at;
    uint64_t now = plat_now_ms();
    if (tried_screen == f.screen && now - tried_at < 500) return 0;
    tried_screen = f.screen, tried_at = now;
    static uint64_t node[MAX_NODES], btn[MAX_NODES];
    int n = nodes_of(f.screen, node, btn), entries = 0;
    static LabelText texts[8][LABEL_TEXTS];
    static int counts[8];
    for (int i = 0; i < n && entries < 8; i++) {
        uint64_t pane = root_pane(btn[i]);
        char nm[48];
        layout_name(btn[i] - SCR_LAYOUT + BTN_LAYOUT, nm, sizeof nm);
        if (strcmp(nm, "PaDataFileBtn_00") || !usable(btn[i]) || !pane_shown(pane)) continue;
        uint64_t filled = pane_find(pane, "N_Disable_00", 0);
        if (!filled || rd8(filled + PANE_ALPHA) < 128) continue;
        counts[entries] = 0;
        pane_texts(pane, 0, texts[entries], &counts[entries]);
        entries++;
    }
    if (!entries) return 0;
    static uint64_t dumped_screen;
    if (dumped_screen != f.screen) {
        dumped_screen = f.screen;
        for (int e = 0; e < entries; e++) {
            char line[1400];
            size_t o = (size_t)snprintf(line, sizeof line, "quicksave label: entry %d:", e);
            for (int i = 0; i < counts[e] && o < sizeof line - 200; i++)
                o += (size_t)snprintf(line + o, sizeof line - o, " [%s +%x %s '%s']", texts[e][i].pane,
                                      texts[e][i].off, texts[e][i].wide ? "utf16" : "utf8", texts[e][i].text);
            rt_log("%s", line);
        }
    }
    if (rank < 0 || rank >= entries) return 0;
    // The new label in both encodings; the candidate's own decides which is written
    uint16_t wide[48];
    int wide_len = 0;
    for (const uint8_t *p = (const uint8_t *)label; *p && wide_len < 47;) {
        uint32_t c = *p;
        if (c >= 0xf0) break;
        if (c >= 0xe0) c = (c & 0xf) << 12 | (p[1] & 0x3f) << 6 | (p[2] & 0x3f), p += 3;
        else if (c >= 0xc0) c = (c & 0x1f) << 6 | (p[1] & 0x3f), p += 2;
        else p++;
        wide[wide_len++] = (uint16_t)c;
    }
    int utf8_len = (int)strlen(label);
    for (int i = 0; i < counts[rank]; i++) {
        LabelText *t = &texts[rank][i];
        if (!autosave_label(t->text) || (t->wide ? wide_len : utf8_len) > t->len) continue;
        // A one-word ASCII label outside a text pane may be the game's kind tag, not display text (the dump
        // that prompted this scan held an ASCII "AutoSave" tag): only UTF-16, a phrase, or a text pane's
        // buffer is rewritten. The dump still shows the refused candidate and where it sits.
        if (!t->wide && !strstr(t->pane, "Text") && !strchr(t->text, ' ')) {
            int phrase = 0;
            for (const uint8_t *q = (const uint8_t *)t->text; *q; q++) phrase |= *q >= 0x80;
            if (!phrase) continue;
        }
        int shared = 0;
        for (int e = 0; e < entries && !shared; e++)
            for (int j = 0; j < counts[e]; j++)
                if (e != rank && texts[e][j].buf == t->buf) shared = 1;
        if (shared) {
            rt_log("quicksave label: entry %d shares its label buffer; left as the game wrote it", rank);
            return 0;
        }
        // The buffer must still hold the label the scan read, in the encoding it read it in
        char again[160];
        int len = t->wide ? utf16_text(t->buf, again, sizeof again) : utf8_text(t->buf, again, sizeof again);
        if (len != t->len || strcmp(again, t->text)) continue;
        if (t->wide) {
            uint16_t *buf = (uint16_t *)(uintptr_t)t->buf;
            for (int k = 0; k < t->len; k++) buf[k] = k < wide_len ? wide[k] : (uint16_t)' ';
            buf[t->len] = 0;
        } else {
            uint8_t *buf = (uint8_t *)(uintptr_t)t->buf;
            for (int k = 0; k < t->len; k++) buf[k] = k < utf8_len ? (uint8_t)label[k] : (uint8_t)' ';
            buf[t->len] = 0;
        }
        rt_log("quicksave label: entry %d relabelled '%s' -> '%s' (%s +%x, %s)", rank, t->text, label, t->pane,
               t->off, t->wide ? "utf16" : "utf8");
        return 1;
    }
    static uint64_t refused_screen;
    if (refused_screen != f.screen) {
        refused_screen = f.screen;
        rt_log("quicksave label: entry %d holds no autosave label buffer the guards accept; it keeps the "
               "game's label (the dump above is what its panes hold)", rank);
    }
    return 0;
}
int menu_ui_focus_to(uint64_t node) {
    main_range();
    Focus f = focus_now();
    if (!f.screen || !node) return 0;
    if (f.node == node) return 1;
    move_focus(&f, node);
    return 0;
}
