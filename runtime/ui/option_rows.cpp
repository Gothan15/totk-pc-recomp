// Settings pages (option_rows.h): rows filling the page, the selected or hovered row's description in the menu's
// bottom bar. The look is the Control layout in the Herencia skin of the usb_monitor panel (broken white,
// carbon black, brass gold, steel details, rounded rows, mono values), as approved from the mock; the row
// behaviour is unchanged. Phase 1 compacts rows in the Herencia presentation only.
//
// Adapted from SavageWindRecomp's runtime/ui/option_rows.mm (https://github.com/Revivedx/SavageWindRecomp @
// 575ad88e02f9a89a9a885d90039d48af33c982f4, MIT, Copyright (c) 2026 Revivedx and the Savage Wind Recomp contributors,
// Copyright (c) 2026 Peiikai): the row look, the two panes, the left / right stepping and the hold speed-up. The rows
// read and write cfg keys instead of a settings struct, take their text from the menu catalog (menu_text), and show
// the default, "after restart" and environment notes; the text field, radio and on-screen keyboard rows are not ported.
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "imgui.h"
#include "imgui_internal.h"   // SetKeyOwner, SetFocusID, NavCursorVisible

#include "ui/option_rows.h"
#include "ui/menu_theme.h"

extern "C" {
#include "cfg.h"
#include "platform/platform.h"
#include "ui_text.h"
// host.h pulls in cpu.h, which is C only: the one function needed from it, as declared there.
void rt_log(const char *fmt, ...) __attribute__((format(printf, 1, 2)));
}

// Row colours come from the theme palette (ui/menu_theme.h): the usb_monitor dark or light tokens.
#define kSteel (menu_pal().accent)
#define kPrimary (menu_pal().primary)
#define kFg (menu_pal().fg)
#define kDim (menu_pal().dim)
#define kGrey (menu_pal().grey)
#define kBorder (menu_pal().border)
#define kCard (menu_pal().card)
#define kSurface2 (menu_pal().surface2)
#define kWarning (menu_pal().warning)
#define kSuccess (menu_pal().success)
#define kKnob (menu_pal().knob)
#define kSwitchOff (menu_pal().switch_off)

static float g_scale = 1;
static bool g_focus_req, g_take_first;   // opt_focus_first: requested / this page's first row takes it
static char g_focus_key[64];             // opt_focus_key: the row that takes the cursor when it is next drawn
static bool g_restore;                   // this page was just shown (opened, tab switched): put the cursor back
static bool g_force_first;               // the remembered row was not on the page: its first row takes the cursor
static bool g_restore_from_mem;          // the pending focus key is the memory's, not an explicit opt_focus_key

// What each page remembers between showings (the menu reopened, the tab switched back to): the last row the
// cursor or a click touched and where the list was scrolled, so coming back lands on that row in view instead
// of the page's top. One entry per opt_begin id, as the modified counters below.
struct PageMem { char id[32]; char key[64]; float scroll; };
static PageMem g_mem[16];
static PageMem *g_page_mem;              // the page being drawn

static PageMem *mem_of(const char *id) {
    for (PageMem &m : g_mem) {
        if (!m.id[0]) snprintf(m.id, sizeof m.id, "%s", id);
        if (!strcmp(m.id, id)) return &m;
    }
    return nullptr;
}

// The row being drawn is the page's last touched one (the cursor on it, a click, a step).
static bool g_touched_frame;             // a row took the cursor, a click or a step this frame
static char g_hover_key[64];             // the row under the mouse this frame, when nothing else touched
static void mem_touch(const char *key) {
    g_touched_frame = true;
    if (g_page_mem) snprintf(g_page_mem->key, sizeof g_page_mem->key, "%s", key);
}

static bool g_held;                      // the last row's left / right has been held a while (steppers go faster)
static float g_bottom;                   // opt_reserve_bottom: kept free under the panes
static bool g_disable_next;              // opt_disable_next: the next row is greyed out with g_disable_note
static const char *g_disable_note;
static char g_filter[128];               // opt_set_filter: the search text, "" draws every row

// The sidebar's modified counters: per page id, the non-default rows of its last drawn frame. A page counts
// itself while it draws (g_page_count) and publishes at opt_end; unvisited pages keep -1 and show no counter.
struct PageCount { char id[32]; int modified; };
static PageCount g_counts[16];
static char g_page[32];
static int g_page_count;

void opt_set_filter(const char *filter) { snprintf(g_filter, sizeof g_filter, "%s", filter ? filter : ""); }

int opt_page_modified(const char *id) {
    for (const PageCount &c : g_counts)
        if (!strcmp(c.id, id)) return c.modified;
    return -1;
}

// One UTF-8 code point folded for the search: lower case, accents off the Latin letters Spanish uses.
static int fold_cp(const char **sp) {
    const unsigned char *s = (const unsigned char *)*sp;
    int cp = *s++;
    if (cp >= 0xC2 && cp < 0xE0 && (*s & 0xC0) == 0x80) cp = ((cp & 0x1F) << 6) | (*s++ & 0x3F);
    else if (cp >= 0xE0) {   // three or four bytes: kept apart from the folded letters by its first byte
        while ((*s & 0xC0) == 0x80) s++;
    }
    *sp = (const char *)s;
    if (cp >= 'A' && cp <= 'Z') return cp + 32;
    switch (cp) {
    case 0xC1: case 0xE1: return 'a';
    case 0xC9: case 0xE9: return 'e';
    case 0xCD: case 0xED: return 'i';
    case 0xD3: case 0xF3: return 'o';
    case 0xDA: case 0xFA: case 0xDC: case 0xFC: return 'u';
    case 0xD1: case 0xF1: return 'n';
    default: return cp;
    }
}

// 1 when label contains the search text, folded. An empty filter matches everything.
static int filter_match(const char *label) {
    if (!g_filter[0]) return 1;
    for (const char *at = label; *at;) {
        const char *a = at, *b = g_filter;
        while (*b && *a && fold_cp(&a) == fold_cp(&b)) {}
        if (!*b) return 1;
        fold_cp(&at);
    }
    return 0;
}

// The description pane: this frame's hovered and selected rows, the page's first row, and the last one shown.
struct Desc { char text[5120]; };   // release notes (4096 bytes) plus the localized warning
static Desc g_hover, g_focus, g_first, g_shown;

// disabled: the note of a row opt_disable_next greyed out, else NULL.
static void desc_set(Desc &d, const char *desc, const char *key, const CfgMeta *m, const char *disabled) {
    int n = snprintf(d.text, sizeof d.text, "%s", desc);
    if (n < 0 || n >= (int)sizeof d.text) return;
    if (disabled)
        snprintf(d.text + n, sizeof d.text - n, "\n\n%s", disabled);
    else if (cfg_from_env(key))
        snprintf(d.text + n, sizeof d.text - n, "\n\n%s %s", menu_text(UI_MENU_SET_BY_ENV), key);
    else if (m && !m->live)
        snprintf(d.text + n, sizeof d.text - n, "\n\n%s", menu_text(UI_MENU_AFTER_RESTART));
}

void opt_custom_item(const char *id, const char *description) {
    if (*g_focus_key && !strcmp(g_focus_key, id)) {
        ImGui::SetFocusID(ImGui::GetItemID(), ImGui::GetCurrentWindow());
        ImGui::SetNavCursorVisible(true);
        ImGui::ScrollToItem(ImGuiScrollFlags_KeepVisibleEdgeY);
        g_focus_key[0] = 0;
    }
    if (ImGui::IsItemFocused()) desc_set(g_focus, description, id, nullptr, nullptr);
    if (ImGui::IsItemHovered(ImGuiHoveredFlags_AllowWhenDisabled))
        desc_set(g_hover, description, id, nullptr, nullptr);
}

void opt_focus_first(void) { g_focus_req = true; }

// Reopening the menu asks for the same restore: the page memory (above) already keeps each page's last
// touched row and scroll, and opt_end falls back to the first row when that row is gone, so there is no
// second last-row record to keep in step.
void opt_focus_restore(void) { g_focus_req = true; }

void opt_focus_key(const char *key) { snprintf(g_focus_key, sizeof g_focus_key, "%s", key); }

void opt_reserve_bottom(float h) { g_bottom = h; }
float opt_bottom(void) { return g_bottom; }

void opt_disable_next(UiTextId note) { opt_disable_next_text(menu_text(note)); }

void opt_disable_next_text(const char *note) {
    g_disable_next = true;
    g_disable_note = note;
}

void opt_begin(const char *id, float scale) {
    g_scale = scale;
    g_restore = g_focus_req;
    g_focus_req = false;
    g_page_mem = mem_of(id);
    // Shown again: the cursor goes back to the page's last touched row (opt_end falls back to the first row
    // when that row is not on the page any more: a conditional row, a mod removed). An explicit opt_focus_key
    // (a row of another tab, the cursor following a moved mod) wins over the memory.
    g_take_first = g_force_first || (g_restore && !(g_page_mem && g_page_mem->key[0]) && !g_focus_key[0]);
    g_restore_from_mem = g_restore && !g_force_first && g_page_mem && g_page_mem->key[0] && !g_focus_key[0];
    g_force_first = false;
    if (g_restore_from_mem) snprintf(g_focus_key, sizeof g_focus_key, "%s", g_page_mem->key);
    if (g_restore) ImGui::NavMoveRequestCancel();   // this frame's move goes to the restored row instead
    g_touched_frame = false;
    g_hover_key[0] = 0;
    g_hover.text[0] = g_focus.text[0] = g_first.text[0] = 0;
    snprintf(g_page, sizeof g_page, "%s", id);
    g_page_count = 0;
    ImVec2 avail = ImGui::GetContentRegionAvail();
    avail.y -= g_bottom;
    ImGui::PushID(id);
    ImGui::BeginChild("##rows", ImVec2(avail.x, avail.y), ImGuiChildFlags_NavFlattened);
    // the scroll the page was left at, so the restored row is where it was; while a search filters the rows
    // the list is a different one and keeps its own place. The row itself is scrolled into view when drawn
    // (row_text), which also covers a window that changed size since.
    if (g_restore && !g_filter[0]) ImGui::SetScrollY(g_page_mem ? g_page_mem->scroll : 0);
    ImGui::PushStyleVar(ImGuiStyleVar_ItemSpacing,
                        ImVec2(ImGui::GetStyle().ItemSpacing.x, (menu_style_herencia() ? 7 : 10) * scale));
}

void opt_end(void) {
    // air under the last row, so at the bottom of the scroll it stands whole above the description bar
    // instead of flush against its rule
    ImGui::Dummy(ImVec2(0, 10 * g_scale));
    if (g_page_mem && !g_filter[0]) g_page_mem->scroll = ImGui::GetScrollY();
    // the mouse alone (scrolled down, nothing clicked): the row it rests on is the last touched one, so
    // reopening puts the cursor there instead of scrolling back to a row the wheel had left behind. The
    // controller's cursor, a click or a step in the same frame wins over the parked mouse.
    if (g_page_mem && !g_touched_frame && g_hover_key[0])
        snprintf(g_page_mem->key, sizeof g_page_mem->key, "%s", g_hover_key);
    if (g_restore && g_restore_from_mem && g_focus_key[0]) {
        // the remembered row was not drawn (filtered out, conditional, gone): forget it and let the first
        // row take the cursor next frame, rather than leaving the cursor nowhere or on a stale key
        if (g_page_mem && !strcmp(g_page_mem->key, g_focus_key)) g_page_mem->key[0] = 0;
        g_focus_key[0] = 0;
        g_force_first = true;
        g_focus_req = true;
    }
    g_restore = g_restore_from_mem = false;
    ImGui::PopStyleVar();
    ImGui::EndChild();
    ImGui::PopID();
    // publish this page's modified count for the sidebar
    for (PageCount &c : g_counts) {
        if (!c.id[0]) snprintf(c.id, sizeof c.id, "%s", g_page);
        if (!strcmp(c.id, g_page)) { c.modified = g_page_count; break; }
    }
    // the hovered row (mouse) wins, else the selected one (controller), else the last shown, else the first row
    if (g_hover.text[0]) g_shown = g_hover;
    else if (g_focus.text[0]) g_shown = g_focus;
    else if (!g_shown.text[0]) g_shown = g_first;
}

const char *opt_desc_shown(void) { return g_shown.text; }

// What a row shows besides its label.
struct RowView {
    const char *value;   // right side; "" for none
    bool is_default;     // the value is the setting's default: the "default" mark, the value not highlighted
    bool arrows;         // a stepper: < value >, the arrows click too
    const char *note;    // under the value instead of the "default" mark; NULL for none
    bool toggle = false; // a switch at the right instead of the value text (the panel's 32x18.4 switch)
    bool on = false;     // the switch's state
    float frac = -1;     // a slider: the filled share of its track, drawn under the label; -1 none
};

// Per-row animation state, keyed like the page memory: the switch thumb slides, the slider fill and the
// focus wash ease to their targets, a press sinks the row a hair and a step pulses its arrow. Purely
// present-path easing on DeltaTime; a row first seen starts at its resting state, so opening the menu
// does not animate every switch at once.
struct RowAnim { char key[64]; float sw, frac, focus, press, pulse; int pulse_dir; bool init; };
static RowAnim g_anim[128];
static RowAnim &anim_of(const char *key) {
    unsigned h = 2166136261u;
    for (const char *c = key; *c; c++) h = (h ^ (unsigned char)*c) * 16777619u;
    RowAnim &a = g_anim[h % 128];
    if (strcmp(a.key, key)) { memset(&a, 0, sizeof a); snprintf(a.key, sizeof a.key, "%s", key); }
    return a;
}
static float ease_to(float cur, float target, float rate) {
    float dt = ImGui::GetIO().DeltaTime;
    if (dt <= 0) return cur;
    if (dt > 0.05f) dt = 0.05f;
    return cur + (target - cur) * (1.0f - expf(-rate * dt));
}
static ImU32 mix_col(ImU32 a, ImU32 b, float t) {
    if (t <= 0) return a;
    if (t >= 1) return b;
    ImVec4 x = ImGui::ColorConvertU32ToFloat4(a), y = ImGui::ColorConvertU32ToFloat4(b);
    return ImGui::ColorConvertFloat4ToU32(
        ImVec4(x.x + (y.x - x.x) * t, x.y + (y.y - x.y) * t, x.z + (y.z - x.z) * t, x.w + (y.w - x.w) * t));
}

// One row: draws it, handles A / click and left / right while selected. Returns 2 (A / click), -1 / +1 (left / right),
// 3 / 4 (move up / down, movable rows only) or 0; always 0 for a row the environment fixes (greyed out, still selectable
// so its description shows). movable: the top / left face buttons, Ctrl+Up / Ctrl+Down and two drawn arrows move it.
static int row_text(const char *key, const char *label, const char *desc, const RowView &v, bool movable) {
    const CfgMeta *m = cfg_meta(key);
    const char *disabled = g_disable_next ? g_disable_note : NULL;
    g_disable_next = false;
    if (m && !v.is_default) g_page_count++;   // the sidebar's modified counter, filter or not
    if (!filter_match(label)) return 0;       // the search box hides the row; it takes no cursor and no step
    bool off = disabled || cfg_from_env(key) != 0;
    ImGui::PushID(key);
    ImVec2 p = ImGui::GetCursorScreenPos();
    // h whole pixels: ImGui truncates cursor positions, which rounds a fractional height the other way above the window's
    // top (negative y), so the page grew a pixel per row scrolled out and a row scrolled to the bottom was cut off
    float fs = ImGui::GetFontSize(), w = ImGui::GetContentRegionAvail().x;
    // a slider row is taller: label, the note line (the status pill or the "default" mark) and the track each
    // get their own line. At the plain row's height the track crossed the "default" mark and its descenders
    // sat on the row's bottom border.
    bool compact = menu_style_herencia();
    float h = floorf(fs * (compact ? (v.frac >= 0 ? 2.78f : 2.22f) : (v.frac >= 0 ? 3.1f : 2.5f)));
    ImGui::PushStyleColor(ImGuiCol_NavCursor, ImVec4(0, 0, 0, 0));   // the row's own border shows the selection
    bool clicked = ImGui::InvisibleButton("##row", ImVec2(w, h), ImGuiButtonFlags_EnableNav);
    ImGui::PopStyleColor();
    bool to_key = g_focus_key[0] && !strcmp(key, g_focus_key);
    if (g_take_first || to_key) {
        ImGui::SetFocusID(ImGui::GetItemID(), ImGui::GetCurrentWindow());
        ImGui::SetNavCursorVisible(true);
        // the page's top when nothing was remembered (text and a heading above the first row show); a
        // remembered scroll stays, and the row is only scrolled the rest of the way into view
        if (g_take_first && !(g_page_mem && g_page_mem->scroll > 0)) ImGui::SetScrollY(0);
        else ImGui::ScrollToItem(ImGuiScrollFlags_KeepVisibleEdgeY);   // as a cursor move would (the row whole)
        g_take_first = false;
        if (to_key) g_focus_key[0] = 0;
    }
    bool hov = ImGui::IsItemHovered(), foc = ImGui::IsItemFocused() && ImGui::GetCurrentContext()->NavCursorVisible;
    int step = clicked && !off ? 2 : 0;
    g_held = false;
    if (foc && !off) {
        // the left stick arrives as the D-pad (menu.cpp pad_events)
        if (ImGui::IsKeyPressed(ImGuiKey_GamepadDpadLeft) || ImGui::IsKeyPressed(ImGuiKey_LeftArrow)) step = -1;
        if (ImGui::IsKeyPressed(ImGuiKey_GamepadDpadRight) || ImGui::IsKeyPressed(ImGuiKey_RightArrow)) step = 1;
        static const ImGuiKey steps[] = {ImGuiKey_GamepadDpadLeft, ImGuiKey_GamepadDpadRight, ImGuiKey_LeftArrow,
                                         ImGuiKey_RightArrow};
        for (ImGuiKey k : steps) {
            if (ImGui::GetKeyData(k)->DownDuration > 1.0f) g_held = true;
            // left and right belong to the row (navigation would otherwise move sideways out of the page)
            ImGui::SetKeyOwner(k, ImGui::GetItemID());
        }
        if (movable) {
            bool ctrl = ImGui::GetIO().KeyCtrl;
            if (ImGui::IsKeyPressed(ImGuiKey_GamepadFaceUp, false) || (ctrl && ImGui::IsKeyPressed(ImGuiKey_UpArrow)))
                step = 3;
            if (ImGui::IsKeyPressed(ImGuiKey_GamepadFaceLeft, false) || (ctrl && ImGui::IsKeyPressed(ImGuiKey_DownArrow)))
                step = 4;
        }
    }
    RowAnim &an = anim_of(key);
    if (!an.init) { an.sw = v.on ? 1 : 0; an.frac = v.frac >= 0 ? v.frac : 0; an.init = true; }
    an.sw = ease_to(an.sw, v.on ? 1 : 0, 16);
    if (v.frac >= 0) an.frac = ease_to(an.frac, v.frac, 20);
    an.focus = ease_to(an.focus, hov || foc ? 1 : 0, 14);
    if (clicked || step) an.press = 1;
    else an.press = ease_to(an.press, 0, 10);
    if (step == -1 || step == 1) { an.pulse = 1; an.pulse_dir = step; }
    else an.pulse = ease_to(an.pulse, 0, 8);
    if (foc || clicked || step) mem_touch(key);   // where this page's cursor comes back to
    else if (hov) snprintf(g_hover_key, sizeof g_hover_key, "%s", key);
    if (foc) desc_set(g_focus, desc, key, m, disabled);
    if (hov) desc_set(g_hover, desc, key, m, disabled);
    if (!g_first.text[0]) desc_set(g_first, desc, key, m, disabled);

    ImDrawList *dl = ImGui::GetWindowDrawList();
    ImFont *font = ImGui::GetFont();
    ImFont *mono = menu_font_mono() ? menu_font_mono() : font;
    float r = (compact ? 12 : 5) * g_scale, pad = 18 * g_scale, small = fs * 0.72f;
    float sink = an.press * 1.5f * g_scale;   // a press sinks the card a hair, then it eases back
    ImVec2 rp(p.x, p.y + sink), rq(p.x + w, p.y + h + sink);
    dl->AddRectFilled(rp, rq, mix_col(kCard, kSurface2, an.focus), r);
    dl->AddRect(rp, rq, mix_col(kBorder, kSteel, an.focus), r, 0, 1.0f + 0.5f * an.focus);
    if (an.focus > 0.01f)   // the steel bar of the active item, as in the panel's sidebar, fading in
        dl->AddRectFilled(ImVec2(p.x, p.y + 6 * g_scale + sink),
                          ImVec2(p.x + 3 * g_scale, p.y + h - 6 * g_scale + sink),
                          mix_col(kCard, kSteel, an.focus), 1.5f * g_scale);
    float ty = p.y + fs * (compact ? 0.28f : 0.34f),
          ny = p.y + fs * (compact ? 1.24f : 1.48f);   // the label line and the note line under it
    // the value's right edge; a slider row keeps a wider margin, so its value and track do not hug the edge
    float right = p.x + w - pad - (v.frac >= 0 ? 22 * g_scale : 0);
    float value_left = right;
    if (v.arrows && v.value[0]) {   // < value >, drawn (the font has no arrow glyphs); a click on one steps
        float aw = fs * 0.42f, gap = fs * 0.55f, cy = ty + fs * 0.52f;
        float rx = right - aw, lx = rx - gap - mono->CalcTextSizeA(fs, FLT_MAX, 0, v.value).x - gap - aw;
        ImU32 ac = off ? kGrey : hov || foc ? kSteel : kDim;
        float pl = an.pulse_dir < 0 ? an.pulse : 0, pr = an.pulse_dir > 0 ? an.pulse : 0;
        float lw = aw * (1 + 0.45f * pl), rw2 = aw * (1 + 0.45f * pr);
        dl->AddTriangleFilled(ImVec2(lx - (lw - aw), cy), ImVec2(lx + aw, cy - lw * 0.75f),
                              ImVec2(lx + aw, cy + lw * 0.75f), mix_col(ac, kSteel, pl));
        dl->AddTriangleFilled(ImVec2(rx + aw + (rw2 - aw), cy), ImVec2(rx, cy - rw2 * 0.75f),
                              ImVec2(rx, cy + rw2 * 0.75f), mix_col(ac, kSteel, pr));
        if (clicked && !off) {
            float mx = ImGui::GetIO().MousePos.x;
            if (mx >= lx - gap && mx <= lx + aw + gap) step = -1;
            else if (mx >= rx - gap && mx <= rx + aw + gap) step = 1;
            if (step == -1 || step == 1) { an.pulse = 1; an.pulse_dir = step; an.press = 1; }
        }
        right = rx - gap;
        value_left = lx;
    }
    if (movable) {   // up and down arrows left of the value; a click on one moves the row
        // a fixed value column (On / Off differ in width) keeps the arrows of the rows in one line
        float aw = fs * 0.42f, gap = fs * 0.55f;
        float cx = right - fmaxf(mono->CalcTextSizeA(fs, FLT_MAX, 0, v.value).x, fs * 2.8f) - gap * 2 - aw;
        float uy = ty + fs * 0.12f, dy = ty + fs * 0.92f;
        ImU32 ac = off ? kGrey : hov || foc ? kSteel : kDim;
        dl->AddTriangleFilled(ImVec2(cx, uy + aw * 0.7f), ImVec2(cx + aw, uy + aw * 0.7f), ImVec2(cx + aw * 0.5f, uy), ac);
        dl->AddTriangleFilled(ImVec2(cx, dy - aw * 0.7f), ImVec2(cx + aw, dy - aw * 0.7f), ImVec2(cx + aw * 0.5f, dy), ac);
        if (clicked && !off) {
            ImVec2 mp = ImGui::GetIO().MousePos;
            if (mp.x >= cx - gap * 0.5f && mp.x <= cx + aw + gap * 0.5f) step = mp.y < ty + fs * 0.52f ? 3 : 4;
        }
        value_left = cx - gap;
    }
    if (v.toggle) {   // the panel's switch (32x18.4 at its scale), primary when on, surface when off
        float sw = 46 * g_scale, sh = 26 * g_scale, sx = right - sw, sy = ty + (fs - sh) * 0.5f + sink;
        // the panel's switch: acero track when on, input grey at rest, a pale thumb either way; the
        // thumb slides and the track colour follows it (an.sw), so on and off never read as one blob
        dl->AddRectFilled(ImVec2(sx, sy), ImVec2(sx + sw, sy + sh),
                          off ? kBorder : mix_col(kSwitchOff, kSteel, an.sw), sh * 0.5f);
        dl->AddRect(ImVec2(sx, sy), ImVec2(sx + sw, sy + sh), mix_col(kBorder, kSteel, an.sw * 0.6f),
                    sh * 0.5f);
        float kr = sh * 0.5f - 3 * g_scale + an.press * 1.2f * g_scale;
        float kx = sx + kr + 3 * g_scale + an.sw * (sw - 2 * kr - 6 * g_scale);
        dl->AddCircleFilled(ImVec2(kx, sy + sh * 0.5f), kr, off ? kGrey : kKnob);
        dl->AddCircle(ImVec2(kx, sy + sh * 0.5f), kr, mix_col(kDim, kSteel, an.sw), 0, 1.0f);
        value_left = sx;
    } else if (v.value[0]) {
        float vx = right - mono->CalcTextSizeA(fs, FLT_MAX, 0, v.value).x;
        dl->AddText(mono, fs, ImVec2(vx, ty), off ? kGrey : v.is_default ? kDim : kFg, v.value);
        if (!v.arrows && !movable) value_left = vx;
    }
    // the status pill under the value, right-aligned with it: the row's note, else after-restart / by-environment
    // / applies-at-once for a setting, else the default mark as plain text
    const char *pill = v.note            ? v.note
                     : disabled          ? disabled
                     : off               ? menu_text(UI_MENU_SET_BY_ENV)
                     : m && !m->live     ? menu_text(UI_MENU_AFTER_RESTART)
                     : m && !compact     ? menu_text(UI_MENU_APPLIES_NOW)
                                         : NULL;
    if (pill) {
        ImU32 pc = v.note || disabled || off ? kWarning : m && !m->live ? kWarning : kSuccess;
        float tw = font->CalcTextSizeA(small, FLT_MAX, 0, pill).x, ph = small * 1.45f, px = right - tw - 16 * g_scale;
        dl->AddRectFilled(ImVec2(px, ny - small * 0.22f), ImVec2(right, ny - small * 0.22f + ph),
                          (pc & 0x00FFFFFF) | (28u << 24), ph * 0.5f);
        dl->AddRect(ImVec2(px, ny - small * 0.22f), ImVec2(right, ny - small * 0.22f + ph),
                    (pc & 0x00FFFFFF) | (110u << 24), ph * 0.5f);
        dl->AddText(font, small, ImVec2(px + 8 * g_scale, ny), pc, pill);
    } else if (v.is_default && !v.note) {
        const char *t = menu_text(UI_MENU_DEFAULT_MARK);
        float tw = font->CalcTextSizeA(small, FLT_MAX, 0, t).x;
        dl->AddText(font, small, ImVec2(right - tw, ny), kDim, t);
    }
    // the label, clipped before the value
    ImVec4 clip(p.x, p.y, value_left - fs * 0.6f, p.y + h);
    dl->AddText(font, fs, ImVec2(p.x + pad, ty), off ? kGrey : kFg, label, NULL, 0, &clip);
    if (v.frac >= 0) {   // a slider's track on its own line under the note, filled to its share; it ends at a
                         // fixed value column, so every slider's track has the same width whatever its value reads
        float tx0 = p.x + pad, tx1 = fminf(right - fs * 4.2f, value_left - fs * 0.8f),
              tyy = ny + small + (compact ? 5 : 8) * g_scale;
        if (tx1 > tx0 + 20 * g_scale) {
            dl->AddRectFilled(ImVec2(tx0, tyy), ImVec2(tx1, tyy + 4 * g_scale), kSwitchOff, 2 * g_scale);
            float fx = tx0 + (tx1 - tx0) * an.frac;   // the fill eases to the stepped value
            dl->AddRectFilled(ImVec2(tx0, tyy), ImVec2(fx, tyy + 4 * g_scale), off ? kGrey : kSteel,
                              2 * g_scale);
            dl->AddCircleFilled(ImVec2(fx, tyy + 2 * g_scale),
                                (5 + 2 * an.focus + 2 * an.press) * g_scale, off ? kGrey : kKnob);
            dl->AddCircle(ImVec2(fx, tyy + 2 * g_scale), (5 + 2 * an.focus + 2 * an.press) * g_scale,
                          off ? kGrey : kSteel, 0, 1.5f);
        }
    }
    ImGui::PopID();
    return off ? 0 : step;
}

static int row(const char *key, UiTextId label, UiTextId desc, const RowView &v) {
    return row_text(key, menu_text(label), menu_text(desc), v, false);
}

int opt_text_row(const char *id, const char *label, const char *value, const char *note, const char *desc,
                 bool movable) {
    RowView v = {value ? value : "", false, false, note};
    return row_text(id, label, desc, v, movable);
}

// ---- writing a setting: at once in memory (live settings follow), to totk.ini a moment later (opt_save_tick)
static uint64_t g_save_at;   // plat_now_ns deadline of the pending write; 0 none
static bool g_save_logged;

static void apply(const char *key, const char *value) {
    if (*value) {
        cfg_set(key, value);
    } else {   // the automatic choice: the key unset, its line removed from totk.ini
        const char *k = key;
        cfg_reset(&k, 1);
    }
    opt_save_soon();
}

void opt_save_soon(void) { g_save_at = plat_now_ns() + 400000000ull; }

int opt_save_tick(int force) {
    if (!g_save_at || (!force && plat_now_ns() < g_save_at)) return g_save_at != 0;
    g_save_at = 0;
    if (!cfg_save() && !g_save_logged) {
        g_save_logged = true;
        rt_log("menu: could not write totk.ini; the changed settings hold for this session");
    }
    return 0;
}

// ---- rows

bool opt_toggle(const char *key, UiTextId label, UiTextId desc, bool inverted) {
    const CfgMeta *m = cfg_meta(key);
    bool set = cfg_bool(key) != 0, def = m && strcmp(m->def, "0") != 0;
    bool on = set != inverted;   // what the row shows
    RowView v = {menu_text(on ? UI_MENU_ON : UI_MENU_OFF), set == def, false, NULL, true, on};
    if (!row(key, label, desc, v)) return false;   // any step flips it
    apply(key, set ? "0" : "1");
    return true;
}

bool opt_button(const char *id, UiTextId label, UiTextId desc, const char *value) {
    RowView v = {value ? value : "", false, false, NULL};
    return row(id, label, desc, v) == 2;   // A or a click; left and right do nothing
}

bool opt_toggle_text(const char *id, const char *label, const char *desc, bool on, const char *value) {
    // off is the plain state: its value drawn dim, without the "default" mark
    RowView v = {value ? value : menu_text(on ? UI_MENU_ON : UI_MENU_OFF), !on, false, on ? NULL : "", !value, on};
    return row_text(id, label, desc, v, false) != 0;   // any step flips it
}

// A group heading in the panel's small caps: upper case, steel, with a rule to the page's edge.
static void group_heading(const char *title) {
    if (g_filter[0]) return;   // searching: the rows stand on their own
    ImGui::Dummy(ImVec2(0, 16 * g_scale));
    char up[256];
    size_t n = 0;
    for (const char *t = title; *t && n + 4 < sizeof up;) {
        unsigned char c = (unsigned char)*t;
        if (c < 0x80) { up[n++] = c >= 'a' && c <= 'z' ? c - 32 : c; t++; }
        else if (c == 0xC3 && t[1]) {   // Latin-1 letters: the lower-case half sits 0x20 under the upper
            unsigned char d = (unsigned char)t[1];
            up[n++] = c;
            up[n++] = d >= 0xA0 && d <= 0xBE && d != 0xB7 ? d - 0x20 : d;
            t += 2;
        } else { up[n++] = *t++; }
    }
    up[n] = 0;
    ImVec2 p = ImGui::GetCursorScreenPos();
    float fs = ImGui::GetFontSize() * 0.78f;
    ImGui::GetWindowDrawList()->AddText(ImGui::GetFont(), fs, p, kSteel, up);
    float tw = ImGui::GetFont()->CalcTextSizeA(fs, FLT_MAX, 0, up).x;
    float x1 = p.x + ImGui::GetContentRegionAvail().x, y = p.y + fs * 0.55f;
    if (x1 > p.x + tw + 14 * g_scale)
        ImGui::GetWindowDrawList()->AddLine(ImVec2(p.x + tw + 14 * g_scale, y), ImVec2(x1, y), kBorder, 1.0f);
    ImGui::Dummy(ImVec2(0, fs * 1.55f));
}

void opt_group_text(const char *title) { group_heading(title); }

void opt_text_str(const char *text, bool warn) {
    if (g_filter[0] && !warn) return;
    ImGui::PushTextWrapPos(0);
    if (warn) ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(kWarning), "%s", text);
    else ImGui::TextUnformatted(text);
    ImGui::PopTextWrapPos();
}

void opt_group(UiTextId title) { group_heading(menu_text(title)); }

void opt_text(UiTextId text, bool warn) {
    if (g_filter[0] && !warn) return;
    ImGui::PushTextWrapPos(0);
    if (warn) ImGui::TextColored(ImGui::ColorConvertU32ToFloat4(kWarning), "%s", menu_text(text));
    else ImGui::TextUnformatted(menu_text(text));
    ImGui::PopTextWrapPos();
}

bool opt_choice_list(const char *key, UiTextId label, const char *const *values, const char *const *names, int n,
                     UiTextId desc, int cur, const char *note) {
    const CfgMeta *m = cfg_meta(key);
    const char *now = cfg_value(key);
    if (cur < 0)
        for (int i = 0; i < n; i++)
            if (!strcmp(values[i], now)) cur = i;
    int def = -1;
    for (int i = 0; m && i < n; i++)
        if (!strcmp(values[i], m->def)) def = i;
    RowView v = {cur >= 0 ? names[cur] : now, cur == def, true, note};
    int step = row(key, label, desc, v);
    if (!step || n <= 0) return false;
    int nv;
    if (cur < 0) nv = 0;
    else if (step == 2) nv = (cur + 1) % n;               // A / click: the next value, round to the first
    else nv = cur + step < 0 ? 0 : cur + step >= n ? n - 1 : cur + step;   // left / right stop at the ends
    if (nv == cur) return false;
    apply(key, values[nv]);
    return true;
}

bool opt_choice(const char *key, UiTextId label, const UiTextId *names, int n, UiTextId desc, const char *note) {
    enum { MAX = 32 };
    const CfgMeta *m = cfg_meta(key);
    const char *values[MAX], *shown[MAX];
    char buf[256];
    int k = 0;
    if (m && !m->def[0]) values[k++] = "";   // the automatic choice
    snprintf(buf, sizeof buf, "%s", m && m->values ? m->values : "");
    for (char *s = buf, *e; *s && k < MAX; s = e) {
        e = strchr(s, '|');
        if (e) *e++ = 0;
        else e = s + strlen(s);
        values[k++] = s;
    }
    if (n > k) n = k;
    for (int i = 0; i < n; i++) shown[i] = menu_text(names[i]);
    return opt_choice_list(key, label, values, shown, n, desc, -1, note);
}

bool opt_slider(const char *key, UiTextId label, float lo, float hi, UiTextId desc, float step, const char *fmt,
                const char *note, const char *fallback) {
    const char *set = cfg_get(key);
    const char *src = fallback && !(set && *set) ? fallback : key;   // unset: show the value in effect, the fallback's
    const CfgMeta *m = cfg_meta(src);
    // A key without a table default of its own (the per-stick dead zones) defaults to its fallback: the "default" mark
    // follows the fallback's default, not 0, even once the key is set.
    if (fallback && m && !m->def[0]) m = cfg_meta(fallback);
    double v = cfg_double(src), def = m && m->def[0] ? strtod(m->def, NULL) : lo;
    char shown[48];
    snprintf(shown, sizeof shown, fmt, v);
    RowView rv = {shown, fabs(v - def) < step * 0.01, true, note, false, false,
                  hi > lo ? (float)((v - lo) / (hi - lo)) : 0};
    int s = row(key, label, desc, rv);
    if (!s) return false;
    int steps = g_held && (hi - lo) > 40 * step ? 10 : 1;   // held: ten steps at a time over a long range
    double n = round(v / step) * step + (s == 2 ? step : s * step * steps);
    if (s == 2 && n > hi + step * 0.01) n = lo;   // A / click past the top goes round; left / right stop at the ends
    n = n < lo ? lo : n > hi ? hi : n;
    if (fabs(n - v) < step * 0.01) return false;
    char out[32];
    if (step >= 1) snprintf(out, sizeof out, "%d", (int)lround(n));
    else snprintf(out, sizeof out, "%g", round(n / step) * step);
    // Landing on the fallback's value unsets the key (its line leaves totk.ini), so the row follows the fallback again.
    apply(key, fallback && fabs(n - cfg_double(fallback)) < step * 0.01 ? "" : out);
    return true;
}

// ---- binding rows (the remapping rows of the Controls tab): a label and three cells, each its own nav item

// Text centred (left-aligned when centred is false) in [x0, x1] on a row from y to y + h, at the font size or smaller so
// a long name ("Нажатие правого стика", "Стрелка вправо") fits; under 65 % it is clipped instead.
static void fit_text(ImDrawList *dl, float x0, float x1, float y, float h, ImU32 col, const char *t, bool centred) {
    ImFont *font = ImGui::GetFont();
    float fs = ImGui::GetFontSize(), room = x1 - x0, tw = font->CalcTextSizeA(fs, FLT_MAX, 0, t).x;
    if (tw > room) {
        fs = fmaxf(fs * room / tw, fs * 0.65f);
        tw = font->CalcTextSizeA(fs, FLT_MAX, 0, t).x;
    }
    float x = centred && tw < room ? x0 + (room - tw) * 0.5f : x0;
    ImVec4 clip(x0, y, x1, y + h);
    dl->AddText(font, fs, ImVec2(x, y + (h - fs) * 0.5f), col, t, NULL, 0, &clip);
}

// The label column and the three cells of a binding row of width w.
static void bind_columns(float x, float w, float cx[3], float *cw) {
    float lw = floorf(w * 0.34f), gap = floorf(10 * g_scale);
    *cw = floorf((w - lw - gap * 3) / 3);
    for (int c = 0; c < 3; c++) cx[c] = x + lw + gap + c * (*cw + gap);
}

void opt_bind_header(UiTextId c0, UiTextId c1, UiTextId c2) {
    if (g_filter[0]) return;
    ImVec2 p = ImGui::GetCursorScreenPos();
    float w = ImGui::GetContentRegionAvail().x, cx[3], cw, fs = ImGui::GetFontSize() * 0.8f;
    bind_columns(p.x, w, cx, &cw);
    const UiTextId cols[3] = {c0, c1, c2};
    ImFont *font = ImGui::GetFont();
    for (int c = 0; c < 3; c++) {
        const char *t = menu_text(cols[c]);
        float tw = font->CalcTextSizeA(fs, FLT_MAX, 0, t).x;
        ImGui::GetWindowDrawList()->AddText(font, fs, ImVec2(cx[c] + (cw - tw) * 0.5f, p.y), kDim, t);
    }
    ImGui::Dummy(ImVec2(w, fs * 1.45f));
}

int opt_bind_row(const char *key, const char *label, UiTextId desc, const char *const cells[3], const bool enabled[3],
                 const char *note) {
    if (!filter_match(label)) return -1;
    ImGui::PushID(key);
    ImVec2 p = ImGui::GetCursorScreenPos();
    float fs = ImGui::GetFontSize(), w = ImGui::GetContentRegionAvail().x, h = floorf(fs * 2.15f), cx[3], cw;
    bind_columns(p.x, w, cx, &cw);
    ImDrawList *dl = ImGui::GetWindowDrawList();
    float r = 5 * g_scale, pad = 6 * g_scale;
    fit_text(dl, p.x + 16 * g_scale, cx[0] - fs * 0.3f, p.y, h, kFg, label, false);
    int result = -1;
    bool row_foc = false, row_hov = false;
    for (int c = 0; c < 3; c++) {
        ImVec2 a(cx[c], p.y), b(cx[c] + cw, p.y + h);
        const char *t = cells[c] && cells[c][0] ? cells[c] : "-";
        if (!enabled[c]) {   // not a nav item: the cursor skips it
            dl->AddRect(a, b, kBorder, r);
            fit_text(dl, a.x + pad, b.x - pad, a.y, h, kGrey, t, true);
            continue;
        }
        ImGui::SetCursorScreenPos(a);
        ImGui::PushID(c);
        ImGui::PushStyleColor(ImGuiCol_NavCursor, ImVec4(0, 0, 0, 0));   // the cell's own border shows the selection
        bool clicked = ImGui::InvisibleButton("##cell", ImVec2(cw, h), ImGuiButtonFlags_EnableNav);
        ImGui::PopStyleColor();
        char id[80];
        snprintf(id, sizeof id, "%s#%d", key, c);
        bool to_key = g_focus_key[0] && !strcmp(id, g_focus_key);
        if (g_take_first || to_key) {
            ImGui::SetFocusID(ImGui::GetItemID(), ImGui::GetCurrentWindow());
            ImGui::SetNavCursorVisible(true);
            if (g_take_first && !(g_page_mem && g_page_mem->scroll > 0)) ImGui::SetScrollY(0);
            else ImGui::ScrollToItem(ImGuiScrollFlags_KeepVisibleEdgeY);
            g_take_first = false;
            if (to_key) g_focus_key[0] = 0;
        }
        bool hov = ImGui::IsItemHovered(), foc = ImGui::IsItemFocused() && ImGui::GetCurrentContext()->NavCursorVisible;
        row_foc |= foc;
        row_hov |= hov;
        if (foc || clicked) mem_touch(id);   // where this page's cursor comes back to, cell and all
        else if (hov) snprintf(g_hover_key, sizeof g_hover_key, "%s", id);
        if (clicked) result = c;
        if (foc && (ImGui::IsKeyPressed(ImGuiKey_Delete, false) || ImGui::IsKeyPressed(ImGuiKey_Backspace, false) ||
                    ImGui::IsKeyPressed(ImGuiKey_GamepadFaceUp, false)))
            result = 10 + c;
        dl->AddRectFilled(a, b, hov || foc ? kSurface2 : kCard, r);
        dl->AddRect(a, b, hov || foc ? kSteel : kBorder, r, 0, hov || foc ? 1.5f : 1.0f);
        fit_text(dl, a.x + pad, b.x - pad, a.y, h, kFg, t, true);
        ImGui::PopID();
    }
    char k[64];
    snprintf(k, sizeof k, "TOTK_%s", key);
    if (row_foc) desc_set(g_focus, menu_text(desc), k, NULL, NULL);
    if (row_hov) desc_set(g_hover, menu_text(desc), k, NULL, NULL);
    if (!g_first.text[0]) desc_set(g_first, menu_text(desc), k, NULL, NULL);
    if (note && (row_foc || row_hov)) {   // e.g. what moved here, after the description
        Desc &d = row_hov ? g_hover : g_focus;
        size_t n = strlen(d.text);
        snprintf(d.text + n, sizeof d.text - n, "\n\n%s", note);
    }
    ImGui::SetCursorScreenPos(p);
    ImGui::Dummy(ImVec2(w, h));
    ImGui::PopID();
    return result;
}
