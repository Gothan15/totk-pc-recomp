// The overlay's two themes, both the usb_monitor panel tokens (globals.css): Herencia dark and its light
// theme (broken white, carbon black, brass gold and steel details), the default. TOTK_MENU_THEME picks it
// live; every hand-drawn colour of the menu reads this palette, so a switch repaints rows, tabs and the
// description bar at once. Present path only (ImGui).
#pragma once
#include <string.h>

#include "imgui.h"

extern "C" const char *cfg_value(const char *name);

struct MenuPal {
    ImU32 accent;    // selected row bar and border, group headings, counters
    ImU32 primary;   // switch on, slider fill
    ImU32 fg;        // labels and values
    ImU32 dim;       // muted text, default marks
    ImU32 grey;      // disabled rows
    ImU32 border;
    ImU32 card;      // a row at rest
    ImU32 surface2;  // a row hovered or focused, the sidebar's active item
    ImU32 warning;   // after-restart and note pills
    ImU32 success;   // applies-at-once pill
    ImU32 desc;      // description bar text
    ImU32 desc_note; // the impact note closing a description
    ImU32 knob;      // a switch's thumb (the panel's bg-background thumb, never the ink)
    ImU32 switch_off;// a switch's track at rest (the panel's bg-input)
};

inline bool menu_theme_light(void) { return strcmp(cfg_value("TOTK_MENU_THEME"), "dark") != 0; }
// Phase 1 of the Control + Herencia redesign applies to the Herencia presentation only; the sidebar and
// NVIDIA presentations keep their previous palette and density until their own pass.
inline bool menu_style_herencia(void) {
    const char *v = cfg_value("TOTK_MENU_STYLE");
    return strcmp(v, "sidebar") != 0 && strcmp(v, "nvidia") != 0;
}

// 0..1, set by layout_menu from the open/close (and tab) animation; 1 outside it.
inline float &menu_fade(void) { static float f = 1.0f; return f; }
inline ImU32 menu_faded(ImU32 c) {
    float f = menu_fade();
    if (f >= 1.0f) return c;
    unsigned a = (unsigned)((c >> IM_COL32_A_SHIFT) & 0xFF);
    return (c & ~(ImU32)0xFF000000u) | ((ImU32)(a * (f < 0 ? 0 : f)) << IM_COL32_A_SHIFT);
}

inline const MenuPal &menu_pal(void) {
    static const MenuPal dark = {IM_COL32(155, 173, 192, 255), IM_COL32(133, 163, 209, 255),
                                 IM_COL32(219, 224, 230, 255), IM_COL32(137, 144, 153, 255),
                                 IM_COL32(105, 112, 122, 255), IM_COL32(36, 43, 53, 255),
                                 IM_COL32(14, 18, 26, 255),    IM_COL32(22, 26, 33, 255),
                                 IM_COL32(222, 169, 96, 255),  IM_COL32(108, 176, 137, 255),
                                 IM_COL32(191, 199, 209, 255), IM_COL32(155, 173, 192, 255),
                                 IM_COL32(219, 224, 230, 255), IM_COL32(52, 62, 76, 255)};
    // usb_monitor light tokens (globals.css :root, oklch to sRGB): acero accent, primary navy ink,
    // foreground, muted-foreground, border, card, surface-2, warning, success.
    static const MenuPal light = {IM_COL32(92, 106, 123, 255),  IM_COL32(37, 38, 41, 255),
                                  IM_COL32(18, 23, 33, 255),    IM_COL32(82, 89, 98, 255),
                                  IM_COL32(140, 148, 158, 255), IM_COL32(207, 212, 218, 255),
                                  IM_COL32(251, 253, 254, 255), IM_COL32(233, 237, 242, 255),
                                  IM_COL32(168, 116, 42, 255),  IM_COL32(40, 106, 69, 255),
                                  IM_COL32(18, 23, 33, 255),    IM_COL32(92, 106, 123, 255),
                                  IM_COL32(251, 253, 254, 255), IM_COL32(180, 188, 198, 255)};
    // Control layout, Herencia skin (approved mock): broken white, carbon black, brass gold for the active
    // mark and steel only in details. The dark variant is the panel's warm black, not a blue-grey theme.
    static const MenuPal herencia_dark = {IM_COL32(197, 160, 80, 255),  IM_COL32(201, 164, 74, 255),
                                          IM_COL32(232, 228, 220, 255), IM_COL32(164, 158, 148, 255),
                                          IM_COL32(118, 112, 102, 255), IM_COL32(58, 50, 40, 255),
                                          IM_COL32(22, 18, 14, 255),    IM_COL32(38, 33, 27, 255),
                                          IM_COL32(201, 164, 74, 255),  IM_COL32(108, 176, 137, 255),
                                          IM_COL32(232, 228, 220, 255), IM_COL32(92, 106, 123, 255),
                                          IM_COL32(245, 243, 239, 255), IM_COL32(66, 59, 50, 255)};
    static const MenuPal herencia_light = {IM_COL32(188, 146, 63, 255),  IM_COL32(37, 38, 41, 255),
                                           IM_COL32(18, 23, 33, 255),    IM_COL32(92, 106, 123, 255),
                                           IM_COL32(140, 148, 158, 255), IM_COL32(216, 222, 230, 255),
                                           IM_COL32(251, 253, 254, 255), IM_COL32(233, 238, 243, 255),
                                           IM_COL32(168, 130, 47, 255),  IM_COL32(40, 106, 69, 255),
                                           IM_COL32(18, 23, 33, 255),    IM_COL32(92, 106, 123, 255),
                                           IM_COL32(251, 253, 254, 255), IM_COL32(180, 188, 198, 255)};
    const MenuPal &base = menu_style_herencia()
                              ? (menu_theme_light() ? herencia_light : herencia_dark)
                              : (menu_theme_light() ? light : dark);
    if (menu_fade() >= 1.0f) return base;
    static MenuPal faded;
    faded = base;
    ImU32 *fields = &faded.accent;
    for (size_t i = 0; i < sizeof(MenuPal) / sizeof(ImU32); i++) fields[i] = menu_faded(fields[i]);
    return faded;
}
