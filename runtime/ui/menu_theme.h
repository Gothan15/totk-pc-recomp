// The overlay's two themes: Herencia dark (the usb_monitor panel tokens) and a light parchment skin in the
// game's own colours (warm stone, Zonai teal, aged gold), the default. TOTK_MENU_THEME picks it live; every
// hand-drawn colour of the menu reads this palette, so a switch repaints rows, sidebar and description bar at
// once. Present path only (ImGui).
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
};

inline bool menu_theme_light(void) { return strcmp(cfg_value("TOTK_MENU_THEME"), "dark") != 0; }

inline const MenuPal &menu_pal(void) {
    static const MenuPal dark = {IM_COL32(155, 173, 192, 255), IM_COL32(133, 163, 209, 255),
                                 IM_COL32(219, 224, 230, 255), IM_COL32(137, 144, 153, 255),
                                 IM_COL32(105, 112, 122, 255), IM_COL32(36, 43, 53, 255),
                                 IM_COL32(14, 18, 26, 255),    IM_COL32(22, 26, 33, 255),
                                 IM_COL32(222, 169, 96, 255),  IM_COL32(108, 176, 137, 255),
                                 IM_COL32(191, 199, 209, 255), IM_COL32(155, 173, 192, 255)};
    // Parchment and pale stone, ink-brown text, Zonai teal for selection, aged gold in the borders: the
    // game's menu materials at reading contrast (fg on card above 10:1, dim above 5:1).
    static const MenuPal light = {IM_COL32(13, 110, 96, 255),   IM_COL32(14, 124, 107, 255),
                                  IM_COL32(46, 42, 32, 255),    IM_COL32(101, 92, 72, 255),
                                  IM_COL32(150, 140, 116, 255), IM_COL32(201, 184, 143, 255),
                                  IM_COL32(251, 246, 234, 255), IM_COL32(234, 223, 198, 255),
                                  IM_COL32(146, 84, 0, 255),    IM_COL32(24, 110, 62, 255),
                                  IM_COL32(58, 53, 40, 255),    IM_COL32(13, 110, 96, 255)};
    return menu_theme_light() ? light : dark;
}
