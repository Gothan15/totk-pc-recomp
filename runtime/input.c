// Host input for nn::hid (runtime/ov_input.c): an SDL3 gamepad (no SDL window needed), the keyboard and the mouse,
// merged into Switch npad button bits and stick axes. Button order follows libnx HidNpadButton (ISC). The key and pad
// bindings are the tables in input_map.c (totk.ini overrides them). The keyboard and the mouse come from the window
// system's back end (input_wsys.h: input_win.c with Win32, input_sdl.c with SDL), which also owns the cursor capture.
// Keys and their map: docs/controls.md.
// The gamepad also rumbles (input_rumble) and, when it has a gyro and an accelerometer, feeds the six-axis sensor from a
// thread of its own (input_motion_start). Every SDL call on the gamepad is made under `lock`, except the rumble writes (rumble_main).
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <string.h>
#include <SDL3/SDL.h>

#include "cfg.h"
#include "host.h"
#include "input.h"
#include "input_map.h"
#include "input_wsys.h"
#include "nvn_api.h"
#include "ui/menu.h"
#include "vk.h"
#include "platform/platform.h"
#include "gameplay_tweaks.h"
#include "renhdrum.h"

enum {
    STICK_MAX = 32767,
    STICK_DIR = 16384,
    TRIGGER_ON = 16384,
    BOW_ZR_PRESS_ON = 22938,        // ~0.70 analog travel: raised ZR actuation threshold while bow is active
    BOW_ZR_RELEASE_ON = 18022,      // ~0.55 analog travel: hysteresis release threshold while bow is active
    ZL_GUARD_PRESS_ON = 14745,      // ~0.45 analog travel: Link enters guard AFTER HEAVY_LOAD resistance is active
    ZL_GUARD_RELEASE_ON = 4915,     // ~0.15 analog travel: wide Schmitt hysteresis holds in-game guard steady
    ZL_GUARD_IMPACT_HOLD_ON = 1310, // ~0.04 analog travel: prevents impact/pulse bounce from dropping B_ZL
    RESCAN_MS = 1000,
};

static PlatMutex lock = PLAT_MUTEX_INIT;
static int state;                    // 0 not started, 1 running, -1 disabled or SDL failed
static volatile int32_t g_block, g_menu;   // text entry / host menu: 0 off, 1 open, 2 waiting for release
// The device the player used last (input_kbm_last): 1 keyboard and mouse, 0 the gamepad. A pad counts once a button is
// down or a stick is past half way (a drifting stick never switches), the mouse once it moved MOUSE_USED raw counts
// within one poll (a slow deliberate move does; a desk bump does not), the keyboard with any key or mouse button.
enum { PAD_USED = 16384, MOUSE_USED = 6 };
static volatile int32_t g_kbm_last = 1;
int input_kbm_last(void) { return __atomic_load_n(&g_kbm_last, __ATOMIC_RELAXED); }
int input_gameplay_active(void) { return !g_menu && !g_block && ikb_foreground() && ikb_captured(); }
static SDL_Gamepad *pad;
static uint64_t next_scan;
static volatile int32_t rumble_ready;   // the open gamepad has rumble motors (what input_rumble returns)
static void rumble_cancel(void);
static int pad_rumble;               // the open gamepad has rumble motors
static volatile int32_t pad_labels[4];  // ... and the labels of its south, east, west, north buttons (PAD_LABEL_*), any thread
static int pad_east_a;               // ... and labels its east face button A (Nintendo layout under TOTK_PAD_LAYOUT=auto)
static int pad_layout = -1;          // PAD_LAYOUT_* in effect for the open gamepad, -1 to pick again; live (cfg_version)
static unsigned pad_layout_seen;
static volatile int32_t pad_layout_shown = -1;   // pad_layout for the menu (any thread), -1 without a gamepad
// Steam Input: a game Steam starts gets SDL_GAMECONTROLLER_IGNORE_DEVICES, the vendor/product pairs of the controllers
// Steam reads itself, and sees Steam's virtual gamepad in their place. That pad has no motion sensors, so a Steam
// Controller, a Steam Deck or a DualSense under Steam Input gives no gyro. steam_reveal keeps the list here and clears
// the hint: the buttons and sticks still come from the virtual pad (scan_pads skips the listed devices, so Steam's
// remapping holds and nothing is read twice), and only the sensors come from the real controller (motion_source).
enum { STEAM_HIDDEN_MAX = 64 };
static uint16_t steam_hidden[STEAM_HIDDEN_MAX][2];   // vendor, product
static int steam_hidden_n;
static SDL_Gamepad *motion_extra;    // the hidden controller opened for its sensors only, NULL none
static int pad_hidden;               // the open gamepad is a controller Steam hid (scan_pads' fallback)
static uint64_t next_motion_scan;
static SDL_JoystickID sensor_pad;    // the gamepad whose sensors the motion thread set up, 0 none
static int sensor_ok;                // ... and it has both sensors, enabled
static int motion_thread;            // 0 not started, 1 running, -1 off (TOTK_MOTION=0, no SDL)
static char calib_pad_name[128];     // the controller the bias belongs to; empty when there is none

// SDL buttons of the gamepad inputs (input_map.h PAD_*), by position; PAD_ZL and PAD_ZR are the triggers (axes).
static const SDL_GamepadButton pad_sdl[PAD_COUNT] = {
    [PAD_SOUTH] = SDL_GAMEPAD_BUTTON_SOUTH, [PAD_EAST] = SDL_GAMEPAD_BUTTON_EAST, [PAD_WEST] = SDL_GAMEPAD_BUTTON_WEST,
    [PAD_NORTH] = SDL_GAMEPAD_BUTTON_NORTH, [PAD_LSTICK] = SDL_GAMEPAD_BUTTON_LEFT_STICK,
    [PAD_RSTICK] = SDL_GAMEPAD_BUTTON_RIGHT_STICK, [PAD_L] = SDL_GAMEPAD_BUTTON_LEFT_SHOULDER,
    [PAD_R] = SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, [PAD_START] = SDL_GAMEPAD_BUTTON_START, [PAD_BACK] = SDL_GAMEPAD_BUTTON_BACK,
    [PAD_DPAD_LEFT] = SDL_GAMEPAD_BUTTON_DPAD_LEFT, [PAD_DPAD_UP] = SDL_GAMEPAD_BUTTON_DPAD_UP,
    [PAD_DPAD_RIGHT] = SDL_GAMEPAD_BUTTON_DPAD_RIGHT, [PAD_DPAD_DOWN] = SDL_GAMEPAD_BUTTON_DPAD_DOWN,
    [PAD_LPADDLE1] = SDL_GAMEPAD_BUTTON_LEFT_PADDLE1, [PAD_RPADDLE1] = SDL_GAMEPAD_BUTTON_RIGHT_PADDLE1,
    [PAD_LPADDLE2] = SDL_GAMEPAD_BUTTON_LEFT_PADDLE2, [PAD_RPADDLE2] = SDL_GAMEPAD_BUTTON_RIGHT_PADDLE2,
    [PAD_TOUCHPAD] = SDL_GAMEPAD_BUTTON_TOUCHPAD,
};

// TOTK_INPUT_SCRIPT=<file>: lines "<frame> <button> [hold]", "<frame> LSTICK|RSTICK <x> <y> [hold]", "<frame> MOUSE
// <dx> <dy>" or "<frame> WHEEL <notches>" (+ away from the player), ORed into the real input.
// <frame> and its hold are 60 Hz ticks of game time since the first present (frame_step_ticks: presents at 60 fps), so
// the title menus get the presses at the same game time at any frame limit. A line "@<ms> ..." is timed instead: <ms>
// and its hold are milliseconds of the world clock (frame_step_world_us, game time since the loaded save's first
// frame), so it lands at the same game time at any frame rate and load length. A timed event shorter than a frame is
// applied once. In a script with timed lines (a recording) the untimed ones belong before the world clock: they stop
// when it starts, as the load ends at another tick in each run.
// at, hold: ticks, or microseconds of the world clock when timed.
typedef struct { uint64_t at, hold; int bit, stick, timed; int32_t x, y; int logged; char text[48]; } ScriptEv;
static const struct { const char *name; int bit; } script_buttons[] = {
    {"A", B_A}, {"B", B_B}, {"X", B_X}, {"Y", B_Y}, {"LCLICK", B_STICK_L}, {"RCLICK", B_STICK_R}, {"L", B_L}, {"R", B_R},
    {"ZL", B_ZL}, {"ZR", B_ZR}, {"PLUS", B_PLUS}, {"MINUS", B_MINUS}, {"LEFT", B_LEFT}, {"UP", B_UP}, {"RIGHT", B_RIGHT}, {"DOWN", B_DOWN},
};
static ScriptEv *script_ev;
static int script_n, script_state;   // 0 not loaded, 1 loaded
static int script_mixed;             // the script has timed lines: its untimed ones end where the world clock starts
static int32_t script_mouse[2];      // one-shot raw counts, consumed by the camera hook; under lock
static int32_t script_wheel;         // one-shot wheel notches, taken with the real ones (wheel_stick); under lock

static void script_load(void) {
    script_state = 1;
    const char *path = cfg_get("TOTK_INPUT_SCRIPT");
    if (!path || !*path) return;
    FILE *f = fopen(path, "r");
    if (!f) { rt_log("input: cannot open TOTK_INPUT_SCRIPT %s", path); return; }
    char line[256];
    int cap = 0, ln = 0;
    while (fgets(line, sizeof line, f)) {
        ln++;
        char *h = strchr(line, '#');
        if (h) *h = 0;
        char name[32];
        double at;
        int off = 0, timed = line[0] == '@';
        if (sscanf(line + timed, "%lf %31s%n", &at, name, &off) < 2 || at < 0) continue;
        off += timed;
        double unit = timed ? 1000.0 : 1.0;   // ms to us, or presents
        ScriptEv e = {.at = (uint64_t)(at * unit + 0.5), .hold = timed ? 66667 : 4, .bit = -1, .timed = timed};
        long a, b;
        double c;
        if (!strcmp(name, "QUICKSAVE") || !strcmp(name, "QUICKLOAD")) {
            e.stick = name[5] == 'S' ? 5 : 6, e.hold = 1;   // once, as quicksave's keys
            snprintf(e.text, sizeof e.text, "%s", name);
        } else if (!strcmp(name, "WHEEL")) {
            if (sscanf(line + off, "%ld", &a) != 1) { rt_log("input: script line %d: WHEEL needs notches", ln); continue; }
            e.stick = 4, e.x = (int32_t)a, e.hold = 1;   // one turn, never held
            snprintf(e.text, sizeof e.text, "WHEEL %d", e.x);
        } else if (!strcmp(name, "MOUSE") || !strcmp(name, "LSTICK") || !strcmp(name, "RSTICK")) {
            int n = sscanf(line + off, "%ld %ld %lf", &a, &b, &c);
            if (n < 2) { rt_log("input: script line %d: %s needs x y [hold]", ln, name); continue; }
            e.stick = name[0] == 'M' ? 3 : name[0] == 'L' ? 1 : 2; e.x = (int32_t)a; e.y = (int32_t)b;
            if (e.stick == 3) e.hold = 1;   // a displacement, never a held speed
            if (n >= 3 && c > 0) e.hold = (uint64_t)(c * unit + 0.5);
            snprintf(e.text, sizeof e.text, "%s %d %d", name, e.x, e.y);
        } else {
            for (size_t i = 0; i < sizeof script_buttons / sizeof *script_buttons; i++)
                if (!strcmp(name, script_buttons[i].name)) e.bit = script_buttons[i].bit;
            if (e.bit < 0) { rt_log("input: script line %d: unknown button %s", ln, name); continue; }
            if (sscanf(line + off, "%lf", &c) == 1 && c > 0) e.hold = (uint64_t)(c * unit + 0.5);
            snprintf(e.text, sizeof e.text, "%s", name);
        }
        if (script_n == cap) {
            cap = cap ? cap * 2 : 32;
            script_ev = realloc(script_ev, (size_t)cap * sizeof *script_ev);
            if (!script_ev) { script_n = 0; fclose(f); return; }
        }
        script_ev[script_n++] = e;
        script_mixed |= timed;
    }
    fclose(f);
    rt_log("input: script %s, %d events", path, script_n);
}

// Under lock: the Switch buttons the input script pressed in the last poll, apart from the keys' and the gamepad's, so
// a gamepad combo can count a scripted press as the gamepad's without counting the keys bound to the same buttons
static uint64_t script_seen;

static void script_apply(uint64_t *b, int32_t sl[2], int32_t sr[2]) {
    if (!script_state) script_load();
    if (!script_n) return;
    uint64_t fr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), tick = frame_step_ticks();
    int64_t w = frame_step_world_us();
    for (int i = 0; i < script_n; i++) {
        ScriptEv *e = &script_ev[i];
        if (e->timed ? w < 0 : script_mixed && w >= 0) continue;
        uint64_t now = e->timed ? (uint64_t)w : tick;
        // A one-shot (MOUSE, WHEEL) goes in at the first poll at or after its time: a poll that skips a tick (the
        // game below 60 fps) would otherwise lose it
        if (e->stick >= 3 ? e->logged || now < e->at
                          : now < e->at || (now >= e->at + e->hold && (e->logged || !e->timed))) continue;
        if (!e->logged) {
            e->logged = 1;
            if (e->timed) rt_log("input: script frame %llu at %.1f ms: %s", (unsigned long long)fr, w / 1000.0, e->text);
            else rt_log("input: script frame %llu tick %llu: %s", (unsigned long long)fr, (unsigned long long)tick, e->text);
        }
        if (e->stick >= 5) quicksave_request(e->stick == 6);
        else if (e->stick == 4) script_wheel += e->x;
        else if (e->stick == 3) {
            int64_t x = (int64_t)script_mouse[0] + e->x, y = (int64_t)script_mouse[1] + e->y;
            script_mouse[0] = (int32_t)(x < INT32_MIN ? INT32_MIN : x > INT32_MAX ? INT32_MAX : x);
            script_mouse[1] = (int32_t)(y < INT32_MIN ? INT32_MIN : y > INT32_MAX ? INT32_MAX : y);
        } else if (e->stick) { int32_t *s = e->stick == 1 ? sl : sr; s[0] = e->x; s[1] = e->y; }
        else *b |= 1ull << e->bit;
    }
}

// TOTK_INPUT_RECORD=<file>: writes the merged input as TOTK_INPUT_SCRIPT lines, one per button press and per stick
// segment, so a played session replays as a script. A stick segment ends when an axis moves by more than REC_STICK_STEP.
// An event that begins on the world clock is written timed ("@<ms>", hold in ms), one before it in ticks
// (frame_step_ticks). When the world clock starts, held buttons and sticks are cut there and go on as timed events.
enum { REC_STICK_STEP = 2048 };
static FILE *rec;
static int rec_state;                // 0 not opened, 1 recording, -1 off
static uint64_t rec_down[16];        // tick + 1 at which each button went down, 0 while up
static int64_t rec_down_w[16];       // the world clock then, -1 before it started
static uint64_t rec_stick_from[2];   // tick + 1 at which the current non-zero stick segment began
static int64_t rec_stick_w[2];
static int32_t rec_stick[2][2];
static int64_t rec_last_w = -1;      // the world clock at the previous apply

// "<tick> <what> <hold>" or "@<ms> <what> <hold ms>": from tick from and world clock from_w to now.
static void rec_line(uint64_t from, int64_t from_w, uint64_t fr, int64_t w, const char *what) {
    if (from_w >= 0 && w >= from_w)
        fprintf(rec, "@%.1f %s %.1f\n", from_w / 1000.0, what, (w > from_w ? w - from_w : 1000) / 1000.0);
    else
        fprintf(rec, "%llu %s %llu\n", (unsigned long long)from, what, (unsigned long long)(fr > from ? fr - from : 1));
}

static void rec_close_stick(int s, uint64_t fr, int64_t w) {
    if (!rec_stick_from[s]) return;
    char what[48];
    snprintf(what, sizeof what, "%s %d %d", s ? "RSTICK" : "LSTICK", rec_stick[s][0], rec_stick[s][1]);
    rec_line(rec_stick_from[s] - 1, rec_stick_w[s], fr, w, what);
    rec_stick_from[s] = 0;
}

static void rec_flush_all(void) {
    if (rec_state != 1) return;
    uint64_t fr = frame_step_ticks() + 1;
    int64_t w = frame_step_world_us();
    for (int i = 0; i < 16; i++)
        if (rec_down[i]) { rec_line(rec_down[i] - 1, rec_down_w[i], fr, w, script_buttons[i].name); rec_down[i] = 0; }
    rec_close_stick(0, fr, w);
    rec_close_stick(1, fr, w);
    fflush(rec);
}

static void rec_apply(uint64_t b, const int32_t sl[2], const int32_t sr[2]) {
    if (!rec_state) {
        const char *path = cfg_get("TOTK_INPUT_RECORD");   // no default: not recording when unset
        rec = path && *path ? fopen(path, "w") : NULL;
        rec_state = rec ? 1 : -1;
        if (path && *path && !rec) rt_log("input: cannot open TOTK_INPUT_RECORD %s", path);
        if (rec) { fprintf(rec, "# Recorded input (TOTK_INPUT_RECORD); frame = 60 Hz ticks of game time, @ms = world clock.\n"); atexit(rec_flush_all);
                   rt_log("input: recording to %s", path); }
    }
    if (rec_state != 1) return;
    uint64_t fr = frame_step_ticks();
    int64_t w = frame_step_world_us();
    int wrote = 0;
    if (w >= 0 && rec_last_w < 0) {   // the world clock starts: what is held goes on as timed events from @0
        for (int i = 0; i < 16; i++)
            if (rec_down[i]) {
                rec_line(rec_down[i] - 1, -1, fr, -1, script_buttons[i].name);
                rec_down[i] = fr + 1, rec_down_w[i] = w;
                wrote = 1;
            }
        for (int s = 0; s < 2; s++)
            if (rec_stick_from[s]) {
                rec_close_stick(s, fr, -1);
                rec_stick_from[s] = fr + 1, rec_stick_w[s] = w;
                wrote = 1;
            }
    }
    rec_last_w = w;
    for (int i = 0; i < 16; i++) {
        int bit = script_buttons[i].bit, down = (b >> bit & 1) != 0;
        if (down && !rec_down[i]) rec_down[i] = fr + 1, rec_down_w[i] = w;
        else if (!down && rec_down[i]) {
            rec_line(rec_down[i] - 1, rec_down_w[i], fr, w, script_buttons[i].name);
            rec_down[i] = 0;
            wrote = 1;
        }
    }
    const int32_t *st[2] = {sl, sr};
    for (int s = 0; s < 2; s++) {
        int moved = abs(st[s][0] - rec_stick[s][0]) > REC_STICK_STEP || abs(st[s][1] - rec_stick[s][1]) > REC_STICK_STEP ||
                    ((st[s][0] || st[s][1]) != (rec_stick[s][0] || rec_stick[s][1]));
        if (!moved) continue;
        if (rec_stick_from[s]) { rec_close_stick(s, fr, w); wrote = 1; }
        rec_stick[s][0] = st[s][0]; rec_stick[s][1] = st[s][1];
        if (st[s][0] || st[s][1]) rec_stick_from[s] = fr + 1, rec_stick_w[s] = w;
    }
    if (wrote) fflush(rec);
}

void input_direct_mouse_sample(int enabled, int32_t *dx, int32_t *dy) {
    plat_mutex_lock(&lock);
    // the moving free camera takes the mouse (freecam_gate)
    enabled = enabled && !g_block && !g_menu && freecam_state() != FREECAM_MOVE;
    *dx = script_mouse[0]; *dy = script_mouse[1];
    script_mouse[0] = script_mouse[1] = 0;
    if (!enabled) { *dx = *dy = 0; }
    else if (ikb_captured() && ikb_foreground() && input_cursor_allowed()) {
        int32_t x, y;
        ikb_mouse_take(&x, &y);
        int64_t sx = (int64_t)*dx + x, sy = (int64_t)*dy + y;
        *dx = (int32_t)(sx < INT32_MIN ? INT32_MIN : sx > INT32_MAX ? INT32_MAX : sx);
        *dy = (int32_t)(sy < INT32_MIN ? INT32_MIN : sy > INT32_MAX ? INT32_MAX : sy);
    }
    if (enabled && (*dx || *dy) && rec_state == 1) {
        char what[80];
        snprintf(what, sizeof what, "MOUSE %d %d", *dx, *dy);
        int64_t w = frame_step_world_us();
        uint64_t tick = frame_step_ticks();
        rec_line(tick, w, tick + 1, w, what);
        fflush(rec);
    }
    plat_mutex_unlock(&lock);
}

// A turn of the real wheel as a WHEEL line of the recording (one-shot, as a MOUSE line). Under lock.
static void rec_wheel(int32_t notches) {
    if (rec_state != 1) return;
    char what[32];
    snprintf(what, sizeof what, "WHEEL %d", notches);
    int64_t w = frame_step_world_us();
    uint64_t tick = frame_step_ticks();
    rec_line(tick, w, tick + 1, w, what);
    fflush(rec);
}

static float mouse_sens = -1;              // TOTK_MOUSE_SENS, 0 = mouse camera off; live (cfg_version)
static unsigned mouse_sens_seen;

static float mouse_sens_get(void) {
    unsigned ver = cfg_version();
    if (mouse_sens >= 0 && ver == mouse_sens_seen) return mouse_sens;
    mouse_sens_seen = ver;
    double v = cfg_double("TOTK_MOUSE_SENS");
    mouse_sens = (float)(v < 0 ? 0 : v > 10 ? 10 : v);
    return mouse_sens;
}


// ---- walk key: the keyboard's stick samples scaled down while a key is held (TOTK_WALK_KEY, TOTK_WALK_SCALE)
// A keyboard key is all or nothing, so every keyboard-driven stick sample is +/-32767 and the game only ever sees a
// full tilt. Holding this key scales those two samples, which gives the half tilt a gamepad gets from its analog range,
// so the keyboard can walk as well as run. yuzu and eden do the same with their modifier and modifier_scale settings.
// Only the keyboard is scaled: the gamepad's axes and the mouse camera sample their own values.
static int walk_key = KEY_NONE;        // TOTK_WALK_KEY as a KEY_*, KEY_NONE = off; live (cfg_version)
static float walk_scale = 0.51f;       // TOTK_WALK_SCALE, 0.2 to 0.9; live (cfg_version)
static unsigned walk_seen = ~0u;

// The ini takes the key names the Controls tab writes; a hand-written line may spell them in any case.
static int name_matches(const char *name, const char *key) {
    for (; *name && *key; name++, key++) {
        unsigned char a = (unsigned char)*name, b = (unsigned char)*key;
        if (a >= 'A' && a <= 'Z') a = (unsigned char)(a - 'A' + 'a');
        if (b >= 'A' && b <= 'Z') b = (unsigned char)(b - 'A' + 'a');
        if (a != b) return 0;
    }
    return *name == *key;
}

static void walk_get(void) {
    unsigned ver = cfg_version();
    if (ver == walk_seen) return;
    walk_seen = ver;
    const char *name = cfg_value("TOTK_WALK_KEY");   // "none" (the default) turns the key off
    int key = KEY_NONE;
    if (*name && !name_matches(name, "none")) {
        for (int k = KEY_A; k < KEY_COUNT && key == KEY_NONE; k++)
            if (input_key_name(k) && name_matches(name, input_key_name(k))) key = k;
        if (key == KEY_NONE) rt_log("input: walk_key: unknown key '%s', the keyboard sticks keep their full tilt", name);
    }
    // 0.51 rather than 0.5: a keyboard sample is 32767, and 32767 * 0.5 = 16383 falls one short of stick_bits'
    // STICK_DIR (16384), which would leave the game's stick-direction bits clear while the walk key is held. The value
    // in the settings table carries that default; this code only rejects what the table's range does not allow.
    const char *sv = cfg_value("TOTK_WALK_SCALE");
    char *end;
    double d = strtod(sv, &end);
    double s = end == sv || *end || !(d >= 0.2 && d <= 0.9) ? strtod(cfg_meta("TOTK_WALK_SCALE")->def, NULL) : d;
    if (key != walk_key || (float)s != walk_scale) {
        walk_key = key;
        walk_scale = (float)s;
        rt_log("input: walk key %s, keyboard sticks at %.0f%% of their tilt (mouse and gamepad unchanged)",
               key != KEY_NONE ? input_key_name(key) : "off", s * 100);
    }
}

static int mouse_selector;
int input_direct_mouse_selector_active(void) { return __atomic_load_n(&mouse_selector, __ATOMIC_RELAXED) != 0; }

// A script's MOUSE line within the last 100 ms (under `lock`): mouse_camera then makes a stick of it
static uint64_t script_mouse_at;
static int input_script_mouse_recent(void) {
    uint64_t now = plat_now_ns();
    if (script_mouse[0] || script_mouse[1]) script_mouse_at = now;
    return script_mouse_at && now - script_mouse_at < 100000000ull;
}

// Selector 1 is a radial wheel, 2..4 are distinct horizontal quick lists; only a wheel retains a virtual cursor.
// Under `lock`.
static void mouse_camera(int32_t out[2], int selector) {
    static uint64_t frame = ~0ull, t0;
    static int32_t held[2];
    static int was_selector;
    static float cursor[2];
    static InputMouseRow row;
    uint64_t now = plat_now_ns();
    int32_t dx, dy;
    if (!input_direct_mouse_enabled() || !ikb_captured()) selector = 0;
    __atomic_store_n(&mouse_selector, selector, __ATOMIC_RELAXED);
    if (selector) {
        if (was_selector != selector) cursor[0] = cursor[1] = 0, row = (InputMouseRow){0};
        was_selector = selector;
        ikb_mouse_take(&dx, &dy);
        if (selector == 1) input_direct_mouse_radial(dx, dy, mouse_sens_get(), cursor, out);
        else input_direct_mouse_row(dx, mouse_sens_get(), now, &row, out);
        held[0] = held[1] = 0; frame = ~0ull;
        return;
    }
    if (was_selector) {
        was_selector = 0; cursor[0] = cursor[1] = 0; row = (InputMouseRow){0};
        ikb_mouse_take(&dx, &dy);   // release the wheel without sending its last movement to the camera
        held[0] = held[1] = out[0] = out[1] = 0; frame = ~0ull;
        return;
    }
    if (input_direct_mouse_active()) {
        held[0] = held[1] = out[0] = out[1] = 0;
        frame = ~0ull;
        return;   // the camera update takes the raw counts itself, once, outside the HID stick path
    }
    // A script's MOUSE lines move the stick as the mouse does, captured or not (in direct mode the camera hook takes
    // them, input_direct_mouse_sample): for 100 ms after one the stick is the mouse's, as while captured
    int scripted = input_script_mouse_recent();
    if (!ikb_captured() && !scripted) {
        ikb_mouse_take(&dx, &dy);
        held[0] = held[1] = 0;
        frame = ~0ull;
    } else {
        uint64_t fr = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
        double age = frame == ~0ull ? 0 : (double)(now - t0) / 1e9;
        if (fr != frame) {
            double dt = age < 0.004 ? 0.004 : age > 0.1 ? 0.1 : age;
            ikb_mouse_take(&dx, &dy);
            if (!ikb_captured()) dx = dy = 0;
            dx += script_mouse[0], dy += script_mouse[1];
            script_mouse[0] = script_mouse[1] = 0;
            input_mouse_stick(dx, dy, dt, mouse_sens_get(), held);
            frame = fr;
            t0 = now;
        } else if (age > 0.1) {
            held[0] = held[1] = 0;   // frames stopped: do not hold a deflection
        }
    }
    double k = cam_speed_applied(), x = held[0] / k, y = held[1] / k, len = sqrt(x * x + y * y);
    if (len > STICK_MAX) x *= STICK_MAX / len, y *= STICK_MAX / len;
    out[0] = (int32_t)lround(x);
    out[1] = (int32_t)lround(y);
}

static float stick_dead[2] = {-1, -1};     // input_pad_deadzone of the left and right stick; live (cfg_version)
static unsigned stick_dead_seen;

static float stick_dead_get(int s) {
    unsigned ver = cfg_version();
    if (stick_dead[0] < 0 || ver != stick_dead_seen) {
        stick_dead_seen = ver;
        stick_dead[0] = input_pad_deadzone(0);
        stick_dead[1] = input_pad_deadzone(1);
    }
    return stick_dead[s];
}

// One gamepad stick through the dead zone; SDL's Y grows downwards, the Switch's upwards.
static void stick(SDL_GamepadAxis ax, SDL_GamepadAxis ay, float dead, int32_t out[2]) {
    input_pad_stick(SDL_GetGamepadAxis(pad, ax), -(int32_t)SDL_GetGamepadAxis(pad, ay), dead, out);
}

// Before SDL_Init: keep the controllers Steam hid (steam_hidden) and let SDL open them. The list is
// "0xVVVV/0xPPPP,..." (SDL's own format). With motion off (TOTK_MOTION=0 at start) Steam's list stays in force.
static void steam_reveal(void) {
    const char *e = getenv("SDL_GAMECONTROLLER_IGNORE_DEVICES");
    if (!e || !*e || !cfg_bool("TOTK_MOTION")) return;
    for (const char *s = e; *s && steam_hidden_n < STEAM_HIDDEN_MAX;) {
        unsigned v, p;
        int used = 0;
        if (sscanf(s, " %x/%x%n", &v, &p, &used) == 2 && used > 0) {
            steam_hidden[steam_hidden_n][0] = (uint16_t)v;
            steam_hidden[steam_hidden_n][1] = (uint16_t)p;
            steam_hidden_n++;
            s += used;
        }
        const char *c = strchr(s, ',');
        if (!c) break;
        s = c + 1;
    }
    if (!steam_hidden_n) return;
    // The environment outranks a hint of normal priority, so this one overrides it
    SDL_SetHintWithPriority(SDL_HINT_GAMECONTROLLER_IGNORE_DEVICES, "", SDL_HINT_OVERRIDE);
    rt_log("input: Steam Input hides %d controller type(s); buttons stay on Steam's virtual gamepad, motion is read "
           "from the controller itself", steam_hidden_n);
}

// The ids the device itself reports. SDL_GetGamepadVendorForID and ...ProductForID give a Steam virtual pad the ids of
// the controller behind it, which would make it look like a controller Steam hid; the GUID keeps the device's own.
static void raw_ids(SDL_JoystickID id, uint16_t *v, uint16_t *p) {
    SDL_GetJoystickGUIDInfo(SDL_GetGamepadGUIDForID(id), v, p, NULL, NULL);
}

static int steam_hidden_id(SDL_JoystickID id) {
    uint16_t v, p;
    raw_ids(id, &v, &p);
    for (int i = 0; i < steam_hidden_n; i++)
        if (steam_hidden[i][0] == v && steam_hidden[i][1] == p) return 1;
    return 0;
}


// Steam's virtual gamepad: Valve's vendor id with product 0x11ff in the device's own ids (raw_ids; SDL's
// SDL_IsJoystickSteamVirtualGamepad is not public)
static int steam_virtual(SDL_Gamepad *g) {
    uint16_t v, p;
    raw_ids(SDL_GetGamepadID(g), &v, &p);
    return v == 0x28de && p == 0x11ff;
}

// ---- RenHDrum 0.6.0 dynamic runtime integration (Switch 1 & 2, DualSense HD Haptics & triggers, Xbox, Steam 2026)
enum {
    DS_TRIG_OFF = 0,
    DS_TRIG_LOW = 1,
    DS_TRIG_MEDIUM = 2,
    DS_TRIG_HIGH = 3,
    DS_EFFECT_BYTES = 11,
    DS_MODE_OFF_BYTE = 0x05,
};
static const uint8_t DS_OFF_EFFECT11[DS_EFFECT_BYTES] = {DS_MODE_OFF_BYTE};

typedef uint32_t (*pfn_renhdrum_version)(void);
typedef int32_t (*pfn_renhdrum_settings_default)(RenHdcSettings *);
typedef int32_t (*pfn_renhdrum_settings_resolve_pure)(const RenHdcConfig *, RenHdcSettings *);
typedef RenHdcEngine *(*pfn_renhdrum_engine_create)(bool, bool);
typedef void (*pfn_renhdrum_engine_destroy)(RenHdcEngine *);
typedef int32_t (*pfn_renhdrum_engine_apply_settings)(RenHdcEngine *, const RenHdcSettings *);
typedef int32_t (*pfn_renhdrum_engine_push_sample)(RenHdcEngine *, int64_t, float, float, float, float, float, float, float, float);
typedef int32_t (*pfn_renhdrum_engine_push_half_sample)(RenHdcEngine *, int64_t, bool, float, float, float, float);
typedef int32_t (*pfn_renhdrum_engine_tick)(RenHdcEngine *, int64_t, uint8_t *);
typedef RenHdcPro2 *(*pfn_renhdrum_pro2_create)(uint16_t);
typedef void (*pfn_renhdrum_pro2_destroy)(RenHdcPro2 *);
typedef int32_t (*pfn_renhdrum_pro2_push_half_sample)(RenHdcPro2 *, int64_t, bool, float, float, float, float);
typedef int32_t (*pfn_renhdrum_pro2_build_report)(RenHdcPro2 *, int64_t, uint8_t *);
typedef int32_t (*pfn_renhdrum_pro2_silent_report)(RenHdcPro2 *, uint8_t *);
typedef RenHdcDualSenseDsp *(*pfn_renhdrum_dualsense_dsp_create)(int32_t, bool);
typedef void (*pfn_renhdrum_dualsense_dsp_destroy)(RenHdcDualSenseDsp *);
typedef int32_t (*pfn_renhdrum_dualsense_dsp_set_target)(RenHdcDualSenseDsp *, float, float, float, float, float, float, float, float);
typedef int32_t (*pfn_renhdrum_dualsense_dsp_set_half_target)(RenHdcDualSenseDsp *, bool, float, float, float, float);
typedef int32_t (*pfn_renhdrum_dualsense_dsp_set_speaker)(RenHdcDualSenseDsp *, int32_t);
typedef int32_t (*pfn_renhdrum_dualsense_dsp_fill_f32)(RenHdcDualSenseDsp *, float *, size_t);
typedef int32_t (*pfn_renhdrum_dualsense_dsp_build_bt_report)(RenHdcDualSenseDsp *, uint8_t, uint8_t *);
typedef int32_t (*pfn_renhdrum_dualsense_dsp_build_bt36_report)(RenHdcDualSenseDsp *, const uint8_t *, uint8_t, uint8_t *);
typedef int32_t (*pfn_renhdrum_hd_haptics_speaker_block)(int32_t, uint8_t *);
typedef int32_t (*pfn_renhdrum_hd_haptics_trigger_block)(int32_t, const uint8_t *, uint8_t *);
typedef RenHdcTriTrigger *(*pfn_renhdrum_tri_trigger_create)(void);
typedef void (*pfn_renhdrum_tri_trigger_destroy)(RenHdcTriTrigger *);
typedef int32_t (*pfn_renhdrum_tri_trigger_update)(RenHdcTriTrigger *, uint32_t, uint8_t, float, float, float, float, bool, uint8_t *);
typedef void (*pfn_renhdrum_tri_trigger_note_action)(RenHdcTriTrigger *, uint32_t);
typedef RenHdcTriggerPreset *(*pfn_renhdrum_trigger_preset_create)(void);
typedef void (*pfn_renhdrum_trigger_preset_destroy)(RenHdcTriggerPreset *);
typedef void (*pfn_renhdrum_trigger_preset_set)(RenHdcTriggerPreset *, uint8_t, float, uint32_t);
typedef int32_t (*pfn_renhdrum_trigger_preset_tick)(RenHdcTriggerPreset *, uint32_t, uint8_t *);
typedef RenHdcXboxRumble *(*pfn_renhdrum_xbox_rumble_create)(bool);
typedef void (*pfn_renhdrum_xbox_rumble_destroy)(RenHdcXboxRumble *);
typedef int32_t (*pfn_renhdrum_xbox_rumble_push_half_sample)(RenHdcXboxRumble *, int64_t, bool, float, float, float, float);
typedef int32_t (*pfn_renhdrum_xbox_rumble_tick)(RenHdcXboxRumble *, int64_t, uint16_t *);
typedef int32_t (*pfn_renhdrum_xbox_rumble_resend)(RenHdcXboxRumble *);
typedef void (*pfn_renhdrum_set_nx2_mode)(int32_t);
typedef RenHdcDualSenseDsp *(*pfn_renhdrum_valve_grip_dsp_create)(int32_t, bool);
typedef RenHdcDualSenseDsp *(*pfn_renhdrum_valve_grip_dsp_create_ex)(int32_t, bool, bool);
typedef int32_t (*pfn_renhdrum_valve_grip_build_report)(RenHdcDualSenseDsp *, uint8_t, uint8_t *);
typedef int32_t (*pfn_renhdrum_valve_grip_mode_tick)(RenHdcDualSenseDsp *, uint8_t, uint64_t, bool, uint8_t *);
typedef int32_t (*pfn_renhdrum_valve_grip_mode_off)(uint8_t, uint8_t *);
typedef int32_t (*pfn_renhdrum_device_classify)(uint16_t, uint16_t, RenHdcDeviceInfo *);
typedef const char *(*pfn_renhdrum_claim_status_text)(int32_t);

typedef struct {
    pfn_renhdrum_version version;
    pfn_renhdrum_settings_default settings_default;
    pfn_renhdrum_settings_resolve_pure settings_resolve_pure;
    pfn_renhdrum_engine_create engine_create;
    pfn_renhdrum_engine_destroy engine_destroy;
    pfn_renhdrum_engine_apply_settings engine_apply_settings;
    pfn_renhdrum_engine_push_sample engine_push_sample;
    pfn_renhdrum_engine_push_half_sample engine_push_half_sample;
    pfn_renhdrum_engine_tick engine_tick;
    pfn_renhdrum_pro2_create pro2_create;
    pfn_renhdrum_pro2_destroy pro2_destroy;
    pfn_renhdrum_pro2_push_half_sample pro2_push_half_sample;
    pfn_renhdrum_pro2_build_report pro2_build_report;
    pfn_renhdrum_pro2_silent_report pro2_silent_report;
    pfn_renhdrum_dualsense_dsp_create dualsense_dsp_create;
    pfn_renhdrum_dualsense_dsp_destroy dualsense_dsp_destroy;
    pfn_renhdrum_dualsense_dsp_set_target dualsense_dsp_set_target;
    pfn_renhdrum_dualsense_dsp_set_half_target dualsense_dsp_set_half_target;
    pfn_renhdrum_dualsense_dsp_set_speaker dualsense_dsp_set_speaker;
    pfn_renhdrum_dualsense_dsp_fill_f32 dualsense_dsp_fill_f32;
    pfn_renhdrum_dualsense_dsp_build_bt_report dualsense_dsp_build_bt_report;
    pfn_renhdrum_dualsense_dsp_build_bt36_report dualsense_dsp_build_bt36_report;
    pfn_renhdrum_hd_haptics_speaker_block hd_haptics_speaker_block;
    pfn_renhdrum_hd_haptics_trigger_block hd_haptics_trigger_block;
    pfn_renhdrum_tri_trigger_create tri_trigger_create;
    pfn_renhdrum_tri_trigger_destroy tri_trigger_destroy;
    pfn_renhdrum_tri_trigger_update tri_trigger_update;
    pfn_renhdrum_tri_trigger_note_action tri_trigger_note_action;
    pfn_renhdrum_trigger_preset_create trigger_preset_create;
    pfn_renhdrum_trigger_preset_destroy trigger_preset_destroy;
    pfn_renhdrum_trigger_preset_set trigger_preset_set;
    pfn_renhdrum_trigger_preset_tick trigger_preset_tick;
    pfn_renhdrum_xbox_rumble_create xbox_rumble_create;
    pfn_renhdrum_xbox_rumble_destroy xbox_rumble_destroy;
    pfn_renhdrum_xbox_rumble_push_half_sample xbox_rumble_push_half_sample;
    pfn_renhdrum_xbox_rumble_tick xbox_rumble_tick;
    pfn_renhdrum_xbox_rumble_resend xbox_rumble_resend;
    pfn_renhdrum_set_nx2_mode set_nx2_mode;
    pfn_renhdrum_valve_grip_dsp_create valve_grip_dsp_create;
    pfn_renhdrum_valve_grip_dsp_create_ex valve_grip_dsp_create_ex;
    pfn_renhdrum_valve_grip_build_report valve_grip_build_report;
    pfn_renhdrum_valve_grip_mode_tick valve_grip_mode_tick;
    pfn_renhdrum_valve_grip_mode_off valve_grip_mode_off;
    pfn_renhdrum_device_classify device_classify;
    pfn_renhdrum_claim_status_text claim_status_text;
} RenHdrumApi;

static RenHdrumApi rh;
static PlatMutex rh_lock = PLAT_MUTEX_INIT;
static volatile int32_t rh_state;             // 0 not tried, 1 loaded, -1 unavailable
static PlatMutex dsp_lock = PLAT_MUTEX_INIT;  // guards dualsense_dsp and steam_dsp for real-time callbacks
static int pad_ds5;                           // 1 when the open gamepad is a DualSense / Edge managed by RenHDrum
static RenHdcDualSenseDsp *dualsense_dsp;     // under dsp_lock (and lock on create/destroy)
static SDL_AudioStream *ds_audio_stream;      // under lock: 4-channel 48 kHz f32 USB audio stream
static int ds_init_audio;                     // 1 if we initialized SDL_INIT_AUDIO
static int ds_is_bt;                          // 1 if DualSense is connected over Bluetooth
static int ds_speaker_on;                     // 1 while USB HD Haptics speaker block is enabled on the pad
static int ds_bt_report36;                    // 1 while Bluetooth DualSense uses combined report 0x36 (HD Haptics)
static uint64_t ds_bt_last_active_ns;         // timestamp of last BT report (0x36 or 0x32) with non-zero signal
static uint64_t ds_bt_next_ns;                // next scheduled BT report timestamp
static int ds_audio_tries;                    // USB audio open retry count (max 10)
static uint64_t ds_audio_last_try_ns;         // timestamp of last USB audio open attempt
static RenHdcTriTrigger *ds_tri[2];           // under lock: [0] L2, [1] R2 Tier 1 vibration-reactive triggers
static float ds_tri_sample[2][4];             // latest HD rumble sample (al, fl, ah, fh) for [0] left / [1] right
static int ds_tri_fresh[2];                   // 1 when ds_tri_sample[s] is new since the last tri_trigger_update
static uint8_t ds_tri_last[2][DS_EFFECT_BYTES];      // last 11-byte effect from tri_trigger_update
static int ds_tri_valid[2];                   // 1 when ds_tri_last[s] is an active pulse (!= 0x05)
static RenHdcTriggerPreset *ds_preset[2];     // under lock: [0] L2, [1] R2 Tier 2 adaptive trigger presets
static uint8_t ds_preset_last[2][DS_EFFECT_BYTES];   // last non-Off 11-byte effect from trigger_preset_tick
static int ds_preset_active[2];               // 1 when ds_preset[s] currently holds a non-Off effect
static uint8_t ds_preset_id_sent[2];          // last preset_id passed to trigger_preset_set
static int ds_preset_lvl_milli[2];            // last level*1000 passed to trigger_preset_set
static uint32_t ds_preset_set_ms[2];          // timestamp (ms) of last trigger_preset_set refresh (500 ms TTL)
static uint32_t ds_pulse_until_ms[2];         // end timestamp (ms) of active IMPACT_PULSE overlay
enum {
    DS_PULSE_NONE = 0,
    DS_PULSE_SHATTER_OFF = 1,   // Bow / shield break shatter kick -> force OFF
    DS_PULSE_SHIELD_BLOCK = 2,  // ZL shield block kick -> restore HEAVY_LOAD directly
    DS_PULSE_BOW_FIRE = 3,      // ZR bow release kick -> force OFF for recovery, then restore TENSION
    DS_PULSE_FUSE_ATTACH = 4,   // Fuse attach confirm snap -> force OFF (or bow TENSION on arrow fuse)
};
static uint8_t ds_pulse_kind[2];              // active transient pulse type (DS_PULSE_*)
enum {
    VCM_BURST_NONE = 0,
    VCM_BURST_SHATTER = 1,
    VCM_BURST_BOW_SHOT = 2,
    VCM_BURST_SHIELD_IMPACT = 3,
    VCM_BURST_FUSE_ATTACH = 4,
};
static uint8_t pad_trig_down[2];              // hysteresis state of physical [0] L2, [1] R2 triggers
static uint32_t ds_parry_pulse_cd_ms;         // cooldown (ms) between parry rumble impact pulses
static uint32_t ds_zl_tri_mute_until_ms;      // mutes ZL reactive trigger vibration during shield draw/hold/sheathe
static uint32_t ds_zr_tri_mute_until_ms;      // mutes ZR reactive trigger vibration during bow draw & release snap
static uint32_t ds_bow_fire_cd_ms;            // deduplicates single VCM shot pulse across release + arrow spawn
static uint32_t ds_bow_recover_until_ms;      // post-shot recovery / arrow-nocking cooldown before next TENSION
static int ds_zl_guard_latched;               // 1 while pre-engaged constant HEAVY_LOAD is active for ZL shield guard
static float ds_zl_guard_lvl;                 // constant HEAVY_LOAD level latched for current shield & intensity
static int32_t ds_zl_guard_hp_max = -1;       // shield_hp_max used for ds_zl_guard_lvl
static float ds_zl_guard_scale;               // rh_ds_trig_scale used for ds_zl_guard_lvl
static uint32_t ds_zl_impact_hold_until_ms;   // holds B_ZL & HEAVY_LOAD steady across shield block impact bounce
static int ds_bow_active;                     // 1 while pre-engaged constant TENSION is active for ZR bow draw
static float ds_bow_lvl;                      // constant TENSION level latched for current intensity
static float ds_bow_scale;                    // rh_ds_trig_scale used for ds_bow_lvl
static int ds_fuse_aim_active;                // 1 while Fuse targeting TWO_STAGE detent is active
static uint32_t ds_fuse_attach_cd_ms;         // cooldown (ms) between Fuse attach confirmation snaps
static int ds_was_nonplay;                    // previous dualsense_in_nonplay state
static float game_hd_sample[2][4] = {{0.0f, 160.0f, 0.0f, 320.0f}, {0.0f, 160.0f, 0.0f, 320.0f}};
static uint64_t vcm_burst_start_ns;           // timestamp of active VCM burst
static int vcm_burst_kind;                    // VCM_BURST_*
static int vcm_burst_side = -1;               // 0 left/shield emphasis, 1 right/bow emphasis, -1 equal
static int vcm_burst_arrows = 1;              // arrow count (1, 2, 3+) for VCM_BURST_BOW_SHOT
static int vcm_burst_heavy;                   // 1 = heavy object (boulder/device/weapon), 0 = light material for FUSE_ATTACH
static uint8_t ds_bt_effect[2][DS_EFFECT_BYTES];     // latest 11-byte effect per side for Bluetooth report 0x36
static int ds_bt_effect_set[2];               // 1 when ds_bt_effect[s] has been populated for report 0x36
static int ds_bt_trigger_dirty;               // 1 when a trigger change needs to go out in the next BT 0x36 packet
static int ds_triggers_touched;               // 1 if we ever sent a DualSense trigger block on this connection
static SDL_hid_device *ds_hid;                // under lock: second HID handle on BT DualSense for reports 0x36 / 0x32
static RenHdcEngine *renhdrum_engine;         // under lock: Switch 1 Pro / Joy-Con HD rumble engine
static int switch_is_bt;                      // 1 if Switch 1 controller is over Bluetooth
static uint8_t switch_last_pkt[10];           // last non-silent 0x10 packet for 40 ms USB resend on stock SDL3
static int switch_has_pkt;                    // 1 when switch_last_pkt is non-silent
static uint64_t switch_last_send_ns;          // timestamp of last 0x10 USB send
static RenHdcPro2 *pro2_engine;               // under lock: Switch 2 Pro Controller (057E:2069) USB HD Rumble 2 engine
static uint64_t pro2_last_push_ns;            // timestamp of last non-zero push to pro2_engine (2 s trail window)
static int pro2_fails;                        // consecutive SDL_SendJoystickEffect failures on Switch 2 Pro
static RenHdcXboxRumble *xbox_rumble;         // under lock: Xbox One / Series X|S 4-motor rumble converter
static RenHdcDualSenseDsp *steam_dsp;         // under dsp_lock (and lock on create/destroy): Steam Controller (2026) grips
static SDL_hid_device *steam_hid;             // under lock: second HID handle for 0x86 / 0x88 grip stream
static uint8_t steam_format;                  // RENHDRUM_VALVE_GRIP_FORMAT_MULAW_{8K,4K}
static uint64_t steam_period_ns;              // RENHDRUM_VALVE_GRIP_PERIOD_NS_{8K,4K}
static uint64_t steam_next_ns;                // next scheduled report 0x88 timestamp
static uint64_t steam_last_active_ns;         // timestamp of last report 0x88 with non-zero signal
static int steam_fails;                       // consecutive SDL_hid_write failures on steam_hid
static int steam_stalled;                     // 1 if the previous grip write stalled or failed
static int haptics_thread;                    // 0 not started, 1 running
static volatile int32_t haptics_work;         // 1 while haptics_main has active streaming, triggers, or retries to run
static int hd_active_side[2];                 // 1 while non-zero HD rumble is playing on [0] left / [1] right
static uint64_t hd_last_push_ns[2];           // timestamp of last non-zero HD rumble push on [0] left / [1] right
static volatile int32_t hd_pad_kind;          // HD_PAD_* of the open gamepad (any thread)
static unsigned rh_cfg_seen = ~0u;
static int rh_hd_on = 1, rh_bt_level = 3, rh_hd_crisp = 1, rh_hd_bt_crisp = 1;
static int rh_ds_on = 1, rh_ds_hd_haptics = 1, rh_ds_vol = 100, rh_ds_crisp = 1, rh_ds_bt_crisp = 0;
static int rh_ds_trig_lvl = DS_TRIG_MEDIUM, rh_ds_trig_vib = 1;
static float rh_ds_trig_scale = 0.75f;
static int rh_xbox_on = 1, rh_xbox_trig = 1;
static int rh_steam_on = 1, rh_steam_vol = 100, rh_steam_crisp = 1;

static void dualsense_bt_tick(uint64_t now_ns);
static void dsp_push_target(RenHdcDualSenseDsp *dsp, int side, float left_al, float left_fl, float left_ah,
                            float left_fh, float right_al, float right_fl, float right_ah, float right_fh);
static void renhdrum_close_pad(SDL_Gamepad *closing_pad);
static void renhdrum_open_pad(SDL_Gamepad *opened_pad);
static void renhdrum_sync_cfg(void);

static void haptics_push_samples_locked(uint64_t now_ns, int side, const float l[4], const float r[4]) {
    if (dualsense_dsp) {
        dsp_push_target(dualsense_dsp, side, l[0], l[1], l[2], l[3], r[0], r[1], r[2], r[3]);
    } else if (pro2_engine && rh.pro2_push_half_sample) {
        int64_t now_us = (int64_t)(now_ns / 1000u);
        if (side != 1) rh.pro2_push_half_sample(pro2_engine, now_us, false, l[0], l[1], l[2], l[3]);
        if (side != 0) rh.pro2_push_half_sample(pro2_engine, now_us, true, r[0], r[1], r[2], r[3]);
    } else if (steam_dsp && steam_hid) {
        dsp_push_target(steam_dsp, side, l[0], l[1], l[2], l[3], r[0], r[1], r[2], r[3]);
    } else if (renhdrum_engine) {
        int64_t now_us = (int64_t)(now_ns / 1000u);
        if (side == 0 && rh.engine_push_half_sample)
            rh.engine_push_half_sample(renhdrum_engine, now_us, false, l[0], l[1], l[2], l[3]);
        else if (side == 1 && rh.engine_push_half_sample)
            rh.engine_push_half_sample(renhdrum_engine, now_us, true, r[0], r[1], r[2], r[3]);
        else
            rh.engine_push_sample(renhdrum_engine, now_us, l[0], l[1], l[2], l[3], r[0], r[1], r[2], r[3]);
    } else if (xbox_rumble && rh.xbox_rumble_push_half_sample) {
        int64_t now_us = (int64_t)(now_ns / 1000u);
        if (side != 1) rh.xbox_rumble_push_half_sample(xbox_rumble, now_us, false, l[0], l[1], l[2], l[3]);
        if (side != 0) rh.xbox_rumble_push_half_sample(xbox_rumble, now_us, true, r[0], r[1], r[2], r[3]);
    }
}

static void haptics_step_burst_locked(uint64_t now_ns) {
    if (!vcm_burst_kind) return;
    static const float neutral[4] = {0.0f, 160.0f, 0.0f, 320.0f};
    float elapsed_ms = (float)(now_ns - vcm_burst_start_ns) / 1e6f;

    if (vcm_burst_kind == VCM_BURST_BOW_SHOT) {
        int mult = vcm_burst_arrows >= 3 ? 3 : vcm_burst_arrows == 2 ? 2 : 1;
        float active_ms = mult == 3 ? 85.0f : mult == 2 ? 68.0f : 55.0f;
        // Silent guard tail absorbs staggered game rumble packets so multishot bows (3x/5x) emit 1 single crisp pulse.
        float total_ms = mult == 3 ? 140.0f : mult == 2 ? 110.0f : 90.0f;
        if (elapsed_ms >= total_ms) {
            vcm_burst_kind = VCM_BURST_NONE;
            hd_active_side[0] = hd_active_side[1] = 0;
            memcpy(game_hd_sample[0], neutral, sizeof neutral);
            memcpy(game_hd_sample[1], neutral, sizeof neutral);
            haptics_push_samples_locked(now_ns, -1, neutral, neutral);
            return;
        }
        float out[2][4];
        if (elapsed_ms >= active_ms) {
            memcpy(out[0], neutral, sizeof neutral);
            memcpy(out[1], neutral, sizeof neutral);
        } else {
            float b_al, b_fl, b_ah, b_fh;
            if (mult == 1) {
                // 1x arrow: sharp, light bowstring snap
                if (elapsed_ms < 18.0f) {
                    b_al = 0.28f; b_fl = 175.0f;
                    b_ah = 0.72f; b_fh = 340.0f;
                } else {
                    float u = (elapsed_ms - 18.0f) / (active_ms - 18.0f);
                    b_al = 0.22f * (1.0f - u); b_fl = 160.0f - 20.0f * u;
                    b_ah = 0.36f * (1.0f - u); b_fh = 290.0f;
                }
            } else if (mult == 2) {
                // 2x Duplex Bow: medium snap with firmer body
                if (elapsed_ms < 21.0f) {
                    b_al = 0.56f; b_fl = 148.0f;
                    b_ah = 0.82f; b_fh = 320.0f;
                } else {
                    float u = (elapsed_ms - 21.0f) / (active_ms - 21.0f);
                    b_al = 0.48f * (1.0f - u); b_fl = 136.0f - 22.0f * u;
                    b_ah = 0.38f * (1.0f - u); b_fh = 265.0f;
                }
            } else {
                // 3x/5x multishot bow: deeper, heavier simultaneous thump
                if (elapsed_ms < 24.0f) {
                    b_al = 0.90f; b_fl = 122.0f;
                    b_ah = 0.92f; b_fh = 300.0f;
                } else {
                    float u = (elapsed_ms - 24.0f) / (active_ms - 24.0f);
                    b_al = 0.84f * (1.0f - 0.85f * u); b_fl = 116.0f - 24.0f * u;
                    b_ah = 0.34f * (1.0f - u); b_fh = 240.0f;
                }
            }
            float w[2] = {vcm_burst_side == 1 ? 0.72f : 1.00f, vcm_burst_side == 0 ? 0.72f : 1.00f};
            for (int s = 0; s < 2; s++) {
                out[s][0] = b_al * w[s]; out[s][1] = b_fl;
                out[s][2] = b_ah * w[s]; out[s][3] = b_fh;
            }
        }
        haptics_push_samples_locked(now_ns, -1, out[0], out[1]);
        if (dualsense_dsp && ds_is_bt && (!ds_bt_last_active_ns || now_ns - ds_bt_last_active_ns >= 2000000000ull)) {
            ds_bt_next_ns = now_ns;
            dualsense_bt_tick(now_ns);
        }
        return;
    }

    if (vcm_burst_kind == VCM_BURST_SHIELD_IMPACT) {
        if (elapsed_ms >= 55.0f) {
            vcm_burst_kind = VCM_BURST_NONE;
            const float *l = hd_active_side[0] ? game_hd_sample[0] : neutral;
            const float *r = hd_active_side[1] ? game_hd_sample[1] : neutral;
            haptics_push_samples_locked(now_ns, -1, l, r);
            return;
        }
        float b_al, b_fl, b_ah, b_fh;
        if (elapsed_ms < 18.0f) {
            b_al = 0.78f; b_fl = 135.0f;
            b_ah = 0.65f; b_fh = 280.0f;
        } else {
            float u = (elapsed_ms - 18.0f) / 37.0f;
            b_al = 0.60f * (1.0f - u); b_fl = 112.0f;
            b_ah = 0.25f * (1.0f - u); b_fh = 220.0f;
        }
        float w[2] = {vcm_burst_side == 1 ? 0.75f : 1.00f, vcm_burst_side == 0 ? 0.75f : 1.00f};
        float out[2][4];
        for (int s = 0; s < 2; s++) {
            float al = b_al * w[s], ah = b_ah * w[s];
            const float *g = game_hd_sample[s];
            if (hd_active_side[s] && g[0] > al) { out[s][0] = g[0]; out[s][1] = g[1]; }
            else { out[s][0] = al; out[s][1] = b_fl; }
            if (hd_active_side[s] && g[2] > ah) { out[s][2] = g[2]; out[s][3] = g[3]; }
            else { out[s][2] = ah; out[s][3] = b_fh; }
        }
        haptics_push_samples_locked(now_ns, -1, out[0], out[1]);
        if (dualsense_dsp && ds_is_bt && (!ds_bt_last_active_ns || now_ns - ds_bt_last_active_ns >= 2000000000ull)) {
            ds_bt_next_ns = now_ns;
            dualsense_bt_tick(now_ns);
        }
        return;
    }

    if (vcm_burst_kind == VCM_BURST_FUSE_ATTACH) {
        float total_ms = vcm_burst_heavy ? 125.0f : 80.0f;
        if (elapsed_ms >= total_ms) {
            vcm_burst_kind = VCM_BURST_NONE;
            const float *l = hd_active_side[0] ? game_hd_sample[0] : neutral;
            const float *r = hd_active_side[1] ? game_hd_sample[1] : neutral;
            haptics_push_samples_locked(now_ns, -1, l, r);
            return;
        }
        float b_al, b_fl, b_ah, b_fh;
        if (vcm_burst_heavy) {
            // Heavy Zonai Fuse lock-in (boulder, Zonai device, weapon, crate): deep resonant low-end thump.
            if (elapsed_ms < 28.0f) {
                b_al = 0.92f; b_fl = 92.0f;
                b_ah = 0.76f; b_fh = 310.0f;
            } else {
                float u = (elapsed_ms - 28.0f) / 97.0f;
                b_al = 0.85f * (1.0f - 0.88f * u); b_fl = 88.0f - 22.0f * u;
                b_ah = 0.34f * (1.0f - u); b_fh = 265.0f - 50.0f * u;
            }
        } else {
            // Light Zonai Fuse lock-in (fruit, monster part, material): crisp chime/snap with moderate body.
            if (elapsed_ms < 20.0f) {
                b_al = 0.38f; b_fl = 155.0f;
                b_ah = 0.70f; b_fh = 345.0f;
            } else {
                float u = (elapsed_ms - 20.0f) / 60.0f;
                b_al = 0.30f * (1.0f - u); b_fl = 145.0f - 20.0f * u;
                b_ah = 0.36f * (1.0f - u); b_fh = 310.0f - 50.0f * u;
            }
        }
        float w[2] = {vcm_burst_side == 1 ? 0.75f : 1.00f, vcm_burst_side == 0 ? 0.75f : 1.00f};
        float out[2][4];
        for (int s = 0; s < 2; s++) {
            float al = b_al * w[s], ah = b_ah * w[s];
            const float *g = game_hd_sample[s];
            if (hd_active_side[s] && g[0] > al) { out[s][0] = g[0]; out[s][1] = g[1]; }
            else { out[s][0] = al; out[s][1] = b_fl; }
            if (hd_active_side[s] && g[2] > ah) { out[s][2] = g[2]; out[s][3] = g[3]; }
            else { out[s][2] = ah; out[s][3] = b_fh; }
        }
        haptics_push_samples_locked(now_ns, -1, out[0], out[1]);
        if (dualsense_dsp && ds_is_bt && (!ds_bt_last_active_ns || now_ns - ds_bt_last_active_ns >= 2000000000ull)) {
            ds_bt_next_ns = now_ns;
            dualsense_bt_tick(now_ns);
        }
        return;
    }

    if (elapsed_ms >= 115.0f) {
        vcm_burst_kind = VCM_BURST_NONE;
        const float *l = hd_active_side[0] ? game_hd_sample[0] : neutral;
        const float *r = hd_active_side[1] ? game_hd_sample[1] : neutral;
        haptics_push_samples_locked(now_ns, -1, l, r);
        return;
    }
    float b_al, b_fl, b_ah, b_fh;
    if (elapsed_ms < 32.0f) {
        b_al = 0.72f; b_fl = 190.0f;
        b_ah = 1.00f; b_fh = 380.0f;
    } else {
        float u = (elapsed_ms - 32.0f) / 83.0f;
        if (u > 1.0f) u = 1.0f;
        b_al = 0.96f * (1.0f - 0.65f * u);
        b_fl = 104.0f - 24.0f * u;
        b_ah = 0.24f * (1.0f - u);
        b_fh = 210.0f;
    }
    float w[2] = {vcm_burst_side == 1 ? 0.80f : 1.00f, vcm_burst_side == 0 ? 0.80f : 1.00f};
    float out[2][4];
    for (int s = 0; s < 2; s++) {
        float al = b_al * w[s], ah = b_ah * w[s];
        const float *g = game_hd_sample[s];
        if (hd_active_side[s] && g[0] > al) { out[s][0] = g[0]; out[s][1] = g[1]; }
        else { out[s][0] = al; out[s][1] = b_fl; }
        if (hd_active_side[s] && g[2] > ah) { out[s][2] = g[2]; out[s][3] = g[3]; }
        else { out[s][2] = ah; out[s][3] = b_fh; }
    }
    haptics_push_samples_locked(now_ns, -1, out[0], out[1]);
    if (dualsense_dsp && ds_is_bt && (!ds_bt_last_active_ns || now_ns - ds_bt_last_active_ns >= 2000000000ull)) {
        ds_bt_next_ns = now_ns;
        dualsense_bt_tick(now_ns);
    }
}

static void haptics_start_shatter_burst_locked(int emphasis_side, uint64_t now_ns) {
    vcm_burst_kind = VCM_BURST_SHATTER;
    vcm_burst_side = emphasis_side;
    vcm_burst_start_ns = now_ns;
    plat_xchg32(&haptics_work, 1);
    if (dualsense_dsp || pro2_engine || (steam_dsp && steam_hid) || renhdrum_engine || xbox_rumble) {
        haptics_step_burst_locked(now_ns);
    } else if (pad) {
        input_rumble(58000, 65535, 110);
    }
}

static void haptics_start_shield_impact_locked(int emphasis_side, uint64_t now_ns) {
    if (vcm_burst_kind == VCM_BURST_SHATTER || vcm_burst_kind == VCM_BURST_BOW_SHOT) return;
    vcm_burst_kind = VCM_BURST_SHIELD_IMPACT;
    vcm_burst_side = emphasis_side;
    vcm_burst_start_ns = now_ns;
    plat_xchg32(&haptics_work, 1);
    if (dualsense_dsp || pro2_engine || (steam_dsp && steam_hid) || renhdrum_engine || xbox_rumble) {
        haptics_step_burst_locked(now_ns);
    } else if (pad) {
        input_rumble(44000, 32000, 55);
    }
}

static void haptics_start_bow_shot_locked(int arrows, int emphasis_side, uint64_t now_ns) {
    if (vcm_burst_kind == VCM_BURST_SHATTER) return;
    vcm_burst_kind = VCM_BURST_BOW_SHOT;
    vcm_burst_arrows = arrows >= 3 ? 3 : arrows == 2 ? 2 : 1;
    vcm_burst_side = emphasis_side;
    vcm_burst_start_ns = now_ns;
    plat_xchg32(&haptics_work, 1);
    if (dualsense_dsp || pro2_engine || (steam_dsp && steam_hid) || renhdrum_engine || xbox_rumble) {
        haptics_step_burst_locked(now_ns);
    } else if (pad) {
        uint16_t low = vcm_burst_arrows >= 3 ? 52000 : vcm_burst_arrows == 2 ? 32000 : 16000;
        uint16_t high = vcm_burst_arrows >= 3 ? 56000 : vcm_burst_arrows == 2 ? 44000 : 36000;
        uint32_t dur = vcm_burst_arrows >= 3 ? 75u : 50u;
        input_rumble(low, high, dur);
    }
}

static void haptics_start_fuse_attach_locked(int heavy, int emphasis_side, uint64_t now_ns) {
    if (vcm_burst_kind == VCM_BURST_SHATTER) return;
    vcm_burst_kind = VCM_BURST_FUSE_ATTACH;
    vcm_burst_heavy = heavy != 0;
    vcm_burst_side = emphasis_side;
    vcm_burst_start_ns = now_ns;
    plat_xchg32(&haptics_work, 1);
    if (dualsense_dsp || pro2_engine || (steam_dsp && steam_hid) || renhdrum_engine || xbox_rumble) {
        haptics_step_burst_locked(now_ns);
    } else if (pad) {
        input_rumble(vcm_burst_heavy ? 54000 : 22000, vcm_burst_heavy ? 38000 : 42000,
                     vcm_burst_heavy ? 115u : 75u);
    }
}

static char *last_path_sep(char *s) {
    char *f = strrchr(s, '/'), *b = strrchr(s, '\\');
    return !f ? b : !b ? f : (f > b ? f : b);
}

static int renhdrum_load(void) {
    int s = (int)plat_cas32(&rh_state, 0, 0);
    if (s) return s == 1;
    plat_mutex_lock(&rh_lock);
    s = (int)plat_cas32(&rh_state, 0, 0);
    if (s) {
        plat_mutex_unlock(&rh_lock);
        return s == 1;
    }
#ifdef _WIN32
    const char *const libname = "renhdrum.dll";
#else
    const char *const libname = "librenhdrum.so";
#endif
    char exe_path[PLAT_PATH_MAX];
    if (!plat_exe_path(exe_path, sizeof exe_path)) {
        plat_xchg32(&rh_state, -1);
        plat_mutex_unlock(&rh_lock);
        return 0;
    }
    char *slash = last_path_sep(exe_path);
    if (!slash) {
        plat_xchg32(&rh_state, -1);
        plat_mutex_unlock(&rh_lock);
        return 0;
    }
    *slash = '\0';
    char candidate[PLAT_PATH_MAX + 64];
    if (snprintf(candidate, sizeof candidate, "%s/%s", exe_path, libname) >= (int)sizeof candidate ||
        !plat_file_exists(candidate)) {
        plat_xchg32(&rh_state, -1);
        plat_mutex_unlock(&rh_lock);
        return 0;
    }
    void *mod = plat_lib_open(candidate);
    if (!mod) {
        char err[128];
        plat_lib_error(err, sizeof err);
        plat_xchg32(&rh_state, -1);
        plat_mutex_unlock(&rh_lock);
        rt_log("input: cannot load %s (%s), falling back to standard SDL rumble", libname, err);
        return 0;
    }
#define RH_SYM(name) (pfn_renhdrum_##name)plat_lib_sym(mod, "renhdrum_" #name)
    rh.version = RH_SYM(version);
    rh.settings_default = RH_SYM(settings_default);
    rh.settings_resolve_pure = RH_SYM(settings_resolve_pure);
    rh.engine_create = RH_SYM(engine_create);
    rh.engine_destroy = RH_SYM(engine_destroy);
    rh.engine_apply_settings = RH_SYM(engine_apply_settings);
    rh.engine_push_sample = RH_SYM(engine_push_sample);
    rh.engine_push_half_sample = RH_SYM(engine_push_half_sample);
    rh.engine_tick = RH_SYM(engine_tick);
    rh.pro2_create = RH_SYM(pro2_create);
    rh.pro2_destroy = RH_SYM(pro2_destroy);
    rh.pro2_push_half_sample = RH_SYM(pro2_push_half_sample);
    rh.pro2_build_report = RH_SYM(pro2_build_report);
    rh.pro2_silent_report = RH_SYM(pro2_silent_report);
    rh.dualsense_dsp_create = RH_SYM(dualsense_dsp_create);
    rh.dualsense_dsp_destroy = RH_SYM(dualsense_dsp_destroy);
    rh.dualsense_dsp_set_target = RH_SYM(dualsense_dsp_set_target);
    rh.dualsense_dsp_set_half_target = RH_SYM(dualsense_dsp_set_half_target);
    rh.dualsense_dsp_set_speaker = RH_SYM(dualsense_dsp_set_speaker);
    rh.dualsense_dsp_fill_f32 = RH_SYM(dualsense_dsp_fill_f32);
    rh.dualsense_dsp_build_bt_report = RH_SYM(dualsense_dsp_build_bt_report);
    rh.dualsense_dsp_build_bt36_report = RH_SYM(dualsense_dsp_build_bt36_report);
    rh.hd_haptics_speaker_block = RH_SYM(hd_haptics_speaker_block);
    rh.hd_haptics_trigger_block = RH_SYM(hd_haptics_trigger_block);
    rh.tri_trigger_create = RH_SYM(tri_trigger_create);
    rh.tri_trigger_destroy = RH_SYM(tri_trigger_destroy);
    rh.tri_trigger_update = RH_SYM(tri_trigger_update);
    rh.tri_trigger_note_action = RH_SYM(tri_trigger_note_action);
    rh.trigger_preset_create = RH_SYM(trigger_preset_create);
    rh.trigger_preset_destroy = RH_SYM(trigger_preset_destroy);
    rh.trigger_preset_set = RH_SYM(trigger_preset_set);
    rh.trigger_preset_tick = RH_SYM(trigger_preset_tick);
    rh.xbox_rumble_create = RH_SYM(xbox_rumble_create);
    rh.xbox_rumble_destroy = RH_SYM(xbox_rumble_destroy);
    rh.xbox_rumble_push_half_sample = RH_SYM(xbox_rumble_push_half_sample);
    rh.xbox_rumble_tick = RH_SYM(xbox_rumble_tick);
    rh.xbox_rumble_resend = RH_SYM(xbox_rumble_resend);
    rh.set_nx2_mode = RH_SYM(set_nx2_mode);
    rh.valve_grip_dsp_create = RH_SYM(valve_grip_dsp_create);
    rh.valve_grip_dsp_create_ex = RH_SYM(valve_grip_dsp_create_ex);
    rh.valve_grip_build_report = RH_SYM(valve_grip_build_report);
    rh.valve_grip_mode_tick = RH_SYM(valve_grip_mode_tick);
    rh.valve_grip_mode_off = RH_SYM(valve_grip_mode_off);
    rh.device_classify = RH_SYM(device_classify);
    rh.claim_status_text = RH_SYM(claim_status_text);
#undef RH_SYM

    if (!rh.version || !rh.engine_create || !rh.engine_destroy || !rh.engine_apply_settings ||
        !rh.engine_push_sample || !rh.engine_tick || !rh.dualsense_dsp_create || !rh.dualsense_dsp_destroy ||
        !rh.dualsense_dsp_set_target || !rh.dualsense_dsp_fill_f32 || !rh.dualsense_dsp_build_bt_report) {
        memset(&rh, 0, sizeof rh);
        plat_xchg32(&rh_state, -1);
        plat_mutex_unlock(&rh_lock);
        rt_log("input: %s is missing required exports, falling back to standard SDL rumble", libname);
        return 0;
    }
    uint32_t ver = rh.version();
    if (!RENHDRUM_ABI_COMPATIBLE(ver)) {
        memset(&rh, 0, sizeof rh);
        plat_xchg32(&rh_state, -1);
        plat_mutex_unlock(&rh_lock);
        rt_log("input: %s ABI v%u.%u.%u is incompatible with expected v%u.%u.%u+, falling back to standard SDL rumble",
               libname, ver >> 16 & 0xff, ver >> 8 & 0xff, ver & 0xff,
               RENHDRUM_VERSION >> 16 & 0xff, RENHDRUM_VERSION >> 8 & 0xff, RENHDRUM_VERSION & 0xff);
        return 0;
    }
    if (rh.set_nx2_mode) rh.set_nx2_mode(0);   // Switch 1 title
    plat_xchg32(&rh_state, 1);
    plat_mutex_unlock(&rh_lock);
    rt_log("input: loaded %s (ABI v%u.%u.%u)", libname, ver >> 16 & 0xff, ver >> 8 & 0xff, ver & 0xff);
    return 1;
}

int input_renhdrum_available(void) {
    return renhdrum_load();
}

static void renhdrum_read_cfg(void) {
    rh_cfg_seen = cfg_version();
    rh_hd_on = cfg_bool("TOTK_HD_RUMBLE") != 0;
    const char *spd = cfg_value("TOTK_HD_RUMBLE_BT_SPEED");
    rh_bt_level = !strcasecmp(spd, "stable") ? 1 : !strcasecmp(spd, "balanced") ? 2 : !strcasecmp(spd, "compatible") ? 4 : 3;
    rh_hd_crisp = cfg_bool("TOTK_HD_RUMBLE_CRISP") != 0;
    rh_hd_bt_crisp = cfg_bool("TOTK_HD_RUMBLE_BT_CRISP") != 0;
    const char *ds = cfg_value("TOTK_DUALSENSE_HAPTICS");
    if (!strcasecmp(ds, "0") || !strcasecmp(ds, "off") || !strcasecmp(ds, "false")) {
        rh_ds_on = 0;
        rh_ds_hd_haptics = 0;
    } else if (!strcasecmp(ds, "standard") || !strcasecmp(ds, "haptics")) {
        rh_ds_on = 1;
        rh_ds_hd_haptics = 0;
    } else {
        rh_ds_on = 1;
        rh_ds_hd_haptics = 1;
    }
    int vol = cfg_int("TOTK_DUALSENSE_VOLUME");
    rh_ds_vol = vol < 10 ? 10 : vol > 100 ? 100 : vol;
    rh_ds_crisp = cfg_bool("TOTK_DUALSENSE_CRISP") != 0;
    rh_ds_bt_crisp = cfg_bool("TOTK_DUALSENSE_BT_CRISP") != 0;
    const char *dt = cfg_value("TOTK_DUALSENSE_TRIGGERS");
    if (!strcasecmp(dt, "0") || !strcasecmp(dt, "off") || !strcasecmp(dt, "false")) {
        rh_ds_trig_lvl = DS_TRIG_OFF;
        rh_ds_trig_scale = 0.0f;
    } else if (!strcasecmp(dt, "low") || !strcmp(dt, "1") || !strcmp(dt, "2") || !strcmp(dt, "3")) {
        rh_ds_trig_lvl = DS_TRIG_LOW;
        rh_ds_trig_scale = 0.45f;
    } else if (!strcasecmp(dt, "high") || !strcmp(dt, "7") || !strcmp(dt, "8") || !strcasecmp(dt, "true")) {
        rh_ds_trig_lvl = DS_TRIG_HIGH;
        rh_ds_trig_scale = 1.00f;
    } else {
        rh_ds_trig_lvl = DS_TRIG_MEDIUM;
        rh_ds_trig_scale = 0.75f;
    }
    rh_ds_trig_vib = cfg_bool("TOTK_DUALSENSE_TRIGGER_VIBRATION") != 0;
    rh_xbox_on = cfg_bool("TOTK_XBOX_RUMBLE") != 0;
    rh_xbox_trig = cfg_bool("TOTK_XBOX_TRIGGERS") != 0;
    rh_steam_on = cfg_bool("TOTK_STEAM_RUMBLE") != 0;
    int svol = cfg_int("TOTK_STEAM_VOLUME");
    rh_steam_vol = svol < 10 ? 10 : svol > 100 ? 100 : svol;
    rh_steam_crisp = cfg_bool("TOTK_STEAM_CRISP") != 0;
}

static RenHdcSettings renhdrum_make_settings(void) {
    RenHdcSettings s;
    memset(&s, 0, sizeof s);
    if (rh.settings_default) rh.settings_default(&s);
    s.enabled = rh_hd_on != 0;
    s.usb_interval_ms = 15;
    s.bluetooth_level = rh_bt_level;
    s.usb_auto_slow = true;
    s.sync_to_input = false;
    s.click_pulse = false;
    s.sync_bluetooth = false;
    s.usb_no_queue = false;
    s.usb_pause_ms = 0;
    s.envelope_5ms = true;
    s.frequency_in_packet = true;
    s.frequency_both_bands = true;
    s.bt_after_input = false;
    s.crisp_notes = rh_hd_crisp != 0;
    s.bt_crisp_notes = rh_hd_bt_crisp != 0;
    s.bt_fast = false;
    return s;
}

static void dsp_push_target(RenHdcDualSenseDsp *dsp, int side, float left_al, float left_fl, float left_ah,
                            float left_fh, float right_al, float right_fl, float right_ah, float right_fh) {
    plat_mutex_lock(&dsp_lock);
    if (side == 0 && rh.dualsense_dsp_set_half_target)
        rh.dualsense_dsp_set_half_target(dsp, false, left_al, left_fl, left_ah, left_fh);
    else if (side == 1 && rh.dualsense_dsp_set_half_target)
        rh.dualsense_dsp_set_half_target(dsp, true, right_al, right_fl, right_ah, right_fh);
    else
        rh.dualsense_dsp_set_target(dsp, left_al, left_fl, left_ah, left_fh, right_al, right_fl, right_ah, right_fh);
    plat_mutex_unlock(&dsp_lock);
}

static int dualsense_has_trigger_api(void) {
    return rh.hd_haptics_trigger_block != NULL;
}

static unsigned ds_trig_route(int action);

static void dualsense_send_trigger_effect(int is_right, const uint8_t *eff11_or_null, uint64_t now_ns) {
    if (!pad || !pad_ds5 || !rh.hd_haptics_trigger_block) return;
    int bt36 = ds_is_bt && ds_bt_report36 && ds_hid && dualsense_dsp && rh.dualsense_dsp_build_bt36_report;
    if (bt36) {
        int was_on = ds_bt_effect_set[is_right] && ds_bt_effect[is_right][0] != DS_MODE_OFF_BYTE;
        uint8_t prev_mode = ds_bt_effect_set[is_right] ? ds_bt_effect[is_right][0] : DS_MODE_OFF_BYTE;
        if (eff11_or_null) memcpy(ds_bt_effect[is_right], eff11_or_null, DS_EFFECT_BYTES);
        else memcpy(ds_bt_effect[is_right], DS_OFF_EFFECT11, DS_EFFECT_BYTES);
        int is_off = ds_bt_effect[is_right][0] == DS_MODE_OFF_BYTE;
        int mode_changed = ds_bt_effect[is_right][0] != prev_mode;
        unsigned preset_route = ds_trig_route(B_ZL) | ds_trig_route(B_ZR);
        int immediate = (was_on && is_off) || (mode_changed && ((preset_route >> is_right) & 1u));
        ds_bt_effect_set[is_right] = 1;
        ds_bt_trigger_dirty = 1;
        ds_triggers_touched = 1;
        plat_xchg32(&haptics_work, 1);
        if (now_ns && (immediate || now_ns >= ds_bt_next_ns)) {
            if (immediate) ds_bt_next_ns = now_ns;
            dualsense_bt_tick(now_ns);
        }
        return;
    }
    uint8_t blk[RENHDRUM_DS5_EFFECTS_SIZE];
    if (rh.hd_haptics_trigger_block(is_right, eff11_or_null, blk) == RENHDRUM_OK) {
        if (!SDL_SendGamepadEffect(pad, blk, sizeof blk)) {
            rt_log("input: \"%s\" rejected DualSense trigger block (%s)", SDL_GetGamepadName(pad), SDL_GetError());
            pad_ds5 = 0;
            return;
        }
        ds_triggers_touched = 1;
    }
}

static void dualsense_release_triggers(SDL_Gamepad *target_pad) {
    memset(ds_bt_effect_set, 0, sizeof ds_bt_effect_set);
    ds_bt_trigger_dirty = 0;
    if (!ds_triggers_touched || !target_pad || !SDL_GamepadConnected(target_pad) || !rh.hd_haptics_trigger_block) {
        ds_triggers_touched = 0;
        return;
    }
    for (int is_right = 0; is_right <= 1; is_right++) {
        uint8_t blk[RENHDRUM_DS5_EFFECTS_SIZE];
        if (rh.hd_haptics_trigger_block(is_right, NULL, blk) == RENHDRUM_OK)
            SDL_SendGamepadEffect(target_pad, blk, sizeof blk);
    }
    ds_triggers_touched = 0;
}

static void dualsense_sync_triggers(uint64_t now_ns) {
    int want_tri = pad_ds5 && rh_ds_trig_vib && dualsense_has_trigger_api() &&
                   rh.tri_trigger_create && rh.tri_trigger_destroy && rh.tri_trigger_update;
    int want_preset = pad_ds5 && rh_ds_trig_lvl != DS_TRIG_OFF && dualsense_has_trigger_api() &&
                      rh.trigger_preset_create && rh.trigger_preset_destroy &&
                      rh.trigger_preset_set && rh.trigger_preset_tick;
    int need_clear[2] = {0, 0};
    for (int s = 0; s < 2; s++) {
        if (want_tri && !ds_tri[s]) {
            ds_tri[s] = rh.tri_trigger_create();
            ds_tri_valid[s] = 0;
            ds_tri_fresh[s] = 0;
            memcpy(ds_tri_last[s], DS_OFF_EFFECT11, DS_EFFECT_BYTES);
            if (ds_tri[s] && s == 0) rt_log("input: RenHDrum DualSense L2/R2 reactive trigger vibration on");
        } else if (!want_tri && ds_tri[s]) {
            rh.tri_trigger_destroy(ds_tri[s]);
            ds_tri[s] = NULL;
            if (ds_tri_valid[s]) need_clear[s] = 1;
            ds_tri_valid[s] = 0;
            ds_tri_fresh[s] = 0;
            memcpy(ds_tri_last[s], DS_OFF_EFFECT11, DS_EFFECT_BYTES);
        }
        if (want_preset && !ds_preset[s]) {
            ds_preset[s] = rh.trigger_preset_create();
            ds_preset_active[s] = 0;
            ds_preset_id_sent[s] = 0xFF;
            ds_preset_lvl_milli[s] = -1;
            ds_preset_set_ms[s] = 0;
            memcpy(ds_preset_last[s], DS_OFF_EFFECT11, DS_EFFECT_BYTES);
            if (ds_preset[s] && s == 0)
                rt_log("input: RenHDrum DualSense adaptive trigger presets on (intensity %s, %.0f%%)",
                       rh_ds_trig_lvl == DS_TRIG_LOW ? "low" : rh_ds_trig_lvl == DS_TRIG_HIGH ? "high" : "medium",
                       rh_ds_trig_scale * 100.0f);
        } else if (!want_preset && ds_preset[s]) {
            rh.trigger_preset_destroy(ds_preset[s]);
            ds_preset[s] = NULL;
            if (ds_preset_active[s]) need_clear[s] = 1;
            ds_preset_active[s] = 0;
            ds_preset_id_sent[s] = 0;
            ds_preset_lvl_milli[s] = 0;
            ds_preset_set_ms[s] = 0;
            ds_pulse_until_ms[s] = 0;
            ds_pulse_kind[s] = DS_PULSE_NONE;
            memcpy(ds_preset_last[s], DS_OFF_EFFECT11, DS_EFFECT_BYTES);
            ds_bow_active = 0;
            ds_bow_lvl = 0.0f;
            ds_bow_scale = 0.0f;
            ds_bow_fire_cd_ms = 0;
            ds_bow_recover_until_ms = 0;
            ds_zl_guard_latched = 0;
            ds_zl_guard_lvl = 0.0f;
            ds_zl_guard_hp_max = -1;
            ds_zl_guard_scale = 0.0f;
            ds_zl_impact_hold_until_ms = 0;
            ds_parry_pulse_cd_ms = 0;
            ds_zl_tri_mute_until_ms = 0;
            ds_zr_tri_mute_until_ms = 0;
        }
    }
    for (int s = 0; s < 2; s++) {
        if (need_clear[s]) {
            const uint8_t *fallback = ds_tri_valid[s] ? ds_tri_last[s] : ds_preset_active[s] ? ds_preset_last[s] : NULL;
            dualsense_send_trigger_effect(s, fallback, now_ns);
        }
    }
    if (ds_preset[0] || ds_preset[1]) plat_xchg32(&haptics_work, 1);
}

static int pad_layout_get(void);

// Under lock: which physical DualSense triggers the active gamepad binding table puts on Switch button `action`
// (B_ZR / B_ZL): bit 0 = L2 (PAD_ZL), bit 1 = R2 (PAD_ZR), 0 when the action is bound to no trigger (R1/L1, a face
// button, a paddle or nothing), so no adaptive trigger motor acts for it. Follows the remapping rows and bind_ lines
// live (binds_refresh rebuilds input_map under the same lock).
static unsigned ds_trig_route(int action) {
    uint8_t pads[INPUT_PAD_BINDING_MAX];
    int n = input_map_pads_of(&input_map, action, pad_layout_get(), pads, INPUT_PAD_BINDING_MAX);
    unsigned mask = 0;
    for (int i = 0; i < n; i++) {
        if (pads[i] == PAD_ZL) mask |= 1u;
        else if (pads[i] == PAD_ZR) mask |= 2u;
    }
    return mask;
}

static const char *ds_route_name(unsigned m) {
    return m == 3u ? "L2+R2" : m == 2u ? "R2" : m == 1u ? "L2" : "none";
}

static int dualsense_in_nonplay(const InputGameplayState *gs) {
    return menu_is_open() || g_block != 0 || quicksave_busy() || freecam_state() == FREECAM_MOVE ||
           frame_step_world_us() < 0 || menu_cursor_menu() || menu_cursor_map() ||
           menu_cursor_dialogue() || menu_cursor_nonplay() || movie_playing() ||
           !input_camera_playable() || input_camera_context() == INPUT_CAM_DISABLED ||
           (gs && (gs->flags & INPUT_PLAYER_IN_EVENT) != 0);
}

static int can_use_bow_draw_state(const InputGameplayState *gs, int ctx) {
    if (dualsense_in_nonplay(gs)) return 0;
    if (ctx == INPUT_CAM_SCOPE || ctx == INPUT_CAM_ABILITY ||
        ctx == INPUT_CAM_ULTRAHAND_OBJECT || ctx == INPUT_CAM_MENU_WHEEL || menu_cursor_strip())
        return 0;
    uint32_t f = gs->flags;
    if (!(f & INPUT_PLAYER_FOUND)) return 0;
    if (!(f & INPUT_PLAYER_BOW_EQUIPPED) || gs->bow_hp == 0) return 0;
    if (f & (INPUT_PLAYER_NON_BOW_ACTION | INPUT_PLAYER_ABILITY | INPUT_PLAYER_FUSE_AIM | INPUT_PLAYER_IN_EVENT))
        return 0;
    return 1;
}

// Under lock: 1 while Link can draw an equipped bow on DualSense, aligning nn::hid ZR hysteresis (0.70 / 0.55)
// with the constantly pre-engaged TENSION trigger so smooth progressive resistance is present across the draw.
static int bow_zr_threshold_active(void) {
    if (!pad_ds5 || rh_ds_trig_lvl == DS_TRIG_OFF) return 0;
    InputGameplayState gs;
    input_gameplay_state(&gs);
    return can_use_bow_draw_state(&gs, input_camera_context());
}

static int can_use_shield_guard_state(const InputGameplayState *gs, int ctx) {
    if (dualsense_in_nonplay(gs)) return 0;
    if (ctx == INPUT_CAM_VEHICLE || ctx == INPUT_CAM_SCOPE || ctx == INPUT_CAM_ABILITY ||
        ctx == INPUT_CAM_ULTRAHAND_OBJECT || ctx == INPUT_CAM_MENU_WHEEL || menu_cursor_strip())
        return 0;
    uint32_t f = gs->flags;
    if (!(f & INPUT_PLAYER_FOUND)) return 0;
    if (!(f & INPUT_PLAYER_SHIELD_EQUIPPED) || gs->shield_hp == 0) return 0;
    if (f & (INPUT_PLAYER_BOW_HAND | INPUT_PLAYER_BOW_DRAWN |
             INPUT_PLAYER_BOW_USING | INPUT_PLAYER_BOW_CHARGING |
             INPUT_PLAYER_TWO_HAND_WEAPON | INPUT_PLAYER_AIRBORNE |
             INPUT_PLAYER_NON_SHIELD_ACTION | INPUT_PLAYER_AIRBORNE_BOW |
             INPUT_PLAYER_ABILITY | INPUT_PLAYER_FUSE_AIM | INPUT_PLAYER_SHIELD_SURF | INPUT_PLAYER_IN_EVENT))
        return 0;
    return 1;
}

// Under lock: 1 while Link can guard with an equipped shield on DualSense, aligning nn::hid ZL hysteresis (0.45 / 0.15)
// with the constantly pre-engaged HEAVY_LOAD trigger so physical resistance is present before shield guard engages in-game.
static int zl_shield_threshold_active(void) {
    if (!pad_ds5 || rh_ds_trig_lvl == DS_TRIG_OFF) return 0;
    InputGameplayState gs;
    input_gameplay_state(&gs);
    return can_use_shield_guard_state(&gs, input_camera_context());
}

// Cancels any active impact pulse or 200 ms soft-release inside TriggerPreset so OFF takes effect immediately.
static void ds_preset_force_off(RenHdcTriggerPreset *p, uint32_t now_ms) {
    if (!p || !rh.trigger_preset_set) return;
    rh.trigger_preset_set(p, RENHDRUM_TRIG_TENSION, 0.01f, now_ms);
    rh.trigger_preset_set(p, RENHDRUM_TRIG_OFF, 0.0f, now_ms);
}

// Recreates ds_preset[s] so RenHDrum's 80 ms IMPACT_COOLDOWN_MS never blocks a weapon/shield shatter kick.
static void ds_preset_start_shatter_pulse(int s, float level, uint32_t now_ms) {
    if (s < 0 || s > 1 || !ds_preset[s] || !rh.trigger_preset_set) return;
    if (rh.trigger_preset_create && rh.trigger_preset_destroy) {
        RenHdcTriggerPreset *fresh = rh.trigger_preset_create();
        if (fresh) {
            rh.trigger_preset_destroy(ds_preset[s]);
            ds_preset[s] = fresh;
        } else {
            ds_preset_force_off(ds_preset[s], now_ms);
        }
    } else {
        ds_preset_force_off(ds_preset[s], now_ms);
    }
    rh.trigger_preset_set(ds_preset[s], RENHDRUM_TRIG_IMPACT_PULSE, level, now_ms);
    ds_preset_id_sent[s] = RENHDRUM_TRIG_OFF;
    ds_preset_lvl_milli[s] = 0;
    ds_preset_set_ms[s] = now_ms;
    ds_pulse_until_ms[s] = now_ms + 100u;
    ds_pulse_kind[s] = DS_PULSE_SHATTER_OFF;
}

static void dualsense_feed_presets(uint32_t now_ms, uint64_t now_ns, const uint8_t depth[2], const float raw_unit[2],
                                   const InputGameplayState *gs, uint32_t gev, int nonplay, int entered_nonplay) {
    (void)depth;
    if (!ds_preset[0] && !ds_preset[1]) return;
    // ZR-bound actions (bow, Ultrahand hold) and ZL-bound actions (shield, lock-on) go to whichever physical
    // triggers are bound to them; a trigger bound to both follows ZR.
    unsigned zr_route = ds_trig_route(B_ZR), zl_route = ds_trig_route(B_ZL) & ~ds_trig_route(B_ZR);
    static unsigned logged_routes = ~0u;
    if ((zr_route | zl_route << 4) != logged_routes) {
        logged_routes = zr_route | zl_route << 4;
        rt_log("input: DualSense adaptive triggers follow the bindings: ZR -> %s, ZL -> %s", ds_route_name(zr_route),
               ds_route_name(zl_route));
    }
    float zr_travel = 0.0f, zl_travel = 0.0f;
    for (int s = 0; s < 2; s++) {
        if ((zr_route >> s & 1u) && raw_unit[s] > zr_travel) zr_travel = raw_unit[s];
        if ((zl_route >> s & 1u) && raw_unit[s] > zl_travel) zl_travel = raw_unit[s];
    }

    uint8_t want_id[2] = {RENHDRUM_TRIG_OFF, RENHDRUM_TRIG_OFF};
    float want_lvl[2] = {0.0f, 0.0f};
    if (nonplay || rh_ds_trig_lvl == DS_TRIG_OFF) {
        ds_bow_active = 0;
        ds_bow_lvl = 0.0f;
        ds_bow_scale = 0.0f;
        ds_bow_recover_until_ms = 0;
        ds_fuse_aim_active = 0;
        ds_zl_guard_latched = 0;
        ds_zl_guard_lvl = 0.0f;
        ds_zl_guard_hp_max = -1;
        ds_zl_guard_scale = 0.0f;
        ds_zl_impact_hold_until_ms = 0;
        ds_pulse_until_ms[0] = ds_pulse_until_ms[1] = 0;
        ds_pulse_kind[0] = ds_pulse_kind[1] = DS_PULSE_NONE;
        if (entered_nonplay) {
            for (int s = 0; s < 2; s++) ds_preset_id_sent[s] = 0xFF;
        }
    } else {
        float scale = rh_ds_trig_scale;
        float full_lvl = 1.00f * scale;
        uint32_t pstate = gs->flags;
        int ctx = input_camera_context();
        uint64_t buttons = input_buttons_last();
        uint8_t zr_id = RENHDRUM_TRIG_OFF, zl_id = RENHDRUM_TRIG_OFF;
        float zr_lvl = 0.0f, zl_lvl = 0.0f;

        int zl_kick_expired = 0;
        for (int s = 0; s < 2; s++) {
            if (ds_pulse_until_ms[s] && (int32_t)(ds_pulse_until_ms[s] - now_ms) <= 0) {
                uint8_t kind = ds_pulse_kind[s];
                ds_pulse_until_ms[s] = 0;
                ds_pulse_kind[s] = DS_PULSE_NONE;
                ds_preset_id_sent[s] = 0xFF;
                if (kind == DS_PULSE_SHATTER_OFF) {
                    ds_preset_force_off(ds_preset[s], now_ms);
                } else if (kind == DS_PULSE_BOW_FIRE) {
                    static int logged_bow_kick_end;
                    ds_preset_force_off(ds_preset[s], now_ms);
                    if (logged_bow_kick_end < 20) {
                        int32_t rec_rem = ds_bow_recover_until_ms ? (int32_t)(ds_bow_recover_until_ms - now_ms) : 0;
                        if (rec_rem < 0) rec_rem = 0;
                        logged_bow_kick_end++;
                        rt_log("input: DualSense ZR bow fire kick finished -> OFF (recovery remaining %dms)", rec_rem);
                    }
                } else if (kind == DS_PULSE_SHIELD_BLOCK) {
                    if (ds_preset[s]) rh.trigger_preset_set(ds_preset[s], RENHDRUM_TRIG_OFF, 0.0f, now_ms);
                    zl_kick_expired = 1;
                } else if (kind == DS_PULSE_FUSE_ATTACH) {
                    static int logged_fuse_kick_end;
                    ds_preset_force_off(ds_preset[s], now_ms);
                    if (logged_fuse_kick_end < 20) {
                        logged_fuse_kick_end++;
                        rt_log("input: DualSense Fuse attach IMPACT_PULSE finished -> OFF");
                    }
                } else if (ds_preset[s]) {
                    rh.trigger_preset_set(ds_preset[s], RENHDRUM_TRIG_OFF, 0.0f, now_ms);
                }
            }
        }

        // Parry rumble spike check in case parry landed with no shield HP drop (perfect timing preserves durability).
        if ((pstate & INPUT_PLAYER_SHIELD_PARRY) &&
            (ds_tri_sample[0][0] >= 0.45f || ds_tri_sample[0][2] >= 0.45f ||
             ds_tri_sample[1][0] >= 0.45f || ds_tri_sample[1][2] >= 0.45f) &&
            (int32_t)(now_ms - ds_parry_pulse_cd_ms) >= 0) {
            gev |= INPUT_EVENT_SHIELD_IMPACT;
        }

        if (ds_zl_impact_hold_until_ms && (int32_t)(ds_zl_impact_hold_until_ms - now_ms) <= 0)
            ds_zl_impact_hold_until_ms = 0;
        int can_use_shield_guard = zl_route != 0 && !(gev & INPUT_EVENT_SHIELD_BREAK) &&
                                   !(pstate & INPUT_PLAYER_SHIELD_SURF) &&
                                   can_use_shield_guard_state(gs, ctx);

        if (gev & INPUT_EVENT_BOW_BREAK) {
            static int logged_bow_brk;
            if (logged_bow_brk < 20) {
                logged_bow_brk++;
                rt_log("input: DualSense bow shatter kick + VCM burst");
            }
            haptics_start_shatter_burst_locked(1, now_ns);
            ds_bow_active = 0;
            ds_bow_recover_until_ms = now_ms + 460u;
            ds_zr_tri_mute_until_ms = now_ms + 300u;
            for (int s = 0; s < 2; s++) {
                if ((zr_route >> s & 1u) && ds_preset[s]) ds_preset_start_shatter_pulse(s, full_lvl, now_ms);
            }
        }

        if (gev & INPUT_EVENT_SHIELD_BREAK) {
            static int logged_shd_brk;
            if (logged_shd_brk < 20) {
                logged_shd_brk++;
                rt_log("input: DualSense shield shatter kick + VCM burst");
            }
            haptics_start_shatter_burst_locked(0, now_ns);
            ds_zl_guard_latched = 0;
            ds_zl_impact_hold_until_ms = 0;
            for (int s = 0; s < 2; s++) {
                if ((zl_route >> s & 1u) && ds_preset[s]) ds_preset_start_shatter_pulse(s, full_lvl, now_ms);
            }
        } else if ((gev & INPUT_EVENT_SHIELD_IMPACT) && (int32_t)(now_ms - ds_parry_pulse_cd_ms) >= 0) {
            static int logged_shd_imp;
            ds_parry_pulse_cd_ms = now_ms + 320u;
            ds_zl_impact_hold_until_ms = now_ms + 260u;
            ds_zl_tri_mute_until_ms = now_ms + 300u;
            haptics_start_shield_impact_locked(zl_route == 2u ? 1 : 0, now_ns);
            int blocking_now = can_use_shield_guard &&
                               ((pstate & (INPUT_PLAYER_SHIELD_GUARD | INPUT_PLAYER_SHIELD_IMPACT |
                                           INPUT_PLAYER_SHIELD_PARRY | INPUT_PLAYER_SHIELD_DRAWN)) != 0 ||
                                (buttons & (1ull << B_ZL)) != 0);
            if (blocking_now) {
                float block_lvl = fminf(1.0f, 0.55f * scale);
                for (int s = 0; s < 2; s++) {
                    if (!(zl_route >> s & 1u) || !ds_preset[s] || ds_pulse_kind[s] == DS_PULSE_SHATTER_OFF) continue;
                    rh.trigger_preset_set(ds_preset[s], RENHDRUM_TRIG_IMPACT_PULSE, block_lvl, now_ms);
                    ds_preset_id_sent[s] = 0xFF;
                    ds_preset_lvl_milli[s] = 0;
                    ds_preset_set_ms[s] = now_ms;
                    ds_pulse_until_ms[s] = now_ms + 100u;
                    ds_pulse_kind[s] = DS_PULSE_SHIELD_BLOCK;
                }
                if (logged_shd_imp < 20) {
                    logged_shd_imp++;
                    rt_log("input: DualSense ZL shield block IMPACT_PULSE kick (level %.2f, 100ms, zl=%.2f, B_ZL=%d) + VCM thud",
                           block_lvl, zl_travel, (buttons & (1ull << B_ZL)) != 0);
                }
            } else if (logged_shd_imp < 20) {
                logged_shd_imp++;
                rt_log("input: DualSense shield impact VCM thud (zl=%.2f, B_ZL=%d)",
                       zl_travel, (buttons & (1ull << B_ZL)) != 0);
            }
        }

        int bow_charging = (pstate & INPUT_PLAYER_BOW_CHARGING) != 0;
        int can_use_bow = zr_route != 0 && !(gev & INPUT_EVENT_BOW_BREAK) && can_use_bow_draw_state(gs, ctx);

        // Clear post-shot recovery once the cooldown finishes, or immediately if the game confirms the next arrow
        // has already begun charging (e.g. quick-shot bows after >= 120 ms).
        int in_bow_recovery = 0;
        if (ds_bow_recover_until_ms) {
            int32_t rem = (int32_t)(ds_bow_recover_until_ms - now_ms);
            if (rem <= 0 || !can_use_bow || (bow_charging && rem <= 340)) {
                ds_bow_recover_until_ms = 0;
            } else {
                in_bow_recovery = 1;
            }
        }

        // Mute reactive trigger vibration on ZR whenever Link can draw a bow or is in post-shot recovery,
        // preventing any false buzz on fast ZR taps during nocking/cooldown.
        if (can_use_bow || in_bow_recovery)
            ds_zr_tri_mute_until_ms = now_ms + 250u;

        // Bow release triggers an 85 ms IMPACT_PULSE recoil kick + VCM shot pulse on INPUT_EVENT_BOW_FIRE, then drops
        // to OFF for the remainder of post-shot recovery before restoring pre-engaged TENSION.
        int bow_fired_ev = (gev & INPUT_EVENT_BOW_FIRE) != 0;
        if (bow_fired_ev) {
            ds_bow_active = 0;
            ds_bow_recover_until_ms = now_ms + 460u;
            in_bow_recovery = 1;
            ds_zr_tri_mute_until_ms = now_ms + 300u;
            if (!(gev & INPUT_EVENT_BOW_BREAK) && (int32_t)(now_ms - ds_bow_fire_cd_ms) >= 0) {
                int arrows = gs->bow_arrows > 0 ? gs->bow_arrows : 1;
                float mult = arrows >= 3 ? 0.95f : arrows == 2 ? 0.75f : 0.55f;
                float kick_lvl = fminf(1.0f, mult * scale);
                for (int s = 0; s < 2; s++) {
                    if (!(zr_route >> s & 1u) || !ds_preset[s] || ds_pulse_kind[s] == DS_PULSE_SHATTER_OFF) continue;
                    ds_preset_force_off(ds_preset[s], now_ms);
                    rh.trigger_preset_set(ds_preset[s], RENHDRUM_TRIG_IMPACT_PULSE, kick_lvl, now_ms);
                    ds_preset_id_sent[s] = RENHDRUM_TRIG_OFF;
                    ds_preset_lvl_milli[s] = 0;
                    ds_preset_set_ms[s] = now_ms;
                    ds_pulse_until_ms[s] = now_ms + 85u;
                    ds_pulse_kind[s] = DS_PULSE_BOW_FIRE;
                }
                int side = zr_route == 1u ? 0 : zr_route == 2u ? 1 : -1;
                static int logged_bow_shot;
                if (logged_bow_shot < 20) {
                    logged_bow_shot++;
                    rt_log("input: DualSense ZR bow fire IMPACT_PULSE kick (level %.2f, 85ms, %dx, zr=%.2f) + VCM shot pulse",
                           kick_lvl, arrows, zr_travel);
                }
                haptics_start_bow_shot_locked(arrows, side, now_ns);
                ds_bow_fire_cd_ms = now_ms + 180u;
            } else {
                for (int s = 0; s < 2; s++) {
                    if (!(zr_route >> s & 1u) || !ds_pulse_until_ms[s] ||
                        ds_pulse_kind[s] == DS_PULSE_SHATTER_OFF || ds_pulse_kind[s] == DS_PULSE_BOW_FIRE)
                        continue;
                    ds_pulse_until_ms[s] = 0;
                    ds_pulse_kind[s] = DS_PULSE_NONE;
                    ds_preset_id_sent[s] = 0xFF;
                }
            }
        }

        // ZR Bow: pre-engage constant RENHDRUM_TRIG_TENSION immediately whenever can_use_bow is true and not in
        // post-shot recovery (no ZR analog threshold toggling or travel modulation), and drop immediately to OFF when false.
        static int logged_zr_bow;
        if (can_use_bow && !in_bow_recovery && !bow_fired_ev) {
            if (!ds_bow_active || scale != ds_bow_scale) {
                ds_bow_lvl = fminf(0.64f, 0.62f * scale);
                ds_bow_scale = scale;
            }
            if (!ds_bow_active) {
                for (int s = 0; s < 2; s++) {
                    if (!(zr_route >> s & 1u) || !ds_pulse_until_ms[s] || ds_pulse_kind[s] == DS_PULSE_SHATTER_OFF)
                        continue;
                    if (ds_preset[s]) rh.trigger_preset_set(ds_preset[s], RENHDRUM_TRIG_OFF, 0.0f, now_ms);
                    ds_pulse_until_ms[s] = 0;
                    ds_pulse_kind[s] = DS_PULSE_NONE;
                    ds_preset_id_sent[s] = 0xFF;
                }
                if (logged_zr_bow < 16) {
                    logged_zr_bow++;
                    rt_log("input: DualSense ZR bow TENSION pre-engaged (level %.2f, arrows=%dx, hp=%d)",
                           ds_bow_lvl, gs->bow_arrows > 0 ? gs->bow_arrows : 1, gs->bow_hp);
                }
            }
            ds_bow_active = 1;
            zr_id = RENHDRUM_TRIG_TENSION;
            zr_lvl = ds_bow_lvl;
        } else {
            if (ds_bow_active) {
                if (logged_zr_bow < 16) {
                    logged_zr_bow++;
                    rt_log("input: DualSense ZR bow TENSION cleared (can_bow=%d, rec=%d, flags=0x%x, ctx=%d, hp=%d)",
                           can_use_bow, in_bow_recovery, pstate, ctx, gs->bow_hp);
                }
                ds_bow_active = 0;
            }
            if (ctx == INPUT_CAM_ULTRAHAND_OBJECT) {
                zr_id = RENHDRUM_TRIG_TWO_STAGE;
                zr_lvl = 0.75f * full_lvl;
            }
        }

        // ZL Shield Guard: pre-engage constant RENHDRUM_TRIG_HEAVY_LOAD immediately whenever can_use_shield_guard is
        // true (no ZL analog threshold toggling or travel modulation) and drop immediately to OFF when it becomes false.
        if (can_use_shield_guard)
            ds_zl_tri_mute_until_ms = now_ms + 250u;

        static int logged_zl_guard;
        if ((pstate & INPUT_PLAYER_SHIELD_SURF) != 0) {
            ds_zl_guard_latched = 0;
            ds_zl_impact_hold_until_ms = 0;
            zl_id = RENHDRUM_TRIG_ENGINE_ROUGH;
            zl_lvl = 0.55f * full_lvl;
        } else if (can_use_shield_guard) {
            int32_t cur_max = gs->shield_hp_max;
            if (!ds_zl_guard_latched || cur_max != ds_zl_guard_hp_max || scale != ds_zl_guard_scale) {
                float wf = cur_max > 0
                               ? 0.22f + 0.20f * fminf(1.0f, fmaxf(0.0f, ((float)cur_max - 8.0f) / 28.0f))
                               : 0.30f;
                ds_zl_guard_lvl = fminf(1.0f, wf * scale);
                ds_zl_guard_hp_max = cur_max;
                ds_zl_guard_scale = scale;
            }
            if (!ds_zl_guard_latched && logged_zl_guard < 16) {
                logged_zl_guard++;
                rt_log("input: DualSense ZL shield guard HEAVY_LOAD pre-engaged (level %.2f, hp_max=%d)",
                       ds_zl_guard_lvl, cur_max);
            }
            if (zl_kick_expired && logged_zl_guard < 20) {
                logged_zl_guard++;
                rt_log("input: DualSense ZL shield block kick finished -> restored HEAVY_LOAD (level %.2f)",
                       ds_zl_guard_lvl);
            }
            ds_zl_guard_latched = 1;
            zl_id = RENHDRUM_TRIG_HEAVY_LOAD;
            zl_lvl = ds_zl_guard_lvl;
        } else {
            if (zl_kick_expired && logged_zl_guard < 20) {
                logged_zl_guard++;
                rt_log("input: DualSense ZL shield block kick finished -> OFF (can_guard=0)");
            }
            if (ds_zl_guard_latched) {
                if (logged_zl_guard < 16) {
                    logged_zl_guard++;
                    rt_log("input: DualSense ZL shield guard HEAVY_LOAD cleared (flags=0x%x, ctx=%d, hp=%d)",
                           pstate, ctx, gs->shield_hp);
                }
                ds_zl_guard_latched = 0;
            }
        }

        // Physical trigger s gets the effect of the Switch button bound to it; unbound triggers stay off.
        for (int s = 0; s < 2; s++) {
            if (zr_route >> s & 1u) {
                want_id[s] = zr_id;
                want_lvl[s] = zr_lvl;
            } else if (zl_route >> s & 1u) {
                want_id[s] = zl_id;
                want_lvl[s] = zl_lvl;
            }
        }

        // Fuse Ability: pre-engage TWO_STAGE detent while targeting, snap IMPACT_PULSE + VCM thump on attach,
        // and immediately clear to OFF when canceled without attachment.
        unsigned fuse_aim_route = zl_route ? zl_route : zr_route;
        if ((gev & INPUT_EVENT_FUSE_ATTACH) && (int32_t)(now_ms - ds_fuse_attach_cd_ms) >= 0) {
            ds_fuse_attach_cd_ms = now_ms + 250u;
            ds_fuse_aim_active = 0;
            float snap_lvl = fminf(1.0f, (gs->fuse_heavy ? 1.00f : 0.85f) * scale);
            unsigned snap_route = (zl_route | zr_route);
            int side = -1;
            if (gs->fuse_target == INPUT_FUSE_TARGET_ARROW) {
                snap_route = zr_route ? zr_route : zl_route;
                side = (zr_route == 1u ? 0 : zr_route == 2u ? 1 : -1);
            } else if (gs->fuse_target == INPUT_FUSE_TARGET_SHIELD) {
                snap_route = zl_route ? zl_route : zr_route;
                side = (zl_route == 2u ? 1 : 0);
            }
            for (int s = 0; s < 2; s++) {
                if (!(snap_route >> s & 1u) || !ds_preset[s] || ds_pulse_kind[s] == DS_PULSE_SHATTER_OFF) continue;
                ds_preset_force_off(ds_preset[s], now_ms);
                rh.trigger_preset_set(ds_preset[s], RENHDRUM_TRIG_IMPACT_PULSE, snap_lvl, now_ms);
                ds_preset_id_sent[s] = RENHDRUM_TRIG_OFF;
                ds_preset_lvl_milli[s] = 0;
                ds_preset_set_ms[s] = now_ms;
                ds_pulse_until_ms[s] = now_ms + 100u;
                ds_pulse_kind[s] = DS_PULSE_FUSE_ATTACH;
            }
            if (snap_route & zl_route) ds_zl_tri_mute_until_ms = now_ms + 300u;
            if (snap_route & zr_route) ds_zr_tri_mute_until_ms = now_ms + 300u;
            haptics_start_fuse_attach_locked(gs->fuse_heavy, side, now_ns);
            static int logged_fuse_attach_snap;
            if (logged_fuse_attach_snap < 24) {
                logged_fuse_attach_snap++;
                rt_log("input: DualSense Fuse attach IMPACT_PULSE (target=%d, heavy=%d, level %.2f, 100ms) + VCM Zonai thump",
                       gs->fuse_target, gs->fuse_heavy, snap_lvl);
            }
        }

        int fuse_aim = (pstate & INPUT_PLAYER_FUSE_AIM) != 0 && !(gev & INPUT_EVENT_FUSE_ATTACH);
        if (fuse_aim && fuse_aim_route != 0) {
            float fuse_lvl = fminf(1.0f, 0.55f * scale);
            for (int s = 0; s < 2; s++) {
                if (!(fuse_aim_route >> s & 1u)) continue;
                want_id[s] = RENHDRUM_TRIG_TWO_STAGE;
                want_lvl[s] = fuse_lvl;
            }
            if (fuse_aim_route & zl_route) ds_zl_tri_mute_until_ms = now_ms + 250u;
            else ds_zr_tri_mute_until_ms = now_ms + 250u;
            if (!ds_fuse_aim_active) {
                ds_fuse_aim_active = 1;
                static int logged_fuse_aim;
                if (logged_fuse_aim < 20) {
                    logged_fuse_aim++;
                    rt_log("input: DualSense Fuse targeting TWO_STAGE engaged (level %.2f)", fuse_lvl);
                }
            }
        } else if (ds_fuse_aim_active) {
            ds_fuse_aim_active = 0;
            if (!(gev & INPUT_EVENT_FUSE_ATTACH)) {
                for (int s = 0; s < 2; s++) {
                    if (!(fuse_aim_route >> s & 1u) || !ds_preset[s] || ds_pulse_until_ms[s]) continue;
                    ds_preset_force_off(ds_preset[s], now_ms);
                    ds_preset_id_sent[s] = RENHDRUM_TRIG_OFF;
                    ds_preset_lvl_milli[s] = 0;
                    ds_preset_set_ms[s] = now_ms;
                }
                static int logged_fuse_cancel;
                if (logged_fuse_cancel < 20) {
                    logged_fuse_cancel++;
                    rt_log("input: DualSense Fuse canceled -> OFF");
                }
            }
        }
    }
    for (int s = 0; s < 2; s++) {
        if (!ds_preset[s]) continue;
        int s_in_pulse = ds_pulse_until_ms[s] && (int32_t)(ds_pulse_until_ms[s] - now_ms) > 0;
        if (s_in_pulse) continue;
        int milli = want_lvl[s] > 0.0f ? (int)(want_lvl[s] * 1000.0f + 0.5f) : 0;
        uint32_t elapsed = now_ms - ds_preset_set_ms[s];
        if (want_id[s] == RENHDRUM_TRIG_TENSION || want_id[s] == RENHDRUM_TRIG_HEAVY_LOAD) {
            rh.trigger_preset_set(ds_preset[s], want_id[s], want_lvl[s], now_ms);
            ds_preset_id_sent[s] = want_id[s];
            ds_preset_lvl_milli[s] = milli;
            ds_preset_set_ms[s] = now_ms;
        } else if (want_id[s] == RENHDRUM_TRIG_OFF && ds_preset_id_sent[s] != RENHDRUM_TRIG_OFF) {
            ds_preset_force_off(ds_preset[s], now_ms);
            ds_preset_id_sent[s] = RENHDRUM_TRIG_OFF;
            ds_preset_lvl_milli[s] = 0;
            ds_preset_set_ms[s] = now_ms;
        } else if (want_id[s] != ds_preset_id_sent[s] || milli != ds_preset_lvl_milli[s] ||
                   (want_id[s] != RENHDRUM_TRIG_OFF && elapsed >= 200u)) {
            rh.trigger_preset_set(ds_preset[s], want_id[s], want_lvl[s], now_ms);
            ds_preset_id_sent[s] = want_id[s];
            ds_preset_lvl_milli[s] = milli;
            ds_preset_set_ms[s] = now_ms;
        }
    }
}

static uint32_t dualsense_triggers_step(uint64_t now_ns) {
    if (!pad || !pad_ds5) return 0;
    InputGameplayState gs;
    input_gameplay_state(&gs);
    uint32_t gev = input_take_gameplay_events();
    int nonplay = dualsense_in_nonplay(&gs);
    int entered_nonplay = nonplay && !ds_was_nonplay;
    ds_was_nonplay = nonplay;
    if (nonplay) gev = 0;
    if (!ds_tri[0] && !ds_tri[1] && !ds_preset[0] && !ds_preset[1]) {
        if (gev & INPUT_EVENT_BOW_BREAK) haptics_start_shatter_burst_locked(1, now_ns);
        else if (gev & INPUT_EVENT_SHIELD_BREAK) haptics_start_shatter_burst_locked(0, now_ns);
        else if (gev & INPUT_EVENT_FUSE_ATTACH)
            haptics_start_fuse_attach_locked(gs.fuse_heavy,
                                             gs.fuse_target == INPUT_FUSE_TARGET_SHIELD  ? 0
                                             : gs.fuse_target == INPUT_FUSE_TARGET_ARROW ? 1
                                                                                         : -1,
                                             now_ns);
        else if (gev & INPUT_EVENT_BOW_FIRE)
            haptics_start_bow_shot_locked(gs.bow_arrows > 0 ? gs.bow_arrows : 1, 1, now_ns);
        return gs.flags;
    }
    uint32_t now_ms = (uint32_t)(now_ns / 1000000ull);
    int raw[2] = {SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_LEFT_TRIGGER),
                  SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER)};
    uint8_t depth[2];
    float raw_unit[2];
    for (int s = 0; s < 2; s++) {
        int a = raw[s] < 0 ? 0 : raw[s] > 32767 ? 32767 : raw[s];
        depth[s] = (uint8_t)(a * 255 / 32767);
        raw_unit[s] = (float)a / 32767.0f;
    }
    if (ds_preset[0] || ds_preset[1]) {
        dualsense_feed_presets(now_ms, now_ns, depth, raw_unit, &gs, gev, nonplay, entered_nonplay);
    } else {
        if (gev & INPUT_EVENT_BOW_BREAK) haptics_start_shatter_burst_locked(1, now_ns);
        else if (gev & INPUT_EVENT_SHIELD_BREAK) haptics_start_shatter_burst_locked(0, now_ns);
        else if (gev & INPUT_EVENT_FUSE_ATTACH)
            haptics_start_fuse_attach_locked(gs.fuse_heavy,
                                             gs.fuse_target == INPUT_FUSE_TARGET_SHIELD  ? 0
                                             : gs.fuse_target == INPUT_FUSE_TARGET_ARROW ? 1
                                                                                         : -1,
                                             now_ns);
        else if (gev & INPUT_EVENT_BOW_FIRE)
            haptics_start_bow_shot_locked(gs.bow_arrows > 0 ? gs.bow_arrows : 1, 1, now_ns);
    }

    int btn_action = 0;
    if (!nonplay && (ds_tri[0] || ds_tri[1])) {
        static const SDL_GamepadButton action_buttons[] = {
            SDL_GAMEPAD_BUTTON_SOUTH, SDL_GAMEPAD_BUTTON_EAST, SDL_GAMEPAD_BUTTON_WEST, SDL_GAMEPAD_BUTTON_NORTH,
            SDL_GAMEPAD_BUTTON_LEFT_STICK, SDL_GAMEPAD_BUTTON_RIGHT_STICK, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER,
            SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER, SDL_GAMEPAD_BUTTON_DPAD_UP, SDL_GAMEPAD_BUTTON_DPAD_DOWN,
            SDL_GAMEPAD_BUTTON_DPAD_LEFT, SDL_GAMEPAD_BUTTON_DPAD_RIGHT,
        };
        for (size_t i = 0; !btn_action && i < sizeof action_buttons / sizeof *action_buttons; i++)
            btn_action = SDL_GetGamepadButton(pad, action_buttons[i]);
    }

    int mute_zl_tri = 0, mute_zr_tri = 0;
    if (ds_zl_tri_mute_until_ms) {
        if ((int32_t)(ds_zl_tri_mute_until_ms - now_ms) > 0) mute_zl_tri = 1;
        else ds_zl_tri_mute_until_ms = 0;
    }
    if (ds_zr_tri_mute_until_ms) {
        if ((int32_t)(ds_zr_tri_mute_until_ms - now_ms) > 0) mute_zr_tri = 1;
        else ds_zr_tri_mute_until_ms = 0;
    }
    unsigned zr_route = ds_trig_route(B_ZR);
    unsigned zl_route = ds_trig_route(B_ZL) & ~zr_route;

    for (int s = 0; s < 2; s++) {
        uint8_t tri_eff[DS_EFFECT_BYTES] = {DS_MODE_OFF_BYTE};
        int tri_changed = 0;
        int had_tri = ds_tri_valid[s];
        int skip_tri = !nonplay &&
                       (((zl_route >> s & 1u) && (mute_zl_tri || ds_preset_active[s] || ds_pulse_until_ms[s])) ||
                        ((zr_route >> s & 1u) && (mute_zr_tri || ds_preset_active[s] || ds_pulse_until_ms[s])));
        if (nonplay) {
            ds_tri_fresh[s] = 0;
            ds_tri_valid[s] = 0;
            memcpy(ds_tri_last[s], DS_OFF_EFFECT11, DS_EFFECT_BYTES);
        } else if (skip_tri) {
            ds_tri_fresh[s] = 0;
            if (ds_tri_valid[s]) {
                ds_tri_valid[s] = 0;
                memcpy(ds_tri_last[s], DS_OFF_EFFECT11, DS_EFFECT_BYTES);
                tri_changed = 1;
            }
        } else if (ds_tri[s] && rh.tri_trigger_update) {
            if ((btn_action || depth[1 - s] > 12) && rh.tri_trigger_note_action)
                rh.tri_trigger_note_action(ds_tri[s], now_ms);
            int fresh = ds_tri_fresh[s];
            ds_tri_fresh[s] = 0;
            if (rh.tri_trigger_update(ds_tri[s], now_ms, depth[s],
                                      ds_tri_sample[s][0], ds_tri_sample[s][1],
                                      ds_tri_sample[s][2], ds_tri_sample[s][3], fresh != 0, tri_eff) == 1) {
                memcpy(ds_tri_last[s], tri_eff, DS_EFFECT_BYTES);
                ds_tri_valid[s] = tri_eff[0] != DS_MODE_OFF_BYTE;
                tri_changed = 1;
            }
        }
        uint8_t p11[DS_EFFECT_BYTES] = {DS_MODE_OFF_BYTE};
        int pt = 0;
        int was_preset_active = ds_preset_active[s];
        int was_in_pulse = ds_pulse_until_ms[s] != 0;
        int in_pulse = was_in_pulse && (int32_t)(ds_pulse_until_ms[s] - now_ms) > 0;
        if (ds_preset[s] && rh.trigger_preset_tick) {
            pt = rh.trigger_preset_tick(ds_preset[s], now_ms, p11) == 1 ? 1 : 0;
            if (pt) {
                ds_preset_active[s] = p11[0] != DS_MODE_OFF_BYTE;
                if (ds_preset_active[s]) memcpy(ds_preset_last[s], p11, DS_EFFECT_BYTES);
            }
        }
        uint8_t out11[DS_EFFECT_BYTES];
        int send = 0;
        if (nonplay) {
            ds_preset_active[s] = 0;
            memcpy(ds_preset_last[s], DS_OFF_EFFECT11, DS_EFFECT_BYTES);
            if (entered_nonplay || was_preset_active || had_tri || pt) {
                memcpy(out11, DS_OFF_EFFECT11, DS_EFFECT_BYTES);
                send = 1;
            }
        } else if (ds_preset[s]) {
            if (in_pulse) {
                if (pt) memcpy(out11, p11, DS_EFFECT_BYTES), send = 1;
            } else if (ds_preset_active[s]) {
                if (pt) memcpy(out11, p11, DS_EFFECT_BYTES), send = 1;
            } else if (was_preset_active && !ds_preset_active[s]) {
                memcpy(out11, ds_tri_valid[s] ? ds_tri_last[s] : DS_OFF_EFFECT11, DS_EFFECT_BYTES);
                send = 1;
            } else if (ds_tri_valid[s]) {
                if (tri_changed) memcpy(out11, tri_eff, DS_EFFECT_BYTES), send = 1;
            } else if (pt) {
                memcpy(out11, p11, DS_EFFECT_BYTES);
                send = 1;
            } else if (tri_changed) {
                memcpy(out11, DS_OFF_EFFECT11, DS_EFFECT_BYTES);
                send = 1;
            }
            if (was_in_pulse && !in_pulse) {
                int force_off_done = (ds_pulse_kind[s] == DS_PULSE_SHATTER_OFF ||
                                      ds_pulse_kind[s] == DS_PULSE_BOW_FIRE ||
                                      ds_pulse_kind[s] == DS_PULSE_FUSE_ATTACH);
                ds_pulse_until_ms[s] = 0;
                ds_pulse_kind[s] = DS_PULSE_NONE;
                if (force_off_done) {
                    ds_preset_force_off(ds_preset[s], now_ms);
                    ds_preset_active[s] = 0;
                    ds_preset_id_sent[s] = RENHDRUM_TRIG_OFF;
                    ds_preset_lvl_milli[s] = 0;
                    ds_preset_set_ms[s] = now_ms;
                    memcpy(out11, DS_OFF_EFFECT11, DS_EFFECT_BYTES);
                    send = 1;
                } else if (!send) {
                    memcpy(out11, ds_preset_active[s] ? ds_preset_last[s]
                                  : ds_tri_valid[s]   ? ds_tri_last[s]
                                                      : DS_OFF_EFFECT11,
                           DS_EFFECT_BYTES);
                    send = 1;
                }
            }
        } else if (tri_changed) {
            memcpy(out11, tri_eff, DS_EFFECT_BYTES);
            send = 1;
        }
        if (send) dualsense_send_trigger_effect(s, out11, now_ns);
    }
    return gs.flags;
}

static void dualsense_sync_hd_haptics(void) {
    if (!dualsense_dsp) return;
    if (!ds_is_bt) {
        if (rh_ds_hd_haptics && ds_audio_stream && !ds_speaker_on) {
            plat_mutex_lock(&dsp_lock);
            if (dualsense_dsp && rh.dualsense_dsp_set_speaker)
                rh.dualsense_dsp_set_speaker(dualsense_dsp, RENHDRUM_HD_HAPTICS_SPEAKER_PERCENT);
            plat_mutex_unlock(&dsp_lock);
            if (pad && rh.hd_haptics_speaker_block) {
                uint8_t blk[RENHDRUM_DS5_EFFECTS_SIZE];
                if (rh.hd_haptics_speaker_block(1, blk) == RENHDRUM_OK)
                    SDL_SendGamepadEffect(pad, blk, sizeof blk);
            }
            ds_speaker_on = 1;
            rt_log("input: DualSense HD Haptics speaker on (%d%%)", RENHDRUM_HD_HAPTICS_SPEAKER_PERCENT);
        } else if (!rh_ds_hd_haptics && ds_speaker_on) {
            plat_mutex_lock(&dsp_lock);
            if (dualsense_dsp && rh.dualsense_dsp_set_speaker)
                rh.dualsense_dsp_set_speaker(dualsense_dsp, 0);
            plat_mutex_unlock(&dsp_lock);
            if (pad && rh.hd_haptics_speaker_block) {
                uint8_t blk[RENHDRUM_DS5_EFFECTS_SIZE];
                if (rh.hd_haptics_speaker_block(0, blk) == RENHDRUM_OK)
                    SDL_SendGamepadEffect(pad, blk, sizeof blk);
            }
            ds_speaker_on = 0;
            rt_log("input: DualSense HD Haptics speaker off");
        }
    } else {
        int want36 = rh_ds_hd_haptics && rh.dualsense_dsp_build_bt36_report != NULL;
        ds_bt_report36 = want36;
        plat_mutex_lock(&dsp_lock);
        if (dualsense_dsp && rh.dualsense_dsp_set_speaker)
            rh.dualsense_dsp_set_speaker(dualsense_dsp, want36 ? RENHDRUM_HD_HAPTICS_SPEAKER_PERCENT : 0);
        plat_mutex_unlock(&dsp_lock);
        if (want36 && (ds_bt_effect_set[0] || ds_bt_effect_set[1])) {
            ds_bt_trigger_dirty = 1;
            plat_xchg32(&haptics_work, 1);
        }
    }
}

static void SDLCALL dualsense_audio_cb(void *userdata, SDL_AudioStream *stream, int additional_amount, int total_amount) {
    (void)userdata;
    (void)total_amount;
    if (additional_amount <= 0) return;
    const int frame_bytes = 4 * (int)sizeof(float);
    int frames_needed = additional_amount / frame_bytes;
    if (frames_needed <= 0) return;
    float buf[512 * 4];
    while (frames_needed > 0) {
        int chunk = frames_needed > 512 ? 512 : frames_needed;
        plat_mutex_lock(&dsp_lock);
        int32_t rc = dualsense_dsp && rh.dualsense_dsp_fill_f32
                         ? rh.dualsense_dsp_fill_f32(dualsense_dsp, buf, (size_t)chunk)
                         : RENHDRUM_ERR_NULL_PTR;
        plat_mutex_unlock(&dsp_lock);
        if (rc != RENHDRUM_OK) memset(buf, 0, (size_t)chunk * 4 * sizeof(float));
        SDL_PutAudioStreamData(stream, buf, chunk * frame_bytes);
        frames_needed -= chunk;
    }
}

static int dualsense_try_open_audio(void) {
    if (ds_audio_stream) return 1;
    if (!(SDL_WasInit(SDL_INIT_AUDIO) & SDL_INIT_AUDIO)) {
        if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
            rt_log("input: SDL audio init for DualSense haptics failed (%s)", SDL_GetError());
            return 0;
        }
        ds_init_audio = 1;
    }
    SDL_PumpEvents();   // ensures hot-plugged USB DualSense audio endpoints are registered by SDL3 WASAPI
    int count = 0;
    SDL_AudioDeviceID *devs = SDL_GetAudioPlaybackDevices(&count);
    if (!devs) return 0;
    SDL_AudioDeviceID target_dev = 0;
    for (int i = 0; i < count; i++) {
        const char *name = SDL_GetAudioDeviceName(devs[i]);
        if (!name) continue;
        if (strstr(name, "DualSense") != NULL || strstr(name, "Wireless Controller") != NULL) {
            SDL_AudioSpec spec;
            memset(&spec, 0, sizeof spec);
            if (SDL_GetAudioDeviceFormat(devs[i], &spec, NULL) && spec.channels >= 4) {
                target_dev = devs[i];
                break;
            }
        }
    }
    SDL_free(devs);
    if (!target_dev) return 0;
    SDL_AudioSpec desired;
    memset(&desired, 0, sizeof desired);
    desired.format = SDL_AUDIO_F32;
    desired.channels = 4;
    desired.freq = 48000;
    ds_audio_stream = SDL_OpenAudioDeviceStream(target_dev, &desired, dualsense_audio_cb, NULL);
    if (!ds_audio_stream) {
        rt_log("input: failed to open DualSense 4-channel audio stream (%s)", SDL_GetError());
        return 0;
    }
    SDL_ResumeAudioStreamDevice(ds_audio_stream);
    rt_log("input: DualSense 48 kHz 4-channel USB audio haptics stream active");
    dualsense_sync_hd_haptics();
    return 1;
}

static void dualsense_maintain_audio(uint64_t now_ns) {
    if (!dualsense_dsp || ds_is_bt || ds_audio_stream || ds_audio_tries >= 10) return;
    if (ds_audio_last_try_ns && now_ns - ds_audio_last_try_ns < 2000000000ull) return;
    ds_audio_last_try_ns = now_ns;
    ds_audio_tries++;
    if (dualsense_try_open_audio() && pad) SDL_RumbleGamepad(pad, 0, 0, 0);
}

static int dualsense_build_bt_trigger_state(uint8_t out47[RENHDRUM_DS5_EFFECTS_SIZE]) {
    if ((!ds_bt_effect_set[0] && !ds_bt_effect_set[1]) || !rh.hd_haptics_trigger_block) return 0;
    memset(out47, 0, RENHDRUM_DS5_EFFECTS_SIZE);
    int any = 0;
    for (int s = 0; s < 2; s++) {
        if (!ds_bt_effect_set[s]) continue;
        uint8_t one[RENHDRUM_DS5_EFFECTS_SIZE];
        if (rh.hd_haptics_trigger_block(s, ds_bt_effect[s], one) == RENHDRUM_OK) {
            for (size_t k = 0; k < RENHDRUM_DS5_EFFECTS_SIZE; k++) out47[k] |= one[k];
            any = 1;
        }
    }
    return any;
}

static void dualsense_bt_tick(uint64_t now_ns) {
    if (!dualsense_dsp || !ds_is_bt || !pad || !ds_hid) return;
    if (now_ns < ds_bt_next_ns) return;
    if (!ds_bt_next_ns || now_ns - ds_bt_next_ns > 100000000ull)
        ds_bt_next_ns = now_ns + RENHDRUM_DS5_BT_PERIOD_NS;
    else
        ds_bt_next_ns += RENHDRUM_DS5_BT_PERIOD_NS;

    if (ds_bt_report36 && rh.dualsense_dsp_build_bt36_report) {
        uint8_t report398[RENHDRUM_DS5_BT36_REPORT_SIZE];
        uint8_t state47[RENHDRUM_DS5_EFFECTS_SIZE];
        int have_state = dualsense_build_bt_trigger_state(state47);
        plat_mutex_lock(&dsp_lock);
        int32_t rc = rh.dualsense_dsp_build_bt36_report(dualsense_dsp, have_state ? state47 : NULL, 0, report398);
        plat_mutex_unlock(&dsp_lock);
        if (rc == 1) {
            ds_bt_last_active_ns = now_ns;
            ds_bt_trigger_dirty = 0;
            if (SDL_hid_write(ds_hid, report398, sizeof report398) < 0) {
                static volatile int32_t warned36;
                if (!plat_xchg32(&warned36, 1)) rt_log("input: DualSense report 0x36 write failed (%s)", SDL_GetError());
            }
        } else if (rc == 0 && ds_bt_trigger_dirty && have_state) {
            ds_bt_trigger_dirty = 0;
            SDL_SendGamepadEffect(pad, state47, sizeof state47);
        }
        return;
    }

    uint8_t report142[RENHDRUM_DS5_BT_REPORT_SIZE];
    plat_mutex_lock(&dsp_lock);
    int32_t rc = rh.dualsense_dsp_build_bt_report(dualsense_dsp, RENHDRUM_DS5_BT_BUFFER_LENGTH_DEFAULT, report142);
    plat_mutex_unlock(&dsp_lock);
    if (rc == 1) ds_bt_last_active_ns = now_ns;
    if (ds_bt_last_active_ns && now_ns - ds_bt_last_active_ns < 2000000000ull) {
        if (SDL_hid_write(ds_hid, report142, sizeof report142) < 0) {
            static volatile int32_t warned32;
            if (!plat_xchg32(&warned32, 1)) rt_log("input: DualSense report 0x32 write failed (%s)", SDL_GetError());
        }
    }
}

static SDL_hid_device *dualsense_open_hid(SDL_Joystick *joy, uint16_t vid, uint16_t pid) {
    const char *path = SDL_GetJoystickPath(joy);
    SDL_hid_device *d = path && *path ? SDL_hid_open_path(path) : NULL;
    if (!d) {
        SDL_hid_device_info *list = SDL_hid_enumerate(vid, pid);
        for (SDL_hid_device_info *it = list; it && !d; it = it->next)
            if (it->bus_type == SDL_HID_API_BUS_BLUETOOTH && it->path) d = SDL_hid_open_path(it->path);
        SDL_hid_free_enumeration(list);
    }
    return d;
}

static int switch_pkt_silent(const uint8_t p[10]) {
    return p[2] == 0x00 && p[3] == 0x01 && p[4] == 0x40 && p[5] == 0x40 &&
           p[6] == 0x00 && p[7] == 0x01 && p[8] == 0x40 && p[9] == 0x40;
}

static void switch_hd_tick(uint64_t now_ns) {
    if (!renhdrum_engine || !pad) return;
    uint8_t packet10[10];
    int send = 0;
    if (rh.engine_tick(renhdrum_engine, (int64_t)(now_ns / 1000u), packet10) == 1) {
        send = 1;
        if (switch_pkt_silent(packet10)) {
            switch_has_pkt = 0;
        } else {
            memcpy(switch_last_pkt, packet10, sizeof packet10);
            switch_has_pkt = 1;
        }
    } else if (!switch_is_bt && switch_has_pkt && (hd_active_side[0] || hd_active_side[1]) &&
               now_ns - switch_last_send_ns >= 40000000ull) {
        memcpy(packet10, switch_last_pkt, sizeof packet10);
        send = 1;
    }
    if (send) {
        SDL_Joystick *joy = SDL_GetGamepadJoystick(pad);
        if (joy && SDL_SendJoystickEffect(joy, packet10, sizeof packet10))
            switch_last_send_ns = now_ns;
    }
}

static void pro2_send_silent(RenHdcPro2 *h, SDL_Gamepad *target_pad, int count) {
    if (!h || !target_pad || !SDL_GamepadConnected(target_pad) || !rh.pro2_silent_report) return;
    SDL_Joystick *joy = SDL_GetGamepadJoystick(target_pad);
    if (!joy) return;
    uint8_t pkt[RENHDRUM_PRO2_REPORT_SIZE];
    for (int i = 0; i < count; i++) {
        if (rh.pro2_silent_report(h, pkt) == RENHDRUM_OK)
            SDL_SendJoystickEffect(joy, pkt, sizeof pkt);
    }
}

static void pro2_hd_tick(uint64_t now_ns) {
    if (!pro2_engine || !pad || !rh.pro2_build_report) return;
    uint8_t pkt[RENHDRUM_PRO2_REPORT_SIZE];
    if (rh.pro2_build_report(pro2_engine, (int64_t)(now_ns / 1000u), pkt) == 1) {
        SDL_Joystick *joy = SDL_GetGamepadJoystick(pad);
        if (joy && SDL_SendJoystickEffect(joy, pkt, sizeof pkt)) {
            pro2_fails = 0;
        } else if (++pro2_fails >= 100) {
            rt_log("input: Switch 2 Pro Controller HD Rumble 2 writes failed (%s); falling back to standard rumble",
                   SDL_GetError());
            rh.pro2_destroy(pro2_engine);
            pro2_engine = NULL;
            pro2_last_push_ns = 0;
            pro2_fails = 0;
            plat_xchg32(&hd_pad_kind, HD_PAD_NONE);
        }
    }
}

static void xbox_hd_tick(uint64_t now_ns) {
    if (!xbox_rumble || !pad || !rh.xbox_rumble_tick) return;
    uint16_t motors[4];
    if (rh.xbox_rumble_tick(xbox_rumble, (int64_t)(now_ns / 1000u), motors) == 1) {
        if (!SDL_RumbleGamepad(pad, motors[0], motors[1], 2000) && rh.xbox_rumble_resend)
            rh.xbox_rumble_resend(xbox_rumble);
        uint16_t lt = rh_xbox_trig ? motors[2] : 0, rt = rh_xbox_trig ? motors[3] : 0;
        SDL_RumbleGamepadTriggers(pad, lt, rt, 200);
    }
}

static void steam_grip_mode_off(SDL_hid_device *hid, uint8_t format) {
    if (!hid) return;
    if (rh.valve_grip_mode_off) {
        uint8_t reports[RENHDRUM_VALVE_GRIP_MODE_REPORTS_SIZE];
        const uint8_t fmts[2] = {format, 0};
        for (int f = 0; f < 2; f++) {
            if (rh.valve_grip_mode_off(fmts[f], reports) == RENHDRUM_VALVE_GRIP_MODE_REPORT_COUNT) {
                SDL_hid_write(hid, reports, RENHDRUM_VALVE_GRIP_MODE_REPORT_SIZE);
                SDL_hid_write(hid, reports + RENHDRUM_VALVE_GRIP_MODE_REPORT_SIZE, RENHDRUM_VALVE_GRIP_MODE_REPORT_SIZE);
            }
        }
        return;
    }
    static const uint8_t channels[2] = {2, 5};
    const uint8_t fmts[2] = {format, 0};
    for (int f = 0; f < 2; f++)
        for (int i = 0; i < 2; i++) {
            uint8_t r[4] = {0x86, 1, channels[i], fmts[f]};
            SDL_hid_write(hid, r, sizeof r);
        }
}

static void steam_grip_tick(uint64_t now_ns) {
    if (!steam_dsp || !steam_hid || !rh.valve_grip_build_report || !steam_period_ns) return;
    if (now_ns < steam_next_ns) return;
    if (!steam_next_ns || now_ns - steam_next_ns > 100000000ull) {
        steam_next_ns = now_ns + steam_period_ns;
        steam_stalled = 1;
    } else {
        steam_next_ns += steam_period_ns;
    }
    uint8_t report[RENHDRUM_VALVE_GRIP_REPORT_SIZE];
    uint8_t mode_reports[RENHDRUM_VALVE_GRIP_MODE_REPORTS_SIZE];
    int32_t mode_count = 0;
    plat_mutex_lock(&dsp_lock);
    int32_t rc = rh.valve_grip_build_report(steam_dsp, steam_format, report);
    if (rc >= 0 && rh.valve_grip_mode_tick)
        mode_count = rh.valve_grip_mode_tick(steam_dsp, steam_format, now_ns, steam_stalled != 0, mode_reports);
    plat_mutex_unlock(&dsp_lock);
    if (rc < 0) return;

    steam_stalled = 0;
    if (mode_count == RENHDRUM_VALVE_GRIP_MODE_REPORT_COUNT) {
        for (int i = 0; i < mode_count; i++) {
            if (SDL_hid_write(steam_hid, mode_reports + i * RENHDRUM_VALVE_GRIP_MODE_REPORT_SIZE,
                              RENHDRUM_VALVE_GRIP_MODE_REPORT_SIZE) < 0) {
                steam_stalled = 1;
                steam_fails++;
            } else {
                steam_fails = 0;
            }
        }
    }
    if (rc == 1 || rc == RENHDRUM_VALVE_GRIP_SKIP) steam_last_active_ns = now_ns;
    if (rc != RENHDRUM_VALVE_GRIP_SKIP && steam_last_active_ns && now_ns - steam_last_active_ns < 100000000ull) {
        uint64_t t0 = plat_now_ns();
        int w = SDL_hid_write(steam_hid, report, sizeof report);
        uint64_t t1 = plat_now_ns();
        if (w < 0) {
            steam_stalled = 1;
            steam_fails++;
        } else {
            steam_fails = 0;
            if (t1 - t0 > steam_period_ns) steam_stalled = 1;
        }
    }
    if (steam_fails >= 100) {
        rt_log("input: Steam Controller (2026) grip HID write failed (%s); falling back to standard rumble", SDL_GetError());
        plat_mutex_lock(&dsp_lock);
        RenHdcDualSenseDsp *d = steam_dsp;
        steam_dsp = NULL;
        plat_mutex_unlock(&dsp_lock);
        rh.dualsense_dsp_destroy(d);
        steam_grip_mode_off(steam_hid, steam_format);
        SDL_hid_close(steam_hid);
        steam_hid = NULL;
        steam_format = 0;
        steam_period_ns = 0;
        steam_next_ns = 0;
        steam_last_active_ns = 0;
        steam_fails = 0;
        steam_stalled = 0;
        plat_xchg32(&hd_pad_kind, HD_PAD_NONE);
    }
}

static void haptics_main(void *arg) {
    (void)arg;
    for (;;) {
        if (input_hd_pad_kind() == HD_PAD_NONE) {
            plat_wait_ns(50000000ull);
            continue;
        }
        if (!plat_cas32(&haptics_work, 0, 0) && cfg_version() == rh_cfg_seen) {
            plat_wait_ns(10000000ull);
            continue;
        }
        uint64_t wait_ns = 10000000ull;
        int active = 0;
        int presets_idle = 0;
        plat_mutex_lock(&lock);
        if (pad && SDL_GamepadConnected(pad)) {
            renhdrum_sync_cfg();
            uint64_t now = plat_now_ns();
            int any_engine = dualsense_dsp || pad_ds5 || renhdrum_engine || pro2_engine || xbox_rumble || steam_dsp;
            if (any_engine) {
                for (int s = 0; s < 2; s++) {
                    if (hd_active_side[s] && now - hd_last_push_ns[s] > 250000000ull) {
                        hd_active_side[s] = 0;
                        game_hd_sample[s][0] = 0.0f; game_hd_sample[s][1] = 160.0f;
                        game_hd_sample[s][2] = 0.0f; game_hd_sample[s][3] = 320.0f;
                        if (pad_ds5) {
                            ds_tri_sample[s][0] = 0.0f; ds_tri_sample[s][1] = 160.0f;
                            ds_tri_sample[s][2] = 0.0f; ds_tri_sample[s][3] = 320.0f;
                            ds_tri_fresh[s] = 1;
                        }
                        if (!vcm_burst_kind) {
                            bool is_right = s == 1;
                            int64_t now_us = (int64_t)(now / 1000u);
                            if (dualsense_dsp)
                                dsp_push_target(dualsense_dsp, s, 0.0f, 160.0f, 0.0f, 320.0f, 0.0f, 160.0f, 0.0f, 320.0f);
                            if (steam_dsp)
                                dsp_push_target(steam_dsp, s, 0.0f, 160.0f, 0.0f, 320.0f, 0.0f, 160.0f, 0.0f, 320.0f);
                            if (renhdrum_engine) {
                                if (rh.engine_push_half_sample)
                                    rh.engine_push_half_sample(renhdrum_engine, now_us, is_right, 0.0f, 160.0f, 0.0f, 320.0f);
                                else
                                    rh.engine_push_sample(renhdrum_engine, now_us, 0.0f, 160.0f, 0.0f, 320.0f, 0.0f, 160.0f, 0.0f, 320.0f);
                            }
                            if (pro2_engine && rh.pro2_push_half_sample)
                                rh.pro2_push_half_sample(pro2_engine, now_us, is_right, 0.0f, 80.0f, 0.0f, 160.0f);
                            if (xbox_rumble && rh.xbox_rumble_push_half_sample)
                                rh.xbox_rumble_push_half_sample(xbox_rumble, now_us, is_right, 0.0f, 160.0f, 0.0f, 320.0f);
                        }
                    }
                }
                uint32_t gs_flags = 0;
                if (pad_ds5) {
                    gs_flags = dualsense_triggers_step(now);
                } else {
                    InputGameplayState gs;
                    input_gameplay_state(&gs);
                    gs_flags = gs.flags;
                    uint32_t gev = dualsense_in_nonplay(&gs) ? (input_take_gameplay_events(), 0u) : input_take_gameplay_events();
                    if (gev & INPUT_EVENT_BOW_BREAK) haptics_start_shatter_burst_locked(1, now);
                    else if (gev & INPUT_EVENT_SHIELD_BREAK) haptics_start_shatter_burst_locked(0, now);
                    else if (gev & INPUT_EVENT_FUSE_ATTACH)
                        haptics_start_fuse_attach_locked(gs.fuse_heavy,
                                                         gs.fuse_target == INPUT_FUSE_TARGET_SHIELD  ? 0
                                                         : gs.fuse_target == INPUT_FUSE_TARGET_ARROW ? 1
                                                                                                     : -1,
                                                         now);
                    else if (gev & INPUT_EVENT_BOW_FIRE)
                        haptics_start_bow_shot_locked(gs.bow_arrows > 0 ? gs.bow_arrows : 1, 1, now);
                }
                if (vcm_burst_kind) haptics_step_burst_locked(now);
                if (dualsense_dsp) {
                    if (ds_is_bt) dualsense_bt_tick(now);
                    else dualsense_maintain_audio(now);
                }
                if (renhdrum_engine) switch_hd_tick(now);
                if (pro2_engine) pro2_hd_tick(now);
                if (xbox_rumble) xbox_hd_tick(now);
                if (steam_dsp) steam_grip_tick(now);

                int usb_retry = dualsense_dsp && !ds_is_bt && !ds_audio_stream && ds_audio_tries < 10;
                int state_active = (gs_flags & (INPUT_PLAYER_BOW_HAND | INPUT_PLAYER_BOW_DRAWN | INPUT_PLAYER_BOW_USING |
                                                INPUT_PLAYER_BOW_CHARGING | INPUT_PLAYER_SHIELD_GUARD |
                                                INPUT_PLAYER_SHIELD_IMPACT | INPUT_PLAYER_SHIELD_SURF |
                                                INPUT_PLAYER_ABILITY | INPUT_PLAYER_FUSE_AIM)) != 0;
                int fast = vcm_burst_kind || hd_active_side[0] || hd_active_side[1] || ds_tri_valid[0] || ds_tri_valid[1] ||
                           ds_preset_active[0] || ds_preset_active[1] || ds_pulse_until_ms[0] || ds_pulse_until_ms[1] ||
                           state_active ||
                           (ds_is_bt && ((ds_bt_last_active_ns && now - ds_bt_last_active_ns < 2000000000ull) ||
                                         ds_bt_trigger_dirty)) ||
                           (pro2_engine && pro2_last_push_ns && now - pro2_last_push_ns < 2100000000ull) ||
                           (steam_last_active_ns && now - steam_last_active_ns < 100000000ull) ||
                           usb_retry;
                presets_idle = !fast && pad_ds5 && (ds_preset[0] != NULL || ds_preset[1] != NULL);
                active = fast || presets_idle;
                if (fast)
                    wait_ns = steam_dsp && steam_period_ns == RENHDRUM_VALVE_GRIP_PERIOD_NS_8K ? 2000000ull : 4000000ull;
                else if (presets_idle)
                    wait_ns = 20000000ull;   // 20 ms light poll keeps 500 ms TTL & menu release responsive at ~0% CPU
            }
        }
        if (!active) plat_xchg32(&haptics_work, 0);
        plat_mutex_unlock(&lock);
        plat_wait_ns(wait_ns);
    }
}

static void haptics_thread_start(void) {
    if (haptics_thread) return;
    if (plat_thread_spawn(haptics_main, NULL, "haptics", 0)) haptics_thread = 1;
}

static void renhdrum_close_pad(SDL_Gamepad *closing_pad) {
    for (int s = 0; s < 2; s++) {
        if (ds_tri[s] && rh.tri_trigger_destroy) rh.tri_trigger_destroy(ds_tri[s]);
        ds_tri[s] = NULL;
        ds_tri_valid[s] = 0;
        ds_tri_fresh[s] = 0;
        memset(ds_tri_sample[s], 0, sizeof ds_tri_sample[s]);
        memcpy(ds_tri_last[s], DS_OFF_EFFECT11, DS_EFFECT_BYTES);
        if (ds_preset[s] && rh.trigger_preset_destroy) rh.trigger_preset_destroy(ds_preset[s]);
        ds_preset[s] = NULL;
        ds_preset_active[s] = 0;
        ds_preset_id_sent[s] = 0;
        ds_preset_lvl_milli[s] = 0;
        ds_preset_set_ms[s] = 0;
        ds_pulse_until_ms[s] = 0;
        ds_pulse_kind[s] = DS_PULSE_NONE;
        memcpy(ds_preset_last[s], DS_OFF_EFFECT11, DS_EFFECT_BYTES);
        memcpy(ds_bt_effect[s], DS_OFF_EFFECT11, DS_EFFECT_BYTES);
        game_hd_sample[s][0] = 0.0f; game_hd_sample[s][1] = 160.0f;
        game_hd_sample[s][2] = 0.0f; game_hd_sample[s][3] = 320.0f;
    }
    pad_trig_down[0] = pad_trig_down[1] = 0;
    ds_bow_active = 0;
    ds_bow_lvl = 0.0f;
    ds_bow_scale = 0.0f;
    ds_was_nonplay = 0;
    ds_bow_fire_cd_ms = 0;
    ds_bow_recover_until_ms = 0;
    ds_fuse_aim_active = 0;
    ds_fuse_attach_cd_ms = 0;
    ds_zl_guard_latched = 0;
    ds_zl_guard_lvl = 0.0f;
    ds_zl_guard_hp_max = -1;
    ds_zl_guard_scale = 0.0f;
    ds_zl_impact_hold_until_ms = 0;
    ds_parry_pulse_cd_ms = 0;
    ds_zl_tri_mute_until_ms = 0;
    ds_zr_tri_mute_until_ms = 0;
    vcm_burst_kind = VCM_BURST_NONE;
    vcm_burst_side = -1;
    vcm_burst_arrows = 1;
    vcm_burst_heavy = 0;
    vcm_burst_start_ns = 0;
    dualsense_release_triggers(closing_pad);
    if (ds_speaker_on && closing_pad && SDL_GamepadConnected(closing_pad) && rh.hd_haptics_speaker_block) {
        uint8_t blk[RENHDRUM_DS5_EFFECTS_SIZE];
        if (rh.hd_haptics_speaker_block(0, blk) == RENHDRUM_OK)
            SDL_SendGamepadEffect(closing_pad, blk, sizeof blk);
    }
    ds_speaker_on = 0;
    if (ds_audio_stream) {
        SDL_AudioStream *s = ds_audio_stream;
        ds_audio_stream = NULL;
        SDL_PauseAudioStreamDevice(s);
        SDL_ClearAudioStream(s);
        SDL_DestroyAudioStream(s);
    }
    if (ds_init_audio) {
        SDL_QuitSubSystem(SDL_INIT_AUDIO);
        ds_init_audio = 0;
    }
    if (dualsense_dsp) {
        if (ds_hid && closing_pad && SDL_GamepadConnected(closing_pad)) {
            plat_mutex_lock(&dsp_lock);
            rh.dualsense_dsp_set_target(dualsense_dsp, 0.0f, 160.0f, 0.0f, 320.0f, 0.0f, 160.0f, 0.0f, 320.0f);
            if (ds_bt_report36 && rh.dualsense_dsp_build_bt36_report) {
                uint8_t report398[RENHDRUM_DS5_BT36_REPORT_SIZE];
                int32_t rc = rh.dualsense_dsp_build_bt36_report(dualsense_dsp, NULL, 0, report398);
                plat_mutex_unlock(&dsp_lock);
                if (rc == 1) SDL_hid_write(ds_hid, report398, sizeof report398);
            } else {
                uint8_t report142[RENHDRUM_DS5_BT_REPORT_SIZE];
                int32_t rc = rh.dualsense_dsp_build_bt_report(dualsense_dsp, RENHDRUM_DS5_BT_BUFFER_LENGTH_DEFAULT, report142);
                plat_mutex_unlock(&dsp_lock);
                if (rc >= 0) SDL_hid_write(ds_hid, report142, sizeof report142);
            }
        }
        if (ds_hid) {
            SDL_hid_close(ds_hid);
            ds_hid = NULL;
        }
        plat_mutex_lock(&dsp_lock);
        RenHdcDualSenseDsp *d = dualsense_dsp;
        dualsense_dsp = NULL;
        plat_mutex_unlock(&dsp_lock);
        rh.dualsense_dsp_destroy(d);
    }
    if (renhdrum_engine) {
        if (closing_pad && SDL_GamepadConnected(closing_pad)) {
            static const uint8_t neutral10[10] = {0x10, 0x00, 0x00, 0x01, 0x40, 0x40, 0x00, 0x01, 0x40, 0x40};
            SDL_Joystick *joy = SDL_GetGamepadJoystick(closing_pad);
            if (joy) SDL_SendJoystickEffect(joy, neutral10, sizeof neutral10);
        }
        rh.engine_destroy(renhdrum_engine);
        renhdrum_engine = NULL;
    }
    switch_is_bt = 0;
    switch_has_pkt = 0;
    switch_last_send_ns = 0;
    if (pro2_engine) {
        pro2_send_silent(pro2_engine, closing_pad, 3);
        if (rh.pro2_destroy) rh.pro2_destroy(pro2_engine);
        pro2_engine = NULL;
    }
    pro2_last_push_ns = 0;
    pro2_fails = 0;
    if (xbox_rumble) {
        if (closing_pad && SDL_GamepadConnected(closing_pad)) {
            SDL_RumbleGamepad(closing_pad, 0, 0, 0);
            SDL_RumbleGamepadTriggers(closing_pad, 0, 0, 0);
        }
        if (rh.xbox_rumble_destroy) rh.xbox_rumble_destroy(xbox_rumble);
        xbox_rumble = NULL;
    }
    if (steam_dsp) {
        plat_mutex_lock(&dsp_lock);
        RenHdcDualSenseDsp *d = steam_dsp;
        steam_dsp = NULL;
        plat_mutex_unlock(&dsp_lock);
        rh.dualsense_dsp_destroy(d);
    }
    if (steam_hid) {
        if (closing_pad && SDL_GamepadConnected(closing_pad)) steam_grip_mode_off(steam_hid, steam_format);
        SDL_hid_close(steam_hid);
        steam_hid = NULL;
    }
    pad_ds5 = 0;
    steam_format = 0;
    steam_period_ns = 0;
    steam_next_ns = 0;
    steam_last_active_ns = 0;
    steam_fails = 0;
    steam_stalled = 0;
    ds_is_bt = 0;
    ds_bt_report36 = 0;
    ds_bt_last_active_ns = 0;
    ds_bt_next_ns = 0;
    ds_audio_tries = 0;
    ds_audio_last_try_ns = 0;
    hd_active_side[0] = hd_active_side[1] = 0;
    hd_last_push_ns[0] = hd_last_push_ns[1] = 0;
    plat_xchg32(&haptics_work, 0);
}

static void renhdrum_open_pad(SDL_Gamepad *opened_pad) {
    renhdrum_close_pad(NULL);
    renhdrum_read_cfg();
    if (!opened_pad || steam_virtual(opened_pad)) {
        plat_xchg32(&hd_pad_kind, HD_PAD_NONE);
        return;
    }
    SDL_Joystick *joy = SDL_GetGamepadJoystick(opened_pad);
    if (!joy) {
        plat_xchg32(&hd_pad_kind, HD_PAD_NONE);
        return;
    }
    uint16_t vid = 0, pid = 0;
    raw_ids(SDL_GetGamepadID(opened_pad), &vid, &pid);
    if (!vid && !pid) {
        vid = SDL_GetJoystickVendor(joy);
        pid = SDL_GetJoystickProduct(joy);
    }
    if (!renhdrum_load()) {
        plat_xchg32(&hd_pad_kind, HD_PAD_NONE);
        return;
    }
    RenHdcDeviceInfo info = {.struct_size = sizeof(RenHdcDeviceInfo)};
    int has_info = rh.device_classify && rh.device_classify(vid, pid, &info) >= 0;
    if (has_info && (info.flags & RENHDRUM_DEVICE_NO_HD_WRITE)) {
        rt_log("input: %04x:%04x skipped by RenHDrum (%s)", vid, pid,
               rh.claim_status_text ? rh.claim_status_text(RENHDRUM_CLAIM_NO_HD_WRITE) : "no HD write");
        plat_xchg32(&hd_pad_kind, HD_PAD_NONE);
        return;
    }
    if (has_info && (info.flags & RENHDRUM_DEVICE_COMBINED_JOYCON)) {
        rt_log("input: combined virtual Joy-Con pair (%04x:%04x); using standard SDL rumble", vid, pid);
        plat_xchg32(&hd_pad_kind, HD_PAD_NONE);
        return;
    }

    SDL_JoystickConnectionState conn = SDL_GetJoystickConnectionState(joy);
    bool wireless = conn == SDL_JOYSTICK_CONNECTION_WIRELESS;
    int family = has_info ? info.family : RENHDRUM_FAMILY_NONE;

    if (family == RENHDRUM_FAMILY_DUALSENSE || family == RENHDRUM_FAMILY_DUALSENSE_EDGE ||
        (vid == 0x054C && (pid == 0x0CE6 || pid == 0x0DF2))) {
        pad_ds5 = 1;
        ds_is_bt = wireless ? 1 : 0;
        plat_xchg32(&hd_pad_kind, wireless ? HD_PAD_DUALSENSE_BT : HD_PAD_DUALSENSE_USB);
        haptics_thread_start();
        uint64_t now = plat_now_ns();
        if (rh_ds_on) {
            if (wireless) {
                ds_hid = dualsense_open_hid(joy, vid, pid);
                if (!ds_hid)
                    rt_log("input: Bluetooth DualSense HID device not opened (%s); standard SDL rumble", SDL_GetError());
            }
            if (!wireless || ds_hid) {
                bool crisp = (wireless ? rh_ds_bt_crisp : rh_ds_crisp) != 0;
                RenHdcDualSenseDsp *dsp = rh.dualsense_dsp_create(rh_ds_vol, crisp);
                if (dsp) {
                    plat_mutex_lock(&dsp_lock);
                    dualsense_dsp = dsp;
                    plat_mutex_unlock(&dsp_lock);
                    SDL_RumbleGamepad(opened_pad, 0, 0, 0);
                    if (ds_is_bt) {
                        dualsense_sync_hd_haptics();
                    } else {
                        dualsense_maintain_audio(now);
                        if (!ds_audio_stream) plat_xchg32(&haptics_work, 1);
                    }
                    rt_log("input: RenHDrum DualSense haptics active (%s, volume %d%%, crisp %s, hd_haptics %s)",
                           ds_is_bt ? (ds_bt_report36 ? "Bluetooth report 0x36" : "Bluetooth report 0x32")
                                    : "USB 48 kHz 4-channel VCM",
                           rh_ds_vol, crisp ? "on" : "off", rh_ds_hd_haptics ? "on" : "off");
                } else if (ds_hid) {
                    SDL_hid_close(ds_hid);
                    ds_hid = NULL;
                }
            }
        } else {
            rt_log("input: DualSense haptics off (TOTK_DUALSENSE_HAPTICS=off); using standard SDL rumble");
        }
        dualsense_sync_triggers(now);
        dualsense_triggers_step(now);
    } else if (family == RENHDRUM_FAMILY_SWITCH2 || (vid == RENHDRUM_PRO2_VID && pid == RENHDRUM_PRO2_PID)) {
        if (!rh.pro2_create || !rh.pro2_destroy || !rh.pro2_push_half_sample ||
            !rh.pro2_build_report || !rh.pro2_silent_report) {
            rt_log("input: Switch 2 Pro Controller exports missing in renhdrum; using standard SDL rumble");
            plat_xchg32(&hd_pad_kind, HD_PAD_NONE);
            return;
        }
        plat_xchg32(&hd_pad_kind, HD_PAD_SWITCH2_USB);
        haptics_thread_start();
        if (!rh_hd_on) {
            rt_log("input: Switch 2 Pro HD Rumble off (TOTK_HD_RUMBLE=0); using standard SDL rumble");
            return;
        }
        RenHdcPro2 *p2 = rh.pro2_create(0);
        if (!p2) return;
        uint8_t probe[RENHDRUM_PRO2_REPORT_SIZE];
        if (rh.pro2_silent_report(p2, probe) != RENHDRUM_OK ||
            !SDL_SendJoystickEffect(joy, probe, sizeof probe)) {
            rh.pro2_destroy(p2);
            rt_log("input: Switch 2 Pro Controller refused raw HD Rumble 2 report (%s); using standard SDL rumble",
                   SDL_GetError());
            return;
        }
        pro2_engine = p2;
        pro2_fails = 0;
        pro2_last_push_ns = 0;
        SDL_RumbleGamepad(opened_pad, 0, 0, 0);
        rt_log("input: RenHDrum Switch 2 Pro Controller HD Rumble 2 active (USB)");
    } else if (family == RENHDRUM_FAMILY_SWITCH1 ||
               (vid == 0x057E && (pid == 0x2009 || pid == 0x2006 || pid == 0x2007))) {
        plat_xchg32(&hd_pad_kind, wireless ? HD_PAD_SWITCH_BT : HD_PAD_SWITCH_USB);
        haptics_thread_start();
        if (!rh_hd_on) {
            rt_log("input: Switch HD rumble off (TOTK_HD_RUMBLE=0); using standard SDL rumble");
            return;
        }
        bool is_pro = pid == 0x2009;
        renhdrum_engine = rh.engine_create(wireless, is_pro);
        if (!renhdrum_engine) return;
        switch_is_bt = wireless ? 1 : 0;
        switch_has_pkt = 0;
        switch_last_send_ns = 0;
        RenHdcSettings settings = renhdrum_make_settings();
        rh.engine_apply_settings(renhdrum_engine, &settings);
        rt_log("input: RenHDrum Switch HD rumble active (%s, %s)",
               is_pro ? "Pro Controller" : "Joy-Con", wireless ? "Bluetooth" : "USB");
    } else if ((family == RENHDRUM_FAMILY_XBOX || vid == 0x045E ||
                SDL_GetGamepadType(opened_pad) == SDL_GAMEPAD_TYPE_XBOXONE) &&
               (vid == 0x045E || SDL_GetGamepadType(opened_pad) == SDL_GAMEPAD_TYPE_XBOXONE)) {
        if (!rh.xbox_rumble_create || !rh.xbox_rumble_push_half_sample || !rh.xbox_rumble_tick) {
            plat_xchg32(&hd_pad_kind, HD_PAD_NONE);
            return;
        }
        bool xbox_bt = conn == SDL_JOYSTICK_CONNECTION_WIRELESS ? true
                     : conn == SDL_JOYSTICK_CONNECTION_WIRED    ? false
                     : !(pid == 0x02D1 || pid == 0x02DD || pid == 0x02E3 || pid == 0x02EA || pid == 0x02FF ||
                         pid == 0x0B00 || pid == 0x0B0A || pid == 0x0B12);
        plat_xchg32(&hd_pad_kind, xbox_bt ? HD_PAD_XBOX_BT : HD_PAD_XBOX_USB);
        haptics_thread_start();
        if (!rh_xbox_on) {
            rt_log("input: Xbox One Rumble off (TOTK_XBOX_RUMBLE=0); using standard SDL rumble");
            return;
        }
        xbox_rumble = rh.xbox_rumble_create(xbox_bt);
        if (!xbox_rumble) return;
        rt_log("input: RenHDrum Xbox One Rumble active (%s, triggers %s)",
               xbox_bt ? "Bluetooth" : "USB", rh_xbox_trig ? "on" : "off");
    } else if (family == RENHDRUM_FAMILY_STEAM ||
               (vid == 0x28DE && (pid == 0x1302 || pid == 0x1303 || pid == 0x1304))) {
        int is_wireless = pid != 0x1302;
        plat_xchg32(&hd_pad_kind, is_wireless ? HD_PAD_STEAM_BT : HD_PAD_STEAM_USB);
        haptics_thread_start();
        if (!rh_steam_on) {
            rt_log("input: Steam Controller (2026) HD Rumble off (TOTK_STEAM_RUMBLE=0); using standard SDL rumble");
            return;
        }
        if ((!rh.valve_grip_dsp_create_ex && !rh.valve_grip_dsp_create) || !rh.valve_grip_build_report) {
            rt_log("input: Steam Controller (2026) grip functions missing in renhdrum; using standard SDL rumble");
            return;
        }
        if (SDL_GetGamepadSteamHandle(opened_pad) != 0) {
            rt_log("input: Steam Input virtual pad active; skipping raw Steam Controller (2026) grip HID");
            return;
        }
#ifndef _WIN32
        if (pid == 0x1303) {
            rt_log("input: Steam Controller (2026) Bluetooth grip streaming requires Windows; using standard rumble");
            return;
        }
#endif
        const char *path = SDL_GetGamepadPath(opened_pad);
        if (!path || !*path) path = SDL_GetJoystickPath(joy);
        if (!path || !*path) return;
        steam_hid = SDL_hid_open_path(path);
        if (!steam_hid) {
            rt_log("input: SDL_hid_open_path failed for Steam Controller (2026) (%s); falling back to standard rumble",
                   SDL_GetError());
            return;
        }
        steam_format = (has_info && info.steam_grip_format) ? (uint8_t)info.steam_grip_format
                     : pid == 0x1302                        ? RENHDRUM_VALVE_GRIP_FORMAT_MULAW_8K
                                                            : RENHDRUM_VALVE_GRIP_FORMAT_MULAW_4K;
        steam_period_ns = steam_format == RENHDRUM_VALVE_GRIP_FORMAT_MULAW_8K
                              ? RENHDRUM_VALVE_GRIP_PERIOD_NS_8K
                              : RENHDRUM_VALVE_GRIP_PERIOD_NS_4K;
        RenHdcDualSenseDsp *dsp = rh.valve_grip_dsp_create_ex
                                      ? rh.valve_grip_dsp_create_ex(rh_steam_vol, rh_steam_crisp != 0, true)
                                      : rh.valve_grip_dsp_create(rh_steam_vol, rh_steam_crisp != 0);
        if (!dsp) {
            SDL_hid_close(steam_hid);
            steam_hid = NULL;
            steam_format = 0;
            steam_period_ns = 0;
            return;
        }
        plat_mutex_lock(&dsp_lock);
        steam_dsp = dsp;
        plat_mutex_unlock(&dsp_lock);
        SDL_RumbleGamepad(opened_pad, 0, 0, 0);
        rt_log("input: RenHDrum Steam Controller (2026) grip HD Rumble active (%s, volume %d%%, crisp %s)",
               pid == 0x1302 ? "USB 8 kHz" : pid == 0x1304 ? "Wireless dongle 4 kHz" : "Bluetooth 4 kHz",
               rh_steam_vol, rh_steam_crisp ? "on" : "off");
    } else {
        plat_xchg32(&hd_pad_kind, HD_PAD_NONE);
    }
}

static void renhdrum_sync_cfg(void) {
    if (cfg_version() == rh_cfg_seen) return;
    int was_hd_on = rh_hd_on, was_bt_level = rh_bt_level, was_hd_crisp = rh_hd_crisp, was_hd_bt_crisp = rh_hd_bt_crisp;
    int was_ds_on = rh_ds_on, was_ds_hd = rh_ds_hd_haptics, was_ds_vol = rh_ds_vol, was_ds_crisp = rh_ds_crisp,
        was_ds_bt_crisp = rh_ds_bt_crisp, was_ds_tlvl = rh_ds_trig_lvl, was_ds_trig_vib = rh_ds_trig_vib;
    int was_xbox_on = rh_xbox_on, was_xbox_trig = rh_xbox_trig;
    int was_steam_on = rh_steam_on, was_steam_vol = rh_steam_vol, was_steam_crisp = rh_steam_crisp;
    renhdrum_read_cfg();
    int kind = (int)plat_cas32(&hd_pad_kind, 0, 0);
    uint64_t now = plat_now_ns();
    if (kind == HD_PAD_DUALSENSE_USB || kind == HD_PAD_DUALSENSE_BT) {
        if (rh_ds_on != was_ds_on) {
            renhdrum_open_pad(pad);
            return;
        }
        if (dualsense_dsp) {
            int crisp = ds_is_bt ? rh_ds_bt_crisp : rh_ds_crisp;
            int was_crisp = ds_is_bt ? was_ds_bt_crisp : was_ds_crisp;
            if (rh_ds_vol != was_ds_vol || crisp != was_crisp) {
                RenHdcDualSenseDsp *new_dsp = rh.dualsense_dsp_create(rh_ds_vol, crisp != 0);
                if (new_dsp) {
                    if (rh.dualsense_dsp_set_speaker)
                        rh.dualsense_dsp_set_speaker(new_dsp, (ds_speaker_on || (ds_is_bt && ds_bt_report36))
                                                                  ? RENHDRUM_HD_HAPTICS_SPEAKER_PERCENT
                                                                  : 0);
                    plat_mutex_lock(&dsp_lock);
                    RenHdcDualSenseDsp *old = dualsense_dsp;
                    dualsense_dsp = new_dsp;
                    plat_mutex_unlock(&dsp_lock);
                    if (old) rh.dualsense_dsp_destroy(old);
                }
            }
            if (rh_ds_hd_haptics != was_ds_hd) {
                dualsense_sync_hd_haptics();
                if (ds_is_bt)
                    rt_log("input: DualSense Bluetooth mode switched to report %s",
                           ds_bt_report36 ? "0x36 (HD Haptics)" : "0x32");
            }
        }
        if (rh_ds_trig_lvl != was_ds_tlvl || rh_ds_trig_vib != was_ds_trig_vib) {
            dualsense_sync_triggers(now);
            dualsense_triggers_step(now);
        }
    } else if (kind == HD_PAD_SWITCH2_USB) {
        if (rh_hd_on != was_hd_on) {
            if (!rh_hd_on) {
                renhdrum_close_pad(pad);
                plat_xchg32(&hd_pad_kind, HD_PAD_SWITCH2_USB);
            } else {
                renhdrum_open_pad(pad);
            }
        }
    } else if (kind == HD_PAD_SWITCH_USB || kind == HD_PAD_SWITCH_BT) {
        if (rh_hd_on != was_hd_on) {
            if (!rh_hd_on) {
                renhdrum_close_pad(pad);
                plat_xchg32(&hd_pad_kind, kind);
            } else {
                renhdrum_open_pad(pad);
            }
        } else if (renhdrum_engine &&
                   (rh_bt_level != was_bt_level || rh_hd_crisp != was_hd_crisp || rh_hd_bt_crisp != was_hd_bt_crisp)) {
            RenHdcSettings settings = renhdrum_make_settings();
            rh.engine_apply_settings(renhdrum_engine, &settings);
        }
    } else if (kind == HD_PAD_XBOX_USB || kind == HD_PAD_XBOX_BT) {
        if (rh_xbox_on != was_xbox_on) {
            if (!rh_xbox_on) {
                renhdrum_close_pad(pad);
                plat_xchg32(&hd_pad_kind, kind);
            } else {
                renhdrum_open_pad(pad);
            }
        } else if (!rh_xbox_trig && was_xbox_trig && pad) {
            SDL_RumbleGamepadTriggers(pad, 0, 0, 0);
        }
    } else if (kind == HD_PAD_STEAM_USB || kind == HD_PAD_STEAM_BT) {
        if (rh_steam_on != was_steam_on) {
            if (!rh_steam_on) {
                renhdrum_close_pad(pad);
                plat_xchg32(&hd_pad_kind, kind);
            } else {
                renhdrum_open_pad(pad);
            }
        } else if (steam_dsp && (rh_steam_vol != was_steam_vol || rh_steam_crisp != was_steam_crisp)) {
            RenHdcDualSenseDsp *new_dsp = rh.valve_grip_dsp_create_ex
                                              ? rh.valve_grip_dsp_create_ex(rh_steam_vol, rh_steam_crisp != 0, true)
                                              : rh.valve_grip_dsp_create(rh_steam_vol, rh_steam_crisp != 0);
            if (new_dsp) {
                plat_mutex_lock(&dsp_lock);
                RenHdcDualSenseDsp *old = steam_dsp;
                steam_dsp = new_dsp;
                plat_mutex_unlock(&dsp_lock);
                if (old) rh.dualsense_dsp_destroy(old);
            }
        }
    }
}

void input_haptics_stop(void) {
    plat_mutex_lock(&lock);
    plat_xchg32(&rumble_ready, 0);
    rumble_cancel();
    renhdrum_close_pad(pad);
    if (pad) {
        SDL_CloseGamepad(pad);
        pad = NULL;
    }
    plat_mutex_unlock(&lock);
}

static int has_motion(SDL_Gamepad *g) {
    return SDL_GamepadHasSensor(g, SDL_SENSOR_GYRO) && SDL_GamepadHasSensor(g, SDL_SENSOR_ACCEL);
}

// A gamepad Steam did not hide is connected (Steam's virtual pad, or another controller).
static int unhidden_pad_present(void) {
    int n = 0, found = 0;
    SDL_JoystickID *ids = SDL_GetGamepads(&n);
    for (int i = 0; ids && i < n && !found; i++) found = !steam_hidden_id(ids[i]);
    SDL_free(ids);
    return found;
}

// Open the first gamepad when none is open or the open one went away; logs once per change. A controller Steam hid
// (steam_hidden) is taken only when no other gamepad is there, e.g. while Steam's virtual pad is not up yet, and gives
// way to the virtual pad once it is (pad_physical looks again every RESCAN_MS while pad_hidden): otherwise Steam's
// remapping would be lost for the session. The hidden controller then stays open for its sensors (motion_extra), so
// its bias and orientation go on.
static void scan_pads(void) {
    if (pad && SDL_GamepadConnected(pad)) {
        if (!pad_hidden || !unhidden_pad_present()) return;
        rt_log("input: Steam Input's virtual gamepad is up: buttons move to it from \"%s\"", SDL_GetGamepadName(pad));
        renhdrum_close_pad(pad);
        plat_xchg32(&hd_pad_kind, HD_PAD_NONE);
        if (!motion_extra && has_motion(pad)) motion_extra = pad;
        else SDL_CloseGamepad(pad);
        pad = NULL;
        pad_hidden = 0;
        plat_xchg32(&rumble_ready, 0);
        rumble_cancel();
    }
    if (pad) {
        plat_xchg32(&rumble_ready, 0);
        rumble_cancel();
        renhdrum_close_pad(pad);
        plat_xchg32(&hd_pad_kind, HD_PAD_NONE);
        SDL_CloseGamepad(pad); pad = NULL; sensor_pad = 0; sensor_ok = 0;
        // Its bias and an attempt collecting from it go with it; the next pad gets its own in pad_bias_select.
        motion_bias_reset(motion_global());
        calib_pad_name[0] = 0;
        plat_xchg32(&pad_layout_shown, -1);
        for (int i = 0; i < 4; i++) plat_xchg32(&pad_labels[i], PAD_LABEL_NONE);
        rt_log("input: gamepad disconnected");
    }
    int n = 0;
    SDL_JoystickID *ids = SDL_GetGamepads(&n);
    for (int pass = 0; pass < 2 && !pad; pass++)
        for (int i = 0; ids && i < n && !pad; i++)
            if (steam_hidden_id(ids[i]) == pass) {
                // The controller motion_source holds for its sensors serves as the pad too: one open handle
                if (motion_extra && SDL_GetGamepadID(motion_extra) == ids[i]) { pad = motion_extra; motion_extra = NULL; }
                else pad = SDL_OpenGamepad(ids[i]);
            }
    SDL_free(ids);
    if (!pad) return;
    pad_hidden = steam_hidden_n && steam_hidden_id(SDL_GetGamepadID(pad));
    pad_rumble = SDL_GetBooleanProperty(SDL_GetGamepadProperties(pad), SDL_PROP_GAMEPAD_CAP_RUMBLE_BOOLEAN, false);
    plat_xchg32(&rumble_ready, pad_rumble);
    pad_east_a = SDL_GetGamepadButtonLabel(pad, SDL_GAMEPAD_BUTTON_EAST) == SDL_GAMEPAD_BUTTON_LABEL_A;
    for (int i = 0; i < 4; i++) {
        SDL_GamepadButtonLabel lb = SDL_GetGamepadButtonLabel(pad, pad_sdl[PAD_SOUTH + i]);
        plat_xchg32(&pad_labels[i], lb == SDL_GAMEPAD_BUTTON_LABEL_A          ? PAD_LABEL_A
                                            : lb == SDL_GAMEPAD_BUTTON_LABEL_B        ? PAD_LABEL_B
                                            : lb == SDL_GAMEPAD_BUTTON_LABEL_X        ? PAD_LABEL_X
                                            : lb == SDL_GAMEPAD_BUTTON_LABEL_Y        ? PAD_LABEL_Y
                                            : lb == SDL_GAMEPAD_BUTTON_LABEL_CROSS    ? PAD_LABEL_CROSS
                                            : lb == SDL_GAMEPAD_BUTTON_LABEL_CIRCLE   ? PAD_LABEL_CIRCLE
                                            : lb == SDL_GAMEPAD_BUTTON_LABEL_SQUARE   ? PAD_LABEL_SQUARE
                                            : lb == SDL_GAMEPAD_BUTTON_LABEL_TRIANGLE ? PAD_LABEL_TRIANGLE
                                                                                      : PAD_LABEL_NONE);
    }
    pad_layout = -1;
    int motion = SDL_GamepadHasSensor(pad, SDL_SENSOR_GYRO) && SDL_GamepadHasSensor(pad, SDL_SENSOR_ACCEL);
    uint16_t rv, rp;
    raw_ids(SDL_GetGamepadID(pad), &rv, &rp);
    rt_log("input: gamepad \"%s\" %04x:%04x%s (%s, %s, east button %s)", SDL_GetGamepadName(pad), rv, rp,
           steam_virtual(pad) ? " Steam Input" : "", pad_rumble ? "rumble" : "no rumble",
           motion ? "gyro and accelerometer" : "no motion sensors", pad_east_a ? "labelled A" : "not labelled A");
    renhdrum_open_pad(pad);
}

// Under lock: the layout of the open gamepad, picked again when a setting or the gamepad changed; logs each change.
static int pad_layout_get(void) {
    unsigned ver = cfg_version();
    if (pad_layout >= 0 && ver == pad_layout_seen) return pad_layout;
    pad_layout_seen = ver;
    int was = pad_layout;
    const char *set = cfg_value("TOTK_PAD_LAYOUT");
    pad_layout = input_pad_layout_pick(set, pad_east_a);
    if (pad_layout != was)
        rt_log("input: gamepad layout %s (pad_layout = %s)", pad_layout == PAD_LAYOUT_XBOX ? "xbox" : "nintendo", set);
    plat_xchg32(&pad_layout_shown, pad_layout);
    return pad_layout;
}

// The TOTK_BIND_* values last applied, one per line; the tables are built again when one changes (the menu's remapping rows write
// them while the game runs). Under lock.
static unsigned binds_seen = ~0u;
static char binds_applied[4096];

static void binds_refresh(void) {
    unsigned v = cfg_version();
    if (v == binds_seen) return;
    binds_seen = v;
    char now[sizeof binds_applied];
    size_t len = 0;
    for (int a = 0; a < ACTION_COUNT; a++) {
        char var[32];
        snprintf(var, sizeof var, "TOTK_BIND_%s", input_action_name(a));
        const char *s = cfg_get(var);
        len += (size_t)snprintf(now + len, len < sizeof now ? sizeof now - len : 0, "%s\n", s ? s : "");
    }
    if (!strcmp(now, binds_applied)) return;
    memcpy(binds_applied, now, sizeof now);
    input_map_configure();
}

// TOTK_TEST_PAD=<lx>,<ly>,<rx>,<ry> (test runs): an SDL virtual gamepad whose sticks rest at these raw SDL axis values
// (-32768..32767, down is +y), attached before the first scan so it is the gamepad the game reads: drift and full
// deflection go through the same mapping and dead zone as a real pad.
// TOTK_TEST_PAD_RUMBLE_MS=<n>: the test gamepad has rumble and each write to it takes n ms (a slow Bluetooth HID write),
// to show that input_rumble does not wait for it. Read with cfg_get, as TOTK_TEST_PAD is: a test variable has no row in
// the settings table, and cfg_int stops the game on a name without one.
static int test_pad_rumble_ms(void) {
    const char *e = cfg_get("TOTK_TEST_PAD_RUMBLE_MS");
    return e ? atoi(e) : 0;
}

static bool test_pad_rumble(void *userdata, Uint16 low, Uint16 high) {
    (void)userdata; (void)low; (void)high;
    plat_wait_ns((uint64_t)test_pad_rumble_ms() * 1000000ull);
    return true;
}

static void test_pad_attach(void) {
    static SDL_Joystick *joy;   // kept open: a virtual joystick's axes are set through an open handle
    const char *e = cfg_get("TOTK_TEST_PAD");
    int v[4];
    if (!e || !*e) return;
    if (sscanf(e, "%d,%d,%d,%d", &v[0], &v[1], &v[2], &v[3]) != 4) {
        rt_log("input: TOTK_TEST_PAD=%s is not <lx>,<ly>,<rx>,<ry>; no test gamepad", e);
        return;
    }
    SDL_VirtualJoystickDesc d;
    SDL_INIT_INTERFACE(&d);
    d.type = SDL_JOYSTICK_TYPE_GAMEPAD;
    d.naxes = SDL_GAMEPAD_AXIS_COUNT;
    d.nbuttons = SDL_GAMEPAD_BUTTON_COUNT;
    d.name = "TotK test gamepad";
    if (test_pad_rumble_ms() > 0) d.Rumble = test_pad_rumble;
    SDL_JoystickID id = SDL_AttachVirtualJoystick(&d);
    joy = id ? SDL_OpenJoystick(id) : NULL;
    if (!joy) {
        rt_log("input: test gamepad not attached (%s)", SDL_GetError());
        return;
    }
    static const SDL_GamepadAxis axes[4] = {SDL_GAMEPAD_AXIS_LEFTX, SDL_GAMEPAD_AXIS_LEFTY, SDL_GAMEPAD_AXIS_RIGHTX,
                                            SDL_GAMEPAD_AXIS_RIGHTY};
    for (int i = 0; i < 4; i++)
        SDL_SetJoystickVirtualAxis(joy, axes[i], (Sint16)(v[i] < -32768 ? -32768 : v[i] > 32767 ? 32767 : v[i]));
    rt_log("input: test gamepad attached, sticks at %d,%d %d,%d", v[0], v[1], v[2], v[3]);
}

static void start(void) {
    binds_refresh();
    const char *e = cfg_get("TOTK_INPUT");
    if (e && !strcmp(e, "none")) { state = -1; rt_log("input: disabled (TOTK_INPUT=none)"); return; }
    steam_reveal();
    // SDL drops gamepad button presses and stick movements (and leaves the polled state unchanged) while its own
    // window lacks keyboard focus (SDL_PrivateJoystickShouldIgnoreEvent in SDL_joystick.c; centring and releases
    // pass). That applies where the window is SDL's (Linux); the Win32 window on Windows is not an SDL window. The
    // game keeps running out of focus by default (TOTK_ASSUME_FOCUS, ov_system.c oe_set_focus), so the gamepad has to
    // keep working there (#971). With the setting off the game's main thread waits while unfocused and reads no input,
    // so the hint can stay on for the whole run. A game Steam started is the exception (input_pad_background_pick):
    // Steam's overlay and menus take the focus while they are open, and the presses meant for them reached the game
    // too (#1462). Steam sets SteamGameId for its own games and for non-Steam shortcuts, SteamOverlayGameId with the
    // overlay. TOTK_PAD_BACKGROUND = 1 or 0 decides it either way. On Windows the game window is not SDL's, so SDL never
    // drops events for focus there and the Steam check is left out: the hint stays as it was.
#ifdef _WIN32
    int under_steam = 0;
#else
    const char *gid = getenv("SteamGameId"), *ogid = getenv("SteamOverlayGameId");
    int under_steam = (gid && *gid) || (ogid && *ogid);
#endif
    const char *bg = cfg_value("TOTK_PAD_BACKGROUND");
    if (input_pad_background_pick(bg, under_steam)) SDL_SetHint(SDL_HINT_JOYSTICK_ALLOW_BACKGROUND_EVENTS, "1");
    else
        rt_log("input: the gamepad pauses while the window has no focus (%s)",
               strcmp(bg, "0") ? "Steam started the game; pad_background = 1 keeps it" : "pad_background = 0");
    if ((cfg_bool("TOTK_XBOX_RUMBLE") && cfg_bool("TOTK_XBOX_TRIGGERS") && renhdrum_load()) ||
        cfg_bool("TOTK_RUMBLE_TRIGGERS"))
        SDL_SetHint(SDL_HINT_JOYSTICK_RAWINPUT, "1");
    if (!SDL_Init(SDL_INIT_GAMEPAD)) { state = -1; rt_log("input: SDL gamepad init failed (%s), keyboard only", SDL_GetError()); }
    else state = 1;
    if (state == 1) test_pad_attach();
    if (state == 1) {
        scan_pads();
        if (!pad) rt_log("input: no gamepad (keyboard only until one is connected)");
    }
    if (state == -1) state = 2;   // keyboard only
}

static void stick_bits(uint64_t *b, int32_t x, int32_t y, int first) {
    if (x < -STICK_DIR) *b |= 1ull << (first + 0);
    if (y > STICK_DIR) *b |= 1ull << (first + 1);
    if (x > STICK_DIR) *b |= 1ull << (first + 2);
    if (y < -STICK_DIR) *b |= 1ull << (first + 3);
}

static void pick(int32_t *x, int32_t *y, int32_t kx, int32_t ky) {
    int64_t a = (int64_t)*x * *x + (int64_t)*y * *y, b = (int64_t)kx * kx + (int64_t)ky * ky;
    if (b > a) { *x = kx; *y = ky; }
}

// The shake key (B_SHAKE): the game detaches a part fused to what Ultrahand holds when the right stick swings left and
// right a few times. A press swings it for SHAKE_NS, holding keeps it swinging; each side lasts SHAKE_SIDE_NS, two
// frames at the game's 30 fps, so every side is read even at 20 fps. Returns the stick x, 0 while not shaking.
// Under lock.
#define SHAKE_NS 800000000ull
#define SHAKE_SIDE_NS 66666667ull
static int32_t shake_stick(int held) {
    static int was;
    static uint64_t from, until;
    uint64_t now = plat_now_ns();
    if (held && !was && now >= until) from = now;
    if (held && !was) until = now + SHAKE_NS;
    if (held && until < now) until = now;
    was = held;
    if (now >= until && !held) return 0;
    return (now - from) / SHAKE_SIDE_NS % 2 ? STICK_MAX : -STICK_MAX;
}

// The scroll wheel (ikb_wheel_take, and an input script's WHEEL lines) as the stick a gamepad player would move:
//  - on the Purah Pad's map it zooms: the right stick's y, away from the player zooming in;
//  - while a D-pad strip (weapons, shields, bows, materials) is held open it steps the choice: the right stick's x, away
//    from the player to the left, towards the player to the right;
//  - in a menu with the game's focus box (the inventory, shops, Options, the save list; menu_cursor_menu) it steps the
//    focus: the left stick's y, away from the player up;
//  - in the Purah Pad's camera (menu_cursor_camera) it zooms: the D-pad's up (away from the player, in) or down, the
//    buttons its guide shows for the zoom.
// Each notch is a full-tilt pulse with neutral after it (wheel_timing), so the game sees one notch as one step, and a
// fast scroll's notches wait their turn (at most WHEEL_QUEUE); a turn the other way drops them. A strip's pulse is the
// mouse's (input_direct_mouse_row: 32 ms each way); a menu takes the stick on its own update, a frame of the game's
// 30 Hz or less, so its pulse covers two. Elsewhere, and while the settings menu is open, the notches are dropped.
enum { WHEEL_NONE, WHEEL_MAP, WHEEL_STRIP, WHEEL_MENU, WHEEL_CAMERA };
static const struct { uint64_t pulse_ns, gap_ns; } wheel_timing[] = {
    [WHEEL_MAP] = {100000000ull, 50000000ull}, [WHEEL_STRIP] = {32000000ull, 32000000ull},
    [WHEEL_MENU] = {70000000ull, 50000000ull}, [WHEEL_CAMERA] = {100000000ull, 50000000ull}};
#define WHEEL_QUEUE 4
#define WHEEL_GAP_NS 300000000ull   // a menu's focus gap (a tab switch): queued notches wait this long for its next screen

// The stick value for this poll at the place `where` (WHEEL_*): -STICK_MAX, 0 or STICK_MAX. Under lock.
static int32_t wheel_stick(int32_t notches, int where) {
    static int32_t queued, dir;
    static int place;
    static uint64_t until, none_since;   // until: the end of the pulse (dir != 0) or of the neutral after it
    uint64_t now = plat_now_ns();
    if (where == WHEEL_NONE) {
        if (!none_since) none_since = now;
        if (now - none_since > WHEEL_GAP_NS) queued = 0, place = WHEEL_NONE;
        dir = 0;
        return 0;
    }
    none_since = 0;
    if (where != place) queued = dir = 0, until = 0, place = where;
    if (notches) {
        if (queued && (notches > 0) != (queued > 0)) queued = 0;
        queued += notches;
        queued = queued > WHEEL_QUEUE ? WHEEL_QUEUE : queued < -WHEEL_QUEUE ? -WHEEL_QUEUE : queued;
    }
    if (dir) {
        if (now < until) return dir * STICK_MAX;
        dir = 0, until = now + wheel_timing[where].gap_ns;
        return 0;
    }
    if (now < until || !queued) return 0;
    dir = queued > 0 ? 1 : -1;
    queued -= dir;
    until = now + wheel_timing[where].pulse_ns;
    return dir * STICK_MAX;
}

// After the keys, the gamepad and the script: where the wheel goes this poll (b holds the script's D-pad too, so a
// scripted strip takes scripted notches). Under lock.
static void wheel_route(uint64_t *bp, int32_t sl[2], int32_t sr[2]) {
    uint64_t b = *bp;
    int32_t real = state > 0 ? ikb_wheel_take() : 0, notches = real + script_wheel;   // the script's under TOTK_INPUT=none too
    script_wheel = 0;
    if (menu_is_open()) notches = 0;
    if (real && notches) {
        __atomic_store_n(&g_kbm_last, 1, __ATOMIC_RELAXED);   // the pointer comes to a menu the wheel turns in
        rec_wheel(real);
    }
    // A strip is its D-pad direction held with its screen open; with the menu cursor off (the screens not read,
    // menu_cursor_shortcut -1) the buttons alone decide, as for the mouse's selectors
    int sc = b & (1ull << B_UP | 1ull << B_LEFT | 1ull << B_RIGHT) && !(b & 1ull << B_L) ? menu_cursor_shortcut() : 0;
    int strip = sc == -1 || sc == 1 || (sc == 0 && menu_cursor_strip());
    int where = menu_cursor_map()      ? WHEEL_MAP
                : strip                ? WHEEL_STRIP
                : menu_cursor_camera() ? WHEEL_CAMERA
                : menu_cursor_menu()   ? WHEEL_MENU
                                       : WHEEL_NONE;
    if (where == WHEEL_MAP && gameplay_tweaks_map_zoom()) where = WHEEL_NONE;
    else if (where == WHEEL_STRIP && gameplay_tweaks_strip_wheel(b)) where = WHEEL_NONE;
    int32_t v = wheel_stick(notches, where);
    if (!v) return;
    if (where == WHEEL_CAMERA) *bp |= 1ull << (v > 0 ? B_UP : B_DOWN);
    else if (where == WHEEL_MAP) pick(&sr[0], &sr[1], 0, v);
    else if (where == WHEEL_STRIP) pick(&sr[0], &sr[1], -v, 0);
    else pick(&sl[0], &sl[1], 0, v);
}

// Under lock, state 1: the open gamepad's inputs by position (pd[PAD_*] != 0 held); 0 without a connected gamepad.
static int pad_physical(uint8_t pd[PAD_COUNT]) {
    if ((!pad || !SDL_GamepadConnected(pad) || pad_hidden) && plat_now_ns() / 1000000u >= next_scan) { next_scan = plat_now_ns() / 1000000u + RESCAN_MS; scan_pads(); }
    SDL_UpdateGamepads();
    if (!pad || !SDL_GamepadConnected(pad)) {
        pad_trig_down[0] = pad_trig_down[1] = 0;
        return 0;
    }
    for (int p = PAD_SOUTH; p < PAD_ZL; p++) pd[p] = SDL_GetGamepadButton(pad, pad_sdl[p]);
    int raw_trig[2] = {SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_LEFT_TRIGGER),
                       SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER)};
    unsigned zr_route = bow_zr_threshold_active() ? ds_trig_route(B_ZR) : 0u;
    unsigned zl_route = zl_shield_threshold_active() ? (ds_trig_route(B_ZL) & ~ds_trig_route(B_ZR)) : 0u;
    uint32_t now_ms_pad = zl_route ? (uint32_t)(plat_now_ns() / 1000000ull) : 0u;
    int zl_imp_hold = zl_route && ds_zl_impact_hold_until_ms &&
                      (int32_t)(ds_zl_impact_hold_until_ms - now_ms_pad) > 0;
    for (int s = 0; s < 2; s++) {
        if (zr_route >> s & 1u) {
            if (pad_trig_down[s]) pad_trig_down[s] = raw_trig[s] >= BOW_ZR_RELEASE_ON;
            else pad_trig_down[s] = raw_trig[s] >= BOW_ZR_PRESS_ON;
        } else if (zl_route >> s & 1u) {
            if (pad_trig_down[s])
                pad_trig_down[s] = raw_trig[s] >= (zl_imp_hold ? ZL_GUARD_IMPACT_HOLD_ON : ZL_GUARD_RELEASE_ON);
            else
                pad_trig_down[s] = raw_trig[s] >= ZL_GUARD_PRESS_ON;
        } else {
            pad_trig_down[s] = raw_trig[s] > TRIGGER_ON;
        }
    }
    pd[PAD_ZL] = pad_trig_down[0];
    pd[PAD_ZR] = pad_trig_down[1];
    for (int p = PAD_ZR + 1; p < PAD_COUNT; p++) pd[p] = SDL_GetGamepadButton(pad, pad_sdl[p]);   // false without paddles or touchpad
    return 1;
}

// Under lock, state 1: the open gamepad's buttons (Switch bits after TOTK_PAD_LAYOUT and the TOTK_BIND_* lines) and
// sticks; 0 without a connected gamepad.
// Under lock: the last pad_read's inputs by position, [PAD_GUIDE] the Home / Guide button (no Switch button), and its
// left and right trigger axes, 0..32767: what the gamepad combos and the free camera read
#define PAD_GUIDE PAD_COUNT
static uint8_t pad_seen[PAD_COUNT + 1];
static int16_t trigger_seen[2];

static int pad_read(uint64_t *b, int32_t sl[2], int32_t sr[2]) {
    uint8_t pd[PAD_COUNT] = {0};
    if (!pad_physical(pd)) {
        memset(pad_seen, 0, sizeof pad_seen);
        memset(trigger_seen, 0, sizeof trigger_seen);
        return 0;
    }
    memcpy(pad_seen, pd, sizeof pd);
    pad_seen[PAD_GUIDE] = SDL_GetGamepadButton(pad, SDL_GAMEPAD_BUTTON_GUIDE);
    trigger_seen[0] = SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_LEFT_TRIGGER);
    trigger_seen[1] = SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER);
    if (pad_ds5 && (ds_preset[0] || ds_preset[1]) && (trigger_seen[0] > 400 || trigger_seen[1] > 400))
        plat_xchg32(&haptics_work, 1);
    *b |= input_map_pad_buttons(pd, pad_layout_get());
    stick(SDL_GAMEPAD_AXIS_LEFTX, SDL_GAMEPAD_AXIS_LEFTY, stick_dead_get(0), sl);
    stick(SDL_GAMEPAD_AXIS_RIGHTX, SDL_GAMEPAD_AXIS_RIGHTY, stick_dead_get(1), sr);
    if (cfg_version() != rh_cfg_seen) renhdrum_sync_cfg();
    return 1;
}

uint32_t input_pad_combo(const char *env, const char *s) {
    uint32_t mask = 0;
    char name[32];
    size_t n = 0;
    for (const char *c = s;; c++) {
        if (*c && *c != '+' && *c != ' ') {
            if (n < sizeof name - 1) name[n++] = *c;
            continue;
        }
        if (n) {
            name[n] = 0;
            int p = !strcasecmp(name, "guide") || !strcasecmp(name, "home") ? PAD_GUIDE : input_pad_id(name);
            if (p == PAD_NONE) {
                rt_log("input: %s=%s: %s is not a gamepad button (south east west north lstick rstick "
                       "l r zl zr start back guide dpad_*, paddles)", env, s, name);
                return 0;
            }
            mask |= 1u << p;
            n = 0;
        }
        if (!*c) break;
    }
    return mask;
}

// TOTK_FREECAM_PAD (live): the combo that switches the free camera (freecam.c), for example zl+zr+lstick (LT+RT+L3);
// none, the default (the settings table), for no combo. Under lock.
static uint32_t freecam_pad_mask(void) {
    static unsigned seen;
    static int read;
    static uint32_t mask;
    unsigned v = cfg_version();
    if (read && v == seen) return mask;
    read = 1, seen = v;
    const char *s = cfg_value("TOTK_FREECAM_PAD");
    mask = *s && strcasecmp(s, "none") ? input_pad_combo("TOTK_FREECAM_PAD", s) : 0;
    return mask;
}

// TOTK_FREECAM_KEY (live): the key that switches the free camera; none, the default (the settings table), for no key.
// Under lock.
static int freecam_key(void) {
    static unsigned seen;
    static int read, key;
    unsigned v = cfg_version();
    if (read && v == seen) return key;
    read = 1, seen = v;
    const char *s = cfg_value("TOTK_FREECAM_KEY");
    key = !*s || !strcasecmp(s, "none") ? KEY_NONE : input_key_id(s);
    if (key == KEY_NONE && *s && strcasecmp(s, "none"))
        rt_log("input: TOTK_FREECAM_KEY=%s is not a key name (docs/controls.md)", s);
    return key;
}

static float trigger_unit(int16_t v) {   // 0..1 past a 5 % dead zone
    float t = v / 32767.0f;
    return t < 0.05f ? 0 : (t - 0.05f) / 0.95f;
}

// The free camera combo, latched like Minus+Plus (input_map.c, chord): once every button of it is down (on the gamepad,
// or pressed by an input script) the free camera steps once (off, move, lock), and the buttons stay hidden from the
// game until all are released; the free camera key steps it on its press. While the free camera moves it gets the
// input and the game gets nothing, so Link stands still: the sticks (the keys' sticks merged into sl and sr), the
// trigger axes or else ZL and ZR as buttons, a press of L or R as a speed click, and the mouse's motion, which
// input_direct_mouse_sample then keeps from the game's camera. ZL, ZR, L and R are the merged Switch buttons, so the
// keys bound to them count. Locked, the game gets the input as it is (freecam.c: the game steers Link by the camera it
// draws). Off for other updates and with the freecam patch set off. Under lock.
static void freecam_gate(uint64_t *b, int32_t sl[2], int32_t sr[2]) {
    static int held, key_held, available = -1, shoulder[2];
    if (available < 0) available = freecam_available();
    uint32_t mask = available ? freecam_pad_mask() : 0, raw = 0;
    int layout = pad_layout_get();
    for (int p = PAD_SOUTH; p <= PAD_GUIDE; p++) {
        if (!(mask >> p & 1)) continue;
        // A position counts as down on the gamepad or when the input script presses the Switch buttons it stands for,
        // as a gamepad would; the keys bound to those buttons do not (the free camera key is theirs). Home has no
        // Switch button: gamepad only.
        uint8_t one[PAD_COUNT] = {0};
        if (p < PAD_COUNT) one[p] = 1;
        if (pad_seen[p] || (p < PAD_COUNT && script_seen & input_map_pad_buttons(one, layout))) raw |= 1u << p;
    }
    if (!mask) held = 0;
    else if (held) held = raw != 0;
    else if (raw == mask) {
        held = 1;
        freecam_cycle();
    }
    int key = available ? freecam_key() : KEY_NONE;
    int key_down = key != KEY_NONE && ikb_foreground() && ikb_down(key);
    if (key_down && !key_held) freecam_cycle();
    key_held = key_down;
    if (available && freecam_state() == FREECAM_MOVE) {
        float lt = trigger_unit(trigger_seen[0]), rt = trigger_unit(trigger_seen[1]);
        if (*b >> B_ZL & 1) lt = 1;
        if (*b >> B_ZR & 1) rt = 1;
        FreecamPad fp = {sl[0] / (float)STICK_MAX, sl[1] / (float)STICK_MAX, sr[0] / (float)STICK_MAX,
                         sr[1] / (float)STICK_MAX, lt, rt};
        freecam_pad(&fp);
        for (int k = 0; k < 2; k++) {
            int down = (int)(*b >> (k ? B_R : B_L) & 1);
            if (down && !shoulder[k]) freecam_speed_click(k);
            shoulder[k] = down;
        }
        if (ikb_captured() && ikb_foreground() && input_cursor_allowed()) {
            int32_t x, y;
            ikb_mouse_take(&x, &y);   // what the stick emulation left (none in that mode: it is in sr already)
            float deg = 0.08f * mouse_sens_get();   // the game camera's rate a count (mouse_direct.c DEG_PER_COUNT)
            if (x || y) freecam_mouse(x * deg, y * deg);
        }
        *b = 0;
        sl[0] = sl[1] = sr[0] = sr[1] = 0;
        return;
    }
    shoulder[0] = shoulder[1] = 1;   // a shoulder held when the free camera starts is no click
    if (!held) return;
    uint8_t sub[PAD_COUNT] = {0};
    for (int p = PAD_SOUTH; p < PAD_COUNT; p++) sub[p] = mask >> p & 1;
    *b &= ~input_map_pad_buttons(sub, pad_layout_get());
}

int input_pad_stick_percent(double pct[2]) {
    int ok = 0;
    pct[0] = pct[1] = 0;
    plat_mutex_lock(&lock);
    if (state == 1 && pad && SDL_GamepadConnected(pad)) {   // the game's poll keeps the state fresh (SDL_UpdateGamepads)
        pct[0] = input_stick_percent(SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_LEFTX),
                                     SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_LEFTY));
        pct[1] = input_stick_percent(SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHTX),
                                     SDL_GetGamepadAxis(pad, SDL_GAMEPAD_AXIS_RIGHTY));
        ok = 1;
    }
    plat_mutex_unlock(&lock);
    return ok;
}

static uint64_t g_buttons_last;   // the merged buttons of the last poll (input_buttons_last)

static void poll_merged(uint64_t *buttons, int32_t *lx, int32_t *ly, int32_t *rx, int32_t *ry) {
    uint64_t b = 0;
    int32_t sl[2] = {0, 0}, sr[2] = {0, 0};
    plat_mutex_lock(&lock);
    if (!state) start();
    if (state > 0) {
        binds_refresh();
        if (state == 1) pad_read(&b, sl, sr);
        int pad_used = b || abs(sl[0]) > PAD_USED || abs(sl[1]) > PAD_USED || abs(sr[0]) > PAD_USED ||
                       abs(sr[1]) > PAD_USED, kbm_used = 0;
        if (ikb_foreground()) {
            uint8_t down[KEY_COUNT] = {0};
            // Mouse buttons count only while the cursor is captured, and a button already held when the capture began
            // (the click that refocused the window) is ignored until it is released. While a game menu has the pointer
            // (menu_cursor.c) and it is over the window, the left and right buttons are that menu's A and B, and the
            // middle and side buttons keep their bindings: bound to L and R they turn the menu's tabs.
            static int was_captured;
            static uint8_t mouse_ignore[KEY_COUNT];
            int cap = ikb_captured();
            float pointer_x, pointer_y;
            int menu_pointer = !cap && menu_cursor_pointer() && ikb_pointer(&pointer_x, &pointer_y);
            for (int k = 1; k < KEY_COUNT; k++) {
                down[k] = ikb_down(k);
                kbm_used |= down[k];
                if (k < KEY_MOUSE_L || k > KEY_MOUSE_X2) continue;
                if (cap && !was_captured) mouse_ignore[k] = down[k];
                if (!down[k]) mouse_ignore[k] = 0;
                int counts = cap || (menu_pointer && k != KEY_MOUSE_L && k != KEY_MOUSE_R);
                if (!counts || mouse_ignore[k]) down[k] = 0;
            }
            was_captured = cap;
            // On the Purah Pad's map (menu_cursor.c finds it, TOTK_MAP_CLICK) the left mouse button presses A at the
            // map's cursor, which the mouse moves there, instead of its binding (Y by default). A press is one or the
            // other from the moment it goes down until it is released, so a button held as the map opens or closes
            // keeps what it pressed.
            static int map_held, map_a;
            if (!down[KEY_MOUSE_L]) map_held = map_a = 0;
            else if (!map_held) map_held = 1, map_a = menu_cursor_map() && cfg_bool("TOTK_MAP_CLICK");
            if (map_a) down[KEY_MOUSE_L] = 0, b |= 1ull << B_A;
            // While a dialogue box is on screen (menu_cursor.c, TOTK_DIALOGUE_CLICK) the left mouse button presses B,
            // which advances the text and also shows the rest of a line at once, and the right one presses A, instead
            // of their bindings: Y by default, which opens the dialogue log there, and ZL. A press is one or the other
            // from the moment it goes down until it is released, so a click that closes the last box does not turn
            // into an attack while it is still held, and a button held as the box opens does not skip its first line.
            // Dialogue choices have the pointer, and their clicks are menu_cursor.c's: a left click there is A.
            static const uint8_t click_key[2] = {KEY_MOUSE_L, KEY_MOUSE_R}, click_btn[2] = {B_B, B_A};
            static int click_held[2], click_talk[2];
            for (int i = 0; i < 2; i++) {
                int key = click_key[i];
                if (!down[key]) click_held[i] = click_talk[i] = 0;
                else if (!click_held[i]) click_held[i] = 1, click_talk[i] = menu_cursor_dialogue();
                if (click_talk[i]) down[key] = 0, b |= 1ull << click_btn[i];
            }
            // The quick save and quick load keys are quicksave's while it is on (quicksave.c): they reach no binding
            // then, and do nothing while the settings menu or a text entry is open
            if (quicksave_on()) quicksave_keys(down, !g_menu && !g_block);
            if (cap && !g_menu && !g_block) gameplay_tweaks_prepare_keys(down, b);
            else gameplay_tweaks_reset();
            b |= input_map_buttons(down);
            int32_t k[2];
            walk_get();
            int walk = walk_key != KEY_NONE && down[walk_key];
            input_map_stick(down, 0, k);
            if (walk) k[0] = (int32_t)(k[0] * walk_scale), k[1] = (int32_t)(k[1] * walk_scale);
            pick(&sl[0], &sl[1], k[0], k[1]);
            input_map_stick(down, 1, k);
            if (walk) k[0] = (int32_t)(k[0] * walk_scale), k[1] = (int32_t)(k[1] * walk_scale);
            pick(&sr[0], &sr[1], k[0], k[1]);
            int selector = b & (1ull << B_L) ? 1 : b & (1ull << B_UP) ? 2 :
                           b & (1ull << B_LEFT) ? 3 : b & (1ull << B_RIGHT) ? 4 : 0;
            // Only while the wheel or a strip is on screen (menu_cursor.c reads the focused screen): L also soothes the
            // horse and turns menu tabs, the D-pad does other things too, and then the mouse stays on the camera.
            // Before the screens were read (the menu cursor off) the buttons alone decide, as before.
            if (selector && menu_cursor_shortcut() == 0) selector = 0;
            mouse_camera(k, selector);
            // On the map the left stick moves the cursor and the right one zooms: the mouse moves the cursor there
            // (the scroll wheel zooms, wheel_route)
            if (menu_cursor_map()) pick(&sl[0], &sl[1], k[0], k[1]);
            else pick(&sr[0], &sr[1], k[0], k[1]);
            int32_t shake = shake_stick(input_map_held(down, B_SHAKE));
            if (shake) sr[0] = shake, sr[1] = 0;
            // A mouse shake (mouse_direct.c) moves the stick with the mouse, side by side, and lets go when it rests
            else if (input_direct_mouse_shake()) sr[0] = input_direct_mouse_shake() * STICK_MAX, sr[1] = 0;
            static uint32_t travel_seen;
            uint32_t travel = ikb_mouse_travel();
            if (travel - travel_seen >= MOUSE_USED) kbm_used = 1;
            travel_seen = travel;
        }
        // A press or a full-way stick on the pad wins over keys held in the same poll: the player picked it up
        if (pad_used) __atomic_store_n(&g_kbm_last, 0, __ATOMIC_RELAXED);
        else if (kbm_used) __atomic_store_n(&g_kbm_last, 1, __ATOMIC_RELAXED);
    }
    // Without the keyboard and mouse poll above (TOTK_INPUT=none in scripted runs, or the window in the background), a
    // script's MOUSE lines still move the right stick wherever the mouse would (mouse_camera)
    if (!(state > 0 && ikb_foreground()) && input_script_mouse_recent() && !input_direct_mouse_active()) {
        int32_t k[2];
        mouse_camera(k, 0);
        pick(&sr[0], &sr[1], k[0], k[1]);
    }
    script_seen = 0;
    script_apply(&script_seen, sl, sr);
    b |= script_seen;
    wheel_route(&b, sl, sr);
    gameplay_tweaks_apply(__atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED), input_gameplay_active(), &b, &sl[0], &sl[1], &sr[0], &sr[1]);
    rec_apply(b, sl, sr);
    // Minus and Plus held together (gamepad or keys) open or close the menu and never reach the game
    static int combo_held;
    int32_t st[4] = {sl[0], sl[1], sr[0], sr[1]};
    int toggle = input_menu_gate(&combo_held, menu_is_open(), &b, st);
    static int overlay_held;   // L3+R3 step the performance overlay (F10)
    int overlay = input_overlay_gate(&overlay_held, &b);
    sl[0] = st[0], sl[1] = st[1], sr[0] = st[2], sr[1] = st[3];
    freecam_gate(&b, sl, sr);   // TOTK_FREECAM_PAD steps the free camera, which takes the pad while moving (freecam.c)
    if (input_hd_pad_kind() != HD_PAD_NONE) {
        InputGameplayState gs;
        input_gameplay_state(&gs);
        if ((gs.flags & (INPUT_PLAYER_BOW_HAND | INPUT_PLAYER_BOW_DRAWN | INPUT_PLAYER_BOW_USING |
                         INPUT_PLAYER_SHIELD_GUARD | INPUT_PLAYER_SHIELD_IMPACT | INPUT_PLAYER_SHIELD_SURF |
                         INPUT_PLAYER_ABILITY | INPUT_PLAYER_FUSE_AIM | INPUT_PLAYER_IN_EVENT)) ||
            (pad_ds5 && rh_ds_trig_lvl != DS_TRIG_OFF &&
             (gs.flags & (INPUT_PLAYER_SHIELD_EQUIPPED | INPUT_PLAYER_BOW_EQUIPPED))) ||
            ((b & (1ull << B_ZL)) && (gs.flags & INPUT_PLAYER_SHIELD_EQUIPPED)) ||
            ds_bow_active || ds_bow_recover_until_ms || ds_zl_guard_latched || ds_zl_impact_hold_until_ms ||
            ds_fuse_aim_active ||
            input_has_gameplay_events() ||
            ((ds_preset_active[0] || ds_preset_active[1] || ds_tri_valid[0] || ds_tri_valid[1]) &&
             (menu_is_open() || g_block != 0 || quicksave_busy() || menu_cursor_nonplay() || movie_playing() ||
              !input_camera_playable())))
            plat_xchg32(&haptics_work, 1);
    }
    plat_mutex_unlock(&lock);
    if (toggle) menu_toggle();
    if (overlay) menu_perf_cycle();
    stick_bits(&b, sl[0], sl[1], B_SL_LEFT);
    stick_bits(&b, sr[0], sr[1], B_SR_LEFT);
    __atomic_store_n(&g_buttons_last, b, __ATOMIC_RELAXED);
    *buttons = b; *lx = sl[0]; *ly = sl[1]; *rx = sr[0]; *ry = sr[1];
}

uint64_t input_buttons_last(void) { return __atomic_load_n(&g_buttons_last, __ATOMIC_RELAXED); }

// Text entry (swkbd_*.c): while it is open the game reads no input, as behind the keyboard applet; after it closes
// the game reads none until every button and stick direction is released, so the press that closed it stays there.
// g_block: 0 off, 1 text entry open, 2 closed, waiting for the release. The cursor is released while it is open.
// When g_block and g_menu last went to 2 (plat_now_ns). The wait for the release ends after RELEASE_WAIT_NS even with
// something held: an input that never reads as released (a button another program holds down, a key whose release
// went to another window, a stick that rests outside its dead zone) would otherwise keep the game deaf until restart
// (#462, #494). A press that closed the menu is let go well within the wait; one still held after it is meant.
static volatile uint64_t g_block_closed, g_menu_closed;
#define RELEASE_WAIT_NS 1000000000ull

int input_cursor_allowed(void) {
    const char *in = cfg_get("TOTK_INPUT");
    return g_block != 1 && g_menu != 1 && (gameplay_tweaks_capture_needed() || mouse_sens_get() > 0) &&
           !(in && !strcmp(in, "none")) && !menu_cursor_pointer();
}

void input_block(int on) {
    if (on) gameplay_tweaks_reset();
    if (!on) __atomic_store_n(&g_block_closed, plat_now_ns(), __ATOMIC_RELEASE);
    plat_xchg32(&g_block, on ? 1 : 2);
    ikb_cursor_update();
}

// The in-game menu (ui/menu.cpp) blocks the game's input the same way: g_menu 0 closed, 1 open, 2 closed, waiting for
// the release. The cursor is released while it is open, for the menu's mouse.
void input_menu(int open) {
    if (open) gameplay_tweaks_reset();
    if (!open) __atomic_store_n(&g_menu_closed, plat_now_ns(), __ATOMIC_RELEASE);
    plat_xchg32(&g_menu, open ? 1 : 2);
    if (!open) ikb_menu_closed();   // the capture before Esc comes back
    ikb_cursor_update();
}

// 1 while flag (g_block, g_menu) blocks the game's input; state 2 ends at the first poll with nothing held, or with
// something still held RELEASE_WAIT_NS after closed. A stick axis counts as held as well: with the walk key the
// keyboard's sticks move part way without setting a direction bit, so a gate that watched the buttons alone would let
// that movement through the moment the menu or the text entry closes.
static int blocked(volatile int32_t *flag, volatile uint64_t *closed, const char *what, uint64_t buttons,
                   const int32_t *axes) {
    int32_t k = *flag;
    if (k != 2) return k != 0;
    int held = buttons != 0;
    for (int i = 0; i < 4; i++) held |= axes[i] != 0;
    if (held && plat_now_ns() - __atomic_load_n(closed, __ATOMIC_ACQUIRE) < RELEASE_WAIT_NS) return 1;
    if (plat_cas32(flag, 0, 2) != 2) return *flag != 0;   // reopened meanwhile
    if (held)
        rt_log("input: the %s closed 1 s ago and input is still held (buttons %#llx, sticks %d %d %d %d); the game "
               "gets it from now on", what, (unsigned long long)buttons, axes[0], axes[1], axes[2], axes[3]);
    return 0;
}

void input_poll(uint64_t *buttons, int32_t *lx, int32_t *ly, int32_t *rx, int32_t *ry) {
    poll_merged(buttons, lx, ly, rx, ry);
    // While quick load drives the game's load menu the pointer leaves it alone and the game gets only its presses
    if (!g_block && !g_menu && !quicksave_busy()) menu_cursor_poll(buttons);
    // A quick load under way goes on while the settings menu or a text entry opens: the held picture ends with it
    if ((quicksave_busy() || (!g_block && !g_menu)) && quicksave_poll(buttons, lx, ly, rx, ry)) return;
    const int32_t axes[4] = {*lx, *ly, *rx, *ry};
    int text = blocked(&g_block, &g_block_closed, "text entry", *buttons, axes),
        menu = blocked(&g_menu, &g_menu_closed, "menu", *buttons, axes);
    if (!text && !menu) return;
    *buttons = 0; *lx = *ly = *rx = *ry = 0;
}

void input_poll_ui(uint64_t *buttons, int32_t *lx, int32_t *ly, int32_t *rx, int32_t *ry) {
    poll_merged(buttons, lx, ly, rx, ry);
}

int input_pad_read(uint64_t *buttons, int32_t *lx, int32_t *ly) {
    uint64_t b = 0;
    int32_t sl[2] = {0, 0}, sr[2] = {0, 0};
    plat_mutex_lock(&lock);
    if (!state) start();
    if (state > 0) binds_refresh();
    int ok = state == 1 && pad_read(&b, sl, sr);
    plat_mutex_unlock(&lock);
    *buttons = b;
    *lx = sl[0];
    *ly = sl[1];
    return ok;
}

uint16_t rumble_motor(float a, float curve, float strength) {
    if (!(a > 0) || !(strength > 0)) return 0;
    float v = powf(a > 1 ? 1 : a, curve) * strength * 65535.0f + 0.5f;
    return v >= 65535.0f ? 65535 : (uint16_t)v;
}

int input_pad_layout(void) {
    return (int)plat_cas32(&pad_layout_shown, 0, 0);
}

int input_pad_label(int pad_id) {
    if (pad_id < PAD_SOUTH || pad_id > PAD_NORTH) return PAD_LABEL_NONE;
    return (int)plat_cas32(&pad_labels[pad_id - PAD_SOUTH], 0, 0);
}

void input_map_snapshot(InputMap *m) {
    plat_mutex_lock(&lock);
    if (!state) start();
    if (state > 0) binds_refresh();
    *m = input_map;
    plat_mutex_unlock(&lock);
}

int input_capture(int reset, int *id) {
    static uint8_t prev_k[KEY_COUNT], prev_p[PAD_COUNT];
    static int prev_esc;
    uint8_t k[KEY_COUNT] = {0}, p[PAD_COUNT] = {0};
    int fg = ikb_foreground();
    for (int i = 1; i < KEY_COUNT; i++) k[i] = fg && ikb_down(i);
    int esc = fg && ikb_escape();
    plat_mutex_lock(&lock);
    if (!state) start();
    if (state == 1) pad_physical(p);
    plat_mutex_unlock(&lock);
    int got = INPUT_CAPTURE_NONE;
    if (!reset) {
        if (esc && !prev_esc) got = INPUT_CAPTURE_CANCEL;
        for (int i = 1; i < KEY_COUNT && !got; i++)
            if (k[i] && !prev_k[i]) got = INPUT_CAPTURE_KEY, *id = i;
        for (int i = 1; i < PAD_COUNT && !got; i++)
            if (p[i] && !prev_p[i]) got = INPUT_CAPTURE_PAD, *id = i;
    }
    memcpy(prev_k, k, sizeof k);
    memcpy(prev_p, p, sizeof p);
    prev_esc = esc;
    return got;
}

int input_rumble_triggers_enabled(void) {
    return cfg_bool("TOTK_RUMBLE_TRIGGERS");
}

int input_hd_pad_kind(void) {
    return (int)plat_cas32(&hd_pad_kind, 0, 0);
}

int input_hd_rumble(int side, float left_al, float left_fl, float left_ah, float left_fh,
                    float right_al, float right_fl, float right_ah, float right_fh) {
    int handled = 0;
    plat_mutex_lock(&lock);
    if (state == 1 && pad && SDL_GamepadConnected(pad)) {
        renhdrum_sync_cfg();
        uint64_t now = plat_now_ns();
        int left_nz = left_al > 0.0f || left_ah > 0.0f;
        int right_nz = right_al > 0.0f || right_ah > 0.0f;
        int non_zero = side == 0 ? left_nz : side == 1 ? right_nz : (left_nz || right_nz);
        if (side != 1) {
            hd_active_side[0] = left_nz;
            if (left_nz) hd_last_push_ns[0] = now;
            game_hd_sample[0][0] = left_al; game_hd_sample[0][1] = left_fl;
            game_hd_sample[0][2] = left_ah; game_hd_sample[0][3] = left_fh;
        }
        if (side != 0) {
            hd_active_side[1] = right_nz;
            if (right_nz) hd_last_push_ns[1] = now;
            game_hd_sample[1][0] = right_al; game_hd_sample[1][1] = right_fl;
            game_hd_sample[1][2] = right_ah; game_hd_sample[1][3] = right_fh;
        }
        if (vcm_burst_kind) {
            if (pad_ds5) {
                if (side != 1) {
                    ds_tri_sample[0][0] = left_al; ds_tri_sample[0][1] = left_fl;
                    ds_tri_sample[0][2] = left_ah; ds_tri_sample[0][3] = left_fh;
                    ds_tri_fresh[0] = 1;
                }
                if (side != 0) {
                    ds_tri_sample[1][0] = right_al; ds_tri_sample[1][1] = right_fl;
                    ds_tri_sample[1][2] = right_ah; ds_tri_sample[1][3] = right_fh;
                    ds_tri_fresh[1] = 1;
                }
                if (ds_tri[0] || ds_tri[1] || ds_preset[0] || ds_preset[1]) dualsense_triggers_step(now);
            }
            if (vcm_burst_kind) haptics_step_burst_locked(now);
            handled = dualsense_dsp ? (ds_is_bt ? (ds_hid != NULL) : (ds_audio_stream != NULL))
                    : pro2_engine != NULL || (steam_dsp && steam_hid) || renhdrum_engine != NULL ||
                      (xbox_rumble && rh.xbox_rumble_push_half_sample);
        } else if (pad_ds5) {
            if (side != 1) {
                ds_tri_sample[0][0] = left_al; ds_tri_sample[0][1] = left_fl;
                ds_tri_sample[0][2] = left_ah; ds_tri_sample[0][3] = left_fh;
                ds_tri_fresh[0] = 1;
            }
            if (side != 0) {
                ds_tri_sample[1][0] = right_al; ds_tri_sample[1][1] = right_fl;
                ds_tri_sample[1][2] = right_ah; ds_tri_sample[1][3] = right_fh;
                ds_tri_fresh[1] = 1;
            }
            if (dualsense_dsp) {
                dsp_push_target(dualsense_dsp, side, left_al, left_fl, left_ah, left_fh,
                                right_al, right_fl, right_ah, right_fh);
                handled = ds_is_bt ? (ds_hid != NULL) : (ds_audio_stream != NULL);
                if (ds_is_bt) {
                    if (non_zero && (!ds_bt_last_active_ns || now - ds_bt_last_active_ns >= 2000000000ull)) {
                        ds_bt_next_ns = now;
                        dualsense_bt_tick(now);
                    }
                    if (non_zero) plat_xchg32(&haptics_work, 1);
                } else if (non_zero) {
                    plat_xchg32(&haptics_work, 1);
                }
            } else if (non_zero && (ds_tri[0] || ds_tri[1])) {
                plat_xchg32(&haptics_work, 1);
            }
            if (ds_tri[0] || ds_tri[1] || ds_preset[0] || ds_preset[1]) dualsense_triggers_step(now);
        } else if (pro2_engine && rh.pro2_push_half_sample) {
            int64_t now_us = (int64_t)(now / 1000u);
            if (side == 0)
                rh.pro2_push_half_sample(pro2_engine, now_us, false, left_al, left_fl, left_ah, left_fh);
            else if (side == 1)
                rh.pro2_push_half_sample(pro2_engine, now_us, true, right_al, right_fl, right_ah, right_fh);
            else {
                rh.pro2_push_half_sample(pro2_engine, now_us, false, left_al, left_fl, left_ah, left_fh);
                rh.pro2_push_half_sample(pro2_engine, now_us, true, right_al, right_fl, right_ah, right_fh);
            }
            if (non_zero) {
                pro2_last_push_ns = now;
                plat_xchg32(&haptics_work, 1);
            }
            pro2_hd_tick(now);
            handled = pro2_engine != NULL;
        } else if (steam_dsp && steam_hid) {
            dsp_push_target(steam_dsp, side, left_al, left_fl, left_ah, left_fh,
                            right_al, right_fl, right_ah, right_fh);
            if (non_zero && (!steam_last_active_ns || now - steam_last_active_ns >= 100000000ull)) {
                steam_next_ns = now;
                steam_grip_tick(now);
            }
            if (non_zero) plat_xchg32(&haptics_work, 1);
            handled = 1;
        } else if (renhdrum_engine) {
            int64_t now_us = (int64_t)(now / 1000u);
            if (side == 0 && rh.engine_push_half_sample)
                rh.engine_push_half_sample(renhdrum_engine, now_us, false, left_al, left_fl, left_ah, left_fh);
            else if (side == 1 && rh.engine_push_half_sample)
                rh.engine_push_half_sample(renhdrum_engine, now_us, true, right_al, right_fl, right_ah, right_fh);
            else
                rh.engine_push_sample(renhdrum_engine, now_us, left_al, left_fl, left_ah, left_fh,
                                      right_al, right_fl, right_ah, right_fh);
            switch_hd_tick(now);
            if (non_zero) plat_xchg32(&haptics_work, 1);
            handled = 1;
        } else if (xbox_rumble && rh.xbox_rumble_push_half_sample) {
            int64_t now_us = (int64_t)(now / 1000u);
            if (side == 0)
                rh.xbox_rumble_push_half_sample(xbox_rumble, now_us, false, left_al, left_fl, left_ah, left_fh);
            else if (side == 1)
                rh.xbox_rumble_push_half_sample(xbox_rumble, now_us, true, right_al, right_fl, right_ah, right_fh);
            else {
                rh.xbox_rumble_push_half_sample(xbox_rumble, now_us, false, left_al, left_fl, left_ah, left_fh);
                rh.xbox_rumble_push_half_sample(xbox_rumble, now_us, true, right_al, right_fl, right_ah, right_fh);
            }
            xbox_hd_tick(now);
            if (non_zero) plat_xchg32(&haptics_work, 1);
            handled = 1;
        }
    }
    plat_mutex_unlock(&lock);
    return handled;
}

// The rumble worker. input_rumble only stores the newest request (rq) and wakes the worker; the worker sends it to the
// gamepad. A Bluetooth HID write can block for tens of milliseconds, and the callers are the guest thread that runs
// SendVibrationValue and every path that takes `lock`, so no SDL rumble call is made on them. Requests that pile up
// while the worker is in a write are dropped except the newest (Savage Wind Recomp, commit a8ad674, does the same for
// issue #730).
//
// The worker takes its own handle on the open gamepad under `lock` (SDL_OpenGamepad of an open pad's id returns the same
// object with its reference count raised) and releases `lock` before the write, so a scan_pads close of `pad` meanwhile
// only drops one reference and the object lives until the worker's SDL_CloseGamepad. SDL itself serialises the write
// with its other joystick calls (SDL_RumbleJoystick runs under the joystick lock), so a poll or motion_main's
// SDL_UpdateGamepads that lands inside a slow write still waits for it; the thread that sends rumble and the other
// `lock` users that make no SDL gamepad call do not.
typedef struct { uint16_t low, high; uint32_t ms; int pending; } RumbleReq;
static PlatMutex rq_lock = PLAT_MUTEX_INIT;   // guards rq, rumble_stop and rumble_thread; taken after `lock`, never before it
static PlatCond rq_cond = PLAT_COND_INIT;
static RumbleReq rq;
static int rumble_stop;
static PlatThread *rumble_thread;

static void rumble_write(uint16_t low, uint16_t high, uint32_t ms) {
    SDL_Gamepad *g = NULL;
    int is_ds5 = 0;
    int triggers = input_rumble_triggers_enabled();
    plat_mutex_lock(&lock);
    if (state == 1 && pad && pad_rumble) {
        is_ds5 = pad_ds5;
        g = SDL_OpenGamepad(SDL_GetGamepadID(pad));
    }
    plat_mutex_unlock(&lock);
    if (!g) return;
    SDL_RumbleGamepad(g, low, high, ms);
    if (triggers && !is_ds5) SDL_RumbleGamepadTriggers(g, high, high, ms);   // unsupported pads return false: ignored
    SDL_CloseGamepad(g);
}

static void rumble_main(void *arg) {
    (void)arg;
    plat_mutex_lock(&rq_lock);
    for (;;) {
        while (!rq.pending && !rumble_stop) plat_cond_wait(&rq_cond, &rq_lock);
        if (!rq.pending) break;
        RumbleReq r = rq;
        rq.pending = 0;
        plat_mutex_unlock(&rq_lock);
        rumble_write(r.low, r.high, r.ms);
        plat_mutex_lock(&rq_lock);
    }
    plat_mutex_unlock(&rq_lock);
}

// Stops the motors and the worker at exit: a pad keeps its last request running for its duration otherwise.
static void rumble_exit(void) {
    plat_mutex_lock(&rq_lock);
    PlatThread *t = rumble_thread;
    rq = (RumbleReq){0, 0, 0, 1};
    rumble_stop = 1;
    plat_cond_signal(&rq_cond);
    plat_mutex_unlock(&rq_lock);
    if (t) plat_thread_join_ns(t, 300000000ull);   // a write stuck past this is left to the exit
}

// Drops the request that has not been sent yet (the gamepad it was for went away). A request in flight holds its own
// handle and ends by itself. Under lock.
static void rumble_cancel(void) {
    plat_mutex_lock(&rq_lock);
    rq.pending = 0;
    plat_mutex_unlock(&rq_lock);
}

int input_rumble(uint16_t low, uint16_t high, uint32_t ms) {
    int ok = __atomic_load_n(&rumble_ready, __ATOMIC_ACQUIRE);
    if (!ok) return 0;
    plat_mutex_lock(&rq_lock);
    if (!rumble_thread && !rumble_stop) {
        rumble_thread = plat_thread_new(rumble_main, NULL, "rumble");
        if (!rumble_thread) rt_fatal("input: cannot start the rumble thread");
        atexit(rumble_exit);
    }
    rq = (RumbleReq){low, high, ms, 1};
    plat_cond_signal(&rq_cond);
    plat_mutex_unlock(&rq_lock);
    return ok;
}

// SDL gamepad sensor axes (SDL_sensor.h, a gamepad held in front of you): x to the right, y up out of the face (lying
// flat face up, +y points at the ceiling), z toward the player (out of the bottom edge). The accelerometer reads the
// push against gravity in m/s^2 (lying flat: y = +9.81); the gyro reads rad/s, counter-clockwise positive (right hand).
// Switch six-axis axes (nn::hid, as MacNativeGames' GCMotion feed and its Pro Controller HID path use them): x to the
// right, y toward the top edge (away from the player), z out of the face; acceleration as gravity reads (lying flat:
// z = -1 G). So Switch x = SDL x, Switch y = -SDL z, Switch z = SDL y: a rotation (right-handed to right-handed), so the
// gyro keeps its sense, while the acceleration is also negated (push -> gravity) and scaled to G.
void input_motion_axes(const float a[3], const float g[3], double acc[3], double gyro[3]) {
    acc[0] = -a[0] / SDL_STANDARD_GRAVITY;
    acc[1] = a[2] / SDL_STANDARD_GRAVITY;
    acc[2] = -a[1] / SDL_STANDARD_GRAVITY;
    gyro[0] = g[0];
    gyro[1] = -g[2];
    gyro[2] = g[1];
}

// Copy a controller name into cap bytes without splitting a UTF-8 sequence: a name cut mid-character would show as
// garbage in the menu and be written to totk.ini the same way.
static void copy_name(char *dst, size_t cap, const char *src) {
    if (!src) src = "";
    size_t n = strlen(src);
    if (n >= cap) {
        n = cap - 1;
        while (n > 0 && ((unsigned char)src[n] & 0xC0) == 0x80) n--;   // back off to the start of the character
    }
    memcpy(dst, src, n);
    dst[n] = 0;
}

// Under lock: the identity of src (motion_source) for the saved bias. Its name, plus a hash of SDL's serial when the pad
// reports one (Switch and PlayStation pads report their Bluetooth address), so two controllers of one model keep their
// own bias; the hash keeps the address out of totk.ini and the log, which players post with bug reports.
static void pad_identity(SDL_Gamepad *src, char *dst, size_t cap) {
    const char *name = SDL_GetGamepadName(src), *serial = SDL_GetGamepadSerial(src);
    char id[160];
    if (serial && *serial) {
        uint32_t h = 2166136261u;   // FNV-1a
        for (const char *c = serial; *c; c++) h = (h ^ (uint8_t)*c) * 16777619u;
        snprintf(id, sizeof id, "%s #%08x", name ? name : "", h);
    } else snprintf(id, sizeof id, "%s", name ? name : "");
    // Steam's virtual pad takes the name of the controller behind it but sends Steam's corrected motion: its bias
    // is its own (pad_bias_select would otherwise load the raw controller's)
    // A controller read past Steam Input sends what Steam set it to: on the Steam Controller that is motion the
    // controller already corrected, so the bias of the same controller read with Steam closed does not apply either
    if (steam_virtual(src)) strncat(id, " (Steam Input)", sizeof id - strlen(id) - 1);
    else if (steam_hidden_n && steam_hidden_id(SDL_GetGamepadID(src)))
        strncat(id, " (under Steam)", sizeof id - strlen(id) - 1);
    copy_name(dst, cap, id);
}

// Under lock, for each gamepad the sensor code sees (a first one, or one connected after another went away): the
// previous controller's bias and any attempt still collecting from it are dropped, then the bias saved in totk.ini is
// taken when gyro_bias_pad names this controller. It is taken with gyro_calibration off too: the switch only decides
// whether motion_feed subtracts it, so turning the switch on mid-run applies the saved bias.
static void pad_bias_select(SDL_Gamepad *src) {
    char id[128];
    pad_identity(src, id, sizeof id);
    motion_bias_reset(motion_global());
    calib_pad_name[0] = 0;
    const char *saved = cfg_get("TOTK_GYRO_BIAS_PAD");
    if (saved && !strcmp(saved, id)) {
        motion_bias_load(motion_global());
        copy_name(calib_pad_name, sizeof calib_pad_name, SDL_GetGamepadName(src));
        rt_log("input: gyro bias loaded from totk.ini for %s", calib_pad_name);
    }
}

// Under lock: the gamepad the sensors are read from, NULL without one. The open pad when it has a gyro and an
// accelerometer, or when Steam hid nothing. Otherwise (Steam's virtual pad, which has neither) the first controller
// Steam hid that has both, looked for once a RESCAN_MS; one without them is not opened again until it reconnects.
static SDL_Gamepad *motion_source(void) {
    static SDL_JoystickID rejected[8];
    if (motion_extra && !SDL_GamepadConnected(motion_extra)) {
        rt_log("input: \"%s\" (motion only) disconnected", SDL_GetGamepadName(motion_extra));
        SDL_CloseGamepad(motion_extra);
        motion_extra = NULL;
    }
    int pad_on = pad && SDL_GamepadConnected(pad);
    // Newer Steam clients give the virtual pad motion too, but already corrected by Steam (and gated by the layout's
    // gyro settings), so the bias calibrated on the raw controller would count twice and the camera drift. Under
    // Steam Input the real controller's raw sensors come first; the virtual pad's are the fallback.
    if (pad_on && has_motion(pad) && !(steam_hidden_n && steam_virtual(pad))) {
        if (motion_extra) { SDL_CloseGamepad(motion_extra); motion_extra = NULL; }
        return pad;
    }
    if (!motion_extra && steam_hidden_n && plat_now_ns() / 1000000u >= next_motion_scan) {
        next_motion_scan = plat_now_ns() / 1000000u + RESCAN_MS;
        int n = 0;
        SDL_JoystickID *ids = SDL_GetGamepads(&n), skip = pad_on ? SDL_GetGamepadID(pad) : 0;
        for (int i = 0; ids && i < n && !motion_extra; i++) {
            int seen = 0;
            for (int r = 0; r < 8; r++) seen |= rejected[r] == ids[i];
            if (ids[i] == skip || seen || !steam_hidden_id(ids[i])) continue;
            SDL_Gamepad *g = SDL_OpenGamepad(ids[i]);
            if (g && has_motion(g)) {
                motion_extra = g;
                rt_log("input: motion from \"%s\" (%04x:%04x), the controller behind Steam Input's virtual gamepad",
                       SDL_GetGamepadName(g), SDL_GetGamepadVendor(g), SDL_GetGamepadProduct(g));
            } else {
                if (g) SDL_CloseGamepad(g);
                memmove(rejected + 1, rejected, sizeof rejected - sizeof rejected[0]);
                rejected[0] = ids[i];
            }
        }
        SDL_free(ids);
    }
    return motion_extra ? motion_extra : pad_on ? pad : NULL;
}

// Under lock: (re)enable the sensors when the motion source changed; 1 if it has both and they are on.
static int sensors_ready(SDL_Gamepad *src) {
    SDL_JoystickID id = SDL_GetGamepadID(src);
    if (id == sensor_pad) return sensor_ok;
    sensor_pad = id;
    pad_bias_select(src);
    // Nothing drains the SDL event queue: no event per sample (the data still updates, SDL_SendJoystickSensor)
    SDL_SetEventEnabled(SDL_EVENT_GAMEPAD_SENSOR_UPDATE, false);
    sensor_ok = has_motion(src) &&
                SDL_SetGamepadSensorEnabled(src, SDL_SENSOR_GYRO, true) &&
                SDL_SetGamepadSensorEnabled(src, SDL_SENSOR_ACCEL, true);
    if (sensor_ok) {
        rt_log("input: motion sensors on (gyro %.0f Hz, accelerometer %.0f Hz)",
               (double)SDL_GetGamepadSensorDataRate(src, SDL_SENSOR_GYRO),
               (double)SDL_GetGamepadSensorDataRate(src, SDL_SENSOR_ACCEL));
        motion_restart(motion_global());   // another controller: its own orientation, from its first reading
    } else if (has_motion(src))   // after PR #1024: the SDL error, not "no sensors", when enabling them failed
        rt_log("input: \"%s\" has a gyro and an accelerometer but SDL could not turn them on (%s): the six-axis sensor "
               "reads a controller at rest", SDL_GetGamepadName(src), SDL_GetError());
    else rt_log("input: \"%s\" has no gyro and accelerometer: the six-axis sensor reads a controller at rest",
                SDL_GetGamepadName(src));
    return sensor_ok;
}

int input_motion_enabled(void) {
    static int on = -1;
    static unsigned seen;
    unsigned v = cfg_version();
    if (on < 0 || v != seen) {
        seen = v;
        on = cfg_bool("TOTK_MOTION");
    }
    return on;
}

// 250 Hz: the gamepads update (reports read, rumble expiry) and the newest gyro and accelerometer sample goes into the
// fusion. Without a gamepad with sensors, or with motion off (TOTK_MOTION=0, live), nothing is fed and the six-axis
// sensor reads at rest.
static void motion_main(void *arg) {
    (void)arg;
    for (;;) {
        plat_wait_ns(4000000);
        float a[3], g[3];
        int have = 0;
        plat_mutex_lock(&lock);
        SDL_Gamepad *src = motion_source();
        if (src) {
            SDL_UpdateGamepads();
            have = sensors_ready(src) && SDL_GetGamepadSensorData(src, SDL_SENSOR_ACCEL, a, 3) &&
                   SDL_GetGamepadSensorData(src, SDL_SENSOR_GYRO, g, 3);
        }
        plat_mutex_unlock(&lock);
        if (!have || !input_motion_enabled()) continue;
        double acc[3], gyro[3];
        input_motion_axes(a, g, acc, gyro);
        motion_feed(motion_global(), acc, gyro, kern_now_ns());
    }
}

// Under lock: the sensor thread, once; -1 when SDL is not running.
static void motion_thread_start(void) {
    if (!state) start();
    if (motion_thread) return;
    if (!input_motion_enabled()) rt_log("input: motion off (TOTK_MOTION=0); it can be turned on while the game runs");
    if (state != 1) motion_thread = -1;
    else {
        if (!plat_thread_spawn(motion_main, NULL, "motion", 0)) rt_fatal("input: cannot start the motion thread");
        motion_thread = 1;
    }
}

void input_motion_start(void) {
    plat_mutex_lock(&lock);
    motion_thread_start();
    plat_mutex_unlock(&lock);
}

void input_motion_calibrate(void) {
    plat_mutex_lock(&lock);
    // The menu can run before the game starts the six-axis sensor (the title screen): the thread starts here then.
    if (input_gyro_calibration_enabled() && input_motion_enabled()) motion_thread_start();
    const char *why = NULL;
    SDL_Gamepad *src = motion_thread == 1 ? motion_source() : NULL;
    if (!input_gyro_calibration_enabled()) why = "gyro_calibration is off";
    else if (!input_motion_enabled()) why = "motion is off (TOTK_MOTION=0)";
    else if (motion_thread != 1) why = "no SDL gamepad support";
    else if (!src) why = "no gamepad";
    // sensors_ready here, not at the sensor thread's next look at a new pad: that look selects the pad's bias and
    // would cancel the attempt that starts below.
    else if (!sensors_ready(src)) why = "the gamepad has no gyro and accelerometer";
    if (why) rt_log("input: calibrate gyro ignored: %s", why);
    else {
        char id[128];
        pad_identity(src, id, sizeof id);
        copy_name(calib_pad_name, sizeof calib_pad_name, SDL_GetGamepadName(src));
        motion_calibrate_start(motion_global(), id, kern_now_ns());
        rt_log("input: gyro calibration started on %s", calib_pad_name);
    }
    plat_mutex_unlock(&lock);
}

int input_gyro_calibration_enabled(void) { return motion_calibration_enabled(); }

int input_motion_calib_state(char *pad, size_t cap) {
    plat_mutex_lock(&lock);
    int st = motion_thread == 1 ? motion_calib_poll(motion_global(), kern_now_ns()) : MOTION_CALIB_NONE;
    if (pad && cap) snprintf(pad, cap, "%s", calib_pad_name);
    plat_mutex_unlock(&lock);
    return st;
}
