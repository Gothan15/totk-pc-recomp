// Settings: the TOTK_* environment variables, with totk.ini next to totk.exe behind them.
#pragma once

// getenv for a setting: the environment variable when set, else the totk.ini key (the name without "TOTK_", any
// case), else the device profile's default (cfg.c: the Steam Deck), else NULL. Same string semantics as getenv; the pointer stays valid for the process (a value cfg_set replaces
// is kept). A name without the TOTK_ prefix goes to getenv unchanged. Safe from any thread once cfg_init has returned.
const char *cfg_get(const char *name);

// Reads totk.ini once, from mem_init after the address space is claimed and before any setting is read. Logs the file, its key count, unknown keys and environment overrides.
void cfg_init(void);

// Replaces the loaded keys with those of the file at path (tests). 1 when the file was read, 0 when missing.
// Not thread-safe: nothing else may call cfg_get meanwhile.
int cfg_load(const char *path);

// Live settings (the in-game menu). cfg_set stores value as the totk.ini value of name (TOTK_ prefixed), marks it for
// cfg_save and bumps cfg_version. cfg_get returns it unless the environment sets name. Any thread.
void cfg_set(const char *name, const char *value);
// Bumped by every cfg_set. A consumer that keeps a parsed value compares this with the number it last saw (one atomic
// load) and parses again when it changed.
unsigned cfg_version(void);
// 1 when the environment sets name: cfg_set cannot change what cfg_get returns (the menu greys the setting out).
int cfg_from_env(const char *name);
// 1 when the player set name (the environment or totk.ini), 0 when cfg_get gives a device profile's default or NULL.
int cfg_is_set(const char *name);
// The game resolutions of another shape than 16:9, in menu order: 21:9 and 32:9 monitors, 16:10 screens
// (the Steam Deck's 1280x800, handhelds and laptops), 3:2 screens (Surface and Framework laptops and
// tablets), 4:3 screens (CRT monitors, iPads) and 19.5:9 and 20:9 phone screens (streamed to a phone).
// This is the one definition: cfg.c SHAPED and ui/menu.cpp row_output_res expand it, and
// installer/screens.py ASPECT_SIZES is its Python copy, held to it by tests/source_guards_check.py.
#define CFG_SHAPED_SIZES(X) \
    X(2560, 1080) X(3440, 1440) X(3840, 1600) X(5120, 2160) \
    X(3840, 1080) X(5120, 1440) X(7680, 2160) \
    X(1280, 800) X(1680, 1050) X(1920, 1200) X(2560, 1600) \
    X(1920, 1280) X(2160, 1440) X(2256, 1504) X(2880, 1920) X(3000, 2000) \
    X(1440, 1080) X(1600, 1200) X(2048, 1536) X(2732, 2048) \
    X(2340, 1080) X(3120, 1440) X(2400, 1080) X(3200, 1440)

// The folder size of w x h's shape (cfg.c SHAPED: the closest aspect ratio within 1%, the first of equal ones; an
// unlisted shape from 4:3 to 32:9 keeps w x h), the one romfs-patches-<w>x<h> the setup writes for it. 0 for 16:9 and
// for a shape without a UI layout (portrait, narrower than 4:3, wider than 32:9).
int cfg_shape_size(unsigned w, unsigned h, unsigned out[2]);
// The size output_res defaults to on this display (its shape, cfg.c screen_default) while the player set no
// output_res, also when the default stays 1920x1080 because that shape lacks the prompts' folder. The generator the game
// starts for missing folders (romfs.c romfs_folders_prepare) makes them for this size, so after a prompts change the
// next start takes the display's shape again. 0 when the player set output_res, a device profile is in use or the
// display is 16:9.
int cfg_screen_size(unsigned out[2]);
// The device profile in use, "deck" or "desktop" (TOTK_DEVICE_PROFILE, else what the machine is).
const char *cfg_device_profile(void);
// Writes the keys cfg_set changed since the last save into totk.ini next to totk.exe (cfg_save_to: the file at path).
// Only those lines change: the last line of a changed key gets the new value, a missing key goes under its section
// (after the commented example line of the key when the section has one; the section is added at the end of the file
// when missing), comments and every other line stay byte for byte. 1 on success or with nothing to write.
int cfg_save(void);
int cfg_save_to(const char *path);

// Reset (the menu's "Reset all settings to defaults"). Removes the active line of each key (names without TOTK_, any
// case) from totk.ini at the next cfg_save and its value from memory, so the consumer's own default applies again; the
// commented example lines stay. Keys the environment sets are skipped. Bumps cfg_version. Returns how many it reset.
int cfg_reset(const char *const *keys, int n);
// 0 when the last cfg_save / cfg_save_to failed to write (the values stay set in memory, the next save tries again).
int cfg_last_save_ok(void);

// The Legion 1080p/144 preset (the Screen tab's two buttons): one coherent set for a GTX 1660 Ti at 1920x1080 on a
// 144 Hz panel (120 fps cap with FSR 3 frame generation, XeGTAO medium, light volumetric fog, 1024 shadow map at
// scale 2 with 250 % cascade range, SMAA T2x, moderate reflections, light god rays). Applying first flushes any
// pending change to totk.ini, then copies totk.ini byte for byte to totk.ini.before-legion beside it and checks the
// copy reads back identical; without that copy nothing is applied. A copy already there is kept, not overwritten, so
// applying twice still restores the state from before the first apply. Restoring puts every preset key back to the
// copy's exact state (its value, or unset when the copy has no line for it) through cfg_set / cfg_reset, so live
// settings follow at once and unrelated settings changed since are kept; the copy is deleted once the restore is
// written. Either direction refuses, changing nothing, while the environment sets a preset key: the environment
// wins over totk.ini, so neither the preset nor the exact restore could take effect for that key. 1 on success.
// The _to forms name the files (tests); the plain forms use totk.ini beside the executable.
int cfg_legion_preset_apply(void);
int cfg_legion_preset_restore(void);
int cfg_legion_preset_backup(void);   // 1 while totk.ini.before-legion is there to restore from
int cfg_legion_preset_apply_to(const char *ini, const char *backup);
int cfg_legion_preset_restore_to(const char *ini, const char *backup);
// Every setting with a value, for a bug report ("Copy system info"): the totk.ini and cfg_set keys (name without
// TOTK_, upper case; from_env 0), then the known TOTK_ variables the environment sets (from_env 1).
void cfg_each_active(void (*cb)(const char *key, const char *value, int from_env, void *ctx), void *ctx);

// What the menu knows about a setting. key: without TOTK_, upper case. def: what the consumer uses when the key is
// unset ("" = no fixed default, the consumer picks per machine). values: "0|1", "mailbox|fifo|immediate", a range
// "0..300", or NULL for free text. live: applies at once; the others are read at start.
typedef struct { const char *key, *def, *values; int live; } CfgMeta;
// The row of key (prefix and case ignored); NULL for a key the menu does not show.
const CfgMeta *cfg_meta(const char *key);
// The i-th row (0-based, table order); NULL past the last.
const CfgMeta *cfg_meta_at(int i);

// The setting's value for consumers: the environment or totk.ini value, else the CfgMeta default. name has the TOTK_
// prefix, like cfg_get; a name without a row is a bug (rt_fatal). A row with an empty default has no fixed value: its
// consumer reads cfg_get and keeps its own "unset" branch. An empty value counts as unset.
const char *cfg_value(const char *name);
// cfg_value parsed. Invalid or non-finite values, and integers outside int's range, give the default's number.
// Finite doubles retain their value, including underflow to zero; consumers apply each setting's range.
// cfg_bool: "0" is false, anything else true.
int cfg_int(const char *name);
double cfg_double(const char *name);
int cfg_bool(const char *name);
// The 3D scene upscaler the settings name now: "off", "dlss", "fsr3" or "fsr4" (scene_upscaler; without it dlaa = 1 is
// "dlss").
// The engine in use is the one named at start (vk_dlaa.c vk_upscaler_engine).
const char *cfg_scene_upscaler(void);
// vk_dlaa.c, the 3D scene upscaler (scene_upscaler): the engine picked at start (UPSCALER_*),
// 1 while the settings still name it (the menu switches it off at once), the engine that is running (it
// ran and has not failed; 0 none), and why an engine cannot run here (UPSCALER_MISSING_*, 0 it can).
// UPSCALER_FSR4 is AMD's FSR 4 from its FSR SDK libraries (vk_ffx.c), Windows only (UPSCALER_MISSING_OS elsewhere).
enum { UPSCALER_OFF, UPSCALER_DLSS, UPSCALER_FSR3, UPSCALER_FSR4 };
enum { UPSCALER_MISSING_GPU = 1, UPSCALER_MISSING_DLL, UPSCALER_MISSING_OS };
int vk_upscaler_engine(void);
int vk_upscaler_on(void);
int vk_upscaler_running(void);
int vk_upscaler_missing(int engine);
