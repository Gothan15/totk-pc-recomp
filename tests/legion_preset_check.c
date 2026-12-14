// The Legion 1080p/144 preset (runtime/cfg.c cfg_legion_preset_apply_to / _restore_to) against real files:
// the backup copy is made and verified before anything applies, without it nothing applies, applying twice keeps
// the first copy, and restoring returns every preset key to its exact prior state (value or unset) while keeping
// unrelated settings. Synthetic platform adapters supply real files in the working directory; no game is needed.
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "cfg.h"
#include "platform/platform.h"

static int checks, failures;
static void check(int ok, const char *name) {
    checks++;
    printf("%s %s\n", ok ? "PASS" : "FAIL", name);
    if (!ok) failures++;
}

// Single-threaded adapters. cfg.c itself parses, copies, applies and restores.
void plat_mutex_lock(PlatMutex *m) { (void)m; }
void plat_mutex_unlock(PlatMutex *m) { (void)m; }
uint8_t *plat_file_read(const char *path, uint64_t *size) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    if (fseek(f, 0, SEEK_END)) { fclose(f); return NULL; }
    long n = ftell(f);
    if (n < 0 || fseek(f, 0, SEEK_SET)) { fclose(f); return NULL; }
    uint8_t *data = malloc((size_t)n + 1);
    if (!data) { fclose(f); return NULL; }
    if (fread(data, 1, (size_t)n, f) != (size_t)n) { free(data); fclose(f); return NULL; }
    fclose(f);
    data[n] = 0;
    *size = (uint64_t)n;
    return data;
}
int plat_file_exists(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    fclose(f);
    return 1;
}
int64_t plat_file_size(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return -1;
    int ok = !fseek(f, 0, SEEK_END);
    long n = ok ? ftell(f) : -1;
    fclose(f);
    return n;
}
int plat_file_write_atomic(const char *path, const void *data, size_t n) {
    FILE *f = fopen(path, "wb");
    if (!f) return 0;
    int ok = fwrite(data, 1, n, f) == n;
    return fclose(f) == 0 && ok;
}
void plat_file_delete(const char *path) { remove(path); }
int plat_exe_path(char *out, size_t cap) { return snprintf(out, cap, "./fixture.exe") < (int)cap; }
int plat_screen_size(int *w, int *h) { (void)w; (void)h; return 0; }
int romfs_shaped_prompts_ready(const char *folder, unsigned w, unsigned h) {
    (void)folder; (void)w; (void)h; return 0;
}
void rt_log(const char *fmt, ...) { (void)fmt; }
__attribute__((noreturn)) void rt_fatal(const char *fmt, ...) {
    va_list ap;
    va_start(ap, fmt);
    vfprintf(stderr, fmt, ap);
    va_end(ap);
    exit(2);
}

static const char *INI = "totk.ini", *BACKUP = "totk.ini.before-legion";

static int write_file(const char *path, const char *text) {
    return plat_file_write_atomic(path, text, strlen(text));
}
static char *read_file(const char *path) {
    uint64_t n = 0;
    return (char *)plat_file_read(path, &n);
}
static int eq(const char *a, const char *b) { return a && !strcmp(a, b); }

// The preset's fourteen values, as cfg.c's table spells them.
static const struct { const char *key, *value; } PRESET[] = {
    {"TOTK_OUTPUT_RES", "1920x1080"}, {"TOTK_FPS_LIMIT", "120"}, {"TOTK_FRAME_GEN", "fsr3"},
    {"TOTK_AO_MODE", "xegtao"}, {"TOTK_AO_QUALITY", "medium"}, {"TOTK_VOL_FOG", "light"},
    {"TOTK_SHADOW_RES", "1024"}, {"TOTK_SHADOW_SCALE", "2"}, {"TOTK_SHADOW_RANGE", "250"},
    {"TOTK_FXAA", "smaa_t2x"}, {"TOTK_AA_DEBUG", "0"}, {"TOTK_WATER_REFLECTIONS", "natural"},
    {"TOTK_SURFACE_REFLECTIONS", "soft"}, {"TOTK_GOD_RAYS", "light"},
};
enum { N_PRESET = sizeof PRESET / sizeof *PRESET };

static int preset_in_effect(void) {
    for (int i = 0; i < N_PRESET; i++)
        if (!eq(cfg_get(PRESET[i].key), PRESET[i].value)) return 0;
    return 1;
}

int main(void) {
    // Some preset keys set to other values, the rest unset, one unrelated key, a comment to keep.
    static const char before[] =
        "# my settings\n"
        "[frame rate]\n"
        "fps_limit = 72\n"
        "[display]\n"
        "output_res = 2560x1440\n"
        "ao_quality = ultra\n"
        "fxaa = fxaa\n"
        "TOTK_God_Rays = \"strong\"\n"
        "[audio]\n"
        "volume = 35\n";
    plat_file_delete(INI);
    plat_file_delete(BACKUP);
    check(write_file(INI, before) && cfg_load(INI), "load the starting ini");
    cfg_set("TOTK_VOLUME", "36");   // a pending menu change, not yet written: it is part of the prior state
    check(cfg_legion_preset_apply_to(INI, BACKUP) == 1, "apply succeeds with a backup copy");
    char *copy = read_file(BACKUP);
    check(copy && strstr(copy, "volume = 36\n") && strstr(copy, "fps_limit = 72\n") &&
              strstr(copy, "# my settings\n") && !strstr(copy, "frame_gen"),
          "backup copy holds the exact prior state, pending change included");
    check(preset_in_effect(), "every preset value is in effect in memory");
    char *ini = read_file(INI);
    check(ini && strstr(ini, "fps_limit = 120\n") && strstr(ini, "frame_gen = fsr3\n") &&
              strstr(ini, "shadow_range = 250\n") && strstr(ini, "volume = 36\n"),
          "preset values and the pending change are written to totk.ini");
    free(ini);

    // Changes since the preset: an unrelated key and a preset key tweaked by hand.
    cfg_set("TOTK_VOLUME", "40");
    cfg_set("TOTK_FPS_LIMIT", "90");
    check(cfg_save_to(INI) == 1, "save the changes since the preset");
    check(cfg_legion_preset_apply_to(INI, BACKUP) == 1, "applying again succeeds");
    char *copy2 = read_file(BACKUP);
    check(copy && copy2 && !strcmp(copy, copy2), "applying again keeps the first backup copy, byte for byte");
    free(copy2);
    check(preset_in_effect(), "applying again puts the preset back in effect");

    check(cfg_legion_preset_restore_to(INI, BACKUP) == 1, "restore succeeds");
    check(eq(cfg_get("TOTK_FPS_LIMIT"), "72") && eq(cfg_get("TOTK_OUTPUT_RES"), "2560x1440") &&
              eq(cfg_get("TOTK_AO_QUALITY"), "ultra") && eq(cfg_get("TOTK_FXAA"), "fxaa") &&
              eq(cfg_get("TOTK_GOD_RAYS"), "strong"),
          "restore returns the set keys to their exact prior values, quotes and case read as cfg_load reads them");
    check(!cfg_get("TOTK_FRAME_GEN") && !cfg_get("TOTK_AO_MODE") && !cfg_get("TOTK_VOL_FOG") &&
              !cfg_get("TOTK_SHADOW_RES") && !cfg_get("TOTK_SHADOW_SCALE") && !cfg_get("TOTK_SHADOW_RANGE") &&
              !cfg_get("TOTK_AA_DEBUG") && !cfg_get("TOTK_WATER_REFLECTIONS") &&
              !cfg_get("TOTK_SURFACE_REFLECTIONS"),
          "restore returns the keys the copy never set to unset");
    check(eq(cfg_get("TOTK_VOLUME"), "40"), "restore keeps unrelated settings changed since the preset");
    ini = read_file(INI);
    check(ini && strstr(ini, "fps_limit = 72\n") && !strstr(ini, "frame_gen") && strstr(ini, "volume = 40\n"),
          "the restored state is written to totk.ini");
    free(ini);
    check(!plat_file_exists(BACKUP), "the backup copy is deleted once the restore is written");
    check(cfg_legion_preset_restore_to(INI, BACKUP) == 0, "restoring without a copy does nothing");
    free(copy);

    // The environment fixes a preset key: neither direction can be exact, so apply refuses and makes no copy.
#ifdef _WIN32
    _putenv_s("TOTK_FPS_LIMIT", "60");
#else
    setenv("TOTK_FPS_LIMIT", "60", 1);
#endif
    check(cfg_legion_preset_apply_to(INI, BACKUP) == 0 && !plat_file_exists(BACKUP) &&
              eq(cfg_get("TOTK_FPS_LIMIT"), "60") && eq(cfg_get("TOTK_AO_QUALITY"), "ultra"),
          "an environment-set preset key refuses the apply and changes nothing");
#ifdef _WIN32
    _putenv_s("TOTK_FPS_LIMIT", "");
#else
    unsetenv("TOTK_FPS_LIMIT");
#endif
    check(eq(cfg_get("TOTK_FPS_LIMIT"), "72"), "the file value returns when the variable goes");

    // No copy can be made (the backup path's folder does not exist): nothing applies.
    check(cfg_legion_preset_apply_to(INI, "no-such-dir/totk.ini.before-legion") == 0 &&
              eq(cfg_get("TOTK_FPS_LIMIT"), "72") && !cfg_get("TOTK_FRAME_GEN"),
          "without a backup copy nothing is applied");

    // An empty line does not unset the line before it (cfg_load's rule), and the restore keeps that reading.
    static const char empty_line[] = "[frame rate]\nfps_limit = 90\nfps_limit =\n";
    check(write_file(INI, empty_line) && cfg_load(INI) && eq(cfg_get("TOTK_FPS_LIMIT"), "90"),
          "load an ini whose later empty line leaves the value standing");
    check(cfg_legion_preset_apply_to(INI, BACKUP) == 1 && preset_in_effect(), "apply over the empty-line ini");
    check(cfg_legion_preset_restore_to(INI, BACKUP) == 1 && eq(cfg_get("TOTK_FPS_LIMIT"), "90"),
          "restore keeps the value the empty line never unset");

    // No totk.ini at all: the copy is empty (every preset key unset) and the restore returns to unset.
    plat_file_delete(INI);
    plat_file_delete(BACKUP);
    check(cfg_load(INI) == 0, "load with no ini");
    check(cfg_legion_preset_apply_to(INI, BACKUP) == 1 && plat_file_exists(BACKUP) &&
              plat_file_size(BACKUP) == 0 && preset_in_effect(),
          "apply with no ini makes an empty copy and applies");
    check(cfg_legion_preset_restore_to(INI, BACKUP) == 1 && !cfg_get("TOTK_FPS_LIMIT") &&
              !cfg_get("TOTK_OUTPUT_RES") && !plat_file_exists(BACKUP),
          "restore with an empty copy returns every preset key to unset");

    printf("legion_preset_check: %d checks, %d failures\n", checks, failures);
    return failures ? 1 : 0;
}
