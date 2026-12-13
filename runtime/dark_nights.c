// Dark nights: TOTK_DARK_NIGHTS (off, light or strong, read at start) darkens the open world's nights in the
// palette tables themselves, the way palette mods do, without touching the game's files.
//
// How the game's nights work (from the game's own tables): a climate's
// EnvPaletteTimeTable names one palette per part of the day, and the Night slot names the palettes whose member
// names carry _Night (MainField_Akkala_5_Night and its kin, 24 of them in the open world, each a complete palette
// of some 84 values). Hyrule Rebeautified's darker nights come from those palettes: the mod gives climates that
// shipped without a time table one in its Bootup edits, so the night palette takes over after dark instead of the
// static one. This patch cannot assign time tables (that is Bootup surgery, not a palette value), but where a
// night palette does rule, it can be darkened directly: the patch scales, in place so a table keeps its size, the
// brightness values of every _Night member of the served Pack/EnvPalette.pack.zs — the channels (R, G, B) of
// every colour (the background light, fog, sky sun, volume mask and Y-fog colours, and the clouds' ColorBase,
// ColorShadow, ColorHilight and ColorBackLight) and every intensity (BgDifIntensity, SkySunColorIntensity,
// VolumeMaskIntensity, BloomIntensity, the clouds' Intensity* and BacklightPower). Alpha channels, distances,
// thresholds and the sky's shape parameters keep their values, and so do the scripted palettes (Dm_, Prequel_,
// BloodyMoon, Ganondorf, AnimalMaster, EndOfWorld, DLC2): a cutscene's authored night is not the open world's.
//
// romfs.c serves the result in place of the pack as served (dark_nights_overlay), so the patch applies over
// the final palette: a mod's EnvPalette is its base. The archive is recompressed with the game's own
// pack.zsdic dictionary. Levels:
// light scales by 0.7, strong by 0.45 (the factor of the cloud darkening its author picked for Hyrule
// Rebeautified's night palettes, here applied to the whole palette).
//
// The palette tables ship as BYML v2 and v7 side by side (of the pack's 276 members 145 are v2, and 16 of the
// 23 open-world night palettes are v2: Akkala, Eldin, Faron, Gerudo, Hebra, Hyrule Field and their kin), so
// the version check must take both: requiring v7 patched only the 7 sky and special night palettes and left
// the ground's nights at the game's brightness, which read as the setting doing nothing. The dictionary,
// key table and float entries this walk reads have the same layout in v2 and v7.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>

#include "cfg.h"
#include "host.h"

#define MAX_RAW (64u << 20)
#define ZSDIC "Pack/ZsDic.pack.zs"

static const float level_factor[] = {1.0f, 0.70f, 0.45f};
static const char *const level_names[] = {"off", "light", "strong"};

// The level the settings name now; 0 (off) for "off" and for a value the menu cannot write.
int dark_nights_level(void) {
    const char *v = cfg_value("TOTK_DARK_NIGHTS");
    if (!v) return 0;
    for (int i = 1; i < (int)(sizeof level_names / sizeof *level_names); i++)
        if (!strcmp(v, level_names[i])) return i;
    return 0;
}

static int u16_at(const uint8_t *p, size_t n, size_t off, uint16_t *v) {
    if (off > n || n - off < 2) return 0;
    memcpy(v, p + off, 2);
    return 1;
}

static int u32_at(const uint8_t *p, size_t n, size_t off, uint32_t *v) {
    if (off > n || n - off < 4) return 0;
    memcpy(v, p + off, 4);
    return 1;
}

static size_t u24_at(const uint8_t *p, size_t off) {
    return (size_t)p[off] | (size_t)p[off + 1] << 8 | (size_t)p[off + 2] << 16;
}

// SARC member `name` of the archive p[0..n): its start and size; 0 when it is not there. The layout is the one
// camera_speed.c reads (SFAT entries of 16 bytes, 4-byte aligned names in SFNT, data at the header's offset).
static int sarc_member(const uint8_t *p, size_t n, const char *name, size_t *at, size_t *size) {
    uint32_t data;
    uint16_t head, count, bom;
    if (n < 0x14 || memcmp(p, "SARC", 4)) return 0;
    if (!u16_at(p, n, 4, &head) || !u16_at(p, n, 6, &bom) || bom != 0xfeff || !u32_at(p, n, 12, &data) ||
        head + 12u > n || memcmp(p + head, "SFAT", 4))
        return 0;
    if (!u16_at(p, n, head + 6, &count)) return 0;
    size_t names = head + 12 + (size_t)count * 16;
    if (names + 8 > n || memcmp(p + names, "SFNT", 4)) return 0;
    names += 8;
    for (unsigned i = 0; i < count; i++) {
        uint32_t attr, lo, hi;
        size_t e = head + 12 + (size_t)i * 16;
        if (!u32_at(p, n, e + 4, &attr) || !u32_at(p, n, e + 8, &lo) || !u32_at(p, n, e + 12, &hi)) return 0;
        size_t s = names + (size_t)(attr & 0xffffff) * 4, len = strlen(name);
        if (!(attr >> 24) || s + len + 1 > n || memcmp(p + s, name, len + 1)) continue;
        if (lo > hi || data > n || (size_t)hi > n - data) return 0;
        *at = data + lo;
        *size = hi - lo;
        return 1;
    }
    return 0;
}

// ---- BYML walking (the palette tables are v2 and v7; this walks every entry)

enum { BYML_DICT_A = 0xc1, BYML_DICT_B = 0xc4, BYML_KEYS = 0xc2, BYML_F32 = 0xd2 };

// The key table's string for index kidx, copied into buf; 0 when the index or the string leaves the file.
static int key_name(const uint8_t *p, size_t n, size_t key_off, size_t nkeys, size_t kidx, char *buf, size_t bufsz) {
    uint32_t koff;
    if (kidx >= nkeys || !u32_at(p, n, key_off + 4 + kidx * 4, &koff)) return 0;
    size_t s = key_off + koff;
    if (s >= n) return 0;
    size_t sl = strnlen((const char *)p + s, n - s);
    if (sl >= bufsz) sl = bufsz - 1;
    memcpy(buf, p + s, sl);
    buf[sl] = 0;
    return 1;
}

// A float leaf darkens the night when it is a colour channel (R, G or B of a *Color map) or an intensity (any
// *Intensity*, the clouds' BacklightPower). Alpha, distances and thresholds do not.
static int darkens(const char *parent, const char *key) {
    if (!strcmp(key, "R") || !strcmp(key, "G") || !strcmp(key, "B")) return parent && strstr(parent, "Color") != NULL;
    return strstr(key, "Intensity") != NULL || !strcmp(key, "BacklightPower");
}

// Every float of the dict at off, and of the dicts under it, scaled where darkens() says; the values written
// go to *changed. A subtree this walk cannot read (a node type it does not know, an entry past the file) is
// skipped and counted in *skipped, never fatal to the table: one odd node must not leave a whole night
// palette at the game's brightness. 0 only when the dict at off itself is not one.
static int walk_dict(uint8_t *p, size_t n, size_t key_off, size_t nkeys, size_t off, const char *parent, int depth,
                     float k, int *changed, int *skipped) {
    if (depth > 6 || off > n - 4 || (p[off] != BYML_DICT_A && p[off] != BYML_DICT_B)) return 0;
    size_t count = u24_at(p, off + 1), entries = off + 4;
    if (count > (n - entries) / 8) return 0;
    for (size_t i = 0; i < count; i++) {
        size_t e = entries + i * 8;
        size_t kidx = u24_at(p, e);
        uint8_t vt = p[e + 3];
        uint32_t value;
        char key[64];
        if (!u32_at(p, n, e + 4, &value) || !key_name(p, n, key_off, nkeys, kidx, key, sizeof key)) {
            (*skipped)++;
            continue;
        }
        if (vt == BYML_F32) {
            if (darkens(parent, key)) {
                float f;
                memcpy(&f, &value, 4);
                f *= k;
                memcpy(p + e + 4, &f, 4);
                (*changed)++;
            }
        } else if (vt == BYML_DICT_A || vt == BYML_DICT_B) {
            if (!walk_dict(p, n, key_off, nkeys, value, key, depth + 1, k, changed, skipped)) (*skipped)++;
        }
    }
    return 1;
}

// One palette table with the level applied; the number of values written, or -1 when it is not a BYML table
// this walk reads (v2 and v7 ship side by side in the pack; the layouts it uses are the same in both).
int dark_nights_patch_table(void *data, size_t n, int level) {
    uint8_t *p = data;
    if (level < 1 || level >= (int)(sizeof level_factor / sizeof *level_factor)) return 0;
    unsigned version = n >= 4 ? (unsigned)p[2] | (unsigned)p[3] << 8 : 0;
    if (n < 16 || memcmp(p, "YB", 2) || version < 2 || version > 7) return -1;
    uint32_t key_off, root;
    if (!u32_at(p, n, 4, &key_off) || !u32_at(p, n, 12, &root)) return -1;
    if (key_off > n || n - key_off < 4 || p[key_off] != BYML_KEYS) return -1;
    size_t nkeys = u24_at(p, key_off + 1);
    if (key_off + 4 + nkeys * 4 > n) return -1;
    int changed = 0, skipped = 0;
    if (!walk_dict(p, n, key_off, nkeys, root, "", 0, level_factor[level], &changed, &skipped)) return -1;
    return changed;
}

// A pack member is a night palette when its name carries _Night and none of the scripted marks.
static int night_member(const char *name) {
    static const char *const scripted[] = {"Dm_", "DmT_", "Prequel_", "BloodyMoon", "Ganondorf", "AnimalMaster",
                                           "EndOfWorld", "DLC2"};
    const char *base = strrchr(name, '/');
    base = base ? base + 1 : name;
    if (!strstr(base, "_Night")) return 0;
    for (size_t i = 0; i < sizeof scripted / sizeof *scripted; i++)
        if (strstr(base, scripted[i])) return 0;
    return 1;
}

// What one pack pass found, for the log line that proves the patch applied (and, when it did not, why not:
// no night members at all, or members whose tables were refused).
typedef struct { int members, night, tables, refused; } NightStats;

// The .bgyml night palettes of the SARC pack p[0..n) patched in place: the fields written, or -1 when the
// archive is not a SARC this code can walk (the caller then serves the original). The first pass checks every
// member's extent so a broken archive is never served half patched.
static int dark_nights_patch_pack(void *data, size_t n, int level, NightStats *st) {
    uint8_t *p = data;
    uint16_t head, bom, count;
    uint32_t data_off;
    *st = (NightStats){0};
    if (n < 0x14 || memcmp(p, "SARC", 4)) return -1;
    if (!u16_at(p, n, 4, &head) || !u16_at(p, n, 6, &bom) || bom != 0xfeff || !u32_at(p, n, 12, &data_off) ||
        data_off > n || head + 12u > n || memcmp(p + head, "SFAT", 4) || !u16_at(p, n, head + 6, &count))
        return -1;
    size_t sfnt = head + 12 + (size_t)count * 16;
    if (sfnt + 8 > n || memcmp(p + sfnt, "SFNT", 4)) return -1;
    size_t strings = sfnt + 8;
    for (unsigned pass = 0; pass < 2; pass++) {
        int changed = 0;
        for (unsigned i = 0; i < count; i++) {
            size_t e = head + 12 + (size_t)i * 16;
            uint32_t attr, lo, hi;
            if (!u32_at(p, n, e + 4, &attr) || !u32_at(p, n, e + 8, &lo) || !u32_at(p, n, e + 12, &hi)) return -1;
            if (!(attr >> 24)) continue;
            size_t s = strings + (size_t)(attr & 0xffffff) * 4;
            if (s >= n) return -1;
            size_t sl = strnlen((const char *)p + s, n - s);
            if (sl < 6 || memcmp(p + s + sl - 6, ".bgyml", 6)) continue;
            if (lo > hi || (size_t)hi > n - data_off) return -1;
            if (!pass) continue;
            st->members++;
            char name[256];
            if (sl >= sizeof name) continue;
            memcpy(name, p + s, sl);
            name[sl] = 0;
            if (!night_member(name)) continue;
            st->night++;
            int got = dark_nights_patch_table(p + data_off + lo, (size_t)(hi - lo), level);
            if (got < 0) { st->refused++; continue; }   // a table this walk cannot read; the log counts it
            if (got > 0) st->tables++;
            changed += got;
        }
        if (pass) return changed;
    }
    return 0;
}

// The decompressed pack with its night palettes patched and compressed again with the game's dictionary:
// malloc'd bytes in *out. 0 keeps the pack as served, with the reason in the log.
int dark_nights_pack_build(const char *rel, const void *in, size_t n, const void *zsdic, size_t zsdic_n,
                           void **out, size_t *out_n) {
    int level = dark_nights_level();
    *out = NULL;
    if (!level) return 0;
    int ok = 0;
    uint8_t *dics = NULL, *raw = NULL;
    ZSTD_DDict *dd = NULL;
    ZSTD_CDict *cd = NULL;
    void *z = NULL;
    unsigned long long dn = ZSTD_getFrameContentSize(zsdic, zsdic_n);
    size_t dic_at, dic_n;
    if (dn == ZSTD_CONTENTSIZE_UNKNOWN || dn == ZSTD_CONTENTSIZE_ERROR || dn > MAX_RAW || !(dics = malloc((size_t)dn)) ||
        ZSTD_decompress(dics, (size_t)dn, zsdic, zsdic_n) != dn ||
        !sarc_member(dics, (size_t)dn, "pack.zsdic", &dic_at, &dic_n)) {
        rt_log("dark nights: no pack.zsdic in %s; the nights keep the game's brightness", ZSDIC);
        goto done;
    }
    unsigned long long rn = ZSTD_getFrameContentSize(in, n);
    unsigned id = ZSTD_getDictID_fromFrame(in, n);
    dd = ZSTD_createDDict(dics + dic_at, dic_n);
    if (!dd || id != ZSTD_getDictID_fromDDict(dd) || rn == ZSTD_CONTENTSIZE_UNKNOWN || rn == ZSTD_CONTENTSIZE_ERROR ||
        rn > MAX_RAW || !(raw = malloc((size_t)rn))) {
        rt_log("dark nights: %s is not a pack.zsdic frame with a size; the nights keep the game's brightness", rel);
        goto done;
    }
    ZSTD_DCtx *dctx = ZSTD_createDCtx();
    size_t got = dctx ? ZSTD_decompress_usingDDict(dctx, raw, (size_t)rn, in, n, dd) : 0;
    ZSTD_freeDCtx(dctx);
    NightStats st = {0};
    int fields = got == rn ? dark_nights_patch_pack(raw, (size_t)rn, level, &st) : -1;
    if (fields <= 0) {
        rt_log("dark nights: %s: nothing patched (%d palette members, %d night palettes, %d refused); "
               "the game's values stay", rel, st.members, st.night, st.refused);
        goto done;
    }
    cd = ZSTD_createCDict(dics + dic_at, dic_n, 15);
    size_t cap = ZSTD_compressBound((size_t)rn), zn = 0;
    ZSTD_CCtx *cctx = cd ? ZSTD_createCCtx() : NULL;
    if (cctx && (z = malloc(cap))) zn = ZSTD_compress_usingCDict(cctx, z, cap, raw, (size_t)rn, cd);
    ZSTD_freeCCtx(cctx);
    if (!z || !zn || ZSTD_isError(zn)) {
        rt_log("dark nights: %s cannot be compressed again; the nights keep the game's brightness", rel);
        goto done;
    }
    *out = z;
    *out_n = zn;
    z = NULL;
    ok = 1;
    rt_log("dark nights: %s: %d values in %d of %d night palettes (%d palette members, %d refused), "
           "level %s (TOTK_DARK_NIGHTS)", rel, fields, st.tables, st.night, st.members, st.refused,
           level_names[level]);
done:
    free(z);
    free(raw);
    free(dics);
    ZSTD_freeDDict(dd);
    ZSTD_freeCDict(cd);
    return ok;
}

// ---- BYML v7 by path (for --probe-dark-nights: a float field of a palette table)

// (type, offset of the entry's value) of the field at the slash separated path, or 0. The key table and every
// entry stay inside the file.
static int byml_leaf(const uint8_t *p, size_t n, const char *path, uint8_t *type, size_t *voff) {
    uint32_t key_off, off;
    if (n < 16 || memcmp(p, "YB", 2) || ((unsigned)p[2] | (unsigned)p[3] << 8) != 7) return 0;
    if (!u32_at(p, n, 4, &key_off) || !u32_at(p, n, 12, &off)) return 0;
    if (key_off > n || n - key_off < 4 || p[key_off] != 0xc2) return 0;
    size_t nkeys = u24_at(p, key_off + 1);
    if (key_off + 4 + nkeys * 4 > n) return 0;
    const char *part = path;
    for (;;) {
        while (*part == '/') part++;
        const char *slash = strchr(part, '/');
        size_t len = slash ? (size_t)(slash - part) : strlen(part);
        if (!len || off > n - 4 || (p[off] != 0xc1 && p[off] != 0xc4)) return 0;
        size_t count = u24_at(p, off + 1), entries = off + 4;
        if (count > (n - entries) / 8) return 0;
        int hit = 0;
        uint8_t vt = 0;
        size_t value_off = 0;
        uint32_t value = 0;
        for (size_t i = 0; i < count; i++) {
            size_t e = entries + i * 8;
            size_t kidx = u24_at(p, e);
            uint32_t koff;
            if (kidx >= nkeys || !u32_at(p, n, key_off + 4 + kidx * 4, &koff)) return 0;
            size_t s = key_off + koff;
            if (s >= n) return 0;
            size_t sl = strnlen((const char *)p + s, n - s);
            if (sl != len || memcmp(p + s, part, len)) continue;
            vt = p[e + 3];
            if (!u32_at(p, n, e + 4, &value)) return 0;
            value_off = e + 4;
            hit = 1;
            break;
        }
        if (!hit) return 0;
        if (!slash) {
            *type = vt;
            *voff = value_off;
            return 1;
        }
        if (vt != 0xc1 && vt != 0xc4) return 0;
        off = value;
        part = slash + 1;
    }
}

int dark_nights_get_f32(const void *data, size_t n, const char *path, float *v) {
    uint8_t type;
    size_t off;
    if (!byml_leaf(data, n, path, &type, &off) || type != 0xd2) return 0;
    memcpy(v, (const uint8_t *)data + off, 4);
    return 1;
}
