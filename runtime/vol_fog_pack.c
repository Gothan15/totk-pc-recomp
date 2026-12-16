// Volumetric fog palette patch: with TOTK_VOL_FOG light or strong, the native fog is turned off in
// every open-world palette of Pack/EnvPalette.pack.zs as served (a mod's palette stays the base;
// romfs.c vol_fog_overlay), so our raymarched fog (vk_fog.c) replaces it instead of adding to it.
// The archive is recompressed with the game's own pack.zsdic dictionary; the game files stay untouched.
//
// The palette tables ship as BYML v2 and v7 side by side (of the pack's 276 members 145 are v2), so
// the version check must take both: requiring v7 would leave the ground climates' palettes fogged by
// the game under ours. The dictionary, key table and float entries this walk reads have the same
// layout in v2 and v7.
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>

#include "host.h"

#define MAX_RAW (64u << 20)
#define ZSDIC "Pack/ZsDic.pack.zs"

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

// ---- BYML by path (for --probe-vol-fog: a float field of a palette table)

// (type, offset of the entry's value) of the field at the slash separated path, or 0. The key table and every
// entry stay inside the file.
static int byml_leaf(const uint8_t *p, size_t n, const char *path, uint8_t *type, size_t *voff) {
    uint32_t key_off, off;
    unsigned version = n >= 4 ? (unsigned)p[2] | (unsigned)p[3] << 8 : 0;
    if (n < 16 || memcmp(p, "YB", 2) || version < 2 || version > 7) return 0;   // v2 and v7 share this layout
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

int vol_fog_get_f32(const void *data, size_t n, const char *path, float *v) {
    uint8_t type;
    size_t off;
    if (!byml_leaf(data, n, path, &type, &off) || type != 0xd2) return 0;
    memcpy(v, (const uint8_t *)data + off, 4);
    return 1;
}

//
// TOTK_VOL_FOG light or strong replaces the game's fog with our raymarched fog, so the palette fields
// that drive the native one are turned off in place, in every member of Pack/EnvPalette.pack.zs (the
// scripted palettes too: a cutscene's air is still air, and our fog covers it; the cave pack is never
// passed here). The fields, from the palettes themselves and from what fog-removing mods move
// (Serfrost's Defogger pushes FogStart, FogEnd and YFogStart out and lowers VolumeMaskIntensity):
// FogStart, FogEnd and YFogStart a thousandfold out (beyond any view the game draws; a FogEnd of 0
// becomes 100000, not 0), the Y-fog alpha and the volume-mask intensity zeroed. The sky's scattering
// parameters (SkyRParam_*, AfParam_*, SfParam_*) keep their values: they shape the sky the game
// draws, which our fog does not replace. BYML v2 and v7 alike: requiring v7
// would leave the 145 v2 palettes (the ground's climates among them) fogged by the game under ours.

// A float leaf the fog-off walk writes, and its new value; 0 keeps the leaf.
static int fog_off(const char *parent, const char *key, float *v) {
    if (!strcmp(key, "FogEnd")) { *v = *v * 1000.0f > 100000.0f ? *v * 1000.0f : 100000.0f; return 1; }
    if (!strcmp(key, "FogStart") || !strcmp(key, "YFogStart")) { *v *= 1000.0f; return 1; }
    if (!strcmp(key, "VolumeMaskIntensity") || !strcmp(key, "CalcVolumeMaskIntencity")) { *v = 0.0f; return 1; }
    if (!strcmp(key, "A") && parent && !strcmp(parent, "YFogColor")) { *v = 0.0f; return 1; }
    return 0;
}

static int walk_fog_dict(uint8_t *p, size_t n, size_t key_off, size_t nkeys, size_t off, const char *parent,
                         int depth, int *changed, int *skipped) {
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
            float f;
            memcpy(&f, &value, 4);
            if (fog_off(parent, key, &f)) {
                memcpy(p + e + 4, &f, 4);
                (*changed)++;
            }
        } else if (vt == BYML_DICT_A || vt == BYML_DICT_B) {
            if (!walk_fog_dict(p, n, key_off, nkeys, value, key, depth + 1, changed, skipped)) (*skipped)++;
        }
    }
    return 1;
}

// One palette table with the native fog turned off; the number of values written, or -1 when it is not
// a BYML table this walk reads (v2 and v7 ship side by side in the pack).
int vol_fog_patch_table(void *data, size_t n) {
    uint8_t *p = data;
    unsigned version = n >= 4 ? (unsigned)p[2] | (unsigned)p[3] << 8 : 0;
    if (n < 16 || memcmp(p, "YB", 2) || version < 2 || version > 7) return -1;
    uint32_t key_off, root;
    if (!u32_at(p, n, 4, &key_off) || !u32_at(p, n, 12, &root)) return -1;
    if (key_off > n || n - key_off < 4 || p[key_off] != BYML_KEYS) return -1;
    size_t nkeys = u24_at(p, key_off + 1);
    if (key_off + 4 + nkeys * 4 > n) return -1;
    int changed = 0, skipped = 0;
    if (!walk_fog_dict(p, n, key_off, nkeys, root, "", 0, &changed, &skipped)) return -1;
    return changed;
}

// The .bgyml members of the SARC pack p[0..n) with the fog off, in place: the fields written, or -1
// when the archive is not a SARC this code can walk (the caller then serves the original, and the
// native fog stays: vk_fog.c's log line says the replacement did not happen).
static int vol_fog_patch_pack(void *data, size_t n, int *members, int *tables, int *refused) {
    uint8_t *p = data;
    uint16_t head, bom, count;
    uint32_t data_off;
    *members = *tables = *refused = 0;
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
            (*members)++;
            int got = vol_fog_patch_table(p + data_off + lo, (size_t)(hi - lo));
            if (got < 0) { (*refused)++; continue; }
            if (got > 0) (*tables)++;
            changed += got;
        }
        if (pass) return changed;
    }
    return 0;
}

// The decompressed pack with its native fog turned off and compressed again with the game's
// dictionary: malloc'd bytes in *out. 0 keeps the pack as served, with the reason in the log (the
// native fog then stays, and vk_fog.c still runs over it: the log is the tell).
int vol_fog_pack_build(const char *rel, const void *in, size_t n, const void *zsdic, size_t zsdic_n,
                       void **out, size_t *out_n) {
    *out = NULL;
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
        rt_log("volumetric fog: no pack.zsdic in %s; the native fog stays", ZSDIC);
        goto done;
    }
    unsigned long long rn = ZSTD_getFrameContentSize(in, n);
    unsigned id = ZSTD_getDictID_fromFrame(in, n);
    dd = ZSTD_createDDict(dics + dic_at, dic_n);
    if (!dd || id != ZSTD_getDictID_fromDDict(dd) || rn == ZSTD_CONTENTSIZE_UNKNOWN || rn == ZSTD_CONTENTSIZE_ERROR ||
        rn > MAX_RAW || !(raw = malloc((size_t)rn))) {
        rt_log("volumetric fog: %s is not a pack.zsdic frame with a size; the native fog stays", rel);
        goto done;
    }
    ZSTD_DCtx *dctx = ZSTD_createDCtx();
    size_t got = dctx ? ZSTD_decompress_usingDDict(dctx, raw, (size_t)rn, in, n, dd) : 0;
    ZSTD_freeDCtx(dctx);
    int members = 0, tables = 0, refused = 0;
    int fields = got == rn ? vol_fog_patch_pack(raw, (size_t)rn, &members, &tables, &refused) : -1;
    if (fields <= 0) {
        rt_log("volumetric fog: %s: nothing patched (%d palette members, %d refused); the native fog stays",
               rel, members, refused);
        goto done;
    }
    cd = ZSTD_createCDict(dics + dic_at, dic_n, 15);
    size_t cap = ZSTD_compressBound((size_t)rn), zn = 0;
    ZSTD_CCtx *cctx = cd ? ZSTD_createCCtx() : NULL;
    if (cctx && (z = malloc(cap))) zn = ZSTD_compress_usingCDict(cctx, z, cap, raw, (size_t)rn, cd);
    ZSTD_freeCCtx(cctx);
    if (!z || !zn || ZSTD_isError(zn)) {
        rt_log("volumetric fog: %s cannot be compressed again; the native fog stays", rel);
        goto done;
    }
    *out = z;
    *out_n = zn;
    z = NULL;
    ok = 1;
    rt_log("volumetric fog: %s: native fog off, %d values in %d of %d palettes (%d refused), TOTK_VOL_FOG",
           rel, fields, tables, members, refused);
done:
    free(z);
    free(raw);
    free(dics);
    ZSTD_freeDDict(dd);
    ZSTD_freeCDict(cd);
    return ok;
}
