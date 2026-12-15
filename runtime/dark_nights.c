// Dark nights: TOTK_DARK_NIGHTS (off, light or strong, read at start) gives the open world real, neutral dark
// nights in the palette tables themselves, the way palette mods do, without touching the game's files.
//
// Why the palettes alone did nothing: the surface and sky climates of the shipped game name no
// EnvPaletteTimeTable at all in their ResClimate tables (Pack/Bootup.Nin_NX_NVN.pack.zs), so the engine
// computes their palette from the sun and the climate's FeatureColor/Calc* values and the authored _Night
// palettes of Pack/EnvPalette.pack.zs never rule outside scripted areas. Darkening those palettes therefore
// changed nothing on the surface, however many values were written. Hyrule Rebeautified's nights work because
// the mod first assigns each such climate a time table in its Bootup edits, so the authored palettes take over
// for the whole day, and only then do its night values matter.
//
// So this patch does both halves, over the packs as served (a mod's packs stay the base; romfs.c
// dark_nights_overlay):
// 1. Bootup: a surface or sky climate that names no time table (absent or empty) is given the authored table
//    for its region (the assignment palette mods use: HyrulePlainClimate takes Prequel_MainField_Bluesky, the
//    Eldin climates MainField_Eldin, and so on; climate_tables below). A climate a mod already assigned, and
//    every underground, depths and scripted climate, is left alone, so with Hyrule Rebeautified installed this
//    half writes almost nothing and the mod's own look stays. The price of the mechanism is the mod's price:
//    the day, too, takes the authored palettes instead of the computed one.
// 2. EnvPalette: every open-world _Night palette is darkened and neutralised. The shipped night colours are
//    strongly blue (the main field's background light is R 0.425 G 0.6 B 0.8, its fog pure blue, its horizon
//    fog teal), and scaling every channel by one factor keeps that ratio, so a merely darker night stays a
//    blue night. Each colour is therefore mixed toward its own luminance first (a real night is desaturated),
//    its blue channel is cut further, and the fog, horizon-fog and volume-mask colours are scaled by the
//    factor twice: they have no intensity of their own, while the background light is colour times intensity
//    and so falls by the square, and without the second factor the blue glow would grow relative to the
//    ambient it sits in. Intensities (BgDifIntensity, VolumeMaskIntensity and BloomIntensity) scale by the
//    factor once. The sky's own lights do not: a cloud colour times its intensity, and the sun/moon/stars'
//    SkySunColorIntensity, would fall by the square like the ambient and crush the cloud and moon gradients
//    into a handful of 8-bit steps -- the visible banding around the moon and across the clouds, with the
//    stars dimmed into the black. Cloud colours and intensities and SkySun* therefore scale by the square
//    root of the factor each, so their product falls by the factor once: the sky stays black (fog,
//    background and SkySun still fall by the square, with intensity caps for outlier palettes) while clouds
//    stay faintly readable; bloom nearly keeps its strength so the moon's halo and stars survive, and
//    VolumeMaskIntensity is exempt (its colour already takes the factor twice).
//    The colour pass adds a shadow dither while dark nights are on (vk_color.c), which breaks the remaining
//    quantisation steps. Alpha channels,
//    distances, thresholds and the sky's shape parameters keep their values, and so do the scripted palettes
//    (Dm_, Prequel_ except the main field's own clear and cloudy nights, BloodyMoon, Ganondorf, AnimalMaster,
//    EndOfWorld, DLC2): a cutscene's authored night is not the open world's.
//
// The archives are recompressed with the game's own pack.zsdic dictionary. Levels: light scales by 0.7 with a
// 0.35 desaturation and blue at 0.85 of the factor, strong by 0.45 (the factor of the cloud darkening its
// author picked for Hyrule Rebeautified's night palettes) with 0.55 and 0.72.
//
// The palette tables ship as BYML v2 and v7 side by side (of the pack's 276 members 145 are v2, and 16 of the
// 23 open-world night palettes are v2: Akkala, Eldin, Faron, Gerudo, Hebra, Hyrule Field and their kin), so
// the version check must take both: requiring v7 patched only the 7 sky and special night palettes and left
// the ground's nights at the game's brightness. The dictionary, key table and float entries this walk reads
// have the same layout in v2 and v7. The climate tables are all v7; giving one a time table rewrites that
// member's BYML (a key and a string the table may not carry yet) and rebuilds the Bootup archive around the
// grown members, so romfs.c runs this before the resource size table is merged and the grown pack and its
// members get their entries raised there.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <zstd.h>

#include "cfg.h"
#include "host.h"

#define MAX_RAW (64u << 20)
#define ZSDIC "Pack/ZsDic.pack.zs"

typedef struct { float k, desat, blue; } Level;
static const Level levels[] = {{1.0f, 0.0f, 1.0f}, {0.70f, 0.35f, 0.85f}, {0.45f, 0.55f, 0.72f}};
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

// One colour darkened and neutralised in place: mixed toward its luminance, scaled, blue cut further. A fog
// colour (no intensity of its own) takes the factor twice, like the background light's colour times intensity.
static void darken_colour(float rgb[3], const Level *lv, float s) {
    float luma = 0.2126f * rgb[0] + 0.7152f * rgb[1] + 0.0722f * rgb[2];
    for (int i = 0; i < 3; i++) rgb[i] = ((1.0f - lv->desat) * rgb[i] + lv->desat * luma) * s;
    rgb[2] *= lv->blue;
}

// The R, G and B float entries of the colour dict at off, darkened together; the values written (3), or 0 when
// the dict is not a colour this walk can read whole (the caller then walks it entry by entry instead).
static int darken_colour_dict(uint8_t *p, size_t n, size_t key_off, size_t nkeys, size_t off, float scale,
                              const Level *lv) {
    if (off > n - 4 || (p[off] != BYML_DICT_A && p[off] != BYML_DICT_B)) return 0;
    size_t count = u24_at(p, off + 1), entries = off + 4;
    if (count > (n - entries) / 8) return 0;
    size_t at[3] = {0, 0, 0};
    float rgb[3];
    for (size_t i = 0; i < count; i++) {
        size_t e = entries + i * 8;
        char key[8];
        uint32_t value;
        if (p[e + 3] != BYML_F32 || !u32_at(p, n, e + 4, &value) ||
            !key_name(p, n, key_off, nkeys, u24_at(p, e), key, sizeof key))
            continue;
        int ch = !strcmp(key, "R") ? 0 : !strcmp(key, "G") ? 1 : !strcmp(key, "B") ? 2 : -1;
        if (ch < 0) continue;
        at[ch] = e + 4;
        memcpy(&rgb[ch], &value, 4);
    }
    if (!at[0] || !at[1] || !at[2]) return 0;
    darken_colour(rgb, lv, scale);
    for (int i = 0; i < 3; i++) memcpy(p + at[i], &rgb[i], 4);
    return 3;
}

// Every colour and intensity of the dict at off, and of the dicts under it, darkened; the values written go to
// *changed. A subtree this walk cannot read (a node type it does not know, an entry past the file) is skipped
// and counted in *skipped, never fatal to the table: one odd node must not leave a whole night palette at the
// game's brightness. 0 only when the dict at off itself is not one.
static int walk_dict(uint8_t *p, size_t n, size_t key_off, size_t nkeys, size_t off, int depth, const Level *lv,
                     const char *parent, int *changed, int *skipped) {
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
            if (strstr(key, "Intensity") || !strcmp(key, "BacklightPower")) {
                float f;
                memcpy(&f, &value, 4);
                // Clouds take the square root (see the file head); bloom nearly keeps its strength so the
                // moon's halo and the stars survive, and VolumeMaskIntensity is exempt because its colour
                // already takes the factor twice. SkySunColorIntensity is capped: a few palettes carry
                // outliers (6.0 on the cloudy night) no proportional factor leaves black.
                if (strstr(parent, "Cloud")) f *= sqrtf(lv->k);
                else if (!strcmp(key, "BloomIntensity")) f *= 0.85f + 0.15f * lv->k;
                else if (!strcmp(key, "VolumeMaskIntensity")) { /* colour already squared */ }
                else f *= lv->k;
                if (!strcmp(key, "SkySunColorIntensity") && f > 0.35f) f = 0.35f;
                if (!strcmp(key, "BgDifIntensity") && f > 0.20f) f = 0.20f;
                memcpy(p + e + 4, &f, 4);
                (*changed)++;
            }
        } else if (vt == BYML_DICT_A || vt == BYML_DICT_B) {
            int got = 0;
            if (strstr(key, "Color")) {
                int fog = !strcmp(key, "FogColor") || !strcmp(key, "YFogColor") || !strcmp(key, "VolumeMaskColor");
                int cloud = strstr(parent, "Cloud") || strstr(key, "Cloud");
                float scale = fog ? lv->k * lv->k : cloud ? sqrtf(lv->k) : lv->k;
                got = darken_colour_dict(p, n, key_off, nkeys, value, scale, lv);
                *changed += got;
            }
            if (!got && !walk_dict(p, n, key_off, nkeys, value, depth + 1, lv, key, changed, skipped)) (*skipped)++;
        }
    }
    return 1;
}

// One palette table with the level applied; the number of values written, or -1 when it is not a BYML table
// this walk reads (v2 and v7 ship side by side in the pack; the layouts it uses are the same in both).
int dark_nights_patch_table(void *data, size_t n, int level) {
    uint8_t *p = data;
    if (level < 1 || level >= (int)(sizeof levels / sizeof *levels)) return 0;
    unsigned version = n >= 4 ? (unsigned)p[2] | (unsigned)p[3] << 8 : 0;
    if (n < 16 || memcmp(p, "YB", 2) || version < 2 || version > 7) return -1;
    uint32_t key_off, root;
    if (!u32_at(p, n, 4, &key_off) || !u32_at(p, n, 12, &root)) return -1;
    if (key_off > n || n - key_off < 4 || p[key_off] != BYML_KEYS) return -1;
    size_t nkeys = u24_at(p, key_off + 1);
    if (key_off + 4 + nkeys * 4 > n) return -1;
    int changed = 0, skipped = 0;
    if (!walk_dict(p, n, key_off, nkeys, root, 0, &levels[level], "", &changed, &skipped)) return -1;
    return changed;
}

// A pack member is a night palette when its name carries _Night and none of the scripted marks. The main
// field's own clear and cloudy nights carry the Prequel_ prefix the scripted palettes do, but they are the
// open world's most common nights (the cloudy one's background intensity is 1.0, the brightest of all), so
// they are named back in.
static int night_member(const char *name) {
    static const char *const scripted[] = {"Dm_", "DmT_", "Prequel_", "BloodyMoon", "Ganondorf", "AnimalMaster",
                                           "EndOfWorld", "DLC2"};
    const char *base = strrchr(name, '/');
    base = base ? base + 1 : name;
    if (!strstr(base, "_Night")) return 0;
    if (!strncmp(base, "Prequel_MainField_Bluesky_7_Night", 33) ||
        !strncmp(base, "Prequel_MainField_Cloudy_7_Night", 32))
        return 1;
    for (size_t i = 0; i < sizeof scripted / sizeof *scripted; i++)
        if (strstr(base, scripted[i])) return 0;
    return 1;
}

// What one EnvPalette pass found, for the log line that proves the patch applied (and, when it did not, why
// not: no night members at all, or members whose tables were refused).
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

// ---- BYML v7 editing (the climate tables: giving one a time table it may not carry yet)
//
// A climate member is rewritten whole: parsed into a tree of the node types climate tables use (dict, array,
// string, bool, int, uint, float), its Palette dict given the EnvPaletteTimeTable string, and emitted again as
// BYML v7 with sorted key and string tables and dict entries sorted by key, the layout the shipped tables
// have. Anything else in the table (a node type outside that set, a value past the file) refuses the member:
// the climate keeps the computed palette and the log counts it, never a half-written table.

enum { BYML_ARRAY = 0xc0, BYML_STRING = 0xa0, BYML_BOOL = 0xd0, BYML_INT = 0xd1, BYML_UINT = 0xd3 };

typedef struct Node {
    uint8_t type;
    uint32_t bits;          // bool, int, uint and float, as stored
    char *str;              // BYML_STRING
    char **keys;            // dict only, parallel to kids
    struct Node **kids;
    size_t n, cap;
} Node;

static Node *node_new(uint8_t type) {
    Node *nd = calloc(1, sizeof *nd);
    if (nd) nd->type = type;
    return nd;
}

static void node_free(Node *nd) {
    if (!nd) return;
    for (size_t i = 0; i < nd->n; i++) {
        if (nd->keys) free(nd->keys[i]);
        node_free(nd->kids[i]);
    }
    free(nd->keys);
    free(nd->kids);
    free(nd->str);
    free(nd);
}

static int node_push(Node *nd, char *key, Node *kid) {
    if (nd->n == nd->cap) {
        size_t cap = nd->cap ? nd->cap * 2 : 8;
        Node **kids = realloc(nd->kids, cap * sizeof *kids);
        char **keys = nd->type == BYML_DICT_A ? realloc(nd->keys, cap * sizeof *keys) : nd->keys;
        if (!kids || (nd->type == BYML_DICT_A && !keys)) return 0;
        nd->kids = kids;
        nd->keys = keys;
        nd->cap = cap;
    }
    if (nd->keys) nd->keys[nd->n] = key;
    nd->kids[nd->n++] = kid;
    return 1;
}

typedef struct {
    const uint8_t *p;
    size_t n, key_off, nkeys, str_off, nstrs;
} Byml;

static char *table_string(const Byml *b, size_t off, size_t count, size_t idx) {
    uint32_t rel;
    if (idx >= count || !u32_at(b->p, b->n, off + 4 + idx * 4, &rel)) return NULL;
    size_t s = off + rel;
    if (s >= b->n) return NULL;
    size_t len = strnlen((const char *)b->p + s, b->n - s);
    if (s + len >= b->n) return NULL;   // no terminator inside the file
    char *out = malloc(len + 1);
    if (out) memcpy(out, b->p + s, len + 1);
    return out;
}

static Node *byml_parse_node(const Byml *b, uint8_t type, uint32_t value, int depth) {
    if (depth > 12) return NULL;
    if (type == BYML_STRING) {
        Node *nd = node_new(type);
        if (nd && !(nd->str = table_string(b, b->str_off, b->nstrs, value))) node_free(nd), nd = NULL;
        return nd;
    }
    if (type == BYML_BOOL || type == BYML_INT || type == BYML_F32 || type == BYML_UINT) {
        Node *nd = node_new(type);
        if (nd) nd->bits = value;
        return nd;
    }
    if (type != BYML_DICT_A && type != BYML_DICT_B && type != BYML_ARRAY) return NULL;
    size_t off = value;
    if (off > b->n - 4 || b->p[off] != type) return NULL;
    size_t count = u24_at(b->p, off + 1);
    Node *nd = node_new(type == BYML_ARRAY ? BYML_ARRAY : BYML_DICT_A);
    if (!nd) return NULL;
    if (type == BYML_ARRAY) {
        size_t types = off + 4, values = types + ((count + 3) & ~(size_t)3);
        if (count > (b->n - values) / 4) goto bad;
        for (size_t i = 0; i < count; i++) {
            uint32_t v;
            if (!u32_at(b->p, b->n, values + i * 4, &v)) goto bad;
            Node *kid = byml_parse_node(b, b->p[types + i], v, depth + 1);
            if (!kid || !node_push(nd, NULL, kid)) { node_free(kid); goto bad; }
        }
    } else {
        size_t entries = off + 4;
        if (count > (b->n - entries) / 8) goto bad;
        for (size_t i = 0; i < count; i++) {
            size_t e = entries + i * 8;
            uint32_t v;
            char *key = table_string(b, b->key_off, b->nkeys, u24_at(b->p, e));
            Node *kid = u32_at(b->p, b->n, e + 4, &v) ? byml_parse_node(b, b->p[e + 3], v, depth + 1) : NULL;
            if (!key || !kid || !node_push(nd, key, kid)) { free(key); node_free(kid); goto bad; }
        }
    }
    return nd;
bad:
    node_free(nd);
    return NULL;
}

// The root dict of the BYML v7 table p[0..n), or NULL when it is not one this editor reads whole.
static Node *byml_parse(const uint8_t *p, size_t n) {
    if (n < 16 || memcmp(p, "YB", 2) || ((unsigned)p[2] | (unsigned)p[3] << 8) != 7) return NULL;
    Byml b = {.p = p, .n = n};
    uint32_t key_off, str_off, root;
    if (!u32_at(p, n, 4, &key_off) || !u32_at(p, n, 8, &str_off) || !u32_at(p, n, 12, &root)) return NULL;
    b.key_off = key_off;
    b.str_off = str_off;
    if (key_off > n - 4 || p[key_off] != BYML_KEYS || str_off > n - 4 || p[str_off] != BYML_KEYS) return NULL;
    b.nkeys = u24_at(p, key_off + 1);
    b.nstrs = u24_at(p, str_off + 1);
    if (key_off + 4 + b.nkeys * 4 > n || str_off + 4 + b.nstrs * 4 > n) return NULL;
    return byml_parse_node(&b, BYML_DICT_A, root, 0);
}

static Node *dict_get(Node *nd, const char *key) {
    if (!nd || nd->type != BYML_DICT_A) return NULL;
    for (size_t i = 0; i < nd->n; i++)
        if (!strcmp(nd->keys[i], key)) return nd->kids[i];
    return NULL;
}

// A sorted set of the tree's key or string values, for the emitted tables.
typedef struct { char **v; size_t n, cap; } StrSet;

static int strset_add(StrSet *s, const char *str) {
    size_t lo = 0, hi = s->n;
    while (lo < hi) {
        size_t mid = (lo + hi) / 2;
        int c = strcmp(str, s->v[mid]);
        if (!c) return 1;
        if (c < 0) hi = mid; else lo = mid + 1;
    }
    if (s->n == s->cap) {
        char **v = realloc(s->v, (s->cap ? s->cap * 2 : 16) * sizeof *v);
        if (!v) return 0;
        s->v = v;
        s->cap = s->cap ? s->cap * 2 : 16;
    }
    memmove(s->v + lo + 1, s->v + lo, (s->n - lo) * sizeof *s->v);
    s->v[lo] = (char *)str;
    s->n++;
    return 1;
}

static int strset_index(const StrSet *s, const char *str) {
    for (size_t i = 0; i < s->n; i++)
        if (!strcmp(str, s->v[i])) return (int)i;
    return -1;
}

static int collect_strings(const Node *nd, StrSet *keys, StrSet *strs) {
    if (nd->type == BYML_STRING) return strset_add(strs, nd->str);
    for (size_t i = 0; i < nd->n; i++) {
        if (nd->keys && !strset_add(keys, nd->keys[i])) return 0;
        if (!collect_strings(nd->kids[i], keys, strs)) return 0;
    }
    return 1;
}

// The bytes a container node takes, its own header and entries plus its container children after it.
static size_t node_size(const Node *nd) {
    size_t size = nd->type == BYML_ARRAY ? 4 + ((nd->n + 3) & ~(size_t)3) + nd->n * 4 : 4 + nd->n * 8;
    for (size_t i = 0; i < nd->n; i++)
        if (nd->kids[i]->type == BYML_DICT_A || nd->kids[i]->type == BYML_ARRAY) size += node_size(nd->kids[i]);
    return size;
}

// The container node nd written at out[at..], its container children after it; the offset past it. Dict entries
// go out sorted by key, as the shipped tables have them.
static size_t node_write(const Node *nd, const StrSet *keys, const StrSet *strs, uint8_t *out, size_t at) {
    size_t head = nd->type == BYML_ARRAY ? 4 + ((nd->n + 3) & ~(size_t)3) + nd->n * 4 : 4 + nd->n * 8;
    out[at] = nd->type;
    out[at + 1] = (uint8_t)nd->n;
    out[at + 2] = (uint8_t)(nd->n >> 8);
    out[at + 3] = (uint8_t)(nd->n >> 16);
    size_t child = at + head;
    if (nd->type == BYML_ARRAY) {
        memset(out + at + 4, 0, ((nd->n + 3) & ~(size_t)3));
        for (size_t i = 0; i < nd->n; i++) {
            const Node *kid = nd->kids[i];
            out[at + 4 + i] = kid->type;
            uint32_t v = kid->type == BYML_STRING ? (uint32_t)strset_index(strs, kid->str)
                         : kid->type == BYML_DICT_A || kid->type == BYML_ARRAY ? (uint32_t)child
                                                                                 : kid->bits;
            memcpy(out + at + 4 + ((nd->n + 3) & ~(size_t)3) + i * 4, &v, 4);
            if (kid->type == BYML_DICT_A || kid->type == BYML_ARRAY) child = node_write(kid, keys, strs, out, child);
        }
        return child;
    }
    size_t *order = malloc((nd->n ? nd->n : 1) * sizeof *order);
    for (size_t i = 0; i < nd->n; i++) order[i] = i;
    // Insertion sort by key: a climate dict holds a dozen entries at most.
    for (size_t i = 1; i < nd->n; i++) {
        size_t j = i;
        while (j && strcmp(nd->keys[order[j - 1]], nd->keys[order[j]]) > 0) {
            size_t t = order[j - 1];
            order[j - 1] = order[j];
            order[j] = t;
            j--;
        }
    }
    for (size_t i = 0; i < nd->n; i++) {
        const Node *kid = nd->kids[order[i]];
        size_t e = at + 4 + i * 8;
        unsigned kidx = (unsigned)strset_index(keys, nd->keys[order[i]]);
        out[e] = (uint8_t)kidx;
        out[e + 1] = (uint8_t)(kidx >> 8);
        out[e + 2] = (uint8_t)(kidx >> 16);
        out[e + 3] = kid->type;
        uint32_t v = kid->type == BYML_STRING ? (uint32_t)strset_index(strs, kid->str)
                     : kid->type == BYML_DICT_A || kid->type == BYML_ARRAY ? (uint32_t)child
                                                                             : kid->bits;
        memcpy(out + e + 4, &v, 4);
        if (kid->type == BYML_DICT_A || kid->type == BYML_ARRAY) child = node_write(kid, keys, strs, out, child);
    }
    free(order);
    return child;
}

// One key or string table at out[at..]: the 0xc2 header, the offsets, the strings, padded to four.
static size_t table_write(const StrSet *s, uint8_t *out, size_t at) {
    out[at] = BYML_KEYS;
    out[at + 1] = (uint8_t)s->n;
    out[at + 2] = (uint8_t)(s->n >> 8);
    out[at + 3] = (uint8_t)(s->n >> 16);
    size_t cur = at + 4 + s->n * 4;
    for (size_t i = 0; i < s->n; i++) {
        uint32_t rel = (uint32_t)(cur - at);
        memcpy(out + at + 4 + i * 4, &rel, 4);
        size_t len = strlen(s->v[i]) + 1;
        memcpy(out + cur, s->v[i], len);
        cur += len;
    }
    while (cur & 3) out[cur++] = 0;
    return cur;
}

static size_t table_size(const StrSet *s) {
    size_t size = 4 + s->n * 4;
    for (size_t i = 0; i < s->n; i++) size += strlen(s->v[i]) + 1;
    return (size + 3) & ~(size_t)3;
}

// The tree as a BYML v7 table, malloc'd; NULL when it cannot be written.
static uint8_t *byml_write(Node *root, size_t *out_n) {
    StrSet keys = {0}, strs = {0};
    uint8_t *out = NULL;
    if (!collect_strings(root, &keys, &strs)) goto done;
    size_t key_off = 16, str_off = key_off + table_size(&keys), root_off = str_off + table_size(&strs);
    size_t total = root_off + node_size(root);
    out = malloc(total);
    if (!out) goto done;
    memset(out, 0, total);
    out[0] = 'Y', out[1] = 'B', out[2] = 7, out[3] = 0;
    memcpy(out + 4, &(uint32_t){(uint32_t)key_off}, 4);
    memcpy(out + 8, &(uint32_t){(uint32_t)str_off}, 4);
    memcpy(out + 12, &(uint32_t){(uint32_t)root_off}, 4);
    table_write(&keys, out, key_off);
    table_write(&strs, out, str_off);
    if (node_write(root, &keys, &strs, out, root_off) != total) { free(out); out = NULL; goto done; }
    *out_n = total;
done:
    free(keys.v);
    free(strs.v);
    return out;
}

// The climate table p[0..n) with its Palette dict given the time table at tt (a Work/ path): 1 and the
// rewritten table in *out when it named none, 0 when it already names one (a mod's assignment stays), -1 when
// the table is not one this editor reads whole.
int dark_nights_climate_assign(const void *data, size_t n, const char *tt, void **out, size_t *out_n) {
    *out = NULL;
    Node *root = byml_parse(data, n);
    if (!root) return -1;
    int rc = -1;
    Node *palette = dict_get(root, "Palette");
    if (!palette) goto done;
    Node *cur = dict_get(palette, "EnvPaletteTimeTable");
    if (cur && cur->type == BYML_STRING && cur->str[0]) { rc = 0; goto done; }
    if (cur && cur->type != BYML_STRING) goto done;
    char *copy = malloc(strlen(tt) + 1);
    if (!copy) goto done;
    strcpy(copy, tt);
    if (cur) {
        free(cur->str);
        cur->str = copy;
    } else {
        Node *kid = node_new(BYML_STRING);
        char *key = malloc(sizeof "EnvPaletteTimeTable");
        if (!kid || !key) { free(copy); free(key); node_free(kid); goto done; }
        strcpy(key, "EnvPaletteTimeTable");
        kid->str = copy;
        if (!node_push(palette, key, kid)) { free(key); node_free(kid); goto done; }
    }
    *out = byml_write(root, out_n);
    rc = *out ? 1 : -1;
done:
    node_free(root);
    return rc;
}

// The time table the climate table p[0..n) names, copied into buf; 0 when it names none or cannot be read.
int dark_nights_climate_tt(const void *data, size_t n, char *buf, size_t bufsz) {
    Node *root = byml_parse(data, n);
    Node *cur = dict_get(dict_get(root, "Palette"), "EnvPaletteTimeTable");
    int ok = cur && cur->type == BYML_STRING && cur->str[0] && strlen(cur->str) < bufsz;
    if (ok) strcpy(buf, cur->str);
    node_free(root);
    return ok;
}

// Fallback for a climate whose own table cannot be assigned in this install (its palettes are not in the
// EnvPalette pack as served -- the update's pack carries only the v7 palettes, so in a merged image most
// ground regions' v2 tables are refused and only a few climates took the dark night): instead of leaving
// that climate on the computed palette, where no night palette ever rules, it is given the first authored
// table from this preference list whose palettes the pack does carry. The night then darkens there too;
// the price is the mechanism's price, wider: the day also takes the fallback table's authored palettes
// instead of the region's own. The main field's clear table first (its night palettes are the ones this
// patch darkens by name), then the castle's, then the sky tables. A climate whose own table is present
// never takes a fallback, and a mod-assigned climate is still left alone. The log names every fallback.
static const char *const climate_fallback_tables[] = {
    "Prequel_MainField_Bluesky", "MainField_HyruleCastle", "ZonaiSky_Bluesky",
    "MainField_GerudoSky", "MainField_HebraSky", "Prequel_MainField_Cloudy",
};

// The surface and sky climates that ship with no time table, and the authored table for their region: the
// assignment Hyrule Rebeautified's Bootup edits make, minus the climates that mod points at a depths table
// (a static depths palette all day is that mod's own look, not a night) and plus SouthHateruHumidTempClimate,
// which the mod leaves unassigned. A climate a mod already assigned keeps the mod's table.
static const struct { const char *climate, *table; } climate_tables[] = {
    {"EldinClimateLv0", "MainField_Eldin"},
    {"EldinClimateLv1", "MainField_Eldin"},
    {"FiloneSubtropicalClimate", "MainField_Faron"},
    {"FrostClimate", "MainField_Frost"},
    {"GerudoCanyon", "MainField_Gerudo2"},
    {"GerudoCanyon_BufferZone", "MainField_HyruleCastle"},
    {"GerudoDesertClimate", "MainField_GerudoDesert"},
    {"GerudoDesertClimateLv2", "MainField_GerudoDesert"},
    {"GerudoFrostClimate", "MainField_Gerudo2"},
    {"GerudoPlateauClimate", "MainField_GerudoDesert"},
    {"GerudoSkyClimate", "MainField_GerudoSky"},
    {"HateruPlainClimate", "MainField_Necluda"},
    {"HebraFrostClimate", "MainField_Hebra"},
    {"HebraSkyClimate", "MainField_HebraSky"},
    {"HyrulePlainClimate", "Prequel_MainField_Bluesky"},
    {"NorthHyrulePlainClimate", "MainField_HyruleRidge"},
    {"Rito_Abnormal", "MainField_Hebura_Cumulonimbus"},
    {"SouthHateruHumidTempClimate", "MainField_Necluda"},
    {"TabantaAridClimate", "MainField_Tabantha"},
    {"TamourPlainClimate", "MainField_Akkala"},
    {"ZonaiSkyClimate", "ZonaiSky_Bluesky"},
    {"ZoraSkyClimate_Abnormal", "MainField_Lanayru"},
    {"ZoraTemperateClimate", "MainField_Lanayru"},
    {"ZoraTemperateClimate_Abnormal", "MainField_Lanayru"},
};

typedef struct { int assigned, already, refused, missing, skipped, fallback; } ClimateStats;

// Which climate_tables entries may be assigned in this install: a time table is only safe when every
// palette it names is a member of the EnvPalette pack as served. The update's pack carries only the
// v7 palettes (131 members); the ground regions' authored palettes are v2 and live in the base game's
// pack, which a merged image may not hold. Assigning such a table anyway leaves the engine with a
// null palette to interpolate and it faults reading it (main+0x21c728c, the blend of the two palettes
// around the current time). Set by dark_nights_bootup_build before the transform runs; NULL allows none.
// climate_choice is the table actually assigned per entry: its own when allowed, else the fallback
// table (climate_fallback_tables) whose palettes are present, else NULL and the climate is skipped.
static const char *const *climate_choice;

// The Bootup archive p[0..n) rebuilt with the climates above given their time tables: malloc'd bytes in *out,
// or NULL when the archive is not a SARC this code can walk or nothing was assigned (the caller then serves
// the original; *st says why). Names, order, hashes and the name table stay as served; only the member
// extents and the archive size move, members four-aligned as the shipped archive has them.
static uint8_t *dark_nights_bootup_rebuild(const uint8_t *p, size_t n, size_t *out_n, ClimateStats *st) {
    *st = (ClimateStats){0};
    uint16_t head, bom, count;
    uint32_t data_off;
    if (n < 0x14 || memcmp(p, "SARC", 4) || !u16_at(p, n, 4, &head) || !u16_at(p, n, 6, &bom) || bom != 0xfeff ||
        !u32_at(p, n, 12, &data_off) || data_off > n || head + 12u > n || memcmp(p + head, "SFAT", 4) ||
        !u16_at(p, n, head + 6, &count))
        return NULL;
    size_t sfnt = head + 12 + (size_t)count * 16;
    if (sfnt + 8 > n || memcmp(p + sfnt, "SFNT", 4)) return NULL;
    size_t strings = sfnt + 8;
    // Each member's replacement, where a climate was assigned one.
    void **repl = calloc(count ? count : 1, sizeof *repl);
    size_t *repl_n = calloc(count ? count : 1, sizeof *repl_n);
    int *seen = calloc(sizeof climate_tables / sizeof *climate_tables, sizeof *seen);
    uint8_t *out = NULL;
    if (!repl || !repl_n || !seen) goto done;
    for (unsigned i = 0; i < count; i++) {
        size_t e = head + 12 + (size_t)i * 16;
        uint32_t attr, lo, hi;
        if (!u32_at(p, n, e + 4, &attr) || !u32_at(p, n, e + 8, &lo) || !u32_at(p, n, e + 12, &hi)) goto done;
        if (!(attr >> 24)) continue;
        size_t s = strings + (size_t)(attr & 0xffffff) * 4;
        if (s >= n || lo > hi || (size_t)hi > n - data_off) goto done;
        size_t sl = strnlen((const char *)p + s, n - s);
        if (s + sl >= n) goto done;
        char name[256];
        if (sl >= sizeof name) continue;
        memcpy(name, p + s, sl);
        name[sl] = 0;
        const char *base = strrchr(name, '/');
        base = base ? base + 1 : name;
        for (size_t k = 0; k < sizeof climate_tables / sizeof *climate_tables; k++) {
            char member[160], tt[200];
            snprintf(member, sizeof member, "%s.game__wm__ResClimate.bgyml", climate_tables[k].climate);
            if (strcmp(base, member) || !strstr(name, "ResClimate/")) continue;
            seen[k] = 1;
            const char *choice = climate_choice ? climate_choice[k] : NULL;
            if (!choice) { st->skipped++; continue; }
            snprintf(tt, sizeof tt, "Work/WorldMgr/ResEnvPaletteTimeTable/%s.game__wm__ResEnvPaletteTimeTable.gyml",
                     choice);
            int got = dark_nights_climate_assign(p + data_off + lo, (size_t)(hi - lo), tt, &repl[i], &repl_n[i]);
            if (got > 0) {
                st->assigned++;
                if (strcmp(choice, climate_tables[k].table)) {
                    st->fallback++;
                    rt_log("dark nights: %s has no palettes in the EnvPalette pack as served; "
                           "fallback time table %s assigned so its night darkens too",
                           climate_tables[k].climate, choice);
                }
            } else if (got == 0) st->already++;
            else st->refused++;
        }
    }
    for (size_t k = 0; k < sizeof climate_tables / sizeof *climate_tables; k++)
        if (!seen[k]) st->missing++;
    if (!st->assigned) goto done;
    size_t total = data_off;
    for (unsigned i = 0; i < count; i++) {
        size_t e = head + 12 + (size_t)i * 16;
        uint32_t lo, hi;
        u32_at(p, n, e + 8, &lo);
        u32_at(p, n, e + 12, &hi);
        total = (total + 3) & ~(size_t)3;
        total += repl[i] ? repl_n[i] : (size_t)(hi - lo);
    }
    out = malloc(total);
    if (!out) goto done;
    memset(out, 0, total);
    memcpy(out, p, data_off);
    memcpy(out + 8, &(uint32_t){(uint32_t)total}, 4);
    size_t cur = data_off;
    for (unsigned i = 0; i < count; i++) {
        size_t e = head + 12 + (size_t)i * 16;
        uint32_t lo, hi;
        u32_at(p, n, e + 8, &lo);
        u32_at(p, n, e + 12, &hi);
        cur = (cur + 3) & ~(size_t)3;
        size_t size = repl[i] ? repl_n[i] : (size_t)(hi - lo);
        memcpy(out + cur, repl[i] ? repl[i] : (const void *)(p + data_off + lo), size);
        memcpy(out + e + 8, &(uint32_t){(uint32_t)(cur - data_off)}, 4);
        memcpy(out + e + 12, &(uint32_t){(uint32_t)(cur - data_off + size)}, 4);
        cur += size;
    }
    *out_n = total;
done:
    if (repl)
        for (unsigned i = 0; i < count; i++) free(repl[i]);
    free(repl);
    free(repl_n);
    free(seen);
    return out;
}


// The member names of the SARC archive p[0..n), strdup'd into a NULL-terminated list; NULL when it is
// not a SARC this code can walk.
static char **sarc_names(const uint8_t *p, size_t n) {
    uint16_t head, bom, count;
    uint32_t data_off;
    if (n < 0x14 || memcmp(p, "SARC", 4) || !u16_at(p, n, 4, &head) || !u16_at(p, n, 6, &bom) || bom != 0xfeff ||
        !u32_at(p, n, 12, &data_off) || head + 12u > n || memcmp(p + head, "SFAT", 4) ||
        !u16_at(p, n, head + 6, &count))
        return NULL;
    size_t sfnt = head + 12 + (size_t)count * 16;
    if (sfnt + 8 > n || memcmp(p + sfnt, "SFNT", 4)) return NULL;
    size_t strings = sfnt + 8;
    char **names = calloc((size_t)count + 1, sizeof *names);
    if (!names) return NULL;
    size_t at = 0;
    for (unsigned i = 0; i < count; i++) {
        uint32_t attr;
        size_t e = head + 12 + (size_t)i * 16;
        if (!u32_at(p, n, e + 4, &attr) || !(attr >> 24)) continue;
        size_t s = strings + (size_t)(attr & 0xffffff) * 4;
        if (s >= n) goto bad;
        size_t sl = strnlen((const char *)p + s, n - s);
        if (s + sl >= n || !(names[at] = malloc(sl + 1))) goto bad;
        memcpy(names[at], p + s, sl + 1);
        at++;
    }
    return names;
bad:
    for (size_t i = 0; names[i]; i++) free(names[i]);
    free(names);
    return NULL;
}

static int name_in(char *const *names, const char *want) {
    for (size_t i = 0; names && names[i]; i++)
        if (!strcmp(names[i], want)) return 1;
    return 0;
}

// Every palette path a time table names (Work/WorldMgr/ResEnvPalette/<x>.game__wm__ResEnvPalette.gyml)
// present as a member of the EnvPalette pack (WorldMgr/ResEnvPalette/<x>.game__wm__ResEnvPalette.bgyml)?
// The table is BYML v2 or v7; both carry the same key/string table layout this walk reads, and only the
// string values matter, so the strings are scanned where they sit instead of parsing the tree.
int dark_nights_table_palettes_present(const void *data, size_t n, char *const *env_names) {
    const uint8_t *p = data;
    unsigned version = n >= 4 ? (unsigned)p[2] | (unsigned)p[3] << 8 : 0;
    if (n < 16 || memcmp(p, "YB", 2) || version < 2 || version > 7 || !env_names) return 0;
    uint32_t str_off;
    if (!u32_at(p, n, 8, &str_off) || str_off > n - 4 || p[str_off] != BYML_KEYS) return 0;
    size_t nstrs = u24_at(p, str_off + 1);
    if (str_off + 4 + nstrs * 4 > n) return 0;
    int found = 0;
    for (size_t i = 0; i < nstrs; i++) {
        uint32_t rel;
        if (!u32_at(p, n, str_off + 4 + i * 4, &rel)) return 0;
        size_t s = str_off + rel;
        if (s >= n) return 0;
        size_t sl = strnlen((const char *)p + s, n - s);
        if (s + sl >= n) return 0;
        const char *path = (const char *)p + s;
        if (strncmp(path, "Work/WorldMgr/ResEnvPalette/", 28)) continue;
        // Work/<member path with .gyml> -> <member path with .bgyml>
        char member[256];
        size_t ml = sl - 5;   // without "Work/"
        if (ml + 2 >= sizeof member || strcmp(path + sl - 5, ".gyml")) return 0;
        memcpy(member, path + 5, ml - 5);
        memcpy(member + ml - 5, ".bgyml", 7);
        if (!name_in(env_names, member)) return 0;
        found++;
    }
    return found > 0;
}

// A pack decompressed with the game's dictionary and compressed again after a transform: the transform takes
// the raw archive and gives back the archive to serve (the same buffer patched in place, or a rebuilt one it
// malloc'd, freeing the input either way) and logs its own line; NULL from it keeps the pack as served.
typedef uint8_t *(*PackTransform)(const char *rel, uint8_t *raw, size_t n, int level, size_t *out_n);

// The pack.zsdic dictionary of the ZsDic pack, malloc'd; NULL when it is not there.
static uint8_t *pack_dict(const void *zsdic, size_t zsdic_n, size_t *dic_n) {
    unsigned long long dn = ZSTD_getFrameContentSize(zsdic, zsdic_n);
    uint8_t *dics = NULL;
    size_t dic_at;
    if (dn == ZSTD_CONTENTSIZE_UNKNOWN || dn == ZSTD_CONTENTSIZE_ERROR || dn > MAX_RAW ||
        !(dics = malloc((size_t)dn)) || ZSTD_decompress(dics, (size_t)dn, zsdic, zsdic_n) != dn ||
        !sarc_member(dics, (size_t)dn, "pack.zsdic", &dic_at, dic_n)) {
        free(dics);
        return NULL;
    }
    memmove(dics, dics + dic_at, *dic_n);
    return dics;
}

// A pack.zsdic frame decompressed with dic, malloc'd; NULL when it is not such a frame with a size.
static uint8_t *pack_unpack(const void *in, size_t n, const uint8_t *dic, size_t dic_n, size_t *out_n) {
    unsigned long long rn = ZSTD_getFrameContentSize(in, n);
    unsigned id = ZSTD_getDictID_fromFrame(in, n);
    ZSTD_DDict *dd = ZSTD_createDDict(dic, dic_n);
    uint8_t *raw = NULL;
    if (dd && id == ZSTD_getDictID_fromDDict(dd) && rn != ZSTD_CONTENTSIZE_UNKNOWN &&
        rn != ZSTD_CONTENTSIZE_ERROR && rn <= MAX_RAW && (raw = malloc((size_t)rn))) {
        ZSTD_DCtx *dctx = ZSTD_createDCtx();
        size_t got = dctx ? ZSTD_decompress_usingDDict(dctx, raw, (size_t)rn, in, n, dd) : 0;
        ZSTD_freeDCtx(dctx);
        if (got != rn) free(raw), raw = NULL;
        else *out_n = (size_t)rn;
    }
    ZSTD_freeDDict(dd);
    return raw;
}

static int pack_build(const char *rel, const void *in, size_t n, const void *zsdic, size_t zsdic_n, void **out,
                      size_t *out_n, PackTransform transform) {
    int level = dark_nights_level();
    *out = NULL;
    if (!level) return 0;
    int ok = 0;
    size_t dic_n = 0, raw_n = 0;
    uint8_t *dic = pack_dict(zsdic, zsdic_n, &dic_n);
    if (!dic) {
        rt_log("dark nights: no pack.zsdic in %s; the nights keep the game's brightness", ZSDIC);
        return 0;
    }
    uint8_t *raw = pack_unpack(in, n, dic, dic_n, &raw_n);
    if (!raw) {
        rt_log("dark nights: %s is not a pack.zsdic frame with a size; the nights keep the game's brightness", rel);
        free(dic);
        return 0;
    }
    raw = transform(rel, raw, raw_n, level, &raw_n);
    if (!raw) {
        free(dic);
        return 0;
    }
    ZSTD_CDict *cd = ZSTD_createCDict(dic, dic_n, 15);
    size_t cap = ZSTD_compressBound(raw_n), zn = 0;
    ZSTD_CCtx *cctx = cd ? ZSTD_createCCtx() : NULL;
    void *z = cctx ? malloc(cap) : NULL;
    if (z) zn = ZSTD_compress_usingCDict(cctx, z, cap, raw, raw_n, cd);
    ZSTD_freeCCtx(cctx);
    ZSTD_freeCDict(cd);
    free(raw);
    free(dic);
    if (!z || !zn || ZSTD_isError(zn)) {
        free(z);
        rt_log("dark nights: %s cannot be compressed again; the nights keep the game's brightness", rel);
        return 0;
    }
    *out = z;
    *out_n = zn;
    ok = 1;
    return ok;
}

static uint8_t *envpalette_transform(const char *rel, uint8_t *raw, size_t n, int level, size_t *out_n) {
    NightStats st = {0};
    int fields = dark_nights_patch_pack(raw, n, level, &st);
    if (fields <= 0) {
        rt_log("dark nights: %s: nothing patched (%d palette members, %d night palettes, %d refused); "
               "the game's values stay", rel, st.members, st.night, st.refused);
        free(raw);
        return NULL;
    }
    rt_log("dark nights: %s: %d values in %d of %d night palettes (%d palette members, %d refused), "
           "level %s (TOTK_DARK_NIGHTS)", rel, fields, st.tables, st.night, st.members, st.refused,
           level_names[level]);
    *out_n = n;
    return raw;
}

static uint8_t *bootup_transform(const char *rel, uint8_t *raw, size_t n, int level, size_t *out_n) {
    (void)level;
    ClimateStats st = {0};
    uint8_t *out = dark_nights_bootup_rebuild(raw, n, out_n, &st);
    free(raw);
    if (!out) {
        rt_log("dark nights: %s: no climate given a time table (%d already assigned, %d refused, %d missing, "
               "%d with no table or fallback whose palettes the EnvPalette pack carries); the climates "
               "keep the palettes they had", rel, st.already, st.refused, st.missing, st.skipped);
        return NULL;
    }
    rt_log("dark nights: %s: %d climates given an authored time table (%d of them a fallback table, %d "
           "already assigned, %d refused, %d missing, %d with no table or fallback whose palettes the "
           "EnvPalette pack carries), so the night palettes rule on the surface",
           rel, st.assigned, st.fallback, st.already, st.refused, st.missing, st.skipped);
    return out;
}

// The EnvPalette pack with its night palettes darkened and neutralised, compressed again with the game's
// dictionary: malloc'd bytes in *out. 0 keeps the pack as served, with the reason in the log.
int dark_nights_pack_build(const char *rel, const void *in, size_t n, const void *zsdic, size_t zsdic_n,
                           void **out, size_t *out_n) {
    return pack_build(rel, in, n, zsdic, zsdic_n, out, out_n, envpalette_transform);
}

// The Bootup pack with the surface and sky climates that name no time table given one, compressed again with
// the game's dictionary: malloc'd bytes in *out. 0 keeps the pack as served (every climate already assigned,
// as with a palette mod installed, or the pack cannot be read), with the reason in the log. envpal and
// timetable are the EnvPalette and EnvPaletteTimeTable packs as served: a climate is only assigned a table
// whose palettes the EnvPalette pack actually carries (climate_choice above); without either pack, none is.
int dark_nights_bootup_build(const char *rel, const void *in, size_t n, const void *zsdic, size_t zsdic_n,
                             const void *envpal, size_t envpal_n, const void *timetable, size_t timetable_n,
                             void **out, size_t *out_n) {
    int allowed[sizeof climate_tables / sizeof *climate_tables] = {0};
    const char *choice[sizeof climate_tables / sizeof *climate_tables] = {0};
    size_t dic_n = 0, env_n = 0, tt_n = 0;
    uint8_t *dic = pack_dict(zsdic, zsdic_n, &dic_n);
    uint8_t *env = dic && envpal ? pack_unpack(envpal, envpal_n, dic, dic_n, &env_n) : NULL;
    uint8_t *tt = dic && timetable ? pack_unpack(timetable, timetable_n, dic, dic_n, &tt_n) : NULL;
    char **env_names = env ? sarc_names(env, env_n) : NULL;
    if (tt && env_names) {
        for (size_t k = 0; k < sizeof climate_tables / sizeof *climate_tables; k++) {
            char member[200];
            snprintf(member, sizeof member, "WorldMgr/ResEnvPaletteTimeTable/%s.game__wm__ResEnvPaletteTimeTable.bgyml",
                     climate_tables[k].table);
            size_t at, size;
            if (sarc_member(tt, tt_n, member, &at, &size))
                allowed[k] = dark_nights_table_palettes_present(tt + at, size, env_names);
            if (allowed[k]) choice[k] = climate_tables[k].table;
        }
        // The fallback table for the climates whose own is refused: the first preference whose palettes
        // the pack carries (checked the same way, member by member). None present: no fallback, and
        // those climates keep the computed palette as before.
        const char *fallback = NULL;
        for (size_t k = 0; k < sizeof climate_fallback_tables / sizeof *climate_fallback_tables && !fallback; k++) {
            char member[200];
            snprintf(member, sizeof member, "WorldMgr/ResEnvPaletteTimeTable/%s.game__wm__ResEnvPaletteTimeTable.bgyml",
                     climate_fallback_tables[k]);
            size_t at, size;
            if (sarc_member(tt, tt_n, member, &at, &size) &&
                dark_nights_table_palettes_present(tt + at, size, env_names))
                fallback = climate_fallback_tables[k];
        }
        if (fallback)
            for (size_t k = 0; k < sizeof climate_tables / sizeof *climate_tables; k++)
                if (!choice[k]) choice[k] = fallback;
    }
    if (env_names)
        for (size_t i = 0; env_names[i]; i++) free(env_names[i]);
    free(env_names);
    free(env);
    free(tt);
    free(dic);
    climate_choice = choice;
    int ok = pack_build(rel, in, n, zsdic, zsdic_n, out, out_n, bootup_transform);
    climate_choice = NULL;
    return ok;
}

// ---- BYML v7 by path (for --probe-dark-nights: a float field of a palette table)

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

int dark_nights_get_f32(const void *data, size_t n, const char *path, float *v) {
    uint8_t type;
    size_t off;
    if (!byml_leaf(data, n, path, &type, &off) || type != 0xd2) return 0;
    memcpy(v, (const uint8_t *)data + off, 4);
    return 1;
}

// ---- volumetric fog (vk_fog.c): the native fog off in every open-world palette
//
// TOTK_VOL_FOG light or strong replaces the game's fog with our raymarched fog, so the palette fields
// that drive the native one are turned off in place, in every member of Pack/EnvPalette.pack.zs (the
// scripted palettes too: a cutscene's air is still air, and our fog covers it; the cave pack is never
// passed here). The fields, from the palettes themselves and from what fog-removing mods move
// (Serfrost's Defogger pushes FogStart, FogEnd and YFogStart out and lowers VolumeMaskIntensity):
// FogStart, FogEnd and YFogStart a thousandfold out (beyond any view the game draws; a FogEnd of 0
// becomes 100000, not 0), the Y-fog alpha and the volume-mask intensity zeroed. The sky's scattering
// parameters (SkyRParam_*, AfParam_*, SfParam_*) keep their values: they shape the sky the game
// draws, which our fog does not replace. BYML v2 and v7 alike, as the night walk above: requiring v7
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
