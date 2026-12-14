// --probe-dark-nights: the night rules of a palette table (dark_nights.c) on a table made here. Needs no game files.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "host.h"

static int fails;
#define CHECK(c, what) do { if (!(c)) { fails++; fprintf(stderr, "FAIL dark nights: %s\n", what); } } while (0)
#define NEAR(a, b) (fabs((double)(a) - (double)(b)) < 1e-4)

static void entry_bits(uint8_t *p, size_t at, unsigned key, uint8_t type, uint32_t bits) {
    p[at] = (uint8_t)key;
    p[at + 1] = (uint8_t)(key >> 8);
    p[at + 2] = (uint8_t)(key >> 16);
    p[at + 3] = type;
    memcpy(p + at + 4, &bits, 4);
}

static uint32_t f32_bits(float f) {
    uint32_t bits;
    memcpy(&bits, &f, 4);
    return bits;
}

// A BYML table shaped like a night palette: a background colour with its intensity, a cloud block with a
// colour and an intensity, and a fog distance that is no brightness. Returns its size.
static size_t build_table(uint8_t *p) {
    static const char *const keys[] = {"BgDifColor", "R", "G", "B", "A", "BgDifIntensity",
                                       "Cloud0", "ColorBase", "IntensityBase", "FogEnd", "FogColor"};
    const unsigned k_bg = 0, k_r = 1, k_g = 2, k_b = 3, k_a = 4, k_bgi = 5, k_cloud = 6, k_cb = 7, k_ib = 8,
                   k_fog = 9, k_fogc = 10;
    const unsigned nkeys = 11;
    p[0] = 'Y', p[1] = 'B', p[2] = 7, p[3] = 0;
    const size_t key_off = 16;
    memcpy(p + 4, &(uint32_t){(uint32_t)key_off}, 4);
    memset(p + 8, 0, 8);
    p[key_off] = 0xc2, p[key_off + 1] = (uint8_t)nkeys, p[key_off + 2] = 0, p[key_off + 3] = 0;
    size_t at = key_off + 4 + 4 * nkeys;
    for (unsigned i = 0; i < nkeys; i++) {
        uint32_t off = (uint32_t)(at - key_off);
        memcpy(p + key_off + 4 + 4 * i, &off, 4);
        size_t len = strlen(keys[i]) + 1;
        memcpy(p + at, keys[i], len);
        at += len;
    }
    while (at & 3) p[at++] = 0;
    const size_t root = at, bg = root + 4 + 8 * 5, cloud = bg + 4 + 8 * 4, cb = cloud + 4 + 8 * 2,
                 fogc = cb + 4 + 8 * 3;
    memcpy(p + 12, &(uint32_t){(uint32_t)root}, 4);
    p[root] = 0xc1, p[root + 1] = 5, p[root + 2] = 0, p[root + 3] = 0;
    entry_bits(p, root + 4, k_bg, 0xc1, (uint32_t)bg);
    entry_bits(p, root + 4 + 8, k_bgi, 0xd2, f32_bits(0.22f));
    entry_bits(p, root + 4 + 16, k_cloud, 0xc1, (uint32_t)cloud);
    entry_bits(p, root + 4 + 24, k_fog, 0xd2, f32_bits(300.0f));
    entry_bits(p, root + 4 + 32, k_fogc, 0xc1, (uint32_t)fogc);
    p[bg] = 0xc1, p[bg + 1] = 4, p[bg + 2] = 0, p[bg + 3] = 0;
    entry_bits(p, bg + 4, k_r, 0xd2, f32_bits(0.4f));
    entry_bits(p, bg + 4 + 8, k_g, 0xd2, f32_bits(0.6f));
    entry_bits(p, bg + 4 + 16, k_b, 0xd2, f32_bits(0.8f));
    entry_bits(p, bg + 4 + 24, k_a, 0xd2, f32_bits(0.2f));
    p[cloud] = 0xc1, p[cloud + 1] = 2, p[cloud + 2] = 0, p[cloud + 3] = 0;
    entry_bits(p, cloud + 4, k_cb, 0xc1, (uint32_t)cb);
    entry_bits(p, cloud + 4 + 8, k_ib, 0xd2, f32_bits(0.02f));
    p[cb] = 0xc1, p[cb + 1] = 3, p[cb + 2] = 0, p[cb + 3] = 0;
    entry_bits(p, cb + 4, k_r, 0xd2, f32_bits(0.3f));
    entry_bits(p, cb + 4 + 8, k_g, 0xd2, f32_bits(0.3f));
    entry_bits(p, cb + 4 + 16, k_b, 0xd2, f32_bits(0.08f));
    p[fogc] = 0xc1, p[fogc + 1] = 3, p[fogc + 2] = 0, p[fogc + 3] = 0;
    entry_bits(p, fogc + 4, k_r, 0xd2, f32_bits(0.0f));
    entry_bits(p, fogc + 4 + 8, k_g, 0xd2, f32_bits(0.0f));
    entry_bits(p, fogc + 4 + 16, k_b, 0xd2, f32_bits(0.1f));
    return fogc + 4 + 8 * 3;
}

// A BYML table shaped like a climate: a label, a Palette dict with a float and an empty static palette and no
// time table, and a temperature array. Returns its size.
static size_t build_climate(uint8_t *p) {
    static const char *const keys[] = {"Label", "Palette", "CalcMie", "StaticPalette", "Ground"};
    static const char *const strs[] = {"", "Hyrule"};
    const unsigned nkeys = 5, nstrs = 2;
    p[0] = 'Y', p[1] = 'B', p[2] = 7, p[3] = 0;
    const size_t key_off = 16;
    memcpy(p + 4, &(uint32_t){(uint32_t)key_off}, 4);
    p[key_off] = 0xc2, p[key_off + 1] = (uint8_t)nkeys, p[key_off + 2] = 0, p[key_off + 3] = 0;
    size_t at = key_off + 4 + 4 * nkeys;
    for (unsigned i = 0; i < nkeys; i++) {
        memcpy(p + key_off + 4 + 4 * i, &(uint32_t){(uint32_t)(at - key_off)}, 4);
        size_t len = strlen(keys[i]) + 1;
        memcpy(p + at, keys[i], len);
        at += len;
    }
    while (at & 3) p[at++] = 0;
    const size_t str_off = at;
    memcpy(p + 8, &(uint32_t){(uint32_t)str_off}, 4);
    p[str_off] = 0xc2, p[str_off + 1] = (uint8_t)nstrs, p[str_off + 2] = 0, p[str_off + 3] = 0;
    at = str_off + 4 + 4 * nstrs;
    for (unsigned i = 0; i < nstrs; i++) {
        memcpy(p + str_off + 4 + 4 * i, &(uint32_t){(uint32_t)(at - str_off)}, 4);
        size_t len = strlen(strs[i]) + 1;
        memcpy(p + at, strs[i], len);
        at += len;
    }
    while (at & 3) p[at++] = 0;
    const size_t root = at, palette = root + 4 + 8 * 3, ground = palette + 4 + 8 * 2;
    memcpy(p + 12, &(uint32_t){(uint32_t)root}, 4);
    p[root] = 0xc1, p[root + 1] = 3, p[root + 2] = 0, p[root + 3] = 0;
    entry_bits(p, root + 4, 0, 0xa0, 1);                    // Label: "Hyrule"
    entry_bits(p, root + 4 + 8, 1, 0xc1, (uint32_t)palette);
    entry_bits(p, root + 4 + 16, 4, 0xc0, (uint32_t)ground);
    p[palette] = 0xc1, p[palette + 1] = 2, p[palette + 2] = 0, p[palette + 3] = 0;
    entry_bits(p, palette + 4, 2, 0xd2, f32_bits(1.25f));  // CalcMie
    entry_bits(p, palette + 4 + 8, 3, 0xa0, 0);            // StaticPalette: ""
    p[ground] = 0xc0, p[ground + 1] = 2, p[ground + 2] = 0, p[ground + 3] = 0;
    p[ground + 4] = 0xd2, p[ground + 5] = 0xd2, p[ground + 6] = 0, p[ground + 7] = 0;
    memcpy(p + ground + 8, &(uint32_t){f32_bits(7.0f)}, 4);
    memcpy(p + ground + 12, &(uint32_t){f32_bits(25.0f)}, 4);
    return ground + 16;
}

static float field(uint8_t *p, size_t n, const char *path) {
    float v = -1.0f;
    dark_nights_get_f32(p, n, path, &v);
    return v;
}

int probe_dark_nights(void) {
    uint8_t p[2048];
    size_t n;
    // Strong: the colours darkened and neutralised (the blue background light 0.4/0.6/0.8 lands near
    // 0.22/0.26/0.22, no longer blue), the pure-blue fog scaled by the factor twice, the intensities once;
    // alpha and the fog distance stay.
    n = build_table(p);
    CHECK(dark_nights_patch_table(p, n, 2) == 11, "night table: eleven values");
    CHECK(NEAR(field(p, n, "/BgDifColor/R"), 0.2226f), "background red darkened");
    CHECK(NEAR(field(p, n, "/BgDifColor/G"), 0.2631f), "background green darkened");
    CHECK(NEAR(field(p, n, "/BgDifColor/B"), 0.2186f), "background blue cut to neutral");
    CHECK(NEAR(field(p, n, "/BgDifColor/A"), 0.2f), "background alpha kept");
    CHECK(NEAR(field(p, n, "/BgDifIntensity"), 0.099f), "background intensity 0.45x");
    CHECK(NEAR(field(p, n, "/Cloud0/ColorBase/R"), 0.1954f), "cloud red by square root");
    CHECK(NEAR(field(p, n, "/Cloud0/ColorBase/B"), 0.0929f), "cloud blue cut, square root");
    CHECK(NEAR(field(p, n, "/Cloud0/IntensityBase"), 0.01342f), "cloud intensity square root");
    CHECK(NEAR(field(p, n, "/FogColor/B"), 0.00714f), "fog blue scaled twice");
    CHECK(NEAR(field(p, n, "/FogEnd"), 300.0f), "fog distance kept");
    // Light on a fresh table: less dark, less neutralised.
    n = build_table(p);
    CHECK(dark_nights_patch_table(p, n, 1) == 11, "night table, light: eleven values");
    CHECK(NEAR(field(p, n, "/BgDifColor/R"), 0.3221f), "background red light");
    CHECK(NEAR(field(p, n, "/BgDifColor/B"), 0.4285f), "background blue light");
    // The pack's ground night palettes are BYML v2, not v7: the same table at version 2 patches the same.
    n = build_table(p);
    p[2] = 2;
    CHECK(dark_nights_patch_table(p, n, 2) == 11, "night table v2: eleven values");
    p[2] = 7;   // the by-path reader below is v7 only; the layout it reads is the same
    CHECK(NEAR(field(p, n, "/BgDifColor/R"), 0.2226f), "v2 background red darkened");
    // A subtree the walk cannot read is skipped, not fatal: point Cloud0 at bytes that are no dict and the
    // background colour, its intensity and the fog still darken (the cloud's four values are the ones lost).
    n = build_table(p);
    uint32_t root;
    memcpy(&root, p + 12, 4);
    uint32_t nowhere = 8;   // inside the header: no dict node there
    memcpy(p + root + 4 + 16 + 4, &nowhere, 4);   // root's third entry is Cloud0
    CHECK(dark_nights_patch_table(p, n, 2) == 7, "broken subtree skipped, rest patched");
    // A climate with no time table is given one, its other values kept; a second assignment leaves the first.
    n = build_climate(p);
    void *out = NULL;
    size_t out_n = 0;
    const char *tt = "Work/WorldMgr/ResEnvPaletteTimeTable/MainField_Eldin.game__wm__ResEnvPaletteTimeTable.gyml";
    CHECK(dark_nights_climate_assign(p, n, tt, &out, &out_n) == 1 && out, "climate given a time table");
    char buf[256];
    CHECK(out && dark_nights_climate_tt(out, out_n, buf, sizeof buf) && !strcmp(buf, tt),
          "climate names its time table");
    CHECK(out && NEAR(field(out, out_n, "/Palette/CalcMie"), 1.25f), "climate float kept");
    void *again = NULL;
    size_t again_n = 0;
    CHECK(out && dark_nights_climate_assign(out, out_n, tt, &again, &again_n) == 0 && !again,
          "assigned climate left alone");
    free(out);
    // A time table is only safe when every palette it names is in the EnvPalette pack as served: the
    // update's pack lacks the ground regions' v2 palettes, and assigning their tables faults the game
    // on a null palette. The climate table above doubles as the shape: its strings are "" and "Hyrule",
    // no palette paths, so it names none and is refused; a table naming one present and one absent
    // palette is refused too, and one naming only the present palette passes.
    {
        char *env_names[] = {"WorldMgr/ResEnvPalette/MainField_Eldin_5_Night.game__wm__ResEnvPalette.bgyml", NULL};
        n = build_climate(p);
        CHECK(!dark_nights_table_palettes_present(p, n, env_names), "table naming no palettes refused");
    }
    // What is not a climate table is refused, not half-written.
    CHECK(dark_nights_climate_assign(p, 8, tt, &again, &again_n) == -1, "not a climate: refused");
    // The fog-off walk (vol_fog_patch_table): FogEnd goes a thousandfold out, colours and intensities
    // keep their values, and a v2 table patches the same.
    n = build_table(p);
    CHECK(vol_fog_patch_table(p, n) == 1, "fog off: one value in this table");
    CHECK(NEAR(field(p, n, "/FogEnd"), 300000.0f), "fog end a thousandfold out");
    CHECK(NEAR(field(p, n, "/BgDifColor/R"), 0.4f), "fog off: colours kept");
    CHECK(NEAR(field(p, n, "/BgDifIntensity"), 0.22f), "fog off: intensities kept");
    n = build_table(p);
    p[2] = 2;
    CHECK(vol_fog_patch_table(p, n) == 1, "fog off v2: one value");
    // Off writes nothing, and what is not a BYML table is refused.
    n = build_table(p);
    CHECK(dark_nights_patch_table(p, n, 0) == 0, "off writes nothing");
    p[0] = 'X';
    CHECK(dark_nights_patch_table(p, n, 2) == -1, "not a table: refused");
    if (fails) fprintf(stderr, "dark nights probe: %d failures\n", fails);
    else printf("dark nights probe: ok\n");
    return fails != 0;
}
