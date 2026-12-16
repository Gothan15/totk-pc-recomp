// --probe-vol-fog: the fog-off walk of a palette table (vol_fog_pack.c) on a table made here. Needs no game files.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "host.h"

static int fails;
#define CHECK(c, what) do { if (!(c)) { fails++; fprintf(stderr, "FAIL vol fog: %s\n", what); } } while (0)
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

// A BYML table shaped like a palette: a background colour with its intensity, a cloud block with a
// colour and an intensity, and a fog distance. Returns its size.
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

static float field(uint8_t *p, size_t n, const char *path) {
    float v = -1.0f;
    vol_fog_get_f32(p, n, path, &v);
    return v;
}


int probe_vol_fog(void) {
    uint8_t p[2048];
    size_t n;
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
    // What is not a BYML table is refused.
    n = build_table(p);
    p[0] = 'X';
    CHECK(vol_fog_patch_table(p, n) == -1, "not a table: refused");
    if (fails) fprintf(stderr, "vol fog probe: %d failures\n", fails);
    else printf("vol fog probe: ok\n");
    return fails != 0;
}
