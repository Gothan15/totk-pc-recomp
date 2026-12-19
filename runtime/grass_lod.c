// The 1.4.3 far-grass uniform builder's view LOD factor load (patch set "grass", recomp/patches-v143.txt).
//
// Every other grass site multiplies the factor it loads by page +168 in place. This one, main+0xe77284
// (ldr s3, [x9, #0x4c]), is a host call instead, so the first factor the game actually uses can be logged once:
// the blade reach follows grass_range, but the game clamps view factor times page factor to at least 0.2454, and the view
// factor at 16:9 was unmeasured (about 0.6 at 21:9), so the log says where the clamp starts eating the requested
// reach. The callback performs the displaced load and the same multiplication, and writes no register but s3; the
// enclosing function saves x30 in its prologue, so the bl's link write is harmless. It runs once per far ring per
// frame while the grass set is on, and after the first log it is a load, a multiply and an atomic test.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "cfg.h"
#include "grass_lod.h"
#include "host.h"
#if __has_include("layout.h")
#include "layout.h"
#endif

#if __has_include("patches.h")
#include "patches.h"
#endif

#ifdef RT_PATCH_PAGE

#define HOST_GRASS_LOD (RT_PATCH_PAGE + 0xf40)
#define GRASS_LOD_CLAMP 0.2454f

// Instrumentacion guest Near/Far (grass_guest_probe, Graphics, restart, apagado por defecto):
// solo lectura y log, sin tocar generacion, shader ni anillo host. Cabalga el mismo host call
// del anillo lejano (main+0xe77284): en ese punto x22 es el indice de entrada, x8 apunta a la
// entrada global main+0x3a200b70+indice*0x40 (byte +8 habilita, pares fade +0x2c/+0x30 y
// +0x34/+0x38, valor +0x14) y x9+0x4c es el factor LOD de vista. Las densidades Near/Far
// (12 tipos, this+0x268/+0x388, stride 0x18, densidad +0xc, funcion debug main+0x202dd20)
// no tienen this localizado todavia: se prueban punteros candidatos de registros y cadenas
// globales conocidas, validando 24 densidades finitas plausibles antes de loguearlas como
// candidatas, nunca como confirmadas. El volcado BSS es acotado: main+0x3a6c260..+0x3a6c300.
int grass_guest_probe_wanted(void) {
    static volatile int32_t w = -1;
    int32_t v = __atomic_load_n(&w, __ATOMIC_RELAXED);
    if (v < 0) { v = cfg_int("TOTK_GRASS_GUEST_PROBE") ? 1 : 0; __atomic_store_n(&w, v, __ATOMIC_RELAXED); }
    return v;
}
static volatile uint64_t gp_calls, gp_draws, gp_instances;
static volatile uint32_t gp_max_inst, gp_max_index;
static volatile uint32_t gp_inst_hist[16]; // instancias por draw en potencias de dos: caps repetidos
void grass_guest_probe_draw(uint32_t count, uint32_t instances) {
    if (!grass_guest_probe_wanted() || count != 36 || instances <= 1) return;
    __atomic_fetch_add(&gp_draws, 1, __ATOMIC_RELAXED);
    __atomic_fetch_add(&gp_instances, instances, __ATOMIC_RELAXED);
    uint32_t cur = __atomic_load_n(&gp_max_inst, __ATOMIC_RELAXED);
    while (instances > cur && !__atomic_compare_exchange_n(&gp_max_inst, &cur, instances, 0,
                                                            __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    int b = 0; while (b < 15 && (instances >> (b + 1))) b++;
    __atomic_fetch_add(&gp_inst_hist[b], 1, __ATOMIC_RELAXED);
}
static int gp_read(uint64_t a, void *out, size_t n) {
    if (!a || a >= (1ull << 47) || !mem_guest_readable(a, n)) return 0;
    memcpy(out, (const void *)(uintptr_t)a, n);
    return 1;
}
static float gp_f32(uint64_t a, int *ok) { float f = 0; *ok = gp_read(a, &f, 4) && isfinite(f); return f; }
static void gp_densities(uint64_t thisp, const char *src) {
    float d[24]; int nz = 0;
    for (int i = 0; i < 24; i++) {
        int ok; uint64_t base = thisp + (i < 12 ? 0x268 : 0x388) + (uint64_t)(i % 12) * 0x18 + 0xc;
        d[i] = gp_f32(base, &ok);
        if (!ok || d[i] < 0 || d[i] > 10) return;
        if (d[i] > 0.001f) nz++;
    }
    if (nz < 4) return;
    rt_log("grass_guest_probe densities candidate src=%s this=%#llx nonzero=%d near=%.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f far=%.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f",
           src, (unsigned long long)thisp, nz,
           d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7],d[8],d[9],d[10],d[11],
           d[12],d[13],d[14],d[15],d[16],d[17],d[18],d[19],d[20],d[21],d[22],d[23]);
}
static void grass_guest_probe(Cpu *c, float view, float page) {
    if (!grass_guest_probe_wanted()) return;
    uint64_t call = __atomic_fetch_add(&gp_calls, 1, __ATOMIC_RELAXED) + 1;
    uint32_t index = (uint32_t)c->x[22];
    uint32_t cur = __atomic_load_n(&gp_max_index, __ATOMIC_RELAXED);
    while (index > cur && !__atomic_compare_exchange_n(&gp_max_index, &cur, index, 0,
                                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    int first = call == 1, periodic = call % 600 == 0;
    if (!first && !periodic && index >= 32) return;
    float scaled = view * page;
    float effective = cfg_int("TOTK_GRASS_CLAMP_BYPASS") ? scaled
                      : scaled > GRASS_LOD_CLAMP ? scaled : GRASS_LOD_CLAMP;
    // Entrada actual y tabla global acotada (32 entradas): pares fade crudos y distancia
    // derivada fade/effective, que es como el constructor escribe los reciprocos.
    uint64_t entry = c->x[8];
    int ok1, ok2, ok3, ok4, ok5; uint8_t enabled = 0;
    gp_read(entry + 8, &enabled, 1);
    float f0 = gp_f32(entry + 0x2c, &ok1), f1 = gp_f32(entry + 0x30, &ok2);
    float f2 = gp_f32(entry + 0x34, &ok3), f3 = gp_f32(entry + 0x38, &ok4);
    float v14 = gp_f32(entry + 0x14, &ok5);
    if (first || periodic || index < 32)
        rt_log("grass_guest_probe call=%llu index=%u enabled=%u view=%.4f page=%.3f scaled=%.4f effective=%.4f clamp=%.4f fade=%.3f/%.3f %.3f/%.3f v14=%.3f derived_max=%.1fm ok=%d%d%d%d%d",
               (unsigned long long)call, index, enabled, view, page, scaled, effective, GRASS_LOD_CLAMP,
               f0, f1, f2, f3, v14,
               effective > 0 ? (f1 > f3 ? f1 : f3) / effective : 0, ok1, ok2, ok3, ok4, ok5);
    if (!first && !periodic) return;
#ifdef MOD_MAIN_BASE
    for (uint32_t i = 0; i < 32; i++) {
        uint64_t e = MOD_MAIN_BASE + 0x3a200b70ull + (uint64_t)i * 0x40;
        uint8_t en = 0; int a, b, cc, d;
        gp_read(e + 8, &en, 1);
        float p0 = gp_f32(e + 0x2c, &a), p1 = gp_f32(e + 0x30, &b);
        float p2 = gp_f32(e + 0x34, &cc), p3 = gp_f32(e + 0x38, &d);
        if (en || p0 || p1 || p2 || p3)
            rt_log("grass_guest_probe fade_table[%u] enabled=%u fade=%.3f/%.3f %.3f/%.3f derived=%.1f/%.1fm",
                   i, en, p0, p1, p2, p3,
                   effective > 0 ? p1 / effective : 0, effective > 0 ? p3 / effective : 0);
    }
    // Volcado BSS acotado en floats, 10 por linea.
    for (uint32_t off = 0x3a6c260; off < 0x3a6c300; off += 40) {
        char line[512]; int n = snprintf(line, sizeof line, "grass_guest_probe bss main+%x:", off);
        for (int i = 0; i < 10 && n > 0 && (size_t)n < sizeof line - 24; i++) {
            int ok; float f = gp_f32(MOD_MAIN_BASE + off + (uint64_t)i * 4, &ok);
            n += snprintf(line + n, sizeof line - (size_t)n, " %.4f", ok ? f : 0);
        }
        rt_log("%s", line);
    }
    // Candidatos a this de densidades: registros del constructor y cadena global
    // main+0x3a83968 -> [global] -> +0xd0 que el propio constructor usa para la camara.
    gp_densities(c->x[20], "x20");
    gp_densities(c->x[26], "x26");
    uint64_t g = 0, obj = 0;
    if (gp_read(MOD_MAIN_BASE + 0x3a83968ull, &g, 8) && gp_read(g + 0xd0, &obj, 8)) {
        gp_densities(g, "global3a83968");
        gp_densities(obj, "global3a83968+d0");
    }
#else
    rt_log("grass_guest_probe: no layout.h in this build, fade table/BSS/densities unavailable");
#endif
    char hist[256]; int hn = snprintf(hist, sizeof hist, "grass_guest_probe draws candidate count36: draws=%llu instances=%llu max_inst=%u max_index=%u hist_pow2=",
                                      (unsigned long long)__atomic_load_n(&gp_draws, __ATOMIC_RELAXED),
                                      (unsigned long long)__atomic_load_n(&gp_instances, __ATOMIC_RELAXED),
                                      __atomic_load_n(&gp_max_inst, __ATOMIC_RELAXED),
                                      __atomic_load_n(&gp_max_index, __ATOMIC_RELAXED));
    for (int i = 0; i < 16 && hn > 0 && (size_t)hn < sizeof hist - 16; i++)
        hn += snprintf(hist + hn, sizeof hist - (size_t)hn, "%u:%u ", i,
                       __atomic_load_n(&gp_inst_hist[i], __ATOMIC_RELAXED));
    rt_log("%s", hist);
}
static void host_grass_lod(Cpu *c) {
    float view, page;
    memcpy(&view, (const void *)(uintptr_t)(c->x[9] + 0x4c), sizeof view);
    memcpy(&page, (const uint8_t *)rt_patch_page() + 168, sizeof page);
    grass_guest_probe(c, view, page);
    static volatile int32_t logged;
    if (view > 0 && page > 0 && !__atomic_exchange_n(&logged, 1, __ATOMIC_RELAXED)) {
        float product = view * page;
        int bypass = cfg_int("TOTK_GRASS_CLAMP_BYPASS");
        float effective = bypass || product > GRASS_LOD_CLAMP ? 1.0f / page : view / GRASS_LOD_CLAMP;
        rt_log("grass: view LOD factor f=%.4f observed, page factor %.3f, product %.4f (clamp %.4f); blade reach "
               "x%.2f effective of x%.2f requested%s",
               view, page, product, GRASS_LOD_CLAMP, effective, 1.0f / page,
               bypass ? " (grass_clamp_bypass on: all 23 clamp sites removed)"
               : product > GRASS_LOD_CLAMP ? "" : ", the clamp is capping the requested reach "
               "(grass_range 240 % asks exactly this reach for 36 % of the 400 % map area)");
    }
    float scaled = view * page;
    memcpy(&c->v[3], &scaled, sizeof scaled);
}

__attribute__((constructor)) static void grass_lod_register(void) {
    if (rt_game_version == 143) rt_register_host(HOST_GRASS_LOD, host_grass_lod);
}

#endif
#ifndef RT_PATCH_PAGE
int grass_guest_probe_wanted(void) { return 0; }
void grass_guest_probe_draw(uint32_t count, uint32_t instances) { (void)count; (void)instances; }
#endif
