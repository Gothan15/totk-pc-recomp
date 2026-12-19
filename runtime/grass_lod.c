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

// Experimental clamp probe (grass_clamp_probe, Graphics, restart): the exact clamp instructions after each
// grass load are not in this repo -- the patch sites only carry the load word -- so patching the clamp blind
// would mean guessing its length and registers. With the probe on, the first far-ring call reads the guest
// words around every known grass load site (recomp/patches-v143.txt, set grass) from main's image and logs
// them, flagging the clamp pattern other ports found: a mov/movk pair building 0x3e7b5003 (0.2454224), an
// fmax, an fmov from a general register, or a literal load of the constant. One log from a real 1.4.3 main
// pins each clamp site's address, length and registers, which is what a bypass patch needs. Nothing on
// screen changes; the scan runs once and only while the toggle is on. The 2026-12-17 logs pinned all 23
// load sites (set grassclamp in patches-v143.txt); the window runs to +192, and to +1024 for
// main+0xe75aa8 alone, whose clamp sits at +0x118 after a singleton call and object build (s8 held the
// scaled factor meanwhile). Chunked lines keep each log line inside the buffer.
static const uint32_t grass_load_sites[] = {
    0xe6a388, 0xe6c43c, 0xe6ea8c, 0xe7109c, 0xe73748, 0xe73fe0, 0xe7577c, 0xe75aa8,
    0xe75d24, 0xe77284, 0xe77988, 0xe797a0, 0x1f06158, 0x1f062ec, 0x1f06dec, 0x1f06f84,
    0x1f0788c, 0x1f07d54, 0x1f085fc, 0x1f086b8, 0x1f08784, 0x1f08850, 0x1f08cb0,
};
static const char *grass_clamp_word_kind(uint32_t w) {
    if ((w & 0xffffffe0u) == 0x528a0060u || (w & 0xffffffe0u) == 0x72a7cf60u) return " const0.2454";
    if ((w & 0xff20fc00u) == 0x1e204800u) return " fmax";
    if ((w & 0xfffffc00u) == 0x1e270000u) return " fmov-s-w";
    if ((w & 0xff000000u) == 0x1c000000u) return " ldr-s-lit";
    if ((w & 0xff20fc00u) == 0x1e202000u) return " fcmp";
    if ((w & 0xff200c00u) == 0x1e200c00u) return " fcsel";
    return "";
}
static void grass_clamp_probe(void) {
    static volatile int32_t done;
    if (__atomic_exchange_n(&done, 1, __ATOMIC_RELAXED)) return;
    if (!cfg_int("TOTK_GRASS_CLAMP_PROBE")) return;
#ifdef MOD_MAIN_BASE
    for (size_t i = 0; i < sizeof grass_load_sites / sizeof *grass_load_sites; i++) {
        uint32_t site = grass_load_sites[i];
        // Solo main+0xe75aa8 necesita la ventana larga: su clamp está en +0x118, tras la llamada virtual
        // y la construcción del objeto, así que ese sitio se registra hasta +1024 en trozos del tamaño
        // de la ventana normal para no truncar la línea del log.
        int last = site == 0xe75aa8 ? 1024 : 192;
        for (int start = -16; start <= last; start += 208) {
            char line[2048];
            int n = snprintf(line, sizeof line, "grass clamp probe: site main+%x:", site);
            int end = start + 204 < last ? start + 204 : last;
            for (int off = start; off <= end && n > 0 && (size_t)n < sizeof line - 24; off += 4) {
                uint32_t w;
                memcpy(&w, (const void *)(uintptr_t)(MOD_MAIN_BASE + site + (int64_t)off), sizeof w); // off is signed: a uint32 cast would add ~4 GiB for -16
                n += snprintf(line + n, sizeof line - (size_t)n, " %+d:%08x%s", off, w,
                              off == 0 ? " load" : grass_clamp_word_kind(w));
            }
            rt_log("%s", line);
        }
    }
    rt_log("grass clamp probe: done, %zu sites; send this log back, then turn grass_clamp_probe off",
           sizeof grass_load_sites / sizeof *grass_load_sites);
#else
    rt_log("grass clamp probe: no layout.h in this build, cannot read main's image");
#endif
}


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
    grass_clamp_probe();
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
