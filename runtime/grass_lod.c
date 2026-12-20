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
#define HOST_GRASS_PROBE_DEBUG (RT_PATCH_PAGE + 0xe50)
#define GRASS_LOD_CLAMP 0.2454f

// Instrumentacion guest Near/Far (grass_guest_probe, Graphics, restart, apagado por defecto):
// solo lectura y log, sin tocar generacion, shader ni anillo host. Cabalga el mismo host call
// del anillo lejano (main+0xe77284): en ese punto x22 es el indice de entrada, x8 apunta a la
// entrada global main+0x3a200b70+indice*0x40 (byte +8 habilita, pares fade +0x2c/+0x30 y
// +0x34/+0x38, valor +0x14) y x9+0x4c es el factor LOD de vista. V2: las densidades
// Near/Far salen del this capturado en la entrada de la funcion debug main+0x202dc5c
// (set grassprobe, page +0xe50) y el censo de draws va por fence/shader/modelo.
int grass_guest_probe_wanted(void) {
    static volatile int32_t w = -1;
    int32_t v = __atomic_load_n(&w, __ATOMIC_RELAXED);
    if (v < 0) { v = cfg_int("TOTK_GRASS_GUEST_PROBE") ? 1 : 0; __atomic_store_n(&w, v, __ATOMIC_RELAXED); }
    return v;
}
static volatile uint64_t gp_calls, gp_debug_calls, gp_density_this;
static volatile uint32_t gp_max_index;
// Censo v2 por fotograma: fence de replay = fotograma, grupo = shader VS/FS +
// modelo (ibuf) + count. Al llegar fences nuevos se vuelcan y borran los viejos,
// asi cada linea es un fotograma, no un acumulado de sesion.
#define GP_GROUPS 192
typedef struct {
    uint64_t fence, ibuf, vs, fs, draws, instances;
    uint32_t count, max_inst, base_min, base_max;
    int used;
} GpGroup;
static GpGroup gp_groups[GP_GROUPS];
static volatile int32_t gp_lock;
static void gp_lock_acquire(void) {
    while (__atomic_exchange_n(&gp_lock, 1, __ATOMIC_ACQUIRE)) {}
}
static void gp_lock_release(void) { __atomic_store_n(&gp_lock, 0, __ATOMIC_RELEASE); }
static void gp_flush_old(uint64_t newest) {
    // Con replay en varios hilos pueden convivir 2-3 fences; se cierra todo
    // fence al menos 3 por detras del mas nuevo visto.
    for (;;) {
        uint64_t fence = UINT64_MAX;
        for (int i = 0; i < GP_GROUPS; i++)
            if (gp_groups[i].used && gp_groups[i].fence + 3 < newest && gp_groups[i].fence < fence)
                fence = gp_groups[i].fence;
        if (fence == UINT64_MAX) return;
        // Ordenar por instancias descendente (seleccion simple, pocos grupos).
        for (;;) {
            int best = -1;
            for (int i = 0; i < GP_GROUPS; i++)
                if (gp_groups[i].used && gp_groups[i].fence == fence &&
                    (best < 0 || gp_groups[i].instances > gp_groups[best].instances)) best = i;
            if (best < 0) break;
            GpGroup *g = &gp_groups[best];
            rt_log("grass_guest_probe frame fence=%llu vs=%016llx fs=%016llx model_ibuf=%#llx count=%u draws=%llu instances=%llu max_inst=%u base=%u..%u",
                   (unsigned long long)g->fence, (unsigned long long)g->vs, (unsigned long long)g->fs,
                   (unsigned long long)g->ibuf, g->count, (unsigned long long)g->draws,
                   (unsigned long long)g->instances, g->max_inst, g->base_min, g->base_max);
            g->used = 0;
        }
    }
}
void grass_guest_probe_draw(uint64_t fence, uint32_t count, uint32_t instances,
                            uint32_t base_instance, uint64_t ibuf, uint64_t vs, uint64_t fs) {
    if (!grass_guest_probe_wanted() || count != 36 || instances <= 1) return;
    gp_lock_acquire();
    gp_flush_old(fence);
    GpGroup *g = NULL, *empty = NULL;
    for (int i = 0; i < GP_GROUPS; i++) {
        GpGroup *c = &gp_groups[i];
        if (!c->used) { if (!empty) empty = c; continue; }
        if (c->fence == fence && c->ibuf == ibuf && c->vs == vs && c->fs == fs && c->count == count) { g = c; break; }
    }
    if (!g) g = empty;
    if (g) {
        if (!g->used) {
            memset(g, 0, sizeof *g);
            g->used = 1; g->fence = fence; g->ibuf = ibuf; g->vs = vs; g->fs = fs; g->count = count;
            g->base_min = g->base_max = base_instance;
        }
        g->draws++; g->instances += instances;
        if (instances > g->max_inst) g->max_inst = instances;
        if (base_instance < g->base_min) g->base_min = base_instance;
        if (base_instance > g->base_max) g->base_max = base_instance;
    }
    gp_lock_release();
}
static int gp_read(uint64_t a, void *out, size_t n) {
    if (!a || a >= (1ull << 47) || !mem_guest_readable(a, n)) return 0;
    memcpy(out, (const void *)(uintptr_t)a, n);
    return 1;
}
static float gp_f32(uint64_t a, int *ok) { float f = 0; *ok = gp_read(a, &f, 4) && isfinite(f); return f; }
// Densidades confirmadas: main+0x202dc5c es la funcion debug que imprime
// [Grass(Near)]/[Grass(Far)] density; x0 es el this con Near en +0x268 y Far
// en +0x388 (12 tipos, stride 0x18, densidad +0xc). El set grassprobe pone un
// bl host en su entrada (sub sp, #0x190 desplazado) solo con el toggle on.
static void gp_densities(const char *src) {
    uint64_t thisp = __atomic_load_n(&gp_density_this, __ATOMIC_RELAXED);
    if (!thisp) {
        rt_log("grass_guest_probe densities src=%s this=0 debug_calls=%llu (debug guest aun no llamado)",
               src, (unsigned long long)__atomic_load_n(&gp_debug_calls, __ATOMIC_RELAXED));
        return;
    }
    float d[24]; int nz = 0, bad = 0;
    for (int i = 0; i < 24; i++) {
        int ok; uint64_t base = thisp + (i < 12 ? 0x268 : 0x388) + (uint64_t)(i % 12) * 0x18 + 0xc;
        d[i] = gp_f32(base, &ok);
        if (!ok || d[i] < 0 || d[i] > 10) bad++;
        else if (d[i] > 0.001f) nz++;
    }
    rt_log("grass_guest_probe densities src=%s this=%#llx debug_calls=%llu nonzero=%d bad=%d near=%.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f far=%.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f %.3f",
           src, (unsigned long long)thisp,
           (unsigned long long)__atomic_load_n(&gp_debug_calls, __ATOMIC_RELAXED), nz, bad,
           d[0],d[1],d[2],d[3],d[4],d[5],d[6],d[7],d[8],d[9],d[10],d[11],
           d[12],d[13],d[14],d[15],d[16],d[17],d[18],d[19],d[20],d[21],d[22],d[23]);
}
static void host_grass_probe_debug(Cpu *c) {
    // Desplazada: sub sp, sp, #0x190 (main+0x202dc5c). x30 ya lo escribio el bl.
    c->sp -= 0x190;
    if (!grass_guest_probe_wanted()) return;
    __atomic_fetch_add(&gp_debug_calls, 1, __ATOMIC_RELAXED);
    uint64_t old = __atomic_exchange_n(&gp_density_this, c->x[0], __ATOMIC_RELAXED);
    if (old != c->x[0]) gp_densities("debug-entry");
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
    gp_densities("periodic");
#else
    rt_log("grass_guest_probe: no layout.h in this build, fade table/BSS unavailable");
    gp_densities("periodic");
#endif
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
    if (rt_game_version == 143) { rt_register_host(HOST_GRASS_LOD, host_grass_lod); rt_register_host(HOST_GRASS_PROBE_DEBUG, host_grass_probe_debug); }
}

#endif
#ifndef RT_PATCH_PAGE
int grass_guest_probe_wanted(void) { return 0; }
void grass_guest_probe_draw(uint64_t fence, uint32_t count, uint32_t instances, uint32_t base_instance, uint64_t ibuf, uint64_t vs, uint64_t fs) { (void)fence; (void)count; (void)instances; (void)base_instance; (void)ibuf; (void)vs; (void)fs; }
#endif
