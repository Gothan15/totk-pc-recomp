// The shadow caster census (shadow_census = 1 in totk.ini, [diagnostics], or TOTK_SHADOW_CENSUS=1 in the
// environment, which overrides the file): phase 1 of the own-shadow-map plan. Log only, no cost in normal
// play. It counts the guest's depth-only shadow passes per cascade -- draws, instances, estimated triangles,
// program families, and which uniform blocks change between cascades for the same family (the cascade-matrix
// candidates a re-draw would patch). If the families are few and a slot isolates, re-drawing casters into our
// own far cascades is viable; if they are hundreds or nothing isolates, the plan stops here.
#include <stdint.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "nvn_api.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_exec.h"

// Called from the draw ops (vk_exec_draw.c) after a draw is prepared, so the pass signature is the one
// the draw really recorded into. A shadow pass is depth-only into a layer of a four-or-more-layer D16
// array (the sun cascades); other depth-only passes are counted by signature too, so the log itself
// says whether the identification is clean. Per program family and cascade: draws, instances, estimated
// triangles, and a hash of each bound uniform block (vertex and fragment stages, first draw seen per
// family and cascade). A slot whose hash changes between cascades while its size holds is a candidate
// for the cascade matrix a re-draw would patch; a slot that never changes is object or camera data.
#define CENSUS_FAMILIES 1024
#define CENSUS_SLOTS 36   // vertex slots 0..17, then fragment slots 0..17
typedef struct {
    uint64_t serial;
    uint64_t draws[4], inst[4], tris[4];
    uint64_t ubo_hash[4][CENSUS_SLOTS];
    uint32_t ubo_size[CENSUS_SLOTS];
    uint8_t sampled[4];
} CensusFamily;
static struct {
    int on;   // -1 not read, 0 off, 1 on
    PlatMutex lock;
    CensusFamily fam[CENSUS_FAMILIES];
    int nfam, overflow;
    uint64_t shadow_draws[4], other_depth_draws;
    uint32_t pass_w[4], pass_h[4];
    uint64_t last_log_frame;
} CS = {.on = -1, .lock = PLAT_MUTEX_INIT};

// Read the setting once, at the first present (vk_shadow_census_frame) or the first draw, whichever comes first,
// and say in the log whether the census is on and which way it was set: an environment variable that never
// reaches the process (a launcher that does not pass it on) otherwise fails silently, with no census lines
// and nothing saying why. The menu toggle writes the totk.ini key, so it reads as the file here.
static void census_resolve(void) {
    if (CS.on >= 0) return;
    plat_mutex_lock(&CS.lock);
    if (CS.on < 0) {
        CS.on = cfg_bool("TOTK_SHADOW_CENSUS") ? 1 : 0;
        const char *via = cfg_from_env("TOTK_SHADOW_CENSUS") ? "TOTK_SHADOW_CENSUS in the environment"
                          : cfg_is_set("TOTK_SHADOW_CENSUS") ? "shadow_census in totk.ini"
                                                             : "shadow_census unset, the default";
        if (CS.on)
            rt_log("shadow census: on (%s), logging the guest's shadow passes", via);
        else
            rt_log("shadow census: off (%s); set shadow_census = 1 under [diagnostics] in totk.ini, or "
                   "TOTK_SHADOW_CENSUS=1 in the environment, and restart", via);
    }
    plat_mutex_unlock(&CS.lock);
}

// At each present (vk_backend.c): resolves the setting once, so the log says whether the census is on even
// before the first shadow draw.
void vk_shadow_census_frame(void) { census_resolve(); }

static uint64_t census_hash(const void *p, uint64_t n) {
    const uint8_t *b = p;
    uint64_t h = 1469598103934665603ull;
    for (uint64_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ull;
    return h;
}

static void census_log_locked(uint64_t frame) {
    rt_log("shadow census: frame %llu, %d program families in the sun cascades%s; draws per cascade "
           "%llu %llu %llu %llu, other depth-only draws %llu; cascade sizes %ux%u %ux%u %ux%u %ux%u",
           (unsigned long long)frame, CS.nfam, CS.overflow ? " (table full, more not recorded)" : "",
           (unsigned long long)CS.shadow_draws[0], (unsigned long long)CS.shadow_draws[1],
           (unsigned long long)CS.shadow_draws[2], (unsigned long long)CS.shadow_draws[3],
           (unsigned long long)CS.other_depth_draws, CS.pass_w[0], CS.pass_h[0], CS.pass_w[1], CS.pass_h[1],
           CS.pass_w[2], CS.pass_h[2], CS.pass_w[3], CS.pass_h[3]);
    int shown = 0;
    for (int i = 0; i < CS.nfam && shown < 40; i++) {
        CensusFamily *f = &CS.fam[i];
        uint64_t draws = f->draws[0] + f->draws[1] + f->draws[2] + f->draws[3];
        if (!draws) continue;
        // Slots whose contents change between cascades: the cascade-matrix candidates.
        char cand[256] = "";
        int ncand = 0;
        for (int s = 0; s < CENSUS_SLOTS; s++) {
            uint64_t h0 = 0;
            int differ = 0, seen = 0;
            for (int c = 0; c < 4; c++) {
                if (!f->sampled[c] || !f->ubo_size[s]) continue;
                if (!seen) h0 = f->ubo_hash[c][s], seen = 1;
                else if (f->ubo_hash[c][s] != h0) differ = 1;
            }
            if (differ && ncand < 12) {
                char one[24];
                snprintf(one, sizeof one, " %c%d(%uB)", s < 18 ? 'v' : 'f', s % 18, f->ubo_size[s]);
                strncat(cand, one, sizeof cand - strlen(cand) - 1);
                ncand++;
            }
        }
        rt_log("shadow census: family %llu draws %llu/%llu/%llu/%llu inst %llu tris~%llu matrix candidates:%s",
               (unsigned long long)f->serial, (unsigned long long)f->draws[0], (unsigned long long)f->draws[1],
               (unsigned long long)f->draws[2], (unsigned long long)f->draws[3],
               (unsigned long long)(f->inst[0] + f->inst[1] + f->inst[2] + f->inst[3]),
               (unsigned long long)(f->tris[0] + f->tris[1] + f->tris[2] + f->tris[3]),
               ncand ? cand : " none");
        shown++;
    }
    if (CS.nfam > shown) rt_log("shadow census: %d more families not listed", CS.nfam - shown);
}

void vk_shadow_census_draw(VkExec *ex, uint32_t count, uint32_t instances) {
    census_resolve();
    if (!CS.on || !ex->in_pass || ex->pass_ncolor) return;
    int cascade = -1;
    if (ex->pass_depth == VK_FORMAT_D16_UNORM && ex->depth.img && ex->depth.img->layers >= 4 &&
        ex->depth.base_layer < 4)
        cascade = (int)ex->depth.base_layer;
    plat_mutex_lock(&CS.lock);
    if (cascade < 0) {
        CS.other_depth_draws++;
        plat_mutex_unlock(&CS.lock);
        return;
    }
    CS.shadow_draws[cascade]++;
    CS.pass_w[cascade] = ex->pass_w, CS.pass_h[cascade] = ex->pass_h;
    uint64_t serial = ex->prog_serial ? ex->prog_serial : (uint64_t)(uintptr_t)ex->prog;
    CensusFamily *f = NULL;
    for (int i = 0; i < CS.nfam; i++)
        if (CS.fam[i].serial == serial) { f = &CS.fam[i]; break; }
    if (!f && CS.nfam < CENSUS_FAMILIES) {
        f = &CS.fam[CS.nfam++];
        memset(f, 0, sizeof *f);
        f->serial = serial;
    }
    if (!f) CS.overflow = 1;
    if (f) {
        f->draws[cascade]++;
        f->inst[cascade] += instances;
        f->tris[cascade] += (uint64_t)(count / 3) * instances;
        if (!f->sampled[cascade]) {
            f->sampled[cascade] = 1;
            static const int stages[2] = {0, 4};   // GFX_STAGE_VS, GFX_STAGE_FS (gfx.h)
            for (int s = 0; s < 2; s++)
                for (int slot = 0; slot < 18; slot++) {
                    const p_bind_buf *b = &ex->ubo[stages[s]][slot];
                    int k = s * 18 + slot;
                    if (!b->addr || !b->size) continue;
                    f->ubo_size[k] = (uint32_t)b->size;
                    uint64_t n = b->size < 512 ? b->size : 512;
                    f->ubo_hash[cascade][k] = census_hash((const void *)(uintptr_t)b->addr, n);
                }
        }
    }
    uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (frame > 600 && frame - CS.last_log_frame >= 1800) {
        CS.last_log_frame = frame;
        census_log_locked(frame);
    }
    plat_mutex_unlock(&CS.lock);
}
