// The shadow caster census (shadow_census = 1 in totk.ini, [diagnostics], or TOTK_SHADOW_CENSUS=1 in the
// environment, which overrides the file): phase 1 of the own-shadow-map plan. Log only, no cost in normal
// play. It counts the guest's depth-only shadow passes per cascade -- draws, instances, estimated triangles,
// program families, and which uniform blocks change between cascades for the same family (the cascade-matrix
// candidates a re-draw would patch). If the families are few and a slot isolates, re-drawing casters into our
// own far cascades is viable; if they are hundreds or nothing isolates, the plan stops here.
//
// Census v2 (the "shadow census v2" log lines) identifies the cascade matrix itself. The v1 hash samples the
// first draw of a family in each cascade, which is a different object per cascade, so almost every block
// "changes". V2 instead pairs the SAME draw between cascades of one sampled frame (one frame in 600): a draw
// is keyed by family, its principal vertex buffer, index buffer, count, instances and principal storage
// buffer, the bytes of every bound uniform block are copied, and adjacent cascades of a key are diffed in
// 16-byte ranges. Aggregated per family and slot, the range that changes in over 90 % of the pairs while the
// rest never changes is the cascade matrix (64 bytes for a 4x4, 48 for a 3x4, 4 for a cascade index); the log
// also says whether a slot's address is shared between families (one global block to patch, or one per
// family) and prints the candidate range's contents in two cascades, where an orthographic matrix is
// recognisable by its scale. Copies read guest memory directly, as the v1 hash does: a block the guest only
// rewrote through UpdateUniformBuffer inside the pass still shows its old bytes here.
#include <stdint.h>
#include <stdlib.h>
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

// ---- census v2: one sampled frame, paired draws, block diffs (see the file header)
#define V2_PERIOD 600          // sample one frame in this many
#define V2_FIRST 600           // first sampled frame: past the loading screens, like the v1 log gate
#define V2_KEYS 1536           // distinct draw keys kept per sample (a frame holds ~700 shadow draws)
#define V2_TABLE 4096          // key hash table, a power of two
#define V2_ARENA (24u << 20)   // copied uniform bytes per sample; past it blocks are dropped, and counted
#define V2_BLOCK_CAP 8192      // bytes copied of one block; a bigger block is diffed over its head only
#define V2_FAMILIES 1024       // families aggregated per sample
#define V2_FAMILIES_LOG 40     // families listed per sample, the ones with the most pairs first
#define V2_CANDIDATES 6        // candidate ranges whose contents are printed
typedef struct {
    uint64_t addr;             // bound address, 0: slot unbound in this cascade
    uint32_t size;             // bound size
    uint32_t off;              // copy in the arena, UINT32_MAX: not copied (budget, or unreadable address)
    uint32_t len;              // copied bytes, at most V2_BLOCK_CAP
} V2Slot;
typedef struct {
    uint64_t serial;           // family
    uint64_t vb, vb_size;      // principal vertex buffer: the first bound slot, its address and size
    uint64_t ib;               // index buffer address, 0 for a non-indexed draw
    uint64_t ssbo, ssbo_size;  // principal storage buffer: first bound vertex slot, else fragment
    uint32_t count, instances;
    int32_t base, base_inst;   // first vertex / base vertex, and base instance
    uint8_t vb_slot, ssbo_stage, ssbo_slot;   // 255: none bound
    uint8_t seen_mask;         // bit per cascade the key was captured in; first draw per cascade wins
    int32_t fam;               // analysis: index of its family aggregate, -1 until then
    V2Slot slot[4][CENSUS_SLOTS];
} V2Key;
// Per family and slot (and once per slot over all families): how often each 16-byte range was compared and
// how often it differed, the distinct bound addresses (the first few; more sets addr_over), the biggest size.
typedef struct {
    uint32_t pairs, size_mismatch, max_size, nranges;
    uint16_t *changed, *seen;  // per 16-byte range, nranges entries
    uint64_t addrs[8];
    int naddrs, addr_over, trunc;   // trunc: some bound block was bigger than V2_BLOCK_CAP
} V2SlotAgg;
typedef struct {
    uint64_t serial;
    uint32_t keys, paired_keys, key_pairs;   // key_pairs: adjacent-cascade pairs over its keys
    V2SlotAgg slot[CENSUS_SLOTS];
} V2FamAgg;

static struct {
    int on;   // -1 not read, 0 off, 1 on
    PlatMutex lock;
    CensusFamily fam[CENSUS_FAMILIES];
    int nfam, overflow;
    uint64_t shadow_draws[4], other_depth_draws;
    uint32_t pass_w[4], pass_h[4];
    uint64_t last_log_frame;
    // Census v2 state. The buffers are allocated at the first sample and kept; with the census off none of
    // this is touched past the CS.on check the v1 hook already makes on every draw.
    uint64_t v2_next;          // frame the next sample opens at
    uint64_t v2_frame;         // frame being sampled, while v2_open
    int v2_open, v2_dead;      // v2_dead: allocation failed, v2 stays off (logged once)
    V2Key *v2_keys;
    int32_t *v2_table;         // V2_TABLE entries: key index, -1 empty
    uint8_t *v2_arena;
    int v2_nkeys, v2_overflow, v2_dups, v2_dropped, v2_trunc;
    uint32_t v2_arena_used;
    uint64_t v2_draws[4];
} CS = {.on = -1, .lock = PLAT_MUTEX_INIT, .v2_next = V2_FIRST};

// Read the setting once, at the first present (vk_shadow_census_frame) or the first draw, whichever comes first,
// and say in the log whether the census is on and which way it was set: an environment variable that never
// reaches the process (a launcher that does not pass it on) otherwise fails silently, with no census lines
// and nothing saying why. The menu toggle writes the totk.ini key, so it reads as the file here.
// Flag para el caller de cada draw (vk_exec_draw.c): -1 sin resolver todavía (el caller llama y esto resuelve),
// 0 apagado (el caller ni llama al hook), 1 encendido. Se resuelve una vez, al primer present o draw.
volatile int vk_shadow_census_on = -1;

static void census_resolve(void) {
    if (CS.on >= 0) return;
    plat_mutex_lock(&CS.lock);
    if (CS.on < 0) {
        CS.on = cfg_bool("TOTK_SHADOW_CENSUS") ? 1 : 0;
        __atomic_store_n(&vk_shadow_census_on, CS.on, __ATOMIC_RELAXED);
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

static void v2_close_locked(void);   // below; vk_shadow_census_frame closes a sample the draws left open

// At each present (vk_backend.c): resolves the setting once, so the log says whether the census is on even
// before the first shadow draw. It also closes a v2 sample whose frame is two presents past: the draw hook
// closes it on the next frame's first shadow draw, but a scene that stops casting (a cave, a menu) would
// otherwise hold the sample open and mix a later frame's cascades into it. Two presents of grace because
// the replay can lag the present count, and closing early would truncate the sampled frame.
void vk_shadow_census_frame(void) {
    census_resolve();
    if (!CS.on || !CS.v2_open) return;
    uint64_t frame = __atomic_load_n(&gfx_counters.frames, __ATOMIC_RELAXED);
    if (frame <= CS.v2_frame + 2) return;
    plat_mutex_lock(&CS.lock);
    if (CS.v2_open && frame > CS.v2_frame + 2) v2_close_locked();
    plat_mutex_unlock(&CS.lock);
}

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

// ---- census v2 capture

// Open a sample at this frame: reset the key table and the arena. The buffers are made here, once, so a run
// with the census off (or on but never reaching a sample) allocates nothing.
static void v2_open_locked(uint64_t frame) {
    if (!CS.v2_keys) {
        CS.v2_keys = malloc(sizeof(V2Key) * V2_KEYS);
        CS.v2_table = malloc(sizeof(int32_t) * V2_TABLE);
        CS.v2_arena = malloc(V2_ARENA);
        if (!CS.v2_keys || !CS.v2_table || !CS.v2_arena) {
            CS.v2_dead = 1;
            rt_log("shadow census v2: out of memory, paired-draw sampling off; the counts above still run");
            return;
        }
    }
    memset(CS.v2_table, 0xff, sizeof(int32_t) * V2_TABLE);
    CS.v2_nkeys = CS.v2_overflow = CS.v2_dups = CS.v2_dropped = CS.v2_trunc = 0;
    CS.v2_arena_used = 0;
    memset(CS.v2_draws, 0, sizeof CS.v2_draws);
    CS.v2_frame = frame;
    CS.v2_open = 1;
}

static uint64_t v2_key_hash(const V2Key *k) {
    uint64_t h = 1469598103934665603ull;
    const uint64_t words[] = {k->serial, k->vb, k->vb_size, k->ib, k->ssbo, k->ssbo_size,
                              ((uint64_t)k->count << 32) | k->instances,
                              ((uint64_t)(uint32_t)k->base << 32) | (uint32_t)k->base_inst,
                              ((uint64_t)k->vb_slot << 16) | ((uint64_t)k->ssbo_stage << 8) | k->ssbo_slot};
    for (size_t i = 0; i < sizeof words / sizeof *words; i++)
        for (int b = 0; b < 8; b++) h = (h ^ (words[i] >> (8 * b) & 0xff)) * 1099511628211ull;
    return h;
}

static int v2_key_same(const V2Key *a, const V2Key *b) {
    return a->serial == b->serial && a->vb == b->vb && a->vb_size == b->vb_size && a->ib == b->ib &&
           a->ssbo == b->ssbo && a->ssbo_size == b->ssbo_size && a->count == b->count &&
           a->instances == b->instances && a->base == b->base && a->base_inst == b->base_inst &&
           a->vb_slot == b->vb_slot && a->ssbo_stage == b->ssbo_stage && a->ssbo_slot == b->ssbo_slot;
}

// Capture one shadow draw of the sampled frame. The key is the draw's identity: family, principal vertex
// buffer (first bound slot; the address already carries its offset), index buffer, count, instances, base
// vertex and instance, and the principal storage buffer (first bound vertex slot, else fragment). Two
// objects sharing one mesh and differing only in a uniform block collide under this key: the first draw of
// the key in a cascade wins and later ones count as duplicates in the log, which says how much to trust
// the pairing. Stale bindings in the other vertex/storage slots are left out on purpose: they can differ
// between cascades for the same object and would break the pairing. Runs under CS.lock, so the copies of
// one frame in 600 serialise the chunked replay's shadow draws; the other frames pay nothing.
static void v2_capture_locked(VkExec *ex, int cascade, uint64_t serial, uint32_t count, uint32_t instances,
                              uint64_t ib, int32_t base, int32_t base_inst) {
    CS.v2_draws[cascade]++;
    V2Key probe = {.serial = serial, .ib = ib, .count = count, .instances = instances, .base = base,
                   .base_inst = base_inst, .vb_slot = 255, .ssbo_stage = 255, .ssbo_slot = 255, .fam = -1};
    for (int i = 0; i < 16; i++)
        if (ex->vbuf[i].address) {
            probe.vb = ex->vbuf[i].address, probe.vb_size = ex->vbuf[i].size, probe.vb_slot = (uint8_t)i;
            break;
        }
    static const int stages[2] = {0, 1};   // NVN stages: VS 0, FS 1 (ex->ubo is indexed by NVN stage)
    for (int s = 0; s < 2 && probe.ssbo_stage == 255; s++)
        for (int slot = 0; slot < 16; slot++)
            if (ex->ssbo[stages[s]][slot].addr) {
                probe.ssbo = ex->ssbo[stages[s]][slot].addr;
                probe.ssbo_size = ex->ssbo[stages[s]][slot].size;
                probe.ssbo_stage = (uint8_t)stages[s], probe.ssbo_slot = (uint8_t)slot;
                break;
            }
    uint32_t at = (uint32_t)v2_key_hash(&probe) & (V2_TABLE - 1);
    V2Key *k = NULL;
    while (CS.v2_table[at] >= 0) {
        if (v2_key_same(&CS.v2_keys[CS.v2_table[at]], &probe)) { k = &CS.v2_keys[CS.v2_table[at]]; break; }
        at = (at + 1) & (V2_TABLE - 1);
    }
    if (!k) {
        if (CS.v2_nkeys >= V2_KEYS) { CS.v2_overflow++; return; }
        k = &CS.v2_keys[CS.v2_nkeys];
        *k = probe;
        memset(k->slot, 0, sizeof k->slot);
        CS.v2_table[at] = CS.v2_nkeys++;
    }
    if (k->seen_mask & 1 << cascade) { CS.v2_dups++; return; }
    k->seen_mask |= (uint8_t)(1 << cascade);
    // Copy every bound uniform block that fits: the whole block when it is at most V2_BLOCK_CAP (v1 is
    // 2368 bytes), its head when it is bigger, nothing once the arena budget is spent. Both shortfalls are
    // counted and logged, so a range that never appears is not mistaken for a range that never changes.
    for (int s = 0; s < 2; s++)
        for (int slot = 0; slot < 18; slot++) {
            const p_bind_buf *b = &ex->ubo[stages[s]][slot];
            if (!b->addr || !b->size) continue;
            V2Slot *d = &k->slot[cascade][s * 18 + slot];
            d->addr = b->addr;
            d->size = b->size > UINT32_MAX ? UINT32_MAX : (uint32_t)b->size;
            d->off = UINT32_MAX;
            uint64_t len = b->size < V2_BLOCK_CAP ? b->size : V2_BLOCK_CAP;
            if (b->size > len) CS.v2_trunc++;
            if (b->addr < 0x10000 || b->addr + len < b->addr || CS.v2_arena_used + len > V2_ARENA) {
                CS.v2_dropped++;
                continue;
            }
            d->off = CS.v2_arena_used;
            d->len = (uint32_t)len;
            memcpy(CS.v2_arena + d->off, (const void *)(uintptr_t)b->addr, (size_t)len);
            CS.v2_arena_used += (uint32_t)len;
        }
}

// ---- census v2 analysis and log

static int v2_ranges_ensure(V2SlotAgg *a, uint32_t nranges) {
    if (nranges <= a->nranges) return 1;
    uint16_t *changed = realloc(a->changed, nranges * sizeof *changed);
    uint16_t *seen = realloc(a->seen, nranges * sizeof *seen);
    if (!changed || !seen) {   // keep whichever grew; nranges still says how much of it is valid
        if (changed) a->changed = changed;
        if (seen) a->seen = seen;
        return 0;
    }
    memset(changed + a->nranges, 0, (nranges - a->nranges) * sizeof *changed);
    memset(seen + a->nranges, 0, (nranges - a->nranges) * sizeof *seen);
    a->changed = changed, a->seen = seen, a->nranges = nranges;
    return 1;
}

static void v2_addr_note(V2SlotAgg *a, uint64_t addr) {
    for (int i = 0; i < a->naddrs; i++)
        if (a->addrs[i] == addr) return;
    if (a->naddrs < 8) a->addrs[a->naddrs++] = addr;
    else a->addr_over = 1;
}

// A range verdict needs at least two comparisons: one pair changing proves nothing about the next object.
#define V2_RANGE_CHANGED(a, r) ((a)->seen[r] >= 2 && (a)->changed[r] * 10 > (a)->seen[r] * 9)
#define V2_RANGE_STABLE(a, r) ((a)->seen[r] >= 2 && !(a)->changed[r])

// Merged runs of ranges with the given verdict (0: changes in over 90 % of pairs, 1: never changes), as
// " [0x40+64) [0x90+16)"; " none" when there are none, cut with " ..." when the buffer fills. *runs and
// *bytes get the full count even when the text is cut.
static void v2_format_runs(const V2SlotAgg *a, int stable, char *buf, size_t cap, int *runs, uint32_t *bytes) {
    *runs = 0, *bytes = 0;
    buf[0] = 0;
    size_t used = 0;
    int cut = 0;
    for (uint32_t r = 0; r < a->nranges;) {
        if (!(stable ? V2_RANGE_STABLE(a, r) : V2_RANGE_CHANGED(a, r))) { r++; continue; }
        uint32_t r0 = r;
        while (r < a->nranges && (stable ? V2_RANGE_STABLE(a, r) : V2_RANGE_CHANGED(a, r))) r++;
        (*runs)++;
        *bytes += (r - r0) * 16;
        if (cut) continue;
        int n = snprintf(buf + used, cap - used, " [0x%x+%u)", r0 * 16, (r - r0) * 16);
        if (n < 0 || (size_t)n >= cap - used) {
            snprintf(buf + used, cap - used, " ...");
            cut = 1;
        } else used += (size_t)n;
    }
    if (!*runs) snprintf(buf, cap, " none");
}

typedef struct {
    int fam, slot;
    uint32_t off, len, seen_min, pairs;
} V2Cand;

// Candidate runs of one family and slot: merged ranges changing in over 90 % of at least min_seen pairs.
// seen_min is the fewest comparisons behind any range of the run, what the verdict rests on.
static int v2_candidates_of(const V2FamAgg *f, int fam, int slot, int min_seen, V2Cand *out, int max) {
    const V2SlotAgg *a = &f->slot[slot];
    int n = 0;
    for (uint32_t r = 0; r < a->nranges;) {
        if (!(a->seen[r] >= min_seen && a->changed[r] * 10 > a->seen[r] * 9)) { r++; continue; }
        uint32_t r0 = r, seen_min = a->seen[r];
        while (r < a->nranges && a->seen[r] >= min_seen && a->changed[r] * 10 > a->seen[r] * 9) {
            if (a->seen[r] < seen_min) seen_min = a->seen[r];
            r++;
        }
        if (n < max) out[n++] = (V2Cand){fam, slot, r0 * 16, (r - r0) * 16, seen_min, a->pairs};
    }
    return n;
}

// Better candidate first: a verdict on three or more pairs, then a run that can hold a matrix (48 bytes or
// more) and is closest to 64, then the most pairs behind it.
static int v2_cand_better(const V2Cand *a, const V2Cand *b) {
    int ta = a->seen_min >= 3, tb = b->seen_min >= 3;
    if (ta != tb) return ta > tb;
    int ma = a->len >= 48, mb = b->len >= 48;
    if (ma != mb) return ma > mb;
    uint32_t da = a->len > 64 ? a->len - 64 : 64 - a->len, db = b->len > 64 ? b->len - 64 : 64 - b->len;
    if (da != db) return da < db;
    return a->pairs > b->pairs;
}

// Print one candidate: the run, and 64 bytes of an example key's block in two adjacent cascades as floats
// (a 4x4 matrix reads as rows; an orthographic cascade matrix has near-zero off-diagonals and a scale of
// about 2 over the cascade width). A short run (a cascade index is 4 bytes) is shown inside its aligned
// 64-byte window, with the exact bytes that differ in the example.
static void v2_log_candidate(const V2FamAgg *fams, const V2Cand *cand) {
    const V2FamAgg *f = &fams[cand->fam];
    uint32_t woff = cand->len >= 48 ? cand->off : cand->off & ~63u;
    for (int i = 0; i < CS.v2_nkeys; i++) {
        V2Key *k = &CS.v2_keys[i];
        if (k->serial != f->serial) continue;
        int prev = -1;
        for (int c = 0; c < 4; c++) {
            if (!(k->seen_mask & 1 << c)) continue;
            if (prev >= 0) {
                const V2Slot *a = &k->slot[prev][cand->slot], *b = &k->slot[c][cand->slot];
                uint32_t len = a->len < b->len ? a->len : b->len;
                if (a->off != UINT32_MAX && b->off != UINT32_MAX && len > woff + 16) {
                    uint32_t bytes = len - woff < 64 ? len - woff : 64;
                    rt_log("shadow census v2 candidate: family %llu slot %c%d run [0x%x+%u) seen>=%u pairs %u, "
                           "example cascades %d->%d window [0x%x+%u) addrs 0x%llx 0x%llx",
                           (unsigned long long)f->serial, cand->slot < 18 ? 'v' : 'f', cand->slot % 18,
                           cand->off, cand->len, cand->seen_min, cand->pairs, prev, c, woff, bytes,
                           (unsigned long long)a->addr, (unsigned long long)b->addr);
                    const V2Slot *both[2] = {a, b};
                    int casc[2] = {prev, c};
                    for (int s = 0; s < 2; s++) {
                        char line[512];
                        int used = snprintf(line, sizeof line, "shadow census v2 candidate %c%d cascade %d floats:",
                                            cand->slot < 18 ? 'v' : 'f', cand->slot % 18, casc[s]);
                        for (uint32_t o = 0; o + 4 <= bytes && used > 0 && (size_t)used < sizeof line; o += 4) {
                            float v;
                            memcpy(&v, CS.v2_arena + both[s]->off + woff + o, 4);
                            int n = snprintf(line + used, sizeof line - used, " %.6g", (double)v);
                            if (n < 0 || (size_t)n >= sizeof line - used) break;
                            used += n;
                        }
                        rt_log("%s", line);
                    }
                    char diff[256] = "";
                    size_t used = 0;
                    for (uint32_t o = 0; o < bytes;) {
                        if (CS.v2_arena[a->off + woff + o] == CS.v2_arena[b->off + woff + o]) { o++; continue; }
                        uint32_t o0 = o;
                        while (o < bytes && CS.v2_arena[a->off + woff + o] != CS.v2_arena[b->off + woff + o]) o++;
                        int n = snprintf(diff + used, sizeof diff - used, " [0x%x+%u)", woff + o0, o - o0);
                        if (n < 0 || (size_t)n >= sizeof diff - used) break;
                        used += (size_t)n;
                    }
                    rt_log("shadow census v2 candidate %c%d differing bytes in the example:%s",
                           cand->slot < 18 ? 'v' : 'f', cand->slot % 18, used ? diff : " none");
                    return;
                }
            }
            prev = c;
        }
    }
    rt_log("shadow census v2 candidate: family %llu slot %c%d run [0x%x+%u) seen>=%u pairs %u, no example key "
           "kept both copies", (unsigned long long)f->serial, cand->slot < 18 ? 'v' : 'f', cand->slot % 18,
           cand->off, cand->len, cand->seen_min, cand->pairs);
}

// Close the sampled frame: pair each key's adjacent cascades, diff their blocks, aggregate per family and
// slot, log, and free the aggregates. The arena and keys stay for the next sample. Under CS.lock: this is
// one frame in 600 and the lock only ever gates census work.
static void v2_close_locked(void) {
    CS.v2_open = 0;
    CS.v2_next = CS.v2_frame + V2_PERIOD;
    V2FamAgg *fams = calloc(V2_FAMILIES, sizeof *fams);
    V2SlotAgg *global = calloc(CENSUS_SLOTS, sizeof *global);
    if (!fams || !global) {
        rt_log("shadow census v2: frame %llu, out of memory aggregating %d keys", (unsigned long long)CS.v2_frame,
               CS.v2_nkeys);
        free(fams), free(global);
        return;
    }
    int nfam = 0, fam_overflow = 0, paired = 0;
    uint64_t key_pairs = 0;
    // First pass: families, their keys, and per slot the bound addresses and sizes over every cascade.
    for (int i = 0; i < CS.v2_nkeys; i++) {
        V2Key *k = &CS.v2_keys[i];
        int fi = -1;
        for (int j = 0; j < nfam; j++)
            if (fams[j].serial == k->serial) { fi = j; break; }
        if (fi < 0 && nfam < V2_FAMILIES) fi = nfam++, fams[fi].serial = k->serial;
        k->fam = fi;
        if (fi < 0) { fam_overflow++; continue; }
        V2FamAgg *f = &fams[fi];
        int cascades = __builtin_popcount(k->seen_mask);
        f->keys++;
        if (cascades >= 2) f->paired_keys++, paired++;
        f->key_pairs += (uint32_t)(cascades ? cascades - 1 : 0);
        key_pairs += (uint64_t)(cascades ? cascades - 1 : 0);
        for (int c = 0; c < 4; c++) {
            if (!(k->seen_mask & 1 << c)) continue;
            for (int s = 0; s < CENSUS_SLOTS; s++) {
                const V2Slot *d = &k->slot[c][s];
                if (!d->addr) continue;
                V2SlotAgg *a = &f->slot[s];
                v2_addr_note(a, d->addr);
                if (d->size > a->max_size) a->max_size = d->size;
                if (d->size > V2_BLOCK_CAP) a->trunc = 1;
            }
        }
    }
    // Second pass: diff adjacent cascades of each key, slot by slot, in 16-byte ranges.
    for (int i = 0; i < CS.v2_nkeys; i++) {
        V2Key *k = &CS.v2_keys[i];
        if (k->fam < 0) continue;
        V2FamAgg *f = &fams[k->fam];
        int prev = -1;
        for (int c = 0; c < 4; c++) {
            if (!(k->seen_mask & 1 << c)) continue;
            if (prev >= 0)
                for (int s = 0; s < CENSUS_SLOTS; s++) {
                    const V2Slot *a = &k->slot[prev][s], *b = &k->slot[c][s];
                    if (!a->addr || !b->addr || a->off == UINT32_MAX || b->off == UINT32_MAX) continue;
                    V2SlotAgg *agg = &f->slot[s];
                    agg->pairs++;
                    if (a->size != b->size) agg->size_mismatch++;
                    uint32_t len = a->len < b->len ? a->len : b->len;
                    uint32_t nranges = (len + 15) / 16;
                    if (!v2_ranges_ensure(agg, nranges)) continue;
                    for (uint32_t r = 0; r < nranges; r++) {
                        uint32_t n = len - r * 16 < 16 ? len - r * 16 : 16;
                        agg->seen[r]++;
                        if (memcmp(CS.v2_arena + a->off + r * 16, CS.v2_arena + b->off + r * 16, n))
                            agg->changed[r]++;
                    }
                }
            prev = c;
        }
    }
    // The slot over all families: pairs and ranges summed, and which addresses families share. An address
    // bound by several families is one global block; patching its matrix once would serve them all.
    struct V2Shared { uint64_t addr; int fams; } (*shared)[64] = calloc(CENSUS_SLOTS, sizeof *shared);
    int nshared[CENSUS_SLOTS] = {0}, shared_over[CENSUS_SLOTS] = {0}, slot_fams[CENSUS_SLOTS] = {0};
    if (!shared) {
        rt_log("shadow census v2: frame %llu, out of memory aggregating %d keys", (unsigned long long)CS.v2_frame,
               CS.v2_nkeys);
        for (int j = 0; j < nfam; j++)
            for (int t = 0; t < CENSUS_SLOTS; t++) free(fams[j].slot[t].changed), free(fams[j].slot[t].seen);
        free(fams), free(global);
        return;
    }
    for (int j = 0; j < nfam; j++)
        for (int s = 0; s < CENSUS_SLOTS; s++) {
            V2SlotAgg *a = &fams[j].slot[s], *g = &global[s];
            if (!a->naddrs) continue;
            slot_fams[s]++;
            g->pairs += a->pairs, g->size_mismatch += a->size_mismatch;
            if (a->max_size > g->max_size) g->max_size = a->max_size;
            if (a->trunc) g->trunc = 1;
            for (int t = 0; t < a->naddrs; t++) v2_addr_note(g, a->addrs[t]);
            if (a->addr_over) g->addr_over = 1;
            if (v2_ranges_ensure(g, a->nranges))
                for (uint32_t r = 0; r < a->nranges; r++)
                    g->changed[r] += a->changed[r], g->seen[r] += a->seen[r];
            for (int t = 0; t < a->naddrs; t++) {
                int at = -1;
                for (int u = 0; u < nshared[s]; u++)
                    if (shared[s][u].addr == a->addrs[t]) { at = u; break; }
                if (at < 0 && nshared[s] < 64) at = nshared[s]++, shared[s][at].addr = a->addrs[t];
                if (at >= 0) shared[s][at].fams++;
                else shared_over[s] = 1;
            }
        }
    rt_log("shadow census v2: frame %llu sampled, draws per cascade %llu %llu %llu %llu, %d keys, %d paired "
           "in 2+ cascades, %llu adjacent pairs, %d families%s; duplicates in a cascade %d, keys over the cap "
           "%d, copied %u KiB, blocks dropped %d, blocks over %uB diffed by head %d",
           (unsigned long long)CS.v2_frame, (unsigned long long)CS.v2_draws[0],
           (unsigned long long)CS.v2_draws[1], (unsigned long long)CS.v2_draws[2],
           (unsigned long long)CS.v2_draws[3], CS.v2_nkeys, paired, (unsigned long long)key_pairs, nfam,
           fam_overflow ? " (more not aggregated)" : "", CS.v2_dups, CS.v2_overflow, CS.v2_arena_used / 1024,
           CS.v2_dropped, V2_BLOCK_CAP, CS.v2_trunc);
    // Slot summary over all families: the shared-address answer and the ranges that change for everyone.
    for (int s = 0; s < CENSUS_SLOTS; s++) {
        V2SlotAgg *g = &global[s];
        if (!slot_fams[s]) continue;
        int top = -1;
        for (int u = 0; u < nshared[s]; u++)
            if (top < 0 || shared[s][u].fams > shared[s][top].fams) top = u;
        char runs[512];
        int nruns;
        uint32_t run_bytes;
        v2_format_runs(g, 0, runs, sizeof runs, &nruns, &run_bytes);
        rt_log("shadow census v2 slot %c%d: %uB%s, %d families, %d%s distinct addrs, most shared 0x%llx by %d "
               "families, pairs %u, ranges changing >90%%:%s",
               s < 18 ? 'v' : 'f', s % 18, g->max_size, g->trunc ? " (head diffed)" : "", slot_fams[s],
               nshared[s], shared_over[s] || g->addr_over ? "+" : "",
               top >= 0 ? (unsigned long long)shared[s][top].addr : 0ull,
               top >= 0 ? shared[s][top].fams : 0, g->pairs, g->pairs >= 2 ? runs : " (pairs < 2, no verdict)");
    }
    // Families with the most pairs first; the tail's verdict is in the slot summary above.
    int order[V2_FAMILIES];
    for (int j = 0; j < nfam; j++) order[j] = j;
    for (int j = 1; j < nfam; j++) {   // insertion sort: nfam is a few hundred
        int at = order[j], t = j - 1;
        while (t >= 0 && (fams[order[t]].key_pairs < fams[at].key_pairs ||
                          (fams[order[t]].key_pairs == fams[at].key_pairs &&
                           fams[order[t]].paired_keys < fams[at].paired_keys)))
            order[t + 1] = order[t], t--;
        order[t + 1] = at;
    }
    int shown = nfam < V2_FAMILIES_LOG ? nfam : V2_FAMILIES_LOG;
    for (int j = 0; j < shown; j++) {
        V2FamAgg *f = &fams[order[j]];
        rt_log("shadow census v2 family %llu: %u keys, %u paired, %u adjacent pairs",
               (unsigned long long)f->serial, f->keys, f->paired_keys, f->key_pairs);
        for (int s = 0; s < CENSUS_SLOTS; s++) {
            V2SlotAgg *a = &f->slot[s];
            if (!a->naddrs) continue;
            int is_shared = 0;
            for (int u = 0; u < nshared[s]; u++)
                if (shared[s][u].addr == a->addrs[0] && shared[s][u].fams >= 2) is_shared = 1;
            char runs[512];
            int nruns, stable_runs;
            uint32_t run_bytes, stable_bytes;
            v2_format_runs(a, 0, runs, sizeof runs, &nruns, &run_bytes);
            char stable[64];
            v2_format_runs(a, 1, stable, sizeof stable, &stable_runs, &stable_bytes);
            rt_log("shadow census v2 family %llu slot %c%d: %uB%s addr 0x%llx distinct %d%s shared %s, pairs "
                   "%u%s, changing >90%%:%s, never changing %d runs %uB",
                   (unsigned long long)f->serial, s < 18 ? 'v' : 'f', s % 18, a->max_size,
                   a->trunc ? " (head diffed)" : "", (unsigned long long)a->addrs[0], a->naddrs,
                   a->addr_over ? "+" : "", is_shared ? "yes" : "no", a->pairs,
                   a->size_mismatch ? " (size varies)" : "", a->pairs >= 2 ? runs : " (pairs < 2, no verdict)",
                   stable_runs, stable_bytes);
        }
    }
    if (nfam > shown) rt_log("shadow census v2: %d more families not listed", nfam - shown);
    // Candidate contents: the best runs, distinct slots first so one global block is not printed six times.
    V2Cand cands[1024];
    int ncand = 0;
    for (int min_seen = 2; min_seen >= 1 && !ncand; min_seen--)
        for (int j = 0; j < nfam && ncand < 1024; j++)
            for (int s = 0; s < CENSUS_SLOTS && ncand < 1024; s++)
                ncand += v2_candidates_of(&fams[j], j, s, min_seen, cands + ncand, 1024 - ncand);
    if (!ncand)
        rt_log("shadow census v2: no range changes in over 90%% of pairs; nothing isolates in this sample");
    int picked[V2_CANDIDATES], npicked = 0;
    for (int pass = 0; pass < 2 && npicked < V2_CANDIDATES; pass++)
        for (;;) {
            int best = -1;
            for (int i = 0; i < ncand; i++) {
                int taken = 0;
                for (int t = 0; t < npicked; t++)
                    if (picked[t] == i || (!pass && cands[picked[t]].slot == cands[i].slot)) taken = 1;
                if (!taken && (best < 0 || v2_cand_better(&cands[i], &cands[best]))) best = i;
            }
            if (best < 0 || npicked >= V2_CANDIDATES) break;
            picked[npicked++] = best;
        }
    for (int t = 0; t < npicked; t++) v2_log_candidate(fams, &cands[picked[t]]);
    for (int j = 0; j < nfam; j++)
        for (int s = 0; s < CENSUS_SLOTS; s++) free(fams[j].slot[s].changed), free(fams[j].slot[s].seen);
    for (int s = 0; s < CENSUS_SLOTS; s++) free(global[s].changed), free(global[s].seen);
    free(fams), free(global), free(shared);
}

// ibuf is the draw's index buffer address (0 when not indexed), base its first vertex or base vertex, and
// base_inst its base instance: with count and instances they are the draw identity census v2 pairs on, and
// only the draw ops know them.
void vk_shadow_census_draw(VkExec *ex, uint32_t count, uint32_t instances, uint64_t ibuf, int32_t base,
                           int32_t base_inst) {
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
            static const int stages[2] = {0, 1};   // NVN stages: VS 0, FS 1 (ex->ubo is indexed by NVN stage)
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
    // Census v2: one frame in V2_PERIOD. The frame count is the present count at replay time; a replay
    // that lags the presents by a steady amount still samples one guest frame whole, and only a lag that
    // changes mid-frame could split a sample, which the pair count in the log would show.
    if (!CS.v2_dead) {
        if (CS.v2_open && frame > CS.v2_frame) v2_close_locked();
        if (!CS.v2_open && frame >= CS.v2_next) v2_open_locked(frame);
        if (CS.v2_open && frame == CS.v2_frame)
            v2_capture_locked(ex, cascade, serial, count, instances, ibuf, base, base_inst);
    }
    if (frame > 600 && frame - CS.last_log_frame >= 1800) {
        CS.last_log_frame = frame;
        census_log_locked(frame);
    }
    plat_mutex_unlock(&CS.lock);
}
