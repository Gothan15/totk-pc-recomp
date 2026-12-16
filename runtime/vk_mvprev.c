// Last frame's object and bone blocks, for per-object motion vectors (TOTK_DLAA_OBJMV, on with DLSS or FSR 3.1, and
// with frame generation unless TOTK_FG_OBJECTS=0). The banks kept start as c5, c7 and c14 and grow with the banks the
// per-object listing looks up (vk_exec_draw.c mvobj_draw_ calls vk_mvprev_want with them); c7 and c5 are described here,
// the others follow the same two-copy rule.
// Every scene draw notes its blocks of those banks: which of an object's two copies was last frame's is told apart from
// a neighbour object's copy only by knowing every block bound (noting only the listing's candidates turned a sixth of
// the c7 "nearer" picks into "side" ones and doubled the copies mo_similar refuses). The banks the listing never looks
// up (c9 and c11, which it leaves at this frame's block, and the banks of shaders it does not draw again) are left out:
// probing them for every scene draw bought nothing.
//
// The scene's vertex shaders read an object's place from bank c7 (gsys_shape: one 3x4 matrix at the start of a
// 0x100 block) and a skinned object's bones from c5 (gsys_skeleton: a run of 3x4 matrices), of this frame only. The
// game writes both into two copies that take turns, the second right after the first: an object's block is at addr in
// one frame and at addr +- step in the next, step its size rounded up to 256 bytes (vk_mvsurvey.c measured it: every
// c7 pair 0x100 apart, c5 pairs their rounded size apart, the pair's contents the same object moved a little).
// vk_mvprev_find picks last frame's address, and the bytes come from last frame's uniform snapshot (vk_usnap_prev: the
// scene submission's arena is kept one more frame), which holds what last frame's draws read there:
//   self    the block was bound at the same address last frame too (an object the game did not write again): itself,
//           from this frame's snapshot
//   side    one neighbour was bound in that bank last frame: that one
//   nearer  both were (the copies of adjacent objects interleave): the one with more of its first 16 words equal to
//           this frame's
//   none    neither: a new object, no motion of its own
// Until 2026-11-20 the snapshot copied both neighbours of every such block instead, as the copy this frame does not
// write still holds last frame's when the frame is submitted: a third of the snapshot's bytes. TOTK_MVPREV_CHECK=1
// still copies them and checks that the neighbour picked holds what was snapshotted of that block last frame (intact:
// the same first CHECK bytes), so the two sources agree; a summary goes to the log every SUMMARY frames:
//   mv_prev: c<n>: <blocks> blocks: self a %, side b %, nearer c %, none d %; intact e %; moved: still f %, under
//            one unit g %, more h %
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
#include "vk.h"
#include "vk_exec.h"
#include "vk_dlaa.h"

#define CHECK 128u
#define TABLE (1u << 14)
#define SUMMARY 600

enum { BONES = 2, PLACE = 4, CLOCK = 11, BANKS = 14 };   // NVN binding index: banks c5, c7 and c14; c3..c16

// 16 bytes, so a table of TABLE entries stays in the cache: every scene draw probes it (the bytes of TOTK_MVPREV_CHECK
// live in a table of their own, by entry index, allocated only for the check)
typedef struct {
    uint64_t addr;   // 0: empty
    int index;
    uint32_t have;
} Seen;

typedef struct { uint64_t blocks, self, side, nearer, none, checked, intact, still, small, big; } Stat;

static struct {
    int on;          // 1 knob on and DLAA on this frame
    int knob;        // -1 not read
    Seen *t[2];      // this frame's bound blocks, last frame's
    int addr_slot;   // TOTK_MVOBJ_ADDR_SLOT, read when the tables are made
    uint8_t (*bytes[2])[CHECK];   // TOTK_MVPREV_CHECK: the first CHECK bytes of each entry of t[k], NULL without the check
    int timed;       // TOTK_MVOBJ_TIMES: the summary's times
    uint32_t frames;
    Stat st[BANKS];  // per binding index
    uint64_t last[BANKS];   // the block the last scene draw bound per binding index
    uint32_t mask;          // binding indices kept (vk_mvprev_want): bones, place and clock from the start
    uint64_t ns_draw, ns_frame;   // time in vk_mvprev_draw and vk_mvprev_frame since the last summary
} P = {.knob = -1, .mask = 1u << BONES | 1u << PLACE | 1u << CLOCK};

int vk_mv_addr_slot(void) {
    static int on = -1;
    if (on < 0) on = rt_knob("MVOBJ_ADDR_SLOT", "1") != 0;
    return on;
}

static uint32_t slot_of(uint64_t addr, int index) {
    if (P.addr_slot) return vk_mv_slot(addr) & (TABLE - 1);   // index stays out: find compares it
    uint64_t h = (addr ^ (uint64_t)index * 0x9E3779B97F4A7C15ull) * 0xff51afd7ed558ccdull;
    return (uint32_t)(h >> 40) & (TABLE - 1);
}

// The contexts note into this frame's table without a lock: an entry is claimed by compare-and-swap on its
// address (0 empty, 1 being claimed while its index is written, then the address), and a probe that meets a
// claim being made waits for it. Last frame's table is only read while the scene records (the swap is at the
// present), so its probes never meet a claim.
static Seen *find(Seen *t, uint64_t addr, int index, int add) {
    for (uint32_t i = slot_of(addr, index), k = 0; k < TABLE; i = (i + 1) & (TABLE - 1), k++) {
        uint64_t a;
        while ((a = __atomic_load_n(&t[i].addr, __ATOMIC_ACQUIRE)) == 1) plat_yield();
        if (a == addr && t[i].index == index) return &t[i];
        if (!a) {
            if (!add) return NULL;
            uint64_t empty = 0;
            if (!__atomic_compare_exchange_n(&t[i].addr, &empty, 1, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                i = (i - 1) & (TABLE - 1), k--;   // another context claimed it: probe the slot again
                continue;
            }
            t[i].index = index;
            __atomic_store_n(&t[i].addr, addr, __ATOMIC_RELEASE);
            return &t[i];
        }
    }
    return NULL;
}

// Flag para el caller de cada draw: 1 solo mientras vk_mvprev_frame tiene las tablas en marcha; con 0 ni llama.
volatile int vk_mvprev_draw_on;

int vk_mvprev_on(void) { return P.on > 0; }
int vk_mvprev_checking(void) { return P.on > 0 && P.bytes[0]; }
int vk_mvprev_kept(int index) {
    return P.on > 0 && index >= 0 && index < BANKS && __atomic_load_n(&P.mask, __ATOMIC_RELAXED) >> index & 1;
}

void vk_mvprev_want(uint32_t index_mask) {
    static int fixed = -1;
    if (fixed < 0) fixed = !rt_knob("MVPREV_GROW", "1");   // TOTK_MVPREV_GROW=0: c5, c7 and c14 only (test)
    if (!fixed) __atomic_fetch_or(&P.mask, index_mask & ((1u << BANKS) - 1), __ATOMIC_RELAXED);
}

uint64_t vk_mvprev_step(int stage, int index, uint64_t size) {
    if (P.on <= 0 || !P.bytes[0] || stage != 0 || index < 0 || index >= BANKS ||
        !(__atomic_load_n(&P.mask, __ATOMIC_RELAXED) >> index & 1))
        return 0;
    return (size + 255) & ~(uint64_t)255;
}

// Translation distance between the first matrices of two blocks (rows' fourth floats).
static float moved(const uint8_t *a, const uint8_t *b) {
    const float *x = (const float *)a, *y = (const float *)b;
    float dx = x[3] - y[3], dy = x[7] - y[7], dz = x[11] - y[11];
    return sqrtf(dx * dx + dy * dy + dz * dz);
}

int vk_mvprev_find(int index, uint64_t addr, uint64_t size, uint64_t *prev, int *how) {
    *how = MVPREV_NONE;
    if (P.on <= 0 || !P.t[1]) return 0;
    if (find(P.t[1], addr, index, 0)) {
        *prev = addr, *how = MVPREV_SELF;
        return 1;
    }
    uint64_t step = (size + 255) & ~(uint64_t)255, cand[2];
    int n = 0;
    if (find(P.t[1], addr + step, index, 0)) cand[n++] = addr + step;
    if (addr >= step && find(P.t[1], addr - step, index, 0)) cand[n++] = addr - step;
    if (!n) return 0;
    if (n == 2) {   // the copies of adjacent objects interleave: the one with more words equal to this frame's
        VkDescriptorBufferInfo bi;
        const uint8_t *pa, *pb;
        const uint32_t *c = (const uint32_t *)vk_usnap_bytes(addr, 64);
        if (!c || !vk_usnap_prev(cand[0], 64, 1, &bi, &pa) || !vk_usnap_prev(cand[1], 64, 1, &bi, &pb)) return 0;
        const uint32_t *a = (const uint32_t *)pa, *b = (const uint32_t *)pb;
        int na = 0, nb = 0;
        for (int w = 0; w < 16; w++) na += c[w] == a[w], nb += c[w] == b[w];
        if (nb > na) cand[0] = cand[1];
        *how = MVPREV_NEARER;
    } else {
        *how = MVPREV_SIDE;
    }
    *prev = cand[0];
    return 1;
}

static void mvprev_draw_(VkExec *ex);
void vk_mvprev_draw(VkExec *ex) {
    if (P.on <= 0) return;
    if (!P.timed) return mvprev_draw_(ex);   // the clock reads were 1 % of the render thread
    uint64_t t0 = kern_now_ns();
    mvprev_draw_(ex);
    __atomic_fetch_add(&P.ns_draw, kern_now_ns() - t0, __ATOMIC_RELAXED);
}

static void mvprev_draw_(VkExec *ex) {
    const VkExecTarget *z = &ex->depth;
    if (!z->image || z->width < DLAA_SCENE_MIN_W || z->format != VK_FORMAT_D32_SFLOAT) return;
    vk_usnap_scene();   // this submission's snapshot is next frame's last-frame copy
    int check = P.bytes[0] != NULL;   // TOTK_MVPREV_CHECK=1: the summary's checks (3.6 ms a frame)
    for (uint32_t m = __atomic_load_n(&P.mask, __ATOMIC_RELAXED) & ((1u << BANKS) - 1); m; m &= m - 1) {
        int index = __builtin_ctz(m);
        const p_bind_buf *u = &ex->ubo[0][index];
        // the next draws keep the block: noted already (the note is shared, so a block another context just
        // noted is skipped here too; a race only notes it twice, which the table takes once)
        if (!u->addr || !u->size || u->addr == __atomic_load_n(&P.last[index], __ATOMIC_RELAXED)) continue;
        __atomic_store_n(&P.last[index], u->addr, __ATOMIC_RELAXED);
        Seen *k = find(P.t[0], u->addr, index, 1);
        if (!k || !check) continue;   // else only the address is noted
        int w = index;
        uint32_t want = u->size < CHECK ? (uint32_t)u->size : CHECK;
        uint32_t none = 0;
        if (!__atomic_compare_exchange_n(&k->have, &none, want, 0, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) continue;
        const uint8_t *cur = vk_usnap_bytes(u->addr, want);
        if (!cur) {
            __atomic_store_n(&k->have, 0, __ATOMIC_RELEASE);   // another draw of the block may still note it
            continue;
        }
        memcpy(P.bytes[0][k - P.t[0]], cur, want);
        __atomic_store_n(&k->have, want, __ATOMIC_RELEASE);
        Stat *s = &P.st[w];
        __atomic_fetch_add(&s->blocks, 1, __ATOMIC_RELAXED);
        uint64_t prev;
        int how;
        if (!vk_mvprev_find(index, u->addr, u->size, &prev, &how)) {
            __atomic_fetch_add(&s->none, 1, __ATOMIC_RELAXED);
            continue;
        }
        if (how == MVPREV_SELF) __atomic_fetch_add(&s->self, 1, __ATOMIC_RELAXED);
        else if (how == MVPREV_SIDE) __atomic_fetch_add(&s->side, 1, __ATOMIC_RELAXED);
        else __atomic_fetch_add(&s->nearer, 1, __ATOMIC_RELAXED);
        const Seen *last = find(P.t[1], prev, index, 0);
        const uint8_t *now = vk_usnap_bytes(prev, want);
        if (last && now && __atomic_load_n(&last->have, __ATOMIC_ACQUIRE) >= want && want >= 48) {
            __atomic_fetch_add(&s->checked, 1, __ATOMIC_RELAXED);
            if (!memcmp(now, P.bytes[1][last - P.t[1]], want)) __atomic_fetch_add(&s->intact, 1, __ATOMIC_RELAXED);
            float d = moved(cur, now);
            if (d < 0.01f) __atomic_fetch_add(&s->still, 1, __ATOMIC_RELAXED);
            else if (d < 1.0f) __atomic_fetch_add(&s->small, 1, __ATOMIC_RELAXED);
            else __atomic_fetch_add(&s->big, 1, __ATOMIC_RELAXED);
        }
    }
}

void vk_mvprev_frame(void) {
    // without an upscaler that reads the motion (DLSS with NGX up, or FSR 3.1) and without frame generation's object
    // motion nothing reads last frame's blocks: P.on stays 0, no tables
    if (!vk_objmv_wanted()) return;
    if (P.knob < 0) {
        P.knob = rt_knob("DLAA_OBJMV", "1");
        if (P.knob) {
            P.t[0] = calloc(TABLE, sizeof(Seen)), P.t[1] = calloc(TABLE, sizeof(Seen));
            P.addr_slot = vk_mv_addr_slot();
            if (!P.t[0] || !P.t[1]) P.knob = 0;
            if (P.knob && rt_knob("MVPREV_CHECK", "0")) {
                P.bytes[0] = calloc(TABLE, CHECK), P.bytes[1] = calloc(TABLE, CHECK);
                if (!P.bytes[0] || !P.bytes[1]) free(P.bytes[0]), free(P.bytes[1]), P.bytes[0] = P.bytes[1] = NULL;
            }
            P.timed = rt_knob("MVOBJ_TIMES", "0");
        }
    }
    // the upscaler while it runs, or frame generation while it follows the scene with its objects (it is off with
    // either upscaler)
    int on = P.knob && (vk_upscaler_on() || vk_fg_objects_on());
    if (on != (P.on > 0)) {
        P.on = on ? 1 : -1;
        __atomic_store_n(&vk_mvprev_draw_on, on, __ATOMIC_RELAXED);
        if (P.t[0]) memset(P.t[0], 0, TABLE * sizeof(Seen)), memset(P.t[1], 0, TABLE * sizeof(Seen));
        return;
    }
    if (P.on <= 0) return;
    uint64_t t0 = P.timed ? kern_now_ns() : 0;
    Seen *t = P.t[1];
    P.t[1] = P.t[0], P.t[0] = t;
    uint8_t (*b)[CHECK] = P.bytes[1];
    P.bytes[1] = P.bytes[0], P.bytes[0] = b;
    memset(P.t[0], 0, TABLE * sizeof(Seen));
    memset(P.last, 0, sizeof P.last);
    if (P.timed) P.ns_frame += kern_now_ns() - t0;
    if (++P.frames % SUMMARY) return;
    if (P.timed) rt_log("mv_prev: %.3f ms a frame in the draws, %.3f ms at the present", P.ns_draw / 1e6 / SUMMARY,
           P.ns_frame / 1e6 / SUMMARY);
    P.ns_draw = P.ns_frame = 0;
    for (int w = 0; w < BANKS; w++) {
        Stat *s = &P.st[w];
        if (!s->blocks) continue;
        double b = (double)s->blocks, c = s->checked ? (double)s->checked : 1;
        rt_log("mv_prev: c%d: %llu blocks: self %.1f %%, side %.1f %%, nearer %.1f %%, none %.1f %%; intact %.1f %% of "
               "%llu; moved: still %.1f %%, under one unit %.1f %%, more %.1f %%",
               w + 3, (unsigned long long)s->blocks, 100 * s->self / b, 100 * s->side / b, 100 * s->nearer / b,
               100 * s->none / b, 100 * s->intact / c, (unsigned long long)s->checked, 100 * s->still / c,
               100 * s->small / c, 100 * s->big / c);
    }
    memset(P.st, 0, sizeof P.st);
}
