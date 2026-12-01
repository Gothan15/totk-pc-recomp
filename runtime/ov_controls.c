// The Controls page (pause menu, System, Basic Controls) follows the device in use while the game runs: its picture,
// the picture's shadow and its callout lines change to the controller's (tools/make_romfs_patches.py --prompts live:
// controls.bin in the live folder; the start's choice is runtime/romfs.c device_slot's), or for the keyboard and mouse
// to a keyboard drawn from the bindings in effect.
//
// The game reads the Common layout archive's textures where it loaded the archive, so the first upload of one of the
// textures controls.bin lists gives the archive's address (vk_texture.c upload -> ov_hudtex_upload ->
// ov_controls_upload); it is taken only from readable memory where "SARC", the archive's size and one of the page's
// Pattern animations controls.bin has are. A watcher then writes the set in use over it: the pictures' and the
// shadows' storage (the back end's page write tracking uploads them again) and the Pattern animation, whose keys
// nn::ui2d reads when it animates the page's lines. A write goes only where the animation is still the one written last.
//
// The keyboard's set is made here: the keyboard and mouse picture (luminance and alpha) with the keys the page's buttons
// are bound to ringed, encoded as ASTC 4x4 (the mode of tools/astc_encode.py) and laid out block-linear; the page's
// lines hidden, its labels' icons showing the keys.
//
// Version 3 adds the Special Controls tips (tools/action_guide.py): their Pattern animations for each set, written with
// the rest (the keyboard's without callouts), where the game's copy is still the one written last.
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#include "cfg.h"
#include "fs.h"
#include "host.h"
#include "input.h"
#include "input_map.h"
#include "ov_hudtex.h"

enum { MAX_SLOTS = 32, PIC_W = 580, PIC_H = 340, N_LINES = 10, N_VALUES = 8, MAX_OFFS = 6, MAX_KEY_IDS = 128,
       MAX_GUIDES = 4 };
enum { L_ZL, L_ZR, L_L, L_R, L_LSTICK, L_RSTICK, L_CROSS, L_ABXY, L_MINUS, L_PLUS };   // controls_page.py LINE_ORDER
enum { K_DOWN, K_UP, K_WINDOW, K_SIDE };                                                // controls_page.py KINDS
enum { V_H_W, V_H_Y, V_V_X, V_V_H, V_E_X, V_E_Y, V_E_W, V_E_H };                        // controls_page.py VALUES

typedef struct {
    uint8_t kind;
    float dir, hx, hy, hty;           // the run's direction and start on the page, the Horizon's height there
    uint8_t n[N_VALUES];
    uint32_t off[N_VALUES][MAX_OFFS]; // offsets of each value's keys in the Pattern animation
} Line;

static struct {
    int loaded;                       // 1 loaded, -1 none
    uint32_t archive_size, n_slots, pat_off, pat_size, pic_size, sh_size, n_sets;
    uint32_t slot_off[MAX_SLOTS], slot_kind[MAX_SLOTS];   // kind 0 a texture that tells the archive, 1 a picture, 2 a shadow
    const uint8_t *sets;              // n_sets x (picture, shadow, Pattern): 0 the game's own, then deck, xbox, ps5, steam
    // version 2: the keyboard
    int keyboard;
    uint32_t bw, bh, block_h, n_keys;
    const uint8_t *kbd_la, *kbd_shadow;
    int16_t key[MAX_KEY_IDS][4], mouse[4];   // x0, y0, x1, y1 in texels of the picture
    Line line[N_LINES];
    float box_x, rows[4];             // the face buttons' label box's edge and its rows (A, B, X, Y) on the page
    // version 3: the Special Controls tips
    uint32_t n_guides, guide_off[MAX_GUIDES], guide_size[MAX_GUIDES], guide_set;   // guide_set: bytes of one set
    const uint8_t *guides;            // (n_sets + 1) x the regions: the game's own, the devices', the keyboard's
} cp;

static volatile uint64_t archive;     // the loaded archive's address, 0 until found
static int shown = -1;                // the set written last (or found there): KEYBOARD_SET for the keyboard's
static unsigned shown_cfg;            // cfg_version the keyboard's set was made at
static uint8_t *kbd_pic, *kbd_pat;    // the keyboard's set as last made
static pthread_mutex_t lock = PTHREAD_MUTEX_INITIALIZER;
#define KEYBOARD_SET 99

static const uint8_t *set_at(int s) { return cp.sets + (uint64_t)s * (cp.pic_size + cp.sh_size + cp.pat_size); }
static const uint8_t *set_pat(int s) { return s == KEYBOARD_SET ? kbd_pat : set_at(s) + cp.pic_size + cp.sh_size; }
static const uint8_t *set_guide(int s) {
    return cp.guides + (uint64_t)(s == KEYBOARD_SET ? cp.n_sets : (uint32_t)s) * cp.guide_set;
}

// The tips' animations in the archive are those of set s (each region)
static int guide_is(const uint8_t *b, int s) {
    const uint8_t *g = set_guide(s);
    for (uint32_t i = 0; i < cp.n_guides; g += cp.guide_size[i], i++)
        if (memcmp(b + cp.guide_off[i], g, cp.guide_size[i])) return 0;
    return 1;
}

// On the watcher thread (no file I/O on the threads that upload textures); left at 0 to try again while the overlay is
// not set up yet
static void cp_load(void) {
    const char *dir = romfs_prompts_dir(), *name = romfs_prompts();
    if (!name) return;
    if (!dir || strcmp(name, "romfs-patches-live")) { cp.loaded = -1; return; }
    char path[1100];
    snprintf(path, sizeof path, "%s/controls.bin", dir);
    FILE *f = fopen(path, "rb");
    if (!f) { cp.loaded = -1; return; }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *d = n > 36 ? malloc((size_t)n) : NULL;
    if (!d || fread(d, 1, (size_t)n, f) != (size_t)n) { free(d); fclose(f); cp.loaded = -1; return; }
    fclose(f);
    uint32_t h[8];
    memcpy(h, d + 4, sizeof h);
    uint64_t per = (uint64_t)h[5] + h[6] + h[4], at = 36 + 8ull * h[2] + per * h[7];
    if (memcmp(d, "TKCP", 4) || h[0] < 1 || h[0] > 3 || h[2] > MAX_SLOTS || (uint64_t)n < at) goto bad;
    cp.archive_size = h[1], cp.n_slots = h[2], cp.pat_off = h[3], cp.pat_size = h[4], cp.pic_size = h[5];
    cp.sh_size = h[6], cp.n_sets = h[7];
    for (uint32_t i = 0; i < cp.n_slots; i++) memcpy(&cp.slot_off[i], d + 36 + 8 * i, 4), memcpy(&cp.slot_kind[i], d + 40 + 8 * i, 4);
    cp.sets = d + 36 + 8ull * cp.n_slots;
    if (h[0] >= 2 && (uint64_t)n >= at + 16) {
        uint32_t k[4];
        memcpy(k, d + at, sizeof k);
        cp.bw = k[0], cp.bh = k[1], cp.block_h = k[2], cp.n_keys = k[3];
        uint64_t line_bytes = 17 + N_VALUES * 25;
        uint64_t need = at + 16 + PIC_W * PIC_H * 2ull + cp.sh_size + 8ull * cp.n_keys + 8 + N_LINES * line_bytes + 20;
        if (cp.n_keys <= MAX_KEY_IDS && cp.bw * 4 >= PIC_W && cp.bh * 4 >= PIC_H &&
            (h[0] == 2 ? (uint64_t)n == need : (uint64_t)n >= need)) {
            const uint8_t *p = d + at + 16;
            cp.kbd_la = p, p += PIC_W * PIC_H * 2;
            cp.kbd_shadow = p, p += cp.sh_size;
            memcpy(cp.key, p, 8ull * cp.n_keys), p += 8ull * cp.n_keys;
            memcpy(cp.mouse, p, 8), p += 8;
            for (int i = 0; i < N_LINES; i++) {
                Line *l = &cp.line[i];
                l->kind = p[0];
                memcpy(&l->dir, p + 1, 4), memcpy(&l->hx, p + 5, 4), memcpy(&l->hy, p + 9, 4), memcpy(&l->hty, p + 13, 4);
                p += 17;
                for (int v = 0; v < N_VALUES; v++, p += 25) {
                    l->n[v] = p[0] > MAX_OFFS ? MAX_OFFS : p[0];
                    memcpy(l->off[v], p + 1, 4 * MAX_OFFS);
                }
            }
            memcpy(&cp.box_x, p, 4), memcpy(cp.rows, p + 4, 16);
            cp.keyboard = 1;
            p += 20;
            uint32_t ng;
            if (h[0] >= 3 && (uint64_t)(p - d) + 8 <= (uint64_t)n && !memcmp(p, "TKAG", 4) &&
                (memcpy(&ng, p + 4, 4), ng <= MAX_GUIDES) && (uint64_t)(p - d) + 8 + 8ull * ng <= (uint64_t)n) {
                uint64_t per = 0;
                for (uint32_t i = 0; i < ng; i++) {
                    memcpy(&cp.guide_off[i], p + 8 + 8 * i, 4), memcpy(&cp.guide_size[i], p + 12 + 8 * i, 4);
                    per += cp.guide_size[i];
                    if ((uint64_t)cp.guide_off[i] + cp.guide_size[i] > cp.archive_size) ng = 0;
                }
                const uint8_t *g = p + 8 + 8ull * ng;
                if (ng && (uint64_t)(g - d) + per * (cp.n_sets + 1) == (uint64_t)n)
                    cp.n_guides = ng, cp.guide_set = (uint32_t)per, cp.guides = g;
            }
        }
    }
    cp.loaded = 1;
    return;
bad:
    free(d);
    cp.loaded = -1;
    rt_log("controls: %s is not a controls.bin this build reads", path);
}

void ov_controls_upload(uint64_t addr) {
    if (archive || cp.loaded <= 0) return;   // (controls_watch loads controls.bin)
    pthread_mutex_lock(&lock);
    for (uint32_t i = 0; cp.loaded > 0 && !archive && i < cp.n_slots; i++) {
        if (addr < cp.slot_off[i]) continue;
        uint64_t base = addr - cp.slot_off[i];
        const uint8_t *b = (const uint8_t *)(uintptr_t)base;
        uint32_t size;
        // (most candidates are no archive at all: only memory the guest can read, the whole archive in one region)
        RtMemoryInfo r;
        if ((base & 3) || mem_query(base, &r) || !(r.perm & 1) || base + cp.archive_size > r.base + r.size) continue;
        if (memcmp(b, "SARC", 4)) continue;
        memcpy(&size, b + 8, 4);
        if (size != cp.archive_size) continue;
        for (uint32_t s = 0; s < cp.n_sets && shown < 0; s++)
            if (!memcmp(b + cp.pat_off, set_pat((int)s), cp.pat_size)) shown = (int)s;
        if (shown < 0) continue;   // not a Pattern animation we know: someone else's archive, left alone
        if (cp.n_guides && !guide_is(b, shown)) {
            rt_log("controls: the Special Controls tips are not the ones controls.bin has: left alone");
            cp.n_guides = 0;
        }
        archive = base;
        rt_log("controls: the Common archive at %#llx (the Controls page shows set %d)", (unsigned long long)base, shown);
    }
    pthread_mutex_unlock(&lock);
}

// ---- the keyboard's set
// A painter over the picture's luminance and alpha planes (y down), as tools/controller_art.py Paint paints
static void over(uint8_t *la, int x, int y, float c, float lum) {
    if (x < 0 || y < 0 || x >= PIC_W || y >= PIC_H || c <= 0) return;
    uint8_t *t = la + ((size_t)y * PIC_W + x) * 2;
    float a0 = t[1] / 255.0f, a = c + a0 * (1 - c);
    t[0] = (uint8_t)lroundf((lum * c + t[0] * a0 * (1 - c)) / (a > 1e-6f ? a : 1e-6f));
    t[1] = (uint8_t)lroundf(a * 255);
}

static float clampf(float v, float lo, float hi) { return v < lo ? lo : v > hi ? hi : v; }

// A rounded box's band of width ring (centre, half sizes, corner radius)
static void ring_box(uint8_t *la, float cx, float cy, float hw, float hh, float r, float ring, float lum) {
    for (int y = (int)(cy - hh - ring - 2); y <= (int)(cy + hh + ring + 2); y++)
        for (int x = (int)(cx - hw - ring - 2); x <= (int)(cx + hw + ring + 2); x++) {
            float qx = fabsf(x + 0.5f - cx) - hw + r, qy = fabsf(y + 0.5f - cy) - hh + r;
            float d = hypotf(fmaxf(qx, 0), fmaxf(qy, 0)) + fminf(fmaxf(qx, qy), 0) - r;
            d = fabsf(d + ring / 2) - ring / 2;
            over(la, x, y, clampf(0.5f - d, 0, 1), lum);
        }
}



// ASTC 4x4: one partition, luminance + alpha endpoints, dual plane (alpha its own), 2-bit weights: block mode 0x442
static const int weights4[4] = {0, 21, 43, 64};
static int nearest(int v, int lo, int hi) {
    int best = 0, err = 1 << 30;
    for (int i = 0; i < 4; i++) {
        int e = abs(lo * 64 + (hi - lo) * weights4[i] - v * 64);
        if (e < err) err = e, best = i;
    }
    return best;
}

static void astc_block(const uint8_t lum[16], const uint8_t alpha[16], uint8_t out[16]) {
    int l0 = 255, l1 = 0, a0 = 255, a1 = 0, seen = 0;
    for (int i = 0; i < 16; i++) {
        if (alpha[i]) seen = 1, l0 = lum[i] < l0 ? lum[i] : l0, l1 = lum[i] > l1 ? lum[i] : l1;
        a0 = alpha[i] < a0 ? alpha[i] : a0, a1 = alpha[i] > a1 ? alpha[i] : a1;
    }
    if (!seen) l0 = l1 = 0;
    uint64_t lo = 0x442 | (4ull << 13) | ((uint64_t)l0 << 17) | ((uint64_t)l1 << 25) | ((uint64_t)a0 << 33) |
                  ((uint64_t)a1 << 41) | (3ull << 62);
    uint64_t stream = 0, hi = 0;
    for (int i = 0; i < 16; i++) {
        stream |= (uint64_t)nearest(lum[i], l0, l1) << (4 * i);
        stream |= (uint64_t)nearest(alpha[i], a0, a1) << (4 * i + 2);
    }
    for (int k = 0; k < 64; k++)   // the weights run down from the block's top bit
        if (stream >> k & 1) hi |= 1ull << (63 - k);
    memcpy(out, &lo, 8), memcpy(out + 8, &hi, 8);
}

// Byte offset of (x bytes, y rows) in a block-linear surface (GOBs of 64 bytes x 8 rows), as button_icons.gob_offset
static uint64_t gob_offset(uint64_t x, uint64_t y, uint64_t width_gobs, uint64_t bh) {
    return (y / (8 * bh)) * 512 * bh * width_gobs + (x / 64) * 512 * bh + ((y % (8 * bh)) / 8) * 512 +
           ((x % 64) / 32) * 256 + ((y % 8) / 2) * 64 + ((x % 32) / 16) * 32 + (y % 2) * 16 + (x % 16);
}

static void encode_picture(const uint8_t *la, uint8_t *storage) {
    memset(storage, 0, cp.pic_size);
    uint64_t wg = (cp.bw * 16 + 63) / 64;
    for (uint32_t by = 0; by < cp.bh; by++)
        for (uint32_t bx = 0; bx < cp.bw; bx++) {
            uint8_t lum[16], alpha[16], block[16];
            for (int i = 0; i < 16; i++) {
                int x = bx * 4 + i % 4, y = by * 4 + i / 4;
                x = x < PIC_W ? x : PIC_W - 1, y = y < PIC_H ? y : PIC_H - 1;
                lum[i] = la[((size_t)y * PIC_W + x) * 2], alpha[i] = la[((size_t)y * PIC_W + x) * 2 + 1];
            }
            astc_block(lum, alpha, block);
            uint64_t at = gob_offset(bx * 16ull, by, wg, cp.block_h);
            if (at + 16 <= cp.pic_size) memcpy(storage + at, block, 16);
        }
}

static void setv(uint8_t *pat, const Line *l, int v, float value) {
    for (int k = 0; k < l->n[v]; k++)
        if (l->off[v][k] + 4 <= cp.pat_size) memcpy(pat + l->off[v][k], &value, 4);
}


static int key_drawn(int k) { return k > 0 && (uint32_t)k < cp.n_keys && (cp.key[k][2] > cp.key[k][0]); }

// The key bound to action that the picture has and the page's label shows: the first, or for Y (attack: the left
// mouse button and T by default) the first that is not a mouse button, as the prompts' text shows it (ov_font.c
// bound_key); 0 for none
static int key_of(int action) {
    uint8_t k[INPUT_BINDING_MAX];
    int n = input_map_keys_of(&input_map, action, k, INPUT_BINDING_MAX);
    for (int i = 0; action == B_Y && i < n; i++)
        if ((k[i] < KEY_MOUSE_L || k[i] > KEY_MOUSE_X2) && key_drawn(k[i])) return k[i];
    for (int i = 0; i < n; i++)
        if (key_drawn(k[i])) return k[i];
    return 0;
}


static void mark(uint8_t *la, int k) {
    float cx = (cp.key[k][0] + cp.key[k][2]) / 2.0f, cy = (cp.key[k][1] + cp.key[k][3]) / 2.0f;
    ring_box(la, cx, cy, (cp.key[k][2] - cp.key[k][0]) / 2.0f + 1.5f, (cp.key[k][3] - cp.key[k][1]) / 2.0f + 1.5f, 4, 2.2f,
             235);
}



// The keyboard's page lists the keys in its labels (the prompts' own icons follow the bindings, ov_font.c), so its
// lines are hidden: no run, no rise, the diamonds no size, the dots far above the page. The picture marks the keys
// bound to the page's buttons.
static void hide_lines(uint8_t *pat) {
    for (int i = 0; i < N_LINES; i++) {
        const Line *l = &cp.line[i];
        setv(pat, l, V_H_W, 0), setv(pat, l, V_V_H, 0);
        if (l->kind == K_WINDOW) setv(pat, l, V_E_W, 0), setv(pat, l, V_E_H, 0);
        else setv(pat, l, V_E_Y, 4000);
    }
}

static void make_keyboard(void) {
    uint8_t *la = malloc((size_t)PIC_W * PIC_H * 2);
    if (!la) return;
    if (!kbd_pic) kbd_pic = malloc(cp.pic_size);
    if (!kbd_pat) kbd_pat = malloc(cp.pat_size);
    if (!kbd_pic || !kbd_pat) { free(la); return; }
    memcpy(la, cp.kbd_la, (size_t)PIC_W * PIC_H * 2);
    memcpy(kbd_pat, set_pat(0), cp.pat_size);
    hide_lines(kbd_pat);
    static const int actions[] = {B_A, B_B, B_X, B_Y, B_L, B_R, B_ZL, B_ZR, B_PLUS, B_MINUS, B_LEFT, B_UP, B_RIGHT,
                                  B_DOWN, B_SL_LEFT, B_SL_UP, B_SL_RIGHT, B_SL_DOWN, B_STICK_L, B_STICK_R};
    for (size_t i = 0; i < sizeof actions / sizeof *actions; i++) {
        int k = key_of(actions[i]);
        if (k) mark(la, k);
    }
    encode_picture(la, kbd_pic);
    free(la);
}

// ---- the watcher
// The set for the device in use: Button icons' choice, else the keyboard while it was used last, else the open
// controller's family, else the Steam Deck's own on a Deck; 0 (the game's own) for a Nintendo controller or none
static int wanted(void) {
    const char *v = cfg_get("TOTK_BUTTON_ICONS");
    if (v && !strcmp(v, "steamdeck")) return 1;
    if (v && !strcmp(v, "xbox")) return 2;
    if (v && !strcmp(v, "playstation")) return 3;
    if (v && !strcmp(v, "nintendo")) return 0;
    if ((v && !strcmp(v, "keyboard")) || ((!v || !*v || !strcmp(v, "auto")) && input_kbm_last()))
        return cp.keyboard ? KEYBOARD_SET : 0;
    switch (input_pad_family()) {
    case PAD_FAMILY_DECK: return 1;
    case PAD_FAMILY_XBOX: return 2;
    case PAD_FAMILY_PLAYSTATION: return 3;
    case PAD_FAMILY_STEAM: return cp.n_sets > 4 ? 4 : 1;
    case PAD_FAMILY_NINTENDO: return 0;
    default: return !strcmp(cfg_device_profile(), "deck") ? 1 : 0;
    }
}

static void *controls_watch(void *arg) {
    (void)arg;
    for (;;) {
        struct timespec ts = {0, 50000000};
        nanosleep(&ts, NULL);
        if (!cp.loaded) {
            pthread_mutex_lock(&lock);
            if (!cp.loaded) cp_load();
            pthread_mutex_unlock(&lock);
        }
        if (!archive) continue;
        int want = wanted();
        unsigned ver = cfg_version();
        if (want == shown && (want != KEYBOARD_SET || ver == shown_cfg)) continue;
        if (want != KEYBOARD_SET && (want < 0 || (uint32_t)want >= cp.n_sets)) continue;
        pthread_mutex_lock(&lock);
        uint8_t *b = (uint8_t *)(uintptr_t)archive;
        if (shown < 0 || memcmp(b + cp.pat_off, set_pat(shown), cp.pat_size)) {
            rt_log("controls: the Common archive at %#llx holds something else now: left alone",
                   (unsigned long long)archive);
            archive = 0;
            cp.loaded = -1;
            pthread_mutex_unlock(&lock);
            continue;
        }
        const uint8_t *pic, *sh, *pat;
        if (want == KEYBOARD_SET) {
            make_keyboard();
            shown_cfg = ver;
            pic = kbd_pic, sh = cp.kbd_shadow, pat = kbd_pat;
        } else {
            pic = set_at(want), sh = pic + cp.pic_size, pat = sh + cp.sh_size;
        }
        if (pic && pat) {
            for (uint32_t i = 0; i < cp.n_slots; i++) {
                if (cp.slot_kind[i] == 1) memcpy(b + cp.slot_off[i], pic, cp.pic_size);
                if (cp.slot_kind[i] == 2) memcpy(b + cp.slot_off[i], sh, cp.sh_size);
            }
            memcpy(b + cp.pat_off, pat, cp.pat_size);
            if (cp.n_guides && guide_is(b, shown)) {
                const uint8_t *g = set_guide(want);
                for (uint32_t i = 0; i < cp.n_guides; g += cp.guide_size[i], i++)
                    memcpy(b + cp.guide_off[i], g, cp.guide_size[i]);
            }
            if (want == KEYBOARD_SET && want != shown) rt_log("controls: the Controls page shows the keyboard");
            else if (want != shown) rt_log("controls: the Controls page shows set %d", want);
            shown = want;
        }
        pthread_mutex_unlock(&lock);
    }
    return NULL;
}

__attribute__((constructor)) static void controls_start(void) {
    pthread_t t;
    if (!pthread_create(&t, NULL, controls_watch, NULL)) pthread_detach(t);
}
