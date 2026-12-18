// Hierba lejana host: mechones cruzados con la textura original GrassCrossAlb; pinchos retirados.
// Solo con grass_far_ring encendido lee TerrainArc/MainField y los modelos de hierba de la
// instalacion del usuario via RomFS; apagado no crea nada ni lee tiles ni modelos. Genera
// instancias 120-200 m desde altura/material/grass.extm y decodifica la geometria FMSH de
// GrassCross/GrassCover/TurfCross (grass_fmsh.c) para loguear bounds y primeros vertices.
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
#include "cfg.h"
#include "fs.h"
#include "host.h"
#include "vk.h"
#include "vk_grass_ring.h"
#include "grass_fmsh.h"
#include "grass_txtg.h"
#include "grass_ring_spv.h"
#include "vk_rec.h"
#define RING_IN 120.0f
#define RING_OUT 200.0f
#define TILE_LADO 125.0f
#define MAX_TILES 25
#define MAX_INST 20000
typedef struct { char nombre[11]; float cx, cz; uint32_t indice; int tiene[4];
    float *altura; uint8_t *mate; uint8_t *grass; float *agua; } Tile;
typedef struct { float x, y, z, a, r, g, b, pad; } Inst;
static struct { int ok; PFN_vkCmdPushDescriptorSetKHR push; VkSampler sampler;
    VkDescriptorSetLayout dsl; VkPipelineLayout layout; VkPipeline pipe;
    VkBuffer buf[2], texbuf; VmaAllocation mem[2], texmem; void *mapped[2];
    int flip, dirty; uint64_t draws; uint32_t tex_w, tex_h; } G = {.ok = -1};
static Tile tiles[MAX_TILES]; static int n_tiles;
static Inst inst[MAX_INST]; static int n_inst;
static float cache_x = 1e9f, cache_z = 1e9f; static int lector_fallo;
int vk_grass_ring_wanted(void) { static int w = -1; if (w < 0) w = cfg_int("TOTK_GRASS_FAR_RING") ? 1 : 0; return w; }
static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static float rdf(const uint8_t *p) { float v; memcpy(&v, p, 4); return v; }
static uint8_t *leer_romfs(const char *rel, size_t *out_n) {
    char path[256]; snprintf(path, sizeof path, "content:/%s", rel);
    uint64_t h = 0, got = 0; int64_t size = 0;
    if (romfs_open(&h, path, FS_OPEN_READ) || romfs_size(&size, h) || size <= 0 || size > (64 << 20)) {
        if (h) romfs_close(h); return NULL; }
    uint8_t *buf = malloc((size_t)size);
    if (!buf || romfs_read(&got, h, 0, buf, (uint64_t)size) || got != (uint64_t)size) {
        free(buf); romfs_close(h); return NULL; }
    romfs_close(h); *out_n = (size_t)size; return buf;
}
static uint8_t *descomprimir(const uint8_t *z, size_t n, size_t *out_n) {
    unsigned long long raw = ZSTD_getFrameContentSize(z, n);
    if (raw == ZSTD_CONTENTSIZE_UNKNOWN || raw == ZSTD_CONTENTSIZE_ERROR || raw > (64u << 20)) return NULL;
    uint8_t *d = malloc(raw ? (size_t)raw : 1);
    size_t got = d ? ZSTD_decompress(d, (size_t)raw, z, n) : 0;
    if (!d || ZSTD_isError(got) || got != raw) { free(d); return NULL; }
    *out_n = (size_t)raw; return d;
}
static const uint8_t *sarc_miembro(const uint8_t *s, size_t n, const char *nombre, size_t *out_n) {
    if (n < 0x20 || memcmp(s, "SARC", 4) || memcmp(s + 0x14, "SFAT", 4)) return NULL;
    uint32_t data_off = rd32(s + 12); uint16_t nodos; memcpy(&nodos, s + 0x1A, 2);
    size_t sfnt = 0x20 + (size_t)nodos * 16;
    if (sfnt + 8 > n || memcmp(s + sfnt, "SFNT", 4)) return NULL;
    const char *nombres = (const char *)s + sfnt + 8;
    for (int i = 0; i < nodos; i++) {
        const uint8_t *nd = s + 0x20 + (size_t)i * 16;
        uint32_t attr = rd32(nd + 4), begin = rd32(nd + 8), end = rd32(nd + 12);
        if (!strcmp(nombres + (attr & 0xFFFFFFu) * 4, nombre) && data_off + end <= n && end >= begin) {
            *out_n = end - begin; return s + data_off + begin; }
    }
    return NULL;
}
static void liberar_tiles(void) {
    for (int i = 0; i < n_tiles; i++) { free(tiles[i].altura); free(tiles[i].mate); free(tiles[i].grass); free(tiles[i].agua); }
    memset(tiles, 0, sizeof tiles); n_tiles = 0; n_inst = 0;
}
static const uint8_t *bundle_miembro(Tile *t, const char *ext, size_t *out_n, uint8_t **keep) {
    char rel[256], miembro[64];
    snprintf(rel, sizeof rel, "TerrainArc/MainField/7%08X.%s.ta.zs", t->indice & ~3u, ext);
    snprintf(miembro, sizeof miembro, "%s.%s", t->nombre, ext);
    size_t zn = 0, rn = 0; uint8_t *z = leer_romfs(rel, &zn);
    uint8_t *raw = z ? descomprimir(z, zn, &rn) : NULL; free(z);
    if (!raw) return NULL;
    const uint8_t *m = sarc_miembro(raw, rn, miembro, out_n);
    if (!m) { free(raw); return NULL; }
    *keep = raw; return m;
}
static void decodificar(Tile *t) {
    size_t n = 0; uint8_t *keep = NULL; const uint8_t *m;
    if (t->tiene[0] && (m = bundle_miembro(t, "hght", &n, &keep)) && n >= 135200) {
        t->altura = malloc(260 * 260 * sizeof(float));
        if (t->altura) for (int y = 0; y < 260; y++) { int hi = 0; float cum = 0;
            for (int x = 0; x < 260; x++) { int b = m[67600 + y * 260 + x];
                hi = x ? hi + (int8_t)b : b; int lo = m[y * 260 + x];
                int raw = (int)lrintf((float)((hi << 8) | (lo & 0xFF)) + cum);
                raw = raw < 0 ? 0 : raw > 65535 ? 65535 : raw;
                t->altura[y * 260 + x] = raw / 65535.0f * 800.0f;
                cum += ((lo >> 4) & 15) - 7.5f; } }
        free(keep); keep = NULL; }
    if (t->tiene[1] && (m = bundle_miembro(t, "mate", &n, &keep)) && n >= 270400) {
        t->mate = malloc(3 * 260 * 260);
        if (t->mate) for (int p = 0; p < 3; p++) for (int y = 0; y < 260; y++) { int v = 0;
            for (int x = 0; x < 260; x++) { int b = m[p * 67600 + y * 260 + x];
                v = x ? (v + (int8_t)b) & 0xFF : b; t->mate[p * 67600 + y * 260 + x] = (uint8_t)v; } }
        free(keep); keep = NULL; }
    if (t->tiene[2] && (m = bundle_miembro(t, "grass.extm", &n, &keep)) && n >= 18496) {
        t->grass = malloc(18496); if (t->grass) memcpy(t->grass, m, 18496); free(keep); keep = NULL; }
    if (t->tiene[3] && (m = bundle_miembro(t, "water.extm", &n, &keep)) && n >= 36992) {
        t->agua = malloc(68 * 68 * sizeof(float));
        if (t->agua) for (int i = 0; i < 68 * 68; i++) { uint16_t raw; memcpy(&raw, m + i * 8, 2);
            t->agua[i] = raw > 1 ? raw / 65535.0f * 800.0f : -1e9f; }
        free(keep); }
}
static int sin_vege(int id) {
    static const uint8_t no[] = {1,2,4,9,10,12,15,16,17,18,19,20,21,22,23,25,26,27,29,30,31,33,34,35,36,44,48,49,50,51,55,57,60,61,63,64,65,66,68,70,72,74,75,76,84,86,87,88,89,90,92,93,94,95,96,97,98,102,103,105,107,109,112,113,114,115,116,117,118,119,120,121,122,123,124,125};
    for (size_t i = 0; i < sizeof no; i++) if (no[i] == id) return 1;
    return id < 0 || id > 125;
}
static Tile *tile_en(float x, float z) {
    for (int i = 0; i < n_tiles; i++)
        if (fabsf(x - tiles[i].cx) <= TILE_LADO / 2 && fabsf(z - tiles[i].cz) <= TILE_LADO / 2) return &tiles[i];
    return NULL;
}
static void generar(float camx, float camz) {
    n_inst = 0;
    for (float dz = -RING_OUT; dz <= RING_OUT && n_inst < MAX_INST; dz += 2.0f)
        for (float dx = -RING_OUT; dx <= RING_OUT && n_inst < MAX_INST; dx += 2.0f) {
            float d = sqrtf(dx * dx + dz * dz); if (d < RING_IN || d > RING_OUT) continue;
            float x = camx + dx, z = camz + dz; Tile *t = tile_en(x, z);
            if (!t || !t->altura || !t->grass) continue;
            int gc = (int)(2 + (x - (t->cx - TILE_LADO / 2)) / TILE_LADO * 64);
            int gr = (int)(2 + (z - (t->cz - TILE_LADO / 2)) / TILE_LADO * 64);
            if (gc < 0 || gc > 67 || gr < 0 || gr > 67) continue;
            const uint8_t *rgba = t->grass + (gr * 68 + gc) * 4; if (rgba[3] < 16) continue;
            int hc = (int)(2 + (x - (t->cx - TILE_LADO / 2)) / TILE_LADO * 256);
            int hr = (int)(2 + (z - (t->cz - TILE_LADO / 2)) / TILE_LADO * 256);
            if (hc < 0 || hc > 259 || hr < 0 || hr > 259) continue;
            float y = t->altura[hr * 260 + hc];
            if (t->agua && y < t->agua[gr * 68 + gc]) continue;
            if (t->mate && sin_vege(t->mate[hr * 260 + hc]) && sin_vege(t->mate[67600 + hr * 260 + hc])) continue;
            uint32_t hh = (uint32_t)(x * 8) * 2654435761u ^ (uint32_t)(z * 8) * 40503u;
            float jx = ((hh & 1023) / 1023.0f - 0.5f) * 1.6f;
            float jz = (((hh >> 10) & 1023) / 1023.0f - 0.5f) * 1.6f;
            Inst *in = &inst[n_inst++]; in->x = x + jx; in->y = y; in->z = z + jz; in->a = rgba[3] / 255.0f;
            in->r = rgba[0] / 255.0f; in->g = rgba[1] / 255.0f; in->b = rgba[2] / 255.0f; in->pad = 0;
        }
}
static void cargar(float camx, float camz) {
    liberar_tiles(); size_t n = 0;
    uint8_t *tscb = leer_romfs("TerrainArc/MainField.tscb", &n);
    if (!tscb || n < 1024 || memcmp(tscb, "TSCB", 4)) {
        if (!lector_fallo) rt_log("grass_far_ring phase2: MainField.tscb no legible via content:/ (%zu bytes); sin anillo", n);
        lector_fallo = 1; free(tscb); return; }
    uint32_t n_mat = rd32(tscb + 0x34), n_tile = rd32(tscb + 0x38), nombres = rd32(tscb + 0x0C) + 256;
    size_t tile_ptr = 916 + 4u * n_mat + 64u * n_mat;
    for (uint32_t i = 0; i < n_tile && n_tiles < MAX_TILES; i++) {
        if (tile_ptr + 4u * i + 4 > n) break;
        size_t off = tile_ptr + rd32(tscb + tile_ptr + 4u * i) + 4u * i;
        if (off + 104 > n) continue;
        float cx = rdf(tscb + off) * 500.0f, cz = rdf(tscb + off + 4) * 500.0f;
        float lado = rdf(tscb + off + 8) * 500.0f; if (lado != TILE_LADO) continue;
        float dx = fmaxf(fabsf(camx - cx) - lado / 2, 0), dz = fmaxf(fabsf(camz - cz) - lado / 2, 0);
        float dmin = sqrtf(dx * dx + dz * dz);
        float dmax = sqrtf(powf(fabsf(camx - cx) + lado / 2, 2) + powf(fabsf(camz - cz) + lado / 2, 2));
        if (dmin > RING_OUT || dmax < RING_IN) continue;
        Tile *t = &tiles[n_tiles]; memset(t, 0, sizeof *t); t->cx = cx; t->cz = cz;
        if (nombres + 12u * i + 10 <= n) memcpy(t->nombre, tscb + nombres + 12u * i, 10);
        t->indice = (uint32_t)strtoul(t->nombre + 2, NULL, 16);
        uint32_t n_res = rd32(tscb + off + 32); size_t res = off + 104 + 4u * n_res;
        for (uint32_t r = 0; r < n_res && res + 64u * r + 4 <= n; r++) {
            uint32_t clave = rd32(tscb + res + 64u * r);
            if (clave == 0) t->tiene[0] = 1; else if (clave == 8192) t->tiene[1] = 1;
            else if (clave == 16384) t->tiene[2] = 1; else if (clave == 16640) t->tiene[3] = 1; }
        decodificar(t); n_tiles++;
    }
    free(tscb); generar(camx, camz); cache_x = camx; cache_z = camz; G.dirty = 1;
    rt_log("grass_far_ring phase5: tiles %d instancias %d anillo %.0f-%.0fm cam %.1f,%.1f; mechones textura original",
           n_tiles, n_inst, RING_IN, RING_OUT, camx, camz);
    for (int i = 0; i < n_tiles && i < 4; i++)
        rt_log("grass_far_ring tile %s centro %.1f,%.1f hght %d mate %d grass %d water %d",
               tiles[i].nombre, tiles[i].cx, tiles[i].cz,
               tiles[i].altura != NULL, tiles[i].mate != NULL, tiles[i].grass != NULL, tiles[i].agua != NULL);
}

// Sonda de modelos originales (sin dibujar). Contenedor MCPK: cabecera de
// 12 bytes + frame zstd sin magic; al descomprimir sale el BFRES y tras el
// frame va la seccion FMSH con la geometria codificada (codec tipo 2).
// La decodifica grass_fmsh.c, port acotado de McSharp (Bladesaw Studios,
// MIT, con atribucion en ese archivo y en docs/grass-model-probe.md).
// Sin codigo del decodificador C++ GPL ni malla sustituta inventada.
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static const char *nombre_bfres(const uint8_t *b, size_t n, uint64_t off) {
    // Cadenas BFRES: u16 longitud + texto + NUL.
    if (off + 2 > n) return "?";
    uint16_t len; memcpy(&len, b + off, 2);
    if (!len || len > 64 || off + 2 + len > n) return "?";
    return (const char *)b + off + 2;
}
static float half_a_float(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1f, frac = h & 0x3ff;
    uint32_t bits;
    if (!exp && frac) { int e = 113; while (!(frac & 0x400)) { frac <<= 1; e--; }
        bits = sign | ((uint32_t)e << 23) | ((frac & 0x3ff) << 13); }
    else if (!exp) bits = sign;
    else if (exp == 31) bits = sign | 0x7f800000u | (frac << 13);
    else bits = sign | ((exp + 112) << 23) | (frac << 13);
    float f; memcpy(&f, &bits, 4); return f;
}
static void sonda_modelo(const char *rel) {
    size_t n = 0; uint8_t *b = leer_romfs(rel, &n);
    if (!b || n < 13 || memcmp(b, "MCPK", 4)) {
        rt_log("grass_far_ring model probe: %s no legible/MCPK (%zu bytes); sin dibujo", rel, n);
        free(b); return; }
    uint32_t flags = rd32(b + 8);
    size_t desc = (size_t)(flags >> 5) << (flags & 0xF);
    // Frame zstd sin magic: se antepone el magic estandar y se descomprime.
    uint8_t *frame = malloc(n - 12 + 4), *bf = malloc(desc ? desc : 1);
    size_t got = 0, frame_usado = 0;
    if (frame && bf) {
        memcpy(frame, "\x28\xb5\x2f\xfd", 4); memcpy(frame + 4, b + 12, n - 12);
        // El frame no declara tamano: descompresion en streaming.
        ZSTD_DCtx *dc = ZSTD_createDCtx();
        ZSTD_inBuffer in = {frame, n - 12 + 4, 0};
        ZSTD_outBuffer out = {bf, desc, 0};
        size_t r = 1;
        while (dc && in.pos < in.size && out.pos < out.size) {
            r = ZSTD_decompressStream(dc, &out, &in);
            if (ZSTD_isError(r) || r == 0) break;
        }
        if (dc && out.pos && (r == 0 || !ZSTD_isError(r))) { got = out.pos; frame_usado = in.pos - 4; }
        ZSTD_freeDCtx(dc);
    }
    free(frame);
    if (!got || got < 0x100 || memcmp(bf, "FRES", 4)) {
        rt_log("grass_far_ring model probe: %s MCPK v%u.%u.%u desc %zu; BFRES no descomprimido; sin dibujo",
               rel, (unsigned)(b[6] | b[7] << 8), b[5], b[4], desc);
        free(b); free(bf); return; }
    uint64_t fmdl = rd64(bf + 0x28), fvtx = 0, fshp = 0;
    if (fmdl + 0x70 <= got) { fvtx = rd64(bf + fmdl + 0x20); fshp = rd64(bf + fmdl + 0x28); }
    if (!fvtx || fvtx + 0x58 > got || memcmp(bf + fvtx, "FVTX", 4)) {
        rt_log("grass_far_ring model probe: %s BFRES %zu/%zu sin FVTX legible; sin dibujo", rel, got, desc);
        free(b); free(bf); return; }
    int n_attr = bf[fvtx + 0x4C], n_buf = bf[fvtx + 0x4D];
    uint32_t verts = rd32(bf + fvtx + 0x50), datos = rd32(bf + fvtx + 0x48);
    uint64_t at = rd64(bf + fvtx + 8), strides = rd64(bf + fvtx + 0x38);
    char attrs[128] = ""; size_t usado = 0;
    int attr_off[4] = {0, 0, 0, 0};
    for (int i = 0; i < n_attr && at + (uint64_t)i * 16 + 16 <= got; i++) {
        const uint8_t *a = bf + at + (size_t)i * 16;
        uint16_t off; memcpy(&off, a + 12, 2);
        if (i < 4) attr_off[i] = off;
        usado += (size_t)snprintf(attrs + usado, sizeof attrs - usado, "%s%s fmt %04x off %u buf %u",
                                  i ? ", " : "", nombre_bfres(bf, got, rd64(a)),
                                  rd32(a + 8), off, a[14]);
        if (usado >= sizeof attrs) break;
    }
    uint32_t stride = (strides + 4 <= got) ? rd32(bf + strides) : 0;
    uint32_t indices = 0, prim = 0, ifmt = 0;
    const char *shape = "?";
    if (fshp && fshp + 0x20 <= got && !memcmp(bf + fshp, "FSHP", 4)) {
        shape = nombre_bfres(bf, got, rd64(bf + fshp + 8));
        uint64_t mesh = rd64(bf + fshp + 0x18);
        if (mesh + 0x34 <= got) {
            prim = rd32(bf + mesh + 0x24); ifmt = rd32(bf + mesh + 0x28);
            indices = rd32(bf + mesh + 0x2C);
        }
    }
    // FMSH: tras el frame zstd, alineada a 4. Se decodifica y se loguean
    // bounds y primeros vertices/normales (half floats, _p0/_n0).
    size_t fmsh = (12 + frame_usado + 3) & ~(size_t)3;
    uint8_t *idx = NULL, *vtx = NULL; uint32_t idx_n = 0, vtx_n = 0;
    char err[96] = "";
    int dec = fmsh < n && grass_fmsh_decode(b + fmsh, n - fmsh, &idx, &idx_n, &vtx, &vtx_n, err, sizeof err);
    if (!dec) {
        rt_log("grass_far_ring model probe: %s MCPK v%u.%u.%u BFRES %zu/%zu shape %s verts %u indices %u prim %u ifmt %u buffers %d stride %u datos %u attrs [%s] FMSH %zu bytes no decodifica: %s; sin dibujo",
               rel, (unsigned)(b[6] | b[7] << 8), b[5], b[4], got, desc, shape,
               verts, indices, prim, ifmt, n_buf, stride, datos, attrs,
               fmsh < n ? n - fmsh : 0, err[0] ? err : "offset FMSH fuera de rango");
        free(b); free(bf); return;
    }
    float mn[3] = {1e30f, 1e30f, 1e30f}, mx[3] = {-1e30f, -1e30f, -1e30f};
    float primero[3] = {0, 0, 0}, normal[3] = {0, 0, 0};
    if (stride >= 6) for (uint32_t i = 0; i < verts; i++) {
        const uint8_t *v = vtx + (size_t)i * stride + attr_off[0];
        if (v + 6 > vtx + vtx_n) break;
        for (int k = 0; k < 3; k++) {
            uint16_t h; memcpy(&h, v + k * 2, 2);
            float f = half_a_float(h);
            if (!i) primero[k] = f;
            if (f < mn[k]) mn[k] = f;
            if (f > mx[k]) mx[k] = f;
        }
        if (!i && n_attr > 1) {
            const uint8_t *nv = vtx + attr_off[1];
            if (nv + 6 <= vtx + vtx_n) for (int k = 0; k < 3; k++) {
                uint16_t h; memcpy(&h, nv + k * 2, 2);
                normal[k] = half_a_float(h);
            }
        }
    }
    uint16_t idx0[3] = {0, 0, 0};
    if (idx_n >= 6) memcpy(idx0, idx, 6);
    rt_log("grass_far_ring model probe: %s MCPK v%u.%u.%u BFRES %zu/%zu shape %s verts %u indices %u prim %u ifmt %u buffers %d stride %u datos %u attrs [%s] FMSH decodificado idx %u vtx %u bounds %.2f,%.2f,%.2f..%.2f,%.2f,%.2f v0 %.2f,%.2f,%.2f n0 %.2f,%.2f,%.2f idx0 %u,%u,%u; sin dibujo",
           rel, (unsigned)(b[6] | b[7] << 8), b[5], b[4], got, desc, shape,
           verts, indices, prim, ifmt, n_buf, stride, datos, attrs, idx_n, vtx_n,
           mn[0], mn[1], mn[2], mx[0], mx[1], mx[2],
           primero[0], primero[1], primero[2], normal[0], normal[1], normal[2],
           idx0[0], idx0[1], idx0[2]);
    free(idx); free(vtx);
    free(b); free(bf);
}
static void sonda_modelos(void) {
    static int hecho; if (hecho) return; hecho = 1;
    static const char *modelos[] = {"Model/Grass.GrassCross.bfres.mc",
        "Model/Grass.GrassCover.bfres.mc", "Model/Grass.TurfCross.bfres.mc"};
    for (size_t i = 0; i < sizeof modelos / sizeof *modelos; i++) sonda_modelo(modelos[i]);
    static const char *tex[] = {"TexToGo/GrassCrossAlb.txtg", "TexToGo/GrassCoverAlb.txtg",
        "TexToGo/GrassBladeAlb.txtg", "TexToGo/Grass01.txtg"};
    for (size_t i = 0; i < sizeof tex / sizeof *tex; i++) {
        size_t n = 0; uint8_t *b = leer_romfs(tex[i], &n);
        GrassTxtg t; char err[96] = "";
        if (grass_txtg_parse(b, n, &t, err, sizeof err))
            rt_log("grass_far_ring texture probe: %s %zu bytes TXTG no parsea: %s; sin dibujo", tex[i], n, err);
        else
            rt_log("grass_far_ring texture probe: %s %ux%u capas %u mips %u fmt 0x%x %s mip0 %zu bytes capas_iguales %d alfa_media %.1f alfa_cero %.3f; sin dibujo",
                   tex[i], t.ancho, t.alto, t.capas, t.mips, t.formato, t.nombre, t.mip0_desc,
                   t.capas_iguales, t.alfa_media, t.alfa_cero);
        free(b);
    }
}
void vk_grass_ring_probe(const VkExecJob *j) {
    if (!vk_grass_ring_wanted() || !j) return;
    sonda_modelos();
    static uint64_t runs; runs++;
    if (runs != 1 && runs % 600 != 0) return;
    const float *v = j->cam_view; float cam[3] = {0, 0, 0}; int have_cam = 0;
    for (int i = 0; i < 12; i++) if (v[i] != 0.0f && isfinite(v[i])) have_cam = 1;
    if (have_cam) for (int k = 0; k < 3; k++) cam[k] = -(v[k] * v[3] + v[4 + k] * v[7] + v[8 + k] * v[11]);
    rt_log("grass_far_ring probe: run %llu scene %ux%u depth %ux%u znear %.3f zfar %.1f fx_fade %.2f enclosure %s camera %s%.1f,%.1f,%.1f ring 120-200m phase5 original texture draw",
           (unsigned long long)runs, j->scene.width, j->scene.height, j->depth.width, j->depth.height,
           j->znear, j->pc[2], j->fx_fade, j->encl.use_seq ? "yes" : "no",
           have_cam ? "" : "unknown ", cam[0], cam[1], cam[2]);
    if (have_cam && j->fx_fade >= 0.5f && (fabsf(cam[0] - cache_x) > 31.0f || fabsf(cam[2] - cache_z) > 31.0f))
        cargar(cam[0], cam[2]);
}


// Dibujo de mechones con la textura original: GrassCrossAlb decodificada a RGBA8 en
// CPU (grass_txtg_bc3_rgba) y subida una vez a un buffer; el compute rasteriza dos
// planos cruzados por instancia con alpha test de esa silueta. Sin textura legible no
// se dibuja nada: ningun sustituto.
static int dibujo_init(void) {
    if (G.ok >= 0) return G.ok;
    G.ok = 0;
    const VkCtx *c = vk_ctx(); if (!c) return 0;
    size_t tn = 0; uint8_t *tb = leer_romfs("TexToGo/GrassCrossAlb.txtg", &tn);
    GrassTxtg t; char err[96] = "";
    uint8_t *rgba = tb ? grass_txtg_bc3_rgba(tb, tn, &t, err, sizeof err) : NULL;
    free(tb);
    if (!rgba) {
        rt_log("grass_far_ring phase5: textura original no decodifica (%s); sin dibujo",
               err[0] ? err : "no legible via content:/");
        return 0;
    }
    G.tex_w = t.ancho; G.tex_h = t.alto;
    G.push = (PFN_vkCmdPushDescriptorSetKHR)vkGetDeviceProcAddr(c->device, "vkCmdPushDescriptorSetKHR");
    VkDescriptorSetLayoutBinding b[4] = {
        {.binding = 0, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 1, .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 2, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT},
        {.binding = 3, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT}};
    VkDescriptorSetLayoutCreateInfo dci = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
        .flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR, .bindingCount = 4, .pBindings = b};
    VkPushConstantRange pr = {VK_SHADER_STAGE_COMPUTE_BIT, 0, 96};
    VkPipelineLayoutCreateInfo li = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, .setLayoutCount = 1,
        .pSetLayouts = &G.dsl, .pushConstantRangeCount = 1, .pPushConstantRanges = &pr};
    VkSamplerCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO, .magFilter = VK_FILTER_NEAREST,
        .minFilter = VK_FILTER_NEAREST, .addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE,
        .addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE, .addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE};
    VkShaderModuleCreateInfo mi = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = sizeof grass_ring_spv, .pCode = grass_ring_spv};
    VkShaderModule m = VK_NULL_HANDLE;
    if (!G.push || vkCreateDescriptorSetLayout(c->device, &dci, NULL, &G.dsl) != VK_SUCCESS ||
        vkCreatePipelineLayout(c->device, &li, NULL, &G.layout) != VK_SUCCESS ||
        vkCreateSampler(c->device, &si, NULL, &G.sampler) != VK_SUCCESS ||
        vkCreateShaderModule(c->device, &mi, NULL, &m) != VK_SUCCESS) {
        rt_log("grass_far_ring phase5: pipeline no creado; sin dibujo"); free(rgba); return 0; }
    VkComputePipelineCreateInfo ci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = m, .pName = "main"}, .layout = G.layout};
    VkResult r = vkCreateComputePipelines(c->device, VK_NULL_HANDLE, 1, &ci, NULL, &G.pipe);
    vkDestroyShaderModule(c->device, m, NULL);
    if (r != VK_SUCCESS) { rt_log("grass_far_ring phase5: compute pipeline fallo %d; sin dibujo", (int)r); free(rgba); return 0; }
    for (int i = 0; i < 3; i++) {
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = i < 2 ? MAX_INST * sizeof(Inst) : (VkDeviceSize)G.tex_w * G.tex_h * 4,
            .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT};
        VmaAllocationCreateInfo ai = {.usage = VMA_MEMORY_USAGE_AUTO,
            .flags = VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT};
        VmaAllocationInfo info;
        VkBuffer *buf = i < 2 ? &G.buf[i] : &G.texbuf;
        VmaAllocation *mem = i < 2 ? &G.mem[i] : &G.texmem;
        if (vmaCreateBuffer(c->vma, &bi, &ai, buf, mem, &info) != VK_SUCCESS || !info.pMappedData) {
            rt_log("grass_far_ring phase5: buffer %d no creado; sin dibujo", i); free(rgba); return 0; }
        if (i < 2) G.mapped[i] = info.pMappedData;
        else memcpy(info.pMappedData, rgba, (size_t)G.tex_w * G.tex_h * 4);
    }
    free(rgba);
    rt_log("grass_far_ring phase5: textura original GrassCrossAlb %ux%u BC3 subida; mechones cruzados 120-200m",
           G.tex_w, G.tex_h);
    return G.ok = 1;
}
void vk_grass_ring_exec(VkExec *ex, const VkExecJob *j) {
    if (!vk_grass_ring_wanted() || !ex || !j || j->fx_fade < 0.5f || !n_inst) return;
    if (!vk_exec_scene_in_place(&j->scene) || !j->depth.img) {
        static int avisado;
        if (!avisado) { avisado = 1; rt_log("grass_far_ring phase5: escena sin storage; reinicia con la opcion encendida para dibujar"); }
        return;
    }
    if (!dibujo_init()) return;
    VkImageView sv = vk_exec_target_view(j->scene.img, j->scene.format, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, 0, j->scene.base_layer, 1, 0);
    VkImageView dv = vk_exec_target_view(j->depth.img, VK_FORMAT_R32_SFLOAT, VK_IMAGE_VIEW_TYPE_2D,
                                         VK_IMAGE_ASPECT_COLOR_BIT, 0, j->depth.base_layer, 1, 0);
    if (!sv || !dv) { rt_log("grass_far_ring phase5: vistas escena/depth no creadas; sin dibujo"); return; }
    G.flip ^= 1;
    if (G.dirty) { memcpy(G.mapped[G.flip], inst, (size_t)n_inst * sizeof(Inst)); G.dirty = 0; }
    vk_exec_barrier(ex);
    VkDescriptorImageInfo ii[2] = {{VK_NULL_HANDLE, sv, VK_IMAGE_LAYOUT_GENERAL},
                                   {G.sampler, dv, VK_IMAGE_LAYOUT_GENERAL}};
    VkDescriptorBufferInfo bi[2] = {{G.buf[G.flip], 0, (VkDeviceSize)n_inst * sizeof(Inst)},
                                    {G.texbuf, 0, (VkDeviceSize)G.tex_w * G.tex_h * 4}};
    VkWriteDescriptorSet w[4] = {
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 0, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, .pImageInfo = &ii[0]},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 1, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, .pImageInfo = &ii[1]},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 2, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[0]},
        {.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstBinding = 3, .descriptorCount = 1,
         .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[1]}};
    static uint64_t frames; frames++;
    float pc[24] = {j->pc[0], j->pc[1], j->pc[2], j->znear,
                    (float)j->scene.width, (float)j->scene.height, (float)n_inst, j->fx_fade};
    memcpy(pc + 8, j->cam_view, sizeof j->cam_view);
    pc[20] = (float)frames / 60.0f; pc[21] = (float)G.tex_w; pc[22] = (float)G.tex_h; pc[23] = 1.0f;
    vkCmdBindPipeline(ex->cb, VK_PIPELINE_BIND_POINT_COMPUTE, G.pipe);
    rec_push(G.push, ex->cb, VK_PIPELINE_BIND_POINT_COMPUTE, G.layout, 0, 4, w);
    vkCmdPushConstants(ex->cb, G.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof pc, pc);
    vkCmdDispatch(ex->cb, ((uint32_t)n_inst + 63) / 64, 1, 1);
    VkMemoryBarrier2 mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
        .srcStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, .srcAccessMask = VK_ACCESS_2_MEMORY_WRITE_BIT,
        .dstStageMask = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        .dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT};
    VkDependencyInfo di = {.sType = VK_STRUCTURE_TYPE_DEPENDENCY_INFO, .memoryBarrierCount = 1, .pMemoryBarriers = &mb};
    vkCmdPipelineBarrier2(ex->cb, &di);
    vk_texture_storage_written(j->scene.img);
    ex->recorded += 5;
    vk_exec_draw_new_cb(ex);
    if (!G.draws++ || G.draws % 600 == 0)
        rt_log("grass_far_ring phase5 draw: instancias %d tiles %d textura %ux%u escena %ux%u",
               n_inst, n_tiles, G.tex_w, G.tex_h, j->scene.width, j->scene.height);
}
void vk_grass_ring_release(void) {
    const VkCtx *c = vk_ctx(); if (!c || G.ok < 0) return;
    for (int i = 0; i < 2; i++) if (G.buf[i]) vmaDestroyBuffer(c->vma, G.buf[i], G.mem[i]);
    if (G.texbuf) vmaDestroyBuffer(c->vma, G.texbuf, G.texmem);
    if (G.pipe) vkDestroyPipeline(c->device, G.pipe, NULL);
    if (G.sampler) vkDestroySampler(c->device, G.sampler, NULL);
    if (G.layout) vkDestroyPipelineLayout(c->device, G.layout, NULL);
    if (G.dsl) vkDestroyDescriptorSetLayout(c->device, G.dsl, NULL);
    memset(&G, 0, sizeof G); G.ok = -1;
}
