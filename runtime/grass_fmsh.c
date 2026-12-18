// Decodificador FMSH (geometria MeshCodec de Nintendo en .bfres.mc).
//
// Port a C, acotado a lo que necesitan los modelos de hierba, del
// decodificador McSharp de Bladesaw Studios:
//   https://github.com/BladesawStudios/McSharp
// Licencia MIT, Copyright (c) 2026 Bladesaw Studios. El texto completo de
// la licencia va en docs/grass-model-probe.md. Sin codigo del decodificador
// C++ GPL y sin datos del juego en el repo: los modelos se leen en runtime
// de la instalacion del usuario.
//
// Alcance portado (rutas de decodificacion, no codificacion):
// - Contenedor FMSH y marcos (StackAllocator.DecompressFrame).
// - Codec 0 (sin comprimir) y codec 1 (zstd) de Codec.cs.
// - Codec 2 (MeshCodec) con atributos raw (etapas 0-2 de MeshCodecCodec),
//   indices tipo 0 sin tabla (IndexStreamContext + IndexDecompressor.
//   Decompress1 + IndexCodec.DecodeIndexBuffer0WithoutTable).
// Fuera de alcance, con error explicito: atributos codificados (etapas
// 3-5), indices tipo 1/2/3 y tabla de vertices. Los modelos GrassCross,
// GrassCover y TurfCross usan justo el alcance portado (atributos raw,
// indices tipo 0 u16), verificado contra McSharp con las muestras.
//
// Nota zstd: McSharp resetea los repeat offsets del DCtx al insertar el
// bloque sin comprimir (Zstd.InsertUncompressedBlock) tocando el interior
// de ZSTD_DCtx_s. Aqui no se toca el interior: se inserta el bloque con
// ZSTD_insertBlock y se sigue. En las muestras el resultado coincide byte
// a byte con McSharp; un modelo cuyos bloques raw usen repeat codes
// heredados podria diferir y habria que revisarlo entonces.
#define ZSTD_STATIC_LINKING_ONLY
#pragma GCC diagnostic ignored "-Wdeprecated-declarations" // ZSTD_decompressBlock/insertBlock: API de bloques, sin sustituto publico
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
#include "grass_fmsh.h"

typedef struct {
    const uint8_t *pos;      // cursor de bytes del marco
    const uint8_t *end;      // fin del marco (limite de lectura)
    const uint8_t *bs0;      // bitstream 0, hacia atras desde stream_offset
    uint64_t bs0_rem;
    uint32_t bs0_off;
    int fail;
} Ctx;

static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }
static uint64_t rd64(const uint8_t *p) { uint64_t v; memcpy(&v, p, 8); return v; }
static uint32_t u24(const uint8_t *p) { return p[0] | p[1] << 8 | (uint32_t)p[2] << 16; }

// VByte.Decode: grupos de 7 bits, el primero es el mas significativo.
static uint32_t vbyte(Ctx *c) {
    if (c->pos >= c->end) { c->fail = 1; return 0; }
    uint8_t lead = *c->pos++;
    if (lead < 0x80) return lead;
    uint32_t r = lead & 0x7f;
    for (;;) {
        if (c->pos >= c->end) { c->fail = 1; return 0; }
        uint8_t g = *c->pos++;
        r = (g & 0x7f) | (r << 7);
        if (g < 0x80) return r;
    }
}
// VByte.DecodeReversed: grupos de 7 bits, el primero es el menos significativo.
static uint32_t vbyte_rev(Ctx *c) {
    if (c->pos >= c->end) { c->fail = 1; return 0; }
    uint8_t lead = *c->pos++;
    if (lead < 0x80) return lead;
    uint32_t r = lead & 0x7f;
    int shift = 7;
    for (;;) {
        if (c->pos >= c->end || shift > 28) { c->fail = 1; return 0; }
        uint8_t g = *c->pos++;
        r += (uint32_t)(g & 0x7f) << shift;
        shift += 7;
        if (g < 0x80) return r;
    }
}
// BitStreamReader.Read hacia atras (BitStream0).
static uint64_t bs0_read(Ctx *c, uint32_t nbits) {
    uint64_t value = (rd64(c->bs0) >> (c->bs0_off & 0x3f)) | c->bs0_rem;
    c->bs0 -= (c->bs0_off >> 3) ^ 7;
    c->bs0_off = (c->bs0_off | 0x38u) - nbits;
    c->bs0_rem = value << nbits;
    return value >> (0x40u - nbits);
}
static uint64_t bs0_zeroes(Ctx *c) {
    uint64_t value = (rd64(c->bs0) >> (c->bs0_off & 0x3f)) | c->bs0_rem;
    uint32_t z = value ? (uint32_t)__builtin_clzll(value) : 64;
    c->bs0 -= (c->bs0_off >> 3) ^ 7;
    c->bs0_off = (c->bs0_off | 0x38u) - (z + 1);
    c->bs0_rem = value << (z + 1);
    return z;
}

// Zstd.DecompressBlock / ProcessBlock.
static size_t zblock(ZSTD_DCtx *dc, void *dst, size_t dst_cap, const uint8_t *src, size_t src_n, uint32_t raw) {
    if (raw) {
        memcpy(dst, src, src_n);
        return ZSTD_insertBlock(dc, dst, src_n);
    }
    return ZSTD_decompressBlock(dc, dst, dst_cap, src, src_n);
}

typedef struct { uint8_t *addr; uint32_t offset, capacity, size; } WorkBuf;
// Zstd.DecompressIndexStream.
static uint32_t decomp_index_stream(ZSTD_DCtx *dc, Ctx *c, uint8_t **out, WorkBuf *wb, int blocks) {
    uint32_t offset, size;
    uint8_t *base;
    if (wb->offset + (uint32_t)blocks * 0x20000u > wb->capacity) {
        wb->size = wb->offset; offset = 0; size = wb->offset; base = wb->addr;
    } else {
        size = wb->size; offset = wb->offset; base = *out;
    }
    // InsertBlocks: historia = cola ya escrita + principio.
    if (size - offset) ZSTD_insertBlock(dc, wb->addr + offset, size - offset);
    if (offset) ZSTD_insertBlock(dc, wb->addr, offset);
    for (int i = 0; i < blocks; i++) {
        uint32_t in_size = vbyte(c);
        uint32_t raw = (uint32_t)bs0_read(c, 1);
        if (c->fail || c->pos + in_size > c->end) { c->fail = 1; return 0; }
        size_t got = zblock(dc, wb->addr + offset, 0x20000, c->pos, in_size, raw);
        if (ZSTD_isError(got)) { c->fail = 1; return 0; }
        offset += (uint32_t)got;
        c->pos += in_size;
    }
    *out = base;
    wb->offset = offset;
    return offset + (uint32_t)(wb->addr - base);
}

// IndexCodec.DecodeIndexBuffer0WithoutTable (u16 y u32).
static const uint8_t code_aux_table[16] = {0x00,0x76,0x87,0x56,0x67,0x78,0xa9,0x86,
                                           0x65,0x89,0x68,0x98,0x01,0x69,0,0};
static uint32_t decode_index_fixed(const uint8_t **data, uint32_t last) {
    uint32_t raw = rd32(*data);
    uint32_t v = raw & 0x7f;
    (*data)++;
    if ((raw >> 7) & 1) {
        (*data)++;
        v |= (raw >> 1) & 0x3f80;
        if ((raw >> 0xf) & 1) { (*data)++; v |= (raw >> 2) & 0x3fc000; }
    }
    return last + ((v >> 1) ^ (uint32_t)(-(int)(v & 1)));
}
#define PUSH_V(fifo, v, off, cond) do { fifo[(off) * 4 + 3] = (v); off = ((off) + (uint32_t)(cond)) & 0xf; } while (0)
#define PUSH_T(fifo, a, b, cc, off) do { fifo[(off) * 4] = (a); fifo[(off) * 4 + 1] = (b); \
    fifo[(off) * 4 + 2] = (cc); off = ((off) + 1) & 0xf; } while (0)
static uint32_t decode_indices0(void *dst, int count, uint32_t base, const uint8_t **src0,
                                const uint8_t **src1, int u32fmt) {
    uint32_t fifo[16 * 4] = {0}, toff = 0, voff = 0, next = base, last = base;
    uint16_t *o16 = dst; uint32_t *o32 = dst;
    if (count > 2) for (int n = count / 3; n; n--) {
        uint8_t codetri = *(*src0)++;
        uint32_t a, b, cc;
        if (codetri < 0xf0) {
            int fe = codetri >> 4, fec = codetri & 0xf;
            uint32_t slot = (toff - 1 - (uint32_t)fe) & 0xf;
            a = fifo[slot * 4]; b = fifo[slot * 4 + 1];
            if (fec == 0xf) {
                cc = decode_index_fixed(src1, last); last = cc;
                PUSH_V(fifo, cc, voff, 1);
            } else {
                uint32_t cf = fifo[(((voff - 1 - (uint32_t)fec) & 0xf) * 4) + 3];
                cc = fec == 0 ? next : cf;
                next += fec == 0;
                PUSH_V(fifo, cc, voff, fec == 0);
            }
            PUSH_T(fifo, cc, b, a, toff);
            PUSH_T(fifo, a, cc, b, toff);
        } else if (codetri < 0xfe) {
            uint8_t aux = code_aux_table[codetri & 0xf];
            a = next++;
            uint32_t feb = aux >> 4; int fec = aux & 0xf;
            uint32_t feb0 = (0xd001u >> (codetri & 0xf)) & 1;
            uint32_t bf = fifo[(((voff - feb) & 0xf) * 4) + 3];
            b = feb0 ? next : bf; next += feb0;
            uint32_t cf = fifo[(((voff - (uint32_t)fec) & 0xf) * 4) + 3];
            cc = fec == 0 ? next : cf; next += fec == 0;
            PUSH_V(fifo, a, voff, 1);
            PUSH_V(fifo, b, voff, (int)feb0);
            PUSH_V(fifo, cc, voff, fec == 0);
            PUSH_T(fifo, b, a, cc, toff);
            PUSH_T(fifo, cc, b, a, toff);
            PUSH_T(fifo, a, cc, b, toff);
        } else {
            uint8_t aux = *(*src1)++;
            if (!aux) next = last = 0;
            int fea = codetri == 0xfe, feb = aux >> 4, fec = aux & 0xf;
            a = aux ? next : 0; next += (uint32_t)fea;
            b = feb == 0 ? next++ : fifo[(((voff - (uint32_t)feb) & 0xf) * 4) + 3];
            cc = fec == 0 ? next++ : fifo[(((voff - (uint32_t)fec) & 0xf) * 4) + 3];
            if (!fea) last = a = decode_index_fixed(src1, last);
            if (feb == 0xf) last = b = decode_index_fixed(src1, last);
            if (fec == 0xf) last = cc = decode_index_fixed(src1, last);
            PUSH_V(fifo, a, voff, 1);
            PUSH_V(fifo, b, voff, feb == 0 || feb == 0xf);
            PUSH_V(fifo, cc, voff, fec == 0 || fec == 0xf);
            PUSH_T(fifo, b, a, cc, toff);
            PUSH_T(fifo, cc, b, a, toff);
            PUSH_T(fifo, a, cc, b, toff);
        }
        if (u32fmt) { *o32++ = a; *o32++ = b; *o32++ = cc; }
        else { *o16++ = (uint16_t)a; *o16++ = (uint16_t)b; *o16++ = (uint16_t)cc; }
    }
    return next;
}

typedef struct {
    ZSTD_DCtx *dc;
    uint8_t *idx, *vtx;
    uint32_t idx_size, vtx_size, idx_align, vtx_align;
    // Estado codec 2 (MeshCodecCodec + IndexStreamContext/Decompressor).
    uint32_t stage, total_vtx_out, vtx_out_size, cur_vtx_off, remaining_vtx;
    uint32_t num_vertices, vertices_done, max_copy, idx_blocks_raw;
    int has_index;
    uint32_t idx_fmt, idx_enc, idx_blocks_left, idx_raw_count, idx_base, idx_remaining, idx_streams, idx_offset;
    int32_t triangles_left;
    uint32_t base_index;
    WorkBuf wb0, wb1;
    uint8_t *in0, *in1;
    uint32_t attr_count, max_attr_bits, vtx_align_mask;
    char *err; size_t err_size;
} Dec;

static int fail(Dec *d, const char *msg) {
    if (d->err && d->err_size) snprintf(d->err, d->err_size, "%s", msg);
    return 0;
}

// IndexDecompressor.Decompress1 sin tabla.
static uint32_t decomp1(Dec *d, Ctx *c, void *dst, uint32_t count, uint32_t base_idx,
                        uint32_t copied, uint32_t remaining) {
    uint32_t index_count = d->num_vertices > copied + remaining ? vbyte(c) * 3 : count;
    uint32_t base_value = base_idx > d->base_index ? base_idx : d->base_index;
    if (!index_count) { d->base_index = base_value; return count; }
    int total_trigs = (int)(index_count / 3);
    int trigs = total_trigs - d->triangles_left;
    if (trigs && total_trigs >= d->triangles_left) {
        int blocks = ((trigs + 0x1ffff > -1) ? trigs + 0x1ffff : trigs + 0x3fffe) >> 0x11;
        d->triangles_left = (int)decomp_index_stream(d->dc, c, &d->in0, &d->wb0, blocks) - total_trigs;
    } else d->triangles_left -= total_trigs;
    uint32_t comp_blocks = (uint32_t)bs0_zeroes(c);
    if (comp_blocks) decomp_index_stream(d->dc, c, &d->in1, &d->wb1, (int)comp_blocks);
    if (c->fail) return 0;
    const uint8_t *s0 = d->in0, *s1 = d->in1;
    uint32_t processed = decode_indices0(dst, (int)index_count, base_value - base_idx,
                                         &s0, &s1, d->idx_fmt == 0);
    d->in0 = (uint8_t *)s0; d->in1 = (uint8_t *)s1;
    d->base_index = base_idx + processed;
    return count - index_count;
}

// IndexStreamContext.Decompress (solo tipo 0; tipo 1 pediria postproceso).
static int index_decompress(Dec *d, Ctx *c, uint32_t copied, uint32_t copy_count) {
    if (!d->idx_streams) return 1;
    if (d->idx_enc != 0) return fail(d, "indices FMSH tipo != 0 no portados");
    if (!copied) d->base_index = 0;
    uint32_t offset = d->idx_offset, blocks = d->idx_blocks_left, streams = d->idx_streams;
    if (offset > d->idx_size) return fail(d, "offset de indices fuera de rango");
    uint32_t remaining = decomp1(d, c, d->idx + offset, d->idx_remaining, d->idx_base, copied, copy_count);
    offset += (d->idx_remaining - remaining) << d->idx_fmt;
    while (!remaining && !c->fail) {
        if (blocks == 1) {
            streams--;
            offset = (offset + d->idx_align - 1) & ~(d->idx_align - 1);
            if (!streams) { blocks = 0; break; }
            if (c->pos >= c->end) { c->fail = 1; break; }
            uint8_t hdr = *c->pos++;
            d->idx_fmt = hdr & 0xf; d->idx_enc = hdr >> 4;
            if (d->idx_enc != 0) return fail(d, "indices FMSH tipo != 0 no portados");
            blocks = vbyte(c);
        } else blocks--;
        d->idx_raw_count = vbyte(c);
        d->idx_base = vbyte(c);
        if (offset > d->idx_size) return fail(d, "offset de indices fuera de rango");
        remaining = decomp1(d, c, d->idx + offset, d->idx_raw_count, d->idx_base, copied, copy_count);
        offset += (d->idx_raw_count - remaining) << d->idx_fmt;
    }
    d->idx_remaining = remaining; d->idx_blocks_left = blocks;
    d->idx_streams = streams; d->idx_offset = offset;
    return !c->fail;
}

// MeshCodecCodec.Decompress, etapas 0-2 (atributos raw).
static int codec2_frame(Dec *d, Ctx *c) {
    uint32_t num_blocks = vbyte(c);
    uint32_t state = d->stage;
    for (;;) {
        if (c->fail) return fail(d, "stream FMSH truncado");
        switch (state) {
        case 0: {
            if (!num_blocks) { d->stage = 0; return 1; }
            num_blocks--;
            uint32_t count = vbyte(c);
            d->has_index = count != 0;
            if (count) {
                if (c->pos >= c->end) return fail(d, "cabecera de indices truncada");
                uint8_t hdr = *c->pos++;
                d->idx_fmt = hdr & 0xf; d->idx_enc = hdr >> 4;
                d->idx_blocks_left = vbyte(c);
                d->idx_raw_count = vbyte(c);
                d->idx_base = vbyte(c);
                d->idx_streams = count;
                d->idx_remaining = d->idx_raw_count >> (d->idx_enc == 1);
                d->idx_offset = 0;
            }
            uint32_t vertex_count = vbyte(c);
            uint32_t attr_info = (uint32_t)bs0_read(c, 5);
            uint32_t attr_count = attr_info & 0xf;
            int raw_attrs = (attr_info >> 4) != 0;
            uint32_t output_offset = d->total_vtx_out;
            if (attr_count) {
                if (c->pos + 2 > c->end) return fail(d, "atributos FMSH truncados");
                uint32_t stride = *c->pos++, base_off = *c->pos++;
                uint32_t attr_bits = 0, byte_off = 0, max_attr = 0;
                for (uint32_t i = 0; i < attr_count; i++) {
                    uint32_t flags = (uint32_t)bs0_read(c, 11);
                    uint32_t comps = (flags & 3) + 1;
                    uint32_t comp_bits = ((flags >> 4) & 0x1f) + 1;
                    uint32_t size = comps * comp_bits;
                    if (size > max_attr) max_attr = size;
                    if ((flags >> 3) & 1) {
                        output_offset += (base_off + d->vtx_align_mask + stride * vertex_count) & ~d->vtx_align_mask;
                        if (c->pos + 2 > c->end) return fail(d, "atributos FMSH truncados");
                        stride = *c->pos++; base_off = *c->pos++;
                        attr_bits = 0; byte_off = 0;
                    } else {
                        attr_bits += size;
                        uint32_t bit_off = (int)(attr_bits + 7) > -1 ? attr_bits + 7 : attr_bits + 0xe;
                        if ((flags >> 2) & 1) { attr_bits = 0; byte_off += bit_off >> 3; }
                    }
                }
                (void)byte_off;
                output_offset += (base_off + d->vtx_align_mask + stride * vertex_count) & ~d->vtx_align_mask;
                d->attr_count = attr_count;
                d->max_attr_bits = max_attr;
            }
            d->vtx_out_size = output_offset - d->total_vtx_out;
            d->total_vtx_out = output_offset;
            int shift = d->max_attr_bits < 0x60 ? 15 : 14;
            d->max_copy = 1u << shift;
            d->vertices_done = 0;
            d->num_vertices = vertex_count;
            d->idx_blocks_raw = (vertex_count + ((1u << shift) - 1)) >> shift;
            if (!raw_attrs) return fail(d, "atributos FMSH codificados no portados");
            d->remaining_vtx = d->vtx_out_size;
            d->cur_vtx_off = d->total_vtx_out - d->vtx_out_size;
            state = 1;
            break;
        }
        case 1: {
            if (!num_blocks) { d->stage = 1; return 1; }
            num_blocks--;
            if (d->has_index && d->idx_blocks_raw) {
                uint32_t copy = d->max_copy < d->num_vertices ? d->max_copy : d->num_vertices;
                if (!index_decompress(d, c, 0, copy)) return 0;
                uint32_t copied = 0;
                for (uint32_t i = d->idx_blocks_raw - 1; i; i--) {
                    copied += d->max_copy;
                    if (!index_decompress(d, c, copied, copy)) return 0;
                }
            }
            if (d->cur_vtx_off) ZSTD_insertBlock(d->dc, d->vtx, d->cur_vtx_off);
            state = 2;
            break;
        }
        case 2: {
            while (d->remaining_vtx) {
                if (!num_blocks) { d->stage = 2; return 1; }
                num_blocks--;
                uint32_t out_size = d->remaining_vtx < 0x20000u ? d->remaining_vtx : 0x20000u;
                uint32_t raw = (uint32_t)bs0_read(c, 1);
                uint32_t in_size = raw ? out_size : vbyte(c);
                if (c->fail || c->pos + in_size > c->end ||
                    d->cur_vtx_off + out_size > d->vtx_size)
                    return fail(d, "bloque de vertices FMSH fuera de rango");
                size_t got = zblock(d->dc, d->vtx + d->cur_vtx_off, out_size, c->pos, in_size, raw);
                if (ZSTD_isError(got) || got != out_size) return fail(d, "zstd de vertices FMSH fallo");
                c->pos += in_size;
                d->remaining_vtx -= out_size;
                d->cur_vtx_off += out_size;
            }
            state = 0;
            break;
        }
        default:
            return fail(d, "etapa FMSH inesperada");
        }
    }
}

// Codec 0 (NullCodec) y codec 1 (ZStdCodec), una pasada por marco.
static int codec01_frame(Dec *d, Ctx *c, int codec, uint32_t *rem_idx, uint32_t *rem_vtx,
                         uint8_t **idx_pos, uint8_t **vtx_pos) {
    if (codec == 0) {
        if (*rem_idx) {
            uint32_t size = *rem_idx < 0x40000u ? *rem_idx : 0x40000u;
            if (c->pos + size > c->end) return fail(d, "marco FMSH truncado");
            memcpy(*idx_pos, c->pos, size); c->pos += size; *idx_pos += size; *rem_idx -= size;
        } else if (*rem_vtx) {
            uint32_t size = *rem_vtx < 0x40000u ? *rem_vtx : 0x40000u;
            if (c->pos + size > c->end) return fail(d, "marco FMSH truncado");
            memcpy(*vtx_pos, c->pos, size); c->pos += size; *vtx_pos += size; *rem_vtx -= size;
        }
        return 1;
    }
    if (!d->vtx_size) return 1;
    size_t read = 0;
    uint32_t raw = (uint32_t)bs0_read(c, 1);
    const uint8_t *base = c->pos;
    while (read < 0x25800) {
        const uint8_t *cur = base + read;
        uint32_t out_size; uint8_t *out;
        if (*rem_idx) {
            out_size = *rem_idx < 0x20000u ? *rem_idx : 0x20000u;
            *rem_idx -= out_size; out = *idx_pos; *idx_pos += out_size;
        } else if (*rem_vtx) {
            out_size = *rem_vtx < 0x20000u ? *rem_vtx : 0x20000u;
            *rem_vtx -= out_size; out = *vtx_pos; *vtx_pos += out_size;
        } else { c->pos = cur; return 1; }
        uint32_t in_size;
        if (!raw) {
            Ctx tmp = *c; tmp.pos = cur;
            in_size = vbyte(&tmp);
            read += (size_t)(tmp.pos - cur);
            cur = tmp.pos;
            if (tmp.fail) return fail(d, "marco FMSH truncado");
        } else in_size = out_size;
        if (cur + in_size > c->end) return fail(d, "marco FMSH truncado");
        size_t got = zblock(d->dc, out, out_size, cur, in_size, raw);
        if (ZSTD_isError(got)) return fail(d, "zstd FMSH fallo");
        read += in_size;
        raw = (uint32_t)bs0_read(c, 1);
    }
    c->pos = base + read;
    return 1;
}

int grass_fmsh_decode(const uint8_t *fmsh, size_t n, uint8_t **idx, uint32_t *idx_size,
                      uint8_t **vtx, uint32_t *vtx_size, char *err, size_t err_size) {
    *idx = NULL; *vtx = NULL; *idx_size = 0; *vtx_size = 0;
    Dec d = {0}; d.err = err; d.err_size = err_size;
    if (n < 0x22 || memcmp(fmsh, "FMSH", 4)) return fail(&d, "sin cabecera FMSH");
    uint32_t work_size = rd32(fmsh + 8);
    d.idx_size = rd32(fmsh + 16);
    d.vtx_size = rd32(fmsh + 20);
    d.idx_align = fmsh[24]; d.vtx_align = fmsh[25];
    uint32_t flags = fmsh[26] | fmsh[27] << 8;
    int codec = flags & 3;
    uint32_t stream_off = u24(fmsh + 28), end_off = u24(fmsh + 31);
    if (codec == 3) return fail(&d, "codec FMSH invalido");
    if (!d.idx_align || !d.vtx_align || d.idx_align > 0x1000 || d.vtx_align > 0x1000 ||
        (d.idx_align & (d.idx_align - 1)) || (d.vtx_align & (d.vtx_align - 1)))
        return fail(&d, "alineacion FMSH invalida");
    if (d.idx_size > (64u << 20) || d.vtx_size > (64u << 20) || work_size > (256u << 20))
        return fail(&d, "tamano FMSH fuera de rango");
    d.vtx_align_mask = d.vtx_align - 1;
    d.idx = malloc(d.idx_size ? d.idx_size : 1);
    d.vtx = malloc(d.vtx_size ? d.vtx_size : 1);
    size_t wksp_size = ZSTD_estimateDCtxSize() + 0x4d8;
    void *wksp = malloc(wksp_size);
    d.wb0.addr = malloc(0x60010); d.wb1.addr = malloc(0x20010);
    if (!d.idx || !d.vtx || !wksp || !d.wb0.addr || !d.wb1.addr) {
        free(d.idx); free(d.vtx); free(wksp); free(d.wb0.addr); free(d.wb1.addr);
        return fail(&d, "sin memoria para FMSH");
    }
    memset(d.idx, 0, d.idx_size); memset(d.vtx, 0, d.vtx_size);
    d.wb0.capacity = d.wb0.size = 0x60000;
    d.wb1.capacity = d.wb1.size = 0x20000;
    d.in0 = d.wb0.addr; d.in1 = d.wb1.addr;
    d.dc = ZSTD_initStaticDCtx(wksp, wksp_size);
    if (!d.dc) {
        free(d.idx); free(d.vtx); free(wksp); free(d.wb0.addr); free(d.wb1.addr);
        return fail(&d, "zstd DCtx no inicializa");
    }
    ZSTD_decompressBegin(d.dc);
    uint32_t rem_idx = d.idx_size, rem_vtx = d.vtx_size;
    uint8_t *idx_pos = d.idx, *vtx_pos = d.vtx;
    size_t offset = 0x22;
    int ok = 1;
    for (;;) {
        uint32_t frame_size = stream_off + end_off;
        if (!frame_size) {
            if (offset != n) ok = fail(&d, "bytes sobrantes tras FMSH");
            break;
        }
        if (offset + frame_size > n) { ok = fail(&d, "marco FMSH truncado"); break; }
        Ctx c = {0};
        c.pos = fmsh + offset;
        c.end = fmsh + offset + frame_size;
        if (stream_off < 8) { ok = fail(&d, "stream FMSH demasiado corto"); break; }
        c.bs0 = fmsh + offset + stream_off - 8;
        uint32_t next_stream = vbyte_rev(&c);
        uint32_t next_end = vbyte_rev(&c);
        if (c.fail) { ok = fail(&d, "marco FMSH truncado"); break; }
        ok = codec == 2 ? codec2_frame(&d, &c)
                        : codec01_frame(&d, &c, codec, &rem_idx, &rem_vtx, &idx_pos, &vtx_pos);
        if (!ok) break;
        offset += frame_size;
        stream_off = next_stream; end_off = next_end;
    }
    free(wksp); free(d.wb0.addr); free(d.wb1.addr);
    if (!ok) { free(d.idx); free(d.vtx); return 0; }
    *idx = d.idx; *idx_size = d.idx_size;
    *vtx = d.vtx; *vtx_size = d.vtx_size;
    return 1;
}
