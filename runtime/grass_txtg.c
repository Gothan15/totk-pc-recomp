// TXTG (TexToGo): cabecera 0x50, magic "6PK0" en +4, ancho/alto/capas u16 en +8,
// mips u8 en +14, seleccion de canales en +24, formato u16 en +60 y ajustes en +64.
// Tras la cabecera va la tabla de superficies (capa u16, mip u8, 1) y luego los
// tamanos comprimidos (u32, 6); cada superficie es un frame zstd independiente con
// los bloques en orden block-linear Tegra. Verificado con las muestras originales:
// GrassCrossAlb 256x128 BC3 sRGB 2 capas identicas, GrassCoverAlb 256x256 ASTC 8x8,
// GrassBladeAlb 32x128 BC1 2 capas, Grass01 64x64 BC4 mascara RRRR.
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <zstd.h>
#include "grass_txtg.h"

static uint16_t rd16(const uint8_t *p) { uint16_t v; memcpy(&v, p, 2); return v; }
static uint32_t rd32(const uint8_t *p) { uint32_t v; memcpy(&v, p, 4); return v; }

static const char *nombre_formato(uint16_t f, uint32_t ajuste2) {
    switch (f) {
    case 0x505: return "BC3 sRGB";
    case 0x302: return "BC1";
    case 0x606: return "BC4";
    case 0x106: return ajuste2 == 32631 ? "ASTC 8x8" : "ASTC (bloque por ajuste)";
    case 0x101: return "ASTC 4x4";
    case 0x102: return "ASTC 8x8";
    default: return "desconocido";
    }
}

// Estadisticas de alfa BC3 sin deswizzle: el orden de bloques no cambia la distribucion.
static void alfa_bc3(const uint8_t *d, size_t n, float *media, float *cero) {
    double suma = 0; size_t texels = 0, ceros = 0;
    for (size_t i = 0; i + 16 <= n; i += 16) {
        int a0 = d[i], a1 = d[i + 1], pal[8];
        pal[0] = a0; pal[1] = a1;
        if (a0 > a1) for (int k = 1; k < 7; k++) pal[1 + k] = ((7 - k) * a0 + k * a1) / 7;
        else { for (int k = 1; k < 5; k++) pal[1 + k] = ((5 - k) * a0 + k * a1) / 5; pal[6] = 0; pal[7] = 255; }
        uint64_t bits = 0; memcpy(&bits, d + i + 2, 6);
        for (int j = 0; j < 16; j++) {
            int a = pal[(bits >> (3 * j)) & 7];
            suma += a; texels++; if (a < 16) ceros++;
        }
    }
    *media = texels ? (float)(suma / (double)texels) : -1.0f;
    *cero = texels ? (float)ceros / (float)texels : -1.0f;
}

int grass_txtg_parse(const uint8_t *b, size_t n, GrassTxtg *out, char *err, size_t err_n) {
    memset(out, 0, sizeof *out);
    out->alfa_media = out->alfa_cero = -1.0f;
    if (!b || n < 0x50 || memcmp(b + 4, "6PK0", 4)) {
        snprintf(err, err_n, "sin cabecera TXTG 6PK0"); return -1;
    }
    uint16_t cab = rd16(b);
    out->ancho = rd16(b + 8); out->alto = rd16(b + 10); out->capas = rd16(b + 12);
    out->mips = b[14]; memcpy(out->comp, b + 24, 4);
    out->formato = rd16(b + 60); out->ajuste2 = rd32(b + 68);
    out->nombre = nombre_formato(out->formato, out->ajuste2);
    int superficies = out->mips * out->capas;
    size_t off = cab;
    if (!out->ancho || !out->alto || !superficies || off + (size_t)superficies * 12 > n) {
        snprintf(err, err_n, "tabla de superficies fuera de rango"); return -1;
    }
    // Tabla: (capa, mip) por superficie y luego tamanos comprimidos.
    uint32_t *tamanos = malloc((size_t)superficies * 4);
    if (!tamanos) { snprintf(err, err_n, "sin memoria"); return -1; }
    size_t datos = off + (size_t)superficies * 4;
    for (int i = 0; i < superficies; i++) tamanos[i] = rd32(b + datos + (size_t)i * 8);
    datos += (size_t)superficies * 8;
    uint8_t *capa0 = NULL, *capa1 = NULL; size_t n0 = 0, n1 = 0;
    size_t pos = datos;
    for (int i = 0; i < superficies; i++) {
        uint16_t capa = rd16(b + off + (size_t)i * 4);
        uint8_t mip = b[off + (size_t)i * 4 + 2];
        if (pos + tamanos[i] > n) { snprintf(err, err_n, "superficie %d truncada", i); goto fallo; }
        if (mip == 0 && capa < 2) {
            unsigned long long desc = ZSTD_getFrameContentSize(b + pos, tamanos[i]);
            if (desc == ZSTD_CONTENTSIZE_ERROR || desc == ZSTD_CONTENTSIZE_UNKNOWN) {
                snprintf(err, err_n, "superficie %d sin frame zstd", i); goto fallo;
            }
            uint8_t *buf = malloc(desc ? (size_t)desc : 1);
            if (!buf || ZSTD_decompress(buf, (size_t)desc, b + pos, tamanos[i]) != desc) {
                free(buf); snprintf(err, err_n, "superficie %d no descomprime", i); goto fallo;
            }
            if (capa == 0) { capa0 = buf; n0 = (size_t)desc; } else { capa1 = buf; n1 = (size_t)desc; }
        }
        pos += tamanos[i];
    }
    out->mip0_desc = n0;
    out->capas_iguales = capa0 && capa1 && n0 == n1 && !memcmp(capa0, capa1, n0);
    if (out->formato == 0x505 && capa0) alfa_bc3(capa0, n0, &out->alfa_media, &out->alfa_cero);
    free(capa0); free(capa1); free(tamanos);
    return 0;
fallo:
    free(capa0); free(capa1); free(tamanos);
    return -1;
}
