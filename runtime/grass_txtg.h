// TXTG (TexToGo) de la hierba: parser de cabecera y superficies zstd.
// Solo lee datos de la instalacion del usuario en runtime; nada del juego va en el repo.
#pragma once
#include <stddef.h>
#include <stdint.h>

typedef struct {
    uint16_t ancho, alto, capas;
    uint8_t mips;
    uint16_t formato;      // codigo TXTG crudo (0x505 BC3, 0x302 BC1, 0x606 BC4, 0x106 ASTC)
    uint32_t ajuste2;      // distingue bloque ASTC (32631 = 8x8 en GrassCoverAlb)
    uint8_t comp[4];       // seleccion de canales RGBA (0,0,0,0 = mascara RRRR)
    const char *nombre;    // nombre legible del formato, o "desconocido"
    size_t mip0_desc;      // bytes descomprimidos de la superficie capa 0 / mip 0
    int capas_iguales;     // capa 1 identica a capa 0 en mip 0 (GrassCrossAlb: si)
    float alfa_media;      // BC3: alfa media 0..255; -1 si no aplica
    float alfa_cero;       // BC3: fraccion de texels con alfa < 16
} GrassTxtg;

// Parsea cabecera, tabla de superficies y descomprime mip 0 para validar formato y alfa.
// Devuelve 0 si la estructura cuadra; -1 con motivo en err si no.
int grass_txtg_parse(const uint8_t *b, size_t n, GrassTxtg *out, char *err, size_t err_n);

// Decodifica la superficie capa 0 / mip 0 BC3 a RGBA8 lineal (ancho*alto*4, malloc del
// llamador con free): deswizzle block-linear Tegra (tex_bl_copy, bloque th=4 verificado
// con la muestra GrassCrossAlb: la silueta sale coherente en todo el atlas)
// y bloques BC3 en CPU. Solo BC3 (0x505); NULL con motivo en err si no cuadra.
uint8_t *grass_txtg_bc3_rgba(const uint8_t *b, size_t n, GrassTxtg *out, char *err, size_t err_n);
