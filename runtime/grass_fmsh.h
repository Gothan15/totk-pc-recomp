#pragma once
#include <stddef.h>
#include <stdint.h>
// Decodifica la seccion FMSH de un .bfres.mc (codec MeshCodec de Nintendo)
// leida de la instalacion del usuario. Port a C del subconjunto de
// decodificacion de McSharp (Bladesaw Studios, MIT; ver grass_fmsh.c):
// codec tipo 2 con atributos raw e indices tipo 0, y codecs 0/1.
// Devuelve 1 y buffers malloc'd de indices/vertices; 0 con motivo en err.
int grass_fmsh_decode(const uint8_t *fmsh, size_t n, uint8_t **idx, uint32_t *idx_size,
                      uint8_t **vtx, uint32_t *vtx_size, char *err, size_t err_size);
