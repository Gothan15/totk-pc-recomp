// Instrumentacion guest de hierba (grass_guest_probe): censo de draws candidatos.
#pragma once
#include <stdint.h>

// Solo cuenta con el toggle encendido; count==36 e instances>1 es la firma del
// cubo de hierba (24 vertices, 36 indices), candidata, no confirmada.
void grass_guest_probe_draw(uint32_t count, uint32_t instances);
int grass_guest_probe_wanted(void);
