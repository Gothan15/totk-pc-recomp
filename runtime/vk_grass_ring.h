#pragma once
#include "vk_exec.h"
// Hierba lejana host (grass_far_ring): sonda de modelos, tiles e instancias; sin dibujo. Apagado no registra nada.
int vk_grass_ring_wanted(void);
void vk_grass_ring_probe(const VkExecJob *j);
