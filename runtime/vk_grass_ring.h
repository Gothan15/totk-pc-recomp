#pragma once
#include "vk_exec.h"
// Fase 1 hierba lejana host (grass_far_ring): sonda sin dibujar. Apagado no registra nada.
int vk_grass_ring_wanted(void);
void vk_grass_ring_probe(const VkExecJob *j);
