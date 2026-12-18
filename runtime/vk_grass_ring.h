#pragma once
#include "vk_exec.h"
// Hierba lejana host (grass_far_ring): sonda, tiles reales y mechones con textura original. Apagado no registra nada.
int vk_grass_ring_wanted(void);
void vk_grass_ring_probe(const VkExecJob *j);
void vk_grass_ring_exec(VkExec *ex, const VkExecJob *j);
void vk_grass_ring_release(void);
