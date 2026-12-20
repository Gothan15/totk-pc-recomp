// Instrumentacion guest de hierba (grass_guest_probe): densidades Near/Far y censo por fotograma.
#pragma once
#include <stdint.h>

// Solo cuenta con el toggle encendido. count==36 e instances>1 es la firma del
// cubo de hierba (24 vertices, 36 indices); fence separa fotogramas de replay,
// vs/fs son los primeros 8 bytes del input id y ibuf identifica el modelo.
void grass_guest_probe_draw(uint64_t fence, uint32_t count, uint32_t instances,
                            uint32_t base_instance, uint64_t ibuf, uint64_t vs, uint64_t fs);
int grass_guest_probe_wanted(void);
