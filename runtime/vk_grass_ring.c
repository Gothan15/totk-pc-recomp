// Hierba lejana host, fase 1: sonda sin dibujar (TOTK_GRASS_FAR_RING, experimental, reinicio).
//
// Objetivo final: anillo host 90-320 m con mechones desde tiles originales de la instalacion del
// usuario (altura .hght, material .mate, tinte/presencia grass.extm, agua .water.extm; fase 0
// verifico formatos). Esta fase NO lee tiles ni dibuja: solo confirma en runtime lo que el host ya
// expone en el job de contacto (camara mundo desde cam_view, escena/depth, enclosure, znear/zfar,
// fx_fade) y loguea como desconocido lo que aun no esta expuesto (escena activa TSCB, offset Y,
// paleta/niebla en vivo, tiles candidatos). Con el toggle apagado no se crea nada: ni buffers, ni
// pipelines, ni lectura de tiles, ni parches guest; desactivar y reiniciar deja solo la clave ini.
#include <math.h>
#include <stdint.h>
#include <string.h>

#include "cfg.h"
#include "host.h"
#include "vk_grass_ring.h"

int vk_grass_ring_wanted(void) {
    static int wanted = -1;
    if (wanted < 0) wanted = cfg_int("TOTK_GRASS_FAR_RING") ? 1 : 0;
    return wanted;
}

void vk_grass_ring_probe(const VkExecJob *j) {
    if (!vk_grass_ring_wanted() || !j) return;
    static uint64_t runs;
    runs++;
    if (runs != 1 && runs % 600 != 0) return;
    // Posicion mundo de camara desde filas view 3x4 (world->view): pos = -R^T * t.
    const float *v = j->cam_view;
    float cam[3] = {0, 0, 0};
    int have_cam = 0;
    for (int i = 0; i < 12; i++) if (v[i] != 0.0f && isfinite(v[i])) have_cam = 1;
    if (have_cam) {
        for (int k = 0; k < 3; k++)
            cam[k] = -(v[k] * v[3] + v[4 + k] * v[7] + v[8 + k] * v[11]);
    }
    rt_log("grass_far_ring probe: run %llu scene %ux%u depth %ux%u znear %.3f zfar %.1f fx_fade %.2f "
           "enclosure %s camera %s%.1f,%.1f,%.1f ring 120-200m debug not drawn (phase1 probe only); "
           "unknown: active scene/TSCB, Y offset, live EnvPalette/fog, candidate tiles",
           (unsigned long long)runs, j->scene.width, j->scene.height, j->depth.width, j->depth.height,
           j->znear, j->pc[2], j->fx_fade, j->encl.use_seq ? "yes" : "no",
           have_cam ? "" : "unknown ", cam[0], cam[1], cam[2]);
}
