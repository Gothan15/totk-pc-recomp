#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// F9: graba cada frame presentado (real y generado) a MP4 720p H.264, max 20 s, con txt lateral
// que etiqueta cada frame real/generado. Nunca bloquea el present: cola acotada, descarte contado.
void gfx_video_toggle(void);
int gfx_video_recording(void);
void gfx_video_frame(const uint8_t *rgba, int w, int h, int generated, uint64_t ts_ns);
#ifdef __cplusplus
}
#endif
