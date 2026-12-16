#pragma once
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
// F9: graba cada frame presentado a MP4 H.264 (540p por defecto), hasta el límite elegido
// (TOTK_VIDEO_RECORD_SECONDS, 20 s por defecto), con txt lateral que
// etiqueta cada frame real/gen/menu. ts_ns es el instante del present en el host (flip_one, justo
// antes de vkQueuePresentKHR), el mismo sello que mide el log "fg present": no el de la sumision
// del blit, que en un par FG sale seguido para gen y real y falseaba los intervalos del txt.
// Nunca bloquea el present: cola acotada, descarte contado.
enum { GFX_VIDEO_REAL = 0, GFX_VIDEO_GEN = 1, GFX_VIDEO_MENU = 2 };   // menu: repeat de la pausa de menu
void gfx_video_toggle(void);
int gfx_video_recording(void);
// Milisegundos desde que F9 arrancó la grabación, capados al límite capturado al empezar; -1 si no
// graba o ya se pidió parar (el HUD REC desaparece al parar, sin esperar a que el codificador cierre el MP4).
int gfx_video_elapsed_ms(void);
// Límite de la grabación en curso en milisegundos; sin grabación, el configurado para la próxima.
int gfx_video_limit_ms(void);
void gfx_video_frame(const uint8_t *rgba, int w, int h, int kind, uint64_t ts_ns);
#ifdef __cplusplus
}
#endif
