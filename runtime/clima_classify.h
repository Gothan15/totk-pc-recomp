// The weather classifier (runtime/vk_clima.c): pure scoring over the probe's sixteen numbers plus the
// camera's world position and the sun's elevation, kept apart from the Vulkan plumbing so tests/clima_check.c
// can drive it with synthetic skies. Scores are 0..1 per weather; vk_clima.c smooths them over time and
// applies hysteresis, this header only says what one probe looks like.
//
// What the signals can and cannot tell apart, honestly:
//   - Rain by day is the strong case: grey desaturated sky/fog colour with the game's sun visibility low.
//   - Night rain is weaker: the background colour lifts and greys against a clear night's near-black blue,
//     but a cloudy dry night looks similar, so confianza stays modest.
//   - Snow needs the biome prior (Hebra, high peaks) plus bright low-saturation ground; image alone cannot
//     separate snowfall from rain under a grey sky.
//   - Ash is mostly the Death Mountain prior with a warm dark sky; away from the volcano it is never claimed.
//   - Fog is flattened contrast with the far field converged to the sky colour at moderate sun visibility.
//   - Storm is rain plus lightning: luminance spikes between probes, or a sky far darker than plain rain.
#pragma once

#include <math.h>

#include "vk_clima.h"

typedef struct {
    float sky_frac, sky_lum, sky_sat, sky_rgb[3];
    float sun_sky, sun_gnd;          // sun visibility means; -1 when the lighting target was missing
    float far_frac, far_lum, far_sat;
    float gnd_lum, gnd_sat, contrast, covered;
} ClimaProbe;

static inline float clima_clamp01(float v) { return v < 0.0f ? 0.0f : v > 1.0f ? 1.0f : v; }
static inline float clima_smooth(float a, float b, float v) {
    float t = clima_clamp01((v - a) / (b - a));
    return t * t * (3.0f - 2.0f * t);
}

// Biome priors from the camera's world position (game axes: x east, y up, z south; the map spans roughly
// x -5000..5000, z -4000..4000, surface y 0..800, the Depths below -100). Approximate boxes, deliberately
// generous: they only tilt scores the image already supports, never decide alone.
static inline float clima_prior_nieve(const float cam[3]) {
    float hebra = clima_smooth(-900.0f, -1600.0f, cam[0]) * clima_smooth(-600.0f, -1400.0f, cam[2]);
    float alto = clima_smooth(280.0f, 420.0f, cam[1]);   // high peaks carry snow in any region
    return fmaxf(hebra, alto * 0.8f);
}
static inline float clima_prior_ceniza(const float cam[3]) {
    float dx = cam[0] - 2300.0f, dz = cam[2] + 2300.0f;   // Death Mountain, north-east
    float d = sqrtf(dx * dx + dz * dz);
    return clima_smooth(1500.0f, 800.0f, d);
}

// Scores one probe into out[VK_CLIMA_N]. flash is the sky luminance jump since the last probe (lightning).
// interior (rock overhead or underground) zeroes every weather but despejado: no weather reaches the camera,
// and consumers that soak or spawn must see dry calm, with the interior flag saying why.
static inline void clima_scores(const ClimaProbe *p, const float cam[3], float sol_elev, float flash,
                                float out[VK_CLIMA_N]) {
    for (int i = 0; i < VK_CLIMA_N; i++) out[i] = 0.0f;
    int interior = p->covered > 0.6f || cam[1] < -50.0f;
    if (interior) {
        out[VK_CLIMA_DESPEJADO] = 1.0f;
        return;
    }
    int noche = sol_elev < -0.02f;
    float vis = p->sun_sky >= 0.0f ? p->sun_sky : 0.5f;
    float grey = 1.0f - clima_smooth(0.10f, 0.32f, p->sky_sat);
    float lit = clima_smooth(0.02f, 0.10f, p->sky_lum) * (1.0f - clima_smooth(0.9f, 2.4f, p->sky_lum));
    float dimmed = 1.0f - clima_smooth(0.30f, 0.70f, vis);
    float sky_seen = clima_smooth(0.02f, 0.10f, p->sky_frac);
    // Clear: saturated sky or the sun plainly visible. At night, a near-black blue background.
    out[VK_CLIMA_DESPEJADO] = noche ? clima_smooth(0.25f, 0.05f, p->sky_lum) * (0.4f + 0.6f * (1.0f - grey))
                                    : fmaxf(clima_smooth(0.25f, 0.45f, p->sky_sat), clima_smooth(0.55f, 0.85f, vis)) *
                                          (0.35f + 0.65f * sky_seen);
    // Overcast: grey and dimmed but not the full rain signature.
    out[VK_CLIMA_NUBLADO] = grey * lit * (0.3f + 0.45f * dimmed) * sky_seen * (noche ? 0.7f : 1.0f);
    // Rain: the wet surfaces' proxy, plus the night variant (lifted grey background).
    float lluvia_dia = grey * lit * (0.25f + 0.75f * dimmed) * sky_seen;
    float lluvia_noche = grey * clima_smooth(0.015f, 0.06f, p->sky_lum) * (1.0f - clima_smooth(0.25f, 0.6f, p->sky_lum)) *
                         sky_seen * 0.75f;
    out[VK_CLIMA_LLUVIA] = noche ? lluvia_noche : lluvia_dia;
    // Storm: rain with flashes, or rain under a sky much darker than plain rain at midday.
    float oscuro = sol_elev > 0.35f ? clima_smooth(0.22f, 0.08f, p->sky_lum) : 0.0f;
    out[VK_CLIMA_TORMENTA] = out[VK_CLIMA_LLUVIA] * fmaxf(clima_smooth(0.05f, 0.25f, flash), oscuro * 0.8f);
    if (out[VK_CLIMA_TORMENTA] > 0.05f) out[VK_CLIMA_LLUVIA] *= 0.55f;
    // Snow: biome prior, bright desaturated ground, grey sky; the image alone never claims it.
    float suelo_claro = clima_smooth(0.25f, 0.55f, p->gnd_lum) * (1.0f - clima_smooth(0.15f, 0.35f, p->gnd_sat));
    // Snow and ash also need sky actually in frame: with no sky seen (looking down at a lake,
    // a menu, a wall) sky_sat reads 0, grey reads 1, and the biome prior alone used to claim
    // snow at confianza 0.10 in Hebra under a clear sunset.
    float cielo = sky_seen * (noche ? clima_smooth(0.008f, 0.04f, p->sky_lum) : lit);
    out[VK_CLIMA_NIEVE] = clima_prior_nieve(cam) * fmaxf(suelo_claro, grey * 0.7f) * cielo * (noche ? 0.85f : 1.0f);
    if (out[VK_CLIMA_NIEVE] > 0.05f) out[VK_CLIMA_LLUVIA] *= 0.45f;   // in snow country the grey sky is snow first
    // Ash: volcano prior and a warm, dark, desaturated sky.
    float calido = clima_smooth(0.0f, 0.05f, p->sky_rgb[0] - p->sky_rgb[2]);
    out[VK_CLIMA_CENIZA] = clima_prior_ceniza(cam) * grey * fmaxf(calido, 0.35f) * cielo * (noche ? 0.8f : 1.0f);
    // Fog: contrast flattened and the far field converged to the sky colour, sun not fully hidden.
    float convergencia = 1.0f - clima_smooth(0.03f, 0.18f, fabsf(p->far_lum - p->sky_lum));
    float plano = 1.0f - clima_smooth(0.01f, 0.05f, p->contrast);
    out[VK_CLIMA_NIEBLA] = plano * convergencia * clima_smooth(0.15f, 0.45f, p->far_frac) *
                           (noche ? 0.8f : 0.45f + 0.55f * (1.0f - dimmed));
}
