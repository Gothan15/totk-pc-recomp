// Run with the host compiler: cc -I runtime tests/clima_check.c -lm. No game assets needed.
// Synthetic skies through clima_classify.h: each weather must win its own scene, and the biome priors
// must not claim snow or ash where the camera is not.
#include <assert.h>
#include <stdio.h>
#include <string.h>

#include "../runtime/clima_classify.h"

static int best(const ClimaProbe *p, const float cam[3], float sol, float flash) {
    float s[VK_CLIMA_N];
    clima_scores(p, cam, sol, flash, s);
    int b = 0;
    for (int i = 1; i < VK_CLIMA_N; i++)
        if (s[i] > s[b]) b = i;
    return b;
}

int main(void) {
    const float campo[3] = {0, 60, 0}, hebra[3] = {-2600, 320, -2600}, volcan[3] = {2300, 400, -2300};
    const float cueva[3] = {0, -300, 0};
    // Clear midday: blue saturated sky, sun visible.
    ClimaProbe claro = {.sky_frac = .4f, .sky_lum = .55f, .sky_sat = .55f, .sky_rgb = {.2f, .45f, .9f},
                        .sun_sky = .9f, .sun_gnd = .8f, .far_frac = .2f, .far_lum = .5f, .gnd_lum = .35f,
                        .gnd_sat = .4f, .contrast = .06f};
    assert(best(&claro, campo, .8f, 0) == VK_CLIMA_DESPEJADO);
    // Rain by day: grey sky, sun hidden.
    ClimaProbe lluvia = {.sky_frac = .4f, .sky_lum = .28f, .sky_sat = .05f, .sky_rgb = {.27f, .28f, .3f},
                         .sun_sky = .1f, .sun_gnd = .15f, .far_frac = .3f, .far_lum = .27f, .gnd_lum = .2f,
                         .gnd_sat = .25f, .contrast = .025f};
    assert(best(&lluvia, campo, .6f, 0) == VK_CLIMA_LLUVIA);
    // The same rain with a lightning flash is a storm.
    assert(best(&lluvia, campo, .6f, .3f) == VK_CLIMA_TORMENTA);
    // Night rain: lifted grey background against a clear night's near-black.
    ClimaProbe noche_lluvia = lluvia;
    noche_lluvia.sky_lum = .045f, noche_lluvia.sky_rgb[0] = noche_lluvia.sky_rgb[1] = noche_lluvia.sky_rgb[2] = .045f;
    noche_lluvia.sun_sky = noche_lluvia.sun_gnd = 0;
    assert(best(&noche_lluvia, campo, -.5f, 0) == VK_CLIMA_LLUVIA);
    ClimaProbe noche_clara = noche_lluvia;
    noche_clara.sky_lum = .004f, noche_clara.sky_sat = .5f;
    assert(best(&noche_clara, campo, -.5f, 0) == VK_CLIMA_DESPEJADO);
    // Snow country under the rain sky: snow wins in Hebra, rain wins in the field.
    ClimaProbe nieve = lluvia;
    nieve.gnd_lum = .6f, nieve.gnd_sat = .08f;
    assert(best(&nieve, hebra, .5f, 0) == VK_CLIMA_NIEVE);
    assert(best(&nieve, campo, .5f, 0) == VK_CLIMA_LLUVIA);
    // Ash only at the volcano, warm dark sky.
    ClimaProbe ceniza = lluvia;
    ceniza.sky_rgb[0] = .32f, ceniza.sky_rgb[2] = .2f;
    assert(best(&ceniza, volcan, .6f, 0) == VK_CLIMA_CENIZA);
    assert(best(&ceniza, campo, .6f, 0) != VK_CLIMA_CENIZA);
    // Fog: flat contrast, far field converged to the sky, sun half visible.
    ClimaProbe niebla = {.sky_frac = .3f, .sky_lum = .4f, .sky_sat = .08f, .sky_rgb = {.38f, .4f, .42f},
                         .sun_sky = .55f, .sun_gnd = .5f, .far_frac = .7f, .far_lum = .4f, .gnd_lum = .3f,
                         .gnd_sat = .2f, .contrast = .004f};
    assert(best(&niebla, campo, .7f, 0) == VK_CLIMA_NIEBLA);
    // No sky in frame (looking down at water): the biome prior alone claims nothing.
    ClimaProbe sin_cielo = {.sky_frac = 0, .sky_lum = 0, .sky_sat = 0, .sun_sky = 0, .sun_gnd = 0,
                            .far_frac = .1f, .far_lum = .1f, .gnd_lum = .3f, .gnd_sat = .3f,
                            .contrast = .06f};
    assert(best(&sin_cielo, hebra, .47f, 0) != VK_CLIMA_NIEVE);
    assert(best(&sin_cielo, volcan, .47f, 0) != VK_CLIMA_CENIZA);
    // Underground: no weather, whatever the picture.
    assert(best(&lluvia, cueva, .6f, 0) == VK_CLIMA_DESPEJADO);
    ClimaProbe tapado = lluvia;
    tapado.covered = .9f;
    assert(best(&tapado, campo, .6f, 0) == VK_CLIMA_DESPEJADO);
    puts("clima_check: ok");
    return 0;
}
