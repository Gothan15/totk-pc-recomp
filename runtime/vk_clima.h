// Shared weather/biome signal (runtime/vk_clima.c): what the weather is doing, for the effects that need it
// (wet surfaces, ambient particles, volumetric fog). The guest exposes no weather state and the EnvPalette
// tables are static per climate and hour, so the signal is inferred from the frame itself -- a GPU probe of
// the lit scene (sky/fog colour, sun visibility, contrast, enclosure) plus the camera's world position for
// the biome -- and classified on the CPU with hysteresis. Consumers read vk_clima_state() from any thread;
// it is a snapshot, a few frames old at worst, and never blocks.
#pragma once

enum VkClima {
    VK_CLIMA_DESPEJADO,   // clear
    VK_CLIMA_NUBLADO,     // overcast, no rain
    VK_CLIMA_LLUVIA,      // rain
    VK_CLIMA_TORMENTA,    // storm (rain with lightning flashes or very dark sky)
    VK_CLIMA_NIEVE,       // snow
    VK_CLIMA_CENIZA,      // ash (Death Mountain)
    VK_CLIMA_NIEBLA,      // fog
    VK_CLIMA_N
};

typedef struct {
    int clima;            // enum VkClima
    float confianza;      // 0..1: how far the winning score sits above the runner-up, after hysteresis
    float intensidad;     // 0..1: strength of the winning weather (rain amount, fog density, snowfall)
    int interior;         // rock overhead or underground: no weather reaches the camera
    int noche;            // the sun is below the horizon
    float cam[3];         // camera world position (metres, game axes: x east, y up, z south)
    float sol_elev;       // sun elevation, -1..1 (y of the world-space direction toward the sun)
    unsigned cambios;     // state changes since start (the log names each one)
} VkClimaState;

// The current snapshot. Before the first probe lands: despejado with confianza 0.
VkClimaState vk_clima_state(void);
// "despejado", "nublado", ... for logs and the menu.
const char *vk_clima_name(int clima);
