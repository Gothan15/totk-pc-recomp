# Hierba lejana host: sonda de modelos originales

Los pinchos debug de la fase 3 quedan retirados: no dibujan ni sirven como
sustituto de la hierba del juego.

Con `grass_far_ring` encendido y reinicio, la sonda lee desde la instalación
del usuario `GrassCross`, `GrassCover` y `TurfCross` (`.bfres.mc`, MCPK) y
las texturas `TexToGo`. Apagado no lee modelos ni deja restos salvo la clave
ini. Sin dibujo todavía.

## Qué ya decodifica

- Contenedor MCPK: cabecera de 12 bytes y frame zstd sin magic. Al
  descomprimir sale el BFRES compacto (GrassCross 7888/12288 bytes,
  GrassCover 7392/8192, TurfCross 7848/12288 en las muestras de la
  instalación de referencia).
- BFRES: FMDL, FVTX y FSHP. Los tres modelos traen 24 vértices y 36
  índices (primitiva triángulos, índices u16). GrassCross: atributos
  `_p0` y `_n0`, formato `0x1505`, stride 12. GrassCover y TurfCross: un
  atributo `_p0`, stride 6. No hay atributo UV: el shader guest lo deriva.
- Sección `FMSH` tras el frame, alineada a 4: `runtime/grass_fmsh.c`
  decodifica índices y vértices reales y la sonda loguea bounds, primer
  vértice, primera normal y primer triángulo. En las muestras los tres
  modelos son un cubo de lado 10 centrado en el origen (`_p0` y `_n0`
  entre -5 y 5 por eje, índices 0..23): la forma de hierba la pone el
  shader guest escalando ese cubo, no la malla.

## Codec FMSH: alcance y atribución

`grass_fmsh.c` es un port a C acotado del decodificador McSharp de
Bladesaw Studios (https://github.com/BladesawStudios/McSharp), revisado
con aprobación expresa. Cubre codecs 0 y 1 y el codec 2 con atributos
raw e índices tipo 0, que es lo que usan estos modelos. Fuera de alcance,
con error explícito en el log: atributos codificados e índices tipo
1/2/3. Validado contra McSharp con las muestras originales fuera del
repo: índices y vértices coinciden byte a byte en los tres modelos.
Sin código del decodificador C++ GPL y sin modelos ni texturas del juego
en el repo.

Licencia de McSharp:

```
MIT License

Copyright (c) 2026 Bladesaw Studios

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Shader guest (GrassShader.sharcb)

Descomprimido con el diccionario `zs.zsdic` de `Pack/ZsDic.pack.zs`, el
`grass.Product.140` trae los tipos `grass_render_grass_cross`,
`grass_render_grass_cover`, `grass_render_turf_cross`,
`grass_render_grass_blade` y `grass_render_turf_blade`, atributos de
instancia `aGrassVtxAttr0..2`, texturas `cTexGrassField`, `cTexTeraGrass`,
`cTexGrassLie`, `cTexGrassMow` y `cTexWindLUT`, y parámetros
`p_grass_wind_swell_*`, `p_grass_wind_detail_*` y `p_grass_lod_color`.
Es decir: el cubo se escala por instancia, se recorta con el alfa de la
textura `TexToGo`, se tiñe con el campo de hierba del terreno y se mueve
con viento swell + detalle. Sin UV en la malla: el shader deriva las
coordenadas de la posición del cubo.

## TXTG decodificado (grass_txtg.c)

Cabecera 0x50 con magic `6PK0`, tabla de superficies (capa, mip) y
tamaños; cada superficie es un frame zstd con bloques en orden
block-linear Tegra. Verificado con las muestras originales:

- `GrassCrossAlb` 256x128, BC3 sRGB, 2 capas idénticas, 9 mips.
  Alfa media 70/255 y 67 % de texels casi transparentes: es la silueta
  del mechón cruzado, no una textura opaca.
- `GrassCoverAlb` 256x256, ASTC 8x8, 1 capa, 9 mips, canales RRRR.
- `GrassBladeAlb` 32x128, BC1, 2 capas distintas, 8 mips.
- `Grass01` 64x64, BC4, 1 capa, 7 mips, canales RRRR.

La sonda loguea formato, capas, mips y estadísticas de alfa BC3.

## Dibujo de mechones (fase 5)

`grass_txtg_bc3_rgba` decodifica GrassCrossAlb a RGBA8 en CPU: deswizzle
block-linear Tegra con `tex_bl_copy` (th=4, verificado con la muestra: la
silueta sale coherente en todo el atlas 256x128) y bloques BC3. La textura
se sube una vez a un buffer y `runtime/shaders/grass_ring.comp` rasteriza
dos planos cruzados por instancia 120-200 m con alpha test de esa silueta,
tinte `grass.extm`, AO raíz-punta, test contra la profundidad lineal,
niebla aproximada y viento suave capado (sin MV por objeto, para que
framegen no desdoble las puntas). Jitter estable rompe la cuadrícula de
instancias. Sin textura legible no se dibuja nada. Apagado no lee modelos
ni texturas ni crea pipeline o buffers.

Pendiente tras la prueba en Legion: extender a 90-320 m con LOD
Cross→Cover (ASTC), niebla EnvPalette en vivo y culling si el coste lo pide.

## Instrumentación guest Near/Far (grass_guest_probe)

Pivote a hierba guest literal: antes de parchear generación hay que medir el
sistema del juego. `grass_guest_probe` (Gráficos, apagado por defecto,
reinicio) es solo lectura y log; no toca generación, shader ni anillo host,
y apagado no deja restos salvo la clave ini.

Cabalga el host call del anillo lejano (`main+0xe77284`): loguea índice,
pares fade de la entrada global `main+0x3a200b70+índice*0x40`, factor LOD de
vista, factor de página, efectivo tras clamp/bypass y distancia derivada
`fade/efectivo`. Cada 600 llamadas vuelca la tabla fade acotada (32
entradas), BSS `main+0x3a6c260..+0x3a6c300` en floats y el censo de draws
candidatos de cubo instanciado (`count=36`, instancias>1: draws, instancias,
máximo e histograma por potencias de dos para ver caps repetidos; candidato,
no confirmado como hierba).

Densidades Near/Far: la función debug `main+0x202dd20` lee 12 tipos por
bando en `this+0x268`/`this+0x388`, stride `0x18`, densidad `+0xc`, pero el
`this` aún no está localizado. La sonda prueba punteros candidatos de
registros y de la cadena global que el constructor usa para la cámara, y
solo loguea si las 24 densidades son finitas y plausibles, marcadas como
candidatas. Sin línea de densidades, el siguiente paso es localizar ese
`this`, no inventarlo.
