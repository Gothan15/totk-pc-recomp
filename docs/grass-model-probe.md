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

## Siguiente bloqueo

Ya hay geometría real, pero es un cubo: pintar la hierba del juego exige
replicar lo que hace su shader con ese cubo (escala por instancia, textura
alpha `TexToGo`, tinte y viento), no solo instanciar la malla. Eso y el
formato TXTG son la siguiente fase.
