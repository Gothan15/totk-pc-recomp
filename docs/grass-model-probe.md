# Hierba lejana host: sonda de modelos originales

Los pinchos debug de la fase 3 quedan retirados: no dibujan ni sirven como
sustituto de la hierba del juego.

Con `grass_far_ring` encendido y reinicio, la sonda lee desde la instalación
del usuario `GrassCross`, `GrassCover` y `TurfCross` (`.bfres.mc`, MCPK) y
las texturas `TexToGo`. Apagado no lee modelos ni deja restos salvo la clave
ini. Sin dibujo todavía.

## Qué ya decodifica

- Contenedor MCPK: cabecera de 12 bytes y frame zstd sin magic. Al
  anteponer el magic estándar y descomprimir sale el BFRES compacto
  (GrassCross 7888/12288 bytes, GrassCover 7392/8192, TurfCross 7848/12288
  en las muestras de la instalación de referencia).
- BFRES: FMDL, FVTX y FSHP. Los tres modelos traen 24 vértices y 36
  índices (primitiva triángulos, índices u16). GrassCross: atributos
  `_p0` y `_n0`, formato `0x1505`, stride 12. GrassCover y TurfCross: un
  atributo `_p0`, stride 6. No hay atributo UV: el shader guest lo deriva.
- La sección `FMSH`, cruda tras el frame zstd, guarda la geometría
  codificada; el tamaño descomprimido MCPK incluye su expansión.

Formato contrastado con la documentación pública de McSharp (Bladesaw
Studios, MIT). Este parser es propio: sin código de ese proyecto ni del
decodificador C++ GPL, y sin modelos ni texturas del juego en el repo.

## Bloqueo exacto

Falta el codec de geometría FMSH (tipo 2 de Nintendo: entropía sobre
índices y atributos). Sin él no hay posiciones, normales ni bounds reales,
y no se sustituye por geometría inventada. Portar el decodificador completo
desde la referencia MIT es la siguiente fase; la fuente externa debe
revisarse antes de copiar o derivar código de ella.
