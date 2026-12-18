# Hierba lejana host: sonda de modelos originales

Los pinchos debug de la fase 3 quedan retirados: no dibujan ni sirven como
sustituto de la hierba del juego.

Con `grass_far_ring` encendido y reinicio, la sonda lee desde la instalación
del usuario `GrassCross`, `GrassCover` y `TurfCross` (`.bfres.mc`, MCPK) y
las texturas `TexToGo`, y loguea cabecera MCPK, versión, tamaño descomprimido
y magic TXTG. Apagado no lee modelos ni deja restos salvo la clave ini.

## Bloqueo exacto

La cabecera MCPK sigue el formato documentado por McSharp/MeshCodecSharp
(Bladesaw Studios, MIT): magic, versión y tamaño descomprimido en `flags`.
El decodificador completo son unas 8.200 líneas C# (codec de índices,
vértices y atributos, más zstd adaptado); portarlo a C es la siguiente fase
y no se sustituye por geometría inventada. No se enlaza el decodificador C++
GPL ni se redistribuyen modelos o texturas del juego en este repo.
