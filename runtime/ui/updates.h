#pragma once

namespace updates {
enum Phase { Idle, Checking, Current, Available, Downloading, Failed, Ready };
struct State {
    Phase phase;
    bool preview;
    char version[80], notes[4096];
    int percent;
};
// menu_open: el menú está abierto. La primera comprobación automática se difiere unos segundos desde
// el primer frame (o hasta que el menú se abre, lo que llegue antes): lanzar Python y salir a GitHub
// en el primer frame competía con la carga del juego.
const State& poll(bool menu_open);
void check(bool preview);
void install();
}
