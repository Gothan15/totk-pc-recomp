// Grabacion F9: MP4 H.264 (540p por defecto, TOTK_VIDEO_RECORD_RES) con Media Foundation (NVENC si Windows lo ofrece), frames reales,
// generados y repeats de menu etiquetados en un txt lateral. El t_ms de cada frame es su present en el host (flip_one, antes de
// vkQueuePresentKHR), el mismo sello del log "fg present", no la sumision de su blit. Cola acotada en hilo propio: si el codificador
// se atrasa se descartan frames y se cuentan en el txt; el present nunca espera al codificador.
#include "video_record.h"
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <vector>
extern "C" {
#include "cfg.h"
#include "host.h"
#include "platform/platform.h"
}
#ifndef _WIN32
extern "C" void gfx_video_toggle(void) { rt_log("video: F9 recording is Windows-only for now"); }
extern "C" int gfx_video_recording(void) { return 0; }
extern "C" int gfx_video_elapsed_ms(void) { return -1; }
extern "C" void gfx_video_frame(const uint8_t *, int, int, int, uint64_t) {}
#else
#include <windows.h>
#include <mfapi.h>
#include <mfidl.h>
#include <mfreadwrite.h>
#include <mferror.h>
#pragma comment(lib, "mfplat.lib")
#pragma comment(lib, "mfreadwrite.lib")
#pragma comment(lib, "mfuuid.lib")
namespace {
struct Frame { std::vector<uint8_t> rgba; int w, h, kind; uint64_t ts; };   // kind: GFX_VIDEO_* (video_record.h)
std::mutex mu; std::condition_variable cv; std::deque<Frame> queue;
std::thread worker; std::atomic<int> recording{0}; std::atomic<int> stop_req{0};
std::atomic<uint64_t> record_started_ns{0};   // plat_now_ns al pulsar F9, para el HUD REC
uint64_t start_ts = 0, last_ts = 0; long dropped = 0, written = 0, n_real = 0, n_gen = 0, n_menu = 0;
std::string mp4_path, txt_path;
bool mf_ok(HRESULT hr, const char *what) { if (FAILED(hr)) rt_log("video: %s failed (0x%08lx)", what, (unsigned long)hr); return SUCCEEDED(hr); }
void set_attr(IMFMediaType *t, const GUID &k, UINT32 v) { t->SetUINT32(k, v); }
// RGBA -> NV12 BT.601 limitado, el formato de entrada que el encoder H.264 de MF acepta siempre.
void to_nv12(const Frame &f, std::vector<uint8_t> &out) {
    int w = f.w, h = f.h; out.assign((size_t)w * h * 3 / 2, 128);
    for (int y = 0; y < h; y++) for (int x = 0; x < w; x++) {
        const uint8_t *p = &f.rgba[((size_t)y * w + x) * 4];
        int r = p[0], g = p[1], b = p[2];
        out[(size_t)y * w + x] = (uint8_t)(16 + ((66 * r + 129 * g + 25 * b + 128) >> 8));
        if (!(x & 1) && !(y & 1)) {
            size_t uv = (size_t)w * h + (size_t)(y / 2) * w + x;
            out[uv] = (uint8_t)(128 + ((-38 * r - 74 * g + 112 * b + 128) >> 8));
            out[uv + 1] = (uint8_t)(128 + ((112 * r - 94 * g - 18 * b + 128) >> 8));
        }
    }
}
void run(int w, int h) {
    CoInitializeEx(nullptr, COINIT_MULTITHREADED);
    IMFAttributes *attrs = nullptr; IMFSinkWriter *writer = nullptr; DWORD stream = 0;
    FILE *txt = fopen(txt_path.c_str(), "w");
    bool ok = mf_ok(MFStartup(MF_VERSION), "MFStartup");
    if (ok) ok = mf_ok(MFCreateAttributes(&attrs, 1), "attributes");
    if (ok) { attrs->SetUINT32(MF_SINK_WRITER_DISABLE_THROTTLING, TRUE);
        std::wstring wp(mp4_path.begin(), mp4_path.end());
        ok = mf_ok(MFCreateSinkWriterFromURL(wp.c_str(), nullptr, attrs, &writer), "sink writer"); }
    IMFMediaType *out_t = nullptr, *in_t = nullptr;
    if (ok) ok = mf_ok(MFCreateMediaType(&out_t), "out type");
    if (ok) {
        out_t->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
        out_t->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_H264);
        set_attr(out_t, MF_MT_AVG_BITRATE, h >= 720 ? 16000000 : h >= 540 ? 9000000 : 6000000);
        set_attr(out_t, MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
        MFSetAttributeSize(out_t, MF_MT_FRAME_SIZE, w, h);
        MFSetAttributeRatio(out_t, MF_MT_FRAME_RATE, 120, 1);
        MFSetAttributeRatio(out_t, MF_MT_PIXEL_ASPECT_RATIO, 1, 1);
        ok = mf_ok(writer->AddStream(out_t, &stream), "add stream");
    }
    if (ok) ok = mf_ok(MFCreateMediaType(&in_t), "in type");
    if (ok) {
        in_t->SetGUID(MF_MT_MAJOR_TYPE, MFMediaType_Video);
        in_t->SetGUID(MF_MT_SUBTYPE, MFVideoFormat_NV12);
        set_attr(in_t, MF_MT_INTERLACE_MODE, MFVideoInterlace_Progressive);
        MFSetAttributeSize(in_t, MF_MT_FRAME_SIZE, w, h);
        MFSetAttributeRatio(in_t, MF_MT_FRAME_RATE, 120, 1);
        MFSetAttributeRatio(in_t, MF_MT_PIXEL_ASPECT_RATIO, 1, 1);
        ok = mf_ok(writer->SetInputMediaType(stream, in_t, nullptr), "input type");
    }
    if (ok) ok = mf_ok(writer->BeginWriting(), "begin writing");
    if (txt) fprintf(txt, "# totk video %dx%d; frame tipo t_ms (t_ms = present en el host, vkQueuePresentKHR, como el log fg present; "
                     "real=frame del juego, gen=generado FG, menu=repeat de la pausa de menu)\n", w, h);
    std::vector<uint8_t> nv12;
    while (ok) {
        Frame f; { std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [] { return stop_req || !queue.empty(); });
            if (queue.empty()) break;
            f = std::move(queue.front()); queue.pop_front(); }
        if (f.w != w || f.h != h) { dropped++; continue; }
        to_nv12(f, nv12);
        IMFMediaBuffer *buf = nullptr; IMFSample *sample = nullptr;
        if (!mf_ok(MFCreateMemoryBuffer((DWORD)nv12.size(), &buf), "buffer")) break;
        BYTE *dst = nullptr; DWORD cap = 0;
        if (SUCCEEDED(buf->Lock(&dst, &cap, nullptr))) { memcpy(dst, nv12.data(), nv12.size()); buf->Unlock(); }
        buf->SetCurrentLength((DWORD)nv12.size());
        MFCreateSample(&sample); sample->AddBuffer(buf);
        LONGLONG t100 = (LONGLONG)((f.ts - start_ts) / 100);   // ns -> unidades de 100 ns
        sample->SetSampleTime(t100); sample->SetSampleDuration(10000000 / 120);
        if (!mf_ok(writer->WriteSample(stream, sample), "write sample")) { sample->Release(); buf->Release(); break; }
        const char *tipo = f.kind == GFX_VIDEO_GEN ? "gen" : f.kind == GFX_VIDEO_MENU ? "menu" : "real";
        if (txt) fprintf(txt, "%ld %s %.2f\n", written, tipo, (double)(f.ts - start_ts) / 1e6);
        written++; n_real += f.kind == GFX_VIDEO_REAL, n_gen += f.kind == GFX_VIDEO_GEN, n_menu += f.kind == GFX_VIDEO_MENU; sample->Release(); buf->Release();
    }
    if (writer && ok) mf_ok(writer->Finalize(), "finalize");
    if (txt) { fprintf(txt, "# escritos %ld (real %ld gen %ld menu %ld) descartados %ld\n", written, n_real, n_gen, n_menu, dropped); fclose(txt); }
    rt_log("video: %s (%ld frames, %ld dropped) + %s", mp4_path.c_str(), written, dropped, txt_path.c_str());
    if (in_t) in_t->Release(); if (out_t) out_t->Release();
    if (writer) writer->Release(); if (attrs) attrs->Release();
    MFShutdown(); CoUninitialize();
    recording = 0;
    record_started_ns = 0;
}
}  // namespace
extern "C" int gfx_video_recording(void) { return recording.load(); }
extern "C" int gfx_video_elapsed_ms(void) {
    uint64_t started = record_started_ns.load();
    if (!recording.load() || stop_req.load() || !started) return -1;
    uint64_t ms = (plat_now_ns() - started) / 1000000ull;
    return ms > 20000 ? 20000 : (int)ms;
}
extern "C" void gfx_video_toggle(void) {
    if (!cfg_bool("TOTK_VIDEO_RECORD")) return;
    if (recording) { stop_req = 1; cv.notify_all(); if (worker.joinable()) worker.detach(); return; }
    char dir[PLAT_PATH_MAX]; int len = plat_exe_path(dir, sizeof dir - 16);
    char *cut = len ? plat_last_sep(dir) : nullptr;
    if (cut) strcpy(cut + 1, "capturas"); else snprintf(dir, sizeof dir, "capturas");
    plat_file_mkdir_p(dir);
    struct tm tm; plat_local_time(&tm);
    char base[PLAT_PATH_MAX];
    snprintf(base, sizeof base, "%s/totk-video-%04d%02d%02d-%02d%02d%02d", dir, tm.tm_year + 1900, tm.tm_mon + 1,
             tm.tm_mday, tm.tm_hour, tm.tm_min, tm.tm_sec);
    mp4_path = std::string(base) + ".mp4"; txt_path = std::string(base) + ".txt";
    { std::lock_guard<std::mutex> lk(mu); queue.clear(); }
    dropped = written = n_real = n_gen = n_menu = 0; start_ts = last_ts = 0; stop_req = 0; recording = 1;
    record_started_ns = plat_now_ns();
    rt_log("video: recording started (F9 stops, max 20 s) -> %s", mp4_path.c_str());
}
extern "C" void gfx_video_frame(const uint8_t *rgba, int w, int h, int kind, uint64_t ts_ns) {
    if (!recording) return;
    // Los presents salen en orden de sumision, asi que el sello ya es monotono; el suelo solo cubre el
    // respaldo de un frame recogido sin flip (apagado/reconstruccion), para que el MP4 no reciba tiempos hacia atras.
    if (ts_ns < last_ts) ts_ns = last_ts;
    last_ts = ts_ns;
    if (!start_ts) { start_ts = ts_ns; worker = std::thread(run, w, h); }
    if (ts_ns - start_ts > 20000000000ull) { gfx_video_toggle(); return; }
    Frame f; f.w = w; f.h = h; f.kind = kind; f.ts = ts_ns;
    f.rgba.assign(rgba, rgba + (size_t)w * h * 4);
    { std::lock_guard<std::mutex> lk(mu);
      if (queue.size() >= 12) { dropped++; return; }
      queue.push_back(std::move(f)); }
    cv.notify_one();
}
#endif
