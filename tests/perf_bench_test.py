"""tools/perf_bench.py over synthetic logs: route comparison, deltas, warnings.

    python tests/perf_bench_test.py
"""
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MEADOW = """\
cfg: read totk.ini: 40 keys
frametime: 60 s: 3600 frames in 60.0 s, mean 60.0 fps, 1% low 41.0 fps, over 25 ms 30, 50 ms 2, 100 ms 0
frametime: exit: 600 frames in 10.0 s, mean 60.0 fps, 1% low 38.0 fps, over 25 ms 5, 50 ms 0, 100 ms 0
perf: frame 120: interval avg 16.67 ms max 30.0 ms (60.0 fps); render thread blocked: pacing 40% fence 10% drain 0% pipeline build 0% shader xlate 0% texture 0% (astc 0%); pipelines built in background 0, draws skipped pending 0, waited 0, waiting for a shader 0, one-shot waited 0; textures uploaded 0 re-uploaded 0; slowest frame: xlate 0.0 ms texture 0.0 ms (astc 0.0) pipeline 0.0 ms fence 0.0 ms; shaders: 1 keys, 1 translated; render busy avg 5.00 ms; replay avg 8.00 ms; ab 0/60; world 10.0 s; main avg 4.00 ms; workers avg 2.00 ms; per frame: draws 100.0 (of 100.0 seen), passes 10.0, dispatches 5.0, submits 2.0
perf: frame 120: gpu avg 6.00 ms; fence wait per frame: render thread 1.00 ms, other threads 0.50 ms; vram 3000.0 of 6000.0 MiB; ram working set 4000.0 MiB, private 3500.0 MiB; bound: cpu
fx times: ao 2.000/3.000 ms (n=100), niebla 1.000/1.500 ms (n=100), godrays 0.500/0.900 ms (n=50), color real 0.800/1.000 ms (n=100)
fx context: color_preset=natural brightness=0 contrast=100 saturation=100 gamma=1.00 auto_exposure=off speed=50 comp=+0 god_rays=light vol_fog=vanilla ao=xegtao/high strength=100 radius=100 aa=smaa_t2x shadow_far=own_plus water=natural dark_nights=off weather=unknown (no host source; label the route)
perf: slow frame 121: 55.0 ms; blocked pipeline 0.0 xlate 0.0 texture 0.0 astc 0.0 fence 0.0 pacing 0.0
"""

RAIN = """\
cfg: WARNING debug_all = 1: every performance diagnostic on
frametime: 60 s: 2700 frames in 60.0 s, mean 45.0 fps, 1% low 30.0 fps, over 25 ms 90, 50 ms 4, 100 ms 1
perf: frame 120: interval avg 22.22 ms max 44.0 ms (45.0 fps); render thread blocked: pacing 10% fence 20% drain 0% pipeline build 0% shader xlate 0% texture 0% (astc 0%); pipelines built in background 0, draws skipped pending 0, waited 0, waiting for a shader 0, one-shot waited 0; textures uploaded 0 re-uploaded 0; slowest frame: xlate 0.0 ms texture 0.0 ms (astc 0.0) pipeline 0.0 ms fence 0.0 ms; shaders: 1 keys, 1 translated; render busy avg 7.00 ms; replay avg 11.00 ms; ab 0/60; world 10.0 s; main avg 5.00 ms; workers avg 3.00 ms; per frame: draws 120.0 (of 120.0 seen), passes 12.0, dispatches 6.0, submits 2.0
perf: frame 120: gpu avg 9.00 ms; fence wait per frame: render thread 2.00 ms, other threads 0.50 ms; vram 3200.0 of 6000.0 MiB; ram working set 4100.0 MiB, private 3600.0 MiB; bound: gpu
fx times: ao 3.000/4.000 ms (n=100), niebla 2.500/3.000 ms (n=100), color real 0.900/1.100 ms (n=100)
"""


def run(*args):
    return subprocess.run([sys.executable, str(ROOT / 'tools' / 'perf_bench.py'), *args],
                          capture_output=True, text=True)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        meadow = Path(tmp) / 'meadow.log'
        rain = Path(tmp) / 'rain.log'
        empty = Path(tmp) / 'empty.log'
        meadow.write_text(MEADOW, encoding='utf-8')
        rain.write_text(RAIN, encoding='utf-8')
        empty.write_text('cfg: read totk.ini: 1 keys\n', encoding='utf-8')

        result = run('--baseline', f'meadow={meadow}', f'rain={rain}')
        assert result.returncode == 0, result.stderr
        out = result.stdout
        # Drawn fps weighted over both periods; 1% low is the worst period's.
        assert '| meadow | 60.0 | 38.0 | 60.0 | 40 | 8.00 | 5.00 | 6.00 | 30.0 | 1 | cpu 1 |' in out, out
        assert '| rain | 45.0 | 30.0 | 45.0 | 10 | 11.00 | 7.00 | 9.00 | 44.0 | 0 | gpu 1 |' in out, out
        assert 'fx ao ms' in out and 'fx niebla ms' in out and 'fx godrays ms' in out, out
        # Rain ran no godrays: a dash, never a zero.
        rain_row = next(line for line in out.splitlines() if line.startswith('| rain |'))
        assert '| - | 2.500 |' in rain_row, rain_row
        assert 'delta rain vs meadow: fps drawn -15.0, 1% low -8.0, replay ms +3.00, gpu ms +3.00, pacing % -30' in out, out
        assert 'meadow: 2 frametime period(s), frames over 25/50/100 ms: 35/2/0' in out, out
        assert 'meadow context: color_preset=natural' in out and 'weather=unknown' in out, out
        assert 'rain context: no fx context line' in out, out
        assert 'rain: warning: debug_all was on' in result.stderr, result.stderr

        bad = run(f'empty={empty}')
        assert bad.returncode == 1 and 'no frametime and no perf windows' in bad.stderr, bad.stderr
        missing = run(f'gone={tmp}/nope.log')
        assert missing.returncode == 1 and 'cannot read' in missing.stderr, missing.stderr
    print('perf_bench_test: ok')


if __name__ == '__main__':
    main()
