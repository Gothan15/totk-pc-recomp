"""Compare repeatable route runs from game logs, one labelled log per run.

    python tools/perf_bench.py meadow=logs/meadow-1.log town=logs/town-1.log rain=logs/rain-1.log
    python tools/perf_bench.py --baseline meadow-before=old.log meadow-after=new.log

Each log is one run of one fixed route (the same save, start point, camera path and
duration every time; docs/performance.md, "Repeatable route bench"). The label is
the route and run name and is also where weather is recorded: the runtime has no
host-side rain source, so a rain run is a run labelled rain whose log the player
took while it rained, never a value this tool invents.

What is read, all of it lines the runtime already logs:

- `frametime: 60 s:` / `frametime: exit:` (perf.c): drawn fps mean and 1% low per
  period. The table shows the frame-weighted mean fps and the worst period's
  1% low, because a single good period must not hide a bad one.
- `perf: frame ... interval avg ... (N fps); render thread blocked: pacing P% ...
  render busy avg ...; replay avg ...; ab a/b` (TOTK_TRACE=perf, or debug_all):
  window fps weighted by the window's frame count, pacing share, replay and
  render-busy milliseconds, worst window frame.
- `perf: frame ... gpu avg ... bound: X`: GPU milliseconds weighted the same way
  and the bound tally.
- `fx times:` (fx_times = 1): per-effect mean weighted by sample count, and the
  largest max, for AO, fog (niebla), godrays, colour and the rest.
- `fx context:`: the last settings line of the run, printed under the table so two
  runs are only compared when they ran under the same profile.
- `perf: slow frame` count, and a warning when the log ran with debug_all on:
  its numbers carry every diagnostic and do not compare with a normal session.

A metric a log does not carry prints as `-`, never as 0. Exit status is 1 when a
log cannot be read or carries no frametime and no perf window at all.
"""
import re
import statistics
import sys

FRAMETIME = re.compile(
    r'frametime: (?:60 s|exit): (\d+) frames in ([\d.]+) s, mean ([\d.]+) fps, 1% low ([\d.]+) fps, '
    r'over 25 ms (\d+), 50 ms (\d+), 100 ms (\d+)')
PERF = re.compile(
    r'perf: frame \d+: interval avg [\d.]+ ms max ([\d.]+) ms \(([\d.]+) fps\); render thread blocked: '
    r'pacing ([\d.]+)%.*?render busy avg ([\d.]+) ms; replay avg ([\d.]+) ms; ab \d+/(\d+)')
GPU = re.compile(r'perf: frame \d+: gpu avg (?:([\d.]+) ms|n/a).*?bound: (\w+)')
FX = re.compile(r'fx times: (.+)')
FX_ITEM = re.compile(r'([^,]+?) ([\d.]+)/([\d.]+) ms \(n=(\d+)\)')


def weighted(pairs):
    """Frame/sample-weighted mean of (value, weight) pairs, or None when empty."""
    total = sum(w for _, w in pairs)
    return sum(v * w for v, w in pairs) / total if total else None


def read_run(label, path):
    run = {'label': label, 'path': path, 'warnings': []}
    periods, windows, gpu, bound, fx = [], [], [], {}, {}
    slow = 0
    context = None
    with open(path, encoding='utf-8', errors='replace') as log:
        for line in log:
            if 'debug_all = 1' in line:
                run['warnings'].append('debug_all was on: diagnostics inflate these numbers')
            elif m := FRAMETIME.search(line):
                periods.append((int(m[1]), float(m[3]), float(m[4]), int(m[5]), int(m[6]), int(m[7])))
            elif m := PERF.search(line):
                windows.append({'max_ms': float(m[1]), 'fps': float(m[2]), 'pacing': float(m[3]),
                                'render': float(m[4]), 'replay': float(m[5]), 'frames': int(m[6])})
            elif m := GPU.search(line):
                if m[1]:
                    gpu.append(float(m[1]))
                bound[m[2]] = bound.get(m[2], 0) + 1
            elif m := FX.search(line):
                for name, mean, peak, n in FX_ITEM.findall(m[1]):
                    slot = fx.setdefault(name.strip(), {'weighted': [], 'max': 0.0})
                    slot['weighted'].append((float(mean), int(n)))
                    slot['max'] = max(slot['max'], float(peak))
            elif 'fx context:' in line:
                context = line.partition('fx context:')[2].strip()
            elif 'perf: slow frame' in line:
                slow += 1
    if periods:
        run['fps'] = weighted([(mean, frames) for frames, mean, *_ in periods])
        run['low1'] = min(low for _, _, low, *_ in periods)
        run['over'] = tuple(sum(p[i] for p in periods) for i in (3, 4, 5))
        run['periods'] = len(periods)
    if windows:
        run['win_fps'] = weighted([(w['fps'], w['frames']) for w in windows])
        run['pacing'] = weighted([(w['pacing'], w['frames']) for w in windows])
        run['render'] = weighted([(w['render'], w['frames']) for w in windows])
        run['replay'] = weighted([(w['replay'], w['frames']) for w in windows])
        run['max_ms'] = max(w['max_ms'] for w in windows)
    if gpu:
        run['gpu'] = statistics.fmean(gpu)
    run['bound'] = ', '.join(f'{k} {n}' for k, n in sorted(bound.items())) or None
    run['fx'] = {name: (weighted(s['weighted']), s['max']) for name, s in fx.items()}
    run['slow'] = slow
    run['context'] = context
    if not periods:
        run['warnings'].append('no frametime report: drawn fps and 1% low are missing')
    if not windows:
        run['warnings'].append('no perf windows (trace = perf or debug_all): pacing/replay are missing')
    if not fx:
        run['warnings'].append('no fx times (fx_times = 1): effect costs are missing')
    return run


def fmt(value, spec='.1f'):
    return '-' if value is None else format(value, spec)


def main(argv):
    baseline = '--baseline' in argv
    args = [a for a in argv if a != '--baseline']
    if not args or any('=' not in a for a in args):
        sys.exit(__doc__)
    runs = []
    for arg in args:
        label, _, path = arg.partition('=')
        try:
            runs.append(read_run(label, path))
        except OSError as e:
            print(f'{label}: cannot read {path}: {e}', file=sys.stderr)
            return 1
    if any('fps' not in r and 'win_fps' not in r for r in runs):
        for r in runs:
            if 'fps' not in r and 'win_fps' not in r:
                print(f"{r['label']}: no frametime and no perf windows in {r['path']}", file=sys.stderr)
        return 1

    fx_names = sorted({name for r in runs for name in r['fx']})
    head = ['run', 'fps drawn', '1% low', 'fps window', 'pacing %', 'replay ms', 'render ms',
            'gpu ms', 'max frame ms', 'slow', 'bound'] + [f'fx {n} ms' for n in fx_names]
    print('| ' + ' | '.join(head) + ' |')
    print('|' + '---|' * len(head))
    for r in runs:
        row = [r['label'], fmt(r.get('fps')), fmt(r.get('low1')), fmt(r.get('win_fps')),
               fmt(r.get('pacing'), '.0f'), fmt(r.get('replay'), '.2f'), fmt(r.get('render'), '.2f'),
               fmt(r.get('gpu'), '.2f'), fmt(r.get('max_ms')), str(r['slow']), r['bound'] or '-']
        row += [fmt(r['fx'][n][0], '.3f') if n in r['fx'] else '-' for n in fx_names]
        print('| ' + ' | '.join(row) + ' |')
    if baseline and len(runs) > 1:
        base = runs[0]
        print()
        for r in runs[1:]:
            parts = []
            for key, name, spec in (('fps', 'fps drawn', '+.1f'), ('low1', '1% low', '+.1f'),
                                    ('replay', 'replay ms', '+.2f'), ('gpu', 'gpu ms', '+.2f'),
                                    ('pacing', 'pacing %', '+.0f')):
                if r.get(key) is not None and base.get(key) is not None:
                    parts.append(f"{name} {format(r[key] - base[key], spec)}")
            print(f"delta {r['label']} vs {base['label']}: " + (', '.join(parts) or 'nothing comparable'))
    for r in runs:
        if r.get('over'):
            print(f"{r['label']}: {r['periods']} frametime period(s), frames over 25/50/100 ms: "
                  f"{r['over'][0]}/{r['over'][1]}/{r['over'][2]}")
        print(f"{r['label']} context: {r['context'] or 'no fx context line (fx_times off or an older build)'}")
        for w in dict.fromkeys(r['warnings']):
            print(f"{r['label']}: warning: {w}", file=sys.stderr)
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv[1:]))
