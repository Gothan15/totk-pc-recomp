"""Command line: python -m installer --base FILE --update FILE --keys FILE --lang CODE --dest DIR [--firmware DIR]
                                     [--root DIR] [--temp DIR] [--verify] [--dlss] [--fsr]

A first install needs every option. --firmware names the Switch firmware folder (an unpacked firmware or an emulator's
Contents/registered); the setup extracts the system shared fonts from it when the language is Chinese, Korean or
Traditional Chinese. On a folder with totk-install.json (resume after a cancel or failure, or update with a newer
release) only --dest is needed. A run that was cancelled, failed or killed leaves a journal in that file and
the recorded release unmoved, so the next run detects the half-updated folder, verifies every kept step's
output in full and redoes what does not check out. A folder whose totk-install.json was lost or corrupted but
whose files are an installation (romfs/, exefs/, the game) is recognised by them: the unreadable record is
moved aside, the extraction is adopted only if its full hash verifies, and everything else is rebuilt from
zero, keeping mods, saves and totk.ini. On such a folder --lang defaults to the current totk.ini choice (including automatic selection) or the recorded language, and the game files are needed only when the
extraction has to run again. Prints JSON events on stdout (events.py). Exit code: 0 done, 1 failed, 2 bad command
line, 3 cancelled (Ctrl+C or Ctrl+Break).

--dlss downloads NVIDIA's DLSS library (nvngx_dlss.dll) from NVIDIA's DLSS SDK repository into the install folder on
Windows with an NVIDIA RTX GPU (steps.py, Dlss). --fsr downloads AMD's FSR loader and upscaler
(amd_fidelityfx_loader_vk.dll, amd_fidelityfx_upscaler_vk.dll) from AMD's FSR SDK repository into the install folder on
Windows, for scene_upscaler = fsr4; the libraries decide which GPUs get FSR 4 (steps.py, Fsr).
"""
import argparse
import signal
import sys
import time
from pathlib import Path

from . import layout as layouts
from . import state as statefile
from .events import Reporter
from .runner import Context, run_steps
from .steps import (adopt_old_temp, all_steps, extraction_adoptable, installed_version,
                    looks_like_install, migrate_state)

EXIT = {'ok': 0, 'failed': 1, 'cancelled': 3}


class Parser(argparse.ArgumentParser):
    def error(self, message):
        Reporter().error('cli.usage', {'detail': message})
        sys.exit(2)


def cancel(signum, frame):
    raise KeyboardInterrupt


def main(argv=None):
    ap = Parser(prog='python -m installer', description=__doc__.splitlines()[0])
    ap.add_argument('--base', type=Path, help='base game, XCI or NSP (or NSZ, XCZ: unpacked first)')
    ap.add_argument('--update', type=Path, help='the update NSP or NSZ: 1.1.0, 1.2.1 or 1.4.3')
    ap.add_argument('--keys', type=Path, help='prod.keys')
    ap.add_argument('--firmware', type=Path, help='Switch firmware folder (Contents/registered) for the shared fonts '
                                                   'of Chinese, Korean and Traditional Chinese text')
    ap.add_argument('--lang', help='game language, auto or a Switch language code (en-US, en-GB, ja, de, ru, ...)')
    ap.add_argument('--dest', type=Path, required=True, help='install folder')
    ap.add_argument('--root', type=Path, help='release folder or repository (default: the folder above installer/)')
    ap.add_argument('--temp', type=Path, help='temp folder (default: build-cache/work in the install folder on Windows, '
                                              '.setup-temp there on Linux, build/install-temp in a repository)')
    ap.add_argument('--verify', action='store_true', help='hash every kept file, also those this release made')
    ap.add_argument('--dlss', action='store_true', help="download NVIDIA's nvngx_dlss.dll (NVIDIA RTX SDK license) next "
                                                      'to the game, for dlaa and the DLSS modes')
    ap.add_argument('--fsr', action='store_true', help="download AMD's FSR loader and upscaler DLLs (AMD FSR SDK "
                                                     'license) next to the game, for scene_upscaler = fsr4')
    args = ap.parse_args(argv)

    # The window cancels with Ctrl+Break to the installer's process group (CREATE_NEW_PROCESS_GROUP), which also reaches
    # the tools it runs; Python's default for it ends the process without recording anything.
    for name in ('SIGBREAK', 'SIGTERM'):
        if hasattr(signal, name):
            signal.signal(getattr(signal, name), cancel)
    layout = layouts.find(args.root)
    dest = args.dest.resolve()
    temp = layouts.temp_for(layout, dest, args.temp)
    adopted = adopt_old_temp(layout, dest, temp)
    log = temp / 'logs' / time.strftime('install-%Y%m%d-%H%M%S.log')
    rep = Reporter(log_path=log, defer_log=True)
    if adopted:
        rep.log(adopted)
    t0 = time.monotonic()
    try:
        rep.log(f'setup: release {layout.release} from {layout.root}, dest {dest}, temp {temp}, '
                f'log {log}, verify {"on" if args.verify else "off"}, '
                f'dlss {"on" if args.dlss else "off"}, fsr {"on" if args.fsr else "off"}')
        recovered = None
        try:
            state = statefile.load(dest)
        except statefile.StateError as e:
            # A record a newer installer wrote is never touched. An unreadable one over a folder that is
            # recognisably an installation is moved aside and the state rebuilt from zero: the extraction
            # is adopted only when it verifies (steps.Check/Extract), everything else runs again, and the
            # player's mods, saves and totk.ini stay. Anything else keeps the old error.
            if e.id != 'state.unreadable' or not looks_like_install(dest):
                rep.error(e.id, {'path': str(e.path)})
                rep.emit('end', result='failed', seconds=round(time.monotonic() - t0, 1))
                return 1
            aside = statefile.quarantine(dest)
            if aside is None:
                rep.error(e.id, {'path': str(e.path)})
                rep.emit('end', result='failed', seconds=round(time.monotonic() - t0, 1))
                return 1
            state = statefile.empty('')
            recovered = (f'totk-install.json was unreadable and was moved to {aside.name}; '
                         f'the installation in {dest} is rebuilt from zero over its verified extraction')
            rep.log(f'recovery: {recovered}')
        if state is None and looks_like_install(dest):
            state = statefile.empty('')
            recovered = (f'no totk-install.json in {dest}, but its files are an installation; '
                         f'it is rebuilt from zero over its verified extraction')
            rep.log(f'recovery: {recovered}')
        if state is not None:
            rep.log(f'state: recorded release {state.get("release") or "none"}, '
                    f'game {state.get("version") or "unknown"}, '
                    f'steps recorded {", ".join(sorted(state.get("steps") or {})) or "none"}'
                    + (f', interrupted run journal {state["run"]}' if state.get('run') else ''))
            if recovered and not extraction_adoptable(dest):
                rep.log('recovery: the extraction in the folder does not verify cheaply; '
                        'the game files will be asked for and it will be extracted again')
        if recovered and state is not None and not state.get('version'):
            # Name the installed game version before any step key is fingerprinted for it.
            version = installed_version(dest)
            if version:
                state['version'] = version
                rep.log(f'recovery: the installed game is {version}')
        ctx = Context(layout, dest, temp, rep, args, state=state, verify=args.verify)
        ctx.recovered = recovered
        migrate_state(ctx)
        steps = all_steps()
        rep.emit('start', release=layout.release, mode=ctx.mode, dev=layout.dev, dest=str(dest), log=str(log),
                 steps=[s.id for s in steps])
        if recovered:
            rep.warning('state.recovered', path=str(dest / statefile.NAME))
        result = run_steps(steps, ctx)
        rep.emit('end', result=result, seconds=round(time.monotonic() - t0, 1))
        return EXIT[result]
    finally:
        rep.close()
