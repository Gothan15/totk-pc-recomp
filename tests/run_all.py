"""Run every test in tests/ through one command, and say what each one needed.

The tests were written to be run one at a time (each header says how). This keeps that layout and adds the two
things it lacked: one entry point, and a report that separates a failure from a test that could not run here.

    python tests/run_all.py                 # the ones that need no game files: fast, safe in a loop
    python tests/run_all.py --all           # also the ones that read game files or a built totk.exe
    python tests/run_all.py --only ncz_test,spin_waits_test
    python tests/run_all.py --list

Each test declares its interpreter (.venv for the lifter, .venv-py314 for the extraction tools) and what it
needs. A need that cannot be met is SKIP with the reason, never a failure: a missing game dump is not a broken
build. Exit is 0 when nothing failed, 1 when something did.

No third-party imports: this runs before any venv is trusted.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
WIN = os.name == 'nt'
MSYS_BIN = Path(r'C:\msys64\ucrt64\bin')     # clang/gcc for flags_check and excl_mt


# The needs that only --all meets: game files, a build, the embeddable Python, a desktop. A compiler (cc) is not one.
GAME_NEEDS = {'exefs', 'exe', 'romfs', 'embed', 'gui'}


def interp(venv):
    """The requested venv, this interpreter if absent, or its standalone base for user-site tests."""
    if venv == 'system':
        return Path(getattr(sys, '_base_executable', None) or sys.executable)
    d = ROOT / venv
    p = d / ('Scripts/python.exe' if WIN else 'bin/python')
    return p if p.exists() else Path(sys.executable)


# name: (venv, needs, args, why the need is there)
#   venv: .venv | .venv-py314 | system (the standalone base interpreter)
#   needs: None | needs joined by '+' (exefs | exe | romfs | embed | gui | cc | cxx | sdl | vma | git | ninja)
#   args: '<cc>', '<cxx>', '<sdl>' (the SDL3 include folder), '<sdl-prefix>' (its parent), '<vma>' (the
#         vk_mem_alloc.h folder), '<exefs>', '<exe>', '<romfs>' and '<out>' (a new folder under build/,
#         for the harnesses that refuse an existing --out) are filled from the needs
#   name: the script below tests/, without .py (diff/simd is tests/diff/simd.py)
# Every script below tests/ is either here or in MANUAL below; tests/source_guards_check.py holds that.
TESTS = {
    # ---- no game files, no build ----
    'flags_check':              ('.venv', 'cc', [], 'compiles the CPU flag helpers with clang'),
    'fpform_check':             ('.venv', 'cc', [], 'compiles the FP helpers in both forms with clang'),
    'vk_fault_report_test':     ('system', 'cc+vkheaders', ['--cc', '<cc>'], 'checks device loss with a mock driver'),
    'excl_mt':                  ('.venv', 'cc', [], 'compiles the threaded exclusive-monitor harness with clang'),
    'check_isa_test':           ('.venv', None, [], ''),
    'build_command_test':       ('.venv', 'ninja', [], 'checks command arguments through Ninja'),
    'compile_budget_test':      ('.venv', None, [], ''),
    'extract_skip_base_romfs_test': ('.venv-py314', None, [], ''),
    'crit_path_test':           ('.venv', None, [], ''),
    'perf_summary_test':        ('.venv', None, [], ''),
    'perf_bench_test':          ('.venv', None, [], ''),
    'fase4_visual_check':       ('.venv', None, [], 'source guards for the phase 4 visual items'),
    'fase3_guard_check':        ('.venv', None, [], 'source guards for the phase 3 switches and defaults'),
    'ao_natural_check': ('.venv', None, [], 'source guards for the natural AO composite'),
    'audio_reverb_check':       ('.venv', None, [], '5.1 reverb routing checks'),
    'gfx_fixes_test':           ('.venv', None, [], 'graphics fixes source checks'),
    'source_guards_check':      ('.venv-py314', None, [], 'the single definitions: channels, ini parser, shapes, ImGui'),
    'pack_shader_cache_test':   ('.venv', None, [], ''),
    'spin_waits_test':          ('.venv', None, [], ''),
    'prof_report_test':         ('.venv', None, [], ''),
    'worktree_test':            ('.venv', None, [], ''),
    'run_game_test':            ('.venv', None, [], ''),
    'installer_test':           ('.venv-py314', None, [], ''),
    'ncz_test':                 ('.venv-py314', None, [], ''),
    'romfs_prompts_test':       ('.venv-py314', None, [], ''),
    'hud_layout_test':          ('.venv-py314', None, [], ''),
    'release_linux_apprun_test': ('system', None, [], ''),
    'exefs_patches_test':       ('.venv', None, [], ''),
    'exefs_plugins_test':       ('.venv', None, [], ''),
    'lift_cache_test':          ('.venv', None, [], ''),
    'ab_summary_test':          ('.venv', None, [], ''),
    'steam_hidden_test':        ('.venv', 'cc', ['--cc', '<cc>'], 'checks Steam Input controller lists'),
    'settings_doc_check':       ('.venv', None, [], ''),
    'ui_text_check':            ('.venv', None, [], ''),
    'mouse_direct_check':       ('.venv', 'cc', ['--cc', '<cc>'], 'compiles its checks with clang'),
    'cheats_vm_check':          ('.venv', 'cc', ['--cc', '<cc>'], 'compiles runtime/cheats.c into a harness with clang'),
    'cursor_art_check':         ('.venv', 'cc', ['--cc', '<cc>'], 'compiles the cursor with zero and pattern stack initialization'),
    'romfs_shapes_check':       ('.venv', 'cc', ['--cc', '<cc>'], 'compiles the production overlay selection helpers'),
    'swapchain_setup_check':    ('system', 'cc', ['--cc', '<cc>'], 'checks partial swapchain setup and recovery'),
    'frame_world_check':        ('.venv', 'cc', ['--cc', '<cc>'], 'compiles the production world-clock player walk'),
    'ipc_probe_check':          ('.venv', 'cc', ['--cc', '<cc>'], 'compiles the IPC probe helpers with forced kernel failures'),
    'sync_ahead_check':         ('.venv', 'cc', ['--cc', '<cc>'], 'compiles the production sync-ahead wait selection'),
    'icon_capture_check':       ('.venv', 'cc', ['--cc', '<cc>'], 'checks inventory icon target history'),
    'grass_writeback_check':    ('.venv', 'cc', ['--cc', '<cc>'], 'compiles the grass map fence write-back with a simulated GPU'),
    'loadwin_pace':             ('.venv', 'cc', ['--cc', '<cc>'], 'compiles the loading window into a harness'),
    'pgo_test':                 ('.venv', None, [], ''),
    'patches_v110_check':       ('.venv', 'cc', [], 'compiles synthetic patch contracts for comparison with Unicorn'),
    'patches_v110_highfps_check': ('.venv', 'cc', [], 'compiles synthetic high-fps contracts for comparison with Unicorn'),
    'patches_v110_lightning_check': ('.venv', 'cc', [], 'compiles synthetic lightning contracts for comparison with Unicorn'),
    'diff/atomic':              ('.venv', 'cc', [], 'compiles generated atomic checks for comparison with Unicorn'),
    'diff/simd':                ('.venv', 'cc', [], 'compiles generated SIMD checks for comparison with Unicorn'),
    'amiibo_directory_check':   ('.venv', 'cxx', ['--cc', '<cxx>'], 'compiles the Amiibo directory code; Linux only, skips elsewhere'),
    'discord_frames_check':     ('.venv', 'cc', ['--cc', '<cc>'], 'compiles the Discord frame parser with in-memory IPC'),
    'removed_plugin_rebuild_check': ('.venv', 'cc', ['--cc', '<cc>'], 'compiles the manual-rebuild predicate'),
    'fcmp_cond_check':          ('.venv', 'cc', [], 'compiles the FCMP condition forms with clang'),
    'tbl_check':                ('.venv', 'cc', [], 'compiles the TBL/TBX forms with clang'),
    'fpslim_check':             ('.venv', 'cc+git', [], 'the base headers come from git history'),
    'input_key_move_test':      ('.venv', 'cc', [], 'compiles the real input map'),
    'input_binding_refresh_test': ('.venv', 'cc', ['--cc', '<cc>', '--out', '<out>'], 'compiles the binding refresh'),
    'input_binding_roundtrip_test': ('.venv', 'cc', ['--cc', '<cc>', '--out', '<out>'], 'compiles the binding parser and writer'),
    'menu_reset_bindings_test': ('.venv', 'cc', ['--cc', '<cc>', '--out', '<out>'], 'compiles the menu reset with cfg/input'),
    'numeric_settings_test':    ('.venv', 'cc', ['--cc', '<cc>', '--out', '<out>'], 'compiles the typed settings readers'),
    'settings_exit_test':       ('.venv', 'cc', ['--cc', '<cc>', '--out', '<out>'], 'compiles the shutdown/config path'),
    'input_capture_backend_test': ('.venv', 'cc+sdl', ['--cc', '<cc>', '--deps', '<sdl>'], 'compiles the capture transitions'),
    'linux_spawn_reap_check':   ('.venv', 'cc+sdl', ['--cc', '<cc>', '--deps', '<sdl-prefix>'],
                                 'compiles the Linux child reaping; Linux only, skips elsewhere'),
    'pipeline_keys_test':       ('.venv', 'cc+vma', ['--cc', '<cc>', '--vma', '<vma>'], 'compiles the pipeline key recorder'),
    'shader_records_test':      ('.venv', 'cc+vma', ['--cc', '<cc>', '--vma', '<vma>'], 'compiles the shader record I/O'),
    'playtime_read_check':      ('.venv', 'cc+sdl', ['--cc', '<cc>', '--deps', '<sdl-prefix>'], 'compiles the playtime preservation check'),
    'probe_child_timeout_check': ('.venv', 'cc+sdl', ['--cc', '<cc>', '--deps', '<sdl-prefix>'], 'compiles the probe-child deadline check'),
    'installer_linux_shortcuts_test': ('.venv-py314', None, [], ''),
    'installer_shortcuts_test': ('.venv-py314', None, [], 'Windows shortcuts; skips elsewhere'),
    'installer_updates_test':   ('.venv-py314', None, [], 'the Setup download and self-update, offline'),
    'recomplauncher_test':      ('.venv-py314', None, [], ''),
    'release_linux_apprun_tool_test': ('system', None, [], ''),
    # ---- read the game or a build ----
    'diff/lift':                ('.venv', 'exefs+cc', ['--exefs', '<exefs>'],
                                 'samples instructions from the game modules; needs an unpacked exefs'),
    'diff/func':                ('.venv', 'exefs+cc', ['--exefs', '<exefs>'],
                                 'lifts whole functions of the game modules; needs an unpacked exefs'),
    'jumptables_check':         ('.venv', 'exefs', ['--exefs', '<exefs>'],
                                 'replays the modules through Unicorn; needs an unpacked exefs'),
    'mods_romfs_check':         ('.venv', 'exe+romfs', ['--exe', '<exe>', '--version', 'v143', '--romfs', '<romfs>'],
                                 'runs the built totk.exe against a mod layout, on the extracted romfs'),
    'installer_e2e':            ('.venv-py314', 'embed', [],
                                 'the release launcher runs installer on the embeddable Python'),
    'installer_gui_test':       ('.venv-py314', 'gui', [],
                                 'drives the installer window; needs an interactive desktop'),
}


# Scripts below tests/ that run_all cannot run for you, and why. They are listed by --list and reported
# as SKIP under --all or --only, never silently absent.
MANUAL = {
    'build_swapchain_fail_layer': 'a builder for the swapchain retirement test, not a test (--cc/--include/--out)',
    'swapchain_retirement_test': 'needs a prepared game folder, the failure layer and an interactive session',
    'swkbd_sdl_check': 'needs a graphical desktop session and SDL3 deps (--cc/--deps)',
}


def load_work_dir():
    """[work] dir from config.local.toml, so a game test finds the extracted files."""
    cfg = ROOT / 'config.local.toml'
    if not cfg.exists():
        return ROOT / 'build'
    try:
        with open(cfg, 'rb') as f:
            d = tomllib.load(f).get('work', {}).get('dir')
        return Path(d) if d else ROOT / 'build'
    except Exception:
        return ROOT / 'build'


def find_exefs():
    work = load_work_dir()
    for c in (work / 'exefs-v143', work / 'extracted' / 'v143' / 'exefs',
              ROOT / 'build' / 'extracted' / 'v143' / 'exefs'):
        if (c / 'main').exists():
            return c
    return None


def find_exe():
    """A built totk[.exe]: the plain v143 tree, else the newest variant (v143-heropath, ...)."""
    name = 'totk.exe' if WIN else 'totk'
    if (ROOT / 'build' / 'v143' / name).exists():
        return ROOT / 'build' / 'v143' / name
    builds = sorted(ROOT.glob('build/v143-*/' + name),
                    key=lambda p: p.stat().st_mtime, reverse=True)
    return builds[0] if builds else None


def find_romfs():
    """The extracted romfs of v143: its index.json names the real file paths."""
    cands = [ROOT / 'build' / 'extracted' / 'v143' / 'romfs', load_work_dir() / 'romfs']
    gui = ROOT / 'build' / 'build_gui.json'         # the GUI builder remembers where it built from
    if gui.exists():
        try:
            r = json.loads(gui.read_text(encoding='utf-8')).get('romfs')
            if r:
                cands.append(Path(r))
        except Exception:
            pass
    for c in cands:
        if (c / 'index.json').exists():
            return c
    return None


def find_embed():
    for c in (ROOT / 'build' / 'py314-embed',):
        if (c / ('python.exe' if WIN else 'bin/python3')).exists():
            return c
    return None


def find_cc():
    """The compiler the differential harness uses: CC, MSYS2 UCRT64, or clang on PATH."""
    cc = os.environ.get('CC')
    if cc:
        found = shutil.which(cc)
        return Path(found) if found else None
    c = MSYS_BIN / 'clang.exe'
    if WIN and c.exists():
        return c
    w = shutil.which('clang')
    return Path(w) if w else None


def find_cxx():
    """The C++ compiler: CXX, MSYS2 UCRT64, or clang++ on PATH."""
    cxx = os.environ.get('CXX')
    if cxx:
        found = shutil.which(cxx)
        return Path(found) if found else None
    c = MSYS_BIN / 'clang++.exe'
    if WIN and c.exists():
        return c
    w = shutil.which('clang++')
    return Path(w) if w else None


def find_header(relative, folders):
    """The first folder holding relative, of the places a checkout or a system keeps it."""
    for folder in folders:
        if (folder / relative).is_file():
            return folder
    return None


def find_sdl():
    """The include folder holding SDL3/SDL.h: the toolchain deps, MSYS2, or the system's."""
    return find_header(Path('SDL3/SDL.h'),
                       [ROOT / 'toolchain' / 'deps-mingw' / 'include', MSYS_BIN.parent / 'include',
                        Path('/usr/include'), Path('/usr/local/include')])


def find_vma():
    """The folder holding vk_mem_alloc.h: toolchain/vma (build_game.py fetches it there), MSYS2, or the system's."""
    return find_header(Path('vk_mem_alloc.h'),
                       [ROOT / 'toolchain' / 'vma', MSYS_BIN.parent / 'include' / 'vma',
                        Path('/usr/include'), Path('/usr/local/include')])


def resolve(needs):
    """({placeholder: what the arg takes}, or the reasons the needs cannot be met here)."""
    if needs is None:
        return {}, None
    vals, missing = {}, []
    for need in needs.split('+'):
        if need == 'exefs':
            p = find_exefs()
            if p is None: missing.append('no unpacked exefs (run tools/extract.py)')
            else: vals['<exefs>'] = str(p)
        elif need == 'exe':
            p = find_exe()
            if p is None: missing.append('no built build/v143/totk' + ('.exe' if WIN else ''))
            else: vals['<exe>'] = str(p)
        elif need == 'romfs':
            p = find_romfs()
            if p is None: missing.append('no extracted romfs index (run tools/extract.py)')
            else: vals['<romfs>'] = str(p)
        elif need == 'embed':
            p = find_embed()
            if p is None: missing.append('no build/py314-embed (tools/make_release.py makes it)')
            else: vals['<embed>'] = str(p)
        elif need == 'cc':
            p = find_cc()
            if p is None: missing.append('no clang (MSYS2 UCRT64 on Windows)')
            else: vals['<cc>'] = str(p)
        elif need == 'cxx':
            p = find_cxx()
            if p is None: missing.append('no clang++ (MSYS2 UCRT64 on Windows)')
            else: vals['<cxx>'] = str(p)
        elif need == 'sdl':
            p = find_sdl()
            if p is None: missing.append('no SDL3 headers (toolchain/deps-mingw, MSYS2 or the system)')
            else: vals['<sdl>'], vals['<sdl-prefix>'] = str(p), str(p.parent)
        elif need == 'vma':
            p = find_vma()
            if p is None: missing.append('no vk_mem_alloc.h (toolchain/vma, MSYS2 or the system)')
            else: vals['<vma>'] = str(p)
        elif need == 'git':
            if not (ROOT / '.git').exists(): missing.append('no git history (a tarball has none)')
        elif need == 'vkheaders':
            if '<cc>' not in vals: continue
            probe = subprocess.run([vals['<cc>'], '-E', '-x', 'c', '-'], capture_output=True,
                                   input=b'#include <vulkan/vulkan_core.h>\n#ifndef VK_EXT_device_fault\n#error old headers\n#endif\n')
            if probe.returncode: missing.append('no Vulkan headers with VK_EXT_device_fault')
        elif need == 'ninja':
            p = MSYS_BIN / 'ninja.exe'
            if not (WIN and p.is_file()):
                found = shutil.which('ninja')
                p = Path(found) if found else None
            if p is None: missing.append('no Ninja on PATH or in MSYS2 UCRT64')
        elif need == 'gui':
            missing.append('drives a window; run it by hand on a desktop session')
        else:
            return {}, f'unknown need {need!r}'
    return vals, ('; '.join(missing) if missing else None)


def run_one(name, all_ok, timeout, verbose):
    if name in MANUAL:
        return 'SKIP', 0.0, MANUAL[name] + '; run it by hand', ''
    venv, needs, args, why = TESTS[name]
    if not (ROOT / 'tests' / f'{name}.py').exists():
        return 'SKIP', 0.0, 'not on this branch', ''
    if needs is not None and not all_ok and set(needs.split('+')) & GAME_NEEDS:
        return 'SKIP', 0.0, f'needs {needs}: {why} (--all)', ''
    value, reason = resolve(needs)
    if reason:
        return 'SKIP', 0.0, reason, ''
    argv = [str(interp(venv)), str(ROOT / 'tests' / f'{name}.py')]
    if '<out>' in args:                         # a folder that does not exist yet, as those harnesses require
        value['<out>'] = str(ROOT / 'build' / 'run-all' / f'{name.replace("/", "-")}-{os.getpid()}-{time.time_ns()}')
    for a in args:                              # fill each placeholder with its need's value
        s = a
        for k, v in value.items():
            s = s.replace(k, v)
        argv.append(s)
    env = dict(os.environ)
    if MSYS_BIN.is_dir():                       # flags_check and excl_mt compile C
        env['PATH'] = str(MSYS_BIN) + os.pathsep + env.get('PATH', '')
    t0 = time.time()
    try:
        r = subprocess.run(argv, cwd=str(ROOT), env=env, capture_output=True,
                           text=True, encoding='utf-8', errors='replace', timeout=timeout)
    except subprocess.TimeoutExpired:
        return 'FAIL', time.time() - t0, f'timed out after {timeout}s', ''
    dt = time.time() - t0
    out = (r.stdout or '') + (r.stderr or '')
    if r.returncode == 0:
        return 'PASS', dt, '', out if verbose else ''
    tail = '\n'.join(out.strip().splitlines()[-12:])
    return 'FAIL', dt, f'exit {r.returncode}', tail


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--all', action='store_true', help='also run the tests that read game files or a build')
    ap.add_argument('--only', help='comma-separated test names')
    ap.add_argument('--list', action='store_true', help='list the tests and their needs')
    ap.add_argument('--timeout', type=int, default=1800, help='per test, seconds (default 1800)')
    ap.add_argument('-v', '--verbose', action='store_true', help='print every test\'s output')
    a = ap.parse_args()

    if a.list:
        for n in TESTS:
            venv, needs, _, why = TESTS[n]
            print(f'{n:38} {venv:12} {needs or "-":12} {why}')
        for n, why in MANUAL.items():
            print(f'{n:38} {"manual":12} {"-":12} {why}')
        return 0

    names = list(TESTS) + (list(MANUAL) if a.all else [])
    if a.only:
        want = [s.strip() for s in a.only.split(',') if s.strip()]
        missing = [w for w in want if w not in TESTS and w not in MANUAL]
        if missing:
            print(f'unknown test(s): {", ".join(missing)}', file=sys.stderr)
            return 2
        names = want

    print(f'{len(names)} test(s), cwd {ROOT}')
    rows, failed = [], 0
    for n in names:
        status, dt, note, out = run_one(n, a.all, a.timeout, a.verbose)
        failed += status == 'FAIL'
        rows.append((n, status, dt, note))
        line = f'  {status:4} {n:38} {dt:6.1f}s'
        print(line + (f'  {note}' if note else ''))
        if out:
            print('\n'.join('       ' + s for s in out.splitlines()))

    print()
    counts = {k: sum(1 for r in rows if r[1] == k) for k in ('PASS', 'FAIL', 'SKIP')}
    print(f'{counts["PASS"]} passed, {counts["FAIL"]} failed, {counts["SKIP"]} skipped')
    if failed:
        print('failed: ' + ', '.join(r[0] for r in rows if r[1] == 'FAIL'))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
