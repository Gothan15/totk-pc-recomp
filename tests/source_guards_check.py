"""Source guards for the single definitions: channels, the totk.ini parser, the shapes table, ImGui.

    python tests/source_guards_check.py

Each of these was once defined in several places and the copies drifted (the in-game checker did not
know the rerun2 channel at all). The definition now lives in one place per language boundary, and this
check fails when a copy grows back or the Python copy of the shapes table stops matching the C one.
No game files, no build.
"""
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from installer import channels, ini, screens, selfupdate, updates  # noqa: E402

problems = []


def check(cond, what):
    if not cond:
        problems.append(what)


def read(rel):
    return (ROOT / rel).read_text(encoding='utf-8')


# ---- channels: installer/channels.py is the only list, and every reader takes it from there
check(updates.BRANCHES == channels.CHANNELS, 'updates.BRANCHES is not channels.CHANNELS')
check(selfupdate.CANALES == channels.CHANNELS, 'selfupdate.CANALES is not channels.CHANNELS')
spec = importlib.util.spec_from_file_location('make_partes', ROOT / 'tools' / 'make_partes.py')
make_partes = importlib.util.module_from_spec(spec)
spec.loader.exec_module(make_partes)
check(make_partes.CANALES == channels.CHANNELS, 'make_partes.CANALES is not channels.CHANNELS')
check(channels.STABLE in channels.CHANNELS and channels.STABLE not in channels.PRERELEASE_CHANNELS,
      'the stable channel is also a prerelease channel')
for canal in channels.CHANNELS:
    check(channels.parse_tag(f'{canal}-2026-12-15-1909') == (canal, (2026, 12, 15, 1909)),
          f'parse_tag does not read a {canal} tag')
    check(selfupdate.pre_release_default(canal) == (canal in channels.PRERELEASE_CHANNELS),
          f'pre_release_default({canal}) disagrees with PRERELEASE_CHANNELS')
check(channels.parse_tag('feature-2026-12-15-1909') is None, 'parse_tag reads a non-channel tag')
check(channels.parse_tag('rerun2-2026-12-15') is None, 'parse_tag reads a dateless tag')
# A hardcoded channel tuple or tag alternation anywhere else is a second definition growing back.
hardcoded = re.compile(r"""['"](?:rerun2|rerun)['"]\s*,\s*['"](?:rerun|dev|main)['"]|\(rerun2\|rerun\|""")
for rel in [f'installer/{p.name}' for p in sorted((ROOT / 'installer').glob('*.py'))] + ['tools/make_partes.py']:
    if rel != 'installer/channels.py':
        check(not hardcoded.search(read(rel)), f'{rel} hardcodes the channel list again')

# ---- totk.ini: installer/ini.py ini_value/ini_values, as runtime/cfg.c cfg_load reads it
text = '[language]\nlang = de\n# lang = fr\n; lang = it\nTOTK_LANG = "es"\nlang =\n'
check(ini.ini_value(text, 'lang') == 'es', 'ini_value: prefix, quotes, comments or the empty line won')
check(ini.get_language(text) == 'es', 'get_language disagrees with ini_value')
check(ini.ini_value('prompts = pc # comment', 'prompts') == 'pc # comment',
      'ini_value strips a trailing comment cfg.c keeps')
check(ini.ini_value('\ufeffoutput_res = 2560x1080', 'TOTK_OUTPUT_RES') == '2560x1080',
      'ini_value misses a BOM or a prefixed name')
check(ini.ini_values('bind_A = key:f\nTOTK_BIND_A = key:default\nbind_b =') == {'BIND_A': 'key:default'},
      'ini_values: the last nonempty bind_ line did not win')
check(screens.ini_value is ini.ini_value, 'screens.ini_value is not the one parser')
check('ini_values' in read('tools/button_icons.py'), 'button_icons.py no longer reads binds through ini_values')
check('ini_value' in read('tools/pack_shader_cache.py'),
      'pack_shader_cache.py no longer reads its settings through ini_value')

# ---- shapes: runtime/cfg.h CFG_SHAPED_SIZES, expanded by cfg.c and menu.cpp, copied by screens.py
cfg_h = read('runtime/cfg.h')
macro = re.search(r'#define CFG_SHAPED_SIZES\(X\)(.*?)\n\n', cfg_h, re.S)
check(macro is not None, 'cfg.h has no CFG_SHAPED_SIZES table')
shaped = [f'{w}x{h}' for w, h in re.findall(r'X\((\d+),\s*(\d+)\)', macro.group(1))] if macro else []
check(tuple(shaped) == screens.ASPECT_SIZES,
      f'screens.ASPECT_SIZES drifted from cfg.h CFG_SHAPED_SIZES: {shaped} vs {list(screens.ASPECT_SIZES)}')
check('CFG_SHAPED_SIZES(SHAPED_ROW)' in read('runtime/cfg.c'), 'cfg.c SHAPED does not expand CFG_SHAPED_SIZES')
menu = read('runtime/ui/menu.cpp')
check('CFG_SHAPED_SIZES(SHAPED_VAL)' in menu, 'menu.cpp row_output_res does not expand CFG_SHAPED_SIZES')
check('"2560x1080"' not in menu, 'menu.cpp lists a shaped size again instead of expanding the table')

# ---- ImGui: no demo file, no demo/debug windows compiled in, no caller of them
imconfig = read('runtime/third_party/imgui/imconfig.h')
for define in ('IMGUI_DISABLE_DEMO_WINDOWS', 'IMGUI_DISABLE_DEBUG_TOOLS'):
    check(re.search(rf'^{re.escape("#define " + define)}\b', imconfig, re.M) is not None,
          f'imconfig.h does not define {define}')
check(not (ROOT / 'runtime/third_party/imgui/imgui_demo.cpp').exists(), 'imgui_demo.cpp is back in the tree')
for path in sorted((ROOT / 'runtime').rglob('*')):
    if path.is_file() and path.suffix in ('.c', '.cpp', '.h') and 'third_party' not in path.parts:
        check(not re.search(r'Show(?:Demo|Metrics|StyleEditor|DebugLog|IDStackTool)Window',
                            path.read_text(encoding='utf-8', errors='replace')),
              f'{path.relative_to(ROOT)} calls an ImGui demo/debug window')

# ---- host slots: cada callback en la patch page tiene offset unico; registrar dos en el mismo
# aborta en un constructor antes de main y de crear log (cubemap_div contra grass_lod en +0xf40)
slots = {}
for path in sorted((ROOT / 'runtime').glob('*.c')):
    for name, off in re.findall(r'#define (HOST_\w+) \(RT_PATCH_PAGE \+ (0x[0-9a-fA-F]+)\)', path.read_text(encoding='utf-8')):
        check(off.lower() not in slots, f'host slot {off} duplicado: {slots.get(off.lower())} y {name}')
        slots[off.lower()] = name

# ---- run_all: every script below tests/ is registered there or named manual, never silently absent
spec = importlib.util.spec_from_file_location('run_all', ROOT / 'tests' / 'run_all.py')
run_all = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_all)
scripts = {p.stem for p in (ROOT / 'tests').glob('*.py')} - {'run_all'}
registered = {name for name in run_all.TESTS if '/' not in name} | set(run_all.MANUAL)
check(scripts == registered,
      f'tests/ and run_all disagree: unregistered {sorted(scripts - registered)}, '
      f'registered without a script {sorted(registered - scripts)}')

for problem in problems:
    print(problem)
print(f'source guards: {len(problems)} problems')
sys.exit(1 if problems else 0)
